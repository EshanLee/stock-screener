"""Scheduled reconciliation of TW daily bars against TWSE / TPEx official data."""

from __future__ import annotations

import logging

from app.celery_app import celery_app
from app.database import SessionLocal
from app.services.tw_official_openapi_client import (
    SOURCE_TPEX,
    SOURCE_TWSE,
    OfficialApiError,
    get_tw_official_openapi_client,
)
from app.services.tw_official_fundamentals_service import (
    TwOfficialFundamentalsService,
    refresh_all,
)
from app.services.tw_official_price_reconciliation_service import (
    STATUS_APPLIED,
    TwOfficialPriceReconciliationService,
)
from app.tasks.data_fetch_lock import serialized_data_fetch_task
from app.wiring.bootstrap import (
    get_fundamentals_cache,
    get_market_calendar_service,
    get_price_cache,
)

logger = logging.getLogger(__name__)

TASK_NAME = "app.tasks.tw_official_tasks.reconcile_tw_official_prices"


@serialized_data_fetch_task(
    celery_app,
    "reconcile_tw_official_prices",
    name=TASK_NAME,
    soft_time_limit=600,
)
def reconcile_tw_official_prices(self, market: str = "TW", force: bool = False) -> dict:
    """Reconcile each exchange's latest session; one exchange failing leaves the other.

    ``market`` keys the per-market data-fetch lock, so this never writes TW bars
    while a TW price refresh does. A fetch failure is reported for that exchange
    and the task fails after trying both, so the run shows as failed; the next
    scheduled run retries it. Bars changed in the database have their Redis
    frames dropped so readers reload them.
    """
    if str(market).upper() != "TW":
        raise ValueError(f"TW official reconciliation only supports market TW, got {market!r}")
    service = TwOfficialPriceReconciliationService(
        get_tw_official_openapi_client(), get_market_calendar_service()
    )
    results: dict[str, dict] = {}
    failed: list[str] = []
    for source in (SOURCE_TPEX, SOURCE_TWSE):
        db = SessionLocal()
        try:
            result = service.reconcile(db, source, force=force)
        except OfficialApiError as exc:
            logger.warning("TW official %s fetch failed; stored bars unchanged: %s", source, exc)
            results[source] = {"source": source, "status": "fetch_failed", "error": str(exc)}
            failed.append(source)
            continue
        finally:
            db.close()
        results[source] = result.summary()
        if result.status == STATUS_APPLIED:
            logger.info("TW official reconciliation %s", result.summary())
            if result.changed_symbols:
                get_price_cache().invalidate_symbols(result.changed_symbols, market="TW")
    if failed:
        raise OfficialApiError(f"TW official reconciliation fetch failed for {failed}: {results}")
    return {"status": "ok", "results": results}


FUNDAMENTALS_TASK_NAME = "app.tasks.tw_official_tasks.refresh_tw_official_fundamentals"


@serialized_data_fetch_task(
    celery_app,
    "refresh_tw_official_fundamentals",
    name=FUNDAMENTALS_TASK_NAME,
    soft_time_limit=900,
)
def refresh_tw_official_fundamentals(self, market: str = "TW") -> dict:
    """Import TWSE / TPEx valuations, monthly revenue and quarterly figures.

    Each dataset commits on its own; a failed fetch is reported and the task
    fails after the rest ran, so the next scheduled run retries it. Symbols
    whose stored valuation changed have their cached payloads dropped.
    """
    if str(market).upper() != "TW":
        raise ValueError(f"TW official fundamentals only support market TW, got {market!r}")
    summaries, changed = refresh_all(
        SessionLocal, TwOfficialFundamentalsService(get_tw_official_openapi_client())
    )
    if changed:
        get_fundamentals_cache().invalidate_symbols(changed, market="TW")
    logger.info("TW official fundamentals %s; %d valuations changed", summaries, len(changed))
    failed = {source: s["errors"] for source, s in summaries.items() if s["errors"]}
    if failed:
        raise OfficialApiError(f"TW official fundamentals fetch failed: {failed}")
    return {"status": "ok", "results": summaries, "valuations_changed": len(changed)}
