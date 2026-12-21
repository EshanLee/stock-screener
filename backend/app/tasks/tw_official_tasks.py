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
from app.services.tw_official_price_reconciliation_service import (
    STATUS_APPLIED,
    TwOfficialPriceReconciliationService,
)
from app.tasks.data_fetch_lock import serialized_data_fetch_task
from app.wiring.bootstrap import get_market_calendar_service, get_price_cache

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
