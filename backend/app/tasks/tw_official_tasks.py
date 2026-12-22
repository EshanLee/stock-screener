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
from app.services.finmind_client import FinMindError, get_finmind_client
from app.services.tw_finmind_growth_service import TwFinMindGrowthService
from app.services.tw_official_fundamentals_service import (
    TwOfficialFundamentalsService,
    refresh_all,
)
from app.services.tw_official_price_reconciliation_service import (
    STATUS_APPLIED,
    TwOfficialPriceReconciliationService,
)
from app.services.tw_trading_restriction_service import TwTradingRestrictionService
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


RESTRICTIONS_TASK_NAME = "app.tasks.tw_official_tasks.refresh_tw_trading_restrictions"


@serialized_data_fetch_task(
    celery_app,
    "refresh_tw_trading_restrictions",
    name=RESTRICTIONS_TASK_NAME,
    soft_time_limit=300,
)
def refresh_tw_trading_restrictions(self, market: str = "TW") -> dict:
    """Import both exchanges' disposition and altered-trading lists.

    One exchange failing leaves the other; the task then fails after trying
    both, and the failed exchange keeps its stored rows until they go stale.
    """
    if str(market).upper() != "TW":
        raise ValueError(f"TW trading restrictions only support market TW, got {market!r}")
    service = TwTradingRestrictionService(get_tw_official_openapi_client())
    results: dict[str, dict] = {}
    failed: dict[str, str] = {}
    for source in (SOURCE_TWSE, SOURCE_TPEX):
        db = SessionLocal()
        try:
            results[source] = service.refresh(db, source)
        except OfficialApiError as exc:
            logger.warning("TW trading restrictions from %s failed: %s", source, exc)
            failed[source] = str(exc)
        finally:
            db.close()
    logger.info("TW trading restrictions %s", results)
    if failed:
        raise OfficialApiError(f"TW trading restrictions fetch failed: {failed}")
    return {"status": "ok", "results": results}


FINMIND_TASK_NAME = "app.tasks.tw_official_tasks.backfill_tw_finmind_financials"
# Our own ceiling under FinMind's 600 requests/hour, leaving room for manual use.
FINMIND_HOURLY_BUDGET = 500
FINMIND_REQUESTS_PER_RUN = 50


@serialized_data_fetch_task(
    celery_app,
    "backfill_tw_finmind_financials",
    name=FINMIND_TASK_NAME,
    soft_time_limit=600,
)
def backfill_tw_finmind_financials(
    self,
    market: str = "TW",
    max_requests: int = FINMIND_REQUESTS_PER_RUN,
) -> dict:
    """Fetch a batch of TW single-quarter histories from FinMind and refresh growth fields.

    Runs every ten minutes with a small batch, so the shared data-fetch
    worker is never held long. The account's hourly count is read first and
    the batch shrinks to stay under ``FINMIND_HOURLY_BUDGET``.
    """
    if str(market).upper() != "TW":
        raise ValueError(f"FinMind backfill only supports market TW, got {market!r}")
    client = get_finmind_client()
    if client is None:
        return {"status": "skipped", "reason_codes": ["finmind_token_missing"]}
    try:
        used, limit = client.usage()
    except FinMindError as exc:
        logger.warning("FinMind usage check failed; skipping this run: %s", exc)
        return {"status": "skipped", "reason_codes": ["finmind_usage_unavailable"]}
    budget = min(int(max_requests), FINMIND_HOURLY_BUDGET - used, limit - used)
    if budget <= 0:
        return {"status": "skipped", "reason_codes": ["finmind_hourly_budget_used"],
                "used": used, "limit": limit}
    db = SessionLocal()
    try:
        result = TwFinMindGrowthService(client).run(db, budget)
    finally:
        db.close()
    if result.changed_symbols:
        get_fundamentals_cache().invalidate_symbols(result.changed_symbols, market="TW")
    summary = {**result.summary(), "used_before": used, "limit": limit, "budget": budget}
    logger.info("FinMind TW backfill %s", summary)
    return summary
