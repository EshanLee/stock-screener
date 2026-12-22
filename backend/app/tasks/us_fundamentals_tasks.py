"""Scheduled US fundamentals enrichment from SEC EDGAR (and Finnhub)."""

from __future__ import annotations

import logging

from app.celery_app import celery_app
from app.database import SessionLocal
from app.services.finnhub_client import get_finnhub_client
from app.services.sec_frames_client import get_sec_frames_client
from app.services.us_finnhub_metrics_service import UsFinnhubMetricsService
from app.services.us_sec_growth_service import UsSecGrowthService
from app.tasks.data_fetch_lock import serialized_data_fetch_task
from app.wiring.bootstrap import get_fundamentals_cache

logger = logging.getLogger(__name__)

SEC_TASK_NAME = "app.tasks.us_fundamentals_tasks.refresh_us_sec_growth"
# The full history is about 250 frames; one run fetches it all at SEC's pace.
SEC_FRAMES_PER_RUN = 300


@serialized_data_fetch_task(
    celery_app,
    "refresh_us_sec_growth",
    name=SEC_TASK_NAME,
    soft_time_limit=1200,
)
def refresh_us_sec_growth(
    self,
    market: str = "US",
    max_requests: int = SEC_FRAMES_PER_RUN,
) -> dict:
    """Fetch due SEC XBRL frames and refresh US growth fields and EPS ratings."""
    if str(market).upper() != "US":
        raise ValueError(f"SEC growth refresh only supports market US, got {market!r}")
    client = get_sec_frames_client()
    if client is None:
        return {"status": "skipped", "reason_codes": ["sec_user_agent_missing"]}
    db = SessionLocal()
    try:
        result = UsSecGrowthService(client).run(db, int(max_requests))
    finally:
        db.close()
    if result.changed_symbols:
        get_fundamentals_cache().invalidate_symbols(result.changed_symbols, market="US")
    summary = result.summary()
    logger.info("SEC US growth refresh %s", summary)
    return summary


FINNHUB_TASK_NAME = "app.tasks.us_fundamentals_tasks.refresh_us_finnhub_metrics"
# 200 symbols at 1.2 s each hold the US data-fetch worker about 4 minutes.
FINNHUB_SYMBOLS_PER_RUN = 200


@serialized_data_fetch_task(
    celery_app,
    "refresh_us_finnhub_metrics",
    name=FINNHUB_TASK_NAME,
    soft_time_limit=540,
)
def refresh_us_finnhub_metrics(
    self,
    market: str = "US",
    max_requests: int = FINNHUB_SYMBOLS_PER_RUN,
) -> dict:
    """Fetch a batch of Finnhub company ratios and fill empty US fundamentals fields."""
    if str(market).upper() != "US":
        raise ValueError(f"Finnhub refresh only supports market US, got {market!r}")
    client = get_finnhub_client()
    if client is None:
        return {"status": "skipped", "reason_codes": ["finnhub_key_missing"]}
    db = SessionLocal()
    try:
        result = UsFinnhubMetricsService(client).run(db, int(max_requests))
    finally:
        db.close()
    if result.changed_symbols:
        get_fundamentals_cache().invalidate_symbols(result.changed_symbols, market="US")
    summary = result.summary()
    logger.info("Finnhub US metrics refresh %s", summary)
    return summary
