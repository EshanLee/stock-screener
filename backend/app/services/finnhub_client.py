"""Minimal Finnhub client for ``/stock/metric`` (company ratios).

The free tier allows 60 requests a minute; HTTP 429 means the minute's
quota is used and raises :class:`FinnhubQuotaError`, so a run stops instead
of burning retries. The key travels in the ``X-Finnhub-Token`` header, never
in a URL or log line.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Protocol

import requests

logger = logging.getLogger(__name__)

SOURCE_FINNHUB = "finnhub"
METRIC_URL = "https://finnhub.io/api/v1/stock/metric"
_RETRYABLE_STATUS = frozenset({500, 502, 503, 504})


class FinnhubError(RuntimeError):
    """A Finnhub request failed or returned an unusable payload."""


class FinnhubQuotaError(FinnhubError):
    """The per-minute request limit is used up."""


class _RateLimiter(Protocol):
    def wait(self, key: str, min_interval_s: float) -> None: ...


class FinnhubClient:
    def __init__(
        self,
        api_key: str,
        *,
        session: requests.Session | None = None,
        rate_limiter: _RateLimiter | None = None,
        min_interval_s: float = 1.2,
        timeout_seconds: float = 30.0,
        max_attempts: int = 3,
        backoff_base_s: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise ValueError("A Finnhub API key is required")
        self._session = session or requests.Session()
        self._headers = {"X-Finnhub-Token": api_key, "Accept": "application/json"}
        self._rate_limiter = rate_limiter
        self._min_interval_s = min_interval_s
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._backoff_base_s = backoff_base_s
        self._sleep = sleep

    def metrics(self, symbol: str) -> dict[str, Any]:
        """The ``metric`` object for ``symbol``; empty when Finnhub has none."""
        last_error = "no attempt made"
        for attempt in range(1, self._max_attempts + 1):
            if self._rate_limiter is not None:
                self._rate_limiter.wait(SOURCE_FINNHUB, self._min_interval_s)
            try:
                response = self._session.get(
                    METRIC_URL, params={"symbol": symbol, "metric": "all"},
                    headers=self._headers, timeout=self._timeout_seconds,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                retryable = True
            else:
                if response.status_code == 429:
                    raise FinnhubQuotaError("Finnhub request limit reached (HTTP 429)")
                if response.status_code == 200:
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        raise FinnhubError("Finnhub returned non-JSON content") from exc
                    metric = payload.get("metric") if isinstance(payload, dict) else None
                    return metric if isinstance(metric, dict) else {}
                last_error = f"HTTP {response.status_code}"
                retryable = response.status_code in _RETRYABLE_STATUS
            if not retryable:
                break
            if attempt < self._max_attempts:
                delay = self._backoff_base_s * (2 ** (attempt - 1))
                logger.warning("Finnhub request failed (%s); retry in %.0fs", last_error, delay)
                self._sleep(delay)
        raise FinnhubError(f"Finnhub request failed: {last_error}")


def get_finnhub_client() -> FinnhubClient | None:
    """Client wired to the shared rate limiter, or None when no key is configured."""
    from app.config import settings
    from app.services.rate_budget_policy import get_rate_budget_policy
    from app.wiring.bootstrap import get_rate_limiter

    api_key = (settings.finnhub_api_key or "").strip()
    if not api_key:
        return None
    interval = get_rate_budget_policy().get_rate_interval(SOURCE_FINNHUB, None)
    return FinnhubClient(api_key, rate_limiter=get_rate_limiter(), min_interval_s=interval)
