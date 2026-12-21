"""Minimal FinMind API v4 client for per-stock TW datasets.

The free tier (a registered token) allows 600 requests an hour and only
per-stock queries (``data_id``). FinMind answers HTTP 402 once the hourly
limit is reached; that raises :class:`FinMindQuotaError` so a caller stops
the run instead of burning retries. Data is for non-commercial use and must
be credited to FinMind.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Protocol

import requests

logger = logging.getLogger(__name__)

SOURCE_FINMIND = "finmind"
ATTRIBUTION = "FinMind"
DATA_URL = "https://api.finmindtrade.com/api/v4/data"
USER_INFO_URL = "https://api.web.finmindtrade.com/v2/user_info"
_RETRYABLE_STATUS = frozenset({500, 502, 503, 504})


class FinMindError(RuntimeError):
    """A FinMind request failed or returned an unusable payload."""


class FinMindQuotaError(FinMindError):
    """The account's hourly request limit is used up."""


class _RateLimiter(Protocol):
    def wait(self, key: str, min_interval_s: float) -> None: ...


class FinMindClient:
    def __init__(
        self,
        token: str,
        *,
        session: requests.Session | None = None,
        rate_limiter: _RateLimiter | None = None,
        min_interval_s: float = 2.0,
        timeout_seconds: float = 30.0,
        max_attempts: int = 3,
        backoff_base_s: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not token:
            raise ValueError("A FinMind API token is required")
        self._session = session or requests.Session()
        # The token travels in a header so it never lands in a URL or log line.
        self._headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        self._rate_limiter = rate_limiter
        self._min_interval_s = min_interval_s
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._backoff_base_s = backoff_base_s
        self._sleep = sleep

    def usage(self) -> tuple[int, int]:
        """(requests used this hour, hourly limit) for the token's account."""
        payload = self._get(USER_INFO_URL, None, rate_limited=False)
        try:
            return int(payload["user_count"]), int(payload["api_request_limit"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FinMindError("FinMind user_info lacks user_count/api_request_limit") from exc

    def dataset(self, dataset: str, stock_id: str, start_date: str) -> list[dict[str, Any]]:
        """Rows of one per-stock dataset from ``start_date`` (YYYY-MM-DD)."""
        payload = self._get(
            DATA_URL,
            {"dataset": dataset, "data_id": stock_id, "start_date": start_date},
            rate_limited=True,
        )
        status = payload.get("status") if isinstance(payload, dict) else None
        if status == 402:
            raise FinMindQuotaError(f"FinMind request limit reached: {payload.get('msg')}")
        if status != 200 or not isinstance(payload.get("data"), list):
            raise FinMindError(
                f"FinMind {dataset} {stock_id} returned status {status}: "
                f"{payload.get('msg') if isinstance(payload, dict) else payload!r}"
            )
        return payload["data"]

    def _get(self, url: str, params: dict[str, str] | None, *, rate_limited: bool) -> Any:
        last_error = "no attempt made"
        for attempt in range(1, self._max_attempts + 1):
            if rate_limited and self._rate_limiter is not None:
                self._rate_limiter.wait(SOURCE_FINMIND, self._min_interval_s)
            try:
                response = self._session.get(
                    url, params=params, headers=self._headers, timeout=self._timeout_seconds
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                retryable = True
            else:
                if response.status_code == 402:
                    raise FinMindQuotaError("FinMind request limit reached (HTTP 402)")
                if response.status_code == 200:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise FinMindError("FinMind returned non-JSON content") from exc
                last_error = f"HTTP {response.status_code}"
                retryable = response.status_code in _RETRYABLE_STATUS
            if not retryable:
                break
            if attempt < self._max_attempts:
                delay = self._backoff_base_s * (2 ** (attempt - 1))
                logger.warning("FinMind request failed (%s); retry in %.0fs", last_error, delay)
                self._sleep(delay)
        raise FinMindError(f"FinMind request failed: {last_error}")


def get_finmind_client() -> FinMindClient | None:
    """Client wired to the shared rate limiter, or None when no token is configured."""
    from app.config import settings
    from app.services.rate_budget_policy import get_rate_budget_policy
    from app.wiring.bootstrap import get_rate_limiter

    token = (settings.finmind_api_token or "").strip()
    if not token:
        return None
    interval = get_rate_budget_policy().get_rate_interval(SOURCE_FINMIND, None)
    return FinMindClient(token, rate_limiter=get_rate_limiter(), min_interval_s=interval)
