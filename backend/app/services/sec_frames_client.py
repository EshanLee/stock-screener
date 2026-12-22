"""Minimal SEC EDGAR client for XBRL frames and the ticker map.

SEC's fair-access policy asks every client to send a User-Agent naming the
operator and a contact address, and to stay under 10 requests a second.
``get_sec_frames_client`` returns None while ``SEC_USER_AGENT`` is unset or
still the example value, so nothing is sent with a placeholder identity.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Protocol

import requests

logger = logging.getLogger(__name__)

SOURCE_SEC = "sec_edgar"
FRAME_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/{concept}/{unit}/{period}.json"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
EXAMPLE_USER_AGENT_DOMAIN = "example.com"
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class SecError(RuntimeError):
    """An SEC request failed or returned an unusable payload."""


class _RateLimiter(Protocol):
    def wait(self, key: str, min_interval_s: float) -> None: ...


def usable_user_agent(user_agent: str | None) -> bool:
    """Whether ``user_agent`` carries a contact address other than the example one."""
    value = (user_agent or "").strip()
    return "@" in value and EXAMPLE_USER_AGENT_DOMAIN not in value.lower()


class SecFramesClient:
    def __init__(
        self,
        user_agent: str,
        *,
        session: requests.Session | None = None,
        rate_limiter: _RateLimiter | None = None,
        min_interval_s: float = 0.15,
        timeout_seconds: float = 60.0,
        max_attempts: int = 3,
        backoff_base_s: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not usable_user_agent(user_agent):
            raise ValueError("SEC requests need a User-Agent with a real contact address")
        self._session = session or requests.Session()
        self._headers = {"User-Agent": user_agent.strip(), "Accept-Encoding": "gzip, deflate"}
        self._rate_limiter = rate_limiter
        self._min_interval_s = min_interval_s
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._backoff_base_s = backoff_base_s
        self._sleep = sleep

    def frame(self, concept: str, unit: str, period: str) -> list[dict[str, Any]]:
        """Rows of one frame; an empty list when SEC has no such frame (404)."""
        payload = self._get(FRAME_URL.format(concept=concept, unit=unit, period=period),
                            allow_missing=True)
        if payload is None:
            return []
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            raise SecError(f"SEC frame {concept}/{period} has no data list")
        return data

    def company_tickers(self) -> list[tuple[int, str]]:
        """(CIK, ticker) pairs; a company with several share classes appears once per ticker."""
        payload = self._get(TICKERS_URL, allow_missing=False)
        if not isinstance(payload, dict):
            raise SecError("SEC company_tickers.json is not an object")
        pairs = []
        for entry in payload.values():
            try:
                pairs.append((int(entry["cik_str"]), str(entry["ticker"]).strip().upper()))
            except (KeyError, TypeError, ValueError):
                continue
        return pairs

    def _get(self, url: str, *, allow_missing: bool) -> Any:
        last_error = "no attempt made"
        for attempt in range(1, self._max_attempts + 1):
            if self._rate_limiter is not None:
                self._rate_limiter.wait(SOURCE_SEC, self._min_interval_s)
            try:
                response = self._session.get(url, headers=self._headers,
                                             timeout=self._timeout_seconds)
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                retryable = True
            else:
                if response.status_code == 404 and allow_missing:
                    return None
                if response.status_code == 200:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise SecError("SEC returned non-JSON content") from exc
                last_error = f"HTTP {response.status_code}"
                retryable = response.status_code in _RETRYABLE_STATUS
            if not retryable:
                break
            if attempt < self._max_attempts:
                delay = self._backoff_base_s * (2 ** (attempt - 1))
                logger.warning("SEC request failed (%s); retry in %.0fs", last_error, delay)
                self._sleep(delay)
        raise SecError(f"SEC request failed: {last_error}")


def configured_user_agent() -> str:
    from app.config import settings

    return (getattr(settings, "sec_user_agent", "") or "").strip()


def get_sec_frames_client() -> SecFramesClient | None:
    """Client wired to the shared rate limiter, or None without a usable User-Agent."""
    from app.services.rate_budget_policy import get_rate_budget_policy
    from app.wiring.bootstrap import get_rate_limiter

    user_agent = configured_user_agent()
    if not usable_user_agent(user_agent):
        return None
    interval = get_rate_budget_policy().get_rate_interval(SOURCE_SEC, None)
    return SecFramesClient(user_agent, rate_limiter=get_rate_limiter(), min_interval_s=interval)
