"""Shared client for the TWSE and TPEx official OpenAPI services.

Both exchanges publish whole-market snapshots (latest session quotes,
valuation ratios, monthly revenue, latest-quarter statements) as JSON arrays
of string-valued records. Neither service needs an API key, and neither
offers a historical date range: every endpoint returns the latest published
dataset only.

This module owns the parts every TW official adapter needs:

* the two base URLs and the rate-limit keys they share with
  ``RateBudgetPolicy``;
* parsing the ROC (Minguo) dates and comma/sign-formatted numbers these
  services return;
* bounded retries for transient failures, and fail-closed validation of the
  payload shape (an HTML block page or an error object is not data);
* provenance for each fetch, so callers can record source, data date and
  fetch time per field.

Data terms: both services publish under the Government Open Data License
(政府資料開放授權條款), which requires attributing the source. Their website
terms forbid automated scraping of ordinary pages, so adapters must use these
OpenAPI endpoints only.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Callable, Protocol

import requests

logger = logging.getLogger(__name__)

SOURCE_TWSE = "twse_openapi"
SOURCE_TPEX = "tpex_openapi"

BASE_URLS: dict[str, str] = {
    SOURCE_TWSE: "https://openapi.twse.com.tw/v1",
    SOURCE_TPEX: "https://www.tpex.org.tw/openapi/v1",
}

SOURCE_ATTRIBUTION: dict[str, str] = {
    SOURCE_TWSE: "臺灣證券交易所 OpenAPI",
    SOURCE_TPEX: "證券櫃檯買賣中心 OpenAPI",
}

# Values these services use for "no figure" in numeric columns.
_MISSING_TOKENS = frozenset({"", "-", "--", "---", "N/A", "NA", "X", "除權息", "除權", "除息"})

_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_ROC_YEAR_OFFSET = 1911


class OfficialApiError(RuntimeError):
    """Raised when an official endpoint returns no usable dataset."""


class _RateLimiter(Protocol):
    def wait(self, key: str, min_interval_s: float, timeout_s: float = 120.0) -> float: ...


def parse_roc_date(value: Any) -> date | None:
    """Parse an ROC calendar date such as ``1151218`` or ``115/12/18``.

    Returns ``None`` for blanks and for strings that are not a valid date,
    so one malformed row cannot abort a whole-market parse. Gregorian
    ``YYYYMMDD`` strings are not accepted: they would be misread as ROC.
    """
    text = str(value or "").strip()
    if not text:
        return None
    if "/" in text:
        parts = text.split("/")
        if len(parts) != 3 or not all(part.isdigit() for part in parts):
            return None
        roc_year, month, day = (int(part) for part in parts)
    else:
        if not text.isdigit() or len(text) not in (6, 7):
            return None
        roc_year, month, day = int(text[:-4]), int(text[-4:-2]), int(text[-2:])
    if roc_year <= 0:
        return None
    try:
        return date(roc_year + _ROC_YEAR_OFFSET, month, day)
    except ValueError:
        return None


def parse_number(value: Any) -> float | None:
    """Parse a numeric string from these services.

    Handles thousands separators, a leading ``+`` and surrounding blanks.
    Placeholder tokens (``--``, ``N/A``, ``除權息``...) and anything else that
    is not a finite number return ``None`` rather than ``0``, so a missing
    figure is never mistaken for a real zero.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
    else:
        text = str(value).strip().replace(",", "")
        if text in _MISSING_TOKENS:
            return None
        if text.startswith("+"):
            text = text[1:]
        try:
            number = float(text)
        except ValueError:
            return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


@dataclass(frozen=True)
class OfficialFetchResult:
    """One official dataset fetch plus the provenance callers must keep."""

    source: str
    path: str
    url: str
    fetched_at: datetime
    rows: list[dict[str, Any]]
    data_dates: frozenset[date] = field(default_factory=frozenset)

    @property
    def attribution(self) -> str:
        return SOURCE_ATTRIBUTION[self.source]

    @property
    def data_date(self) -> date | None:
        """The single data date every row carries, or ``None`` if mixed/absent."""
        if len(self.data_dates) == 1:
            return next(iter(self.data_dates))
        return None

    def provenance(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "attribution": self.attribution,
            "endpoint": self.path,
            "data_date": self.data_date.isoformat() if self.data_date else None,
            "fetched_at": self.fetched_at.isoformat(),
        }


class TwOfficialOpenApiClient:
    """Fetch whole-market datasets from the TWSE and TPEx OpenAPI services."""

    # Seconds between calls per service. Each dataset is one request for the
    # whole market, so a slow, polite cadence costs almost nothing.
    DEFAULT_MIN_INTERVAL_S = 2.0

    def __init__(
        self,
        *,
        session: requests.Session | None = None,
        rate_limiter: _RateLimiter | None = None,
        timeout_seconds: float = 30.0,
        max_attempts: int = 3,
        backoff_base_s: float = 5.0,
        min_interval_s: float | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._session = session or requests.Session()
        self._session.headers.setdefault("Accept", "application/json")
        self._rate_limiter = rate_limiter
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._backoff_base_s = backoff_base_s
        self._min_interval_s = (
            self.DEFAULT_MIN_INTERVAL_S if min_interval_s is None else min_interval_s
        )
        self._sleep = sleep
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def fetch(
        self,
        source: str,
        path: str,
        *,
        date_field: str | None = "Date",
    ) -> OfficialFetchResult:
        """Fetch one dataset and return its rows with provenance.

        ``date_field`` names the per-row ROC date column used to report the
        dataset's data date; pass ``None`` for datasets without one.

        Raises ``OfficialApiError`` when every attempt fails or the payload is
        not a JSON array of records. An empty array is a valid answer (for
        example on a non-trading day) and is returned, not raised.
        """
        if source not in BASE_URLS:
            raise ValueError(f"Unknown official source {source!r}")
        normalized_path = "/" + str(path or "").strip().lstrip("/")
        if normalized_path == "/":
            raise ValueError("path is required")
        url = BASE_URLS[source] + normalized_path

        payload = self._get_json_with_retries(source, url)
        rows = self._validate_rows(source, url, payload)
        data_dates = frozenset(
            parsed
            for parsed in (parse_roc_date(row.get(date_field)) for row in rows)
            if parsed is not None
        ) if date_field else frozenset()
        result = OfficialFetchResult(
            source=source,
            path=normalized_path,
            url=url,
            fetched_at=self._clock(),
            rows=rows,
            data_dates=data_dates,
        )
        logger.info(
            "Fetched %s %s: %d rows, data dates %s",
            source,
            normalized_path,
            len(rows),
            sorted(d.isoformat() for d in data_dates) or "n/a",
        )
        return result

    def _get_json_with_retries(self, source: str, url: str) -> Any:
        last_error: str = "no attempt made"
        for attempt in range(1, self._max_attempts + 1):
            if self._rate_limiter is not None:
                self._rate_limiter.wait(source, self._min_interval_s)
            try:
                response = self._session.get(url, timeout=self._timeout_seconds)
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                retryable = True
            else:
                status = response.status_code
                if status == 200:
                    try:
                        return response.json()
                    except ValueError as exc:
                        # An HTML block or maintenance page served with 200.
                        raise OfficialApiError(
                            f"{source} returned non-JSON content for {url}"
                        ) from exc
                last_error = f"HTTP {status}"
                retryable = status in _RETRYABLE_STATUS
            if not retryable:
                break
            if attempt < self._max_attempts:
                delay = self._backoff_base_s * (2 ** (attempt - 1))
                logger.warning(
                    "%s fetch %s failed (%s); retry %d/%d in %.0fs",
                    source,
                    url,
                    last_error,
                    attempt,
                    self._max_attempts - 1,
                    delay,
                )
                self._sleep(delay)
        raise OfficialApiError(f"{source} fetch failed for {url}: {last_error}")

    @staticmethod
    def _validate_rows(source: str, url: str, payload: Any) -> list[dict[str, Any]]:
        if not isinstance(payload, list):
            raise OfficialApiError(
                f"{source} returned {type(payload).__name__} instead of a record list for {url}"
            )
        bad = [index for index, row in enumerate(payload) if not isinstance(row, dict)]
        if bad:
            raise OfficialApiError(
                f"{source} returned {len(bad)} non-record rows for {url}"
            )
        return payload


def get_tw_official_openapi_client() -> TwOfficialOpenApiClient:
    """Client wired to the shared Redis rate limiter and budget policy."""
    from app.services.rate_budget_policy import get_rate_budget_policy
    from app.wiring.bootstrap import get_rate_limiter

    policy = get_rate_budget_policy()
    # Both services share one cadence; RateBudgetPolicy owns the value.
    interval = policy.get_rate_interval(SOURCE_TWSE, None)
    return TwOfficialOpenApiClient(rate_limiter=get_rate_limiter(), min_interval_s=interval)
