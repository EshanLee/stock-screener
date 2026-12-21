"""Unit tests for the shared TWSE / TPEx OpenAPI client."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest
import requests

from app.services.rate_budget_policy import RateBudgetPolicy
from app.services.tw_official_openapi_client import (
    SOURCE_TPEX,
    SOURCE_TWSE,
    OfficialApiError,
    TwOfficialOpenApiClient,
    parse_number,
    parse_roc_date,
)

FIXED_NOW = datetime(2026, 12, 21, 8, 0, tzinfo=timezone.utc)

# Shapes copied from live responses on 2026-12-21.
STOCK_DAY_ALL_ROWS = [
    {
        "Date": "1151218", "Code": "2330", "Name": "台積電",
        "TradeVolume": "54350348", "TradeValue": "115684916275",
        "OpeningPrice": "2155.00", "HighestPrice": "2165.00",
        "LowestPrice": "2105.00", "ClosingPrice": "2125.00",
        "Change": "35.0000", "Transaction": "79314",
    },
    {
        "Date": "1151218", "Code": "00625K", "Name": "富邦上証+R",
        "TradeVolume": "", "TradeValue": "", "OpeningPrice": "",
        "HighestPrice": "", "LowestPrice": "", "ClosingPrice": "",
        "Change": "0.0000", "Transaction": "",
    },
]


class _FakeResponse:
    def __init__(self, status_code: int = 200, payload=None, *, json_error: bool = False):
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error

    def json(self):
        if self._json_error:
            raise ValueError("Expecting value")
        return self._payload


class _FakeSession:
    def __init__(self, responses):
        self._responses = list(responses)
        self.headers: dict[str, str] = {}
        self.calls: list[tuple[str, float]] = []

    def get(self, url, *, timeout):
        self.calls.append((url, timeout))
        outcome = self._responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeLimiter:
    def __init__(self):
        self.calls: list[tuple[str, float]] = []

    def wait(self, key, min_interval_s, timeout_s=120.0):
        self.calls.append((key, min_interval_s))
        return 0.0


def _client(responses, **kwargs):
    session = _FakeSession(responses)
    sleeps: list[float] = []
    limiter = _FakeLimiter()
    client = TwOfficialOpenApiClient(
        session=session,
        rate_limiter=limiter,
        sleep=sleeps.append,
        clock=lambda: FIXED_NOW,
        backoff_base_s=5.0,
        **kwargs,
    )
    return client, session, sleeps, limiter


# --- parse_roc_date -----------------------------------------------------------

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1151218", date(2026, 12, 18)),
        ("991231", date(2010, 12, 31)),
        ("115/12/18", date(2026, 12, 18)),
        (" 1151221 ", date(2026, 12, 21)),
    ],
)
def test_parse_roc_date_accepts_compact_and_slash_forms(raw, expected):
    assert parse_roc_date(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", None, "20261218", "1151332", "1150230", "115-12-18", "abc", "0001218", "115/12"],
)
def test_parse_roc_date_rejects_invalid_values(raw):
    assert parse_roc_date(raw) is None


# --- parse_number -------------------------------------------------------------

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2125.00", 2125.0),
        ("54,350,348", 54350348.0),
        ("+0.55", 0.55),
        ("-0.1800", -0.18),
        (" 7.87 ", 7.87),
        (3, 3.0),
        ("0", 0.0),
    ],
)
def test_parse_number_handles_service_formats(raw, expected):
    assert parse_number(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["", "--", "---", "N/A", "除權息", None, "abc", "nan", "inf", True])
def test_parse_number_returns_none_for_missing_figures(raw):
    assert parse_number(raw) is None


# --- fetch --------------------------------------------------------------------

def test_fetch_returns_rows_with_provenance():
    client, session, sleeps, limiter = _client([_FakeResponse(payload=STOCK_DAY_ALL_ROWS)])

    result = client.fetch(SOURCE_TWSE, "exchangeReport/STOCK_DAY_ALL")

    assert session.calls == [("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", 30.0)]
    assert limiter.calls == [(SOURCE_TWSE, 2.0)]
    assert sleeps == []
    assert result.rows == STOCK_DAY_ALL_ROWS
    assert result.data_date == date(2026, 12, 18)
    assert result.provenance() == {
        "source": SOURCE_TWSE,
        "attribution": "臺灣證券交易所 OpenAPI",
        "endpoint": "/exchangeReport/STOCK_DAY_ALL",
        "data_date": "2026-12-18",
        "fetched_at": "2026-12-21T08:00:00+00:00",
    }


def test_fetch_uses_tpex_base_url():
    client, session, _, limiter = _client([_FakeResponse(payload=[])])

    client.fetch(SOURCE_TPEX, "/tpex_mainboard_daily_close_quotes")

    assert session.calls[0][0] == "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"
    assert limiter.calls == [(SOURCE_TPEX, 2.0)]


def test_mixed_row_dates_have_no_single_data_date():
    rows = [dict(STOCK_DAY_ALL_ROWS[0]), dict(STOCK_DAY_ALL_ROWS[0], Date="1151221")]
    client, *_ = _client([_FakeResponse(payload=rows)])

    result = client.fetch(SOURCE_TWSE, "exchangeReport/STOCK_DAY_ALL")

    assert result.data_dates == frozenset({date(2026, 12, 18), date(2026, 12, 21)})
    assert result.data_date is None
    assert result.provenance()["data_date"] is None


def test_empty_dataset_is_valid_not_an_error():
    client, *_ = _client([_FakeResponse(payload=[])])

    result = client.fetch(SOURCE_TWSE, "exchangeReport/STOCK_DAY_ALL")

    assert result.rows == []
    assert result.data_date is None


def test_date_field_none_skips_date_parsing():
    client, *_ = _client([_FakeResponse(payload=[{"公司代號": "2330"}])])

    result = client.fetch(SOURCE_TWSE, "opendata/t187ap03_L", date_field=None)

    assert result.data_dates == frozenset()


def test_retries_transient_failures_with_exponential_backoff():
    client, session, sleeps, limiter = _client(
        [
            requests.ConnectionError("reset"),
            _FakeResponse(status_code=503),
            _FakeResponse(payload=STOCK_DAY_ALL_ROWS),
        ]
    )

    result = client.fetch(SOURCE_TWSE, "exchangeReport/STOCK_DAY_ALL")

    assert len(result.rows) == 2
    assert sleeps == [5.0, 10.0]
    # Every attempt goes through the shared rate limiter.
    assert len(limiter.calls) == 3
    assert len(session.calls) == 3


def test_gives_up_after_max_attempts():
    client, session, sleeps, _ = _client(
        [requests.Timeout("slow"), _FakeResponse(status_code=429), _FakeResponse(status_code=502)]
    )

    with pytest.raises(OfficialApiError, match="HTTP 502"):
        client.fetch(SOURCE_TWSE, "exchangeReport/STOCK_DAY_ALL")

    assert len(session.calls) == 3
    assert sleeps == [5.0, 10.0]


def test_non_retryable_status_fails_immediately():
    client, session, sleeps, _ = _client([_FakeResponse(status_code=404)])

    with pytest.raises(OfficialApiError, match="HTTP 404"):
        client.fetch(SOURCE_TWSE, "exchangeReport/NOPE")

    assert len(session.calls) == 1
    assert sleeps == []


def test_non_json_body_fails_closed_without_retry():
    client, session, _, _ = _client([_FakeResponse(json_error=True)])

    with pytest.raises(OfficialApiError, match="non-JSON"):
        client.fetch(SOURCE_TPEX, "tpex_mainboard_peratio_analysis")

    assert len(session.calls) == 1


@pytest.mark.parametrize("payload", [{"stat": "error"}, "blocked", None, [{"Code": "2330"}, "x"]])
def test_payload_that_is_not_a_record_list_fails_closed(payload):
    client, *_ = _client([_FakeResponse(payload=payload)])

    with pytest.raises(OfficialApiError):
        client.fetch(SOURCE_TWSE, "exchangeReport/STOCK_DAY_ALL")


def test_rejects_unknown_source_and_blank_path():
    client, session, *_ = _client([])

    with pytest.raises(ValueError):
        client.fetch("finmind", "x")
    with pytest.raises(ValueError):
        client.fetch(SOURCE_TWSE, "  ")
    assert session.calls == []


def test_rejects_zero_attempts():
    with pytest.raises(ValueError):
        TwOfficialOpenApiClient(session=_FakeSession([]), max_attempts=0)


def test_works_without_rate_limiter():
    session = _FakeSession([_FakeResponse(payload=[])])
    client = TwOfficialOpenApiClient(session=session, sleep=lambda _: None)

    assert client.fetch(SOURCE_TWSE, "exchangeReport/STOCK_DAY_ALL").rows == []


@pytest.mark.parametrize("provider", [SOURCE_TWSE, SOURCE_TPEX])
def test_rate_budget_policy_owns_the_official_cadence(provider):
    assert RateBudgetPolicy._global_interval_for(provider) == 2.0


def test_factory_wires_shared_limiter_and_policy_interval(monkeypatch):
    import app.wiring.bootstrap as bootstrap
    from app.services import tw_official_openapi_client as module

    limiter = _FakeLimiter()
    monkeypatch.setattr(bootstrap, "get_rate_limiter", lambda: limiter)
    session = _FakeSession([_FakeResponse(payload=[])])

    client = module.get_tw_official_openapi_client()
    client._session = session
    client.fetch(SOURCE_TPEX, "tpex_mainboard_daily_close_quotes")

    assert limiter.calls == [(SOURCE_TPEX, 2.0)]
