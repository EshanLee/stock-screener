"""Import TW fundamentals published by TWSE and TPEx OpenAPI.

Per exchange, four whole-market datasets:

* valuations (P/E, P/B, dividend yield), one trading day;
* monthly revenue (t187ap05), the latest reported month;
* EPS and income summary (t187ap14) and the general-industry income
  statement (t187ap06 ``_ci``), year to date through the latest quarter.

Rows are upserted into the ``tw_official_*`` tables for active TW universe
symbols. Then each symbol's stored fundamentals (``stock_fundamentals``) take
the latest valuation, and their cached payloads are dropped so readers reload
them. Later provider writes keep it through ``official_fundamentals_overlay``.
Each dataset is fetched and committed on its own, so one failing leaves the
others' rows in place.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from app.models.stock import StockFundamental
from app.models.tw_official_fundamentals import (
    TwOfficialMonthlyRevenue,
    TwOfficialQuarterlyFinancial,
    TwOfficialValuation,
)
from app.services.official_fundamentals_overlay import (
    apply_official_provenance,
    apply_official_valuation,
    latest_official_valuations,
)
from app.services.tw_official_openapi_client import (
    SOURCE_TPEX,
    SOURCE_TWSE,
    OfficialApiError,
    TwOfficialOpenApiClient,
    parse_number,
    parse_roc_date,
)
from app.services.tw_official_price_reconciliation_service import tw_universe_by_code

logger = logging.getLogger(__name__)

_SUFFIX = {SOURCE_TWSE: ".TW", SOURCE_TPEX: ".TWO"}
_CODE_KEYS = ("Code", "公司代號", "SecuritiesCompanyCode")
_PUBLISHED_KEYS = ("出表日期", "Date")
_YEAR_KEYS = ("年度", "Year")
_QUARTER_KEYS = ("季別", "Season")
_UPSERT_CHUNK = 500


@dataclass(frozen=True)
class FundamentalsDatasets:
    valuation: str
    valuation_fields: Mapping[str, str]  # TwOfficialValuation column -> dataset key
    revenue: str
    eps: str
    income: str


DATASETS: dict[str, FundamentalsDatasets] = {
    SOURCE_TWSE: FundamentalsDatasets(
        valuation="/exchangeReport/BWIBBU_ALL",
        valuation_fields={"pe_ratio": "PEratio", "pb_ratio": "PBratio",
                          "dividend_yield": "DividendYield"},
        revenue="/opendata/t187ap05_L",
        eps="/opendata/t187ap14_L",
        income="/opendata/t187ap06_L_ci",
    ),
    SOURCE_TPEX: FundamentalsDatasets(
        valuation="/tpex_mainboard_peratio_analysis",
        valuation_fields={"pe_ratio": "PriceEarningRatio", "pb_ratio": "PriceBookRatio",
                          "dividend_yield": "YieldRatio",
                          "dividend_per_share": "DividendPerShare"},
        revenue="/mopsfin_t187ap05_O",
        eps="/mopsfin_t187ap14_O",
        income="/mopsfin_t187ap06_O_ci",
    ),
}


@dataclass
class FundamentalsImportResult:
    source: str
    valuations: int = 0
    valuation_date: str | None = None
    revenues: int = 0
    revenue_month: str | None = None
    quarterly: int = 0
    quarter: str | None = None
    errors: dict[str, str] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "valuations": self.valuations,
            "valuation_date": self.valuation_date,
            "revenues": self.revenues,
            "revenue_month": self.revenue_month,
            "quarterly": self.quarterly,
            "quarter": self.quarter,
            "errors": dict(self.errors),
        }


def _first(row: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in row:
            return row[key]
    return None


def _code(row: Mapping[str, Any]) -> str:
    return str(_first(row, _CODE_KEYS) or "").strip()


def _thousands(value: Any) -> int | None:
    """An amount published in thousands of NTD, in NTD."""
    number = parse_number(value)
    return None if number is None else int(round(number * 1000))


def parse_revenue_month(value: Any) -> date | None:
    """``11511`` (ROC year 115, month 11) -> 2026-11-01."""
    text = str(value or "").strip()
    if not text.isdigit() or len(text) < 4:
        return None
    year, month = int(text[:-2]) + 1911, int(text[-2:])
    if not 1 <= month <= 12:
        return None
    return date(year, month, 1)


def _roc_year(value: Any) -> int | None:
    text = str(value or "").strip()
    return int(text) + 1911 if text.isdigit() else None


def _quarter(value: Any) -> int | None:
    text = str(value or "").strip()
    return int(text) if text in {"1", "2", "3", "4"} else None


def _upsert(db: Session, model: Any, rows: list[dict[str, Any]], keys: Sequence[str]) -> None:
    if not rows:
        return
    insert = pg_insert if db.get_bind().dialect.name == "postgresql" else sqlite_insert
    columns = [c.name for c in model.__table__.columns if c.name not in keys]
    for start in range(0, len(rows), _UPSERT_CHUNK):
        statement = insert(model.__table__).values(rows[start:start + _UPSERT_CHUNK])
        db.execute(statement.on_conflict_do_update(
            index_elements=list(keys),
            set_={name: statement.excluded[name] for name in columns},
        ))


class TwOfficialFundamentalsService:
    def __init__(
        self,
        client: TwOfficialOpenApiClient,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._client = client
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def refresh(self, db: Session, source: str) -> tuple[FundamentalsImportResult, list[str]]:
        """Import one exchange's datasets; return the result and symbols whose fundamentals changed.

        A dataset that cannot be fetched is recorded in ``errors`` and skipped;
        a database error rolls back that dataset's rows and raises.
        """
        datasets = DATASETS[source]
        universe = tw_universe_by_code(db, _SUFFIX[source])
        result = FundamentalsImportResult(source=source)
        steps = (
            ("valuation", lambda: self._valuations(db, source, datasets, universe, result)),
            ("revenue", lambda: self._revenues(db, source, datasets, universe, result)),
            ("quarterly", lambda: self._quarterly(db, source, datasets, universe, result)),
        )
        for name, step in steps:
            try:
                step()
                db.commit()
            except OfficialApiError as exc:
                db.rollback()
                result.errors[name] = str(exc)
                logger.warning("TW official %s %s fetch failed: %s", source, name, exc)
            except Exception:
                db.rollback()
                raise
        changed: list[str] = []
        if result.valuations:
            changed = self._apply_valuations(db, sorted(universe.values()))
            db.commit()
        return result, changed

    def _valuations(self, db, source, datasets, universe, result) -> None:
        fetched = self._client.fetch(source, datasets.valuation)
        rows = []
        for raw in fetched.rows:
            symbol = universe.get(_code(raw))
            day = parse_roc_date(raw.get("Date"))
            if symbol is None or day is None:
                continue
            row = {"symbol": symbol, "date": day, "source": source,
                   "fetched_at": fetched.fetched_at, "dividend_per_share": None}
            for column, key in datasets.valuation_fields.items():
                value = parse_number(raw.get(key))
                # A P/E or P/B of zero is how loss-making rows are sometimes
                # published; it is no ratio.
                row[column] = None if column in ("pe_ratio", "pb_ratio") and value == 0 else value
            rows.append(row)
        _upsert(db, TwOfficialValuation, rows, ("symbol", "date"))
        result.valuations = len(rows)
        latest = max((r["date"] for r in rows), default=None)
        result.valuation_date = latest.isoformat() if latest else None

    def _revenues(self, db, source, datasets, universe, result) -> None:
        fetched = self._client.fetch(source, datasets.revenue, date_field="出表日期")
        rows = []
        for raw in fetched.rows:
            symbol = universe.get(_code(raw))
            month = parse_revenue_month(raw.get("資料年月"))
            if symbol is None or month is None:
                continue
            note = str(raw.get("備註") or "").strip()
            rows.append({
                "symbol": symbol, "period_month": month, "source": source,
                "revenue": _thousands(raw.get("營業收入-當月營收")),
                "revenue_prev_month": _thousands(raw.get("營業收入-上月營收")),
                "revenue_last_year": _thousands(raw.get("營業收入-去年當月營收")),
                "mom_pct": parse_number(raw.get("營業收入-上月比較增減(%)")),
                "yoy_pct": parse_number(raw.get("營業收入-去年同月增減(%)")),
                "ytd_revenue": _thousands(raw.get("累計營業收入-當月累計營收")),
                "ytd_revenue_last_year": _thousands(raw.get("累計營業收入-去年累計營收")),
                "ytd_yoy_pct": parse_number(raw.get("累計營業收入-前期比較增減(%)")),
                "note": None if note in ("", "-") else note[:500],
                "published_date": parse_roc_date(raw.get("出表日期")),
                "fetched_at": fetched.fetched_at,
            })
        _upsert(db, TwOfficialMonthlyRevenue, rows, ("symbol", "period_month"))
        result.revenues = len(rows)
        months = {r["period_month"] for r in rows}
        result.revenue_month = max(months).strftime("%Y-%m") if months else None

    def _quarterly(self, db, source, datasets, universe, result) -> None:
        # TWSE dates these files by 出表日期, TPEx by Date.
        published_field = "出表日期" if source == SOURCE_TWSE else "Date"
        eps_fetch = self._client.fetch(source, datasets.eps, date_field=published_field)
        income_fetch = self._client.fetch(source, datasets.income, date_field=published_field)
        by_key: dict[tuple[str, int, int], dict[str, Any]] = {}

        def entry(raw) -> dict[str, Any] | None:
            symbol = universe.get(_code(raw))
            year = _roc_year(_first(raw, _YEAR_KEYS))
            quarter = _quarter(_first(raw, _QUARTER_KEYS))
            if symbol is None or year is None or quarter is None:
                return None
            row = by_key.setdefault((symbol, year, quarter), {
                "symbol": symbol, "fiscal_year": year, "quarter": quarter, "basis": "ytd",
                "source": source, "revenue": None, "gross_profit": None,
                "operating_income": None, "non_operating_income": None, "net_income": None,
                "net_income_parent": None, "eps_basic": None, "published_date": None,
                "fetched_at": eps_fetch.fetched_at,
            })
            published = parse_roc_date(_first(raw, _PUBLISHED_KEYS))
            if published and (row["published_date"] is None or published > row["published_date"]):
                row["published_date"] = published
            return row

        for raw in eps_fetch.rows:
            row = entry(raw)
            if row is None:
                continue
            row["eps_basic"] = parse_number(_first(raw, ("基本每股盈餘(元)", "基本每股盈餘")))
            row["revenue"] = _thousands(raw.get("營業收入"))
            row["operating_income"] = _thousands(raw.get("營業利益"))
            row["non_operating_income"] = _thousands(raw.get("營業外收入及支出"))
            row["net_income"] = _thousands(raw.get("稅後淨利"))
        for raw in income_fetch.rows:
            row = entry(raw)
            if row is None:
                continue
            row["gross_profit"] = _thousands(raw.get("營業毛利（毛損）淨額"))
            row["net_income_parent"] = _thousands(raw.get("淨利（淨損）歸屬於母公司業主"))
            if row["revenue"] is None:
                row["revenue"] = _thousands(raw.get("營業收入"))
            if row["operating_income"] is None:
                row["operating_income"] = _thousands(raw.get("營業利益（損失）"))
            if row["net_income"] is None:
                row["net_income"] = _thousands(raw.get("本期淨利（淨損）"))
        rows = list(by_key.values())
        _upsert(db, TwOfficialQuarterlyFinancial, rows,
                ("symbol", "fiscal_year", "quarter", "basis"))
        result.quarterly = len(rows)
        periods = {(r["fiscal_year"], r["quarter"]) for r in rows}
        result.quarter = "%d-Q%d" % max(periods) if periods else None

    def _apply_valuations(self, db: Session, symbols: Iterable[str]) -> list[str]:
        """Write each symbol's latest valuation onto its stored fundamentals row."""
        valuations = latest_official_valuations(db, symbols)
        if not valuations:
            return []
        changed: list[str] = []
        records = db.query(StockFundamental).filter(
            StockFundamental.symbol.in_(list(valuations))
        )
        for record in records:
            payload: dict[str, Any] = {"field_provenance": dict(record.field_provenance or {})}
            apply_official_valuation(payload, valuations[record.symbol])
            apply_official_provenance(payload)
            before = (record.pe_ratio, record.price_to_book, record.dividend_yield,
                      record.field_provenance)
            record.pe_ratio = payload["pe_ratio"]
            record.price_to_book = payload["price_to_book"]
            record.dividend_yield = payload["dividend_yield"]
            record.field_provenance = payload["field_provenance"]
            if before != (record.pe_ratio, record.price_to_book, record.dividend_yield,
                          record.field_provenance):
                changed.append(record.symbol)
        return changed


def refresh_all(
    db_factory: Callable[[], Session],
    service: TwOfficialFundamentalsService,
    sources: Iterable[str] = (SOURCE_TPEX, SOURCE_TWSE),
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Refresh each exchange in its own session; return summaries and changed symbols."""
    summaries: dict[str, dict[str, Any]] = {}
    changed: list[str] = []
    for source in sources:
        db = db_factory()
        try:
            result, symbols = service.refresh(db, source)
        finally:
            db.close()
        summaries[source] = result.summary()
        changed.extend(symbols)
    return summaries, changed
