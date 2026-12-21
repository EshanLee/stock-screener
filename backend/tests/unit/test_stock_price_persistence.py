from __future__ import annotations

from datetime import date

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.stock import StockPrice
from app.services.stock_price_persistence import persist_stock_price_mappings

REPAIRED_DAY = date(2026, 9, 29)
LATEST_DAY = date(2026, 9, 30)


def _row(day, *, open_, high, low, close, adj_close, volume, symbol="SPY"):
    return {
        "symbol": symbol,
        "date": day,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "adj_close": adj_close,
        "volume": volume,
    }


def _session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[StockPrice.__table__])
    return sessionmaker(bind=engine)()


def _persist(db, rows):
    result = persist_stock_price_mappings(db, {"SPY": rows})
    db.commit()
    return result


def _stored(db, day):
    return db.query(StockPrice).filter(StockPrice.symbol == "SPY", StockPrice.date == day).one()


def test_next_fetch_heals_quote_repaired_bar_but_keeps_its_adj_close():
    db = _session()
    # Bar rebuilt from the v7 quote after Yahoo's history dropped the session.
    _persist(db, [_row(REPAIRED_DAY, open_=766.83, high=766.95, low=762.35, close=764.2, adj_close=761.0, volume=36_577_604)])

    result = _persist(
        db,
        [
            # Yahoo's official bar: same close (float32 noise), different O/H/L/V.
            _row(REPAIRED_DAY, open_=766.8, high=767.0, low=762.3, close=764.2000122, adj_close=762.5, volume=37_250_900),
            _row(LATEST_DAY, open_=764.0, high=766.0, low=761.0, close=765.0, adj_close=765.0, volume=40_000_000),
        ],
    )

    healed = _stored(db, REPAIRED_DAY)
    assert result == {"inserted": 1, "updated": 1}
    assert (healed.open, healed.high, healed.low, healed.volume) == (766.8, 767.0, 762.3, 37_250_900)
    assert healed.adj_close == 761.0  # adjustment basis untouched: no splice


def test_back_adjusted_older_bar_is_not_spliced():
    db = _session()
    _persist(db, [_row(REPAIRED_DAY, open_=100.0, high=101.0, low=99.0, close=100.0, adj_close=100.0, volume=10)])

    # A 2:1 split halves the refetched history; the replacement path owns that.
    _persist(
        db,
        [
            _row(REPAIRED_DAY, open_=50.0, high=50.5, low=49.5, close=50.0, adj_close=50.0, volume=20),
            _row(LATEST_DAY, open_=51.0, high=52.0, low=50.0, close=51.0, adj_close=51.0, volume=20),
        ],
    )

    assert _stored(db, REPAIRED_DAY).close == 100.0


def test_identical_older_bar_is_not_rewritten():
    db = _session()
    bar = _row(REPAIRED_DAY, open_=766.8, high=767.0, low=762.3, close=764.2, adj_close=762.5, volume=37_250_900)
    _persist(db, [bar])

    result = _persist(
        db,
        [bar, _row(LATEST_DAY, open_=764.0, high=766.0, low=761.0, close=765.0, adj_close=765.0, volume=1)],
    )

    assert result == {"inserted": 1, "updated": 0}


def test_latest_bar_update_rewrites_only_that_symbol_and_date():
    db = _session()
    spy = _row(LATEST_DAY, open_=1.0, high=2.0, low=0.5, close=1.5, adj_close=1.5, volume=1)
    qqq = _row(LATEST_DAY, open_=9.0, high=9.0, low=9.0, close=9.0, adj_close=9.0, volume=9, symbol="QQQ")
    persist_stock_price_mappings(db, {"SPY": [spy], "QQQ": [qqq]})
    db.commit()

    result = _persist(db, [{**spy, "close": 1.7, "adj_close": 1.7}])

    assert result == {"inserted": 0, "updated": 1}
    assert (_stored(db, LATEST_DAY).close, _stored(db, LATEST_DAY).adj_close) == (1.7, 1.7)
    assert db.query(StockPrice.close).filter(StockPrice.symbol == "QQQ").scalar() == 9.0


def test_stock_price_declares_no_index_duplicating_the_primary_key():
    # #426: the (symbol, date) primary key already indexes the pair; no migration
    # creates idx_symbol_date, so create_all/autogenerate must not add it.
    assert [index.name for index in StockPrice.__table__.indexes
            if [c.name for c in index.columns] == ["symbol", "date"]] == []


def test_refetch_keeps_official_bars_on_latest_update_and_heal():
    from app.services.stock_price_persistence import OFFICIAL_PRICE_SOURCES

    db = _session()
    official = dict(open_=100.0, high=102.0, low=99.0, close=101.0, adj_close=101.0, volume=5_000)
    _persist(db, [_row(REPAIRED_DAY, **official), _row(LATEST_DAY, **official)])
    for day in (REPAIRED_DAY, LATEST_DAY):
        _stored(db, day).source = "twse_openapi"
    db.commit()

    # A Yahoo refetch: same close (the heal path) and a new latest bar value.
    yahoo = dict(open_=100.5, high=102.0, low=99.0, close=101.0, adj_close=101.0, volume=4_900)
    result = _persist(db, [_row(REPAIRED_DAY, **yahoo), _row(LATEST_DAY, **yahoo)])

    assert result == {"inserted": 0, "updated": 0}
    for day in (REPAIRED_DAY, LATEST_DAY):
        stored = _stored(db, day)
        assert (stored.open, stored.volume, stored.source) == (100.0, 5_000, "twse_openapi")
    assert OFFICIAL_PRICE_SOURCES == {"twse_openapi", "tpex_openapi"}


def test_official_rows_may_replace_official_rows():
    db = _session()
    base = dict(open_=100.0, high=102.0, low=99.0, close=101.0, adj_close=101.0, volume=5_000)
    _persist(db, [_row(LATEST_DAY, **base)])
    _stored(db, LATEST_DAY).source = "tpex_openapi"
    db.commit()

    row = _row(LATEST_DAY, **{**base, "volume": 6_000})
    row["source"] = "tpex_openapi"
    assert _persist(db, [row]) == {"inserted": 0, "updated": 1}
    assert _stored(db, LATEST_DAY).volume == 6_000


def test_unmarked_latest_bar_is_still_replaced():
    db = _session()
    base = dict(open_=100.0, high=102.0, low=99.0, close=101.0, adj_close=101.0, volume=5_000)
    _persist(db, [_row(LATEST_DAY, **base)])
    assert _persist(db, [_row(LATEST_DAY, **{**base, "close": 101.5})]) == {"inserted": 0, "updated": 1}
    assert _stored(db, LATEST_DAY).close == 101.5


def test_single_symbol_store_keeps_an_official_latest_bar():
    import pandas as pd

    from app.services.price_cache_service import PriceCacheService

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[StockPrice.__table__])
    factory = sessionmaker(bind=engine)
    db = factory()
    db.add(StockPrice(symbol="2330.TW", date=LATEST_DAY, open=10.0, high=11.0, low=9.0,
                      close=10.5, adj_close=10.5, volume=1_000, source="twse_openapi"))
    db.commit()
    service = PriceCacheService(redis_client=None, session_factory=factory)
    service.retire_prior_volume = lambda symbols: None

    frame = pd.DataFrame(
        {"Open": [9.0, 10.1], "High": [10.0, 11.0], "Low": [8.5, 9.0], "Close": [9.5, 10.5],
         "Adj Close": [9.5, 10.5], "Volume": [800, 900]},
        index=pd.DatetimeIndex([REPAIRED_DAY, LATEST_DAY], name="Date"),
    )
    assert service._store_in_database("2330.TW", frame) is True

    check = factory()
    latest = check.get(StockPrice, ("2330.TW", LATEST_DAY))
    assert (latest.open, latest.volume, latest.source) == (10.0, 1_000, "twse_openapi")
    assert check.get(StockPrice, ("2330.TW", REPAIRED_DAY)).source is None
