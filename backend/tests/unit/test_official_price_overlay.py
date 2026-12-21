from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.stock import StockPrice
from app.services.official_price_overlay import overlay_official_bars

D1, D2 = date(2026, 12, 17), date(2026, 12, 18)


def _factory():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[StockPrice.__table__])
    factory = sessionmaker(bind=engine)
    db = factory()
    db.add_all([
        StockPrice(symbol="2330.TW", date=D2, open=2155, high=2165, low=2105, close=2125,
                   adj_close=2125, volume=54_350_348, source="twse_openapi"),
        StockPrice(symbol="2330.TW", date=D1, open=1, high=1, low=1, close=1,
                   adj_close=1, volume=1, source=None),
        StockPrice(symbol="AAPL", date=D2, open=1, high=1, low=1, close=1,
                   adj_close=1, volume=1, source="twse_openapi"),
    ])
    db.commit()
    db.close()
    return factory


def _frame(dates, close=2125.0, adj=2000.0, volume=48_984_013, as_column=False):
    data = {"Open": [2155.0] * len(dates), "High": [2165.0] * len(dates),
            "Low": [2105.0] * len(dates), "Close": [close] * len(dates),
            "Adj Close": [adj] * len(dates), "Volume": [volume] * len(dates)}
    if as_column:
        return pd.DataFrame({"Date": pd.to_datetime(dates), **data})
    return pd.DataFrame(data, index=pd.DatetimeIndex(dates, name="Date"))


@pytest.mark.parametrize("as_column", [False, True])
def test_official_session_replaces_fetched_values(as_column):
    fetched = _frame([D1, D2], close=2120.0, adj=2120.0 * 0.9, as_column=as_column)
    out = overlay_official_bars(_factory(), {"2330.TW": fetched})["2330.TW"]

    last = out.iloc[-1]
    assert (last["Close"], last["Volume"]) == (2125, 54_350_348)
    assert last["Adj Close"] == pytest.approx(2125 * 0.9)
    assert out.iloc[0]["Close"] == 2120.0          # unofficial row left as fetched
    assert fetched.iloc[-1]["Volume"] == 48_984_013  # input frame not mutated


def test_other_markets_and_unmatched_frames_are_untouched():
    us = _frame([D2])
    tw_other_day = _frame([date(2026, 12, 16)])
    out = overlay_official_bars(_factory(), {"AAPL": us, "2330.TW": tw_other_day})
    assert out["AAPL"] is us
    assert out["2330.TW"] is tw_other_day


def test_no_query_without_official_suffixes():
    def factory():
        raise AssertionError("no database read expected")
    frames = {"AAPL": _frame([D2])}
    assert overlay_official_bars(factory, frames) == frames


def test_database_error_leaves_frames_as_fetched():
    class Broken:
        def query(self, *args):
            raise OperationalError("select", {}, Exception("down"))

        def close(self):
            pass

    frame = _frame([D2])
    assert overlay_official_bars(Broken, {"2330.TW": frame})["2330.TW"] is frame


class _Pipe:
    def __init__(self, store):
        self.store, self.ops = store, []

    def setex(self, key, ttl, value):
        self.ops.append((key, value))
        return self

    def execute(self):
        for key, value in self.ops:
            self.store[key] = value
        return [True] * len(self.ops)


class _Redis:
    def __init__(self):
        self.store = {}

    def pipeline(self, *args, **kwargs):
        return _Pipe(self.store)

    def ping(self):
        return True


def test_cache_write_of_fetched_frames_carries_the_official_bar():
    from app.services.cache.redis_codec import decode_frame
    from app.services.price_cache_service import PriceCacheService

    service = PriceCacheService(redis_client=_Redis(), session_factory=_factory())
    days = pd.bdate_range(end=pd.Timestamp(D2), periods=400)
    fetched = _frame(list(days.date), volume=48_984_013)

    written = service._pipeline_frames({"2330.TW": fetched}, period="2y", from_database=False)

    assert written == 1
    cached = decode_frame(service._redis_client.store[service._redis_recent_key("2330.TW")])
    assert cached.iloc[-1]["Volume"] == 54_350_348
    assert cached.iloc[-2]["Volume"] == 48_984_013
