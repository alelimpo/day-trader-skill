import datetime as dt
from decimal import Decimal

import pytest

from bridge.market import calendar
from bridge.market.calendar import ROME, Phase
from bridge.market.ticksize import band_for_adnt, is_on_tick, round_to_tick, tick_size


def T(h, m, s=0, day=dt.date(2026, 12, 2)):
    return dt.datetime.combine(day, dt.time(h, m, s), tzinfo=ROME)


@pytest.mark.parametrize("adnt,band", [(0, 1), (9.9, 1), (10, 2), (599, 3), (600, 4), (8999, 5), (9000, 6), (50000, 6)])
def test_band_for_adnt(adnt, band):
    assert band_for_adnt(adnt) == band


@pytest.mark.parametrize("price,band,tick", [
    ("14.236", 6, "0.002"),   # ENI-like, fascia piu' liquida
    ("14.236", 1, "0.1"),
    ("0.95", 6, "0.0001"),
    ("1", 6, "0.0002"),       # il limite inferiore appartiene alla riga superiore
    ("9.999", 6, "0.001"),
    ("50000", 1, "500"),
])
def test_tick_size(price, band, tick):
    assert tick_size(Decimal(price), band) == Decimal(tick)


def test_is_on_tick_and_rounding():
    assert is_on_tick("14.236", 6)
    assert not is_on_tick("14.237", 6)
    assert round_to_tick("14.237", 6, "down") == Decimal("14.236")
    assert round_to_tick("14.237", 6, "up") == Decimal("14.238")
    assert round_to_tick(14.2371, 6) == Decimal("14.238")
    # attraversa il confine 10: tick 0,002 sopra, 0,001 sotto
    assert round_to_tick("10.0005", 6, "down") == Decimal("10.000")
    assert is_on_tick(round_to_tick("9.9996", 6, "up"), 6)


def test_easter_and_holidays():
    assert calendar.easter(2026) == dt.date(2026, 4, 5)
    assert calendar.easter(2027) == dt.date(2027, 3, 28)
    h = calendar.holidays(2026)
    assert dt.date(2026, 4, 3) in h and dt.date(2026, 4, 6) in h
    assert not calendar.is_trading_day(dt.date(2026, 12, 24))
    assert not calendar.is_trading_day(dt.date(2026, 12, 5))   # sabato
    assert calendar.is_trading_day(dt.date(2026, 12, 2))


@pytest.mark.parametrize("when,ph", [
    (T(7, 0), Phase.CLOSED),
    (T(8, 30), Phase.OPENING_AUCTION),
    (T(9, 0, 15), Phase.OPENING_AUCTION),   # fine casuale dell'asta
    (T(9, 0, 31), Phase.CONTINUOUS),
    (T(17, 29, 59), Phase.CONTINUOUS),
    (T(17, 30), Phase.CLOSING_AUCTION),
    (T(17, 37), Phase.TRADING_AT_LAST),
    (T(18, 0), Phase.CLOSED),
])
def test_phases_mta(when, ph):
    assert calendar.phase(when, "MTA") is ph


def test_etf_opens_later():
    assert calendar.phase(T(9, 2), "ETF") is Phase.OPENING_AUCTION
    assert calendar.phase(T(9, 5), "ETF") is Phase.CONTINUOUS


def test_phase_uses_rome_time_from_utc():
    utc = dt.datetime(2026, 7, 1, 7, 30, tzinfo=dt.timezone.utc)   # 09:30 in estate
    assert calendar.phase(utc) is Phase.CONTINUOUS


def test_naive_datetime_rejected():
    with pytest.raises(ValueError):
        calendar.phase(dt.datetime(2026, 12, 2, 10, 0))
