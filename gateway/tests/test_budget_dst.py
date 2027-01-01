from datetime import datetime, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

from gateway.budget import _seconds_until_midnight_london, start_of_day_london_utc
from gateway.pricing import cost_pence, estimate_cost_pence, is_simulated_price

LONDON = ZoneInfo("Europe/London")


def test_local_alias_free_and_simulated_alias_priced():
    assert is_simulated_price("local-llama3") is False
    assert is_simulated_price("local-llama3-simulated") is True
    assert cost_pence("local-llama3", 1000, 1000) == Decimal("0.0000")
    assert cost_pence("ollama/llama3.2:3b", 1000, 1000) == Decimal("0.0000")
    # 1.00 p/1k input + 2.00 p/1k output
    assert cost_pence("local-llama3-simulated", 250, 100) == Decimal("0.4500")
    assert cost_pence("local-llama3-simulated", 36, 2) == Decimal("0.0400")
    assert estimate_cost_pence("local-llama3-simulated", 10, 64) == Decimal("0.1380")
    assert cost_pence("unknown-model", 500, 500) == Decimal("0")


def test_london_midnight_start_utc_regular_days():
    # Winter (GMT == UTC)
    winter = datetime(2026, 1, 15, 14, 30, tzinfo=timezone.utc)
    assert start_of_day_london_utc(winter) == datetime(2026, 1, 15, 0, 0, tzinfo=timezone.utc)

    # Summer (BST == UTC+1)
    summer = datetime(2026, 7, 15, 14, 30, tzinfo=timezone.utc)
    assert start_of_day_london_utc(summer) == datetime(2026, 7, 14, 23, 0, tzinfo=timezone.utc)

    # 23:30 UTC in summer is already the next London calendar day (00:30 BST)
    late_summer = datetime(2026, 7, 15, 23, 30, tzinfo=timezone.utc)
    assert start_of_day_london_utc(late_summer) == datetime(2026, 7, 15, 23, 0, tzinfo=timezone.utc)


def test_london_dst_spring_forward_23h_day():
    # 2026-03-29: UK clocks spring forward at 01:00 UTC (01:00 GMT -> 02:00 BST).
    # That London calendar day is only 23 hours long (82800 seconds).
    start = datetime(2026, 3, 29, 0, 0, tzinfo=LONDON)
    assert start_of_day_london_utc(start) == datetime(2026, 3, 29, 0, 0, tzinfo=timezone.utc)
    assert _seconds_until_midnight_london(start) == 23 * 3600

    # At 23:30 UTC on 2026-03-29 it is 2026-03-30 00:30 BST.
    after_midnight = datetime(2026, 3, 29, 23, 30, tzinfo=timezone.utc)
    assert start_of_day_london_utc(after_midnight) == datetime(2026, 3, 29, 23, 0, tzinfo=timezone.utc)


def test_london_dst_fall_back_25h_day():
    # 2026-10-25: UK clocks fall back at 01:00 UTC (02:00 BST -> 01:00 GMT).
    # That London calendar day is 25 hours long (90000 seconds).
    start = datetime(2026, 10, 25, 0, 0, tzinfo=LONDON)
    assert start_of_day_london_utc(start) == datetime(2026, 10, 24, 23, 0, tzinfo=timezone.utc)
    assert _seconds_until_midnight_london(start) == 25 * 3600

    # At 23:30 UTC on 2026-10-25 it is still 2026-10-25 23:30 GMT.
    before_midnight = datetime(2026, 10, 25, 23, 30, tzinfo=timezone.utc)
    assert start_of_day_london_utc(before_midnight) == datetime(2026, 10, 24, 23, 0, tzinfo=timezone.utc)
    assert _seconds_until_midnight_london(before_midnight) == 1800
