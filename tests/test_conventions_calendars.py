from datetime import date

import pytest

from bond_engine.conventions.calendars import (
    add_months,
    adjust_date,
    advance_business_days,
    is_business_day,
    year_fraction,
    year_fraction_decimal,
)
from bond_engine.domain.models import (
    BusinessDayConvention,
    CalendarName,
    DayCountConvention,
)


def test_leap_year_and_century_non_leap_year() -> None:
    assert add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)
    assert add_months(date(2024, 2, 29), 48, end_of_month=True) == date(2028, 2, 29)
    # 2100 is NOT a leap year
    assert add_months(date(2096, 2, 29), 48, end_of_month=True) == date(2100, 2, 28)
    # Sticky EOM: 2024-02-29 + 6 months -> 2024-08-31
    assert add_months(date(2024, 2, 29), 6, end_of_month=True) == date(2024, 8, 31)


def test_sebi_act_act_vs_isda_across_feb29() -> None:
    # 2023-10-15 -> 2024-04-15 is 183 days spanning 2024-02-29
    sebi = year_fraction(
        date(2023, 10, 15),
        date(2024, 4, 15),
        DayCountConvention.ACT_ACT_SEBI,
        ref_start=date(2023, 10, 15),
        ref_end=date(2024, 10, 15),
        freq=2,
    )
    isda = year_fraction(
        date(2023, 10, 15),
        date(2024, 4, 15),
        DayCountConvention.ACT_ACT_ISDA,
    )
    assert sebi == pytest.approx(183.0 / 366.0, abs=1e-14)
    assert isda == pytest.approx(78.0 / 365.0 + 105.0 / 366.0, abs=1e-14)
    assert abs(sebi - isda) > 5e-4


def test_sebi_asymmetric_coupon_vs_maturity_roll() -> None:
    # 2026-08-15 is Saturday AND India Independence Day
    hol = date(2026, 8, 15)
    assert not is_business_day(hol, CalendarName.INDIA_RBI)
    # Coupon rolls Following -> Monday 2026-08-17
    assert adjust_date(
        hol, BusinessDayConvention.SEBI_NCD, CalendarName.INDIA_RBI, is_maturity=False
    ) == date(2026, 8, 17)
    # Maturity redemption rolls Preceding -> Friday 2026-08-14
    assert adjust_date(hol, BusinessDayConvention.SEBI_NCD, CalendarName.INDIA_RBI, is_maturity=True) == date(
        2026, 8, 14
    )


def test_all_seven_day_count_conventions_and_decimal_parity() -> None:
    d1, d2 = date(2024, 1, 31), date(2024, 7, 31)
    expected = {
        DayCountConvention.ACT_365_FIXED: 182.0 / 365.0,
        DayCountConvention.ACT_360: 182.0 / 360.0,
        DayCountConvention.ACT_ACT_ISDA: 182.0 / 366.0,
        DayCountConvention.ACT_ACT_ICMA: 0.5,
        DayCountConvention.ACT_ACT_SEBI: 182.0 / 366.0,
        DayCountConvention.THIRTY_360_US: 180.0 / 360.0,
        DayCountConvention.THIRTY_E_360: 180.0 / 360.0,
    }
    for conv, val in expected.items():
        f_val = year_fraction(d1, d2, conv, ref_start=d1, ref_end=d2, freq=2)
        d_val = year_fraction_decimal(d1, d2, conv, ref_start=d1, ref_end=d2, freq=2)
        assert f_val == pytest.approx(val, abs=1e-13)
        assert float(d_val) == pytest.approx(f_val, abs=1e-13)


def test_settlement_lag_business_days() -> None:
    # Friday 2026-12-04 + T+1 business day -> Monday 2026-12-07
    assert advance_business_days(date(2026, 12, 4), 1, CalendarName.INDIA_RBI) == date(2026, 12, 7)
