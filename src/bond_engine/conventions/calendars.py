from __future__ import annotations

import calendar
from datetime import date, timedelta
from decimal import Decimal

from bond_engine._core import day_count_fraction as _rust_dcf
from bond_engine._core import day_count_fraction_decimal as _rust_dcf_dec
from bond_engine.domain.models import (
    BusinessDayConvention,
    CalendarName,
    DayCountConvention,
)

# Representative fixed + statutory market holidays (2023-2028) for RBI Mumbai, US SIFMA, TARGET2
_INDIA_RBI_HOLIDAYS: frozenset[tuple[int, int]] = frozenset(
    {
        (1, 26),  # Republic Day
        (5, 1),  # Maharashtra Day
        (8, 15),  # Independence Day
        (10, 2),  # Gandhi Jayanti
        (12, 25),  # Christmas
    }
)
_INDIA_SPECIFIC_DATES: frozenset[date] = frozenset(
    {
        date(2024, 3, 25),
        date(2024, 3, 29),
        date(2024, 4, 11),
        date(2024, 11, 1),
        date(2025, 3, 14),
        date(2025, 3, 31),
        date(2025, 4, 18),
        date(2025, 10, 21),
        date(2026, 3, 4),
        date(2026, 3, 20),
        date(2026, 4, 3),
        date(2026, 11, 9),
    }
)

_US_SIFMA_HOLIDAYS: frozenset[tuple[int, int]] = frozenset(
    {
        (1, 1),  # New Year's Day
        (6, 19),  # Juneteenth
        (7, 4),  # Independence Day
        (11, 11),  # Veterans Day
        (12, 25),  # Christmas
    }
)

_TARGET2_HOLIDAYS: frozenset[tuple[int, int]] = frozenset(
    {
        (1, 1),
        (5, 1),
        (12, 25),
        (12, 26),
    }
)


def is_business_day(d: date, cal: CalendarName) -> bool:
    if d.weekday() >= 5:  # Saturday=5, Sunday=6
        return False
    if cal == CalendarName.WEEKEND_ONLY:
        return True
    md = (d.month, d.day)
    if cal == CalendarName.INDIA_RBI:
        return md not in _INDIA_RBI_HOLIDAYS and d not in _INDIA_SPECIFIC_DATES
    if cal == CalendarName.US_SIFMA:
        return md not in _US_SIFMA_HOLIDAYS
    if cal == CalendarName.TARGET2:
        return md not in _TARGET2_HOLIDAYS
    return True


def adjust_date(
    d: date,
    bdc: BusinessDayConvention,
    cal: CalendarName,
    *,
    is_maturity: bool = False,
) -> date:
    """Applies business-day roll convention, including SEBI asymmetric coupon/maturity rule."""
    if bdc == BusinessDayConvention.UNADJUSTED:
        return d

    effective_bdc = bdc
    if bdc == BusinessDayConvention.SEBI_NCD:
        effective_bdc = BusinessDayConvention.PRECEDING if is_maturity else BusinessDayConvention.FOLLOWING

    if effective_bdc == BusinessDayConvention.FOLLOWING:
        cur = d
        while not is_business_day(cur, cal):
            cur += timedelta(days=1)
        return cur

    if effective_bdc == BusinessDayConvention.PRECEDING:
        cur = d
        while not is_business_day(cur, cal):
            cur -= timedelta(days=1)
        return cur

    if effective_bdc == BusinessDayConvention.MODIFIED_FOLLOWING:
        cur = d
        while not is_business_day(cur, cal):
            cur += timedelta(days=1)
        if cur.month != d.month:
            cur = d
            while not is_business_day(cur, cal):
                cur -= timedelta(days=1)
        return cur

    return d


def advance_business_days(d: date, n: int, cal: CalendarName) -> date:
    if n == 0:
        return adjust_date(d, BusinessDayConvention.FOLLOWING, cal)
    step = 1 if n > 0 else -1
    remaining = abs(n)
    cur = d
    while remaining > 0:
        cur += timedelta(days=step)
        if is_business_day(cur, cal):
            remaining -= 1
    return cur


def add_months(d: date, months: int, *, end_of_month: bool = False) -> date:
    """Adds (or subtracts) calendar months cleanly with optional sticky End-Of-Month."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_idx = divmod(total_months, 12)
    month = month_idx + 1
    last_day = calendar.monthrange(year, month)[1]
    if end_of_month and d.day == calendar.monthrange(d.year, d.month)[1]:
        day = last_day
    else:
        day = min(d.day, last_day)
    return date(year, month, day)


def year_fraction(
    d1: date,
    d2: date,
    convention: DayCountConvention,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int = 2,
) -> float:
    rs = ref_start or d1
    re = ref_end or d2
    return float(
        _rust_dcf(
            convention.rust_code,
            d1.year,
            d1.month,
            d1.day,
            d2.year,
            d2.month,
            d2.day,
            rs.year,
            rs.month,
            rs.day,
            re.year,
            re.month,
            re.day,
            max(freq, 1),
        )
    )


def year_fraction_decimal(
    d1: date,
    d2: date,
    convention: DayCountConvention,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int = 2,
) -> Decimal:
    rs = ref_start or d1
    re = ref_end or d2
    s = _rust_dcf_dec(
        convention.rust_code,
        d1.year,
        d1.month,
        d1.day,
        d2.year,
        d2.month,
        d2.day,
        rs.year,
        rs.month,
        rs.day,
        re.year,
        re.month,
        re.day,
        max(freq, 1),
    )
    return Decimal(s)
