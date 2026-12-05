from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from bond_engine.conventions.calendars import (
    add_months,
    adjust_date,
    advance_business_days,
    year_fraction,
    year_fraction_decimal,
)
from bond_engine.curves.term_structure import DiscountCurve
from bond_engine.domain.models import (
    BondTermSheet,
    BondValidationError,
    CashFlow,
    CashFlowSchedule,
    DayCountConvention,
    StubType,
)


def _icma_quasi_boundaries(
    p_start: date,
    p_end: date,
    step_months: int,
    *,
    is_front: bool,
    end_of_month: bool,
) -> list[date]:
    """Builds notional ICMA Rule 251 quasi-coupon reference boundaries covering [p_start, p_end]."""
    if is_front:
        rev = [p_end]
        k = 1
        while True:
            q = add_months(p_end, -k * step_months, end_of_month=end_of_month)
            rev.append(q)
            if q <= p_start:
                break
            k += 1
        return list(reversed(rev))
    fwd = [p_start]
    k = 1
    while True:
        q = add_months(p_start, k * step_months, end_of_month=end_of_month)
        fwd.append(q)
        if q >= p_end:
            break
        k += 1
    return fwd


def _period_year_fraction(
    d1: date,
    d2: date,
    term: BondTermSheet,
    *,
    p_start: date,
    p_end: date,
    ref_start: date,
    ref_end: date,
    freq: int,
    step_months: int,
    is_front: bool,
    is_long_stub: bool,
) -> float:
    if d2 <= d1:
        return 0.0
    if term.day_count == DayCountConvention.ACT_ACT_ICMA and is_long_stub:
        bounds = _icma_quasi_boundaries(
            p_start,
            p_end,
            step_months,
            is_front=is_front,
            end_of_month=term.end_of_month,
        )
        total = 0.0
        for q0, q1 in zip(bounds[:-1], bounds[1:], strict=True):
            seg_start = max(d1, q0)
            seg_end = min(d2, q1)
            if seg_end > seg_start:
                total += year_fraction(
                    seg_start,
                    seg_end,
                    DayCountConvention.ACT_ACT_ICMA,
                    ref_start=q0,
                    ref_end=q1,
                    freq=freq,
                )
        return total
    return year_fraction(
        d1,
        d2,
        term.day_count,
        ref_start=ref_start,
        ref_end=ref_end,
        freq=freq,
    )


def _period_year_fraction_decimal(
    d1: date,
    d2: date,
    term: BondTermSheet,
    *,
    p_start: date,
    p_end: date,
    ref_start: date,
    ref_end: date,
    freq: int,
    step_months: int,
    is_front: bool,
    is_long_stub: bool,
) -> Decimal:
    if d2 <= d1:
        return Decimal("0")
    if term.day_count == DayCountConvention.ACT_ACT_ICMA and is_long_stub:
        bounds = _icma_quasi_boundaries(
            p_start,
            p_end,
            step_months,
            is_front=is_front,
            end_of_month=term.end_of_month,
        )
        total = Decimal("0")
        for q0, q1 in zip(bounds[:-1], bounds[1:], strict=True):
            seg_start = max(d1, q0)
            seg_end = min(d2, q1)
            if seg_end > seg_start:
                total += year_fraction_decimal(
                    seg_start,
                    seg_end,
                    DayCountConvention.ACT_ACT_ICMA,
                    ref_start=q0,
                    ref_end=q1,
                    freq=freq,
                )
        return total
    return year_fraction_decimal(
        d1,
        d2,
        term.day_count,
        ref_start=ref_start,
        ref_end=ref_end,
        freq=freq,
    )


def _generate_unadjusted_periods(
    term: BondTermSheet,
) -> list[tuple[date, date, date, date, bool, bool]]:
    """
    Generates `(accrual_start, accrual_end, ref_start, ref_end, is_front, is_long_stub)`
    unadjusted regular/stub periods, supporting `first_coupon_date` and `penultimate_coupon_date`.
    """
    start = term.dated_date or term.issue_date
    end = term.maturity_date

    if term.frequency == 0:
        return [(start, end, start, end, False, False)]

    step_months = 12 // term.frequency
    schedule_dates: list[date]

    if (
        term.first_coupon_date is not None
        and term.penultimate_coupon_date is not None
        and term.first_coupon_date <= term.penultimate_coupon_date
    ):
        dates = [start, term.first_coupon_date]
        k = 1
        while True:
            nxt = add_months(term.first_coupon_date, k * step_months, end_of_month=term.end_of_month)
            if nxt >= term.penultimate_coupon_date:
                if dates[-1] != term.penultimate_coupon_date:
                    dates.append(term.penultimate_coupon_date)
                break
            dates.append(nxt)
            k += 1
        if dates[-1] != end:
            dates.append(end)
        schedule_dates = dates
    elif term.first_coupon_date is not None and term.first_coupon_date != end:
        dates = [start, term.first_coupon_date]
        k = 1
        while True:
            nxt = add_months(term.first_coupon_date, k * step_months, end_of_month=term.end_of_month)
            if nxt >= end:
                dates.append(end)
                break
            dates.append(nxt)
            k += 1
        schedule_dates = dates
    elif term.penultimate_coupon_date is not None:
        # Anchor regular schedule backward from penultimate_coupon_date, then append maturity back stub
        rev = [term.penultimate_coupon_date]
        k = 1
        while True:
            prev = add_months(
                term.penultimate_coupon_date,
                -k * step_months,
                end_of_month=term.end_of_month,
            )
            if prev <= start:
                if prev == start:
                    rev.append(start)
                elif term.stub_type == StubType.LONG_FRONT and len(rev) >= 2:
                    rev[-1] = start
                else:
                    rev.append(start)
                break
            rev.append(prev)
            k += 1
        schedule_dates = list(reversed(rev))
        if schedule_dates[-1] != end:
            schedule_dates.append(end)
    elif term.stub_type in (StubType.SHORT_BACK, StubType.LONG_BACK):
        # Forward generation from start
        dates = [start]
        k = 1
        while True:
            nxt = add_months(start, k * step_months, end_of_month=term.end_of_month)
            if nxt >= end:
                if dates[-1] != end:
                    if term.stub_type == StubType.LONG_BACK and len(dates) >= 2 and nxt != end:
                        dates[-1] = end
                    else:
                        dates.append(end)
                break
            dates.append(nxt)
            k += 1
        schedule_dates = dates
    else:
        # Standard backward generation from maturity
        rev = [end]
        k = 1
        while True:
            prev = add_months(end, -k * step_months, end_of_month=term.end_of_month)
            if prev <= start:
                if prev == start:
                    rev.append(start)
                elif term.stub_type == StubType.LONG_FRONT and len(rev) >= 2:
                    rev[-1] = start
                else:
                    rev.append(start)
                break
            rev.append(prev)
            k += 1
        schedule_dates = list(reversed(rev))

    periods: list[tuple[date, date, date, date, bool, bool]] = []
    for i in range(len(schedule_dates) - 1):
        p_start, p_end = schedule_dates[i], schedule_dates[i + 1]
        is_regular = add_months(p_start, step_months, end_of_month=term.end_of_month) == p_end
        is_front = i == 0
        is_long_stub = False
        if term.day_count == DayCountConvention.ACT_ACT_SEBI:
            # SEBI annual window ending on coupon/anniversary date for Feb-29 check
            ref_end = p_end
            ref_start = add_months(p_end, -12, end_of_month=term.end_of_month)
        elif is_regular:
            ref_start, ref_end = p_start, p_end
        elif is_front:
            # Front stub notional reference period anchored backward from p_end
            ref_end = p_end
            ref_start = add_months(p_end, -step_months, end_of_month=term.end_of_month)
            is_long_stub = p_start < ref_start
        else:
            # Back stub notional reference period anchored forward from p_start
            ref_start = p_start
            ref_end = add_months(p_start, step_months, end_of_month=term.end_of_month)
            is_long_stub = p_end > ref_end
        periods.append((p_start, p_end, ref_start, ref_end, is_front, is_long_stub))
    return periods


def _coupon_rate_for_date(term: BondTermSheet, accrual_start: date) -> float:
    rate = term.coupon_rate
    for step in term.step_coupons:
        if accrual_start >= step.effective_date:
            rate = step.coupon_rate
    return rate


def build_cash_flow_schedule(
    term: BondTermSheet,
    valuation_date: date,
    *,
    settlement_date: date | None = None,
    index_curve: DiscountCurve | None = None,
) -> CashFlowSchedule:
    """Compiles full deterministic cash-flow schedule, accrued interest, and settlement times."""
    settle = settlement_date or advance_business_days(valuation_date, term.settlement_lag_days, term.calendar)
    if settle >= term.maturity_date:
        raise BondValidationError(
            f"{term.bond_id}: settlement_date ({settle}) must precede maturity ({term.maturity_date})"
        )

    raw_periods = _generate_unadjusted_periods(term)
    freq = max(term.frequency, 1)
    step_months = 12 // freq if term.frequency > 0 else 12

    # Precompute amortization events mapped to scheduled end dates (or separate events)
    amort_map: dict[date, float] = {}
    if term.amortization_schedule:
        for entry in term.amortization_schedule:
            amort_map[entry.payment_date] = (
                amort_map.get(entry.payment_date, 0.0) + entry.principal_fraction * term.face_value
            )
    else:
        amort_map[term.maturity_date] = term.face_value

    outstanding = term.face_value
    cash_flows: list[CashFlow] = []
    accrued_float = 0.0
    accrued_dec = Decimal("0")
    ex_dividend_flag = False

    n_periods = len(raw_periods)
    for idx, (u_start, u_end, ref_start, ref_end, is_front, is_long_stub) in enumerate(raw_periods):
        is_last = idx == n_periods - 1
        pay_date = adjust_date(
            u_end,
            term.business_day_convention,
            term.calendar,
            is_maturity=is_last,
        )
        acc_start = (
            adjust_date(u_start, term.business_day_convention, term.calendar, is_maturity=False)
            if term.accrual_adjusted
            else u_start
        )
        acc_end = (
            adjust_date(u_end, term.business_day_convention, term.calendar, is_maturity=is_last)
            if term.accrual_adjusted
            else u_end
        )

        # Effective date used for discounting / YTM (SEBI RFQ uses scheduled due date)
        eff_date = u_end if term.sebi_scheduled_ytp else pay_date

        # Principal paid on this period
        principal_amt = amort_map.get(u_end, 0.0)
        if is_last and not term.amortization_schedule:
            principal_amt = outstanding

        # Skip cash flows strictly on or before settlement
        if eff_date <= settle:
            outstanding = max(0.0, outstanding - principal_amt)
            continue

        # Determine coupon rate (Fixed, Step-Up, or Floating)
        if term.floating_terms is not None and term.frequency > 0:
            if acc_start <= settle < acc_end and term.floating_terms.last_fixing_rate is not None:
                base_rate = term.floating_terms.last_fixing_rate
            elif index_curve is not None:
                t1 = max(0.0, year_fraction(settle, acc_start, DayCountConvention.ACT_365_FIXED))
                t2 = max(t1 + 1e-4, year_fraction(settle, acc_end, DayCountConvention.ACT_365_FIXED))
                base_rate = index_curve.forward_rate(t1, t2)
            else:
                base_rate = term.coupon_rate
            raw_rate = base_rate + term.floating_terms.spread_bps * 1e-4
            if term.floating_terms.floor_rate is not None:
                raw_rate = max(raw_rate, term.floating_terms.floor_rate)
            if term.floating_terms.cap_rate is not None:
                raw_rate = min(raw_rate, term.floating_terms.cap_rate)
            c_rate = raw_rate
        else:
            c_rate = _coupon_rate_for_date(term, acc_start)

        dcf = (
            _period_year_fraction(
                acc_start,
                acc_end,
                term,
                p_start=acc_start,
                p_end=acc_end,
                ref_start=ref_start,
                ref_end=ref_end,
                freq=freq,
                step_months=step_months,
                is_front=is_front,
                is_long_stub=is_long_stub,
            )
            if term.frequency > 0
            else 0.0
        )
        coupon_amt = outstanding * c_rate * dcf

        # Check if settlement sits inside this accrual period -> compute Accrued Interest
        is_ex_div = False
        if acc_start <= settle < acc_end and term.frequency > 0:
            ex_div_cutoff = u_end - timedelta(days=term.ex_dividend_days)
            if term.ex_dividend_days > 0 and settle >= ex_div_cutoff:
                # Ex-dividend: buyer does NOT receive upcoming coupon -> negative accrued
                is_ex_div = True
                ex_dividend_flag = True
                neg_dcf = _period_year_fraction(
                    settle,
                    acc_end,
                    term,
                    p_start=acc_start,
                    p_end=acc_end,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    freq=freq,
                    step_months=step_months,
                    is_front=is_front,
                    is_long_stub=is_long_stub,
                )
                neg_dcf_dec = _period_year_fraction_decimal(
                    settle,
                    acc_end,
                    term,
                    p_start=acc_start,
                    p_end=acc_end,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    freq=freq,
                    step_months=step_months,
                    is_front=is_front,
                    is_long_stub=is_long_stub,
                )
                accrued_float = -outstanding * c_rate * neg_dcf
                accrued_dec = -Decimal(str(outstanding)) * Decimal(str(c_rate)) * neg_dcf_dec
                coupon_amt = 0.0
            else:
                acc_dcf = _period_year_fraction(
                    acc_start,
                    settle,
                    term,
                    p_start=acc_start,
                    p_end=acc_end,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    freq=freq,
                    step_months=step_months,
                    is_front=is_front,
                    is_long_stub=is_long_stub,
                )
                acc_dcf_dec = _period_year_fraction_decimal(
                    acc_start,
                    settle,
                    term,
                    p_start=acc_start,
                    p_end=acc_end,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    freq=freq,
                    step_months=step_months,
                    is_front=is_front,
                    is_long_stub=is_long_stub,
                )
                accrued_float = outstanding * c_rate * acc_dcf
                accrued_dec = Decimal(str(outstanding)) * Decimal(str(c_rate)) * acc_dcf_dec

        # Curve discounting time: ACT/365F continuous-curve axis
        t_curve = year_fraction(settle, eff_date, DayCountConvention.ACT_365_FIXED)
        # YTM compounding periods: exact ICMA/SEBI cumulative periods vs direct year_fraction * freq
        if term.frequency == 0:
            t_comp = year_fraction(settle, eff_date, term.day_count)
            comp_periods = t_comp * 2.0  # semi-annual bond-equivalent yield convention for zeros
        elif term.day_count in (DayCountConvention.ACT_ACT_ICMA, DayCountConvention.ACT_ACT_SEBI):
            if acc_start <= settle < acc_end:
                rem_frac = _period_year_fraction(
                    settle,
                    acc_end,
                    term,
                    p_start=acc_start,
                    p_end=acc_end,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    freq=freq,
                    step_months=step_months,
                    is_front=is_front,
                    is_long_stub=is_long_stub,
                )
                if term.day_count == DayCountConvention.ACT_ACT_ICMA:
                    comp_periods = rem_frac * freq
                else:
                    full_period_dcf = max(dcf, 1e-12)
                    comp_periods = rem_frac / full_period_dcf
            elif cash_flows:
                comp_periods = cash_flows[-1].comp_periods + (dcf * freq if dcf > 0 else 1.0)
            else:
                t_y = _period_year_fraction(
                    settle,
                    eff_date,
                    term,
                    p_start=acc_start,
                    p_end=acc_end,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    freq=freq,
                    step_months=step_months,
                    is_front=is_front,
                    is_long_stub=is_long_stub,
                )
                comp_periods = t_y * freq
        else:
            t_y = year_fraction(settle, eff_date, term.day_count, freq=freq)
            comp_periods = t_y * freq

        total_amt = coupon_amt + principal_amt
        cash_flows.append(
            CashFlow(
                accrual_start=acc_start,
                accrual_end=acc_end,
                scheduled_payment_date=u_end,
                payment_date=pay_date,
                ref_start=ref_start,
                ref_end=ref_end,
                coupon_rate=c_rate,
                year_fraction=dcf,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_amount=total_amt,
                outstanding_principal=outstanding,
                time_years=t_curve,
                comp_periods=comp_periods,
                is_ex_dividend=is_ex_div,
            )
        )
        outstanding = max(0.0, outstanding - principal_amt)

    return CashFlowSchedule(
        bond_id=term.bond_id,
        settlement_date=settle,
        accrued_interest=accrued_float,
        accrued_interest_decimal=str(accrued_dec),
        ex_dividend=ex_dividend_flag,
        cash_flows=tuple(cash_flows),
    )
