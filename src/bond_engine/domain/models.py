from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BondValidationError(Exception):
    """Typed domain validation error raised on inconsistent or malformed inputs."""


class DayCountConvention(StrEnum):
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    ACT_ACT_SEBI = "ACT/ACT_SEBI"
    ACT_365_FIXED = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"

    @property
    def rust_code(self) -> int:
        return {
            DayCountConvention.ACT_ACT_ISDA: 0,
            DayCountConvention.ACT_ACT_ICMA: 1,
            DayCountConvention.ACT_ACT_SEBI: 2,
            DayCountConvention.ACT_365_FIXED: 3,
            DayCountConvention.ACT_360: 4,
            DayCountConvention.THIRTY_360_US: 5,
            DayCountConvention.THIRTY_E_360: 6,
        }[self]


class BusinessDayConvention(StrEnum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    SEBI_NCD = "SEBI_NCD"  # Coupons roll Following, maturity redemption rolls Preceding


class CalendarName(StrEnum):
    INDIA_RBI = "INDIA_RBI"
    US_SIFMA = "US_SIFMA"
    TARGET2 = "TARGET2"
    WEEKEND_ONLY = "WEEKEND_ONLY"


class CompoundingMode(StrEnum):
    PERIODIC = "PERIODIC"
    CONTINUOUS = "CONTINUOUS"
    SIMPLE = "SIMPLE"

    @property
    def rust_code(self) -> int:
        return {
            CompoundingMode.PERIODIC: 0,
            CompoundingMode.CONTINUOUS: 1,
            CompoundingMode.SIMPLE: 2,
        }[self]


class StubType(StrEnum):
    NONE = "NONE"
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class CurveInterpolation(StrEnum):
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    MONOTONE_CUBIC = "MONOTONE_CUBIC"
    NELSON_SIEGEL_SVENSSON = "NELSON_SIEGEL_SVENSSON"


class CouponStep(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_date: date
    coupon_rate: float = Field(..., ge=-0.05, le=1.0)


class AmortizationEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    payment_date: date
    principal_fraction: float = Field(..., gt=0.0, le=1.0)


class OptionScheduleEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_date: date
    strike_clean_price: float = Field(..., gt=0.0)


class FloatingRateTerms(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    spread_bps: float = 0.0
    floor_rate: float | None = None
    cap_rate: float | None = None
    last_fixing_rate: float | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> FloatingRateTerms:
        if self.floor_rate is not None and self.cap_rate is not None and self.floor_rate > self.cap_rate:
            raise BondValidationError("Floating floor_rate cannot exceed cap_rate")
        return self


class BondTermSheet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bond_id: str = Field(..., min_length=1)
    issuer: str = "Yubi Benchmark Issuer"
    currency: str = "INR"
    rating: str = "AAA"
    issue_date: date
    maturity_date: date
    dated_date: date | None = None
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    face_value: float = Field(default=100.0, gt=0.0)
    notional: float = Field(default=10_000_000.0, gt=0.0)
    coupon_rate: float = Field(..., ge=-0.05, le=1.0)
    frequency: int = Field(default=2, ge=0)  # 0 => Zero coupon
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_SEBI
    business_day_convention: BusinessDayConvention = BusinessDayConvention.SEBI_NCD
    calendar: CalendarName = CalendarName.INDIA_RBI
    compounding: CompoundingMode = CompoundingMode.PERIODIC
    stub_type: StubType = StubType.SHORT_FRONT
    end_of_month: bool = False
    accrual_adjusted: bool = False
    sebi_scheduled_ytp: bool = True
    ex_dividend_days: int = Field(default=0, ge=0, le=60)
    settlement_lag_days: int = Field(default=1, ge=0, le=5)
    credit_spread_bps: float = 0.0
    market_clean_price: float | None = Field(default=None, gt=0.0)
    step_coupons: tuple[CouponStep, ...] = ()
    amortization_schedule: tuple[AmortizationEntry, ...] = ()
    floating_terms: FloatingRateTerms | None = None
    call_schedule: tuple[OptionScheduleEntry, ...] = ()
    put_schedule: tuple[OptionScheduleEntry, ...] = ()
    option_vol_annual: float = Field(default=0.012, ge=0.0, le=0.25)

    @model_validator(mode="after")
    def _validate_term_sheet(self) -> BondTermSheet:
        start = self.dated_date or self.issue_date
        if self.maturity_date <= start:
            raise BondValidationError(
                f"{self.bond_id}: maturity_date ({self.maturity_date}) "
                f"must be strictly after issue/dated_date ({start})"
            )
        if self.frequency not in (0, 1, 2, 4, 12):
            raise BondValidationError(
                f"{self.bond_id}: frequency must be in {{0, 1, 2, 4, 12}}, got {self.frequency}"
            )
        if self.frequency == 0 and self.coupon_rate != 0.0:
            raise BondValidationError(
                f"{self.bond_id}: zero-coupon bond (frequency=0) must have coupon_rate=0"
            )
        if self.first_coupon_date is not None and not (start < self.first_coupon_date <= self.maturity_date):
            raise BondValidationError(f"{self.bond_id}: first_coupon_date must lie in (start, maturity_date]")
        if self.penultimate_coupon_date is not None and not (
            start < self.penultimate_coupon_date < self.maturity_date
        ):
            raise BondValidationError(
                f"{self.bond_id}: penultimate_coupon_date must lie in (start, maturity_date)"
            )
        if self.amortization_schedule:
            total_frac = sum(a.principal_fraction for a in self.amortization_schedule)
            if abs(total_frac - 1.0) > 1e-6:
                raise BondValidationError(
                    f"{self.bond_id}: amortization fractions must sum to 1.0, got {total_frac:.8f}"
                )
            dates = [a.payment_date for a in self.amortization_schedule]
            if dates != sorted(dates) or dates[-1] > self.maturity_date or dates[0] <= start:
                raise BondValidationError(
                    f"{self.bond_id}: amortization dates must be sorted within (start, maturity]"
                )
        for opt_list, name in ((self.call_schedule, "call"), (self.put_schedule, "put")):
            if opt_list:
                opt_dates = [o.effective_date for o in opt_list]
                if opt_dates != sorted(opt_dates) or opt_dates[-1] >= self.maturity_date:
                    raise BondValidationError(
                        f"{self.bond_id}: {name}_schedule dates must be sorted before maturity"
                    )
        return self


class CashFlow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    accrual_start: date
    accrual_end: date
    scheduled_payment_date: date
    payment_date: date
    ref_start: date
    ref_end: date
    coupon_rate: float
    year_fraction: float
    coupon_amount: float
    principal_amount: float
    total_amount: float
    outstanding_principal: float
    time_years: float
    comp_periods: float
    is_ex_dividend: bool = False


class CashFlowSchedule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bond_id: str
    settlement_date: date
    accrued_interest: float
    accrued_interest_decimal: str
    ex_dividend: bool
    cash_flows: tuple[CashFlow, ...]


class CurveNode(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tenor_years: float = Field(..., gt=0.0, le=100.0)
    rate: float = Field(..., ge=-0.05, le=1.0)
    instrument: Literal["deposit", "zero", "par_bond"] = "zero"
    frequency: int = Field(default=2, ge=1)


class YieldCurveSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    curve_id: str
    as_of_date: date
    currency: str = "INR"
    interpolation: CurveInterpolation = CurveInterpolation.LOG_LINEAR_DF
    nodes: tuple[CurveNode, ...] = ()
    nss_params: dict[str, float] | None = None

    @model_validator(mode="after")
    def _validate_curve(self) -> YieldCurveSpec:
        if self.interpolation == CurveInterpolation.NELSON_SIEGEL_SVENSSON:
            if not self.nss_params:
                raise BondValidationError("NSS curve requires nss_params")
        elif len(self.nodes) < 2:
            raise BondValidationError("Bootstrapped curve requires at least 2 nodes")
        else:
            tenors = [n.tenor_years for n in self.nodes]
            if tenors != sorted(tenors) or len(set(tenors)) != len(tenors):
                raise BondValidationError("Curve node tenors must be strictly increasing")
        return self


class FimmdaSpreadMatrix(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    as_of_date: date
    tenors: tuple[float, ...]
    spreads_bps_by_rating: dict[str, tuple[float, ...]]


class InvestorBid(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bidder_id: str
    bid_price: float = Field(..., gt=0.0)
    quantity: float = Field(..., gt=0.0)


class OrderBookSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bond_id: str
    issue_size: float = Field(..., gt=0.0)
    bids: tuple[InvestorBid, ...]

    @model_validator(mode="after")
    def _validate_bids(self) -> OrderBookSpec:
        if len(self.bids) < 2:
            raise BondValidationError("Order book requires at least 2 bids")
        return self


class RfqQuoteRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bond_id: str
    side: Literal["BUY", "SELL"] = "BUY"
    mid_price: float = Field(..., gt=0.0)
    trade_size: float = Field(..., gt=0.0)
    adv_liquidity: float = Field(..., gt=0.0)
    num_dealers: int = Field(default=5, ge=1, le=50)
    inventory_units: float = 0.0
    risk_aversion_gamma: float = Field(default=0.0005, ge=0.0)
    sensitivity_k: float = Field(default=3.2, gt=0.0)


class AuditPricingResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bond_id: str
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    settlement_proceeds: Decimal
    invariant_dirty_eq_clean_plus_accrued: bool


class BondAnalyticsResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bond_id: str
    settlement_date: date
    dirty_price: float
    clean_price: float
    accrued_interest: float
    ytm: float
    ytw: float
    ytw_label: str
    z_spread_bps: float
    macaulay_duration: float
    modified_duration: float
    effective_duration: float
    convexity: float
    effective_convexity: float
    dv01_per_100: float
    rate_elasticity_factor: float  # = -Macaulay Duration
    yield_elasticity: float  # = -y * Modified Duration
    embedded_option_value: float
    oas_bps: float
    krd_tenors: tuple[float, ...]
    krd_values: tuple[float, ...]
    audit_parity_abs_diff: float
