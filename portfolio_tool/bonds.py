"""Fixed-rate government bonds: pricing, yield, duration and history."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import brentq

DAYS_PER_YEAR = 365.25
CURVES = {
    "EUR": "Euro area, AAA rated",
    "EUR-ALL": "Euro area, all ratings",
    "US": "US Treasury",
}
COUNTRIES = {
    "DE": "Germany",
    "FR": "France",
    "IT": "Italy",
    "ES": "Spain",
    "NL": "Netherlands",
    "BE": "Belgium",
    "AT": "Austria",
    "PT": "Portugal",
    "FI": "Finland",
    "IE": "Ireland",
    "GR": "Greece",
}
MARKETS = CURVES | COUNTRIES
_NAME = re.compile(
    rf"({'|'.join(MARKETS)}) (\d+(?:\.\d+)?)% (\d{{4}}-\d{{2}}-\d{{2}})"
    r"(?: ([+-]\d+)BP)?"
)


@dataclass(frozen=True)
class Bond:
    """A bond whose name says everything about it, such as ``US 4.25% 2035-11-15``
    or, with a spread over the curve, ``EUR 3% 2036-05-25 +60BP``."""

    market: str
    coupon: float  # yearly, as a decimal
    maturity: date
    spread: float = 0.0  # over the zero rates, as a decimal

    @classmethod
    def parse(cls, name: str) -> Bond | None:
        match = _NAME.fullmatch(name.strip().upper())
        if not match:
            return None
        market, coupon, maturity, spread = match.groups()
        try:
            day = date.fromisoformat(maturity)
        except ValueError:
            return None
        return cls(market, round(float(coupon) / 100, 7), day, int(spread or 0) / 1e4)

    @property
    def name(self) -> str:
        spread = f" {self.spread * 1e4:+.0f}BP" if round(self.spread * 1e4) else ""
        return f"{self.market} {round(self.coupon * 100, 4):g}% {self.maturity}{spread}"

    @property
    def currency(self) -> str:
        return "USD" if self.market == "US" else "EUR"

    @property
    def frequency(self) -> int:
        """Coupons per year."""
        return 2 if self.market in ("US", "IT") else 1

    def _coupon_date(self, periods_before_maturity: int) -> pd.Timestamp:
        end = pd.Timestamp(self.maturity)
        step = pd.DateOffset(months=12 // self.frequency * periods_before_maturity)
        day = end - step
        # Bonds that mature on the last day of a month always pay on the last day.
        return day + pd.offsets.MonthEnd(0) if end.is_month_end else day

    def cash_flows(self, settlement, face: float = 100.0) -> pd.DataFrame:
        """Coupons and principal still to be paid after ``settlement``."""
        settlement = pd.Timestamp(settlement)
        dates = []
        while (day := self._coupon_date(len(dates))) > settlement:
            dates.append(day)
        flows = pd.DataFrame(
            {"Coupon": face * self.coupon / self.frequency, "Principal": 0.0},
            index=pd.DatetimeIndex(dates[::-1]),
        )
        if dates:
            flows.iloc[-1, 1] = face
        return flows

    def accrued(self, settlement) -> float:
        """Interest earned since the last coupon, per 100 of face value."""
        settlement = pd.Timestamp(settlement)
        n = len(self.cash_flows(settlement))
        start, end = self._coupon_date(n), self._coupon_date(n - 1)
        share = (settlement - start).days / (end - start).days
        return 100 * self.coupon / self.frequency * share


def _times(bond: Bond, settlement) -> tuple[np.ndarray, np.ndarray]:
    flows = bond.cash_flows(settlement)
    years = (flows.index - pd.Timestamp(settlement)).days / DAYS_PER_YEAR
    return years.to_numpy(dtype=float), flows.sum(axis=1).to_numpy()


def curve_price(bond: Bond, settlement, curve) -> float:
    """Price including accrued interest, from the latest curve."""
    t, amounts = _times(bond, settlement)
    rates = curve.zero(t)[-1] + bond.spread
    return float(amounts @ np.exp(-rates * t))


def _periods(bond: Bond, settlement) -> tuple[np.ndarray, np.ndarray]:
    """Coupon periods until each payment, the first one usually being partial."""
    flows = bond.cash_flows(settlement).sum(axis=1).to_numpy()
    n = len(flows)
    start, end = bond._coupon_date(n), bond._coupon_date(n - 1)
    first = (end - pd.Timestamp(settlement)).days / (end - start).days
    return first + np.arange(n), flows


def price_from_yield(bond: Bond, settlement, bond_yield):
    """Price including accrued interest. ``bond_yield`` may be an array."""
    k, amounts = _periods(bond, settlement)
    y = np.asarray(bond_yield, dtype=float)[..., None]
    result = (amounts * (1 + y / bond.frequency) ** -k).sum(axis=-1)
    return float(result) if result.ndim == 0 else result


def yield_from_price(bond: Bond, settlement, price: float) -> float:
    return brentq(
        lambda y: price_from_yield(bond, settlement, y) - price, -0.5, 5, xtol=1e-12
    )


@dataclass(frozen=True)
class Analysis:
    """Everything the app shows about one bond, per 100 of face value."""

    settlement: pd.Timestamp
    price: float  # with accrued interest
    accrued: float
    bond_yield: float  # compounded once per coupon period
    macaulay: float
    modified: float
    convexity: float

    @property
    def clean(self) -> float:
        return self.price - self.accrued

    @property
    def basis_point_value(self) -> float:
        return self.modified * self.price * 1e-4


def analyse(bond: Bond, settlement, curve) -> Analysis:
    price = curve_price(bond, settlement, curve)
    y = yield_from_price(bond, settlement, price)
    f = bond.frequency
    k, amounts = _periods(bond, settlement)
    shares = amounts * (1 + y / f) ** -k / price
    macaulay = float(shares @ k) / f
    return Analysis(
        settlement=pd.Timestamp(settlement),
        price=price,
        accrued=bond.accrued(settlement),
        bond_yield=y,
        macaulay=macaulay,
        modified=macaulay / (1 + y / f),
        convexity=float(shares @ (k * (k + 1))) / (f * (1 + y / f)) ** 2,
    )


def par_coupon(bond: Bond, settlement, curve) -> float:
    """Coupon that would make the bond's clean price equal to its face value."""

    def clean(coupon):
        b = Bond(bond.market, coupon, bond.maturity, bond.spread)
        return curve_price(b, settlement, curve) - b.accrued(settlement)

    at_zero = clean(0.0)  # the clean price is linear in the coupon
    return (100 - at_zero) / (clean(1.0) - at_zero)


def total_return_index(bond: Bond, settlement, curve) -> pd.Series:
    """Value over time of always holding a bond like this one.

    A bond gets less risky as it approaches maturity, so the past returns of the bond
    itself would say little about its risk today. We therefore keep the remaining life
    fixed: every day, buy a bond with today's coupon and remaining life, hold it until
    the next day and price it on the new curve.
    """
    t, amounts = _times(bond, settlement)
    bought = np.exp(-(curve.zero(t) + bond.spread) * t) @ amounts
    steps = np.diff(curve.dates.to_numpy()) / np.timedelta64(1, "D") / DAYS_PER_YEAR
    sold = np.empty(len(steps))
    for step in np.unique(steps):
        rows = np.flatnonzero(steps == step)
        left = np.maximum(t - step, 0)
        rates = curve.zero(left)[rows + 1] + bond.spread
        sold[rows] = np.exp(-rates * left) @ amounts
    growth = np.concatenate([[1.0], sold / bought[:-1]])
    return pd.Series(100 * growth.cumprod(), curve.dates, name=bond.name)
