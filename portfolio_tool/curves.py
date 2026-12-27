"""Government yield curves and their history.

A curve gives continuously compounded zero-coupon rates: a payment of 1 in ``t``
years is worth ``exp(-rate * t)`` today.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

LONGEST = 30.0  # years; rates are held constant beyond the published range


@dataclass(frozen=True)
class SvenssonCurve:
    """The model the ECB fits: one row of parameters per date.

    ``parameters`` has the columns BETA0 to BETA3 as decimals, and TAU1 and TAU2 in
    years.
    """

    parameters: pd.DataFrame

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.parameters.index

    def zero(self, times) -> np.ndarray:
        """Zero rates, one row per date and one column per time in years."""
        t = np.clip(np.asarray(times, dtype=float), 0.25, LONGEST)[None, :]
        p = {
            name: self.parameters[name].to_numpy()[:, None] for name in self.parameters
        }
        x1, x2 = t / p["TAU1"], t / p["TAU2"]
        slope1 = (1 - np.exp(-x1)) / x1
        slope2 = (1 - np.exp(-x2)) / x2
        return (
            p["BETA0"]
            + p["BETA1"] * slope1
            + p["BETA2"] * (slope1 - np.exp(-x1))
            + p["BETA3"] * (slope2 - np.exp(-x2))
        )


@dataclass(frozen=True)
class GridCurve:
    """Zero rates known at fixed times, with straight lines in between."""

    dates: pd.DatetimeIndex
    grid: np.ndarray
    rates: np.ndarray  # one row per date

    def zero(self, times) -> np.ndarray:
        t = np.clip(np.asarray(times, dtype=float), self.grid[0], self.grid[-1])
        right = np.clip(np.searchsorted(self.grid, t), 1, len(self.grid) - 1)
        left = right - 1
        w = (t - self.grid[left]) / (self.grid[right] - self.grid[left])
        return self.rates[:, left] * (1 - w) + self.rates[:, right] * w


@dataclass(frozen=True)
class CountryCurve:
    """The AAA curve plus the spread of one country.

    Only the 10-year spread of a country is published. Spreads are usually smaller at
    short maturities, so we give them the shape of the gap between the all-ratings and
    the AAA curves, averaged over the past year.
    """

    base: SvenssonCurve
    broad: SvenssonCurve
    spread: np.ndarray  # 10-year spread, one value per date of the base curve

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.base.dates

    def _gap(self, times) -> np.ndarray:
        gap = pd.DataFrame(self.broad.zero(times) - self.base.zero(times))
        return gap.rolling(260, min_periods=1).mean().to_numpy()

    def zero(self, times) -> np.ndarray:
        shape = self._gap(times) / self._gap([10.0])
        return self.base.zero(times) + self.spread[:, None] * shape


def ten_year_par_yield(curve) -> np.ndarray:
    """Coupon, paid once a year, of a 10-year bond worth its face value, per date."""
    t = np.arange(1.0, 11.0)
    factors = np.exp(-curve.zero(t) * t)
    return (1 - factors[:, -1]) / factors.sum(axis=1)


def country_curve(
    base: SvenssonCurve, broad: SvenssonCurve, monthly_yield: pd.Series
) -> CountryCurve:
    """Curve of one country, from its average 10-year yield in each month.

    The spread is the gap with the AAA curve's own 10-year yield over the same month.
    It is placed in the middle of the month, with straight lines in between, and the
    latest value is kept until a new month is published.
    """
    common = base.dates.intersection(broad.dates)
    base = SvenssonCurve(base.parameters.loc[common])
    broad = SvenssonCurve(broad.parameters.loc[common])
    own = pd.Series(ten_year_par_yield(base), common)
    monthly = own.groupby(own.index.to_period("M")).mean()
    gap = (monthly_yield - monthly).dropna()
    if gap.empty:
        raise ValueError("The yields and the curves have no month in common.")
    middle = gap.index.to_timestamp() + pd.Timedelta(days=14)
    spread = np.interp(common.to_julian_date(), middle.to_julian_date(), gap.to_numpy())
    # The spread is on yields and the curve needs it on zero rates, where the same
    # number has a slightly larger effect. Rescale so that the 10-year yield fits.
    effect = ten_year_par_yield(CountryCurve(base, broad, spread)) - own.to_numpy()
    fits = np.abs(effect) > 1e-6
    spread = np.where(fits, spread**2 / np.where(fits, effect, 1), spread)
    return CountryCurve(base, broad, spread)


def bootstrap_par_yields(par: pd.DataFrame) -> GridCurve:
    """Zero curve from US Treasury par yields.

    ``par`` has one row per date and one column per maturity in years. A par yield is
    the coupon, paid twice a year, that makes a bond worth exactly its face value, so
    each discount factor follows from the shorter ones:
    ``1 = y/2 * (sum of factors) + last factor``.
    """
    known = par.columns.to_numpy(dtype=float)
    grid = np.arange(1, int(2 * known[-1]) + 1) / 2
    y = PchipInterpolator(known, par.to_numpy(), axis=1)(grid)
    factors = np.empty_like(y)
    total = np.zeros(len(par))
    for i in range(len(grid)):
        factors[:, i] = (1 - y[:, i] / 2 * total) / (1 + y[:, i] / 2)
        total += factors[:, i]
    zeros = -np.log(factors) / grid
    # Below six months the yields are simple interest rates.
    short = known[known < 0.5]
    bills = np.log(1 + par.to_numpy()[:, : len(short)] * short) / short
    return GridCurve(
        pd.DatetimeIndex(par.index),
        np.concatenate([short, grid]),
        np.hstack([bills, zeros]),
    )
