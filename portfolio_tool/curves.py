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
