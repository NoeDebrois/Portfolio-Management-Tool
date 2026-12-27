"""Return and risk statistics (CFA Level 1: Portfolio Risk and Return, Part I).

Conventions used across the package:

* returns are simple returns per period, one column per asset;
* means are annualised by multiplying by the periods per year, volatilities by
  its square root;
* rates such as the risk-free rate are nominal annual rates, so the rate for
  one period is ``rate / periods_per_year``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = {"Weekly": 52, "Monthly": 12}
_RESAMPLE_RULE = {"Weekly": "W-FRI", "Monthly": "ME"}


def to_returns(prices: pd.DataFrame, frequency: str = "Weekly") -> pd.DataFrame:
    """Simple returns over the window in which every asset has a price.

    Weekly or monthly sampling avoids most of the bias that daily data would
    have here: European and US markets close hours apart, which makes daily
    correlations look lower than they are.
    """
    prices = prices.sort_index()
    last_date = prices.index[-1]
    sampled = prices.resample(_RESAMPLE_RULE[frequency]).last()
    if sampled.index[-1].normalize() > last_date.normalize():
        sampled = sampled.iloc[:-1]  # the last week or month is not finished
    return sampled.dropna().pct_change().dropna()


def annual_mean(returns, periods: int):
    return returns.mean() * periods


def annual_volatility(returns, periods: int):
    return returns.std(ddof=1) * np.sqrt(periods)


def annual_covariance(returns: pd.DataFrame, periods: int) -> pd.DataFrame:
    return returns.cov() * periods


def geometric_mean(returns, periods: int):
    """Compound annual growth rate."""
    return (1 + returns).prod() ** (periods / len(returns)) - 1


def holding_period_return(returns):
    return (1 + returns).prod() - 1


def max_drawdown(returns: pd.Series) -> float:
    """Largest fall from a previous peak, as a negative number."""
    wealth = np.concatenate([[1.0], (1 + returns).cumprod().to_numpy()])
    return float((wealth / np.maximum.accumulate(wealth) - 1).min())


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Returns of a portfolio rebalanced to ``weights`` every period."""
    return (returns[weights.index] @ weights).rename("Portfolio")


def summary(returns: pd.DataFrame, periods: int) -> pd.DataFrame:
    """One row of descriptive statistics per column of ``returns``."""
    vol = annual_volatility(returns, periods)
    return pd.DataFrame(
        {
            "Holding period return": holding_period_return(returns),
            "Arithmetic mean": annual_mean(returns, periods),
            "Std error of mean": vol / np.sqrt(len(returns) / periods),
            "Geometric mean": geometric_mean(returns, periods),
            "Volatility": vol,
            "Skewness": returns.skew(),
            "Excess kurtosis": returns.kurt(),
            "Max drawdown": returns.apply(max_drawdown),
        }
    )


def utility(expected_return, volatility, risk_aversion: float):
    """U = E(r) - A * variance / 2, with returns as decimals."""
    return expected_return - 0.5 * risk_aversion * volatility**2


def two_asset_curve(mu1, mu2, vol1, vol2, rho, points: int = 101):
    """Weight in asset 1, expected return and volatility of two-asset mixes."""
    w = np.linspace(0, 1, points)
    variance = (
        (w * vol1) ** 2 + ((1 - w) * vol2) ** 2 + 2 * w * (1 - w) * rho * vol1 * vol2
    )
    return w, w * mu1 + (1 - w) * mu2, np.sqrt(np.maximum(variance, 0))


def equal_weight_volatility(cov: pd.DataFrame, n) -> np.ndarray:
    """Volatility of ``n`` equally weighted assets with the average variance and
    covariance found in ``cov``: var = avg_var / n + (1 - 1/n) * avg_cov."""
    matrix = cov.to_numpy()
    k = len(matrix)
    avg_var = np.trace(matrix) / k
    avg_cov = (matrix.sum() - np.trace(matrix)) / (k * (k - 1))
    n = np.asarray(n, dtype=float)
    return np.sqrt(avg_var / n + (1 - 1 / n) * avg_cov)
