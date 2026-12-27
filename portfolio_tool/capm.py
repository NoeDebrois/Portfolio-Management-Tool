"""Market model, CAPM and performance measures (CFA Level 1, Part II)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarketModel:
    """Regression of excess returns on market excess returns."""

    alpha: float  # annualised; this is Jensen's alpha
    alpha_t: float
    beta: float
    beta_se: float
    r_squared: float
    systematic_variance: float  # annualised
    nonsystematic_variance: float  # annualised


def fit_market_model(
    asset: pd.Series, market: pd.Series, risk_free: float, periods: int
) -> MarketModel:
    y = asset.to_numpy() - risk_free / periods
    x = market.to_numpy() - risk_free / periods
    n = len(y)
    dx = x - x.mean()
    sxx = dx @ dx
    beta = dx @ y / sxx
    alpha = y.mean() - beta * x.mean()
    residuals = y - alpha - beta * x
    sse = residuals @ residuals
    s2 = sse / (n - 2)
    alpha_se = np.sqrt(s2 * (1 / n + x.mean() ** 2 / sxx))
    sst = ((y - y.mean()) ** 2).sum()
    # A perfect fit (the market against itself) leaves only rounding noise.
    exact = sse <= 1e-20 * sst
    return MarketModel(
        alpha=float(alpha * periods),
        alpha_t=float("nan") if exact else float(alpha / alpha_se),
        beta=float(beta),
        beta_se=float(np.sqrt(s2 / sxx)),
        r_squared=float(1 - sse / sst),
        systematic_variance=float(beta**2 * sxx / (n - 1) * periods),
        nonsystematic_variance=float(sse / (n - 1) * periods),
    )


def capm_return(beta, risk_free: float, market_return: float):
    """E(R) = Rf + beta * (E(Rm) - Rf)."""
    return risk_free + beta * (market_return - risk_free)


def performance_table(
    returns: pd.DataFrame, market: pd.Series, risk_free: float, periods: int
) -> pd.DataFrame:
    """Sharpe, Treynor, M-squared and Jensen's alpha for each column."""
    market_mean = market.mean() * periods
    market_vol = market.std(ddof=1) * np.sqrt(periods)
    rows = {}
    for name, series in returns.items():
        model = fit_market_model(series, market, risk_free, periods)
        mean = series.mean() * periods
        vol = series.std(ddof=1) * np.sqrt(periods)
        sharpe = (mean - risk_free) / vol
        m2 = risk_free + sharpe * market_vol
        rows[name] = {
            "Mean return": mean,
            "Volatility": vol,
            "Beta": model.beta,
            "Sharpe": sharpe,
            # The ratio has no meaning for a beta of zero.
            "Treynor": (mean - risk_free) / model.beta
            if abs(model.beta) > 0.05
            else np.nan,
            "M²": m2,
            "M² alpha": m2 - market_mean,
            "Jensen's alpha": model.alpha,
            "Alpha t-stat": model.alpha_t,
            "R²": model.r_squared,
        }
    return pd.DataFrame.from_dict(rows, orient="index")
