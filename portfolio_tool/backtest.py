"""Walk-forward test: choose weights on past data only, then see what they earn."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_tool import optimize, stats

# Takes the past returns and the yearly risk-free rate, and gives the weights.
Strategy = Callable[[pd.DataFrame, float], pd.Series]


@dataclass(frozen=True)
class Result:
    returns: pd.Series  # after trading costs
    weights: pd.DataFrame  # one row per rebalancing date
    promised_sharpe: pd.Series  # measured on the data used to choose the weights
    turnover: float  # share of the portfolio bought and sold, per year


def fixed(weights: pd.Series) -> Strategy:
    return lambda past, risk_free: weights


def minimum_variance(periods: int, max_weight: float) -> Strategy:
    def choose(past, risk_free):
        mu = stats.annual_mean(past, periods)
        cov = stats.annual_covariance(past, periods)
        return optimize.minimum_variance(mu, cov, max_weight=max_weight).weights

    return choose


def maximum_sharpe(periods: int, max_weight: float) -> Strategy:
    """Falls back on minimum variance when nothing beat the risk-free rate."""

    def choose(past, risk_free):
        mu = stats.annual_mean(past, periods)
        cov = stats.annual_covariance(past, periods)
        best = optimize.tangency(mu, cov, risk_free, max_weight=max_weight)
        if best is None:
            best = optimize.minimum_variance(mu, cov, max_weight=max_weight)
        return best.weights

    return choose


def walk_forward(
    returns: pd.DataFrame,
    risk_free: pd.Series,
    strategy: Strategy,
    window: int,
    step: int,
    periods: int,
    cost: float = 0.0,
) -> Result:
    """Every ``step`` periods, choose weights from the last ``window`` periods and
    hold them until the next date.

    ``risk_free`` is the yearly rate known at the start of each period. Between two
    dates the weights drift with prices. ``cost`` is paid on every euro traded.
    """
    if len(returns) <= window:
        raise ValueError("There is no period left to test.")
    values = returns.to_numpy()
    held = np.zeros(returns.shape[1])
    earned, chosen, promised, dates, traded = [], [], [], [], 0.0
    for begin in range(window, len(returns), step):
        past = returns.iloc[begin - window : begin]
        rate = float(risk_free.iloc[begin - window : begin].mean())
        target = strategy(past, rate).reindex(returns.columns).to_numpy()
        in_sample = stats.portfolio_returns(past, pd.Series(target, returns.columns))
        promised.append(sharpe(in_sample, risk_free, periods))
        chosen.append(target)
        dates.append(returns.index[begin - 1])

        trade = np.abs(target - held).sum()
        if begin > window:  # the first purchase is not turnover
            traded += trade / 2
        fee = trade * cost
        held = target
        for row in values[begin : begin + step]:
            gain = held @ row
            earned.append((1 - fee) * (1 + gain) - 1)
            held = held * (1 + row) / (1 + gain)
            fee = 0.0
    years = len(earned) / periods
    index = pd.Index(dates)
    return Result(
        pd.Series(earned, returns.index[window:]),
        pd.DataFrame(chosen, index, returns.columns),
        pd.Series(promised, index),
        traded / years,
    )


def sharpe(returns: pd.Series, risk_free: pd.Series, periods: int) -> float:
    excess = returns - risk_free.reindex(returns.index) / periods
    return float(excess.mean() / excess.std(ddof=1) * np.sqrt(periods))


def sharpe_difference_interval(
    first: pd.Series,
    second: pd.Series,
    risk_free: pd.Series,
    periods: int,
    draws: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% interval for the Sharpe ratio of ``first`` minus that of ``second``.

    Uses a circular block bootstrap: history is rebuilt many times from random blocks of
    about a quarter, the same ones for both, which keeps their correlation and any
    short-term pattern.
    """
    rate = risk_free.reindex(first.index).to_numpy() / periods
    pair = np.column_stack([first.to_numpy() - rate, second.to_numpy() - rate])
    n, block = len(pair), max(periods // 4, 1)
    starts = np.random.default_rng(seed).integers(0, n, (draws, -(-n // block)))
    rows = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n] % n
    sample = pair[rows]
    ratios = sample.mean(axis=1) / sample.std(axis=1, ddof=1) * np.sqrt(periods)
    low, high = np.percentile(ratios[:, 0] - ratios[:, 1], [2.5, 97.5])
    return float(low), float(high)
