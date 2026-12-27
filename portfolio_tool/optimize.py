"""Mean-variance optimisation (Markowitz), fully invested portfolios."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize


class OptimizationError(RuntimeError):
    """The optimiser found no solution."""


@dataclass(frozen=True)
class Portfolio:
    weights: pd.Series
    expected_return: float
    volatility: float

    def sharpe(self, risk_free: float) -> float:
        return (self.expected_return - risk_free) / self.volatility


def evaluate(weights: pd.Series, mu: pd.Series, cov: pd.DataFrame) -> Portfolio:
    w = weights.reindex(mu.index).to_numpy()
    variance = w @ cov.to_numpy() @ w
    return Portfolio(
        pd.Series(w, mu.index), float(w @ mu.to_numpy()), float(np.sqrt(variance))
    )


def _bounds(n: int, max_weight: float, allow_short: bool):
    if max_weight * n < 1 - 1e-12:
        raise OptimizationError(
            f"A maximum weight of {max_weight:.0%} is too low for {n} assets."
        )
    return [(-max_weight if allow_short else 0.0, max_weight)] * n


def _solve(cov, constraints, bounds, start):
    # Dividing by the average variance keeps the objective near 1, where
    # SLSQP's stopping tolerance is meaningful.
    scaled = cov / np.mean(np.diag(cov))
    result = minimize(
        lambda w: w @ scaled @ w,
        start,
        jac=lambda w: 2 * scaled @ w,
        bounds=bounds,
        constraints=constraints,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise OptimizationError(result.message)
    return result.x


def _budget(n):
    return {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}


def minimum_variance(
    mu: pd.Series,
    cov: pd.DataFrame,
    target_return: float | None = None,
    max_weight: float = 1.0,
    allow_short: bool = False,
) -> Portfolio:
    """Least risky portfolio, optionally among those earning ``target_return``."""
    n = len(mu)
    m = mu.to_numpy()
    constraints = [_budget(n)]
    if target_return is not None:
        constraints.append(
            {"type": "eq", "fun": lambda w: w @ m - target_return, "jac": lambda w: m}
        )
    bounds = _bounds(n, max_weight, allow_short)
    w = _solve(cov.to_numpy(), constraints, bounds, np.full(n, 1 / n))
    return evaluate(pd.Series(w, mu.index), mu, cov)


def return_range(mu, max_weight=1.0, allow_short=False) -> tuple[float, float]:
    """Lowest and highest expected return reachable within the weight limits."""
    n = len(mu)
    bounds = _bounds(n, max_weight, allow_short)
    m = mu.to_numpy()
    budget = {"A_eq": np.ones((1, n)), "b_eq": [1.0], "bounds": bounds}
    return float(linprog(m, **budget).fun), float(-linprog(-m, **budget).fun)


def minimum_variance_frontier(
    mu, cov, max_weight=1.0, allow_short=False, points: int = 50
) -> list[Portfolio]:
    """Minimum-variance portfolios from the lowest to the highest return.

    The part above the global minimum-variance portfolio is the efficient
    frontier.
    """
    low, high = return_range(mu, max_weight, allow_short)
    gmv = minimum_variance(mu, cov, None, max_weight, allow_short)
    margin = 1e-7 * max(high - low, 1e-6)  # keeps end points strictly feasible
    below = np.linspace(low + margin, gmv.expected_return, points // 3)[:-1]
    above = np.linspace(gmv.expected_return, high - margin, points - len(below))[1:]

    def solve(target):
        return minimum_variance(mu, cov, target, max_weight, allow_short)

    lower = [solve(r) for r in below] if gmv.expected_return > low + margin else []
    upper = [solve(r) for r in above] if gmv.expected_return < high - margin else []
    return [*lower, gmv, *upper]


def tangency(
    mu, cov, risk_free: float, max_weight=1.0, allow_short=False
) -> Portfolio | None:
    """Portfolio with the highest Sharpe ratio, or None if no allowed portfolio
    is expected to beat the risk-free rate.

    Maximising a ratio is not convex, so we solve the equivalent quadratic
    programme: minimise y'Cy subject to (mu - rf)'y = 1, then w = y / sum(y).
    """
    n = len(mu)
    excess = mu.to_numpy() - risk_free
    low, high = return_range(mu, max_weight, allow_short)
    if high <= risk_free + 1e-9:
        return None
    # Any allowed portfolio with a positive excess return is a valid start.
    target = max(risk_free + 0.9 * (high - risk_free), (low + high) / 2)
    seed = minimum_variance(mu, cov, target, max_weight, allow_short)
    start = seed.weights.to_numpy() / (seed.weights.to_numpy() @ excess)
    limit = max_weight
    floor = -max_weight if allow_short else 0.0
    ones = np.ones((n, n))
    constraints = [
        {"type": "eq", "fun": lambda y: y @ excess - 1, "jac": lambda y: excess},
        {
            "type": "ineq",
            "fun": lambda y: limit * y.sum() - y,
            "jac": lambda y: limit * ones - np.eye(n),
        },
        {
            "type": "ineq",
            "fun": lambda y: y - floor * y.sum(),
            "jac": lambda y: np.eye(n) - floor * ones,
        },
    ]
    scale = np.abs(start).max()
    # Work in units where the start is of order 1.
    scaled_constraints = [
        {
            "type": c["type"],
            "fun": lambda z, f=c["fun"]: f(z * scale),
            "jac": lambda z, j=c["jac"]: j(z * scale) * scale,
        }
        for c in constraints
    ]
    z = _solve(cov.to_numpy(), scaled_constraints, None, start / scale)
    return evaluate(pd.Series(z / z.sum(), mu.index), mu, cov)


def optimal_risky_share(risky: Portfolio, risk_free: float, risk_aversion: float):
    """Share of wealth in the risky portfolio that maximises
    U = E(r) - A * variance / 2. Above 1 means borrowing at the risk-free rate."""
    return (risky.expected_return - risk_free) / (risk_aversion * risky.volatility**2)
