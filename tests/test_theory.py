import numpy as np
import pandas as pd
import pytest

from portfolio_tool import capm, optimize, stats

NAMES = ["A", "B", "C", "D"]


@pytest.fixture
def inputs():
    mu = pd.Series([0.05, 0.08, 0.11, 0.07], NAMES)
    vol = np.array([0.12, 0.18, 0.26, 0.20])
    corr = np.array(
        [[1, 0.3, 0.2, 0.1], [0.3, 1, 0.5, 0.4], [0.2, 0.5, 1, 0.3], [0.1, 0.4, 0.3, 1]]
    )
    return mu, pd.DataFrame(np.outer(vol, vol) * corr, NAMES, NAMES)


@pytest.fixture
def sample():
    rng = np.random.default_rng(1)
    market = pd.Series(rng.normal(0.002, 0.02, 520))
    asset = 0.0005 + 1.3 * market + rng.normal(0, 0.01, 520)
    return asset, market


def test_means_of_a_known_path():
    r = pd.Series([0.5, -0.5])
    assert stats.annual_mean(r, 2) == 0
    assert stats.geometric_mean(r, 2) == pytest.approx(-0.25)
    assert stats.max_drawdown(r) == pytest.approx(-0.5)
    assert stats.max_drawdown(pd.Series([-0.2, 0.1])) == pytest.approx(-0.2)


def test_unfinished_week_is_dropped():
    days = pd.bdate_range("2024-01-01", "2024-01-24")  # ends on a Wednesday
    prices = pd.DataFrame({"A": np.arange(1.0, len(days) + 1)}, days)
    r = stats.to_returns(prices, "Weekly")
    assert list(r.index) == [pd.Timestamp("2024-01-12"), pd.Timestamp("2024-01-19")]
    assert r["A"].tolist() == pytest.approx([1.0, 0.5])


def test_perfect_negative_correlation_removes_all_risk():
    _, _, vol = stats.two_asset_curve(0.1, 0.05, 0.2, 0.2, -1)
    assert vol.min() == pytest.approx(0, abs=1e-9)


def test_equal_weight_formula_matches_matrix(inputs):
    _, cov = inputs
    w = np.full(4, 0.25)
    expected = np.sqrt(w @ cov.to_numpy() @ w)
    assert stats.equal_weight_volatility(cov, 4) == pytest.approx(expected)


def test_minimum_variance_matches_closed_form(inputs):
    mu, cov = inputs
    inv = np.linalg.inv(cov)
    expected = inv.sum(axis=1) / inv.sum()
    found = optimize.minimum_variance(mu, cov, max_weight=5, allow_short=True)
    np.testing.assert_allclose(found.weights, expected, atol=1e-5)


def test_tangency_matches_closed_form(inputs):
    mu, cov = inputs
    raw = np.linalg.solve(cov, mu - 0.02)
    found = optimize.tangency(mu, cov, 0.02, max_weight=5, allow_short=True)
    np.testing.assert_allclose(found.weights, raw / raw.sum(), atol=1e-5)


@pytest.mark.parametrize("cap", [1.0, 0.4])
def test_constrained_tangency_beats_random_portfolios(inputs, cap):
    mu, cov = inputs
    best = optimize.tangency(mu, cov, 0.02, max_weight=cap)
    assert best.weights.sum() == pytest.approx(1)
    assert best.weights.min() > -1e-7 and best.weights.max() < cap + 1e-7
    w = np.random.default_rng(0).dirichlet(np.ones(4), 20000)
    w = w[w.max(axis=1) <= cap]
    sharpe = (w @ mu - 0.02) / np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))
    assert best.sharpe(0.02) >= sharpe.max() - 1e-9


def test_no_tangency_when_nothing_beats_cash(inputs):
    mu, cov = inputs
    assert optimize.tangency(mu, cov, 0.2) is None


@pytest.mark.parametrize("short", [False, True])
def test_frontier_is_convex_and_starts_efficient_part_at_gmv(inputs, short):
    mu, cov = inputs
    frontier = optimize.minimum_variance_frontier(mu, cov, allow_short=short)
    vols = np.array([p.volatility for p in frontier])
    rets = np.array([p.expected_return for p in frontier])
    gmv = vols.argmin()
    assert (np.diff(rets) > 0).all()
    assert (np.diff(vols[gmv:]) > 0).all() and (np.diff(vols[: gmv + 1]) < 0).all()


def test_weight_cap_too_low_is_reported(inputs):
    mu, cov = inputs
    with pytest.raises(optimize.OptimizationError):
        optimize.minimum_variance(mu, cov, max_weight=0.2)


def test_equal_expected_returns_give_a_single_point(inputs):
    _, cov = inputs
    mu = pd.Series(0.05, NAMES)
    assert len(optimize.minimum_variance_frontier(mu, cov)) == 1


def test_risky_share_maximises_utility(inputs):
    mu, cov = inputs
    p = optimize.tangency(mu, cov, 0.02)
    best = optimize.optimal_risky_share(p, 0.02, 4)
    grid = np.linspace(0, 3, 30001)
    u = stats.utility(0.02 + grid * (p.expected_return - 0.02), grid * p.volatility, 4)
    assert grid[u.argmax()] == pytest.approx(best, abs=1e-3)


def test_market_model_agrees_with_least_squares(sample):
    asset, market = sample
    model = capm.fit_market_model(asset, market, 0.026, 52)
    rf = 0.026 / 52
    slope, intercept = np.polyfit(market - rf, asset - rf, 1)
    assert model.beta == pytest.approx(slope)
    assert model.alpha == pytest.approx(intercept * 52)
    total = asset.var() * 52
    assert model.systematic_variance + model.nonsystematic_variance == pytest.approx(
        total
    )
    assert model.r_squared == pytest.approx(model.systematic_variance / total)


def test_performance_measures_are_consistent(sample):
    asset, market = sample
    table = capm.performance_table(
        pd.DataFrame({"P": asset, "M": market}), market, 0.02, 52
    )
    m, p = table.loc["M"], table.loc["P"]
    assert m["Beta"] == pytest.approx(1)
    assert m["Jensen's alpha"] == pytest.approx(0, abs=1e-12)
    assert m["M² alpha"] == pytest.approx(0, abs=1e-12)
    assert np.isnan(m["Alpha t-stat"])
    capm_ret = capm.capm_return(p["Beta"], 0.02, m["Mean return"])
    assert p["Jensen's alpha"] == pytest.approx(p["Mean return"] - capm_ret)
    assert p["M²"] == pytest.approx(0.02 + p["Sharpe"] * m["Volatility"])
