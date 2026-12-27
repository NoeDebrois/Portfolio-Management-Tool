import numpy as np
import pandas as pd
import pytest

from portfolio_tool import backtest

NAMES = ["A", "B", "C"]
DATES = pd.date_range("2015-01-02", periods=300, freq="W-FRI")
RATE = pd.Series(0.02, DATES)


@pytest.fixture
def returns():
    rng = np.random.default_rng(3)
    data = rng.normal([0.002, 0.001, 0.003], [0.02, 0.01, 0.03], (300, 3))
    return pd.DataFrame(data, DATES, NAMES)


def run(returns, strategy, **options):
    options = {"window": 104, "step": 13, "periods": 52} | options
    return backtest.walk_forward(returns, RATE, strategy, **options)


def test_weights_never_depend_on_later_returns(returns):
    strategy = backtest.maximum_sharpe(52, 1.0)
    before = run(returns, strategy)
    changed = returns.copy()
    changed.iloc[200:] = changed.iloc[200:].to_numpy()[::-1] * 3
    after = run(changed, strategy)
    known = before.weights.index <= DATES[199]
    assert known.sum() == 8 and not known.all()
    np.testing.assert_allclose(
        before.weights[known], after.weights[known], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        before.returns[:96], after.returns[:96], rtol=0, atol=1e-12
    )


def test_buy_and_hold_matches_price_growth(returns):
    weights = pd.Series([0.5, 0.3, 0.2], NAMES)
    result = run(returns, backtest.fixed(weights), step=1000)
    growth = (1 + returns.iloc[104:]).prod()
    assert (1 + result.returns).prod() == pytest.approx(growth @ weights)
    assert result.turnover == 0


def test_rebalancing_every_period_matches_constant_weights(returns):
    weights = pd.Series([0.5, 0.3, 0.2], NAMES)
    result = run(returns, backtest.fixed(weights), step=1)
    np.testing.assert_allclose(result.returns, returns.iloc[104:] @ weights)


@pytest.mark.filterwarnings("ignore:divide by zero")  # flat prices have no risk
def test_costs_are_paid_on_each_euro_traded():
    flat = pd.DataFrame(0.0, DATES[:6], ["A", "B"])
    switch = iter(
        [pd.Series([1.0, 0.0], ["A", "B"]), pd.Series([0.0, 1.0], ["A", "B"])]
    )
    result = backtest.walk_forward(
        flat, RATE, lambda past, rate: next(switch),
        window=2, step=2, periods=52, cost=0.01,
    )  # fmt: skip
    # Buy 1, then sell 1 and buy 1.
    assert result.returns.tolist() == pytest.approx([-0.01, 0, -0.02, 0])
    assert result.turnover == pytest.approx(1 / (4 / 52))


def test_interval_is_zero_for_equal_series_and_finds_a_clear_gap(returns):
    a = returns["A"]
    same = backtest.sharpe_difference_interval(a, a, RATE, 52)
    assert same == pytest.approx((0, 0))
    low, high = backtest.sharpe_difference_interval(a + 0.01, a, RATE, 52)
    assert 0 < low < high
