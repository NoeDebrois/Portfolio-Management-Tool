from datetime import date

import numpy as np
import pandas as pd
import pytest

from portfolio_tool import bonds, curves, scenarios
from portfolio_tool.bonds import Bond

DAYS = pd.DatetimeIndex(["2020-01-01", "2020-01-03", "2020-01-06"])


def test_missing_holding_uses_beta_and_first_available_market():
    prices = pd.DataFrame(
        {
            "Old": [100.0, 90.0, 80.0],
            "New": [np.nan, np.nan, 50.0],
            "Fund": [np.nan, 10.0, 12.0],
            "Index": [10.0, 10.0, 9.0],
        },
        DAYS,
    )
    result = scenarios.replay(
        prices, pd.Series({"Old": 1.0, "New": 1.5}), ["Fund", "Index"],
        date(2020, 1, 2), date(2020, 1, 6),
    )  # fmt: skip
    assert result["Return"].tolist() == pytest.approx([-0.2, -0.15])
    assert result["Estimated"].tolist() == [False, True]


def test_window_uses_the_last_price_before_a_holiday():
    prices = pd.DataFrame({"A": [100.0, 110.0, 120.0]}, DAYS)
    found = scenarios.window_returns(prices, date(2020, 1, 2), date(2020, 1, 5))
    assert found["A"] == pytest.approx(0.1)


def test_bond_shock_applies_spread_and_dollar_only_where_they_belong():
    day = pd.DatetimeIndex(["2026-01-15"])
    curve = curves.GridCurve(day, np.array([0.1, 30.0]), np.full((1, 2), 0.03))

    def shock(name, **moves):
        bond = Bond.parse(name)
        moves = {"rates": 0.0, "spreads": 0.0, "dollar": 0.0} | moves
        return scenarios.bond_shock(bond, bonds.analyse(bond, day[0], curve), **moves)

    germany, italy, us = (f"{m} 3% 2036-01-15" for m in ("DE", "IT", "US"))
    assert shock(germany, spreads=0.01, dollar=-0.1) == pytest.approx(0)
    assert shock(italy, spreads=0.01) == pytest.approx(shock(italy, rates=0.01))
    assert -0.09 < shock(italy, spreads=0.01) < -0.07
    assert shock(us, dollar=-0.1) == pytest.approx(-0.1)
