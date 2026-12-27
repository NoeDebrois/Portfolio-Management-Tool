from datetime import date

import numpy as np
import pandas as pd
import pytest

from portfolio_tool import bonds, curves
from portfolio_tool.bonds import Bond

START = date(2024, 1, 1)


def flat(rate, dates=("2026-01-15",)):
    index = pd.DatetimeIndex(dates)
    grid = np.array([0.1, 30.0])
    rates = np.broadcast_to(np.asarray(rate, float).reshape(-1, 1), (len(index), 2))
    return curves.GridCurve(index, grid, rates)


@pytest.mark.parametrize(
    "name", ["US 4.625% 2036-08-15", "EUR 3% 2036-05-25 +60BP", "EUR-ALL 0% 2030-01-01"]
)
def test_name_round_trip(name):
    assert Bond.parse(name).name == name


@pytest.mark.parametrize("name", ["MSFT", "US 4% 2036", "EUR 3% 2036-02-31"])
def test_other_text_is_not_a_bond(name):
    assert Bond.parse(name) is None


@pytest.mark.parametrize(
    "name, settlement, auction_yield, price, accrued",
    [
        # Results published by the US Treasury for auctions settled on these days.
        ("US 4.625% 2036-08-15", "2026-10-15", 0.05300, 94.864261, 0.766644),
        ("US 5.125% 2056-08-15", "2026-10-15", 0.05618, 92.889131, 0.849524),
        ("US 4.875% 2029-10-15", "2026-10-15", 0.04932, 99.842840, 0.0),
        ("US 5% 2033-09-30", "2026-09-30", 0.05085, 99.504596, 0.0),
    ],
)
def test_prices_match_treasury_auctions(
    name, settlement, auction_yield, price, accrued
):
    bond = Bond.parse(name)
    assert bond.accrued(settlement) == pytest.approx(accrued, abs=1e-5)
    # The Treasury discounts the partial first period with simple interest, while
    # the market convention used here compounds it.
    w = bonds._periods(bond, settlement)[0][0] % 1
    half = auction_yield / 2
    found = bonds.price_from_yield(bond, settlement, auction_yield)
    found *= (1 + half) ** w / (1 + half * w)
    assert found - accrued == pytest.approx(price, abs=2e-6)


def test_svensson_matches_the_rate_published_by_the_ecb():
    # AAA curve of 23 December 2026 and its published 10-year spot rate.
    parameters = pd.DataFrame(
        {
            "BETA0": 0.016452173531, "BETA1": 0.010008871432, "BETA2": 0.019676518309,
            "BETA3": 0.065019762734, "TAU1": 0.9616486052, "TAU2": 15.8019938344,
        },
        index=pd.DatetimeIndex(["2026-12-23"]),
    )  # fmt: skip
    rate = curves.SvenssonCurve(parameters).zero([10])[0, 0]
    assert rate == pytest.approx(0.032953301081, abs=1e-9)


def test_bootstrapped_curve_prices_par_bonds_at_par():
    par = pd.DataFrame(
        [[0.044, 0.045, 0.048, 0.05, 0.054]],
        index=pd.DatetimeIndex(["2026-01-15"]),
        columns=[0.25, 0.5, 2, 10, 30],
    )
    curve = curves.bootstrap_par_yields(par)
    for years, y in [(2, 0.048), (10, 0.05), (30, 0.054)]:
        t = np.arange(1, 2 * years + 1) / 2
        factors = np.exp(-curve.zero(t)[0] * t)
        assert y / 2 * factors.sum() + factors[-1] == pytest.approx(1)


def test_duration_and_convexity_match_repricing():
    bond, day = Bond.parse("EUR 3% 2036-05-25"), "2026-01-15"
    a = bonds.analyse(bond, day, flat(0.035))
    h = 1e-4
    up, down = bonds.price_from_yield(
        bond, day, np.array([a.bond_yield + h, a.bond_yield - h])
    )
    assert a.modified == pytest.approx((down - up) / (2 * h * a.price), rel=1e-5)
    assert a.convexity == pytest.approx(
        (up + down - 2 * a.price) / (h**2 * a.price), rel=1e-4
    )
    assert np.exp(0.035) - 1 == pytest.approx(a.bond_yield, abs=1e-4)


def test_spread_raises_the_yield_and_par_coupon_gives_par():
    day, curve = "2026-01-15", flat(0.03)
    plain, risky = (
        Bond.parse("EUR 3% 2036-01-15"),
        Bond.parse("EUR 3% 2036-01-15 +100BP"),
    )
    gap = (
        bonds.analyse(risky, day, curve).bond_yield
        - bonds.analyse(plain, day, curve).bond_yield
    )
    assert gap == pytest.approx(0.01, abs=5e-4)
    coupon = bonds.par_coupon(risky, day, curve)
    par = Bond("EUR", coupon, risky.maturity, risky.spread)
    assert bonds.analyse(par, day, curve).clean == pytest.approx(100)


def test_coupons_stay_on_the_last_day_of_the_month():
    flows = Bond.parse("US 5% 2028-09-30").cash_flows("2026-12-01")
    assert list(flows.index.strftime("%m-%d")) == ["03-31", "09-30", "03-31", "09-30"]
    assert flows["Principal"].tolist() == [0, 0, 0, 100]


def test_index_earns_the_rate_when_the_curve_does_not_move():
    dates = pd.bdate_range("2025-01-15", "2026-01-15")
    curve = flat(np.full(len(dates), 0.04), dates)
    index = bonds.total_return_index(Bond.parse("EUR 3% 2030-06-01"), dates[-1], curve)
    years = (dates[-1] - dates[0]).days / 365.25
    assert index.iloc[-1] / index.iloc[0] == pytest.approx(np.exp(0.04 * years))


def test_index_falls_by_duration_when_rates_rise():
    dates = pd.DatetimeIndex(["2026-01-14", "2026-01-15"])
    curve = flat([0.03, 0.031], dates)
    bond = Bond.parse("EUR 3% 2036-01-15")
    change = bonds.total_return_index(bond, dates[-1], curve).pct_change().iloc[-1]
    macaulay = bonds.analyse(bond, dates[-1], curve).macaulay
    assert change == pytest.approx(-macaulay * 0.001 + 0.03 / 365.25, abs=5e-5)


def test_country_curve_reproduces_the_published_ten_year_yield():
    days = pd.bdate_range("2026-01-01", "2026-03-31")

    def level(beta0):
        return curves.SvenssonCurve(
            pd.DataFrame(
                {"BETA0": beta0, "BETA1": -0.01, "BETA2": 0.0, "BETA3": 0.0}
                | {"TAU1": 2.0, "TAU2": 9.0},
                index=days,
            )
        )

    months = pd.period_range("2026-01", "2026-03", freq="M")
    italy = curves.country_curve(level(0.03), level(0.035), pd.Series(0.045, months))
    assert curves.ten_year_par_yield(italy)[-1] == pytest.approx(0.045, abs=2e-5)
