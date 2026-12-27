"""Runs every page of the app on simulated data."""

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from portfolio_tool import data
from portfolio_tool.bonds import COUNTRIES, Bond
from portfolio_tool.curves import SvenssonCurve

PAGES = [
    "risk_return",
    "diversification",
    "efficient_frontier",
    "backtest",
    "capm",
    "performance",
    "bonds",
    "cash_flows",
    "scenarios",
]


def invented_curve(market, start):
    curve = data.simulated_curve(start)
    if market == "EUR":
        return curve
    return SvenssonCurve(curve.parameters.assign(BETA0=lambda p: p["BETA0"] + 0.005))


def invented_yields(start):
    months = pd.period_range(start, pd.Timestamp.today(), freq="M")
    return pd.DataFrame(
        {name: 0.03 + 0.001 * i for i, name in enumerate(COUNTRIES)}, months
    )


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Live mode runs on invented rates; each test provides its own prices."""
    st.cache_data.clear()
    monkeypatch.setattr(data, "curve", invented_curve)
    monkeypatch.setattr(
        data,
        "ecb_usd_per_euro",
        lambda start: data.simulated_curve(start).parameters["TAU1"],
    )
    monkeypatch.setattr(
        data,
        "treasury_bonds",
        lambda: {Bond.parse("US 4.625% 2036-08-15"): "91282CRF0"},
    )
    bund = Bond.parse("DE 2.9% 2036-02-15")
    monkeypatch.setattr(
        data,
        "euro_bonds",
        lambda: {name: {} for name in COUNTRIES} | {"DE": {bund: "DE000BU2Z064"}},
    )
    monkeypatch.setattr(data, "country_yields", invented_yields)
    monkeypatch.setattr(
        data,
        "ecb_short_rate",
        lambda start: pd.Series(0.02, pd.bdate_range(start, pd.Timestamp.today())),
    )


@pytest.fixture
def app():
    at = AppTest.from_file("../app.py", default_timeout=60)
    at.session_state["source"] = "Simulated data"
    return at.run()


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(app, page):
    app.switch_page(f"views/{page}.py").run()
    assert not app.exception and not app.error
    # Past crises do not exist in simulated data.
    assert len(app.get("plotly_chart")) >= (1 if page == "scenarios" else 2)


def test_failed_download_offers_simulated_data(monkeypatch):
    def fail(*args, **kwargs):
        raise data.DataError("No connection")

    monkeypatch.setattr(data.YahooPrices, "prices", fail)
    monkeypatch.setattr(data, "ecb_short_rate", fail)
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert at.error[0].value == "No connection"
    next(b for b in at.button if b.label.startswith("Use sim")).click().run()
    assert not at.exception and not at.error
    assert at.title[0].value == "Risk and return"


@pytest.fixture
def live(monkeypatch):
    """The live app, with invented prices behind the default tickers."""

    def prices(self, tickers, start):
        simulated = data.SimulatedPrices()
        names = [*simulated.ASSETS, simulated.MARKET] * 2
        used = names[: len(tickers)]
        result = simulated.prices(list(dict.fromkeys(used)), start)[used]
        result.columns = tickers
        return result

    monkeypatch.setattr(data.YahooPrices, "prices", prices)
    return AppTest.from_file("../app.py", default_timeout=60).run()


@pytest.mark.parametrize("page", ["backtest", "bonds", "cash_flows", "scenarios"])
def test_page_runs_on_live_data(live, page):
    live.switch_page(f"views/{page}.py").run()
    assert not live.exception and not live.error
    assert len(live.get("plotly_chart")) >= 2


def test_country_bond_is_added_from_the_list(live):
    issuer = next(s for s in live.selectbox if s.label == "Issuer")
    issuer.set_value("DE").run()
    assert live.button(key="add-bond").disabled  # already a default holding
    assert "DE 2.9% 2036-02-15" in live.session_state["context"].weights.index


def test_searched_stock_is_added_and_edits_survive(live, monkeypatch):
    monkeypatch.setattr(data, "search_yahoo", lambda q: {"AIR.PA": "AIR.PA · Airbus"})
    at = live
    at.text_input(key="query").input("airbus").run()
    at.button(key="add-stock").click().run()
    assert not at.exception
    assert "AIR.PA" in at.session_state["context"].weights.index
    assert at.session_state["context"].weights.sum() == pytest.approx(1)
    assert at.text_input(key="query").value == ""

    at.radio(key="source").set_value("Simulated data").run()
    at.radio(key="source").set_value("Live market data").run()
    assert not at.exception
    assert "AIR.PA" in at.session_state["context"].weights.index


def test_block_formulas_have_delimiters_on_their_own_line():
    # Streamlit shows a formula in red when "$$" shares a line with a formula
    # that spans several lines.
    for page in (Path(__file__).parent.parent / "views").glob("*.py"):
        for line in page.read_text(encoding="utf-8").splitlines():
            assert "$$" not in line or line == "$$", page.name


def test_bond_is_added_from_the_sidebar(app):
    spread = next(n for n in app.number_input if n.label.startswith("Spread"))
    spread.set_value(60).run()
    app.button(key="add-bond").click().run()
    assert not app.exception and not app.error
    added = app.session_state["context"].weights.index[-1]
    assert Bond.parse(added).spread == pytest.approx(0.006)
    app.switch_page("views/cash_flows.py").run()
    assert not app.exception and not app.error


def test_portfolio_without_bonds_still_opens_the_bond_pages(app):
    stocks = pd.DataFrame({"Holding": ["Sim Tech", "Sim Bank"], "Weight": [1.0, 1.0]})
    app.session_state["rows-Simulated data"] = stocks
    app.session_state["version-Simulated data"] = 99
    for page in ("bonds", "cash_flows"):
        app.switch_page(f"views/{page}.py").run()
        assert not app.exception and not app.error
        assert "no bond yet" in app.info[0].value
