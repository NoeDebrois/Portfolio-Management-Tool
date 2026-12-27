"""Runs every page of the app on simulated data."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from portfolio_tool import data

PAGES = ["risk_return", "diversification", "efficient_frontier", "capm", "performance"]


@pytest.fixture
def app():
    at = AppTest.from_file("../app.py", default_timeout=60)
    at.session_state["source"] = "Simulated data"
    return at.run()


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(app, page):
    app.switch_page(f"views/{page}.py").run()
    assert not app.exception and not app.error
    assert len(app.get("plotly_chart")) >= 2


def test_failed_download_offers_simulated_data(monkeypatch):
    def fail(*args, **kwargs):
        raise data.DataError("No connection")

    monkeypatch.setattr(data.YahooPrices, "prices", fail)
    monkeypatch.setattr(data, "ecb_short_rate", fail)
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert at.error[0].value == "No connection"
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert at.title[0].value == "Risk and return"


def test_searched_stock_is_added_and_edits_survive(monkeypatch):
    def prices(self, tickers, start):
        simulated = data.SimulatedPrices()
        names = [*simulated.ASSETS, simulated.MARKET] * 2
        used = names[: len(tickers)]
        result = simulated.prices(list(dict.fromkeys(used)), start)[used]
        result.columns = tickers
        return result

    monkeypatch.setattr(data.YahooPrices, "prices", prices)
    monkeypatch.setattr(data, "ecb_short_rate", lambda start: pd.Series([0.02, 0.02]))
    monkeypatch.setattr(data, "search_yahoo", lambda q: {"AIR.PA": "AIR.PA · Airbus"})
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    at.text_input(key="query").input("airbus").run()
    at.button[0].click().run()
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
