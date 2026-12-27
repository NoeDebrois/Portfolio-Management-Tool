"""Runs every page of the app on simulated data."""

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
