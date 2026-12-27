from datetime import date

import pandas as pd
import pytest

from portfolio_tool import data

DAYS = pd.date_range("2024-01-01", periods=3)


def test_foreign_prices_are_divided_by_the_euro_rate():
    # The FX series misses a day, so the previous rate is carried forward.
    fx = pd.DataFrame({"USD": [1.25, 1.0]}, [DAYS[0], DAYS[2]])
    result = data.to_eur(pd.Series([100.0, 100.0, 100.0], DAYS), "USD", fx)
    assert result.tolist() == [80, 80, 100]


def test_pence_are_converted_to_pounds():
    fx = pd.DataFrame({"GBP": [0.8] * 3}, DAYS)
    result = data.to_eur(pd.Series([800.0] * 3, DAYS), "GBp", fx)
    assert result.tolist() == pytest.approx([10, 10, 10])


def test_ecb_rate_is_parsed_as_a_decimal(monkeypatch):
    class Response:
        text = "KEY,TIME_PERIOD,OBS_VALUE\nx,2024-01-03,3.8\nx,2024-01-02,3.9\n"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(data.requests, "get", lambda *a, **k: Response())
    rate = data.ecb_short_rate(date(2024, 1, 1))
    assert rate.tolist() == pytest.approx([0.039, 0.038])


def test_unknown_simulated_asset_is_reported():
    with pytest.raises(data.DataError, match="MSFT"):
        data.SimulatedPrices().prices(["MSFT"], date(2024, 1, 1))
