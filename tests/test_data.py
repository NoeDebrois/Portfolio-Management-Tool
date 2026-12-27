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


def test_only_ordinary_government_bonds_are_kept():
    year = date.today().year + 8
    header = (
        "ISIN_CODE\tDENOMINATION\tISSUANCE_DATE\tMATURITY_DATE\tCOUPON_RATE (%)\t"
        "ISSUER_RESIDENCE\tISSUER_GROUP\tCOUPON_DEFINITION"
    )
    rows = [
        ("FR0000000001", "25/05", "2.5", "IRFR", "IG2", "CD4"),  # kept
        ("FR0000000002", "25/07", "0.1", "IRFR", "IG2", "CD4"),  # inflation-linked
        ("FR0000000003", "25/05", "2.5", "IRFR", "IG4", "CD4"),  # a bank
        ("IT0000000001", "01/03", "3.5", "IRIT", "IG2", "CD4"),  # kept
        ("IT0000000002", "15/05", "1.3", "IRIT", "IG2", "CD4"),  # inflation-linked
        ("XS0000000001", "01/03", "4", "IRIT", "IG2", "CD4"),  # private placement
        ("DE0001030559", "15/04", "0.6", "IRDE", "IG2", "CD4"),  # inflation-linked
        ("DE0000000001", "15/02", "0", "IRDE", "IG2", "CD1"),  # zero coupon
    ]
    lines = [
        f"{isin}\tEUR\t01/01/2020 00:00:00\t{day}/{year} 00:00:00\t{coupon}\t{rest}"
        for isin, day, coupon, *others in rows
        for rest in ["\t".join(others)]
    ]
    found = data.parse_eligible_assets("\n".join([header, *lines]).encode("utf-16"))
    kept = [isin for country in found.values() for isin in country.values()]
    assert kept == ["FR0000000001", "IT0000000001"]
    assert [b.name for b in found["FR"]] == [f"FR 2.5% {year}-05-25"]
