"""Market data. Prices are always returned in EUR.

A price source is any object with a ``prices(tickers, start)`` method, so
Yahoo Finance can be replaced without touching the rest of the app.
"""

from __future__ import annotations

import io
from datetime import date
from typing import Protocol

import numpy as np
import pandas as pd
import requests

ECB_URL = "https://data-api.ecb.europa.eu/service/data/YC/{key}"
ECB_3M_AAA = "B.U2.EUR.4F.G_N_A.SV_C_YM.SR_3M"

# Yahoo quotes some markets in hundredths of the currency.
MINOR_UNITS = {"GBp": "GBP", "GBX": "GBP", "ILA": "ILS", "ZAc": "ZAR"}


class DataError(RuntimeError):
    """Data is missing or could not be downloaded."""


class PriceSource(Protocol):
    def prices(self, tickers: list[str], start: date) -> pd.DataFrame:
        """Total-return prices in EUR, one column per ticker."""


def to_eur(prices: pd.Series, currency: str, fx: pd.DataFrame) -> pd.Series:
    """Convert a price series to EUR.

    ``fx`` holds units of foreign currency per euro, one column per currency.
    """
    if currency in MINOR_UNITS:
        prices, currency = prices / 100, MINOR_UNITS[currency]
    if currency == "EUR":
        return prices
    rate = fx[currency].dropna()
    rate = rate.reindex(prices.index.union(rate.index)).ffill()
    return prices / rate.reindex(prices.index)


class YahooPrices:
    """Prices from Yahoo Finance through the unofficial yfinance package,
    adjusted for splits and dividends."""

    def _close(self, symbols: list[str], start: date) -> pd.DataFrame:
        import yfinance as yf

        try:
            data = yf.download(
                symbols,
                start=start,
                auto_adjust=True,
                progress=False,
                group_by="column",
                multi_level_index=True,
            )
        except Exception as error:
            raise DataError(f"Yahoo Finance could not be reached: {error}") from error
        if data is None or data.empty:
            raise DataError("Yahoo Finance returned no prices.")
        close = data["Close"].dropna(axis=1, how="all")
        close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
        missing = sorted(set(symbols) - set(close.columns))
        if missing:
            raise DataError("No prices found for: " + ", ".join(missing))
        return close[symbols]

    def _currency(self, ticker: str) -> str:
        import yfinance as yf

        try:
            currency = yf.Ticker(ticker).get_history_metadata().get("currency")
        except Exception as error:
            raise DataError(f"Could not find the currency of {ticker}.") from error
        if not currency:
            raise DataError(f"Could not find the currency of {ticker}.")
        return currency

    def prices(self, tickers: list[str], start: date) -> pd.DataFrame:
        close = self._close(tickers, start)
        currencies = {t: self._currency(t) for t in tickers}
        major = {MINOR_UNITS.get(c, c) for c in currencies.values()} - {"EUR"}
        fx = pd.DataFrame()
        if major:
            fx = self._close([f"EUR{c}=X" for c in sorted(major)], start)
            fx.columns = [symbol[3:6] for symbol in fx.columns]
        return pd.DataFrame(
            {t: to_eur(close[t].dropna(), currencies[t], fx) for t in tickers}
        )


def search_yahoo(query: str) -> dict[str, str]:
    """Stocks and ETFs matching a name or ticker, as {ticker: description}."""
    import yfinance as yf

    try:
        quotes = yf.Search(query, max_results=10, news_count=0).quotes
    except Exception as error:
        raise DataError(f"The search failed: {error}") from error
    return {
        q["symbol"]: " · ".join(
            [
                q["symbol"],
                " ".join((q.get("longname") or q.get("shortname") or "").split()),
                q.get("exchDisp") or "",
            ]
        )
        for q in quotes
        if q.get("quoteType") in ("EQUITY", "ETF")
    }


class SimulatedPrices:
    """Invented assets drawn from a one-factor model. Not market data.

    The random shocks are centred, so average returns over the chosen window
    match the model instead of depending on the luck of the draw.
    """

    #        beta, own volatility, yearly drift above the model
    ASSETS = {
        "Sim Tech": (1.35, 0.20, 0.030),
        "Sim Bank": (1.20, 0.18, -0.005),
        "Sim Luxury": (1.10, 0.19, 0.015),
        "Sim Energy": (0.90, 0.21, 0.000),
        "Sim Health": (0.65, 0.13, 0.010),
        "Sim Staples": (0.50, 0.11, 0.005),
        "Sim Utility": (0.45, 0.13, -0.010),
    }
    MARKET = "Sim Market"

    def prices(self, tickers: list[str], start: date) -> pd.DataFrame:
        unknown = sorted(set(tickers) - set(self.ASSETS) - {self.MARKET})
        if unknown:
            raise DataError("Not a simulated asset: " + ", ".join(unknown))
        days = pd.bdate_range(start, date.today())
        step = 1 / 260

        def shocks(seed: int, volatility: float) -> np.ndarray:
            draws = np.random.default_rng([7, seed]).normal(size=len(days))
            return (draws - draws.mean()) * volatility * np.sqrt(step)

        rate = 0.02 * step
        market = 0.075 * step + shocks(0, 0.16)
        columns = {self.MARKET: market}
        for i, (name, (beta, own_vol, drift)) in enumerate(self.ASSETS.items(), 1):
            columns[name] = (
                rate + drift * step + beta * (market - rate) + shocks(i, own_vol)
            )
        return 100 * (1 + pd.DataFrame(columns, index=days)).cumprod()[tickers]


def ecb_short_rate(start: date) -> pd.Series:
    """Daily 3-month spot rate of AAA euro area government bonds, as a decimal.

    The ECB quotes it with continuous compounding. For weekly or monthly
    periods that is almost exactly the nominal annual rate the app works with.
    """
    try:
        response = requests.get(
            ECB_URL.format(key=ECB_3M_AAA),
            params={"startPeriod": start.isoformat(), "format": "csvdata"},
            timeout=20,
        )
        response.raise_for_status()
        table = pd.read_csv(io.StringIO(response.text))
        dates = pd.to_datetime(table["TIME_PERIOD"])
        rate = pd.Series(table["OBS_VALUE"].to_numpy() / 100, dates).dropna()
    except (requests.RequestException, KeyError, ValueError) as error:
        raise DataError(f"The ECB rate could not be loaded: {error}") from error
    if rate.empty:
        raise DataError("The ECB returned no rates.")
    return rate.sort_index()
