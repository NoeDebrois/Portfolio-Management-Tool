"""Market data. Prices are always returned in EUR.

A price source is any object with a ``prices(tickers, start)`` method, so
Yahoo Finance can be replaced without touching the rest of the app.
"""

from __future__ import annotations

import gzip
import io
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Protocol

import numpy as np
import pandas as pd
import requests

from portfolio_tool.bonds import COUNTRIES, Bond
from portfolio_tool.curves import GridCurve, SvenssonCurve, bootstrap_par_yields

ECB_URL = "https://data-api.ecb.europa.eu/service/data/{key}"
ECB_3M_AAA = "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_3M"
ECB_CURVES = {"EUR": "G_N_A", "EUR-ALL": "G_N_C"}  # AAA rated, all ratings
ECB_SITE = "https://www.ecb.europa.eu"
ASSET_LIST_PAGE = "/mopo/coll/assets/html/list-MID.en.html"
SVENSSON = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]
TREASURY_YIELDS_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all"
)
TREASURY_AUCTIONS_URL = (
    "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/"
    "v1/accounting/od/auctions_query"
)
# Maturities that the Treasury has published without a break since 2006.
TREASURY_COLUMNS = {
    "1 Mo": 1 / 12, "3 Mo": 0.25, "6 Mo": 0.5, "1 Yr": 1, "2 Yr": 2, "3 Yr": 3,
    "5 Yr": 5, "7 Yr": 7, "10 Yr": 10, "20 Yr": 20, "30 Yr": 30,
}  # fmt: skip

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


def _get(url: str, source: str, **params) -> requests.Response:
    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
    except requests.RequestException as error:
        raise DataError(f"{source} could not be reached: {error}") from error
    return response


def _ecb(key: str, start: date) -> pd.DataFrame:
    """An ECB query as a table with one row per date and one column per series."""
    response = _get(
        ECB_URL.format(key=key),
        "The ECB",
        startPeriod=start.isoformat(),
        format="csvdata",
    )
    try:
        table = pd.read_csv(io.StringIO(response.text))
        table["TIME_PERIOD"] = pd.to_datetime(table["TIME_PERIOD"])
        wide = table.pivot(index="TIME_PERIOD", columns="KEY", values="OBS_VALUE")
    except (KeyError, ValueError) as error:
        raise DataError("The ECB returned data in an unknown format.") from error
    wide = wide.dropna().sort_index()
    if wide.empty:
        raise DataError("The ECB returned no data.")
    return wide


def ecb_short_rate(start: date) -> pd.Series:
    """Daily 3-month spot rate of AAA euro area government bonds, as a decimal.

    The ECB quotes it with continuous compounding. For weekly or monthly
    periods that is almost exactly the nominal annual rate the app works with.
    """
    return _ecb(ECB_3M_AAA, start).iloc[:, 0] / 100


def ecb_usd_per_euro(start: date) -> pd.Series:
    return _ecb("EXR/D.USD.EUR.SP00.A", start).iloc[:, 0]


def ecb_curve(market: str, start: date) -> SvenssonCurve:
    key = f"YC/B.U2.EUR.4F.{ECB_CURVES[market]}.SV_C_YM." + "+".join(SVENSSON)
    table = _ecb(key, start)
    table.columns = [column.rsplit(".", 1)[-1] for column in table.columns]
    if set(table.columns) != set(SVENSSON):
        raise DataError("The ECB curve is incomplete.")
    betas = [name for name in SVENSSON if name.startswith("BETA")]
    table[betas] /= 100
    return SvenssonCurve(table[SVENSSON])


def treasury_curve(start: date) -> GridCurve:
    def year(y: int) -> pd.DataFrame:
        response = _get(
            TREASURY_YIELDS_URL.format(year=y),
            "The US Treasury",
            type="daily_treasury_yield_curve",
            field_tdr_date_value=y,
            _format="csv",
        )
        try:
            table = pd.read_csv(io.StringIO(response.text))
            table.index = pd.to_datetime(table["Date"], format="%m/%d/%Y")
            return table[list(TREASURY_COLUMNS)]
        except (KeyError, ValueError) as error:
            # The file of a new year has no rows until its first working day.
            if y == date.today().year:
                return pd.DataFrame(columns=list(TREASURY_COLUMNS))
            raise DataError("The US Treasury sent an unknown format.") from error

    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(year, range(start.year, date.today().year + 1)))
    par = pd.concat([p for p in parts if len(p)]).astype(float).dropna().sort_index()
    par = par[par.index >= pd.Timestamp(start)].rename(columns=TREASURY_COLUMNS) / 100
    if par.empty:
        raise DataError("The US Treasury returned no yields.")
    return bootstrap_par_yields(par)


def country_yields(start: date) -> pd.DataFrame:
    """Average 10-year government bond yield, one row per month and column per country.

    These are the ECB's long-term interest rates for convergence purposes.
    """
    countries = "+".join(COUNTRIES)
    response = _get(
        ECB_URL.format(key=f"IRS/M.{countries}.L.L40.CI.0000.EUR.N.Z"),
        "The ECB",
        startPeriod=f"{start:%Y-%m}",
        format="csvdata",
    )
    try:
        table = pd.read_csv(io.StringIO(response.text))
        table["Month"] = pd.PeriodIndex(table["TIME_PERIOD"], freq="M")
        wide = table.pivot(index="Month", columns="REF_AREA", values="OBS_VALUE")
        return wide.reindex(columns=list(COUNTRIES)).sort_index() / 100
    except (KeyError, ValueError) as error:
        raise DataError("The ECB returned data in an unknown format.") from error


def curve(market: str, start: date) -> SvenssonCurve | GridCurve:
    """One of the published curves. Countries are built from these by the caller."""
    return treasury_curve(start) if market == "US" else ecb_curve(market, start)


def treasury_bonds() -> dict[Bond, str]:
    """Outstanding fixed-rate US notes and bonds with their CUSIP, shortest first."""
    response = _get(
        TREASURY_AUCTIONS_URL,
        "The US Treasury",
        **{
            "fields": "cusip,int_rate,maturity_date,inflation_index_security,"
            "floating_rate",
            "filter": "security_type:in:(Note,Bond),"
            f"maturity_date:gt:{date.today().isoformat()}",
            "page[size]": 5000,
        },
    )
    try:
        # A bond auctioned several times appears once per auction.
        found = {
            Bond(
                "US",
                round(float(row["int_rate"]) / 100, 7),
                date.fromisoformat(row["maturity_date"]),
            ): row["cusip"]
            for row in response.json()["data"]
            if row["int_rate"] != "null"
            and row["inflation_index_security"] != "Yes"
            and row["floating_rate"] != "Yes"
        }
    except (KeyError, ValueError) as error:
        raise DataError("The US Treasury sent an unknown format.") from error
    return _by_maturity(found)


def _by_maturity(found: dict[Bond, str]) -> dict[Bond, str]:
    return dict(sorted(found.items(), key=lambda x: (x[0].maturity, x[0].coupon)))


# How to recognise ordinary bonds in the ECB list. It marks inflation-linked bonds as
# fixed-rate, and also holds private placements, savings notes and amortising bonds.
# ISIN prefixes and the days on which each country's bonds mature tell them apart.
ISIN_PREFIX = {country: country for country in COUNTRIES} | {
    "BE": "BE0000",
    "PT": "PTOTE",
}


def _is_ordinary(country: str, isin: str, maturity: date) -> bool:
    if not isin.startswith(ISIN_PREFIX[country]):
        return False
    day = (maturity.month, maturity.day)
    if country == "DE":
        return not isin.startswith("DE00010305")  # inflation-linked Bunds
    if country == "FR":
        return day not in {(3, 1), (7, 25)}  # OATi and OAT€i
    if country == "IT":
        # Linked and retail bonds mature on other days, as do some ordinary ones.
        return maturity.day == 1
    if country == "ES":
        return not date(maturity.year, 11, 28) <= maturity <= date(maturity.year, 12, 2)
    if country == "IE":
        return maturity.day != 20  # amortising bonds
    return True


def parse_eligible_assets(content: bytes) -> dict[str, dict[Bond, str]]:
    """Ordinary government bonds with their ISIN, by country, from the ECB file."""
    try:
        table = pd.read_csv(
            io.BytesIO(content), encoding="utf-16", sep="\t", dtype=str
        ).rename(columns=str.strip)
        table = table[
            (table["ISSUER_GROUP"] == "IG2")  # central governments
            & (table["COUPON_DEFINITION"] == "CD4")  # fixed rate
            & (table["DENOMINATION"] == "EUR")
        ]
        table = table.assign(
            country=table["ISSUER_RESIDENCE"].str[2:],
            maturity=pd.to_datetime(
                table["MATURITY_DATE"].str[:10], format="%d/%m/%Y"
            ).dt.date,
            issued=pd.to_datetime(table["ISSUANCE_DATE"].str[:10], format="%d/%m/%Y"),
            coupon=table["COUPON_RATE (%)"].astype(float) / 100,
        ).sort_values("issued", ascending=False)
    except (KeyError, ValueError) as error:
        raise DataError("The ECB's bond list has an unknown format.") from error
    today = date.today()
    longest = date(today.year + 30, 12, 31)
    result: dict[str, dict[Bond, str]] = {country: {} for country in COUNTRIES}
    for row in table.itertuples():
        if (
            row.country in COUNTRIES
            and today < row.maturity <= longest
            and _is_ordinary(row.country, row.ISIN_CODE, row.maturity)
        ):
            # Germany's green twins share all terms; the older bond's ISIN is kept.
            bond = Bond(row.country, round(row.coupon, 7), row.maturity)
            result[row.country][bond] = row.ISIN_CODE
    return {country: _by_maturity(found) for country, found in result.items()}


def euro_bonds() -> dict[str, dict[Bond, str]]:
    """Bonds of each country in the ECB's daily list of eligible marketable assets."""
    page = _get(ECB_SITE + ASSET_LIST_PAGE, "The ECB's website").text
    link = re.search(r'"(/[^"]*/ea_csv_\d{6}\.csv\.gz)"', page)
    if not link:
        raise DataError("The ECB's bond list was not found on its page.")
    content = _get(ECB_SITE + link[1], "The ECB's website").content
    if content[:2] == b"\x1f\x8b":
        content = gzip.decompress(content)
    found = parse_eligible_assets(content)
    if not any(found.values()):
        raise DataError("The ECB's bond list has no government bonds.")
    return found


def simulated_curve(start: date) -> SvenssonCurve:
    """An invented euro curve whose level and slope move at random."""
    days = pd.bdate_range(start, date.today())

    def path(seed: int, volatility: float) -> np.ndarray:
        draws = np.random.default_rng([11, seed]).normal(size=len(days))
        return ((draws - draws.mean()) * volatility / np.sqrt(260)).cumsum()

    level, slope = path(0, 0.007), path(1, 0.006)
    return SvenssonCurve(
        pd.DataFrame(
            {
                "BETA0": 0.032 + level,
                "BETA1": -0.012 + slope,
                "BETA2": -0.005,
                "BETA3": 0.004,
                "TAU1": 2.0,
                "TAU2": 9.0,
            },
            index=days,
        )
    )
