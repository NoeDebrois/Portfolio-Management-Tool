"""Pieces shared by the pages."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
import streamlit as st

from portfolio_tool import data, plots, stats
from portfolio_tool.bonds import COUNTRIES, Bond, total_return_index
from portfolio_tool.curves import country_curve

LIVE, SIMULATED = "Live market data", "Simulated data"
SIX_HOURS = 6 * 3600


@st.cache_data(ttl=SIX_HOURS, max_entries=20, show_spinner="Loading yield curves…")
def load_curve(source: str, market: str, start: date):
    """Yield curve history of a bond market. Countries are built from the ECB curves."""
    if source == SIMULATED:
        return data.simulated_curve(start)
    if market not in COUNTRIES:
        return data.curve(market, start)
    try:
        return country_curve(
            load_curve(source, "EUR", start),
            load_curve(source, "EUR-ALL", start),
            load_country_yields(start)[market],
        )
    except ValueError as error:
        raise data.DataError(f"No recent yields for {COUNTRIES[market]}.") from error


@st.cache_data(ttl=SIX_HOURS, show_spinner="Loading country yields…")
def load_country_yields(start: date) -> pd.DataFrame:
    return data.country_yields(start)


@st.cache_data(ttl=SIX_HOURS, show_spinner="Loading euro area bonds…")
def load_euro_bonds() -> dict[str, dict[Bond, str]]:
    return data.euro_bonds()


@st.cache_data(ttl=SIX_HOURS, show_spinner="Loading the list of bonds…")
def load_bond_list(country: str) -> dict[Bond, str]:
    """Bonds of one country with their ISIN or, for the US, their CUSIP."""
    return data.treasury_bonds() if country == "US" else load_euro_bonds()[country]


@st.cache_data(ttl=SIX_HOURS, show_spinner="Loading exchange rates…")
def load_usd_per_euro(start: date) -> pd.Series:
    return data.ecb_usd_per_euro(start)


def bond_prices(source: str, name: str, start: date) -> pd.Series:
    bond = Bond.parse(name)
    if source == SIMULATED and bond.market != "EUR":
        raise data.DataError("Simulated data only has EUR bonds.")
    curve = load_curve(source, bond.market, start)
    today = curve.dates[-1]
    if pd.Timestamp(bond.maturity) <= today:
        raise data.DataError(f"{name} has already matured.")
    index = total_return_index(bond, today, curve)
    if bond.currency == "EUR":
        return index
    rate = load_usd_per_euro(start).to_frame(bond.currency)
    return data.to_eur(index, bond.currency, rate)


@st.cache_data(ttl=SIX_HOURS, show_spinner="Loading prices…")
def load_stocks(source: str, tickers: tuple[str, ...], start: date) -> pd.DataFrame:
    provider = data.YahooPrices() if source == LIVE else data.SimulatedPrices()
    return provider.prices(list(tickers), start)


def load_prices(source: str, symbols: tuple[str, ...], start: date) -> pd.DataFrame:
    """Stock prices and bond indexes in EUR, one column per symbol."""
    bond_names = [s for s in symbols if Bond.parse(s)]
    unreadable = [s for s in symbols if "%" in s and s not in bond_names]
    if unreadable:
        raise data.DataError(
            f"Could not read the bond {unreadable[0]}. Write it like DE 2.9% 2036-02-15."
        )
    stocks = tuple(s for s in symbols if s not in bond_names)
    parts = [load_stocks(source, stocks, start)] if stocks else []
    parts += [bond_prices(source, name, start).rename(name) for name in bond_names]
    return pd.concat(parts, axis=1).sort_index()[list(symbols)]


@st.cache_data(ttl=SIX_HOURS, show_spinner="Loading the ECB rate…")
def load_short_rate(start: date) -> pd.Series:
    return data.ecb_short_rate(start)


@dataclass(frozen=True)
class Context:
    """The user's settings and the returns every page works from."""

    weights: pd.Series
    returns: pd.DataFrame
    market: pd.Series
    risk_free: float
    periods: int
    frequency: str
    source: str
    start: date

    @property
    def bonds(self) -> dict[str, Bond]:
        found = {name: Bond.parse(name) for name in self.weights.index}
        return {name: bond for name, bond in found.items() if bond}

    @property
    def portfolio(self) -> pd.Series:
        return stats.portfolio_returns(self.returns, self.weights)

    @property
    def everything(self) -> pd.DataFrame:
        """Holdings, then the user's portfolio, then the benchmark."""
        table = self.returns.drop(columns=self.market.name, errors="ignore")
        return table.assign(
            **{"Your portfolio": self.portfolio, self.market.name: self.market}
        )


def context() -> Context:
    return st.session_state["context"]


def theme() -> plots.Theme:
    return plots.DARK if st.context.theme.type == "dark" else plots.LIGHT


def show(figure, key: str):
    st.plotly_chart(
        figure, theme=None, width="stretch", key=key, config={"displaylogo": False}
    )


def curve(market: str):
    """Yield curve history for one of the bond markets."""
    c = context()
    return load_curve(c.source, market, c.start)


def portfolio_value() -> float:
    """Amount invested, shared by the pages that show euros."""
    st.session_state.setdefault("saved-value", 100_000)
    value = st.number_input(
        "Portfolio value (€)", 1_000, 100_000_000, st.session_state["saved-value"],
        1_000, format="%d",
    )  # fmt: skip
    st.session_state["saved-value"] = value
    return value


def percent_table(table: pd.DataFrame, plain: tuple[str, ...] = ()):
    """Show a table as percentages, except the ``plain`` columns."""
    formats = {c: "{:.2f}" if c in plain else "{:.1%}" for c in table.columns}
    # Adding zero turns the -0.0 left by rounding into 0.0.
    table = table.round({c: 2 if c in plain else 3 for c in table.columns}) + 0.0
    st.dataframe(table.style.format(formats, na_rep="n/a"), width="stretch")
