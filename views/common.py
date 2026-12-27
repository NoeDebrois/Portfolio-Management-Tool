"""Pieces shared by the pages."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
import streamlit as st

from portfolio_tool import data, plots, stats
from portfolio_tool.bonds import Bond

LIVE, SIMULATED = "Live market data", "Simulated data"
SIX_HOURS = 6 * 3600


@st.cache_data(ttl=SIX_HOURS, max_entries=20, show_spinner="Loading yield curves…")
def load_curve(source: str, market: str, start: date):
    return data.curve(market, start) if source == LIVE else data.simulated_curve(start)


@st.cache_data(ttl=SIX_HOURS, show_spinner="Loading exchange rates…")
def load_usd_per_euro(start: date) -> pd.Series:
    return data.ecb_usd_per_euro(start)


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


def percent_table(table: pd.DataFrame, plain: tuple[str, ...] = ()):
    """Show a table as percentages, except the ``plain`` columns."""
    formats = {c: "{:.2f}" if c in plain else "{:.1%}" for c in table.columns}
    # Adding zero turns the -0.0 left by rounding into 0.0.
    table = table.round({c: 2 if c in plain else 3 for c in table.columns}) + 0.0
    st.dataframe(table.style.format(formats, na_rep="n/a"), width="stretch")
