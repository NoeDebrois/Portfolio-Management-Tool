"""Pieces shared by the pages."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from portfolio_tool import plots, stats


@dataclass(frozen=True)
class Context:
    """The user's settings and the returns every page works from."""

    weights: pd.Series
    returns: pd.DataFrame
    market: pd.Series
    risk_free: float
    periods: int
    frequency: str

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


def percent_table(table: pd.DataFrame, plain: tuple[str, ...] = ()):
    """Show a table as percentages, except the ``plain`` columns."""
    formats = {c: "{:.2f}" if c in plain else "{:.1%}" for c in table.columns}
    # Adding zero turns the -0.0 left by rounding into 0.0.
    table = table.round({c: 2 if c in plain else 3 for c in table.columns}) + 0.0
    st.dataframe(table.style.format(formats, na_rep="n/a"), width="stretch")
