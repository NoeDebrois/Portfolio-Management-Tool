"""Stress tests: past crises replayed on today's portfolio, and invented shocks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from portfolio_tool.bonds import COUNTRIES, Analysis, Bond, price_from_yield


@dataclass(frozen=True)
class Episode:
    name: str
    start: date
    end: date
    story: str


EPISODES = [
    Episode(
        "Financial crisis, 2007-2009",
        date(2007, 10, 9),
        date(2009, 3, 9),
        "Stocks fell for 17 months while investors took refuge in government bonds.",
    ),
    Episode(
        "Euro debt crisis, 2011",
        date(2011, 7, 1),
        date(2011, 11, 25),
        "Investors doubted that some euro countries could repay. The yields of Italy, "
        "Spain, Portugal and Greece jumped, while German yields fell.",
    ),
    Episode(
        "Covid crash, 2020",
        date(2020, 2, 19),
        date(2020, 3, 23),
        "One of the fastest stock market falls on record, in under five weeks.",
    ),
    Episode(
        "Inflation and rate rises, 2022",
        date(2022, 1, 3),
        date(2022, 10, 12),
        "Central banks raised rates quickly. Stocks and bonds fell together. A "
        "stronger dollar softened the fall of US assets for investors in euros.",
    ),
    Episode(
        "Tariff shock, 2025",
        date(2025, 2, 19),
        date(2025, 4, 8),
        "New US tariffs hit stocks, and the dollar fell against the euro.",
    ),
]


def window_returns(prices: pd.DataFrame, start: date, end: date) -> pd.Series:
    """Return of each column between two dates, missing if it had no price yet."""
    known = prices.sort_index().ffill()
    first = known.loc[: pd.Timestamp(start)]
    last = known.loc[: pd.Timestamp(end)]
    if first.empty:
        return pd.Series(float("nan"), prices.columns)
    return last.iloc[-1] / first.iloc[-1] - 1


def replay(
    prices: pd.DataFrame,
    betas: pd.Series,
    markets: list[str],
    start: date,
    end: date,
) -> pd.DataFrame:
    """Return of each holding over a past window.

    A holding that did not trade yet gets its beta times the market's return, taken
    from the first of ``markets`` that has a price. Column ``Estimated`` marks these.
    """
    found = window_returns(prices, start, end)
    market = found[markets].dropna()
    returns = found[betas.index]
    estimated = returns.isna()
    if len(market):
        returns = returns.fillna(betas * market.iloc[0])
    return pd.DataFrame({"Return": returns, "Estimated": estimated})


def bond_shock(
    bond: Bond, analysis: Analysis, rates: float, spreads: float, dollar: float
) -> float:
    """Return in EUR of a bond after a sudden move.

    ``rates`` is added to every yield and ``spreads`` to those of euro countries other
    than Germany. ``dollar`` is the change in the value of the dollar in euros.
    """
    exposed = bond.market in COUNTRIES and bond.market != "DE"
    new_yield = analysis.bond_yield + rates + (spreads if exposed else 0.0)
    price = price_from_yield(bond, analysis.settlement, new_yield)
    change = price / analysis.price - 1
    if bond.currency == "USD":
        change = (1 + change) * (1 + dollar) - 1
    return change
