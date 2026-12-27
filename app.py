"""Portfolio Management Tool: entry point and shared settings."""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from portfolio_tool import data, stats
from views.common import Context

st.set_page_config("Portfolio Management Tool", ":material/monitoring:", layout="wide")

LIVE, SIMULATED = "Live market data", "Simulated data"
SIX_HOURS = 6 * 3600
MAX_HOLDINGS = 15
DEFAULTS = {
    LIVE: (["MSFT", "JNJ", "JPM", "KO", "MC.PA", "SAP.DE", "TTE.PA"], "IWDA.AS"),
    SIMULATED: (list(data.SimulatedPrices.ASSETS), data.SimulatedPrices.MARKET),
}


@st.cache_data(ttl=SIX_HOURS, show_spinner="Loading prices…")
def load_prices(source: str, tickers: tuple[str, ...], start: date) -> pd.DataFrame:
    provider = data.YahooPrices() if source == LIVE else data.SimulatedPrices()
    return provider.prices(list(tickers), start)


@st.cache_data(ttl=SIX_HOURS, show_spinner="Loading the ECB rate…")
def load_short_rate(start: date) -> pd.Series:
    return data.ecb_short_rate(start)


@st.cache_data(ttl=SIX_HOURS, show_spinner="Searching…")
def search(query: str) -> dict[str, str]:
    return data.search_yahoo(query)


# The table widget only remembers edits made to the rows it was given. To change
# those rows from code, we store new ones and give the widget a new key.
def reset_table(source: str, rows: pd.DataFrame):
    st.session_state[f"rows-{source}"] = rows.reset_index(drop=True)
    st.session_state[f"version-{source}"] = (
        st.session_state.get(f"version-{source}", 0) + 1
    )


def keep_edits():
    """Streamlit forgets a widget that is not shown, so save both tables."""
    for source in DEFAULTS:
        if f"edited-{source}" in st.session_state:
            reset_table(source, st.session_state[f"edited-{source}"])


def use_simulated():
    keep_edits()
    st.session_state["source"] = SIMULATED


def add_holding(ticker: str):
    rows = st.session_state[f"edited-{LIVE}"].dropna()
    weight = rows["Weight"].mean() if rows["Weight"].sum() > 0 else 1.0
    new = pd.DataFrame({"Holding": [ticker], "Weight": [weight]})
    reset_table(LIVE, pd.concat([rows, new]))
    st.session_state["query"] = ""


def ticker_search(held: set[str]):
    query = st.text_input(
        "Add a stock or ETF", placeholder="Company name or ticker", key="query"
    ).strip()
    if not query:
        return
    try:
        matches = search(query)
    except data.DataError:
        st.warning("The search is not available. Type the ticker in the table below.")
        return
    if not matches:
        st.caption("No stock or ETF found.")
        return
    ticker = st.selectbox("Matches", list(matches), format_func=matches.get)
    full = len(held) >= MAX_HOLDINGS
    st.button(
        "Already in your portfolio" if ticker in held else f"Add {ticker}",
        on_click=add_holding,
        args=(ticker,),
        disabled=ticker in held or full,
        type="primary",
        width="stretch",
    )
    if full:
        st.caption(f"The limit is {MAX_HOLDINGS} holdings. Remove one first.")


pages = st.navigation(
    [
        st.Page("views/risk_return.py", title="Risk and return", icon=":material/show_chart:", default=True),
        st.Page("views/diversification.py", title="Diversification", icon=":material/hub:"),
        st.Page("views/efficient_frontier.py", title="Efficient frontier", icon=":material/target:"),
        st.Page("views/capm.py", title="Beta and CAPM", icon=":material/timeline:"),
        st.Page("views/performance.py", title="Performance", icon=":material/leaderboard:"),
    ]
)  # fmt: skip

with st.sidebar:
    st.header("Your portfolio")
    source = st.radio("Data", [LIVE, SIMULATED], key="source", on_change=keep_edits)
    tickers, benchmark = DEFAULTS[source]
    if f"rows-{source}" not in st.session_state:
        reset_table(
            source, pd.DataFrame({"Holding": tickers, "Weight": [1.0] * len(tickers)})
        )
    rows = st.session_state[f"rows-{source}"]
    if source == LIVE:
        edited = st.session_state.get(f"edited-{LIVE}", rows)
        ticker_search(set(edited["Holding"].dropna().str.strip().str.upper()))
    table = st.data_editor(
        rows,
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        key=f"holdings-{source}-{st.session_state[f'version-{source}']}",
        column_config={
            "Holding": st.column_config.TextColumn(required=True),
            "Weight": st.column_config.NumberColumn(
                min_value=0.0, default=1.0, required=True, format="%.2f"
            ),
        },
    )
    st.session_state[f"edited-{source}"] = table
    st.caption(
        ("" if source == LIVE else "Invented assets, to try the app offline. ")
        + "Weights are rescaled to 100%. To remove a holding, tick its row and click "
        "the bin icon above the table."
    )
    if source == LIVE:
        benchmark = st.text_input(
            "Benchmark", benchmark, help="IWDA.AS is a world equity ETF quoted in EUR."
        )
    years = st.slider("Years of history", 2, 15, 7)
    frequency = st.radio("Return period", list(stats.PERIODS_PER_YEAR), horizontal=True)

    start = date.today() - timedelta(days=round(365.25 * years))
    suggested, rate_note = 2.0, "Default used because the ECB rate is not loaded."
    if source == LIVE:
        try:
            suggested = round(float(load_short_rate(start).mean()) * 100, 2)
            rate_note = "Default: average ECB 3-month AAA rate over the period."
        except data.DataError:
            rate_note = "The ECB rate could not be loaded, so 2% is used."
    else:
        rate_note = "2% is the rate used to simulate the data."
    risk_free = (
        st.number_input(
            "Risk-free rate (% a year)", -2.0, 15.0, suggested, 0.1,
            key=f"rf-{source}-{years}-{suggested}", help=rate_note,
        )
        / 100
    )  # fmt: skip
    st.caption(rate_note)

holdings = table.dropna()
names = holdings["Holding"].astype(str).str.strip()
if source == LIVE:
    names, benchmark = names.str.upper(), benchmark.strip().upper()
weights = holdings["Weight"].groupby(names.to_numpy(), sort=False).sum()
weights = weights[weights.index != ""]
if not 2 <= len(weights) <= MAX_HOLDINGS or weights.sum() <= 0 or not benchmark:
    st.info(
        f"Enter 2 to {MAX_HOLDINGS} holdings with a positive total weight, and a benchmark."
    )
    st.stop()
weights = weights / weights.sum()

try:
    symbols = tuple(dict.fromkeys([*weights.index, benchmark]))
    prices = load_prices(source, symbols, start)
    returns = stats.to_returns(prices, frequency)
except data.DataError as error:
    st.error(str(error))
    st.button("Use simulated data instead", on_click=use_simulated)
    st.stop()
if len(returns) < 24:
    st.error("These holdings share fewer than 24 periods of history.")
    st.stop()

if source == SIMULATED:
    st.warning("Simulated data: these assets are invented.", icon=":material/science:")

first_prices = prices.apply(pd.Series.first_valid_index)
if first_prices.max() - first_prices.min() > timedelta(days=60):
    st.info(
        f"{first_prices.idxmax()} only has prices from {first_prices.max():%d %b %Y}, "
        "so every calculation starts there.",
        icon=":material/event:",
    )

st.session_state["context"] = Context(
    weights=weights,
    returns=returns[weights.index],
    market=returns[benchmark].rename(benchmark),
    risk_free=risk_free,
    periods=stats.PERIODS_PER_YEAR[frequency],
    frequency=frequency.lower(),
)
pages.run()
st.caption(
    f"{returns.index[0]:%d %b %Y} to {returns.index[-1]:%d %b %Y}, {len(returns)} "
    f"{frequency.lower()} returns in EUR. For education only, not investment advice."
)
