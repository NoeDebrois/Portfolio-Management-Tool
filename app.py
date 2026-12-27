"""Portfolio Management Tool: entry point and shared settings."""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from portfolio_tool import data, stats
from views.common import Context

st.set_page_config("Portfolio Management Tool", ":material/monitoring:", layout="wide")

LIVE, SIMULATED = "Live market data", "Simulated data"
SIX_HOURS = 6 * 3600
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


def use_simulated():
    st.session_state["source"] = SIMULATED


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
    source = st.radio("Data", [LIVE, SIMULATED], key="source")
    tickers, benchmark = DEFAULTS[source]
    st.caption(
        "Yahoo Finance tickers. Weights are rescaled to 100%."
        if source == LIVE
        else "Invented assets, to try the app offline. Weights are rescaled to 100%."
    )
    table = st.data_editor(
        pd.DataFrame({"Holding": tickers, "Weight": [1.0] * len(tickers)}),
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        key=f"holdings-{source}",
        column_config={
            "Holding": st.column_config.TextColumn(required=True),
            "Weight": st.column_config.NumberColumn(
                min_value=0.0, default=1.0, required=True, format="%.2f"
            ),
        },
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
if not 2 <= len(weights) <= 15 or weights.sum() <= 0 or not benchmark:
    st.info("Enter 2 to 15 holdings with a positive total weight, and a benchmark.")
    st.stop()
weights = weights / weights.sum()

try:
    symbols = tuple(dict.fromkeys([*weights.index, benchmark]))
    returns = stats.to_returns(load_prices(source, symbols, start), frequency)
except data.DataError as error:
    st.error(str(error))
    st.button("Use simulated data instead", on_click=use_simulated)
    st.stop()
if len(returns) < 24:
    st.error("These holdings share fewer than 24 periods of history.")
    st.stop()

if source == SIMULATED:
    st.warning("Simulated data: these assets are invented.", icon=":material/science:")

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
