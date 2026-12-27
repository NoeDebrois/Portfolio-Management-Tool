"""Portfolio Management Tool: entry point and shared settings."""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from portfolio_tool import bonds, data, stats
from portfolio_tool.bonds import Bond
from views.common import (
    LIVE,
    SIMULATED,
    SIX_HOURS,
    Context,
    load_curve,
    load_usd_per_euro,
)

st.set_page_config("Portfolio Management Tool", ":material/monitoring:", layout="wide")

MAX_HOLDINGS = 15
TEN_YEARS_ON = date(date.today().year + 10, 2, 15)
EURO_BOND = f"EUR 3% {TEN_YEARS_ON}"
DEFAULTS = {
    LIVE: (
        ["MSFT", "JNJ", "JPM", "KO", "MC.PA", "SAP.DE", "TTE.PA"]
        + [EURO_BOND, "US 4.625% 2036-08-15"],
        "IWDA.AS",
    ),
    SIMULATED: (
        [*data.SimulatedPrices.ASSETS, EURO_BOND],
        data.SimulatedPrices.MARKET,
    ),
}


def bond_prices(source: str, name: str, start: date) -> pd.Series:
    bond = Bond.parse(name)
    if source == SIMULATED and bond.market != "EUR":
        raise data.DataError("Simulated data only has EUR bonds.")
    curve = load_curve(source, bond.market, start)
    today = curve.dates[-1]
    if pd.Timestamp(bond.maturity) <= today:
        raise data.DataError(f"{name} has already matured.")
    index = bonds.total_return_index(bond, today, curve)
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
            f"Could not read the bond {unreadable[0]}. Write it like {EURO_BOND}."
        )
    stocks = tuple(s for s in symbols if s not in bond_names)
    parts = [load_stocks(source, stocks, start)] if stocks else []
    parts += [bond_prices(source, name, start).rename(name) for name in bond_names]
    return pd.concat(parts, axis=1).sort_index()[list(symbols)]


@st.cache_data(ttl=SIX_HOURS, show_spinner="Loading US Treasury bonds…")
def load_treasury_bonds() -> list[Bond]:
    return data.treasury_bonds()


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


def add_holding(source: str, name: str):
    rows = st.session_state[f"edited-{source}"].dropna()
    weight = rows["Weight"].mean() if rows["Weight"].sum() > 0 else 1.0
    new = pd.DataFrame({"Holding": [name], "Weight": [weight]})
    reset_table(source, pd.concat([rows, new]))
    st.session_state["query"] = ""


def add_button(source: str, name: str, held: set[str], key: str):
    full = len(st.session_state[f"edited-{source}"].dropna()) >= MAX_HOLDINGS
    st.button(
        "Already in your portfolio" if name in held else f"Add {name}",
        key=key,
        on_click=add_holding,
        args=(source, name),
        disabled=name in held or full,
        type="primary",
        width="stretch",
    )
    if full:
        st.caption(f"The limit is {MAX_HOLDINGS} holdings. Remove one first.")


def stock_search(held: set[str]):
    query = st.text_input(
        "Name or ticker", placeholder="Company name or ticker", key="query"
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
    add_button(LIVE, ticker, held, "add-stock")


def bond_picker(source: str, held: set[str], start: date):
    markets = list(bonds.MARKETS) if source == LIVE else ["EUR"]
    market = st.selectbox("Issuer", markets, format_func=bonds.MARKETS.get)
    try:
        if market == "US":
            choices = load_treasury_bonds()
            target = TEN_YEARS_ON
            nearest = min(choices, key=lambda b: abs(b.maturity - target))
            bond = st.selectbox(
                "Bond",
                choices,
                index=choices.index(nearest),
                format_func=lambda b: f"{b.maturity:%d %b %Y} · {b.coupon * 100:g}%",
                help="All fixed-rate US Treasury notes and bonds now outstanding.",
            )
        else:
            maturity = st.date_input(
                "Maturity",
                TEN_YEARS_ON,
                min_value=date.today() + timedelta(days=30),
                max_value=date.today() + timedelta(days=round(30 * 365.25)),
            )
            spread = st.number_input(
                "Spread over the curve (basis points)", -100, 1000, 0, 5,
                help="Extra yield of your bond compared with this group of countries. "
                "100 basis points are 1%.",
            )  # fmt: skip
            curve = load_curve(source, market, start)
            fair = bonds.par_coupon(
                Bond(market, 0.0, maturity, spread / 1e4), curve.dates[-1], curve
            )
            coupon = st.number_input(
                "Coupon (%)", 0.0, 15.0, max(round(fair * 100, 1), 0.0), 0.1,
                key=f"coupon-{market}-{maturity}-{spread}",
                help="The default makes the price close to 100.",
            )  # fmt: skip
            bond = Bond(market, round(coupon / 100, 6), maturity, spread / 1e4)
    except data.DataError as error:
        st.warning(str(error))
        return
    add_button(source, bond.name, held, "add-bond")


pages = st.navigation(
    [
        st.Page("views/risk_return.py", title="Risk and return", icon=":material/show_chart:", default=True),
        st.Page("views/diversification.py", title="Diversification", icon=":material/hub:"),
        st.Page("views/efficient_frontier.py", title="Efficient frontier", icon=":material/target:"),
        st.Page("views/capm.py", title="Beta and CAPM", icon=":material/timeline:"),
        st.Page("views/performance.py", title="Performance", icon=":material/leaderboard:"),
        st.Page("views/bonds.py", title="Bonds", icon=":material/account_balance:"),
        st.Page("views/cash_flows.py", title="Cash flows and rates", icon=":material/calendar_month:"),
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
    years = st.session_state.get("years", 7)
    start = date.today() - timedelta(days=round(365.25 * years))
    edited = st.session_state.setdefault(f"edited-{source}", rows)
    typed = edited["Holding"].dropna().str.strip()
    held = {*typed, *typed.str.upper()}
    if source == LIVE:
        stock_tab, bond_tab = st.tabs(["Add a stock or ETF", "Add a bond"])
        with stock_tab:
            stock_search(held)
        with bond_tab:
            bond_picker(source, held, start)
    else:
        with st.expander("Add a bond"):
            bond_picker(source, held, start)
    table = st.data_editor(
        rows,
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        key=f"holdings-{source}-{st.session_state[f'version-{source}']}",
        column_config={
            "Holding": st.column_config.TextColumn(required=True, width=135),
            "Weight": st.column_config.NumberColumn(
                min_value=0.0,
                default=1.0,
                required=True,
                format="%.2f",
                width=60,
            ),
        },
    )
    st.session_state[f"edited-{source}"] = table
    st.caption(
        (
            ""
            if source == LIVE
            else "Invented assets and rates, to try the app offline. "
        )
        + "Weights are rescaled to 100%. To remove a holding, tick its row and click "
        "the bin icon above the table."
    )
    if source == LIVE:
        benchmark = st.text_input(
            "Benchmark", benchmark, help="IWDA.AS is a world equity ETF quoted in EUR."
        )
    years = st.slider("Years of history", 2, 15, 7, key="years")
    frequency = st.radio("Return period", list(stats.PERIODS_PER_YEAR), horizontal=True)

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
    st.warning(
        "Simulated data: these assets and rates are invented.",
        icon=":material/science:",
    )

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
    source=source,
    start=start,
)
try:
    pages.run()
except data.DataError as error:
    st.error(str(error))
st.caption(
    f"{returns.index[0]:%d %b %Y} to {returns.index[-1]:%d %b %Y}, {len(returns)} "
    f"{frequency.lower()} returns in EUR. For education only, not investment advice."
)
