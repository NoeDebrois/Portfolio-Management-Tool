import pandas as pd
import streamlit as st

from portfolio_tool import capm, plots, scenarios
from portfolio_tool.bonds import analyse
from views.common import LIVE, context, curve, load_prices, portfolio_value, show, theme

c, t = context(), theme()
STAND_IN = "SPY"  # S&P 500 fund, for years before the benchmark existed

st.title("Scenarios")
st.write("What a crisis would do to the portfolio you hold today.")
total = portfolio_value()
names = list(c.weights.index)
betas = pd.Series(
    {
        n: capm.fit_market_model(c.returns[n], c.market, c.risk_free, c.periods).beta
        for n in names
    }
)


def contributions(returns: pd.Series, key: str):
    """Bars showing how much each holding gains or loses, in EUR."""
    show(plots.ranked_bars(returns * c.weights * total, ",.0f", t, {}), key)


def result(change: float) -> str:
    word = "gain" if change >= 0 else "lose"
    return f"{word} **€{abs(change) * total:,.0f}** ({change:+.1%})"


st.subheader("Past crises")
if c.source != LIVE:
    st.info(
        "Past crises need live market data. You can still test your own shock below."
    )
else:
    symbols = tuple(dict.fromkeys([*names, c.market.name, STAND_IN]))
    first = scenarios.EPISODES[0].start.replace(month=6, day=1)
    prices = load_prices(c.source, symbols, first)
    replays = {
        e.name: scenarios.replay(
            prices, betas, [c.market.name, STAND_IN], e.start, e.end
        )
        for e in scenarios.EPISODES
    }
    outcome = pd.Series({n: float(r["Return"] @ c.weights) for n, r in replays.items()})
    show(plots.ranked_bars(outcome, "+.1%", t, {}), "episodes")
    st.caption(
        "Change in the value of today's portfolio, in EUR, if each holding repeated its "
        "return over the period, without rebalancing."
    )
    episode = st.selectbox("Look closer", scenarios.EPISODES[::-1], 1, lambda e: e.name)
    replayed = replays[episode.name]
    st.write(
        f"{episode.story} From {episode.start:%d %b %Y} to {episode.end:%d %b %Y}, you "
        f"would {result(outcome[episode.name])}."
    )
    contributions(replayed["Return"], "episode-detail")
    guessed = list(replayed.index[replayed["Estimated"]])
    if guessed:
        st.caption(
            f"Not listed at the time: {', '.join(guessed)}. Estimated as beta times the "
            "market's return."
        )
    with st.expander("Show the numbers"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Weight": c.weights,
                    "Return": replayed["Return"],
                    "Change (€)": replayed["Return"] * c.weights * total,
                    "Estimated": replayed["Estimated"],
                }
            ).style.format(
                {"Weight": "{:.1%}", "Return": "{:+.1%}", "Change (€)": "{:,.0f}"}
            ),
            width="stretch",
        )

st.subheader("Your own shock")
left, right = st.columns(2)
market = left.slider("Benchmark, in EUR (%)", -60, 40, -20, 5) / 100
rates = right.slider("All yields (basis points)", -300, 400, 100, 25) / 1e4
spreads = (
    left.slider(
        "Extra yield of euro countries except Germany (basis points)", -100, 500, 50, 25
    )
    / 1e4
)
dollar = (
    right.slider(
        "Dollar against the euro (%)", -30, 30, 0, 5,
        help="Applies to US bonds. The effect on stocks is already part of the "
        "benchmark's move, which is measured in EUR.",
    )
    / 100
)  # fmt: skip
shocked = betas * market
for name, bond in c.bonds.items():
    history = curve(bond.market)
    analysis = analyse(bond, history.dates[-1], history)
    shocked[name] = scenarios.bond_shock(bond, analysis, rates, spreads, dollar)
st.write(f"You would {result(float(shocked @ c.weights))}.")
contributions(shocked, "own-shock")
st.caption(
    "Stocks move by their beta times the benchmark. Bonds are priced again at their new "
    "yield."
)

with st.expander("The theory", icon=":material/school:"):
    st.markdown(r"""
**Why scenarios?** Volatility describes ordinary periods. In a crisis, losses are larger
than a normal distribution suggests, and correlations change. Scenarios ask directly:
"what would I lose if this happened?"

**Historical scenarios** apply the returns of a past period to today's weights:

$$
\Delta V=V\sum_i w_i\,R_i^{\text{crisis}}
$$

For bonds, the return is that of a bond with today's coupon and remaining life, priced on
the yield curves of the time. They keep the real links between stocks, rates and
currencies, but the next crisis will not be a copy of a past one.

**Hypothetical scenarios** choose the shocks. A stock reacts through its beta,
$R_i=\beta_i R_m$, which leaves out its own news. A bond is priced at its new yield, which
includes convexity.

**What to look for in 2022.** Bonds usually cushion a fall in stocks. In 2022 the shock
came from inflation and rates, so both fell together. Compare it with 2007-2009.
""")
