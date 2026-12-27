from datetime import date, timedelta

import pandas as pd
import streamlit as st

from portfolio_tool import backtest, data, optimize, plots, stats
from views.common import (
    LIVE,
    context,
    load_prices,
    load_short_rate,
    percent_table,
    show,
    theme,
)

c, t = context(), theme()
SHARPE, VARIANCE = "Maximum Sharpe", "Minimum variance"
EQUAL, OWN = "Equal weights", "Your portfolio"

st.title("Test on unseen years")
st.write(
    "Would the optimised portfolios have worked in practice? At each date, the weights "
    "are chosen using past data only, then held through the months that follow."
)

a, b, d, e, f = st.columns(5)
years = a.slider("Years of data", 5, 15, 15)
window_years = b.slider("Years used to optimise", 1, 5, 3)
rebalancing = d.selectbox("Rebalance", ["Every quarter", "Every year"])
lowest_cap = -(-100 // len(c.weights))
max_weight = e.slider("Maximum weight (%)", lowest_cap, 100, 100) / 100
cost = f.number_input(
    "Trading cost (basis points)", 0, 200, 10, 5, help="Paid on every euro traded."
)

start = date.today() - timedelta(days=round(365.25 * years))
market_name = c.market.name
symbols = tuple(dict.fromkeys([*c.weights.index, market_name]))
prices = load_prices(c.source, symbols, start)
everything = stats.to_returns(prices, c.frequency.capitalize())
window = window_years * c.periods
if len(everything) < window + c.periods:
    st.info(
        "There is less than one year left to test. Use fewer years to optimise, more "
        "years of data, or remove the holding with the shortest history."
    )
    st.stop()
returns = everything[c.weights.index]

rate = pd.Series(c.risk_free, returns.index)
if c.source == LIVE:
    try:
        daily = load_short_rate(start)
        # The rate for a period is the one known when it starts.
        known = daily.reindex(daily.index.union(rate.index)).ffill().reindex(rate.index)
        rate = known.shift(1).bfill().fillna(c.risk_free)
    except data.DataError:
        st.caption("The ECB rate could not be loaded, so a constant rate is used.")

equal = pd.Series(1 / len(c.weights), c.weights.index)
own_is_equal = bool((c.weights - equal).abs().max() < 1e-9)


@st.cache_data(show_spinner="Optimising at each date…", max_entries=30)
def run(returns, rate, weights, window, step, periods, max_weight, cost):
    strategies = {
        SHARPE: backtest.maximum_sharpe(periods, max_weight),
        VARIANCE: backtest.minimum_variance(periods, max_weight),
    } | {name: backtest.fixed(w) for name, w in weights.items()}
    return {
        name: backtest.walk_forward(
            returns, rate, strategy, window, step, periods, cost
        )
        for name, strategy in strategies.items()
    }


fixed_weights = {EQUAL: equal} if own_is_equal else {EQUAL: equal, OWN: c.weights}
step = c.periods // 4 if rebalancing == "Every quarter" else c.periods
try:
    results = run(
        returns, rate, fixed_weights, window, step, c.periods, max_weight, cost / 1e4
    )
except optimize.OptimizationError as error:
    st.error(f"No solution found. {error}")
    st.stop()

realised = {n: backtest.sharpe(r.returns, rate, c.periods) for n, r in results.items()}
promised = {n: float(results[n].promised_sharpe.mean()) for n in (SHARPE, VARIANCE)}
tested = results[SHARPE].returns
benchmark = everything[market_name].reindex(tested.index)

left, middle, right = st.columns(3)
left.metric("Maximum Sharpe: ratio promised", f"{promised[SHARPE]:.2f}")
middle.metric("Ratio delivered", f"{realised[SHARPE]:.2f}")
right.metric("Equal weights delivered", f"{realised[EQUAL]:.2f}")

low, high = backtest.sharpe_difference_interval(
    tested, results[EQUAL].returns, rate, c.periods
)
gap = realised[SHARPE] - realised[EQUAL]
text = (
    f"Optimising changed the Sharpe ratio by **{gap:+.2f}** compared with simply holding "
    f"equal weights. The 95% interval runs from {low:+.2f} to {high:+.2f}, "
)
if low > 0:
    text += "so the gain is unlikely to be luck alone."
elif high < 0:
    text += "so the loss is unlikely to be bad luck alone."
else:
    text += "which includes zero, so this test cannot tell the difference from luck."
st.write(text)

st.subheader("Promised and delivered")
show(
    plots.promised_and_delivered(
        pd.DataFrame(
            {
                "Promised": promised,
                "Delivered": {n: realised[n] for n in promised},
            }
        ),
        realised[EQUAL],
        t,
    ),
    "promised",
)
st.caption(
    "Promised: average Sharpe ratio on the data used to choose the weights. Delivered: "
    "Sharpe ratio in the periods that followed, after trading costs."
)

st.subheader("Growth of €100 on unseen data")
colors = {SHARPE: t.orange, VARIANCE: t.aqua, EQUAL: t.neutral, OWN: t.blue}
lines = [(n, r.returns, colors[n]) for n, r in results.items()]
show(
    plots.growth_comparison(lines, (f"Benchmark ({market_name})", benchmark), t),
    "test-growth",
)

table = {
    name: {
        "Growth per year": stats.geometric_mean(r.returns, c.periods),
        "Volatility": stats.annual_volatility(r.returns, c.periods),
        "Sharpe": realised[name],
        "Worst fall": stats.max_drawdown(r.returns),
        "Turnover per year": r.turnover,
    }
    for name, r in results.items()
}
table[f"Benchmark ({market_name})"] = {
    "Growth per year": stats.geometric_mean(benchmark, c.periods),
    "Volatility": stats.annual_volatility(benchmark, c.periods),
    "Sharpe": backtest.sharpe(benchmark, rate, c.periods),
    "Worst fall": stats.max_drawdown(benchmark),
    "Turnover per year": 0.0,
}
percent_table(pd.DataFrame(table).T, plain=("Sharpe",))
if own_is_equal:
    st.caption("Your portfolio has equal weights, so it is not shown separately.")

st.subheader("How the weights changed")
choice = st.radio("Portfolio", [SHARPE, VARIANCE], horizontal=True)
show(plots.weight_history(results[choice].weights, t), "weight-history")

st.warning(
    "One bias remains: you picked these holdings today, knowing how they did. This "
    "helps every portfolio here against the benchmark. It can also flatter equal "
    "weights, which hold all your picks at all times.",
    icon=":material/warning:",
)
st.caption(
    f"Test period: {tested.index[0]:%d %b %Y} to {tested.index[-1]:%d %b %Y}, with data "
    f"from {returns.index[0]:%d %b %Y}. It does not use the history set in the sidebar."
)

with st.expander("The theory", icon=":material/school:"):
    st.markdown(r"""
**Why test this way?** On the efficient frontier page, the optimiser is judged on the data
it has already seen. That is like marking an exam whose answers were handed out. A
**walk-forward test** keeps the two apart: optimise on a window, hold through the next
quarter, move the window forward and repeat.

**Why the promise is not kept.** The optimiser needs the true $\mu$ and $\Sigma$, and gets
estimates $\hat\mu$ and $\hat\Sigma$. It puts the most money where the estimates are too
optimistic, so it selects its own errors. For a mean, the standard error is
$\sigma/\sqrt{\text{years}}$: with 25% volatility and 3 years, about 14 points.

**Minimum variance** does not use $\hat\mu$ at all. Risk is much easier to estimate than
return, so its weights are usually steadier.

**Equal weights** estimate nothing, so they make no estimation error. DeMiguel, Garlappi
and Uppal (2009) compared them with 14 optimised models on seven data sets, and none was
consistently better out of sample.

**The interval** comes from a block bootstrap: the test period is rebuilt 2,000 times from
random blocks of about a quarter, and the difference in Sharpe ratio is measured each time.
""")
