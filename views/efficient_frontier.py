import numpy as np
import pandas as pd
import streamlit as st

from portfolio_tool import capm, optimize, plots, stats
from views.common import LIVE, context, percent_table, show, theme

c, t = context(), theme()
names = list(c.returns.columns)
cov = stats.annual_covariance(c.returns, c.periods)
vol = stats.annual_volatility(c.returns, c.periods)


@st.cache_data(show_spinner="Computing the frontier…", max_entries=50)
def solve(mu, cov, risk_free, max_weight, allow_short):
    limits = {"max_weight": max_weight, "allow_short": allow_short}
    return (
        optimize.minimum_variance_frontier(mu, cov, **limits),
        optimize.minimum_variance(mu, cov, **limits),
        optimize.tangency(mu, cov, risk_free, **limits),
    )


st.title("Efficient frontier")
st.write("The best expected return available at each level of risk.")

a, b, d, e = st.columns([1.4, 1, 1, 0.8])
method = a.radio(
    "Expected returns", ["Historical mean", "CAPM"], horizontal=True,
    help="CAPM uses each beta and the benchmark's historical premium. It is less "
    "sensitive to lucky or unlucky years than the raw means.",
)  # fmt: skip
lowest_cap = int(np.ceil(100 / len(names)))
max_weight = b.slider("Maximum weight (%)", lowest_cap, 100, 100) / 100
aversion = d.slider("Risk aversion (A)", 1.0, 10.0, 4.0, 0.5)
allow_short = e.toggle("Allow short sales")

if method == "CAPM":
    market_mean = float(stats.annual_mean(c.market, c.periods))
    mu = pd.Series(
        {
            n: capm.capm_return(
                capm.fit_market_model(
                    c.returns[n], c.market, c.risk_free, c.periods
                ).beta,
                c.risk_free,
                market_mean,
            )
            for n in names
        }
    )
else:
    mu = stats.annual_mean(c.returns, c.periods)

try:
    points, gmv, best = solve(mu, cov, c.risk_free, max_weight, allow_short)
except optimize.OptimizationError as error:
    st.error(f"No solution found. {error}")
    st.stop()
own = optimize.evaluate(c.weights, mu, cov)

indifference = share = None
if best is not None:
    share = optimize.optimal_risky_share(best, c.risk_free, aversion)
    mixed_return = c.risk_free + share * (best.expected_return - c.risk_free)
    level = stats.utility(mixed_return, share * best.volatility, aversion)
    x = np.linspace(0, max(vol.max() * 1.12, share * best.volatility), 100)
    indifference = (x, level + 0.5 * aversion * x**2)

show(
    plots.frontier(points, mu, vol, own, gmv, best, c.risk_free, indifference, t),
    "frontier",
)

if c.bonds and method == "Historical mean":
    st.caption(
        "The historical mean of a bond mostly shows how interest rates moved in the "
        "past. Rates rose a lot in 2022, which hurt bonds. The yield on the Bonds page "
        "is a better guide to what a bond held to maturity will earn from here."
        if c.source == LIVE
        else "The historical mean of a bond mostly shows how interest rates moved in the "
        "past. The yield on the Bonds page is a better guide to its future return."
    )

compared = {"Your portfolio": own, "Minimum variance": gmv}
if best is not None:
    compared["Maximum Sharpe"] = best
percent_table(
    pd.DataFrame(
        {
            name: {
                "Expected return": p.expected_return,
                "Volatility": p.volatility,
                "Sharpe": p.sharpe(c.risk_free),
                "Utility": stats.utility(p.expected_return, p.volatility, aversion),
            }
            for name, p in compared.items()
        }
    ).T,
    plain=("Sharpe",),
)

if best is None:
    st.info("No allowed portfolio is expected to beat the risk-free rate.")
else:
    st.subheader("How much to invest")
    text = (
        f"With a risk aversion of {aversion:g}, the best mix puts **{share:.0%}** of "
        "your money in the maximum Sharpe portfolio and "
    )
    text += (
        f"**{1 - share:.0%}** at the risk-free rate."
        if share <= 1
        else f"borrows **{share - 1:.0%}** at the risk-free rate to do so."
    )
    st.write(
        f"{text} It has an expected return of {mixed_return:.1%} and a volatility of "
        f"{share * best.volatility:.1%}. This is where your indifference curve touches "
        "the capital allocation line."
    )

st.subheader("Weights")
weights = pd.DataFrame({name: p.weights for name, p in compared.items()})
show(plots.weights(weights, t), "weights")
percent_table(weights)

st.warning(
    "These portfolios are chosen with hindsight: the optimiser sees the same history it "
    "is judged on. It also favours whichever assets happened to do well, so maximum "
    "Sharpe weights change a lot with the period. Try another history length to see it.",
    icon=":material/warning:",
)

with st.expander("The theory", icon=":material/school:"):
    st.markdown(r"""
**Frontier.** For each target return $\mu^*$, find the weights with the least variance:

$$
\min_w\ w^\top\Sigma w\quad\text{subject to}\quad w^\top\mu=\mu^*,\quad
w^\top\mathbf 1=1
$$

plus your weight limits. The part above the **global minimum-variance** portfolio is
the efficient frontier: below it, another portfolio offers more return for the same risk.

**Capital allocation line.** Mixing a risky portfolio $P$ with the risk-free asset gives
a straight line, whose slope is the Sharpe ratio:

$$
E(R)=R_f+\frac{E(R_P)-R_f}{\sigma_P}\,\sigma
$$

The best line touches the frontier at the **tangency portfolio**.

**Utility.** An investor with risk aversion $A$ values a portfolio at
$U=E(R)-\tfrac12A\sigma^2$. The share of wealth in the tangency portfolio that maximises
it is

$$
y^*=\frac{E(R_P)-R_f}{A\,\sigma_P^2}
$$


**Two-fund separation.** Everyone holds the same risky portfolio. Risk aversion only
decides how much goes in it.
""")
