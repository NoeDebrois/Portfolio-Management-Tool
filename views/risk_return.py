import streamlit as st

from portfolio_tool import plots, stats
from views.common import context, percent_table, show, theme

c, t = context(), theme()
everything = c.everything
table = stats.summary(everything, c.periods)
own, bench = table.loc["Your portfolio"], table.loc[c.market.name]

st.title("Risk and return")
st.write("How the portfolio behaved, and how rough the ride was.")

columns = st.columns(4)
for column, label, name in zip(
    columns,
    ("Growth per year", "Volatility", "Worst fall", "Mean return"),
    ("Geometric mean", "Volatility", "Max drawdown", "Arithmetic mean"),
    strict=True,
):
    column.metric(label, f"{own[name]:.1%}")
    column.caption(f"Benchmark {bench[name]:.1%}")

st.subheader("Growth of €100")
detail = st.toggle("Show each holding")
show(plots.growth(c.portfolio, c.market, c.returns if detail else None, t), "growth")
st.caption(
    f"The portfolio is rebalanced to your weights at every {c.frequency} step, "
    "without trading costs. Dividends are reinvested."
)

st.subheader("Are returns normally distributed?")
show(plots.histogram(c.portfolio, t), "histogram")
st.write(
    f"Skewness is **{own['Skewness']:.2f}** and excess kurtosis is "
    f"**{own['Excess kurtosis']:.2f}**. Both are 0 for a normal distribution. Negative "
    "skewness means large losses are more common than large gains, and positive excess "
    "kurtosis means extreme periods happen more often than the curve suggests. "
    "Mean-variance theory ignores both."
)

st.subheader("All statistics")
percent_table(table, plain=("Skewness", "Excess kurtosis"))

with st.expander("The theory", icon=":material/school:"):
    st.markdown(r"""
**Arithmetic and geometric means.** The arithmetic mean $\bar R=\frac1T\sum R_t$ is the
best estimate of next period's return. The geometric mean
$\left(\prod(1+R_t)\right)^{1/T}-1$ is what you actually earned by staying invested.
The gap is close to half the variance: $R_G\approx\bar R-\tfrac12\sigma^2$.

**Volatility** is the standard deviation of returns. If returns are independent over
time, variance adds up, so $\sigma_\text{year}=\sigma_\text{period}\sqrt{n}$.

**Standard error of the mean** is $\sigma/\sqrt{\text{years}}$. It is large. With 16%
volatility and 7 years of data it is 6 points, so a measured mean of 8% is compatible
with a true mean of anything from about -4% to 20%. Sampling more often does not help;
only a longer history does. Keep this in mind on the frontier page.
""")
