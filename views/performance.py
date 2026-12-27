import streamlit as st

from portfolio_tool import capm, plots
from views.common import context, percent_table, show, theme

c, t = context(), theme()
market = c.market.name
table = capm.performance_table(c.everything, c.market, c.risk_free, c.periods)
own = table.loc["Your portfolio"]

st.title("Performance")
st.write("Was the return worth the risk? Four measures, two definitions of risk.")

for column, name, text in zip(
    st.columns(4),
    ("Sharpe", "Treynor", "M² alpha", "Jensen's alpha"),
    ("{:.2f}", "{:.1%}", "{:+.1%}", "{:+.1%}"),
    strict=True,
):
    column.metric(
        name,
        text.format(round(own[name], 3) + 0.0) if own[name] == own[name] else "n/a",
    )
    column.caption(f"Benchmark {text.format(round(table.loc[market, name], 3) + 0.0)}")

t_stat = own["Alpha t-stat"]
st.write(
    f"The t-statistic of the portfolio's alpha is **{t_stat:.1f}**. "
    + (
        "Its size is above 2, so it is unlikely to be luck alone, if the holdings were "
        "not picked with hindsight."
        if abs(t_stat) >= 2
        else "Its size is below 2, so this alpha cannot be told apart from luck."
    )
)

st.subheader("Capital market line")
show(plots.capital_market_line(table, c.risk_free, market, t), "cml")
st.write("Portfolios above the line had a higher Sharpe ratio than the benchmark.")

st.subheader("Ranking")
measure = st.segmented_control(
    "Measure", ["Sharpe", "Treynor", "M²", "Jensen's alpha"], default="Sharpe"
)
highlight = {"Your portfolio": t.blue, market: t.orange}
measure = measure or "Sharpe"
show(
    plots.ranked_bars(
        table[measure], ".2f" if measure == "Sharpe" else ".1%", t, highlight
    ),
    "ranking",
)
percent_table(table, plain=("Beta", "Sharpe", "Alpha t-stat", "R²"))

with st.expander("The theory", icon=":material/school:"):
    st.markdown(r"""
| Measure | Formula | Risk used | Use it when |
|---|---|---|---|
| Sharpe | $\frac{R_P-R_f}{\sigma_P}$ | total | the portfolio is all you own |
| M² | $R_f+\text{Sharpe}_P\,\sigma_m$ | total | you want Sharpe as a return |
| Treynor | $\frac{R_P-R_f}{\beta_P}$ | systematic | it is one part of a larger portfolio |
| Jensen's alpha | $R_P-[R_f+\beta_P(R_m-R_f)]$ | systematic | you want the return beyond CAPM |

**M²** asks what the portfolio would have earned if borrowing or lending had given it the
benchmark's volatility. **M² alpha** is that figure minus the benchmark's return. It ranks
portfolios exactly as Sharpe does.

Sharpe and Treynor are hard to interpret when the excess return is negative, because more
risk then makes the ratio look better.
""")
