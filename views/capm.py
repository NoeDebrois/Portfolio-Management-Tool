import pandas as pd
import streamlit as st

from portfolio_tool import capm, plots
from views.common import context, show, theme

c, t = context(), theme()
everything = c.everything
market = c.market.name
table = capm.performance_table(everything, c.market, c.risk_free, c.periods)
models = {
    n: capm.fit_market_model(everything[n], c.market, c.risk_free, c.periods)
    for n in everything.columns
    if n != market
}
market_mean = float(c.market.mean() * c.periods)

st.title("Beta and CAPM")
st.write("How much of the risk comes from the market, and what return it should earn.")

own = models["Your portfolio"]
left, middle, right = st.columns(3)
left.metric("Portfolio beta", f"{own.beta:.2f}")
middle.metric(
    "Return required by CAPM",
    f"{capm.capm_return(own.beta, c.risk_free, market_mean):.1%}",
)
right.metric("Variance explained by the market", f"{own.r_squared:.0%}")
if market_mean < c.risk_free:
    st.info(
        "The benchmark earned less than the risk-free rate over this period, so the "
        "security market line slopes down."
    )

st.subheader("Security market line")
show(
    plots.security_market_line(table, c.risk_free, market_mean, market, t),
    "sml",
)
st.write(
    "The vertical distance from the line is Jensen's alpha. A holding above the line "
    "earned more than its beta required over this period."
)

st.subheader("Measuring beta")
name = st.selectbox("Asset", list(models), index=len(models) - 1)
model = models[name]
rate = c.risk_free / c.periods
show(
    plots.characteristic_line(
        c.market - rate, everything[name] - rate, model.alpha / c.periods, model.beta,
        name, market, t,
    ),
    "characteristic-line",
)  # fmt: skip
low, high = model.beta - 1.96 * model.beta_se, model.beta + 1.96 * model.beta_se
st.write(
    f"{name}: beta is **{model.beta:.2f}**, with a 95% confidence interval of "
    f"{low:.2f} to {high:.2f}."
)

st.subheader("Systematic and nonsystematic risk")
show(plots.risk_split(models, t), "risk-split")
st.write(
    "Only systematic risk is rewarded in the CAPM, because the rest can be diversified "
    "away. The portfolio usually has a larger systematic share than its holdings."
)
with st.expander("Show the numbers"):
    st.dataframe(
        pd.DataFrame(
            {
                n: {
                    "Beta": m.beta,
                    "Std error of beta": m.beta_se,
                    "Systematic share": m.r_squared,
                    "CAPM return": capm.capm_return(m.beta, c.risk_free, market_mean),
                    "Mean return": table.loc[n, "Mean return"],
                }
                for n, m in models.items()
            }
        )
        .T.style.format(
            "{:.1%}", subset=["Systematic share", "CAPM return", "Mean return"]
        )
        .format("{:.2f}", subset=["Beta", "Std error of beta"]),
        width="stretch",
    )

with st.expander("The theory", icon=":material/school:"):
    st.markdown(r"""
**Beta** measures sensitivity to the market. It is the slope of a regression of excess
returns on market excess returns:

$$
R_i-R_f=\alpha_i+\beta_i(R_m-R_f)+\varepsilon_i,\qquad
\beta_i=\frac{\text{Cov}(R_i,R_m)}{\sigma_m^2}=\frac{\rho_{im}\sigma_i}{\sigma_m}
$$


**Variance splits in two:** $\sigma_i^2=\beta_i^2\sigma_m^2+\sigma_\varepsilon^2$, the
systematic and the nonsystematic part. A portfolio's beta is the weighted average of
its holdings' betas.

**CAPM:** $E(R_i)=R_f+\beta_i\,[E(R_m)-R_f]$. The **security market line** plots this
against beta and applies to any asset. The capital market line on the performance page
uses total volatility and applies only to efficient portfolios.

**Assumptions.** Investors are rational, risk-averse and share the same expectations over
one period. Markets have no frictions, and assets can be split without limit. The true
market portfolio holds every asset, so an equity benchmark is only a stand-in.
""")
