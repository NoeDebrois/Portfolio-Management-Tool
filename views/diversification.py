import numpy as np
import pandas as pd
import streamlit as st

from portfolio_tool import plots, stats
from views.common import context, show, theme

c, t = context(), theme()
mu = stats.annual_mean(c.returns, c.periods)
vol = stats.annual_volatility(c.returns, c.periods)
cov = stats.annual_covariance(c.returns, c.periods)
corr = c.returns.corr()
names = list(c.returns.columns)

st.title("Diversification")
st.write("Why a portfolio can be less risky than the assets inside it.")

average = float(c.weights @ vol)
actual = float(np.sqrt(c.weights @ cov @ c.weights))
left, middle, right = st.columns(3)
left.metric("Weighted average volatility", f"{average:.1%}")
middle.metric("Portfolio volatility", f"{actual:.1%}")
right.metric("Removed by diversification", f"{(average - actual) * 100:.1f} points")

st.subheader("Correlations")
show(plots.correlation(corr, t), "correlation")

st.subheader("Mixing two assets")
left, middle, right = st.columns(3)
first = left.selectbox("First asset", names, 0)
second = middle.selectbox("Second asset", [n for n in names if n != first], 0)
measured = float(corr.loc[first, second])
rho = right.slider(
    "Correlation", -1.0, 1.0, round(measured, 2), 0.01, key=f"rho-{first}-{second}",
    help=f"The measured value is {measured:.2f}. Move it to see its effect.",
)  # fmt: skip


def mix(correlation):
    return stats.two_asset_curve(
        mu[first], mu[second], vol[first], vol[second], correlation
    )


ends = pd.DataFrame({"mu": mu[[first, second]], "vol": vol[[first, second]]})
show(
    plots.two_assets(
        mix(rho), [(mix(-1), "Correlation -1"), (mix(1), "Correlation +1")], ends, t
    ),
    "two-assets",
)
st.write(
    "With a correlation of +1 the mixes lie on a straight line and nothing is gained. "
    "The lower the correlation, the further the curve bends to the left. At -1 one mix "
    "has no risk at all."
)

st.subheader("Adding more holdings")
n = np.arange(1, 41)
curve = stats.equal_weight_volatility(cov, n)
off_diagonal = cov.to_numpy()[~np.eye(len(names), dtype=bool)].mean()
floor = float(np.sqrt(max(off_diagonal, 0)))
show(
    plots.diversification(n, curve, floor, (len(names), curve[len(names) - 1]), t),
    "number-of-assets",
)
st.caption(
    "Equal weights, assuming every new holding has the average variance and covariance "
    "of your current ones."
)

with st.expander("The theory", icon=":material/school:"):
    st.markdown(r"""
**Portfolio variance** depends on every pair of assets:

$$
\sigma_P^2=\sum_i\sum_j w_iw_j\,\rho_{ij}\sigma_i\sigma_j
$$


For two assets,
$\sigma_P^2=w_1^2\sigma_1^2+w_2^2\sigma_2^2+2w_1w_2\rho\,\sigma_1\sigma_2$. With $\rho=1$
this is $(w_1\sigma_1+w_2\sigma_2)^2$, a plain average. Any $\rho<1$ gives less.

**Many assets with equal weights:**

$$
\sigma_P^2=\frac{\overline{\sigma^2}}{N}+\left(1-\frac1N\right)\overline{\text{Cov}}
$$


As $N$ grows the first term vanishes and only the average covariance is left. That
remainder is the market risk that all holdings share.
""")
