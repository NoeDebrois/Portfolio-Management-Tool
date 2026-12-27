import numpy as np
import pandas as pd
import streamlit as st

from portfolio_tool import plots
from portfolio_tool.bonds import MARKETS, Bond, analyse, price_from_yield
from views.common import LIVE, context, curve, show, theme

c, t = context(), theme()

st.title("Bonds")
st.write("What a government bond is worth, and how it reacts to interest rates.")

st.subheader("Yield curves")
earlier = st.toggle("Show one year earlier")
years = np.linspace(0.25, 30, 120)
colors = {"EUR": t.blue, "EUR-ALL": t.aqua, "US": t.orange}
lines, dates = [], []
for market in MARKETS if c.source == LIVE else ["EUR"]:
    history = curve(market)
    rates = np.exp(history.zero(years)) - 1  # as yearly compounded rates
    past = history.dates.searchsorted(history.dates[-1] - pd.DateOffset(years=1))
    lines.append(
        (MARKETS[market], colors[market], years, rates[-1], rates[past])
        if earlier
        else (MARKETS[market], colors[market], years, rates[-1], None)
    )
    dates.append(f"{MARKETS[market]} on {history.dates[-1]:%d %b %Y}")
show(plots.yield_curves(lines, t), "curves")
st.caption("Zero-coupon yields. " + ", ".join(dates) + ".")

st.subheader("One bond in detail")
choices = c.bonds
if not choices:
    st.info("Your portfolio has no bond yet. Add one from the sidebar.")
    st.stop()
results = {}
for name, bond in choices.items():
    history = curve(bond.market)
    results[name] = analyse(bond, history.dates[-1], history)

name = st.selectbox("Bond", list(choices))
bond: Bond = choices[name]
a = results[name]
for column, label, value in zip(
    st.columns(5),
    ("Clean price", "Accrued interest", "Yield", "Modified duration", "Convexity"),
    (
        f"{a.clean:.2f}",
        f"{a.accrued:.2f}",
        f"{a.bond_yield:.2%}",
        f"{a.modified:.2f}",
        f"{a.convexity:.1f}",
    ),
    strict=True,
):
    column.metric(label, value)
st.write(
    f"If its yield rises by 1 percentage point, this bond loses about "
    f"**{a.modified - a.convexity / 200:.1f}%** of its value. "
    f"One basis point is worth {a.basis_point_value:.3f} per 100 of face value."
)

yields = np.linspace(a.bond_yield - 0.03, a.bond_yield + 0.03, 121)
move = yields - a.bond_yield
tangent = a.price * (1 - a.modified * move)
show(
    plots.price_and_yield(
        yields,
        price_from_yield(bond, a.settlement, yields),
        tangent,
        tangent + a.price * a.convexity * move**2 / 2,
        (a.bond_yield, a.price),
        t,
    ),
    "price-yield",
)

st.markdown(f"**Payments per 100 of face value, in {bond.currency}**")
flows = bond.cash_flows(a.settlement)
show(
    plots.payments(flows.groupby(flows.index.year).sum(), bond.currency, t),
    "bond-payments",
)

st.subheader("All your bonds")
st.dataframe(
    pd.DataFrame(
        {
            n: {
                "Clean price": r.clean,
                "Accrued": r.accrued,
                "Yield (%)": r.bond_yield * 100,
                "Macaulay duration": r.macaulay,
                "Modified duration": r.modified,
                "Convexity": r.convexity,
            }
            for n, r in results.items()
        }
    ).T.style.format("{:.2f}"),
    width="stretch",
)
st.info(
    "These are model prices, calculated from the official yield curves. They are not "
    "market quotes, and can differ from the price of an individual bond. Euro bonds are "
    "priced on the curve of a group of countries, plus the spread you choose.",
    icon=":material/info:",
)

with st.expander("The theory", icon=":material/school:"):
    st.markdown(r"""
**Price.** A bond is worth its payments discounted at the zero-coupon rate $z$ of each
date, plus a spread $s$:

$$
P=\sum_i CF_i\,e^{-(z(t_i)+s)\,t_i}
$$

This is the full price. The **clean price** quoted on markets leaves out the
**accrued interest** earned since the last coupon.

**Yield to maturity** is the single rate $y$ that gives the same price, with $f$ coupons
a year:

$$
P=\sum_i \frac{CF_i}{(1+y/f)^{f\,t_i}}
$$

US Treasury yields are compounded twice a year and most euro government yields once, so
the two are not directly comparable.

**Duration.** Macaulay duration $D$ is the average time until the payments, weighted by
their present value. Modified duration $D_\text{mod}=D/(1+y/f)$ is the sensitivity of the
price to its yield. **Convexity** $C$ corrects for the curvature:

$$
\frac{\Delta P}{P}\approx-D_\text{mod}\,\Delta y+\tfrac12\,C\,(\Delta y)^2
$$

Convexity is positive for these bonds: prices rise more when yields fall than they lose
when yields rise by the same amount.

**Past returns.** On the other pages, a bond's history is that of always holding a bond
with today's coupon and remaining life, rolled every day. The risk shown is then the
risk you take today. US bonds also carry the EUR/USD exchange rate risk.
""")
