import numpy as np
import pandas as pd
import streamlit as st

from portfolio_tool import plots
from portfolio_tool.bonds import analyse, price_from_yield
from views.common import context, curve, load_usd_per_euro, show, theme

c, t = context(), theme()

st.title("Cash flows and rates")
st.write("What your bonds will pay you, and what a move in interest rates would cost.")
if not c.bonds:
    st.info("Your portfolio has no bond yet. Add one from the sidebar.")
    st.stop()

total = st.number_input(
    "Portfolio value (€)", 1_000, 100_000_000, 100_000, 1_000, format="%d"
)

calendar, positions = [], {}
for name, bond in c.bonds.items():
    history = curve(bond.market)
    a = analyse(bond, history.dates[-1], history)
    value = total * c.weights[name]
    rate = 1.0
    if bond.currency == "USD":
        rate = float(load_usd_per_euro(c.start).iloc[-1])
    face = value * rate / a.price * 100
    flows = bond.cash_flows(a.settlement, face) / rate  # in EUR
    calendar.append(flows.assign(Bond=name))
    positions[name] = (bond, a, value)
calendar = pd.concat(calendar).sort_index()
calendar.index.name = "Date"
bond_value = sum(value for _, _, value in positions.values())
if bond_value == 0:
    st.info("Your bonds have a weight of zero.")
    st.stop()
duration = sum(a.modified * v for _, a, v in positions.values()) / bond_value

today = max(a.settlement for _, a, _ in positions.values())
next_year = calendar[calendar.index <= today + pd.DateOffset(years=1)]
for column, label, value in zip(
    st.columns(4),
    ("In bonds", "Coupons, next 12 months", "Principal, next 12 months", "Duration"),
    (
        f"€{bond_value:,.0f}",
        f"€{next_year['Coupon'].sum():,.0f}",
        f"€{next_year['Principal'].sum():,.0f}",
        f"{duration:.1f}",
    ),
    strict=True,
):
    column.metric(label, value)

st.subheader("Future payments")
by_year = calendar.groupby(calendar.index.year)[["Coupon", "Principal"]].sum()
by_year = by_year.reindex(range(by_year.index[0], by_year.index[-1] + 1), fill_value=0)
if st.toggle("Coupons only"):
    by_year = by_year.assign(Principal=0.0)
show(plots.payments(by_year, "EUR", t), "calendar")
note = "Dividends from stocks are not included, because they are not known in advance."
if any(bond.currency == "USD" for bond, _, _ in positions.values()):
    note += " US payments are converted at today's exchange rate."
st.caption(note)
with st.expander("Every payment"):
    listing = calendar.reset_index()[["Date", "Bond", "Coupon", "Principal"]]
    st.dataframe(
        listing.style.format(
            {"Date": "{:%d %b %Y}", "Coupon": "{:,.2f}", "Principal": "{:,.2f}"}
        ),
        hide_index=True,
        width="stretch",
    )

st.subheader("If interest rates move")
shift = st.slider("Change in all yields (basis points)", -300, 300, 100, 25) / 1e4


def change(name, shifts):
    """Change in EUR value of one position."""
    bond, a, value = positions[name]
    prices = price_from_yield(bond, a.settlement, a.bond_yield + shifts)
    return value * (prices / a.price - 1)


shifts = np.linspace(-0.03, 0.03, 121)
exact = sum(change(name, shifts) for name in positions)
at_shift = {name: float(change(name, np.array([shift]))[0]) for name in positions}
loss = sum(at_shift.values())
show(
    plots.rate_shock(shifts, exact, -duration * bond_value * shifts, (shift, loss), t),
    "shock",
)
direction = "gain" if loss >= 0 else "lose"
st.write(
    f"Your bonds would {direction} **€{abs(loss):,.0f}**, or {abs(loss) / bond_value:.1%} "
    f"of their value and {abs(loss) / total:.1%} of the whole portfolio, if stocks and "
    "exchange rates did not react."
)
st.dataframe(
    pd.DataFrame(
        {
            name: {
                "Value (€)": value,
                "Modified duration": a.modified,
                "Change (€)": at_shift[name],
                "Change (%)": at_shift[name] / value * 100 if value else 0.0,
            }
            for name, (_, a, value) in positions.items()
        }
    ).T.style.format("{:,.2f}"),
    width="stretch",
)

with st.expander("The theory", icon=":material/school:"):
    st.markdown(r"""
**Portfolio duration** is the average of the bonds' durations weighted by market value:

$$
D_P=\sum_i w_i\,D_i
$$

It describes a **parallel shift**, where every yield moves by the same amount. In practice
short and long yields often move differently, and two portfolios with the same duration
can then react differently.

**Two risks that offset each other.** When rates rise, bond prices fall, but coupons are
reinvested at a better rate. For one bond held for a time equal to its Macaulay duration,
a small early change in rates leaves the final value almost unchanged. This is the basis
of **immunisation**: matching the duration of the bonds to the date you need the money.
""")
