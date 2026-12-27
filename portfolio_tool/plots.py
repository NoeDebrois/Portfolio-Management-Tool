"""Plotly figures. Each function takes computed results and returns a figure."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


@dataclass(frozen=True)
class Theme:
    surface: str
    ink: str
    muted: str
    grid: str
    axis: str
    midpoint: str
    blue: str
    orange: str
    aqua: str
    red: str
    neutral: str  # marks that give context rather than carry the story


LIGHT = Theme(
    "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef",
    "#257de0", "#f47230", "#00b894", "#ec4647", "#a3a3a3",
)  # fmt: skip
DARK = Theme(
    "#191919", "#efefef", "#9c9c9c", "#303030", "#474747", "#383838",
    "#338ced", "#e76624", "#00a888", "#eb6263", "#7a7a7a",
)  # fmt: skip


def _figure(t: Theme, x_title="", y_title="", x_format="", y_format="", height=440):
    fig = go.Figure()
    axis = dict(
        automargin=True,
        gridcolor=t.grid, linecolor=t.axis, zeroline=False, tickcolor=t.axis,
        tickfont=dict(color=t.muted), title_font=dict(color=t.muted, size=13),
    )  # fmt: skip
    fig.update_layout(
        height=height,
        paper_bgcolor=t.surface,
        plot_bgcolor=t.surface,
        font=dict(family=FONT, color=t.ink, size=13),
        margin=dict(l=10, r=20, t=40, b=10),
        hoverlabel=dict(bgcolor=t.surface, font=dict(color=t.ink, family=FONT)),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=t.muted)
        ),
        xaxis=dict(
            title=dict(text=x_title, standoff=10),
            tickformat=x_format,
            showgrid=False,
            **axis,
        ),
        yaxis=dict(title=dict(text=y_title, standoff=10), tickformat=y_format, **axis),
    )
    return fig


def _dot(color, t: Theme, size=13, symbol="circle"):
    return dict(
        color=color, size=size, symbol=symbol, line=dict(color=t.surface, width=2)
    )


def _line(color, width=2, dash=None):
    return dict(color=color, width=width, dash=dash)


RISK_RETURN = (
    "Volatility %{x:.1%}<br>Expected return %{y:.1%}<extra>%{fullData.name}</extra>"
)


def _asset_points(fig, mu, vol, t: Theme):
    fig.add_scatter(
        x=vol, y=mu, mode="markers+text", text=list(mu.index), name="Holdings",
        textposition="top center", textfont=dict(color=t.muted, size=12),
        marker=_dot(t.neutral, t, 11),
        hovertemplate="%{text}<br>Volatility %{x:.1%}<br>Expected return %{y:.1%}"
        "<extra></extra>",
    )  # fmt: skip


def growth(portfolio, benchmark, assets: pd.DataFrame | None, t: Theme):
    fig = _figure(t, y_title="Value of €100", y_format=",.0f")

    def wealth(r):
        start = r.index[0] - (r.index[1] - r.index[0])
        return pd.concat([pd.Series([100.0], [start]), 100 * (1 + r).cumprod()])

    if assets is not None:
        for name in assets:
            w = wealth(assets[name])
            fig.add_scatter(
                x=w.index, y=w, name=name, mode="lines", line=_line(t.neutral, 1),
                opacity=0.6, showlegend=False,
                hovertemplate="%{x|%d %b %Y}<br>€%{y:,.0f}<extra>%{fullData.name}</extra>",
            )  # fmt: skip
    for series, name, color in (
        (benchmark, f"Benchmark ({benchmark.name})", t.orange),
        (portfolio, "Your portfolio", t.blue),
    ):
        w = wealth(series)
        fig.add_scatter(
            x=w.index, y=w, name=name, mode="lines", line=_line(color),
            hovertemplate="%{x|%d %b %Y}<br>€%{y:,.0f}<extra>%{fullData.name}</extra>",
        )  # fmt: skip
    fig.update_layout(hovermode="x unified" if assets is None else "closest")
    return fig


def histogram(returns: pd.Series, t: Theme):
    """Portfolio returns with the normal curve of the same mean and volatility."""
    fig = _figure(t, "Return per period", "Number of periods", ".0%", height=360)
    counts, edges = np.histogram(returns, bins="fd")
    width = edges[1] - edges[0]
    centers = (edges[:-1] + edges[1:]) / 2
    fig.add_bar(
        x=centers, y=counts, width=width, name="Observed",
        marker=dict(color=t.blue, line=dict(color=t.surface, width=2)),
        customdata=np.column_stack([edges[:-1], edges[1:]]),
        hovertemplate="%{customdata[0]:.1%} to %{customdata[1]:.1%}<br>"
        "%{y} periods<extra></extra>",
    )  # fmt: skip
    mean, sd = returns.mean(), returns.std()
    x = np.linspace(
        min(edges[0], mean - 3.5 * sd), max(edges[-1], mean + 3.5 * sd), 200
    )
    density = np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    fig.add_scatter(
        x=x, y=density * width * len(returns), name="Normal distribution",
        mode="lines", line=_line(t.orange),
        hovertemplate="%{y:.1f} periods expected<extra></extra>",
    )  # fmt: skip
    return fig


def correlation(corr: pd.DataFrame, t: Theme):
    names = list(corr.columns)
    fig = _figure(t, height=max(360, 52 * len(names) + 80))
    fig.add_heatmap(
        z=corr.to_numpy(), x=names, y=names, zmin=-1, zmax=1, xgap=2, ygap=2,
        colorscale=[[0, t.red], [0.5, t.midpoint], [1, t.blue]],
        texttemplate="%{z:.2f}", textfont=dict(size=12),
        colorbar=dict(title="", thickness=10, outlinewidth=0, tickfont_color=t.muted),
        hovertemplate="%{x} and %{y}<br>Correlation %{z:.2f}<extra></extra>",
    )  # fmt: skip
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def two_assets(curve, limits, ends, t: Theme):
    """Mixes of two assets at the chosen correlation, between the -1 and +1 cases."""
    fig = _figure(t, "Volatility", "Expected return", ".0%", ".1%")
    for (_, mu, vol), label in limits:
        fig.add_scatter(
            x=vol, y=mu, mode="lines", name=label, line=_line(t.neutral, 1.5, "dash"),
            hovertemplate=RISK_RETURN,
        )  # fmt: skip
    w, mu, vol = curve
    fig.add_scatter(
        x=vol, y=mu, mode="lines", name="Chosen correlation", line=_line(t.blue, 3),
        customdata=w,
        hovertemplate=f"{ends.index[0]} %{{customdata:.0%}}<br>Volatility %{{x:.1%}}"
        "<br>Expected return %{y:.1%}<extra></extra>",
    )  # fmt: skip
    low = int(np.argmin(vol))
    fig.add_scatter(
        x=[vol[low]], y=[mu[low]], mode="markers", name="Least risky mix",
        marker=_dot(t.orange, t), hovertemplate=RISK_RETURN,
    )  # fmt: skip
    fig.add_scatter(
        x=ends["vol"], y=ends["mu"], mode="markers+text", text=list(ends.index),
        textposition="middle right", showlegend=False, marker=_dot(t.ink, t, 11),
        hovertemplate="%{text}<extra></extra>", cliponaxis=False,
    )  # fmt: skip
    fig.update_xaxes(range=[0, ends["vol"].max() * 1.2])
    return fig


def diversification(n, vol, floor, current, t: Theme):
    """Volatility of an equally weighted portfolio as the number of assets grows."""
    fig = _figure(t, "Number of holdings", "Volatility", "", ".0%")
    fig.add_scatter(
        x=n, y=vol, mode="lines", line=_line(t.blue), showlegend=False,
        hovertemplate="%{x} holdings<br>Volatility %{y:.1%}<extra></extra>",
    )  # fmt: skip
    fig.add_scatter(
        x=[current[0]], y=[current[1]], mode="markers+text", showlegend=False,
        text=[f"Your {current[0]} holdings"], textposition="top right",
        marker=_dot(t.orange, t),
        hovertemplate="%{x} holdings<br>Volatility %{y:.1%}<extra></extra>",
    )  # fmt: skip
    fig.add_hline(
        y=floor, line=_line(t.muted, 1.5, "6px,4px"),
        annotation_text=f"Risk that cannot be diversified away: {floor:.1%}",
        annotation_position="bottom right", annotation_font_color=t.muted,
    )  # fmt: skip
    fig.update_yaxes(range=[0, max(vol) * 1.12])
    return fig


def frontier(points, mu, vol, own, gmv, best, risk_free, indifference, t: Theme):
    """Efficient frontier, capital allocation line and the main portfolios."""
    fig = _figure(t, "Volatility", "Expected return", ".0%", ".0%", height=560)
    vols = np.array([p.volatility for p in points])
    rets = np.array([p.expected_return for p in points])
    k = int(np.argmin(vols))
    x_max = max(vol.max(), vols.max()) * 1.12
    fig.add_scatter(
        x=vols[: k + 1], y=rets[: k + 1], mode="lines", name="Inefficient part",
        line=_line(t.neutral, 2, "dot"), hovertemplate=RISK_RETURN,
    )  # fmt: skip
    if best is not None:
        x = np.array([0, x_max])
        fig.add_scatter(
            x=x, y=risk_free + best.sharpe(risk_free) * x, mode="lines",
            name="Capital allocation line", line=_line(t.ink, 1.5),
            hovertemplate=RISK_RETURN,
        )  # fmt: skip
    if indifference is not None:
        x, y = indifference
        fig.add_scatter(
            x=x, y=y, mode="lines", name="Your indifference curve",
            line=_line(t.muted, 1.5, "dash"), hovertemplate=RISK_RETURN,
        )  # fmt: skip
    fig.add_scatter(
        x=vols[k:], y=rets[k:], mode="lines", name="Efficient frontier",
        line=_line(t.blue, 3), hovertemplate=RISK_RETURN,
    )  # fmt: skip
    _asset_points(fig, mu, vol, t)
    marks = [(gmv, "Minimum variance", t.aqua, "circle")]
    if best is not None:
        marks.append((best, "Maximum Sharpe (tangency)", t.orange, "diamond"))
    marks.append((own, "Your portfolio", t.blue, "square"))
    for p, name, color, symbol in marks:
        fig.add_scatter(
            x=[p.volatility], y=[p.expected_return], mode="markers", name=name,
            marker=_dot(color, t, 15, symbol), hovertemplate=RISK_RETURN,
        )  # fmt: skip
    values = np.concatenate([rets, mu.to_numpy(), [risk_free]])
    pad = 0.08 * (values.max() - values.min())
    fig.update_xaxes(range=[0, x_max])
    fig.update_yaxes(range=[values.min() - pad, values.max() + pad])
    fig.update_layout(margin_t=70)
    return fig


def weights(table: pd.DataFrame, t: Theme):
    """Weights of three portfolios side by side; columns are portfolios."""
    fig = _figure(t, y_format=".0%", height=360)
    colors = dict(zip(table.columns, (t.blue, t.aqua, t.orange), strict=False))
    for name in table:
        fig.add_bar(
            x=list(table.index), y=table[name], name=name,
            marker=dict(color=colors[name], cornerradius=4),
            hovertemplate="%{x}<br>%{y:.1%}<extra>%{fullData.name}</extra>",
        )  # fmt: skip
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    return fig


def characteristic_line(x, y, alpha, beta, name, market, t: Theme):
    fig = _figure(
        t, f"Excess return of {market}", f"Excess return of {name}", ".0%", ".0%"
    )
    fig.add_scatter(
        x=x, y=y, mode="markers", name="One period",
        marker=dict(color=t.blue, size=8, opacity=0.45),
        customdata=[d.strftime("%d %b %Y") for d in x.index],
        hovertemplate="%{customdata}<br>Market %{x:.1%}<br>Asset %{y:.1%}<extra></extra>",
    )  # fmt: skip
    ends = np.array([x.min(), x.max()])
    fig.add_scatter(
        x=ends, y=alpha + beta * ends, mode="lines", name=f"Slope: beta = {beta:.2f}",
        line=_line(t.orange, 3), hoverinfo="skip",
    )  # fmt: skip
    return fig


def risk_split(models: dict, t: Theme):
    """Share of each asset's variance explained by the market."""
    names = list(models)[::-1]
    systematic = np.array([models[n].r_squared for n in names])
    fig = _figure(t, "Share of variance", x_format=".0%", height=44 * len(names) + 110)
    for share, label, color in (
        (systematic, "Systematic (market)", t.blue),
        (1 - systematic, "Nonsystematic (own)", t.orange),
    ):
        fig.add_bar(
            y=names, x=share, orientation="h", name=label, width=0.5,
            marker=dict(color=color, line=dict(color=t.surface, width=2)),
            hovertemplate="%{y}<br>%{x:.0%}<extra>%{fullData.name}</extra>",
        )  # fmt: skip
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    fig.update_yaxes(showgrid=False)
    return fig


def security_market_line(table, risk_free, market_return, market_name, t: Theme):
    """Realised mean return against beta, with the CAPM line."""
    fig = _figure(t, "Beta", "Mean return", ".1f", ".0%", height=500)
    betas = table["Beta"]
    x = np.array([min(0, betas.min() * 1.1), max(1.2, betas.max() * 1.15)])
    fig.add_scatter(
        x=x, y=risk_free + x * (market_return - risk_free), mode="lines",
        name="Security market line", line=_line(t.ink, 1.5),
        hovertemplate="Beta %{x:.2f}<br>CAPM return %{y:.1%}<extra></extra>",
    )  # fmt: skip
    holdings = table.drop(index=["Your portfolio", market_name])
    for name, row in holdings.iterrows():
        required = risk_free + row["Beta"] * (market_return - risk_free)
        fig.add_scatter(
            x=[row["Beta"]] * 2, y=[required, row["Mean return"]], mode="lines",
            line=_line(t.neutral, 1), showlegend=False, hoverinfo="skip", name=name,
        )  # fmt: skip
    for rows, name, color, symbol in (
        (holdings, "Holdings", t.neutral, "circle"),
        (table.loc[["Your portfolio"]], "Your portfolio", t.blue, "square"),
        (table.loc[[market_name]], f"Benchmark ({market_name})", t.orange, "diamond"),
    ):
        fig.add_scatter(
            x=rows["Beta"], y=rows["Mean return"], name=name,
            mode="markers+text" if name == "Holdings" else "markers",
            text=list(rows.index), textposition="top center",
            textfont=dict(color=t.muted, size=12), marker=_dot(color, t, 13, symbol),
            customdata=rows["Jensen's alpha"],
            hovertemplate="%{text}<br>Beta %{x:.2f}<br>Mean return %{y:.1%}"
            "<br>Jensen's alpha %{customdata:+.1%}<extra></extra>",
        )  # fmt: skip
    return fig


def capital_market_line(table, risk_free, market_name, t: Theme):
    fig = _figure(t, "Volatility", "Mean return", ".0%", ".0%", height=460)
    market = table.loc[market_name]
    slope = market["Sharpe"]
    x_max = table["Volatility"].max() * 1.12
    fig.add_scatter(
        x=[0, x_max], y=[risk_free, risk_free + slope * x_max], mode="lines",
        name="Capital market line", line=_line(t.ink, 1.5), hovertemplate=RISK_RETURN,
    )  # fmt: skip
    holdings = table.drop(index=["Your portfolio", market_name])
    _asset_points(fig, holdings["Mean return"], holdings["Volatility"], t)
    for row, name, color, symbol in (
        (market, f"Benchmark ({market_name})", t.orange, "diamond"),
        (table.loc["Your portfolio"], "Your portfolio", t.blue, "square"),
    ):
        fig.add_scatter(
            x=[row["Volatility"]], y=[row["Mean return"]], mode="markers", name=name,
            marker=_dot(color, t, 15, symbol), hovertemplate=RISK_RETURN,
        )  # fmt: skip
    fig.update_xaxes(range=[0, x_max])
    return fig


def ranked_bars(values: pd.Series, value_format: str, t: Theme, highlight: dict):
    """Horizontal bars, best first. ``highlight`` maps a name to its color."""
    values = values.dropna().sort_values()
    fig = _figure(t, x_format=value_format, height=36 * len(values) + 70)
    fig.add_bar(
        y=list(values.index), x=values, orientation="h", width=0.55, showlegend=False,
        marker=dict(
            color=[highlight.get(n, t.neutral) for n in values.index], cornerradius=4
        ),
        texttemplate=f"%{{x:{value_format}}}", textposition="outside",
        textfont=dict(color=t.ink), cliponaxis=False,
        hovertemplate=f"%{{y}}<br>%{{x:{value_format}}}<extra></extra>",
    )  # fmt: skip
    span = max(values.max(), 0) - min(values.min(), 0)
    fig.update_xaxes(
        range=[
            min(values.min(), 0) - (0.15 * span if values.min() < 0 else 0),
            max(values.max(), 0) + 0.15 * span,
        ],
        showticklabels=False, zeroline=True, zerolinecolor=t.axis,
    )  # fmt: skip
    fig.update_yaxes(showgrid=False)
    fig.update_layout(margin_t=10)
    return fig


def yield_curves(curves: list, t: Theme):
    """``curves`` holds (name, color, years, today's rates, earlier rates or None)."""
    fig = _figure(t, "Years to maturity", "Yield", "", ".1%")
    for name, color, years, now, before in curves:
        if before is not None:
            fig.add_scatter(
                x=years, y=before, mode="lines", name=f"{name}, one year earlier",
                line=_line(color, 1.5, "dot"),
                hovertemplate="%{x:.1f} years<br>%{y:.2%}<extra>%{fullData.name}</extra>",
            )  # fmt: skip
        fig.add_scatter(
            x=years, y=now, mode="lines", name=name, line=_line(color, 2.5),
            hovertemplate="%{x:.1f} years<br>%{y:.2%}<extra>%{fullData.name}</extra>",
        )  # fmt: skip
    fig.update_layout(margin_t=70)
    return fig


def price_and_yield(yields, exact, tangent, curved, point, t: Theme):
    """Bond price against yield, with the duration and convexity approximations."""
    fig = _figure(t, "Yield to maturity", "Price with accrued interest", ".1%", ".0f")
    hover = "Yield %{x:.2%}<br>Price %{y:.2f}<extra>%{fullData.name}</extra>"
    for y, name, line in (
        (tangent, "Duration only", _line(t.orange, 2, "dash")),
        (curved, "Duration and convexity", _line(t.aqua, 2, "dot")),
        (exact, "Exact price", _line(t.blue, 3)),
    ):
        fig.add_scatter(
            x=yields, y=y, mode="lines", name=name, line=line, hovertemplate=hover
        )
    fig.add_scatter(
        x=[point[0]], y=[point[1]], mode="markers", name="Today",
        marker=_dot(t.ink, t), hovertemplate=hover,
    )  # fmt: skip
    return fig


def payments(table: pd.DataFrame, y_title: str, t: Theme):
    """Stacked coupons and principal; one row per bar."""
    fig = _figure(t, "", y_title, "", ",.0f", height=380)
    for name, color in (("Coupon", t.blue), ("Principal", t.orange)):
        fig.add_bar(
            x=[str(i) for i in table.index], y=table[name], name=name, width=0.6,
            marker=dict(color=color, line=dict(color=t.surface, width=2)),
            hovertemplate="%{x}<br>%{y:,.2f}<extra>%{fullData.name}</extra>",
        )  # fmt: skip
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    fig.update_xaxes(type="category")
    return fig


def rate_shock(shifts, exact, tangent, chosen, t: Theme):
    """Change in value of the bonds when all their yields move together."""
    fig = _figure(t, "Change in yields", "Change in value (€)", "+.1%", ",.0f")
    hover = "Yields %{x:+.2%}<br>€%{y:,.0f}<extra>%{fullData.name}</extra>"
    fig.add_hline(y=0, line=_line(t.axis, 1))
    for y, name, line in (
        (tangent, "Duration only", _line(t.orange, 2, "dash")),
        (exact, "Exact", _line(t.blue, 3)),
    ):
        fig.add_scatter(
            x=shifts, y=y, mode="lines", name=name, line=line, hovertemplate=hover
        )
    fig.add_scatter(
        x=[chosen[0]], y=[chosen[1]], mode="markers", name="Your scenario",
        marker=_dot(t.ink, t), hovertemplate=hover,
    )  # fmt: skip
    return fig


def promised_and_delivered(table: pd.DataFrame, equal: float, t: Theme):
    """Sharpe ratios of the optimised portfolios before and after the fact."""
    fig = _figure(t, y_title="Sharpe ratio", y_format=".1f", height=380)
    for name, color in (("Promised", t.neutral), ("Delivered", t.blue)):
        fig.add_bar(
            x=list(table.index), y=table[name], name=name, width=0.2,
            marker=dict(color=color, cornerradius=4),
            texttemplate="%{y:.2f}", textposition="outside", cliponaxis=False,
            textfont=dict(color=t.ink),
            hovertemplate="%{x}<br>%{y:.2f}<extra>%{fullData.name}</extra>",
        )  # fmt: skip
    fig.add_hline(
        y=equal, line=_line(t.muted, 1.5, "6px,4px"),
        annotation_text=f"Equal weights delivered {equal:.2f}",
        annotation_position="top right", annotation_font_color=t.muted,
    )  # fmt: skip
    fig.update_layout(barmode="group")
    return fig


def growth_comparison(lines: list, benchmark: tuple, t: Theme):
    """Growth of 100 for several (name, returns, color), and the benchmark."""
    fig = _figure(t, y_title="Value of €100", y_format=",.0f", height=480)
    for name, returns, line in [
        (*benchmark, _line(t.ink, 1.5, "dot")),
        *((n, r, _line(color)) for n, r, color in reversed(lines)),
    ]:
        first = returns.index[0] - (returns.index[1] - returns.index[0])
        wealth = pd.concat([pd.Series([100.0], [first]), 100 * (1 + returns).cumprod()])
        fig.add_scatter(
            x=wealth.index, y=wealth, name=name, mode="lines", line=line,
            hovertemplate="€%{y:,.0f}<extra>%{fullData.name}</extra>",
        )  # fmt: skip
    fig.update_layout(hovermode="x unified")
    return fig


def weight_history(weights: pd.DataFrame, t: Theme):
    """Weights at each rebalancing date, darker meaning larger."""
    fig = _figure(t, height=max(320, 34 * weights.shape[1] + 90))
    fig.add_heatmap(
        x=weights.index, y=list(weights.columns), z=weights.to_numpy().T,
        zmin=0, zmax=max(float(weights.to_numpy().max()), 0.01), ygap=2,
        colorscale=[[0, t.midpoint], [1, t.blue]],
        colorbar=dict(
            thickness=10, outlinewidth=0, tickformat=".0%", tickfont_color=t.muted
        ),
        hovertemplate="%{y}<br>From %{x|%d %b %Y}<br>%{z:.1%}<extra></extra>",
    )  # fmt: skip
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig
