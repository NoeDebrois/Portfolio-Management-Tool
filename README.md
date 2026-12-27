# Portfolio Management Tool

An interactive web app to analyse and optimise a stock portfolio in euros, built in
Python. It follows the portfolio management topics of CFA Level 1, and each page
explains the theory next to the charts.

![Efficient frontier page, on simulated data](docs/efficient-frontier.png)

*Screenshots use the app's simulated data.*

## What it does

| Page | Content |
|---|---|
| Risk and return | Arithmetic and geometric means, volatility, drawdown, skewness, kurtosis |
| Diversification | Correlations, two-asset mixes, effect of the number of holdings |
| Efficient frontier | Minimum variance, maximum Sharpe, capital allocation line, investor utility |
| Beta and CAPM | Beta regression, security market line, systematic and nonsystematic risk |
| Performance | Capital market line, Sharpe, Treynor, M² and Jensen's alpha |

Weight limits and short sales can be changed, and expected returns can come from
historical means or from the CAPM.

![Beta and CAPM page, on simulated data](docs/capm.png)

## Run it

```bash
git clone https://github.com/NoeDebrois/Portfolio-Management-Tool.git
cd Portfolio-Management-Tool
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Choose **Simulated data** in the sidebar to try it without a connection.

## Data

- **Prices:** Yahoo Finance, through the unofficial
  [yfinance](https://github.com/ranaroussi/yfinance) package. They are adjusted for
  splits and dividends, then converted to EUR. Yahoo's data is meant for personal use,
  so none is stored in this repository.
- **Risk-free rate:** average 3-month rate of AAA euro area government bonds, from the
  [ECB](https://data.ecb.europa.eu/methodology/yield-curves).

Another price source only needs a `prices(tickers, start)` method; see
`portfolio_tool/data.py`.

## Method and limits

- Returns are weekly or monthly. Daily returns would understate correlations between
  Europe and the US, whose markets close at different times.
- The portfolio is rebalanced to its target weights every period, without costs or taxes.
- Optimised portfolios are fitted and measured on the same history, so they look better
  than they would have been in practice.
- Optimisation uses SciPy's SLSQP solver. Tests compare it with closed-form solutions.

## Code

```
app.py             Sidebar, data loading and navigation
views/             One file per page
portfolio_tool/    Statistics, optimisation, CAPM, data and charts, usable without the app
tests/             Tests of the maths, the data handling and every page
```

Run the tests with `pip install -r requirements-dev.txt && pytest`.

## Next steps

Government bonds (pricing, duration, convexity and future cash flows), then sensitivity
and scenario analysis.

*For education only. Not investment advice.*
