# Portfolio Management Tool

An interactive web app to analyse and optimise a portfolio of stocks and government bonds
in euros, built in Python. It follows the portfolio management topics of CFA Level 1, and each page
explains the theory next to the charts.

![Efficient frontier page, on simulated data](docs/efficient-frontier.png)

*Screenshots use the app's simulated data.*

## What it does

| Page | Content |
|---|---|
| Risk and return | Arithmetic and geometric means, volatility, drawdown, skewness, kurtosis |
| Diversification | Correlations, two-asset mixes, effect of the number of holdings |
| Efficient frontier | Minimum variance, maximum Sharpe, capital allocation line, investor utility |
| Test on unseen years | Walk-forward test of the optimised portfolios against equal weights, with trading costs |
| Beta and CAPM | Beta regression, security market line, systematic and nonsystematic risk |
| Performance | Capital market line, Sharpe, Treynor, M² and Jensen's alpha |
| Bonds | Yield curves, price, yield, duration, convexity and payments of each bond |
| Cash flows and rates | Calendar of future payments, effect of a change in interest rates |
| Scenarios | Past crises replayed on today's portfolio, and shocks you choose |

Holdings are found by company name or ticker and added from the sidebar. So
are bonds: fixed-rate government bonds of the US and of 11 euro area countries, or a bond whose
terms you choose.

Weight limits and short sales can be changed, and expected returns can come from
historical means or from the CAPM.

![Bonds page, on simulated data](docs/bonds.png)

## Run it

You need **Python 3.10 or newer**. The Python that comes with macOS is often older
(check with `python3 --version`), and installation then fails with
`No matching distribution found for streamlit`.

[uv](https://docs.astral.sh/uv/) avoids the problem: it downloads a suitable Python and
leaves the system one alone. On macOS or Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # then open a new terminal

git clone https://github.com/NoeDebrois/Portfolio-Management-Tool.git
cd Portfolio-Management-Tool
uv venv --clear --python 3.12
uv pip install -r requirements.txt
source .venv/bin/activate
streamlit run app.py
```

`--clear` replaces the `.venv` folder left by an earlier attempt.

<details>
<summary>Without uv, if you already have Python 3.10 or newer</summary>

```bash
python3 -m venv --clear .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

</details>

Choose **Simulated data** in the sidebar to try it without a connection.

## Data

- **Prices:** Yahoo Finance, through the unofficial
  [yfinance](https://github.com/ranaroussi/yfinance) package. They are adjusted for
  splits and dividends, then converted to EUR. Yahoo's data is meant for personal use,
  so none is stored in this repository.
- **Risk-free rate:** average 3-month rate of AAA euro area government bonds, from the
  [ECB](https://data.ecb.europa.eu/methodology/yield-curves).
- **Euro yield curves and exchange rate:** ECB, daily curves of euro area government bonds,
  AAA rated or all ratings.
- **Euro area bonds:** the ECB's daily
  [list of eligible assets](https://www.ecb.europa.eu/mopo/coll/assets/html/list-MID.en.html),
  which gives ISIN, coupon and maturity. The list does not mark inflation-linked bonds, so
  the app leaves them out by ISIN and maturity date. For Italy, it keeps only the bonds
  that mature on the first of a month.
- **Country yields:** monthly 10-year yields, also from the ECB.
- **US yield curve and bonds:** par yields from the
  [US Treasury](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve)
  and terms of outstanding bonds from its
  [auction data](https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/).

Another price source only needs a `prices(tickers, start)` method; see
`portfolio_tool/data.py`.

## Method and limits

- Returns are weekly or monthly. Daily returns would understate correlations between
  Europe and the US, whose markets close at different times.
- The portfolio is rebalanced to its target weights every period, without costs or taxes.
- On the efficient frontier page, portfolios are fitted and measured on the same history, so
  they look better than they would have been in practice. The test on unseen years corrects
  this, but not the fact that the holdings themselves were picked with hindsight.
- Optimisation uses SciPy's SLSQP solver. Tests compare it with closed-form solutions.
- Bond prices are calculated from the curves. They are not market quotes. Tests check the
  pricing against published US Treasury auction results.
- A country's curve is the AAA curve plus its 10-year spread, with smaller spreads at short
  maturities. The spread is monthly, so it misses the latest moves. On 23 December 2026,
  prices of ten German bonds were within 0.25 of the Bundesbank's reference prices up to
  ten years, and about 2 points too high at 30 years.
- Past crises use the returns of the time. A stock that was not listed yet is replaced by
  its beta times the market.
- A bond's past returns are those of always holding a bond with today's coupon and
  remaining life, so they show the risk of the position as it is now.

## Code

```
app.py             Sidebar, data loading and navigation
views/             One file per page
portfolio_tool/    Statistics, optimisation, CAPM, backtest, bonds, scenarios, data and charts, usable without the app
tests/             Tests of the maths, the data handling and every page
```

Run the tests with `pip install -r requirements-dev.txt && pytest`.

## Next steps

More robust optimisation (shrinkage, Black-Litterman), corporate bonds and an online demo.

*For education only. Not investment advice.*
