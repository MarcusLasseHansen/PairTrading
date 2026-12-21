## TL-DR:
The literature supported baseline of pairs passing Engle-Granger cointegration, ranked by SSD loses money both with Kalman and rolling OLS. Losses come primarily from mean-reverting spreads breaking their structure. A grid search shows that the adaptability of the models does not change this: profitability needs better picked pairs. Replacing cointegration with a half-life- and hurst-filter while picking the most volatile spreads that pass these filters provides a slight edge, where the trade quality holds up out-of-sample. However, due to survivorship bias of the universe, and a slightly optimistic cost model regarding short borrowing, it is uncertain whether this method would be profitable in a real trading scenario.

## Introduction
Simple pairs trading has experienced a substantial decline in profitability since the late 1980s [1]. Two key challenges to re-establish profitability is an adapting hedge ratios to changing market relationships and identifying pairs whose mean-reverting spread persists out of sample. Prof. Daniel Palomar proposes using Kalman filtering instead of rolling OLS to estimate time-varying hedge ratios, potentially improving adaptability and trading performance [2].

It is the goal of this project to empirically test whether a Kalman filter hedge ratio and different pair-selection filters can make equity pairs trading profitable after realistic retail execution costs.

### Baseline Methodology
Every 21 trading days, all pairs of ticker universe with a mean daily dollar volume $>= \$10000000$ are evaluated over a 504-day lookback window:
- **Selection:** Pairs are selected via an Engle-Granger cointegration test ($p <= 0.05$), ranked by ascending sum of squared deviations (SSD) of prices normalized by the cointegration window's initial price.
- **Signal:** The pair spreads are constructed by a 504-day rolling OLS on log prices and standardized over a 504-day rolling window.
- **Entry:** Open a position when $|z| > 2.0$, freezing the hedge ratio and spread data at entry. To avoid jumping into a spread that is already diverging, a pair must cross equilibrium ($z = 0$) before it becomes eligible to trade. Once a spread crosses $|z| > 2.0$, it cannot trigger again, even if the trade is skipped, until it returns through zero. Entries are also skipped if the hedge ratio falls outside $[1/4, 4]$, either stock is already in an open position, or the portfolio is at its position limit.
- **Exit:** Exit at z = 0, or via a 126-trading-day time stop. Pairs which have had a (time-) stoploss activate may not enter a trade until it crosses zero again.

The settings for the baseline are based on the literature for pairs trading [1] [2] [3] [4] [5] [6].
Full baseline configuration: presets/baseline.py.

### Cost Model
Transaction costs are frequently the reported deciding factor in pairs-trading profitability. To avoid unrealistically profitable backtests, we models a retail Interactive Brokers Pro (Fixed) account with historically accurate daily interest rates:

| Cost Component | Applied To | Modelled Rate / Rule |
| :--- | :--- | :--- |
| **Commission** | Both legs, entry & exit | 0.005/share (1.00 min/order, capped at 1% of order value) |
| **SEC Fee** | Sells only (short entry, long exit) | 0.00206% of notional (~0.21 bps) |
| **FINRA TAF** | Sells only | \$0.000195/share |
| **CAT Fee** | Both legs, entry & exit | $0.000003/share |
| **Bid-Ask Spread** | Both legs, entry & exit | 7.5 bps per fill (15 bps round-trip per leg - configurable via spread_bps) |
| **Short Borrow** | Open short legs daily | 0.5% annual borrow fee on the cash collateral required for the short, set to 102% of the previous day's closing price, rounded up to the nearest dollar per share |
| **Idle Cash Interest** | Uninvested cash & short proceeds daily | Historical Fed Funds Effective Rate minus 0.50% on cash >$10k (scaled for NAV <$100k). Minus 1.25% on short collateral >$100k |
| **Risk-Free Rate** | Sharpe ratio benchmark (daily) | Historical 3-month US Treasury yield |

**Notable Exclusions & Assumptions:**
- **Market impact:** Assumed zero given the small account size ($100000) and $10000000 daily dollar-volume liquidity filter.
- **Short availability:** Assumed always available at a flat 0.5% rate. In real trading, hard-to-borrow tickers and recalls during banking stress would reduce returns.
- **Static fee & spread schedules:** Regulatory fees and the 15 bps bid-ask spread are held constant over time, this is assumed to have neligeble impact.
- **Dividend-adjusted prices:** Share counts and per-share fees are computed on adjusted prices, which slightly overstates historical share counts (and therefore per-share fees), making the cost estimate slightly conservative.
- **Taxes:** Excluded.

### Ticker Universe
The universe consists of 87 US-listed banks spanning G-SIBs to regional and community banks, split into an in-sample period (2008-01-02 to 2023-12-29) and an out-of-sample period (2024-01-02 to present). The $10M daily dollar-volume liquidity filter narrows the active trading set to large- and mid-cap banks. Previously conducted tests show that restricting pairs to hand-crafted economic sub-buckets yielded too few trades to outperform an universe-wide pairing.

> **Survivorship Bias:** Because this project relies on free yfinance data, failed or acquired banks are delisted and not available for the dataset. This introduces severe survivorship bias, particularly during the 2008 and 2023 banking crises. Results should therefore be interpreted as an upper bound.

> **Note on Bucket Lookahead Bias:** The legacy sub-bucket definitions in settings.py were made using current bank sizes. Because intra-bucket pairings was abandoned, this was left unfixed.

**Kalman versus rolling OLS**
Methodology:
To adapt the baseline strategy to a Kalman filter we simply calculate the spread with the \beta and \alpha from the filter instead of a rolling OLS.Kalman setup: Model the spread using a Kalman filter closely following Palomar [2] with $a = 5\times 10^{-5}$, 504-day z-score window, and $|z| = 2.0$ entry (to match the baseline and clear the 15 bps round-trip spread). Freezing $\alpha, \beta$ at entry: Without freezing, a continuously adapting Kalman filter absorbs spread divergence into the hedge ratio, pulling $z \to 0$ and triggering "reversion" exits at a realized loss.

> **Note on cointegration**: Engle-Granger still uses static OLS to avoid the Kalman filter artificially making non-cointegrated pairs appear stationary.

### Results and Discussion

#### Initial In-Sample Baseline vs. Kalman
We first compare the baseline rolling OLS strategy against the Kalman filter over the in-sample universe (2008-01-02 to 2023-12-29. Trading begins in late 2013 after the 1464-day buffer, covering 2562 trading days):

<img
  src="https://github.com/MarcusLasseHansen/PairTrading/blob/main/results/kalman_baseline_comparison.png?raw=true"
  alt="Kalman filter vs baseline equity curves"
  width="700"
/>

| Metric | Rolling OLS | Kalman Filter |
| :--- | :---: | :---: |
| **Total Trades** | 67 | 88 |
| **Win Rate (Net)** | 56.7% | 62.5% |
| **Profit Factor (Net)** | 0.86 | 0.76 |
| **Avg Holding Period** | 93.2 days | 76.5 days |
| **Strategy P&L (Excl. Interest)** | -$8,950 | -$19,672 |
| **CAGR (Excl. Interest)** | -0.92% | -2.13% |
| **Max Drawdown** | 19.0% | 23.4% |
| **Sharpe Ratio (Incl. / Excl. Interest)** | -0.22 / -0.09 | -0.40 / -0.26 |
| **Fees + Borrow Costs** | $3,394 | $3,565 |
| **SPY Beta ($R^2$)** | 0.064 (2.4%) | 0.041 (1.0%) |

From this comparison we see that **neither method is profitable at baseline parameters**. Both strategies lose money before and after taking interest into account, and both substantially underperform the risk-free rate. Rolling OLS loses less than the Kalman filter with a smaller drawdown.
**Losses are driven by structural pair breaks, not transaction costs**. Both methods have win rates above 50%, yet negative profit factors. Combined fees and borrow costs account for only a fraction of the losses. This points to small mean-reverting gains being wiped out by a handful of large losses on diverging pairs that hit the 126-day time stop. It should also be noted that the lost interest by deployed capital is another substational loss.
**Kalman trades faster, but worse**. Because the Kalman filter adapts its hedge ratio more quickly, it generates ~31% more trades with shorter average holding periods and a higher win rate. However, it suffers larger drawdowns, most visibly in late 2016, the March 2020 shock, and the 2023 regional banking stress.
**Market neutrality holds**. Both portfolios remain effectively market- and sector-neutral, with near-zero betas and $R^2 < 3\%$ against SPY, KBE, and KRE. The negative performance is therefore a spread-selection and parameter issue rather than unintended exposure.


#### Parameter sensitivity analysis
To test whether the baseline results depend on a lucky choice of spread-model adaptability speed, we run pairwise grid searches over each model's primary adaptability parameter. This being the hyperparameter $a$ for the Kalman filter and the lookback window init_time for rolling OLS. We pair these primariy adaptability parameters against the entry threshold $|z|$ and the time-stop threshold. Because portfolio-level earnings are path-dependent under our 3-pair cap, we relax this cap to reduce the path dependency: (max_pairs = 50, initial capital $\$10000000$). We evaluate each cell of the grid search using the Newey-West (HAC) $t$-statistic on daily interest exclusive portfolio PnL.

Robust parameters are expected to show up as plateus, whereas overfitted parameter choices are expected to show up as spikes.

<img
  src="https://github.com/MarcusLasseHansen/PairTrading/blob/main/results/param_scan_data/parameter_scans_heatmap.png"
  alt="parameter scan heatmap"
  width="1200"
/>

**There is no statistically significant edge.** Only 4 of 572 cells exceed $t > 2.0$ (all in the Kalman $a$ vs. time_stop grid), which does not survive a multiple-testing correction.
If anything can be read into the noise, very low entry thresholds ($|z| <= 1.0$) consistently fail as transaction costs presumably overwhelm small spreads. Kalman leans toward shorter time stops (30–50 days), whereas rolling OLS leans toward longer ones (210–250 days).
Because no region is statistically significant, we avoid overfitting to noise and keep the literature-based baseline parameters.

This leads us to conclude that the selection of which pairs to trade is the primary bottleneck for the profitability of the pair-trading strategy.

To recreate the data run the settings specified in presets/kalman_param_scan.py

### Pair Selection

#### Cointegration Persistence
A core assumption of cointegration-based pairs trading is that pairs identified as cointegrated in-sample will remain cointegrated out-of-sample. To test whether Engle-Granger cointegration actually has predictive power in our banking universe, the pairs every 21 trading days. At each step, we test all liquid pairs ($>= \$10000000$ mean daily dollar volume) for cointegration ($p <= 0.05$) over the trailing 504 days, then check whether those same cointegrated and non-cointegrated pairs test as cointegrated over the following 504 days.

| Metric | Cointegration rate |
| :--- | :---: |
| **Cointegrated / Total Liquid Pairs** | 8.18% |
| **Still Cointegrated / Previously Cointegrated** | 7.83% |
| **Newly Cointegrated / Previously Non-Cointegrated** | 8.07% |

From this we see that cointegrated pairs have **0 out-of-sample persistence**. A pair that passes the Engle-Granger test in the trailing 2-year window has a 7.83% chance of remaining cointegrated in the next 2-year window, which is slightly lower than the 8.07% rate at which previously non-cointegrated pairs become cointegrated. At an unadjusted $\alpha = 0.05$ cutoff across hundreds of pairs, the test's 8.18% hit rate is **only marginally above the 5% false-positive rate** expected by chance. Past Engle-Granger cointegration thus has no predictive edge for future cointegration.

Because Engle-Granger cointegration does not persist out-of-sample in this universe, **relying on it as a filter selects noise rather than durable mean-reverting spreads.**

To reproduce this test see presets/cointegration_persistence.py

#### Pair-Selection Filters
To test whether standard pair-selection filters actually separate mean-reverting trades from 126-day stoploss breaks, we run an uncapped simulation across all liquid pairs ($>= \$10000000$ daily dollar volume) and evaluate each resolved trade by whether it would have passed each filter at entry, if it would earn money, and if it reverted or triggered the stoploss.

**Filters tested:**
- coint: Engle-Granger cointegration ($p <= 0.05$, no FDR).
- near_size: Mean daily dollar volume of the two tickers within $3$ times of each other.
- hl: Spread mean-reversion half-life between 2 and 15 trading days.
- ret_corr / px_corr: Pearson correlation $> 0.70$ on daily log-returns or log-prices.
- hurst: Spread Hurst exponent below threshold (0.40 for Rolling OLS, 0.20 for Kalman. It is lowered for Kalman because its adaptive hedge ratio absorbs slow drift and dampens estimated Hurst exponents, matching $~13%$ coverage across both models). [7]
- hedge_rat_stab: Pairs in the bottom 50% of both hedge-ratio volatility ($\sigma_\beta / |\bar{\beta}|$) and daily hedge-ratio movement.
- stab_hurst: hedge_rat_stab and hurst applied together.
- hl_hurst: hl and hurst applied together.

**Rolling OLS** (3175 trades - baseline stoploss rate: 62.4%):

| Metric | coint | near_size | hlresults/param_scan_data/parameter_scans_heatmap.png | ret_corr | px_corr | hurst | hedge_rat_stab | stab_hurst | hl_hurst |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coverage** | 15.3% | 41.0% | 9.7% | 80.6% | 75.7% | 13.0% | 38.9% | 5.7% | 6.6% |
| **Stoploss rate (kept)** | 58.0% | 62.0% | 45.1% | 62.5% | 63.8% | 51.8% | 55.6% | 52.8% | 42.8% |
| **Stoploss delta (kept − dropped)** | -5.2% | -0.8% | -19.2% | +0.5% | +5.5% | -12.2% | -11.1% | -10.2% | -21.0% |
| **Youden's J** | +0.029 | +0.008 | +0.072 | -0.003 | -0.043 | +0.059 | +0.113 | +0.023 | +0.055 |
| **Avg gross returns (kept)** | +0.36% | +0.88% | +2.36% | +1.01% | +0.92% | +0.77% | +1.28% | +0.77% | +2.20% |

**Kalman Filter** (7974 trades - baseline stoploss rate: 35.8%):

| Metric | coint | near_size | hl | ret_corr | px_corr | hurst | hedge_rat_stab | stab_hurst | hl_hurst |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coverage** | 9.5% | 41.5% | 91.8% | 76.5% | 62.7% | 13.3% | 29.1% | 1.5% | 11.1% |
| **Stoploss rate (kept)** | 38.2% | 34.6% | 35.2% | 36.8% | 36.7% | 25.7% | 35.4% | 28.9% | 24.7% |
| **Stoploss delta (kept − dropped)** | +2.7% | -2.0% | -6.7% | +4.1% | +2.5% | -11.7% | -0.5% | -7.0% | -12.5% |
| **Youden's J** | -0.010 | +0.021 | +0.022 | -0.032 | -0.026 | +0.059 | +0.005 | +0.005 | +0.054 |
| **Avg gross returns (kept)** | +0.66% | +0.81% | +0.62% | +0.39% | +0.47% | +0.70% | +0.80% | +0.20% | +0.92% |

Engle-Granger cointegration (coint) shows near-zero or negative separation, under Kalman, cointegrated pairs hit the stoploss more often than rejected pairs. Both correlation filters (ret_corr, px_corr) perform worse than random across both models, and near_size has negligible effect. Under Rolling OLS, hedge-ratio stability (hedge_rat_stab) delivers the best overall separation at healthy coverage (38.9%), while half-life (hl) and Hurst (hurst) cut stoploss rates by 19.2% and 12.2%, respectively. Under Kalman, the adaptive hedge ratio keeps almost all spreads within the 2–15 day half-life window. This leaves the Hurst filter as the only individual filter with meaningful separation. Running half-life and Hurst together (hl_hurst) achieves the lowest stoploss rates in both models, though Youden's J stays roughly flat because coverage drops sharply. Combining stability and Hurst (stab_hurst) reduces coverage too far without improving separation. Under Rolling OLS, hl and hl_hurst nearly double the baseline gross return (+1.21%). Under Kalman, hl_hurst lifts average gross return by nearly 50% (+0.92% vs. +0.62% baseline).

#### Pair Ranking
When more pairs pass the filter screening than the portfolio can hold, the ranking rule decides which pairs are traded. Using the same uncapped trade dataset as the pair selection setting, we bucket every resolved trade into quintiles based on its rank at entry.

- ssd: Ascending sum of squared deviations of normalized prices (baseline). [5] [6]
- zero_crossings: Descending count of spread zero-crossings (minimum 12/year). [1]
- expt_profit: Descending estimated historical profit (trade_count × (2σ − trade_cost)).
- hurst_exp: Ascending spread Hurst exponent (most mean-reverting first). [7]
- sigma: Ascending spread standard deviation (lowest volatility first).

The below tables show Avg gross return *(stoploss rate)*

**Rolling OLS** (baseline avg gross return: +1.21%, stoploss rate: 62.4%):
| Quintile | ssd | zero_crossings | expt_profit | hurst_exp | sigma |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Q1 (best)** | +1.10% *(58.9%)* | +1.70% *(48.2%)* | +2.06% *(82.5%)* | +1.17% *(53.2%)* | +1.47% *(50.8%)* |
| **Q2** | +1.73% *(60.0%)* | +1.74% *(56.1%)* | +2.11% *(67.2%)* | +1.27% *(59.2%)* | +0.95% *(65.6%)* |
| **Q3** | +0.99% *(61.4%)* | +0.56% *(64.2%)* | +1.99% *(59.2%)* | +0.71% *(66.5%)* | +1.20% *(70.6%)* |
| **Q4** | +1.48% *(65.9%)* | +1.25% *(62.4%)* | +1.32% *(61.4%)* | +1.29% *(73.5%)* | -0.09% *(83.1%)* |
| **Q5 (worst)** | +0.47% *(71.8%)* | +0.72% *(65.6%)* | +0.82% *(59.5%)* | +2.07% *(74.4%)* | +3.15% *(91.9%)* |

**Kalman Filter** (baseline avg gross return: +0.62%, stoploss rate: 35.8%):
| Quintile | ssd | zero_crossings | expt_profit | hurst_exp | sigma |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Q1 (best)** | +0.34% *(36.9%)* | +0.35% *(29.8%)* | +0.44% *(36.3%)* | +0.46% *(30.4%)* | +0.56% *(30.2%)* |
| **Q2** | +0.67% *(35.2%)* | +0.50% *(33.8%)* | +0.77% *(35.8%)* | +0.28% *(33.4%)* | +0.80% *(33.6%)* |
| **Q3** | +1.07% *(34.3%)* | +0.76% *(35.6%)* | +0.84% *(35.5%)* | +0.48% *(37.0%)* | +0.92% *(36.9%)* |
| **Q4** | +0.73% *(34.4%)* | +0.95% *(39.4%)* | +0.67% *(34.4%)* | +0.99% *(39.2%)* | +0.60% *(41.1%)* |
| **Q5 (worst)** | +0.27% *(38.3%)* | +0.64% *(44.7%)* | +0.33% *(36.8%)* | +1.17% *(43.7%)* | -0.28% *(46.0%)* |

The filters 'zero_crossings', 'hurst_exp', and 'sigma' all sort stoploss rates cleanly from Q1 to Q5 in both models, however the filters do not sort the average gross returns.
Pairs that rank highest on stability or mean reversion have tighter spreads and therefore smaller reversion payoffs, which offsets their lower stoploss rates. Conversely, expt_profit chases wider spreads producing the highest Q1 gross return under Rolling OLS (+2.06%) but also the worst stoploss rate (82.5%). Under Rolling OLS, zero_crossings provides the best overall balance, clearly outperforming the baseline ssd ranking. Under Kalman, no ranking lifts Q1 gross returns above the +0.62% baseline in every method, Q1 underperforms the middle quintiles.

Both expt_profit Q1 and sigma Q5 pick the widest, most volatile spreads. On a huge divergence, even a partial rebound before the 126-day time stop often closes at a profit, roughly 60% of their stoploss exits still finish positive, while full reversions average +11% to +15%. In reality, the most volatile bank pairs are often stressed or failing banks. Because yfinance excludes delisted and bankrupt banks, every struggling bank in this dataset survived and eventually bounced back. Buying the beaten-down stock in a survivor-only dataset therefore harvests artificial rebounds while hiding the wipeouts. In live trading, these unstable pairs carry the worst crash risk and short-recall risk, so their apparent profits should be treated as a survivorship-bias artifact.

Reproduce via presets/filter_rolling_ols_data.py, presets/filter_kalman_data.py

### Applying the analysis
The previous analysis sections imply that the most profitable settings would be the literature based parameters. The filter analysis suggests two approaches: Using the sigma ranking sorted by decending while the hl_hurst filter sorts out the worst breaks, and using the zero_crossings ranking. These two ranking/filter pairs respectively attempt to capture the most profitable pairs and the most surely mean-reverting pairs.

#### In-sample

Both approaches were evaluated in-sample over 2562 trading days (late 2013 through 2024, following the initial warm-up period) using the literature-based parameters: a 504-day lookback and pair-finding window, a 21-day retest interval, entry/exit thresholds of $z = 2.0 / 0.0$, a 126-day time stop, and a maximum of 3 concurrent pairs.

<img
  src="https://github.com/MarcusLasseHansen/PairTrading/blob/main/results/zero_crossings_comparison.png"
  alt="in-sample zero crossings backtest"
  width="700"
/>
<img
  src="https://github.com/MarcusLasseHansen/PairTrading/blob/main/results/filter_bet_comparison.png"
  alt="in-sample sigma descending + mean reversion filter"
  width="700"
/>

| Strategy Configuration | Trades | Win Rate (net) | Profit Factor | Avg P&L ($) | CAGR | Max DD | Sharpe (excl. int.) | Sharpe (incl. int.) | Calmar | SPY Alpha excl. int. ($t-stat$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sigma (desc.) + hl_hurst - Rolling OLS** | 62 | 74.2% | 2.48 | 844.07 | 4.18% | 12.51% | 0.60 | 0.51 | 0.33 | +3.68% (1.82) |
| **Sigma (desc.) + hl_hurst - Kalman** | 104 | 80.8% | 1.26 | 194.20 | 1.14% | 28.82% | 0.17 | 0.07 | 0.04 | -0.37% (-0.13) |
| **Most zero_crossings - Rolling OLS** | 76 | 61.8% | 1.25 | 202.29 | 1.11% | 20.64% | 0.17 | 0.06 | 0.05 | -0.03% (-0.01) |
| **Most zero_crossings - Kalman** | 104 | 66.3% | 1.00 | 3.09 | 0.06% | 21.03% | 0.05 | -0.08 | 0.00 | -0.10% (-0.05) |

**Sigma (descending) + hl_hurst filter**
This configuration delivers a clear improvement over the baseline, where both Rolling OLS and the Kalman filter ended with negative P&L excluding interest. Rolling OLS generates <span>$</span>51698 in P&L excluding interest (5.08% yearly return on total equity, 7.37% on average gross deployed), maintains a relatively contained 12.51% maximum drawdown, and steadily outperforms the risk-free rate over the 10-year period. It also shows low market and sector exposure ($\beta \approx 0.05\text{--}0.06$ against SPY, KBE, and KRE) while producing positive annualized alpha of ~3.7% excluding interest that approaches statistical significance ($t = 1.82$ against SPY, $t = 1.91$ against KBE, and $t=1.92$ against KRE).

By contrast, the Kalman filter under the same rules achieves a higher net win rate (80.8% vs. 74.2%) but suffers from severe losses. In 2023 a 28.82% drawdown wipes out most of its gains, leaving it barely above the risk-free rate by 2024 with a Sharpe ratio of 0.17 excluding interest.

**zero_crossings ranking**
Prioritizing frequent mean reversion via zero_crossings without the half-life and Hurst filters underperforms significantly. Both models spend nearly 100% of their time in the market with high average gross exposure (~98–99%) and longer average holding periods (70.0 days for Kalman; 92.8 days for Rolling OLS), which inflates borrow costs (\$2515–\$2622) without generating sufficient spread profit to compensate. The Kalman filter effectively breaks even ($639 P&L excluding interest, 0.06% CAGR, negative Sharpe including interest), while Rolling OLS manages only a 1.11% CAGR, a 20.64% maximum drawdown, and an alpha that is statistically insignificant from zero across all benchmarks.

**Capital deployment**
Notably, the top-performing Rolling OLS configuration maintains an average gross exposure of 58.6% despite being in the market 90.5% of the time, indicating that all three pair slots are not filled simultaneously most of the time. This reflects the selectivity of the hl_hurst filter: restricting entries to pairs with strong mean-reversion characteristics and potential returns. Deployed capital earns significant returns (7.37% annualized return on average gross deployed, excluding interest), while unallocated cash continues to accrue interest. One could argue that max_pairs should be set to 2 to fix this.

Overall, the in-sample results indicate that filtering for mean-reversion quality while ranking for profit potential is substantially more effective than the baseline and ranking by the most safe pairs, with **Rolling OLS** providing far better drawdown control and risk-adjusted returns than the Kalman filter.

For replication of these results see presets/analysis_filter_bet.py and presets/analysis_zero_crossings.py

#### Out-of-sample

The top-performing in-sample configuration, Rolling OLS with sigma (descending) ranking and the hl_hurst filter, was evaluated out-of-sample over 742 trading days (2024 through December 2026, following the 504-day warm-up period starting in late 2021).

<img
  src="https://github.com/MarcusLasseHansen/PairTrading/blob/main/results/oos_result.png"
  alt="Out-of-sample run rolling ols with sigma descending ranking and hurst + halflife filters"
  width="700"
/>

| Period | Trades | Win Rate (net) | Profit Factor | Avg P&L ($) | CAGR | Max DD | Sharpe (excl. int.) | Sharpe (incl. int.) | Calmar | Time in Market |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **In-sample (2014–2024)** | 62 | 74.2% | 2.48 | 844.07 | 4.18% | 12.51% | 0.60 | 0.51 | 0.33 | 90.5% |
| **Out-of-sample (2024–2026)** | 7 | 71.4% | 2.64 | 714.76 | 1.09% | 5.76% | 0.31 | -0.03 | 0.19 | 29.6% |

At the portfolio level, out-of-sample performance appears a lot worse than in-sample. The strategy delivers $3234 in P&L excluding interest over three years, a 0.31 Sharpe ratio excluding interest, and statistically insignificant positive alpha across benchmarks. However, this drag is driven by low activity rather than a breakdown of the underlying edge. Across the 7 trades executed, trade-level quality closely mirrors the in-sample results: net win rate, profit factor, average net P&L per trade, and average holding period is nearly identical to the in-sample trades. All 5 winning trades exited by mean reversion, while both losing trades were closed by the 126-day abs_time_stoploss.

The strategy took zero trades throughout 2024 and 2025, with all 7 trades occurring in 2026 (beginning January 21, 2026). As a result, time in market dropped to 29.6% compared to 90.5% in-sample. This two year trading stop is a consequence of the 504-day rolling pair-finding window combined with using strict mean-reversion filters (hl_hurst) in a single-sector universe. The 2023 regional banking crisis introduced structural breaks and trending dislocations that remained inside the 2-year lookback window through 2024–2025, causing the filter to reject candidate pairs until spreads normalized.

Overall, the out-of-sample test validates the robustness of the hl_hurst + sigma selection logic when qualifying pairs exist. It also exposes a limitation of the current setup, as the strategy can have idle capital for extended periods following a sector-wide market shock.

### Conclusion
The literature standard pairs trading methodology is unprofitable under both Rolling OLS and the proposed Kalman filter, with losses driven by structural breaks and non-persistent Engle-Granger cointegration rather than transaction costs. The Kalman filter improves the stoploss-rate however suffers worse drawdowns. Switching to a half-life and Hurst filter (hl_hurst) ranked by descending spread volatility (sigma) made Rolling OLS profitable in-sample (4.18% CAGR, 0.60 Sharpe excl. interest) and preserved trade quality out-of-sample, though the 504-day lookback left capital idle through 2024–2025 after the 2023 banking crisis. Still, these results are strictly an upper bound, as the data is survivorship biased. After accounting for the suvivorship bias and shorting availability during a market crisis, it is doubtful if this methodology remains profitable.

### Outlook:
This project naturally opens several aveneus of further research. Applying the hl_hurst + sigma framework across multiple sectors would prevent idle capital after single-sector shocks. Retesting on non-survivorship biased data with realistic borrow and recall constraints is needed to verify whether descending sigma retains its edge. Lastly, moving to basket or index arbitrage, or applying this framework to intraday equities, ETFs, or commodities, could offer more profitable mean reversions.

## Replication
To replicate any specific experiment, copy the contents of the referenced preset file from presets/ into settings.py and run main.py.
The ticker data used for in-sample and out-of-sample is in insample_data/ and oos_data/.

> **Note on .data/:** Historical price and rate data is loaded from .data/ if the folder exists. When changing the ticker universe in settings.py, delete .data/ so fresh data are downloaded. Any trading day where a ticker has missing data is dropped across the universe, so verify that newly added tickers do not truncate the available history.

## References
[1] B. H. Do and R. W. Faff, "Does Simple Pairs Trading Still Work?," *Financial Analysts Journal*, vol. 66, no. 4, pp. 83–95, Jul./Aug. 2010.

[2] D. P. Palomar, *Portfolio Optimization: Theory and Application*. Cambridge, U.K.: Cambridge Univ. Press, 2025.

[3] C. Krauss, "Statistical Arbitrage Pairs Trading Strategies: Review and Outlook," *Journal of Economic Surveys*, vol. 31, no. 2, pp. 513–545, Apr. 2017.

[4] M. Clegg, "On the Persistence of Cointegration in Pairs Trading," *SSRN Working Paper No. 2491201*, Jan. 2014.

[5] E. Gatev, W. N. Goetzmann, and K. G. Rouwenhorst, "Pairs Trading: Performance of a Relative-Value Arbitrage Rule," *The Review of Financial Studies*, vol. 19, no. 3, pp. 797–827, Fall 2006.

[6] H. Rad, R. K. Y. Low, and R. Faff, "The profitability of pairs trading strategies: distance, cointegration and copula methods," *Quantitative Finance*, vol. 16, no. 10, pp. 1541–1558, Oct. 2016.

[7] J. P. Ramos-Requena, J. E. Trinidad-Segovia, and M. Á. Sánchez-Granero, "Introducing Hurst exponent in pair trading," *Physica A: Statistical Mechanics and its Applications*, vol. 488, pp. 39–45, Dec. 2017.

Known limitations not reported in text:
- Pair selection is re-run every 21 days on overlapping 504-day windows, this impairs BH FDR severely.
