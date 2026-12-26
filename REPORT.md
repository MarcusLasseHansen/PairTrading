## TL-DR:
**We find no statistically reliable edge, and the strategy is not viable at retail scale.** Out-of-sample (2024–2026), Rolling OLS returns 1.23% per year before interest and the Kalman filter 0.23%, with little exposure to the direction of the market. Neither return is statistically distinguishable from zero. On a $100k IBKR account, both are also less than the **interest that the tied-up cash and short collateral could have earned**, leaving Sharpe ratios of -0.42 and -0.84.

**We find no evidence that the Kalman filter outperforms Rolling OLS.** It wins more often, but its losses are larger relative to its wins. The two match in-sample on Sharpe ratio before interest. Kalman's is lower out-of-sample (0.11 vs. 0.51), but three years is too short to tell them apart.

**Engle-Granger cointegration is a poor way to select pairs here.** Only 9.5% of pairs that pass this test for a stable long-run price relationship pass again over the next two years, compared to 8.5% of pairs that failed it. Trading only the 20% of pairs with the least volatile static spreads, plus a hedge-ratio stability filter, more than doubles in-sample profit and halves max drawdown.

Even then, **returns depend on market regime and are exposed to survivorship bias**, because the dataset contains only banks that still exist. Over 80% of Rolling OLS's in-sample profit, and over 90% of Kalman's, comes from 2020–2023, mainly from the 2020 and 2023 banking selloffs.

## Introduction
Simple pairs trading has experienced a substantial decline in profitability since the late 1980s [1]. Two key challenges in restoring profitability are adapting hedge ratios to changing market relationships and identifying pairs whose mean-reverting spread persists out-of-sample. Prof. Daniel Palomar proposes using Kalman filtering instead of rolling OLS to estimate time-varying hedge ratios, potentially improving adaptability and trading performance [2].

It is the goal of this project to empirically test whether a Kalman filter hedge ratio and different pair-selection filters can make equity pairs trading profitable after realistic retail execution costs.

### Baseline Methodology
Every 21 trading days, all pairs in the ticker universe with a mean daily dollar volume $>= \$10000000$ are evaluated over a 504-day lookback window:
- **Selection:** Pairs are selected via an Engle-Granger cointegration test ($p <= 0.05$), ranked by ascending sum of squared deviations (SSD) of prices normalized by the cointegration window's initial price.
- **Signal:** The pair spreads are constructed by a 504 day rolling OLS on log prices and standardized over a 504 day rolling window.
- **Execution:** Signals are evaluated at the close of day $t-1$. Entries and exits are both filled at the open of day $t$.
- **Entry:** Open a position when $|z| > 2.0$, freezing the hedge ratio and spread data at entry. To avoid jumping into a spread that is already diverging, a pair must cross equilibrium ($z = 0$) before it becomes eligible to trade. Once a spread crosses $|z| > 2.0$, it cannot trigger again, even if the trade is skipped, until it returns through zero. Entries are also skipped if the hedge ratio falls outside $[1/4, 4]$, either stock is already in an open position, or the portfolio is at its position limit.
- **Exit:** Exit at $z = 0$, or via a 126-trading-day time stop. In this report, "stoploss" always means this time limit: the trade is closed because it has taken too long to revert, not because it has lost a certain amount. After a stoploss, a pair may not be traded again until its spread has crossed zero.

The settings for the baseline are based on the literature for pairs trading [1] [2] [3] [4] [5] [6].
Full baseline configuration: the defaults of Settings in settings.py (preset baseline). Run with python main.py or python main.py --preset baseline

### Cost Model
Transaction costs are frequently the reported deciding factor in pairs-trading profitability. To avoid unrealistically profitable backtests, we model a retail Interactive Brokers Pro (Fixed) account with historically accurate daily interest rates:

| Cost Component | Applied To | Modelled Rate / Rule |
| :--- | :--- | :--- |
| **Commission** | Both legs, entry & exit | $0.005/share ($1.00 min/order, capped at 1% of order value) |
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
- **Static fee & spread schedules:** Regulatory fees and the 15 bps bid-ask spread are held constant over time, which is assumed to have a negligible impact.
- **Dividend-adjusted prices:** Share counts and per-share fees are computed on adjusted prices, which slightly overstates historical share counts (and therefore per-share fees), making the cost estimate slightly conservative.
- **Taxes:** Excluded.

### Ticker Universe
The universe consists of 87 US-listed banks spanning G-SIBs to regional and community banks, split into an in-sample period (2008-01-02 to 2023-12-29) and an out-of-sample period (2024-01-02 to present). The $10M daily dollar-volume liquidity filter narrows the active trading set to large- and mid-cap banks. Previously conducted tests show that restricting pairs to hand-crafted economic sub-buckets yielded too few trades to outperform a universe-wide pairing.

> **Survivorship Bias:** Because this project relies on free yfinance data, failed or acquired banks are delisted and not available for the dataset. This introduces severe survivorship bias, particularly during the 2008 and 2023 banking crises. Results should therefore be interpreted as an upper bound.

> **Note on Bucket Lookahead Bias:** The legacy sub-bucket definitions in bank_bucket_example.txt were made using current bank sizes. Because intra-bucket pairing was abandoned, this was left unfixed.

**Kalman versus rolling OLS**
Methodology:
To adapt the baseline strategy to a Kalman filter, we simply calculate the spread with the $\beta$ and $\alpha$ from the filter instead of a rolling OLS.

Kalman setup: Model the spread using a Kalman filter closely following Palomar [2] with $a = 5\times 10^{-5}$, a 504-day z-score window, and $|z| = 2.0$ entry (to match the baseline and clear the 15 bps round-trip spread). Freezing $\alpha, \beta$ at entry: Without freezing, a continuously adapting Kalman filter absorbs spread divergence into the hedge ratio, pulling $z \to 0$ and triggering "reversion" exits at a realized loss.

> **Note on cointegration**: Engle-Granger still uses static OLS to avoid the Kalman filter artificially making non-cointegrated pairs appear stationary.

## Results and Discussion

#### Initial In-Sample Baseline vs. Kalman
We first compare the baseline rolling OLS strategy against the Kalman filter over the in-sample universe (2008-01-02 to 2023-12-29). Trading begins in late 2013 after the 1464-day buffer, covering 2562 trading days:

<img
  src="results/kalman_baseline_comparison.png"
  alt="Kalman filter vs baseline equity curves"
  width="700"
/>

| Metric | Rolling OLS | Kalman Filter |
| :--- | :---: | :---: |
| **Total Trades** | 171 | 197 |
| **Win Rate (Net)** | 59.1% | 65.0% |
| **Profit Factor (Net)** | 1.30 | 1.22 |
| **Avg Holding Period** | 89.2 days | 84.1 days |
| **Avg Gross Exposure** | 40.3% | 44.2% |
| **Strategy P&L (Excl. Interest)** | +$9,240 | +$6,741 |
| **CAGR (Excl. Interest)** | +0.87% | +0.64% |
| **Max Drawdown (Excl. Interest)** | 7.9% | 8.6% |
| **Sharpe Ratio (Incl. / Excl. Interest)** | 0.09 / 0.29 | -0.00 / 0.23 |
| **Transaction Costs** | $3816 | $4182 |
| **SPY Beta ($R^2$)** | 0.062 (11.3%) | 0.033 (3.8%) |

At baseline settings, both models earn a small profit before interest, but neither offers a strong return for the risk taken. With interest included, both roughly match the risk-free rate, so their Sharpe ratios are close to zero.

Idle capital limits total return. With max_pairs = 15, more than half the portfolio is in cash on an average day. Measured only on the capital in use, annual returns are 2.15% for Rolling OLS and 1.49% for Kalman. Fees, spread, and borrow take 29% and 38% of gross profit. Lowering max_pairs could put more of the capital to work, but the results would then depend more on a few lucky or unlucky trades.

Kalman trades more and wins more often, but its average loss is 1.5x its average win, compared to 1.1x for Rolling OLS, so Rolling OLS has the higher profit factor. Kalman also has lower beta to SPY, KBE, and KRE (the market and bank-sector ETFs). No alpha is statistically significant ($|t| < 0.6$), so the gap between the models could be noise. Because these results rest on a single parameter set, we next test how sensitive they are to the settings.

#### Parameter sensitivity analysis
To test whether the baseline results depend on a lucky choice of adaptation speed, we run grid searches that pair each model's main speed parameter ($a$ for the Kalman filter, init_time for Rolling OLS) with either the entry threshold $|z|$ or the time-stop threshold. With only 15 pairs, the trades already open determine which new ones can be taken, so we loosen the cap for this scan (max_pairs = 50, initial capital $\$10000000$). Each cell is scored by the $t$-statistic of daily portfolio P&L excluding interest, with a Newey-West (HAC) correction for autocorrelation and changing volatility.

Robust settings should appear as broad plateaus of similar scores, while overfitted ones should appear as isolated spikes.

<img
  src="results/parameter_scans_heatmap.png"
  alt="parameter scan heatmap"
  width="1200"
/>

Across all 572 cells, the mean $t$-statistic is 0.63. Although 81% of cells are positive, their results are correlated because they trade many of the same pairs over the same period. Only 6 cells exceed a $t$-statistic of 2, fewer than the ~14 expected by chance. Performance is weakest at the 10-day time stop and at entry thresholds of 1.25 or below, where more frequent trading raises transaction costs.

The grid shows no statistically significant plateau, so we keep the default parameters, which sit in its interior rather than at an extreme.

To recreate the data run python main.py --preset kalman_param_scan

### Pair Selection

#### Cointegration Persistence
Cointegration-based pairs trading assumes that pairs found to be cointegrated in-sample will stay cointegrated out-of-sample. Since we can only observe the test result, we check whether passing the Engle-Granger test persists. Every 21 trading days we test all liquid pairs ($>= \$10000000$ mean daily dollar volume) for Engle-Granger cointegration ($p <= 0.05$) over the past 504 days. We then check how many of the pairs that passed, and how many that failed, pass the same test over the next 504 days.

| Metric | Pass rate |
| :--- | :---: |
| **Passed / Total Liquid Pairs** | 8.89% |
| **Passed Again / Previously Passed** | 9.50% |
| **Newly Passed / Previously Failed** | 8.47% |

Passing the test says almost nothing about whether a pair will pass it again. The chance is 9.50% for pairs that passed before and 8.47% for the rest. Pairs may lose their relationship, but Engle-Granger also has low power on slowly mean-reverting spreads over 504 days, so a pair can stay cointegrated and still fail the second test. We cannot tell these cases apart here. Either way, a past pass is a poor selection rule, and pair selection should instead aim to predict whether a specific divergence will revert.

To reproduce this test run python main.py --preset cointegration_persistence

#### Pair-Selection Filters
To test whether standard pair-selection filters actually separate mean-reverting trades from trades that hit the 126-day stoploss, we run an uncapped simulation across all liquid pairs ($>= \$10000000$ daily dollar volume). For each resolved trade, we record whether it would have passed each filter at entry, whether it made money, and whether it reverted or triggered the stoploss.

**Filters tested:**
- coint: Engle-Granger cointegration ($p <= 0.05$, no FDR).
- near_size: Mean daily dollar volume of the two tickers within 3x of each other.
- hl: Mean-reversion half-life between 2 and 15 trading days, computed on a static OLS spread over the selection window.
- ret_corr / px_corr: Pearson correlation $> 0.70$ on daily log-returns or log-prices.
- hurst: Generalized Hurst exponent ($q = 1$) below 0.40, computed on the static OLS spread over the selection window so adaptive hedge ratios do not dampen the estimate. [7]
- hedge_rat_stab: Pairs in the bottom 50% of both hedge-ratio volatility ($\sigma_\beta / |\bar{\beta}|$) and normalized daily hedge-ratio movement ($\overline{|\Delta \beta|} / \overline{|\beta|}$).

**Rolling OLS** (4218 closed trades - baseline stoploss rate: 59.7%, baseline avg gross return: +1.51%):

| Metric | coint | near_size | hl | ret_corr | px_corr | hurst | hedge_rat_stab |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coverage** | 16.2% | 40.8% | 12.9% | 79.1% | 73.4% | 18.1% | 59.1% |
| **Stoploss rate (kept)** | 52.3% | 59.9% | 48.9% | 59.5% | 60.8% | 52.0% | 54.9% |
| **Stoploss delta (kept − dropped)** | -8.7% | +0.4% | -12.4% | -0.8% | +4.3% | -9.4% | -11.6% |
| **Youden's J** | +0.049 | -0.004 | +0.058 | +0.006 | -0.035 | +0.058 | +0.117 |
| **Avg gross returns (kept)** | +1.02% | +1.23% | +1.66% | +1.29% | +1.25% | +1.35% | +1.54% |

**Kalman Filter** (7061 closed trades - baseline stoploss rate: 46.5%, baseline avg gross return: +1.06%):

| Metric | coint | near_size | hl | ret_corr | px_corr | hurst | hedge_rat_stab |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coverage** | 10.6% | 41.1% | 7.5% | 76.2% | 59.6% | 14.3% | 42.9% |
| **Stoploss rate (kept)** | 46.3% | 45.9% | 42.7% | 46.8% | 48.5% | 44.2% | 47.1% |
| **Stoploss delta (kept − dropped)** | -0.2% | -1.0% | -4.0% | +1.2% | +5.0% | -2.7% | +1.1% |
| **Youden's J** | +0.001 | +0.010 | +0.011 | -0.009 | -0.049 | +0.013 | -0.011 |
| **Avg gross returns (kept)** | +1.02% | +0.78% | +0.57% | +0.71% | +0.63% | +0.52% | +1.26% |

For Rolling OLS, coint, hurst, hl, and hedge_rat_stab help separate trades that revert from trades that hit the stoploss. For the Kalman filter, no filter meaningfully reduces how often stoplosses occur.
However, **fewer stoplosses do not necessarily mean higher profits.** Most filters lower the average gross return, probably because they favor low-volatility spreads, which pay less when they revert. Only hedge_rat_stab avoids this on both models, but its gain on Rolling OLS is presumably within noise.

The filters near_size, ret_corr, and px_corr have no benefit or make results worse. Hurst, coint, and hl reduce stoplosses on Rolling OLS, but they remove over 80% of the trades. Hedge_rat_stab is the strongest candidate because it separates Rolling OLS trades well, keeps far more of them, and does not lower the average gross return.

#### Hedge-Ratio Stability Ablation
Hedge_rat_stab lowers the stoploss rate on Rolling OLS but slightly raises it on Kalman. To understand why, we test its two components separately: hedge-ratio volatility (hedge_ratio_stable_quantile) and normalized daily movement (hedge_ratio_moving_quantile). We repeat the uncapped simulation over a 2D grid of {1.0, 0.8, 0.6, 0.4, 0.2}, where lower values are stricter and 1.0 turns that component off.

<img
  src="results/hedge_rat.png"
  alt="Hedge ratio parameter scan heatmaps"
  width="700"
/>

**Rolling OLS:** When both components keep the same share of trades, hedge_ratio_stable_quantile performs better, and combining the two adds almost nothing. Most of the improvement comes from removing the 20%–40% of pairs with the least stable hedge ratios. Average return is highest at 0.6, but the differences between nearby cutoffs may be noise.

**Kalman Filter:** The two components work against each other. On its own, hedge_ratio_stable_quantile lowers stoplosses and raises gross returns at every cutoff, while hedge_ratio_moving_quantile raises stoploss rates across 0.8–0.4. Stricter values of the latter do raise the mean gross return, but this comes from a few large wins rather than consistent reversions.

We therefore turn off hedge_ratio_moving_quantile and keep only the filter on $\sigma_\beta / |\bar{\beta}|$. We set hedge_ratio_stable_quantile to 0.6 for Rolling OLS and 0.8 for Kalman, the only Kalman cutoff that improves the median return. Both settings keep most trades (77.9% and 85.2%). The Rolling OLS return heatmap is spiky, which may be a sign of overfitting, so we return to this question out-of-sample.

For data replication use: python main.py --preset hedge_ratio_test

#### Pair Ranking
When more pairs pass the filter screening than the portfolio can hold, the ranking rule decides which pairs are traded. Using the same uncapped trade dataset as in the pair-selection test, we bucket every resolved trade into quintiles based on its rank at entry.

- ssd: Ascending sum of squared deviations of normalized prices (baseline). [5] [6]
- zero_crossings: Descending count of spread zero-crossings (minimum 12/year). [1]
- expt_profit: Descending estimated historical profit (trade_count × (2σ − trade_cost)).
- hurst_exp: Ascending spread Hurst exponent (most mean-reverting first). [7]
- sigma: Ascending spread standard deviation (lowest volatility first).
- sigma_static_spread: Same as sigma, but measured on the static OLS spread, which uses one fixed hedge ratio for the whole selection window. The measure therefore does not depend on how quickly each model adapts its hedge ratio.

The tables below show the average gross return *(stoploss rate)*

**Rolling OLS** (baseline avg gross return: +1.51%, stoploss rate: 59.7%):

| Quintile | ssd | zero_crossings | expt_profit | hurst_exp | sigma | sigma_static_spread |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q1 (best)** | +1.53% *(55.7%)* | +1.63% *(51.2%)* | +1.55% *(70.2%)* | +1.36% *(52.6%)* | +1.42% *(53.4%)* | +1.56% *(49.5%)* |
| **Q2** | +1.74% *(58.9%)* | +1.68% *(56.4%)* | +2.58% *(60.3%)* | +1.40% *(58.8%)* | +1.64% *(57.9%)* | +1.30% *(61.5%)* |
| **Q3** | +1.87% *(56.3%)* | +0.71% *(63.4%)* | +2.09% *(56.1%)* | +1.03% *(63.9%)* | +2.13% *(59.7%)* | +1.44% *(67.7%)* |
| **Q4** | +1.36% *(63.5%)* | +1.71% *(58.1%)* | +1.91% *(58.4%)* | +1.96% *(63.2%)* | +1.60% *(69.3%)* | +1.57% *(74.9%)* |
| **Q5 (worst)** | +0.67% *(70.3%)* | +1.02% *(63.3%)* | +0.99% *(58.8%)* | +2.16% *(65.3%)* | -0.56% *(80.6%)* | +2.29% *(89.1%)* |

**Kalman Filter** (baseline avg gross return: +1.06%, stoploss rate: 46.5%):

| Quintile | ssd | zero_crossings | expt_profit | hurst_exp | sigma | sigma_static_spread |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q1 (best)** | +1.15% *(43.9%)* | +0.85% *(45.7%)* | +1.71% *(46.7%)* | +0.92% *(43.8%)* | +0.98% *(43.1%)* | +0.94% *(37.6%)* |
| **Q2** | +1.22% *(45.6%)* | +1.17% *(45.8%)* | +1.15% *(46.3%)* | +0.86% *(46.0%)* | +0.92% *(46.8%)* | +0.94% *(47.6%)* |
| **Q3** | +1.83% *(43.1%)* | +0.99% *(45.9%)* | +1.08% *(46.7%)* | +1.02% *(47.1%)* | +1.39% *(47.0%)* | +0.66% *(50.2%)* |
| **Q4** | +1.00% *(46.5%)* | +0.88% *(44.8%)* | +1.24% *(44.2%)* | +0.78% *(49.8%)* | +1.13% *(46.1%)* | +2.09% *(50.4%)* |
| **Q5 (worst)** | +0.03% *(54.1%)* | +0.60% *(49.0%)* | +0.70% *(45.7%)* | +2.01% *(47.0%)* | +0.93% *(51.3%)* | +0.99% *(60.2%)* |

In both models, the rankings mainly separate trades by stoploss rate, and sigma_static_spread does this best. As with the filters, a lower stoploss rate does not guarantee a higher mean gross return. On Rolling OLS, some of the highest returns appear in the quintiles with the most stoplosses, such as Q5 of hurst_exp and sigma_static_spread.

These fifth quintile groups contain the widest and most volatile spreads, which among banks often belong to institutions in distress. The ticker universe omits delisted and bankrupt stocks, so every distressed bank in this dataset survived and eventually rebounded. The backtest captures the rebounds but misses the failures, so we treat the high Q5 returns as survivorship bias rather than a tradeable edge.

To reproduce the trade data behind the filter and ranking tables run python main.py --preset filter_rolling_ols_data and python main.py --preset filter_kalman_data.


#### Combining Filters and Pair Rankings
To evaluate what happens when both the hedge ratio stability filter and a ranking method are applied, we calculate the average gross returns for each ranked pair (binned by quintiles).

**Rolling OLS** (hedge_ratio_stable_quantile = 0.6 - filtered avg gross return: +1.62%, stoploss rate: 56.3%):
| Quintile | ssd | zero_crossings | expt_profit | hurst_exp | sigma | sigma_static_spread |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q1 (best)** | +1.67% *(53.2%)* | +1.77% *(49.6%)* | +2.34% *(53.1%)* | +1.63% *(50.5%)* | +1.46% *(52.0%)* | +1.64% *(47.6%)* |
| **Q2** | +1.60% *(57.3%)* | +1.74% *(51.7%)* | +2.35% *(52.0%)* | +1.63% *(55.2%)* | +1.83% *(52.8%)* | +1.64% *(54.6%)* |
| **Q3** | +1.70% *(55.6%)* | +0.68% *(59.8%)* | +2.36% *(53.3%)* | +1.43% *(57.7%)* | +1.72% *(58.5%)* | +1.38% *(63.7%)* |
| **Q4** | +1.68% *(56.8%)* | +2.29% *(54.4%)* | +1.70% *(59.3%)* | +1.51% *(62.5%)* | +2.03% *(58.4%)* | +1.47% *(65.3%)* |
| **Q5 (worst)** | +1.41% *(59.9%)* | +0.99% *(60.6%)* | +1.02% *(57.0%)* | +2.02% *(63.1%)* | +0.71% *(71.4%)* | +2.20% *(73.8%)* |

**Kalman Filter** (hedge_ratio_stable_quantile = 0.8 - filtered avg gross return: +1.25%, stoploss rate: 45.7%):
| Quintile | ssd | zero_crossings | expt_profit | hurst_exp | sigma | sigma_static_spread |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q1 (best)** | +1.12% *(43.5%)* | +1.03% *(44.4%)* | +2.31% *(44.3%)* | +0.94% *(43.6%)* | +0.97% *(43.1%)* | +0.90% *(38.0%)* |
| **Q2** | +1.29% *(45.3%)* | +1.25% *(44.7%)* | +1.43% *(45.8%)* | +1.29% *(44.0%)* | +1.07% *(45.1%)* | +1.42% *(44.2%)* |
| **Q3** | +1.52% *(44.1%)* | +1.10% *(46.3%)* | +1.09% *(46.2%)* | +1.18% *(46.7%)* | +1.35% *(45.8%)* | +0.71% *(50.7%)* |
| **Q4** | +1.57% *(44.9%)* | +1.35% *(42.7%)* | +1.30% *(43.5%)* | +1.04% *(48.7%)* | +1.27% *(46.2%)* | +1.62% *(51.1%)* |
| **Q5 (worst)** | +0.75% *(51.0%)* | +0.65% *(48.4%)* | +0.80% *(45.4%)* | +2.05% *(47.1%)* | +1.73% *(49.7%)* | +2.27% *(54.5%)* |

Without the filter, expt_profit favors wide spreads with unstable hedge ratios. On Rolling OLS, the filter removes many of these pairs, which lowers the Q1 stoploss rate from 70.2% to 53.1% and raises the mean gross return from +1.55% to +2.34%. Every other Rolling OLS ranker also improves in Q1.

On Kalman (hedge_ratio_stable_quantile = 0.8), expt_profit Q1 also has the highest mean return of any Q1 group. Its stoploss rate falls from 46.7% to 44.3% and its mean return rises from +1.71% to +2.31%. In contrast, sigma_static_spread Q1 barely changes (+0.90% return and 38.0% stoploss vs. +0.94% and 37.6% unfiltered), even though the filter removes the 20% of eligible pairs with the least stable hedge ratios.

To test whether the gains from expt_profit still come from survivorship bias after filtering, we recalculate Q1 returns after excluding, in turn, the top 5 tickers, the two banking-stress years (2020 and 2023), and any trade where one of the stocks had fallen more than 30% from its prior peak:

| Model & Ranker (Q1) | Mean Return | Excl. Top 5 Tickers | Excl. 2020/2023 | Excl. >30% Drop |
| :--- | :---: | :---: | :---: | :---: |
| **OLS - sigma_static_spread** | +1.64% | +1.58% | +1.08% | +0.98% |
| **OLS - expt_profit** | +2.34% | +1.53% | +0.96% | +0.13% |
| **Kalman - sigma_static_spread** | +0.90% | +0.96% | +0.62% | +0.58% |
| **Kalman - expt_profit** | +2.31% | +1.01% | +1.83% | +0.89% |

Expt_profit depends heavily on these trades in both models. On Rolling OLS, it falls behind sigma_static_spread in all three tests, and removing trades with a >30% drop cuts its return to +0.13% before costs. On Kalman, it stays ahead in all three tests, but its lead shrinks sharply without the top 5 tickers or the >30% drops, and a single bank (WAL) accounts for 49.5% of the gains. We therefore attribute its high returns largely to survivorship bias.

We choose sigma_static_spread as the ranking method. Its returns change less when these trades are removed, and it has the lowest stoploss rates. We also keep the stability cutoffs from the ablation, because they remove pairs with unstable hedge ratios at almost no cost to Q1.

To reproduce these results run python main.py --preset hedge_ratio_test

### Applying the analysis
We now run the full portfolio backtest with the selected rules and default trading parameters. Engle-Granger cointegration is turned off, and both models trade only the top quintile (max_ranking_score = 0.2) of sigma_static_spread. Each model also uses its stability filter from the ablation (hedge_ratio_stable_quantile = 0.6 for Rolling OLS and 0.8 for Kalman).

#### In-sample
These settings give the following in-sample results:

<img
  src="results/insample_post_analytics.png"
  alt="In-sample test of found settings"
  width="700"
/>

| Metric | Rolling OLS | Kalman Filter |
| :--- | :---: | :---: |
| **Total Trades** | 237 | 302 |
| **Win Rate (Net)** | 65.4% | 67.2% |
| **Profit Factor (Net)** | 1.65 | 1.54 |
| **Avg Holding Period** | 84.1 days | 72.7 days |
| **Avg Gross Exposure** | 54.1% | 58.6% |
| **Strategy P&L (Excl. Interest)** | +$21,041 | +$18,999 |
| **CAGR (Excl. Interest)** | +1.90% | +1.72% |
| **Max Drawdown (Excl. Interest)** | 3.6% | 4.1% |
| **Sharpe Ratio (Incl. / Excl. Interest)** | 0.41 / 0.68 | 0.39 / 0.69 |
| **Transaction Costs** | $5,349 | $6,439 |
| **SPY Beta ($R^2$)** | 0.031 (3.6%) | 0.007 (0.3%) |

Both models improve on the baseline. P&L excluding interest rises 2.3x for Rolling OLS and 2.8x for Kalman, max drawdowns fall by more than half, and market beta is lower.

Rolling OLS still comes out ahead, but the gap is now small. Kalman wins slightly more often, yet its losses are larger: its average loss is 1.33x its average win, compared to 1.14x for Rolling OLS. This leaves Kalman with less total profit. Before interest, however, the two Sharpe ratios are almost identical, and Kalman's returns are less tied to the overall market.

Performance still depends on the market regime. From late 2013 to early 2020, both models earn little before interest (~$3200 for Rolling OLS and ~$1,600 for Kalman). Over 80% of Rolling OLS's profit, and over 90% of Kalman's, comes from 2020–2023, mostly from the 2020 and 2023 selloffs.

Three factors are theorized as likely explanations for why 2014–2019 was so much weaker than 2020 and 2023:
- US bank stocks were calm in 2014–2019, so the tightest quintile of sigma_static_spread leaves small payoffs that barely cover trading costs.
- Prices and trading volumes were lower in earlier years, so fewer banks pass the fixed $10M daily dollar-volume cutoff and more capital sits idle.
- Spreads widened sharply in 2020 and 2023, so reversions paid more. Because the dataset contains only survivors, every distressed bank also recovered, which inflates returns in those years.

Because the selection rules were chosen in-sample and the profits rely on two crisis periods, out-of-sample testing is needed to see whether the results hold in calmer markets.

For replication of these results run python main.py --preset post_analysis

#### Out-of-Sample
Testing the settings described above over the out-of-sample period (Jan 2024 to Dec 2026, 743 trading days) gives the following results:

<img
  src="results/oos_post_analytics.png"
  alt="Out-of-sample test of found settings"
  width="700"
/>

| Metric | Rolling OLS | Kalman Filter |
| :--- | :---: | :---: |
| **Total Trades** | 77 | 81 |
| **Win Rate (Net)** | 53.2% | 58.0% |
| **Profit Factor (Net)** | 1.39 | 1.10 |
| **Avg Holding Period** | 102.8 days | 95.2 days |
| **Avg Gross Exposure** | 79.7% | 78.4% |
| **Strategy P&L (Excl. Interest)** | +$3,661 | +$690 |
| **CAGR (Excl. Interest)** | +1.23% | +0.23% |
| **Max Drawdown (Excl. Interest)** | 4.5% | 5.5% |
| **Sharpe Ratio (Incl. / Excl. Interest)** | -0.42 / 0.51 | -0.84 / 0.11 |
| **Transaction Costs** | $1,789 | $1,828 |
| **SPY Beta ($R^2$)** | -0.016 (1.1%) | -0.004 (0.1%) |

Out-of-sample, Rolling OLS still makes a modest profit before interest, while Kalman barely breaks even. The difference comes from the size of the losses. Kalman wins more often, but its average loss is 1.26x its average win. For Rolling OLS, the average loss is smaller than the average win (0.82x). With a standard error of ~0.58 on each Sharpe ratio, however, the gap between 0.51 and 0.11 could easily be noise.

Both models follow a similar path: gains into late 2025, a drawdown through 2026, and a recovery toward the end of the year. Kalman's drawdown is deeper and erases most of its earlier gains.

Both models do worse than in-sample, and Kalman declines the most. Annual return on the capital in use falls from 3.54% to 1.53% for Rolling OLS and from 3.00% to 0.29% for Kalman. With only three years and 77–81 trades, this decline is within sampling noise, but overfitting of the stability filters cannot be ruled out.

With interest included, both models underperform cash. Rolling OLS returns 3.34% per year and Kalman 2.32%, compared to ~4.4% for the risk-free rate. Long positions and short collateral tie up most of the cash, and IBKR pays no interest on the first $100k of short proceeds, so the interest given up is larger than the trading profit.

No alpha is statistically significant over this 3-year window ($|t| \le 1.1$ before interest). The main problem is therefore the lack of a reliable edge. Costs make it harder to find one: fees, spread, and borrow take 33% of gross profit for Rolling OLS and 73% for Kalman, before counting the lost interest.

To replicate these results run python main.py --preset oos_post_analysis

### Conclusion
This project tested whether a Kalman filter and better pair selection can make pairs trading across 87 US banks profitable after IBKR retail costs. The short answer is **no**.

**We find no evidence that the Kalman filter outperforms Rolling OLS** at either the baseline or the final settings. It wins more often, but its losses are larger relative to its wins. With the final settings, it matches Rolling OLS in-sample on Sharpe before interest but earns less in total. It also earns less out-of-sample, but the difference is within sampling noise. The parameter scan also found no settings worth tuning toward for either model.

**Pair selection matters, but the Engle-Granger test does not help here.** Passing it says almost nothing about whether a pair will pass again, and most standard filters reduce gross returns even when they lower stoploss rates. Ranking pairs by static-spread volatility and removing unstable hedge ratios more than doubles in-sample profit and halves max drawdown. Out-of-sample, however, Rolling OLS keeps only a modest profit before interest, and Kalman barely breaks even.

**Returns still depend on market regime and are exposed to survivorship bias.** Most of the in-sample profit comes from the 2020 and 2023 selloffs, when every bank in the dataset survived to rebound. Without that bias, it is doubtful that either model would beat cash in-sample.

**The main obstacle is the lack of a reliable edge.** Neither alpha is statistically significant out-of-sample. Lost interest on tied-up cash makes the result worse: it exceeds even Rolling OLS's profit of 1.23% per year, so both models underperform cash.


### Outlook:
This project opens several promising avenues for further research. The main one is to repeat the analysis on a dataset free of survivorship bias. Testing other exit rules, such as a stoploss based on the size of the loss, could also reduce the gap between average losses and average wins. In my opinion, however, it would be more interesting to apply this analysis to more advanced statistical arbitrage methods, as simple pairs trading is already very well researched and its edge may be saturated.


## Replication
To replicate any specific experiment, install the dependencies and run main.py from the repository root with the referenced preset:

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py --preset <name>

The presets are defined in PRESETS in settings.py, and each lists only what differs from the defaults in Settings. The ticker data used for in-sample and out-of-sample is in insample_data/ and oos_data/, and each preset selects the proper folder itself.

Two optional arguments override the preset:
- --data <folder>: load the data files from another folder.
- --experiment <name>: run another experiment with the preset's settings: backtest, compare, grid_search, persistence or filter_data.

To test other settings, add an entry to PRESETS.

> *Note on data folders:* Existing files in the data folder are always reused, and only missing files are downloaded. When changing the tickers or dates in settings.py, pass a new folder with --data so fresh data are downloaded. Downloading rates requires a FRED API key in fred_api_key in settings.py.
> *Any trading day where a ticker has missing data is dropped across the universe, so verify that newly added tickers do not truncate the available history significantly.*

## References
[1] B. H. Do and R. W. Faff, "Does Simple Pairs Trading Still Work?," *Financial Analysts Journal*, vol. 66, no. 4, pp. 83–95, Jul./Aug. 2010.

[2] D. P. Palomar, *Portfolio Optimization: Theory and Application*. Cambridge, U.K.: Cambridge Univ. Press, 2025.

[3] C. Krauss, "Statistical Arbitrage Pairs Trading Strategies: Review and Outlook," *Journal of Economic Surveys*, vol. 31, no. 2, pp. 513–545, Apr. 2017.

[4] M. Clegg, "On the Persistence of Cointegration in Pairs Trading," *SSRN Working Paper No. 2491201*, Jan. 2014.

[5] E. Gatev, W. N. Goetzmann, and K. G. Rouwenhorst, "Pairs Trading: Performance of a Relative-Value Arbitrage Rule," *The Review of Financial Studies*, vol. 19, no. 3, pp. 797–827, Fall 2006.

[6] H. Rad, R. K. Y. Low, and R. Faff, "The profitability of pairs trading strategies: distance, cointegration and copula methods," *Quantitative Finance*, vol. 16, no. 10, pp. 1541–1558, Oct. 2016.

[7] J. P. Ramos-Requena, J. E. Trinidad-Segovia, and M. Á. Sánchez-Granero, "Introducing Hurst exponent in pair trading," *Physica A: Statistical Mechanics and its Applications*, vol. 488, pp. 39–45, Dec. 2017.

Known limitations not reported in text:
- Pair selection is re-run every 21 days on overlapping 504-day windows, which severely impairs BH FDR.
