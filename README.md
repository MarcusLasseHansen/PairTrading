# This project is still under construction and is actively getting worked on!



# Pairs Trading US Banks: Kalman Filter vs. Rolling OLS

This project seeks to answer if a Kalman filter hedge ratio model, or better pair selection than cointegration, can make equity pairs trading profitable after realistic retail costs. This project tests both on 87 US-listed banks, in-sample (2008–2023) and out-of-sample (2024–2026).

**Result:** The literature baseline loses money with both models, no choice of parameters give a statistically significant edge. Replacing cointegration with half-life and Hurst filters gave the best in-sample result (Sharpe 0.60), but it was not statistically significant and did not hold up out-of-sample.

> *A fulle writeup is available at [REPORT.md](REPORT.md), including the cost model, results discussion, parameter scans, and the pair filter and ranking analysis.*

<img
  src="https://github.com/MarcusLasseHansen/PairTrading/blob/main/results/filter_bet_comparison.png"
  alt="in-sample sigma descending + mean reversion filter"
  width="700"
/>

## Method

- **Selection:** every 21 trading days, test all pairs with at least $10M mean daily dollar volume over a 504-day window. The baseline requires Engle-Granger cointegration (p ≤ 0.05) and ranks pairs by sum of squared deviations (SSD).
- **Signal:** z-score of the log-price spread, with the hedge ratio from a 504-day rolling OLS or a Kalman filter [1].
- **Trading:** enter at \|z\| > 2 and exit at z = 0 or after 126 trading days. The hedge ratio is frozen at entry, fills are at the next open, and at most 3 pairs are held.
- **Costs:** Interactive Brokers commissions, regulatory fees, a 15 bps bid-ask spread, 0.5% annual short borrow, and interest on idle cash at historical rates.

## In-sample results

| Selection | Model | Trades | Win rate | Profit factor | CAGR* | Max drawdown | Sharpe* |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cointegration, SSD (baseline) | OLS | 67 | 56.7% | 0.86 | -0.92% | 19.0% | -0.09 |
| | Kalman | 88 | 62.5% | 0.76 | -2.13% | 23.4% | -0.26 |
| Half-life + Hurst, widest spreads (best in-sample) | OLS | 62 | 74.2% | 2.48 | 4.18% | 12.5% | 0.60 |
| | Kalman | 104 | 80.8% | 1.26 | 1.14% | 28.8% | 0.17 |
| Most zero crossings (least non-mean reverting pairs) | OLS | 76 | 61.8% | 1.25 | 1.11% | 20.6% | 0.17 |
| | Kalman | 104 | 66.3% | 1.00 | 0.06% | 21.0% | 0.05 |

\*Excluding interest on cash. Trading starts in late 2013, after the warm-up period.

- **Cointegration does not persist.** Only 7.83% of cointegrated pairs were still cointegrated over the next 504 days, against 8.07% of other pairs becoming cointegrated.
- **Parameter tuning does not help.** Only 4 of 572 grid-search cells exceed t = 2, which does not survive a multiple-testing correction.
- **The best result is not significant.** The rolling OLS method with the novel pair selection filters has an alpha against SPY of t = 1.82, this is even before accounting for the number of configurations tried.

**Out-of-sample**, only the zero-crossings ranking with rolling OLS made money including interest. Its alpha was insignificant (t ≈ 0.4, including interest) as expected. Thus the methods do not beat the market both in- and out-of-sample excluding lucky runs.

## Limitations

Free yfinance data excludes failed and acquired banks, so results are an upper bound (survivorship bias bias). Shorts are assumed to be always available at a flat rate, and market impact is ignored.

## Reproduce

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

`python main --preset *preset*`
Presets are defined in `PRESETS` in [settings.py](settings.py), each defining what differs from the baseline methodology in `Settings`. Without `--preset`, `baseline` is run.

To reproduce any calculation within the report the instructions are given within the section for the report.

Output files are written to the current directory and overwritten by the next run that uses the same name. Plots open in a window and are not saved, they must be saved manually if that is wanted.

> *See [REPORT.md](REPORT.md#replication) for running with other data or settings.*

## References

1. D. P. Palomar, *Portfolio Optimization: Theory and Application*, Cambridge Univ. Press, 2025.
2. B. H. Do and R. W. Faff, "Does Simple Pairs Trading Still Work?", *Financial Analysts Journal*, 2010.
3. E. Gatev, W. N. Goetzmann and K. G. Rouwenhorst, "Pairs Trading", *Review of Financial Studies*, 2006.
4. J. P. Ramos-Requena et al., "Introducing Hurst exponent in pair trading", *Physica A*, 2017.
