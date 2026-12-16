Introduction:
Pairs trading has become much less profitable since the early 2000s [1].
Two weaknesses of the standard approach are often blamed: Rolling OLS hedge ratios adapt slowly to changing relationships,
and cointegration pair selection admits pairs that don't hold up out of sample.
Prof. Daniel Palomar [2] proposes a Kalman filter to fix the first.
This project tests that proposal and also asks whether stricter pair selection fixes the second.
Can stricter pair selection and kalman filters make pairs trading profitable after realistic costs?

To conduct these studies we must first define a baseline cointegration pair trading methodology. I will define it as:
Every 21 days all pairs of tickers with a mean daily dollar volume of at least $10.000.000 are tested over 504 trading days:
- First an Engle-Granger cointegration test passing at a p-value of 0.05.
- Ranking all passed pairs by ascending sum of squared deviations between their normalised adjusted prices.
- The trading signal is a z-score calculated from the pair's spread calculated with a rolling OLS from the last
  504 trading days. The spread is standerdized with the spread's 504 day rolling mean and standard deviation.
- A trade is entered at |z| >= 2 where the beta and alpha for constructing the spread are frozen, and exited at a zero-crossing.
  Any position open after 126 trading days is closed.
- At most three pairs can be held at once.
The settings for this model can be found in presets/baseline.py

Cost model:
Many papers cite costs as the deciding factor of their models profitability. Thus, I focused on implementing a
realistic cost model for the backtest.
The backtest models the costs a retail account on Interactive Brokers Pro (Fixed pricing) would pay.
Commission:
- Applied to both legs at entry and exit.
- $0.005 per share, minimum $1.00 per order, capped at 1% of the order's value.
SEC fee:
- Applied to sells only: short leg at entry, long leg at exit
- 0.00206% of sale value (2.06 bp per $10k)
FINRA TAF:
- Applied ot sells only
- $0.000195 per share sold
CAT fee:
- Every fill
- $0.000003 per share
Simulated bid-ask spread:
- Half of settings.spread_bps of notional per fill, baseline 7.5 bp of notional per fill
- Both legs, at entry and exit: 15 bp of each legs notional per completed trade.
- This is assumed reasonable only due to us having a relatively low initial capital, and
  trading relatively large and very liquid banks.
Short borrow fee:
- 0.5% a year, charged daily on IBKR's collateral convetion (shares * 102% of the prior close,
  rounded up to the nearest dollar), using actual/360 per calendar day. The same rate applies to every stock on every
  date.
Interest on idle cash:
- The federal funds effective rate minus 0.5% on cash above $10k, scaled down for accounts under $100k,
  as IBKR does. Short-sale proceeds earn the rate minus 1.25%, only on collateral above $100k.
  Rates are downloaded per day, so they remain histroically accurate.
Risk free rate (for sharpe ratio):
- Uses 3-month treasury yield, rates are downloaded per day.

Noteable exclusions in the cost model:
- Market impact is assumed to be none, since we have so little inital capital ($100.000)
- Short availability is not modelled, this is expected to have significant negative impact on the profitability
  of the method in deployment.
- Fees are modelled as constant, even though they change over time. Assumed to hardly matter.
- Bid-ask spread is fixed and potentially optimistic, it's hard to find data on.
- We are using the divident-adjusted prices which may muddy how our fees are applied. In any case I believe this to
  result in higher fees in the backtest, than in the real world, so i have left it be.
- Taxes: not included

Ticker universe*:
The universe is 87 listed US banks from 2008-01-02 to 2023-12-29 as an in-sample period. Out-of-sample wil be the
same universe 2024-now. The span of banks is large from G-SIB universal banks to small regional/community banks.
The liquidity filter makes sure that all banks traded are reasonable both in liquidity and therefore the effective
universe is large and medium sized banks. All these banks are used to create pairs. Previously it has been attempted
to hand-pick economically reasonable "buckets" of banks and only create pairs intra-bucket-wise**. However, this provided
too few trades to be advantageous to doing intrabucket pairs.
Since all of the tickers are US-based banks we expect the roughly alike fundamental forces to drive their long-term performance.

*Note on survivorship biased universe:
As I have limited myself to free data, I am using yahoo finance through yfinance.
Yahoo finance delists (and deletes the history) of failed or acquired banks.
The universe is therefore heavily influenced by survivorship bias. This should be taken
into account when evaluating the results. It should be very clear that I do not believe
this method earns any money in a realistic ticker universe after factoring in the suvivorship bias.

**Note on lookahead bias in bucket creation:
The current size of the banks were used in bucket creation, since I don't want to continue with the idea I have not
bothered to fix it. Further care should be put into making sure bucket-sorting information is known at the beginning of
the trading time.


**Kalman versus rolling OLS in practice**
Methodology:
To adapt the baseline strategy to a Kalman filter we simply calculate the spread with the beta and alpha from the
filter instead of a rolling OLS. The implementation of the filter closely follows Palomar [2], we pick a hyperparameter
a = 5e-5 to match Palomar. To match the baseline we use a rolling window of 504 days to evaluate the z-score, instead of
Palomars 126 days. Furthermore, we enter at |z|=2 instead of Palomars |z|=1, and we freeze spread's alpha and beta at the
entry, which Palomar does not do.
- Picking an entry at |z| = 2 instead of |z| = 1 reduces the frequency of trades, but increases the average trade size. This
  change has been made to both be consistent with the baseline model and offset transaction costs.
- Both rolling OLS and the Kalman filter continously update alpha and beta as new prices arrive, this shifts
  the estimated spread toward zero, even if the relationship has broken down, or is simply not fully converged yet.
  Freezing alpha and beta at entry prevents the pair from closing due to a model-driven reversion. Running without
  this setting shows many closed trades due to |z| crossing 0, while still having a negative PnL. This model driven
  reversion also acted as an inbuilt time-based stop-loss, to account for removing this, we still run the 126 day
  time-based stop-loss.
See preset/kalman_baseline.py for settings

Limitation: It should be noted that the cointegration calculation still runs through the statsmodels python library.
            This results in it using a linear regression to construct the spread in which it decides cointegration.
            I have chosen to keep it like this, due to my suspecion that the kalman filter will make many non-cointegrated
            pairs look cointegrated.

Results and discussion:
- Initial in-sample baseline vs kalman
We first test the naive baseline calculations in the in-sample (2008-01-02 to 2023-12-29) universe:
*Indsæt kalman_baseline_comparison.png*
Here we see that the naive rolling ols strategy with cointegration is beaten by a signficant margin
by the kalman filter. The kalman filter strategy produce large equity spikes around 2020 and 2023
which is attributed to the high volatility from covid-19 (2020) and the American banking crisis of 2023;
the rolling OLS failes to capture these. Generally the Kalman filter has a positive alpha, and the rolling OLS a negative one, however both with a very low
t-score (t = ~0.4-1). The difference in model result might not come from the model istelf, but rather it could stem from the
different speeds of adapatability since the choice of a was not made to match the init_time of the rolling ols.
For settings: presets/kalman_comparsion.py

- Sensitivity analysis
To determine if the difference in method choice comes from the set parameters being lucky in the in-sample test, we use a gridsearch
over parameters. The parameters i theorize to mainly influence the adaptability of the spread is a for the kalman filter, and
init_time for the rolling_OLS method. Just looking at these parameters we would measure the model's ability to come out on top at
the baseline z-score and baseline stop_loss. Doing a pairwise gridsearch over these using the (non-deflated) sharpe ratio as a metric results in:
**Insert picture of settings heatmap
We expect overfitted parameters to show up as "spikes", whereas robust parameters choices show up as flat plateus.
From the heatmap it is evident that a very low z-score has a decicively negative impact on the sharpe ratio, we pick it at 2.0.
Outside of that we must accept that the results are almost too noisy to read as the amount of trades made are very low. Still i will try to draw conclusions
data best i can. A timestop at 150 seems to be a good choice in the Kalman Filter, the rolling OLS has no immidately obvious good choice.
The hyperparameter a produces a slightly positive and flat result using 3.66e-5 and 6.61e-4, after testing both the settings it is found that kalman with a=3.66e-5 breaks a bit above even consistently, however with very large drawdowns; whereas 6.61e-4 has fewer drawdowns.
It is hard to say anything about the init_time parameter for the rolling ols as it is mostly losing and noise, however 754 is mostly flat in both parameter grids.
Thus we find new baseline settings in the settings:
a = 6.61e-4, init_time = 756, time_stop = 150, z_score_entry_threshold = 2.0
Generally if we assume an actual sharpe ratio of 0 (best case for error calculation), we can roughly calculate the expected error to be sqrt(1/T) for T=10 that is an expected error of 0.32.
Therefore the heatmap is entirely statstically insignificant.

This results in the following in-sample performance:
**Insert picture from the robustness optimized parameters
Here it is evident that while rolling OLS ends up earning money, but after a bad streak of several years from 2015-2019. Moreover, it is evident that the Kalman filter strategy
is still outpacing the riskfree rate steadily, with no major drawdown events.

For recreation of the robust run see presets/kalman_robust_comparison.py

These settings are now frozen before we do an out of sample test on 2024 to 2026-12-10.

**Out of sample**
**Indsæt billede**
The OOS rolling OLS effectively breaks even, however while still taking a risk this leads to a negative sharpe ratio. The kalman filter does slightly better: The OOS sharpe ratio is -0.086 in rolling_ols and 0.313 with the Kalman filter.
It should again be noted that with \sqrt(1/T), T=3 the expected error on the sharpe ratios becomes 0.57, the results are once again not signifcantly different than zero.
Therefore, we can say that the kalman filter anecdotally seems to do better, however there is not significant evedience for it beating the standard method directly.
I therefore conclude that the kalman filter cannot on it's own make the basic cointegration pair trading method profitable after costs.
The biggest cost to running to model in the simulations is not actually the fees, however it is the simple cost of not earning interest on the traded money. If we disregard accuring interest on the OOS
sample we see a sharpe ratio of 0.393 for the rolling OLS and 0.735 for the kalman filter. Thus, even without factoring in the largest cost of trading the kalman filter does not produce a statistically significant edge over the rolling ols.

For recreation of the OOS run see presets/kalman_oos.py


**Pair selection**
The baseline pair trading strategy selects pairs to trade with the Engle-Granger test and ranks them with SSD.
Ranking pairs using ascending SSD favours pairs that earn less, but not nesecarilly pairs that revert more [3]. With the accurate cost model
spreads significantly decrease the profitability of the method. This sections seeks to answer if we can select pairs in a way that optimizes PnL, such that the pair trading strategy produces an edge.

**Persistence of cointegration**
It is by now common knowledge that cointegration is not a persistent property of spreads [4], this is not different for this ticker universe.
Measuring the fraction of pairs in the universe that pass a 504-day 0.05 p-value EG cointegration test in a 2013-2022 sample we see an 8.5% pass rate.
Measuring both if the passed and failed pairs remain cointegrated by testing their cointegration over the next 504 days results in 7.6% for passed pairs
and 8.3% for failed pairs. It is obvious from this that the conintegration stat does not predict future cointegration. It should be noted that we are using a p-value cutoff of 0.05, ~8% passing is only slightly above the 5% you expect from chance.
We can therefore not rely on it to predict if a pair will mean revert or have a structural break consistently.
For recreation of this result see presets/cointegration_persistence.py

**Can filters seperate reversions from structural breaks**
Since finding pairs that are cointegrated doesn't persist: What we would like to do is tell at the moment a trade is opened, if it will mean revert or not.

To do this we first test individually for each picked pair during a simulated backtest (not accounting for max portfolio size and so on), and see if any trade entered
would result in a mean reversion or time-based stoploss. For each trade we simulate each filter on it individually and note if it would pass or not. From here we calculate
false positives, true positives, false negatives, true negatives and derived statistics for each filter:
Kalman Filter:
11033 resolved trades, baseline break rate 27.2%
                            coint near_size      hl ret_corr px_corr   hurst hedge_rat_stab
Kept                         1024      4391    3610     8533    6986    9506           3137
Dropped                     10009      6642    7423     2500    4047    1527           7896
Coverage                     9.3%     39.8%   32.7%    77.3%   63.3%   86.2%          28.4%
Kept break rate             27.2%     27.7%   31.5%    27.8%   27.7%   26.2%          26.0%
Dropped break rate          27.2%     26.9%   25.1%    25.1%   26.4%   33.3%          27.7%
Kept - dropped break rate    0.0%      0.8%    6.4%     2.8%    1.3%   -7.1%          -1.7%
Breaks rejected (recall)    90.7%     59.5%   62.1%    20.9%   35.6%   17.0%          72.9%
False positive rate         90.7%     60.5%   69.2%    23.3%   37.1%   12.7%          71.1%
Youden's J                 -0.000    -0.010  -0.071   -0.024  -0.015  +0.043         +0.018
Note: I tweaked to correlation and hurst exponent thresholds and reran the experiment once as they passed close to all of the pairs. (corr. thrsh. 0.5 -> 0.7, hurst thrsh. 0.4 -> 0.2)

Rolling OLS:
4003 resolved trades, baseline break rate 64.9%
                            coint near_size      hl ret_corr px_corr   hurst hedge_rat_stab
Kept                          510      1626     253     3180    2700     366           1321
Dropped                      3493      2377    3750      823    1303    3637           2682
Coverage                    12.7%     40.6%    6.3%    79.4%   67.4%    9.1%          33.0%
Kept break rate             59.8%     64.3%   42.3%    64.4%   63.7%   48.9%          57.8%
Dropped break rate          65.6%     65.3%   66.4%    66.7%   67.3%   66.5%          68.4%
Kept - dropped break rate   -5.8%     -1.1%  -24.1%    -2.3%   -3.6%  -17.6%         -10.5%
Breaks rejected (recall)    88.3%     59.8%   95.9%    21.1%   33.8%   93.1%          70.6%
False positive rate         85.4%     58.6%   89.6%    19.5%   30.3%   86.7%          60.4%
Youden's J                 +0.029    +0.011  +0.063   +0.016  +0.034  +0.064         +0.102
Note: For rolling OLS the hurst expoenent threshold of 20 gave a coverage of near 0, so i upped it again 0.2->0.4 This means that the hurst values are not comparable in an intermodel way.

The kalman filter has no filter that seperates reversions from breaks, however the baseline kalman generally
picks pair trades that revert more often. This does not mean that the Kalman filter is more profitable, as it usually
picks smaller mean reversions. For the kalman filter the half-life filtered trades break more often than the baseline. This
might be because the half-life is evaluated on the kalman spread itself.

The rolling OLS method sees half-life and hurst as potentially good filters. The Youden's J value stays so low because both filters keep very few trades.
Both the rolling OLS half-life and hurst exponent measure how fast the spread reverts, it is possible that these pick somewhat the same trades.

The hedge-ratio stability filter keeps roughtly a quarter of pairs by construction. It shows a slight positive J for both models, which fits the idea that
drifting hedge ratios are a result of structural breaks. It should be noted that the effect is small, and it is possibly noise.

The cointegration filter is close to useless which is surprising considering the amount of litterature describing the method. Almost
all the pairs that pass the filter are false positives, so it says almost nothing about whether a trade will revert.

Combining the two best performing filters for each of the methods results in
                                Kalman  Rolling OLS
                            stab+hurst*    hl_hurst**
Kept                              2670          173
Dropped                           8363         3830
Coverage                         24.2%         4.3%
Kept break rate                  24.6%        38.7%
Dropped break rate               28.0%        66.1%
Kept - dropped break rate        -3.4%       -27.4%
Breaks rejected (recall)         78.1%        97.4%
False positive rate              74.9%        92.5%
Youden's J                      +0.032       +0.050
*Stability filter + hurst exponenet filter with threshold at 0.2
** Halflife filter + hurst exponenet filter with threshold at 0.4

Combining the two best filters for each method does not improve on the best individual filter. For rolling OLS, half-life and Hurst
select the same trades in 71% of cases, however discarding the 29% different trades drops the kept break rate to 34.5%. For the Kalman
filter the combination has a slightly improved kept break rate compared to the baseline. Counterintuitively an analysis of the rolling OLS filtered trades show that, the filtered rolling OLS trades does not earn more than the unfiltered ones. This is due to calmer spreads paying less as their divergence is smaller.

In conclusion no filter reliably seperates reversions from structural breaks in the spread. However the half-life and hurst pickout a subset
of spreads that break less in the rolling ols model.

**Pair ranking methods**
Tracking the gross return of each possible trade under the assumption of no cost, we can compare how each model would rank the pairs and the
returns.
Kalman Filter                      rank_ssd rank_zero_crossings rank_expt_profit rank_hurst_exp
Trades Q1 (highest ranked)             2317                2562             1787           2607
Trades Q2                              2267                2437             2213           2441
Trades Q3                              2252                2190             2254           2211
Trades Q4                              2183                2069             2345           2043
Trades Q5 (lowest ranked)              2014                1775             2327           1731
Average return Q1 (highest ranked)   +0.32%              +0.32%           -0.79%         +0.43%
Average return Q2                    +0.62%              +0.29%           +0.89%         +0.35%
Average return Q3                    +0.38%              +0.38%           +0.43%         +0.12%
Average return Q4                    +0.76%              +0.76%           +0.94%         +0.91%
Average return Q5 (lowest ranked)    +0.20%              +0.62%           +0.52%         +0.55%
Median return Q1 (highest ranked)    +2.28%              +2.25%           +2.96%         +2.29%
Median return Q2                     +2.51%              +2.34%           +2.69%         +2.36%
Median return Q3                     +2.57%              +2.62%           +2.51%         +2.58%
Median return Q4                     +2.58%              +2.84%           +2.40%         +2.87%
Median return Q5 (lowest ranked)     +2.77%              +2.89%           +2.29%         +2.91%
Stoploss rate Q1 (highest ranked)     27.8%               23.5%            30.6%          23.4%
Stoploss rate Q2                      27.5%               25.3%            26.0%          24.3%
Stoploss rate Q3                      26.6%               27.5%            26.7%          28.3%
Stoploss rate Q4                      27.0%               29.0%            25.1%          29.7%
Stoploss rate Q5 (lowest ranked)      27.1%               32.6%            27.8%          32.8%

In the Kalman filter it is evident that the ssd ranking effectively does nothing meaningful as the average returns and stoploss rate stay
relatively consistent even if noisy.
The median return for all the rankings generally match the volatility of the quintile, as the median sorts away the big losses from the large risks.
The zero crossings ranking and hurst exponent effectively ranks the least volatile spreads highest whereas the expected profit ranking does the opposite;
This is evident in both the medians and stoploss rates of the methods. The kalman filter produces very fat tailed return distribution where the mean
is far below the median, this suggests that structural breaks hurt this model a lot.

rolling OLS                        rank_ssd rank_zero_crossings rank_expt_profit rank_hurst_exp
Trades Q1 (highest ranked)              995                 532              340           1250
Trades Q2                               851                 455              510            929
Trades Q3                               821                 381              614            754
Trades Q4                               717                 376              744            606
Trades Q5 (lowest ranked)               619                 313             1224            464
Average return Q1 (highest ranked)   +0.78%              +1.14%           +4.14%         +1.41%
Average return Q2                    +1.56%              +1.61%           +2.64%         +1.35%
Average return Q3                    +1.64%              +1.00%           +1.05%         +0.93%
Average return Q4                    +2.08%              +1.18%           +1.56%         +1.99%
Average return Q5 (lowest ranked)    +2.08%              +1.86%           +1.03%         +2.84%
Median return Q1 (highest ranked)    +1.94%              +3.47%           +2.13%         +3.02%
Median return Q2                     +2.34%              +3.71%           +2.44%         +2.12%
Median return Q3                     +2.61%              +2.25%           +2.33%         +1.20%
Median return Q4                     +3.28%              +2.02%           +2.95%         +2.51%
Median return Q5 (lowest ranked)     +1.54%              +2.78%           +2.82%         +1.58%
Stoploss rate Q1 (highest ranked)     61.5%               49.6%            81.8%          55.4%
Stoploss rate Q2                      63.1%               55.4%            71.4%          64.6%
Stoploss rate Q3                      64.1%               60.1%            66.8%          67.2%
Stoploss rate Q4                      67.9%               63.3%            63.8%          71.8%
Stoploss rate Q5 (lowest ranked)      70.4%               62.6%            56.2%          78.2%

For the rolling OLS the behavior is quite different than the Kalman filter. Generally the stoploss rate rises along the average returns,
this could indicate that the rolling OLS spread reverts slowly, so many trades hit the timestop in the middle of a reversion. For this model the
stop-loss measure is thus a poor measurement of losing trades, as a stoploss only loses 2.3% on average while a reversion earns 8.6%, while the kalman filter loses 7.9% per break. This i suspect (not tested) to be due to the different adaptability speeds of the filters.
Average returns increase as voltility increases, the rankings sort the pairs by spread volatility in the same way as for the kalman filter.
The expected profit ranking has a very high Q1 average return, however this comes from a small number of large winners.
It is in this section where the suvivorship bias of the universe is extremely visible, as the expected profit Q1 ranking is a bet that stressed banks will recover. Since we only include banks that have not failed, the banks recovering is biased severely upwards. The expected profit top quantile is dependent on these types of trades to turn a profit.

The expected profit Q1 is backtested with the realistic costs to emphasize the crisis recovery bet:

To rerun these calculations see presets/filter_rolling_ols_data.py and presets/filter_kalman_data.py
                            and presets/filter_rolling_ols_data.py and presets/filter_rolling_ols_data.py

Conclusion:
Cointegration does not persist nor does it work as a predictive measure of trade reversion. The rankings implemented act mostly as selectors based on spread volatility, not on pair trade quality. Whether the volitility ranking helps depends heavily on the model, the Kalman filter with the low hyperparameter suffers too large losses on breaks, whereas the slowly adaptible rolling OLS takes better advantage of the volaltility.


Outlook:
This project opens several aveneus of further research. A natural one is expanding
into more advanced statistical arbitrage methods like basket- and index arbitrage.
A somewhat (cite clegg and krauss) novel approach is attempting to find non-cointegrated approaches to statsitical
arbitrage, as several studies (needs citations) have indicated doubt in the cointegration paradigm.
Finally one might find greater success trading with a simple model like this in different markets, such as
the intraday market or commodities.

Replication:
To replicate any specific calculations, copy contents of the file referenced in the section, it will be in presets/.
Put the contents of the file in settings.py and run main.py.

Note on .data/:
The data is attempted to be read from the expected file names if the folder exists.
When chaning the universe in settings delete the folder and the data will be downloaded.
If you do not delete the folder the program will continue to run stale data.
Any days where any ticker is missing data is deleted. Therefore, you should double check that
any new tickers have not been included, as they essentially wipes out the history of the ticker universe
until the new ticker(s) price history starts.

References
[1] B. H. Do and R. W. Faff, "Does Simple Pairs Trading Still Work?," Financial Analysts Journal, vol. 66, no. 4, pp. 83–95, Jul./Aug. 2010.
[2] D. P. Palomar, Portfolio Optimization: Theory and Application. Cambridge, U.K.: Cambridge Univ. Press, 2025.
[3] C. Krauss, "Statistical Arbitrage Pairs Trading Strategies: Review and Outlook," Journal of Economic Surveys, vol. 31, no. 2, pp. 513–545, Apr. 2017.
[4] M. Clegg, "On the Persistence of Cointegration in Pairs Trading," SSRN Working Paper No. 2491201, Jan. 2014.

Known limitations not yet reported:
- Pair selection is re-run every 21 days on overlapping 504-day windows, this impacts BH FDR severely.
