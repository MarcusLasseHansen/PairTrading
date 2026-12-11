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
  504 trading days. The spread is standerdized with the spread's 504 day rolling mean and standard deviation lagged one day.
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

Limitation: It should be noted that the cointegration calculation still runs through the statsmodels python library.
            This results in it using a linear regression to construct the spread in which it decides cointegration.
            I have chosen to keep it like this, due to my suspecion that the kalman filter will make many non-cointegrated
            pairs, look cointegrated.

Results and discussion:

Sensitivity analysis

Baseline backtest:
May be recreated with python main.py

Sensitivity analysis:
May be recreated with python main.py --sweep, note this take ~2 hours on my 16 core laptop.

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
[1] Do & Faff (2010), "Does Simple Pairs Trading Still Work?", Financial Analysts Journal
[2] Palomar (2025) "Portfolio Optimization Theory and Application", Cambridge University Press

Known limitations not yet reported:
- Pair selection is re-run every 21 days on overlapping 504-day windows, this impacts BH FDR.
- The universe has a severe suvivorship bias.
