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

**Kalman versus rolling OLS in practice**
Strategy and math:
To adapt the baseline strategy to a Kalman filter we simply calculate the spread with the beta and alpha from the
filter instead of a rolling OLS. The implementation follows Palomar [2]

Methodology:

Results and discussion:
Ablation results:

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


Known limitations:
- Pair selection is re-run every 21 days on overlapping 504-day windows, this impacts BH FDR.
- The cointegration tests a different spread than the traded spread for kalman calculations.
- The universe has a severe suvivorship bias.*

*Note on survivorship biased universe:
As I have limited myself to free data, I am using yahoo finance through yfinance.
Yahoo finance delists (and deletes the history) of failed or acquired banks.
The universe is therefore heavily influenced by survivorship bias. This should be taken
into account when evaluating the results. It should be very clear that I do not believe
this method earns any money in a realistic ticker universe after factoring in the suvivorship bias.
