#Note: all "time" things are in trading days as data is expected to be daily
from dataclasses import dataclass, field, replace

BANKS = ["JPM", "BAC", "C", "WFC", "BNY", "STT", "USB", "PNC", "TFC", "FITB", "KEY", "MTB", "RF", "HBAN", "CFR", "BOKF", "IBOC", "HWC", "TRMK", "ZION", "WAL", "EWBC", "UMBF", "CBSH", "WTFC", "ONB", "FHN", "PNFP", "OZK", "FNB", "FULT", "UBSI", "SSB", "SFNC", "RNST", "ABCB", "AUB", "TOWN", "SBCF", "FBNC", "WSFS", "INDB", "CBU", "NBTB", "EGBN", "NWBI", "FRME", "BUSE", "EFSC", "WSBC", "FCF", "COLB", "BANR", "CVBF", "GBCI", "FFIN", "BANF", "SBSI", "PRK", "PEBO", "GABC", "IBCP", "MBWM", "LCNB", "CIVB", "FMNB", "SBFG", "UBCP", "STBA", "UVSP", "ACNB", "NWFL", "SHBI", "ORRF", "FISI", "TMP", "BHB", "UNB", "QCRH", "ATLO", "CHCO", "NKSH", "FCBC", "WABC", "BMRC", "PFBC", "BSRR"]

@dataclass
class Settings:
    # What to run: "compare", "backtest", "grid_search", "persistence", "hedge_ratio_test", or "filter_data"
    experiment: str = "backtest"
    name: str = "baseline"  # set from the preset, names the output folder
    data_dir: str = "insample_data"
    num_threads: int = -1  # CPU threads for cointegration tests, -1 = all

    #############################
    #------Signal Generation----#
    #############################
    method: str = "rolling_OLS" # "Kalman" or "rolling_OLS"
    init_time: int = 504 #How long the rolling_OLS look-back window runs, for kalman it is the how long the filter is allowed to "warm up" before it starts outputting z-scores
    train_time: int = 504 #look-back window in rows for the rolling window used in z-score standardization in rolling_OLS
    kalman_z_score_method: str = "spread" # innovation or spread (spread is palomar, innovation decides based on innovation error compared to signal)
    kalman_a: float = 5e-5 # Kalman hyperparameter, 5e-5 used by palomar
    freeze_at_trade: bool = True # Should we freeze the spread we're tracking at the trade? I.e. freeze beta, alpha and so on?

    #############################
    #---pairfinding selection---#
    #############################
    retest_time: int = 21 #How often we attempt to find pairs to trade
    pair_find_period: int = 504 #The size of the rolling window in which we attempt to find pairs to trade # Litterature suggests cointegration has power at this lengthscale
    start_time: int = 960+504 # The longest we will do robustness scan over + train_time
    io_filter: bool = False # Enables or disables checking the integration order of tickers (coint is built upon tested tickers being assumed I(1)),
    near_size_filter: bool = False # Filters out pairs that have a severely different size (in theory tickers of same size should somewhat have the same liquidity properties)
    near_size_filter_max_diff: int = 3 # ticker A vol*price can maximally be k times the vol*price of ticker B
    min_vol_price: float = 10_000_000 #for banks #If a ticker trades a lower daily average volume*price than this: we don't use it
    hl_filter: bool = False #Enable half-life filter for choosing pairs
    min_half_life: int = 2 #days
    max_half_life: int = 15 #days
    ret_corr: bool = False #Should we filter on the (pearson) correlation of the returns of prices
    px_corr: bool = False #Should we filter on the (pearson) correlation of the log prices directly (Pre‑selection in cointegration‑based pairs trading Marianna Brunetti1 · Roberta De Luca2)
    min_corr: float = 0.7
    coint: bool = True #Only use pairs that are cointegrated?
    coint_method: str = "eg" # "eg" : Engle-Granger cointegration test -  "johan" : Johansen cointegration test
    #It should be noted that Johansen is much less strict than eg as it might find a cointegration vector that isn't the vector the pair trades
    fdr_method: str = "OFF" #False discovery control on the cointegration tests. Possible settings: "OFF", "BH", or "BY"
    eg_coint_alpha: float = 0.05 #Cointegration p-value cutoff for "eg" (raw when FDR=OFF, else just the target)
    johan_coint_alpha: int = 1 # 0: equivalent to eg: 0.10 - 1: equiv to 0.05 - 2: equiv to 0.01 --- note that johansen is less strict than EG
    hurst_filter: bool = False #Should we use a hurst exponent to estimate if a time series is mean reverting (note: very finicky)
    hurst_max_lag: int = 30 # Later set to pair_find_period/4 in __post_init__
    hurst_limit: float = 0.40
    hedge_ratio_stability_filter: bool = False #Should the estimated hedge ratio be stable?
    hedge_ratio_stable_quantile: float = 0.50 #only keep the k (0.75=75% of the list) best pairs sorting by volitility of the hedge ratio
    hedge_ratio_moving_quantile: float = 0.50 #only keep the k best pair sorting by the least movement of the hedge ratio

    #These ideas were mostly inspired by papers, the proper citations for the ideas are given below.
    #These two below are hit very hard in volitile market regiemes
    #"min_spread_movement" - Often does bad, it basically prefers the pairs that earn us the least (out of those that are mean reverting)- Pairs Trading: Performance of a Relative Value Arbitrage Rule gatev et al.
    #Do and Faff: "zero_crossings" - same as above. - Does Simple Pairs Trading Still Work? Binh Do & Robert Faff
    #As my opinion on cointegration is that it does provide an explanation for the profit of pair trading, i have not tested the p-value ranking below that much. It is also prone to spurious cointegrated pairs
    #Figuerola-Ferretti et al.: "pvalue"
    #"expt_profit" - Calculating the expected profit has so far shown emperically (in my testing) to provide the best resiliance to volitile regimes, and it provides decent rankings in low-variance regiemes
    #Ramos-Requena et al. (2017): "hurst_exp" - I think this ends up doing the same as min_spread_movement and zero_crossings, however it is too sensitive and chaotic to tell
    #Rad, Low & Faff (2016): "ssd"
    #"sigma" - variance
    pair_ranking: str = "ssd"
    max_ranking_score: float = 1.0 # 1.0 only uses the ranking to break ties, 0.2 picks the highest ranked quintiles
    sigma_ranking_asc: bool = False
    sigma_handle_frozen_spread: bool = False # If this and frozen spreads are enabled it evalutes sigma on a static OLS instead of the adaptive model spread
    zero_crossings_min: int = 24 #how many spread zero crossings in a re period before we trade the pair
    max_find_pairs: int = 999999 # The best k pairs from the ranked pair search are sent to the trading loop, found out this is basically useless unless we find a really good ranking.

    #############################
    #-----trading parameters----#
    #############################
    max_pairs: int = 15 #How many pairs we can trade at a time
    z_score_threshold: float = 2.0 #z-score threshold before we attempt trading
    z_score_exit: float = 0.0 #at what z-score do we exit a pair
    maximum_z_score: float = float("inf") #if z-score is above this we should not enter a trade -> assumed structural break in pair
    min_max_hedgeratio: tuple = (1/4,4) # The maximum hedgeratio used for creating a pair trade, the hedge ratio is used from the kalman filter
    disaster_stoploss: bool = False #enables disaster stoploss
    max_disaster: float = 0.2 # how much of our capital used for the pair trade we can lose before stopping the trade (0.5=50%).
    abs_time_stoploss: bool = True #enables setting below
    abs_time_max_days: int = 126 # number of days we maximally hold a pair before giving up
    halflife_time_stoploss: bool = False # enables setting below
    max_halflife_time: int = 6 # stop after k times the estimated half-life of the pair
    divergence_stop_loss: bool = False #enable setting below
    divergence_sigma: float = 4 #How many sigmas above entry sigma is a pair allowed to go before being stopped
    rebalance_drift: bool = False # Should we rebalance our shares
    rebalance_tolerance: float = 0.15 # Drift tolerance in how the amount of shares we have/vs how many we want according to the hedge ratio

    #############################
    #-----money and costs-------#
    #############################
    initial_capital: float = 100000
    gross_leverage: float = 1.0
    buy_delay: bool = True #True/False - means that we execute our trade at the next days open instead of the signal day's closing price
    accrue_interest: bool = True #True/False
    pay_fees: bool = True #True/False
    pay_loan_interest: bool = True #True/False
    spread_bps: float = 15 # spread in bps total (spread_bps/2 is per leg per trade) - 10 becomes 20 bps in spread for each pair in total (exit+entry=10+10)
    pay_spread: bool = True #True/False

    #############################
    #-----data parameters-------#
    #############################
    fred_api_key: str = "XXX" # api key for stlouisfed.org
    start_date: str = "2008-01-01"
    end_date: str = "2024-01-01"
    benchmark_tickers: list = field(default_factory=lambda: ["SPY", "KBE", "KRE"])
    tickers: dict = field(default_factory=lambda: {"banks": list(BANKS)})

    def __post_init__(self):
        self.hurst_max_lag = int(self.pair_find_period/4)
        self.zero_crossings_min = int((self.pair_find_period/252)*12)
        if self.method not in ("rolling_OLS", "Kalman"):
            raise ValueError(f"method must be 'rolling_OLS' or 'Kalman', got {self.method!r}")
        if self.start_time < self.init_time + max(self.pair_find_period, self.train_time):
            raise ValueError("start_time must be at least init_time + pair_find_period")
        if self.pair_ranking == "pvalue" and not self.coint:
            raise ValueError("pair_ranking 'pvalue' needs coint=True")


# Each preset lists only what differs from the defaults above.
POST_ANALYSIS = dict(experiment="compare", coint=False,
                     hedge_ratio_stability_filter=True, pair_ranking="sigma",
                     sigma_ranking_asc=True, sigma_handle_frozen_spread=False,
                     hedge_ratio_moving_quantile=1.0, hedge_ratio_stable_quantile=0.6,
                     max_ranking_score=0.2)
OOS = dict(data_dir="oos_data", start_time=504 + 504,
           start_date="2019-12-29", end_date="2026-12-19")

PRESETS = {
    "baseline": {},
    "kalman_baseline": dict(method="Kalman"),
    "kalman_comparison": dict(experiment="compare"),
    "kalman_param_scan": dict(experiment="grid_search", max_pairs=50, initial_capital=10_000_000, accrue_interest=False),
    "cointegration_persistence": dict(experiment="persistence"),
    "filter_rolling_ols_data": dict(experiment="filter_data", sigma_ranking_asc=True),
    "filter_kalman_data": dict(experiment="filter_data", method="Kalman", sigma_ranking_asc=True),
    "hedge_ratio_test": dict(experiment="hedge_ratio_test", coint=False, hedge_ratio_stability_filter=True, sigma_ranking_asc=True),
    "post_analysis": POST_ANALYSIS,
    "oos_post_analysis": {**POST_ANALYSIS, **OOS},
}


def make_settings(preset="baseline", **overrides):
    return replace(Settings(), **{"name": preset, **PRESETS[preset], **overrides})
