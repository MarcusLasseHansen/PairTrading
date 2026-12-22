#Note all "time" things are in trading days as data is expected to be daily

class Settings:
    # possible types of calculations
    # "kalman_comparison", "kalman_parameter_gridsearch", "backtest", "cointegration_persistence", and "filter_prediction_data_gen"
    calculation_type = "kalman_comparison"
    num_threads = -1 # number of cpu threads to use for cointegration calculations, -1 for all of them
    #############################
    #------z_score parameters---#
    #############################
    init_time =  504 #How long the rolling_OLS look-back window runs, for kalman it is the how long the filter is allowed to "warm up" before it starts outputting z-scores
    _train_time = 504
    @property
    def train_time(self):
        #look-back window in rows for the rolling window used in z-score standardization in rolling_OLS
        return self.init_time if self._train_time is None else self._train_time
    @train_time.setter
    def train_time(self, value):
        self._train_time = value
    method = "rolling_OLS" # "Kalman" or "rolling_OLS"
    kalman_z_score_method = "spread" # innovation or spread (spread is palomar, innovation decides based on innovation error compared to signal)
    kalman_a = 5e-5 # Kalman hyperparameter, 5e-5 used by palomar
    freeze_at_trade = True # Should we freeze the spread we're tracking at the trade? I.e. freeze beta, alpha and so on?
    #############################
    #--pairfinding parameters---#
    #############################
    retest_time = 21 #How often we attempt to find pairs to trade
    _pair_find_period = 504 # Litterature suggests cointegration has power at this lengthscale
    @property
    def pair_find_period(self):
        #The size of the rolling window in which we attempt to find pairs to trade
        return self.init_time if self._pair_find_period is None else self._pair_find_period

    @pair_find_period.setter
    def pair_find_period(self, value):
        self._pair_find_period = value
    _start_time = None # The longest we will do robustness scan over + pair_find time
    @property
    def start_time(self):
        #The size of the rolling window in which we attempt to find pairs to trade
        return self.init_time+self.pair_find_period if self._start_time is None else self._start_time

    @start_time.setter
    def start_time(self, value):
        self._start_time = value
    max_pairs = 3 #How many pairs we can trade at a time
    z_score_threshold = 2.0 #z-score threshold before we attempt trading
    z_score_exit = 0.0 #at what z-score do we exit a pair
    maximum_z_score = float("inf") #if z-score is above this we should not enter a trade -> assumed structural break in pair
    io_filter = False # Enables or disables checking the integration order of tickers (coint is built upon tested tickers being assumed I(1)),
    near_size_filter = False # Filters out pairs that have a severely different size (in theory tickers of same size should somewhat have the same liquidity properties)
    near_size_filter_max_diff = 3 # ticker A vol*price can maximally be k times the vol*price of ticker B
    min_vol_price = 10_000_000 #for banks #If a ticker trades a lower daily average volume*price than this: we don't use it
    hl_filter = False #Enable half-life filter for choosing pairs
    min_half_life = 2 #days
    max_half_life = 15 #days
    ret_corr = False #Should we filter on the (pearson) correlation of the returns of prices
    px_corr = False #Should we filter on the (pearson) correlation of the log prices directly (Pre‑selection in cointegration‑based pairs trading Marianna Brunetti1 · Roberta De Luca2)
    min_corr = 0.7
    coint = False #Only use pairs that are cointegrated?
    coint_method = "eg" # "eg" : Engle-Granger cointegration test -  "johan" : Johansen cointegration test
    #It should be noted that Johansen is much less strict than eg as it might find a cointegration vector that isn't the vector the pair trades
    fdr_method = "OFF" #False discovery control on the cointegration tests. Possible settings: "OFF", "BH", or "BY"
    eg_coint_alpha = 0.05 #Cointegration p-value cutoff for "eg" (raw when FDR=OFF, else just the target)
    johan_coint_alpha = 1 # 0: equivalent to eg: 0.10 - 1: equiv to 0.05 - 2: equiv to 0.01 --- note that johansen is less strict than EG
    hurst_filter = False #Should we use a hurst exponent to estimate if a time series is mean reverting (note: very finicky)
    _hurst_max_lag = None
    @property
    def hurst_max_lag(self):
        return int(self.pair_find_period/4) if self._hurst_max_lag is None else self._hurst_max_lag

    @hurst_max_lag.setter
    def hurst_max_lag(self, value):
        self._hurst_max_lag = value
    hurst_limit = 0.40
    hedge_ratio_stability_filter = False #Should the estimated hedge ratio be stable?
    hedge_ratio_stable_quantile = 0.50 #only keep the k (0.75=75% of the list) best pairs sorting by volitility of the hedge ratio
    hedge_ratio_moving_quantile = 0.50 #only keep the k best pair sorting by the least movement of the hedge ratio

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
    pair_ranking = "zero_crossings"
    sigma_ranking_asc = False
    _zero_crossings_min = None
    @property
    def zero_crossings_min(self):
        #12 per year - how many spread zero crossings in a re period before we trade the pair
        return (self.pair_find_period/252)*12 if self._zero_crossings_min is None else self._zero_crossings_min

    @zero_crossings_min.setter
    def zero_crossings_min(self, value):
        self._zero_crossings_min = value

    max_find_pairs = 999999 # The best k pairs from the ranked pair search are sent to the trading loop, found out this is basically useless unless we find a really good ranking.

    #############################
    #-----backtest parameters---#
    #############################
    initial_capital = 100000
    gross_leverage = 1.0
    min_max_hedgeratio = (1/4,4) # The maximum hedgeratio used for creating a pair trade, the hedge ratio is used from the kalman filter
    disaster_stoploss = False #enables disaster stoploss
    max_disaster = 0.2 # how much of our capital used for the pair trade we can lose before stopping the trade (0.5=50%).
    abs_time_stoploss = True #enables setting below
    abs_time_max_days = 126 # number of days we maximally hold a pair before giving up
    # Note the below setting uses halflives, however it does not check their reasonablitity. This setting should probably only be used with the halflife filter
    halflife_time_stoploss = False # enables setting below
    max_halflife_time = 6 # stop after k times the estimated half-life of the pair
    divergence_stop_loss = False #enable setting below
    divergence_sigma = 4 #How many sigmas above entry sigma is a pair allowed to go before being stopped
    buy_delay = True #True/False - means that we execute our trade at the next days open instead of the signal day's closing price
    accrue_interest = True #True/False
    pay_fees = True #True/False
    pay_loan_interest = True #True/False
    spread_bps = 15 # spread in bps total (spread_bps/2 is per leg per trade) - 10 becomes 20 bps in spread for each pair in total (exit+entry=10+10)
    pay_spread = True #True/False
    rebalance_drift = False # Should we rebalance our shares
    rebalance_tolerance = 0.15 # Drift tolerance in how the amount of shares we have/vs how many we want according to the hedge ratio

    #############################
    #-----data parameters-------#
    #############################
    fred_api_key = "XXX" # api key for stlouisfed.org
    start_date = "2019-12-29" # 2024/01/01 - start time in trading days
    end_date = "2026-12-19"
    benchmark_tickers = ["SPY", "KBE", "KRE"] #For alpha/beta

    __tickers = {
        # G-SIB
        "gsib_universal": ["JPM", "BAC", "C", "WFC"],
        "gsib_custody_banks": ["BNY", "STT"],
        # SIFI
        "big_regionals": ["USB", "PNC", "TFC", "FITB", "KEY", "MTB", "RF", "HBAN"],
        # Weird buisness models
        "thrift_snls": ["WAFD", "CFFN", "TRST", "PROV", "WNEB"], #savings and loan association
        "ny_nj_cre": ["FLG", "VLY", "DCOM", "OCFC", "BCBP", "CNOB"], #primary exposure to NY/NJ apartment-property market

        #-- Below here is mostly not solvent enough, will relook at later
        # above $10B
        "above_10b_texas_gulf_energy": ["CFR", "BOKF", "IBOC", "HWC", "TRMK"],
        "above_10b_west_asset_sensitive": ["ZION", "WAL", "EWBC"],
        "above_10b_midwest": ["UMBF", "CBSH", "WTFC", "ONB"],
        "above_10b_southeast_growth": ["FHN", "PNFP", "OZK"],
        "above_10b_mid_atlantic": ["FNB", "FULT", "UBSI"],
        # crossed $10B
        "cross_10b_southeast": ["SSB", "SFNC", "RNST", "ABCB", "AUB", "TOWN", "SBCF", "FBNC"],
        "cross_10b_northeast": ["WSFS", "INDB", "CBU", "NBTB", "EGBN", "NWBI"],
        "cross_10b_midwest_appalachia": ["FRME", "BUSE", "EFSC", "WSBC", "FCF"],
        "cross_10b_west": ["COLB", "BANR", "CVBF", "GBCI"],
        # below $10B
        "sub_10b_texas_oklahoma": ["FFIN", "BANF", "SBSI"],
        "sub_10b_ohio_indiana_michigan": ["PRK", "PEBO", "GABC", "IBCP", "MBWM", "LCNB", "CIVB", "FMNB", "SBFG", "UBCP"],
        "sub_10b_pennsylvania_mid_atlantic": ["STBA", "UVSP", "ACNB", "NWFL", "SHBI", "ORRF"],
        "sub_10b_new_york_new_england": ["FISI", "TMP", "BHB", "UNB"],
        "sub_10b_plains_ag": ["QCRH", "ATLO"],
        "sub_10b_appalachia_southeast": ["CHCO", "NKSH", "FCBC"],
        "sub_10b_california": ["WABC", "BMRC", "PFBC", "BSRR"],
    }


    tickers = {
        "banks": ["JPM", "BAC", "C", "WFC", "BNY", "STT", "USB", "PNC", "TFC", "FITB", "KEY", "MTB", "RF", "HBAN", "CFR", "BOKF", "IBOC", "HWC", "TRMK", "ZION", "WAL", "EWBC", "UMBF", "CBSH", "WTFC", "ONB", "FHN", "PNFP", "OZK", "FNB", "FULT", "UBSI", "SSB", "SFNC", "RNST", "ABCB", "AUB", "TOWN", "SBCF", "FBNC", "WSFS", "INDB", "CBU", "NBTB", "EGBN", "NWBI", "FRME", "BUSE", "EFSC", "WSBC", "FCF", "COLB", "BANR", "CVBF", "GBCI", "FFIN", "BANF", "SBSI", "PRK", "PEBO", "GABC", "IBCP", "MBWM", "LCNB", "CIVB", "FMNB", "SBFG", "UBCP", "STBA", "UVSP", "ACNB", "NWFL", "SHBI", "ORRF", "FISI", "TMP", "BHB", "UNB", "QCRH", "ATLO", "CHCO", "NKSH", "FCBC", "WABC", "BMRC", "PFBC", "BSRR"],
    }
