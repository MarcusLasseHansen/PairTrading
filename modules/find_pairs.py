"""Pair selection module:
Pairs go through a series of filters and are then ranked

1. Liquidity filter: drop tickers who might produce liquidity problems in a real example
2. Integration order (optional): test that each ticker is I(1)
3. Correlation (optional): are the returns of the tickers correlated
4. Cointegration (optional): drop pairs that are not cointegrated
5. Stability (optional): drop pairs which hedge ratio is not stable enough
6. Similar size (optional): drop pairs that are too different in size, and thus have different liquidity profiles
7. Hurst exponent (optional): only keep spreads which are mean reverting
8. Half-life (optional): keep spreads that revert with an appropriate half-life
9. Rank survivors and keep the top N
"""

import pandas as pd
import numpy as np
import sys
from scipy.stats import linregress
from .half_life import calc_half_life
from .integration_order import check_integration_order
from .cointegration import calc_coint, significant_pairs

# Source - https://stackoverflow.com/a/67184954
# Posted by Sergey Bushmanov, modified by community. See post 'Timeline' for change history
# Retrieved 2026-11-04, License - CC BY-SA 4.0
def hurst(p, l):
    """
    Arguments:
        p: ndarray -- the log-price series to be tested
        l: list of integers or an integer -- lag(s) to test for mean reversion
    Returns:
        Hurst exponent
    """
    if isinstance(l, int):
        lags = [1, l]
    else:
        lags = l
    assert lags[-1] >=2, "Lag in prices must be greater or equal 2"
    var = [np.var(p[l:] - p[:-l]) for l in lags]
    hr = linregress(np.log(lags), np.log(var))[0] / 2
    return hr

def _validate_settings(settings):
    ranking = settings.pair_ranking
    if ranking not in {"min_spread_movement", "pvalue", "zero_crossings", "hurst_exp", "expt_profit"}:
        print(f"unknown pair_ranking {ranking}")
        sys.exit()
    if ranking == "pvalue" and not settings.coint:
        print("pvalue ranking requires coint to be enabled")
        sys.exit()
    if ranking == "min_spread_movement" and not (settings.hl_filter or settings.time_stoploss):
        print("min_spread_movement ranking needs half-lives. Enable hl_filter or time_stoploss")
        sys.exit()

def find_pairs(close_data, close_data_raw, volume_data, settings, spreads, z_scores, hedge_ratios):
    _validate_settings(settings)
    #1. Liquidity
    dollar_volume = (volume_data * close_data_raw).mean()
    close_data = close_data[dollar_volume.index[dollar_volume >= settings.min_vol_price]]

    #2. Integration order
    if settings.io_filter:
        io_series = check_integration_order(close_data)
        close_data = close_data[io_series.index[io_series == 1]]

    pairs_to_trade = [(x, y) for i, x in enumerate(list(close_data.columns)) for y in list(close_data.columns)[i+1:]]
    get_bucket = {ticker: bucket for bucket, tickers in settings.tickers.items() for ticker in tickers}
    pairs_to_trade = [(x, y) for x, y in pairs_to_trade if get_bucket[x] == get_bucket[y]]

    #3./4. cointegration and correlation
    if settings.ret_corr:
        ret_corr_df = close_data.diff().corr()
        pairs_to_trade = [(x,y) for x,y in pairs_to_trade if abs(ret_corr_df.at[x,y]) > settings.min_corr]
    if settings.px_corr:
        px_corr_df = close_data.corr()
        pairs_to_trade = [(x,y) for x,y in pairs_to_trade if abs(px_corr_df.at[x,y]) > settings.min_corr]

    # 5. Stability filter
    if settings.hedge_ratio_stability_filter and pairs_to_trade:
        stability_scores = {(ticker_x, ticker_y): hedge_ratios[(ticker_x, ticker_y)].std() / abs(hedge_ratios[(ticker_x, ticker_y)].mean()) for ticker_x, ticker_y in pairs_to_trade}
        stability_limit = np.quantile(list(stability_scores.values()), settings.hedge_ratio_stable_quantile)
        pairs_to_trade = [pair for pair in pairs_to_trade if stability_scores[pair] <= stability_limit]
        movement_scores = {(ticker_x, ticker_y): hedge_ratios[(ticker_x, ticker_y)].diff().abs().mean() / hedge_ratios[(ticker_x, ticker_y)].abs().mean() for ticker_x, ticker_y in pairs_to_trade}
        movement_limit = np.quantile(list(movement_scores.values()), settings.hedge_ratio_moving_quantile)
        pairs_to_trade = [pair for pair in pairs_to_trade if movement_scores[pair] <= movement_limit]

    #The hl filter is not used before coint on purpose, it measures the same mean reversion
    #as the test. Thus, applying it as a mask would break the FDR (pvals become skewed)
    if settings.coint:
        coint_df = calc_coint(close_data, settings, pairs_to_trade)
        pairs_to_trade = significant_pairs(coint_df, settings)

    # 6. Similar size
    if settings.near_size_filter:
        max_size_diff = settings.near_size_filter_max_diff
        pairs_to_trade = [(x,y) for x,y in pairs_to_trade
                          if max_size_diff * min(dollar_volume[x],dollar_volume[y]) >= max(dollar_volume[x],dollar_volume[y])]

    # 7. Hurst exponent
    if settings.hurst_filter or settings.pair_ranking == "hurst_exp":
        hurst_df = pd.DataFrame(columns=close_data.columns, index=close_data.columns)
        for ticker_x, ticker_y in pairs_to_trade:
            hurst_df.at[ticker_x,ticker_y] = hurst(spreads[(ticker_x,ticker_y)].to_numpy(),settings.hurst_lags)
        if settings.hurst_filter:
            pairs_to_trade = [(ticker_x,ticker_y) for ticker_x,ticker_y in pairs_to_trade if hurst_df.at[ticker_x,ticker_y] < settings.hurst_limit]

    # 8. Half-life
    if settings.hl_filter or settings.time_stoploss:
        hl_df = calc_half_life(close_data, spreads, pairs_to_trade)
        valid_hl = (hl_df >= settings.min_half_life) & (hl_df <= settings.max_half_life)

    # 9. Ranking
    results = {}
    sort_way = False if settings.pair_ranking in ("min_spread_movement","pvalue","hurst_exp") else True #Horrible fix, but works for now, should probably rewrite
    for ticker_x, ticker_y in pairs_to_trade:
        if (settings.hl_filter or settings.time_stoploss) and not valid_hl.at[ticker_x,ticker_y]: continue

        if settings.pair_ranking == "min_spread_movement": ## prioritises stable pairs, however this is the opposite of what we want for profit -> losses outweigh constant small gains
            results[(ticker_x,ticker_y)] = spreads[(ticker_x, ticker_y)].std() / hl_df.at[ticker_x,ticker_y]

        elif settings.pair_ranking == "pvalue": ## More cointegrated is more good? Not how stats works generally, pretty shit, but a decent baseline
            results[(ticker_x,ticker_y)] = coint_df.at[ticker_x,ticker_y]
            if settings.coint_method == "johan": #Stronger cointegration first
                sort_way = True

        elif settings.pair_ranking == "zero_crossings": ## Almost does nothing for now
            my_array = spreads[(ticker_x,ticker_y)]
            zero_crossings = zero_crossings = (my_array * my_array.shift(1) < 0).sum()
            if zero_crossings > settings.zero_crossings_min:
                results[(ticker_x,ticker_y)] = zero_crossings

        elif settings.pair_ranking == "hurst_exp":
            #print(hurst_exp)
            results[(ticker_x, ticker_y)] = float(hurst_df.at[ticker_x, ticker_y])

        elif settings.pair_ranking == "expt_profit":
            #rough calculation of trade cost, with estimated 2 bps of borrow cost
            trade_cost = settings.spread_bps / 10000 + 0.005 / close_data_raw[ticker_x].iat[-1] + 0.005 / close_data_raw[ticker_y].iat[-1] + 0.0002
            trade_count = 0
            signal = 0
            for z_score in z_scores[(ticker_x,ticker_y)]:
                if z_score*signal <= settings.z_score_exit:
                    signal = 0
                if signal == 0 and abs(z_score) > settings.z_score_threshold:
                    trade_count += 1
                    signal = np.sign(z_score)
            #spread.std scales with the estimated earnings of one pair trade
            profit = trade_count * ((settings.z_score_threshold-settings.z_score_exit)*spreads[(ticker_x,ticker_y)].std() - trade_cost)
            #print(profit)
            if profit > 0:
                results[(ticker_x, ticker_y)] = profit

    if settings.hl_filter or settings.time_stoploss:
        return {pair: float(hl_df.at[pair]) for pair in sorted(results, key=results.get, reverse=sort_way)[:settings.max_find_pairs]}
    else:
        return {pair: 0.0 for pair in sorted(results, key=results.get, reverse=sort_way)[:settings.max_find_pairs]}
