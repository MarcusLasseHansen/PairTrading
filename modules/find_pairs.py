import pandas as pd
import numpy as np
from scipy.stats import linregress
from .half_life import calc_half_life
from .integration_order import check_integration_order
from .cointegration import calc_coint, significant_pairs

def calc_static_spread(close_data, pairs):
    # Calculate a fixed hedge ratio spread in the selection window via OLS
    # This is so that half-life and hurst isn't calculated on the adaptive hedge ratios
    out = {}
    for x, y in pairs:
        sx = close_data[x].to_numpy()
        sy = close_data[y].to_numpy()
        sx_c = sx - sx.mean()
        sy_c = sy - sy.mean()
        var_y = np.dot(sy_c, sy_c)
        if var_y == 0:
            out[(x, y)] = pd.Series(np.nan, index=close_data.index)
            continue
        beta = np.dot(sx_c, sy_c) / var_y
        alpha = sx.mean() - beta * sy.mean()
        spread = (sx - alpha - beta * sy) / (1.0 + abs(beta))
        out[(x, y)] = pd.Series(spread, index=close_data.index)
    return out

def hurst(series, max_lag, q=1):
    x = np.asarray(series, dtype=float)
    if not np.all(np.isfinite(x)):
        return np.nan
    n = len(x)
    if n < 16:
        return np.nan
    if max_lag < 2:
        return np.nan
    lags = 2 ** np.arange(
        int(np.floor(np.log2(max_lag))) + 1
    )
    moments = np.array([
        np.mean(np.abs(x[k:] - x[:-k]) ** q)
        for k in lags
    ])
    if np.any(moments <= 0):
        return np.nan
    return linregress(
        np.log(lags),
        np.log(moments)
    ).slope / q

def _validate_settings(settings):
    ranking = settings.pair_ranking
    if ranking not in {"min_spread_movement", "pvalue", "zero_crossings", "hurst_exp", "expt_profit", "ssd", "sigma"}:
        raise Exception(f"unknown pair_ranking {ranking}")
    if ranking == "pvalue" and not settings.coint:
        raise Exception("pvalue ranking requires coint to be enabled")
    if ranking == "min_spread_movement" and not (settings.hl_filter or settings.halflife_time_stoploss):
        raise Exception("min_spread_movement ranking needs half-lives. Enable hl_filter or time_stoploss")

def find_pairs(close_data, close_data_raw, dollar_volume_data, settings, spreads, z_scores, hedge_ratios):
    _validate_settings(settings)
    #1. Liquidity
    dollar_volume = (dollar_volume_data).mean()
    close_data = close_data[dollar_volume.index[dollar_volume >= settings.min_vol_price]]

    #2. Integration order
    if settings.io_filter:
        io_series = check_integration_order(close_data)
        close_data = close_data[io_series.index[io_series == 1]]

    pairs_to_trade = [(x, y) for i, x in enumerate(list(close_data.columns)) for y in list(close_data.columns)[i+1:]]
    get_bucket = {ticker: bucket for bucket, tickers in settings.tickers.items() for ticker in tickers}
    pairs_to_trade = [(x, y) for x, y in pairs_to_trade if get_bucket[x] == get_bucket[y]]


    if settings.hedge_ratio_stability_filter and pairs_to_trade:
        stability_scores = {}
        for pair in pairs_to_trade:
            std = hedge_ratios[pair].std()
            mean = abs(hedge_ratios[pair].mean())
            if np.isfinite(std) and np.isfinite(mean) and mean > 1e-12:
                stability_scores[pair] = std / mean
        stability_limit = np.quantile(list(stability_scores.values()), settings.hedge_ratio_stable_quantile) if stability_scores else np.nan
        stability_passed = {pair for pair, score in stability_scores.items() if score <= stability_limit}
        movement_scores = {}
        for pair in pairs_to_trade:
            step = hedge_ratios[pair].diff().abs().mean()
            magnitude = hedge_ratios[pair].abs().mean()
            if np.isfinite(step) and np.isfinite(magnitude) and magnitude > 1e-12:
                movement_scores[pair] = step / magnitude
        movement_limit = np.quantile(list(movement_scores.values()), settings.hedge_ratio_moving_quantile) if movement_scores else np.nan
        movement_passed = {pair for pair, score in movement_scores.items() if score <= movement_limit}
        stable_pairs = stability_passed & movement_passed



    # 3. Cointegration filter
    #The hl filter is not used before coint on purpose, it measures the same mean reversion
    #as the test. Thus, applying it as a mask would break the FDR (pvals become skewed)
    if settings.coint:
        coint_df = calc_coint(close_data, settings.coint_method, settings.johan_coint_alpha, pairs_to_trade, settings.num_threads)
        pairs_to_trade = significant_pairs(coint_df, settings)

    # 4. Stability filter
    if settings.hedge_ratio_stability_filter:
        pairs_to_trade = [pair for pair in pairs_to_trade if pair in stable_pairs]

    # 5. correlation
    if settings.ret_corr:
        ret_corr_df = close_data.diff().corr()
        pairs_to_trade = [(x,y) for x,y in pairs_to_trade if ret_corr_df.at[x,y] > settings.min_corr]
    if settings.px_corr:
        px_corr_df = close_data.corr()
        pairs_to_trade = [(x,y) for x,y in pairs_to_trade if px_corr_df.at[x,y] > settings.min_corr]


    # 6. Similar size
    if settings.near_size_filter:
        max_size_diff = settings.near_size_filter_max_diff
        pairs_to_trade = [(x,y) for x,y in pairs_to_trade
                          if max_size_diff * min(dollar_volume[x],dollar_volume[y]) >= max(dollar_volume[x],dollar_volume[y])]

    eval_spreads = (
        calc_static_spread(close_data, pairs_to_trade)
        if settings.freeze_at_trade
        else spreads
    )

    # 7. Hurst exponent
    if settings.hurst_filter or settings.pair_ranking == "hurst_exp":
        hurst_df = pd.DataFrame(columns=close_data.columns, index=close_data.columns, dtype=float)
        for ticker_x, ticker_y in pairs_to_trade:
            hurst_df.at[ticker_x, ticker_y] = hurst(eval_spreads[(ticker_x, ticker_y)].to_numpy(), settings.hurst_max_lag)
        if settings.hurst_filter:
            pairs_to_trade = [(ticker_x,ticker_y) for ticker_x,ticker_y in pairs_to_trade if hurst_df.at[ticker_x,ticker_y] < settings.hurst_limit]

    # 8. Half-life
    if settings.hl_filter or settings.halflife_time_stoploss:
        hl_df = calc_half_life(close_data, eval_spreads, pairs_to_trade)
        valid_hl = (hl_df >= settings.min_half_life) & (hl_df <= settings.max_half_life)

    # 9. Ranking
    results = {}
    ranking_ways = ["min_spread_movement","pvalue","hurst_exp", "ssd"]
    ranking_ways = ranking_ways + ["sigma"] if settings.sigma_ranking_asc else ranking_ways
    sort_way = False if settings.pair_ranking in ranking_ways else True #works for now, should probably rewrite
    for ticker_x, ticker_y in pairs_to_trade:
        if settings.hl_filter and not valid_hl.at[ticker_x,ticker_y]:
            continue
        elif settings.halflife_time_stoploss and (hl_df.at[ticker_x,ticker_y] == 0 or pd.isna(hl_df.at[ticker_x,ticker_y])):
            continue

        if settings.pair_ranking == "min_spread_movement": ## prioritises stable pairs, however this is the opposite of what we want for profit -> losses outweigh constant small gains
            results[(ticker_x,ticker_y)] = eval_spreads[(ticker_x, ticker_y)].std() / hl_df.at[ticker_x,ticker_y]

        elif settings.pair_ranking == "ssd":
            px = close_data_raw[[ticker_x, ticker_y]]
            norm = px / px.iloc[0]
            results[(ticker_x, ticker_y)] = float(((norm[ticker_x] - norm[ticker_y])**2).sum())

        elif settings.pair_ranking == "pvalue": ## More cointegrated is more good? Not how stats works generally, but it serves as an easy baseline
            results[(ticker_x,ticker_y)] = coint_df.at[ticker_x,ticker_y]
            if settings.coint_method == "johan": #Stronger cointegration first
                sort_way = True

        elif settings.pair_ranking == "zero_crossings":
            demeaned = eval_spreads[(ticker_x,ticker_y)] - eval_spreads[(ticker_x,ticker_y)].mean()
            zero_crossings = (demeaned * demeaned.shift(1) < 0).sum()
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

        elif settings.pair_ranking == "sigma":
            if settings.sigma_handle_frozen_spread:
                results[(ticker_x, ticker_y)] = spreads[(ticker_x,ticker_y)].std()
            else:
                results[(ticker_x, ticker_y)] = eval_spreads[(ticker_x,ticker_y)].std()

    results = {pair: score for pair, score in results.items() if np.isfinite(score)}
    if settings.hl_filter or settings.halflife_time_stoploss:
        return {pair: float(hl_df.at[pair]) for pair in sorted(results, key=results.get, reverse=sort_way)[:settings.max_find_pairs]}
    else:
        return {pair: 0.0 for pair in sorted(results, key=results.get, reverse=sort_way)[:settings.max_find_pairs]}
