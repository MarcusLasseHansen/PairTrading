import numpy as np
from modules.cointegration import calc_coint, significant_pairs
from modules.find_pairs import find_pairs
from modules.z_score import get_trade_data

def run(settings, close_data_raw, open_data_raw, dollar_volume_data):
    close_data = np.log(close_data_raw)
    dates = close_data_raw.index

    hashable_tickers = frozenset((k, tuple(v)) for k, v in settings.tickers.items())
    if settings.method == "Kalman":
        z_scores, betas, spreads, alphas, spread_means, spread_stds = get_trade_data(close_data, hashable_tickers ,train_time=settings.train_time,init_time=settings.init_time,backtest_type="kalman_basic",z_score_method = settings.kalman_z_score_method, a=settings.kalman_a)
    elif settings.method == "rolling_OLS":
        z_scores, betas, spreads, alphas, spread_means, spread_stds = get_trade_data(close_data, hashable_tickers ,train_time=settings.train_time,init_time=settings.init_time,backtest_type="rolling_ols",z_score_method = settings.kalman_z_score_method)
    else:
        raise Exception(f"Unkown z-score method: '{settings.method}' - expected 'rolling_OLS' or 'Kalman'")
    print("Note: This result is only meaningful with coint enabled as the only filter outside of liquidity (no FDR)")
    settings.coint = True
    pair_set = [(x, y) for i, x in enumerate(list(close_data.columns)) for y in list(close_data.columns)[i+1:]]
    get_bucket = {ticker: bucket for bucket, tickers in settings.tickers.items() for ticker in tickers}
    pair_set = [(x, y) for x, y in pair_set if get_bucket[x] == get_bucket[y]]

    cointed_pairs = 0
    still_cointed = 0
    non_cointed_pairs = 0
    recointed_pairs = 0

    for split_indx in range(settings.start_time, len(dates)-504, settings.retest_time):
        coint_pairs = find_pairs(close_data[split_indx-settings.pair_find_period:split_indx],
                                 close_data_raw[split_indx-settings.pair_find_period:split_indx],
                                 dollar_volume_data.iloc[split_indx-settings.pair_find_period:split_indx],
                                 settings,
                                 spreads.iloc[split_indx-settings.pair_find_period:split_indx],
                                 z_scores.iloc[split_indx-settings.pair_find_period:split_indx],
                                 betas.iloc[split_indx-settings.pair_find_period:split_indx]
                                 )
        still_coint_pairs = significant_pairs(calc_coint(close_data[split_indx:504+split_indx], settings.coint_method, settings.johan_coint_alpha, coint_pairs, settings.num_threads),
                                              settings)
        settings.coint = False
        non_coint_pairs = [pair for pair in find_pairs(close_data[split_indx-settings.pair_find_period:split_indx],
                                                       close_data_raw[split_indx-settings.pair_find_period:split_indx],
                                                       dollar_volume_data.iloc[split_indx-settings.pair_find_period:split_indx],
                                                       settings,
                                                       spreads.iloc[split_indx-settings.pair_find_period:split_indx],
                                                       z_scores.iloc[split_indx-settings.pair_find_period:split_indx],
                                                       betas.iloc[split_indx-settings.pair_find_period:split_indx]
                                                       )
                           if pair not in coint_pairs]
        new_coint_pairs = significant_pairs(calc_coint(close_data[split_indx:504+split_indx], settings.coint_method, settings.johan_coint_alpha, non_coint_pairs, settings.num_threads),
                                            settings)
        settings.coint = True
        cointed_pairs += len(coint_pairs)
        still_cointed += len(still_coint_pairs)
        non_cointed_pairs += len(non_coint_pairs)
        recointed_pairs += len(new_coint_pairs)
    print("Cointed/Total: ",cointed_pairs/(cointed_pairs + non_cointed_pairs))
    print("Still Cointed/Cointed: ",still_cointed/cointed_pairs)
    print("Recointed/non_cointed: ",recointed_pairs/non_cointed_pairs)

