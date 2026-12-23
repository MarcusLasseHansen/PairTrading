from dataclasses import replace

import numpy as np
import pandas as pd

from modules.find_pairs import find_pairs
from modules.trading_rules import EntryGate, entry_signal, frozen_z, should_exit
from modules.z_score import get_trade_data

def run(settings, close_data_raw, open_data_raw, volume_data):
    original = replace(settings)
    close_data = np.log(close_data_raw)
    dates = close_data_raw.index

    train_time = settings.train_time
    init_time = settings.init_time
    pair_find_period = settings.pair_find_period
    start_time = settings.start_time
    hashable_tickers = frozenset((k, tuple(v)) for k, v in settings.tickers.items())
    if settings.method == "Kalman":
        z_scores, betas, spreads, alphas, spread_means, spread_stds = get_trade_data(close_data, hashable_tickers ,train_time=train_time,init_time=init_time,backtest_type="kalman_basic",z_score_method = settings.kalman_z_score_method, a=settings.kalman_a)
    elif settings.method == "rolling_OLS":
        z_scores, betas, spreads, alphas, spread_means, spread_stds = get_trade_data(close_data, hashable_tickers ,train_time=train_time,init_time=init_time,backtest_type="rolling_ols",z_score_method = settings.kalman_z_score_method)
    else:
        raise Exception(f"Unkown z-score method: '{settings.method}' - expected 'rolling_OLS' or 'Kalman'")
    # This is slightly ugly, but we transform everything to numpy such that the program runs faster
    # This essentially cuts runtime with no downside, and is nice for the parameter sweeps
    # TODO: make the hot parts of the code run on these
    pair_col = {pair: i for i, pair in enumerate(z_scores.columns)}
    ticker_col = {ticker: i for i, ticker in enumerate(close_data.columns)}
    z_arr, beta_arr, alpha_arr = z_scores.to_numpy(), betas.to_numpy(), alphas.to_numpy()
    mean_arr, std_arr = spread_means.to_numpy(), spread_stds.to_numpy()
    close_arr = close_data.to_numpy()
    retest_time = settings.retest_time
    z_score_threshold = settings.z_score_threshold
    max_z_score = settings.maximum_z_score

    def log_exit(key, reason, fill_price, exit_date):
        name = key[0] + key[1] + str(open_pairs[key])
        px_x, px_y = fill_price.at[key[0]], fill_price.at[key[1]]
        b = pair_log.loc[name, "entry_beta"]
        r_x = px_x / pair_log.loc[name, "entry_px_x"] - 1
        r_y = px_y / pair_log.loc[name, "entry_px_y"] - 1
        pair_log.loc[name, "open"] = False
        pair_log.loc[name, "reason"] = reason
        pair_log.loc[name, "exit_date"] = exit_date
        pair_log.loc[name, "gross_ret"] = -pair_log.loc[name, "entry_signal"] * (r_x - b * r_y) / (1 + b)

    # oh god
    from copy import deepcopy
    settings_1 = replace(original)
    settings_1.coint = False
    settings_1.io_filter = False
    settings_1.near_size_filter = False
    settings_1.hl_filter = False
    settings_1.ret_corr = False
    settings_1.px_corr = False
    settings_1.hurst_filter = False
    settings_1.hedge_ratio_stability_filter = False
    settings_2 = deepcopy(settings_1); settings_2.coint = True
    settings_3 = deepcopy(settings_1); settings_3.near_size_filter = True
    settings_4 = deepcopy(settings_1); settings_4.hl_filter = True
    settings_5 = deepcopy(settings_1); settings_5.ret_corr = True
    settings_6 = deepcopy(settings_1); settings_6.px_corr = True
    settings_7 = deepcopy(settings_1); settings_7.hurst_filter = True
    settings_8 = deepcopy(settings_1); settings_8.hedge_ratio_stability_filter = True
    settings_9 = deepcopy(settings_1); settings_9.hedge_ratio_stability_filter = True; settings_9.hurst_filter = True
    settings_10 = deepcopy(settings_1); settings_10.hl_filter = True; settings_10.hurst_filter = True
    order_of_filters = {"coint": settings_2,
                        "near_size": settings_3,
                        "hl": settings_4,
                        "ret_corr": settings_5,
                        "px_corr": settings_6,
                        "hurst": settings_7,
                        "hedge_rat_stab": settings_8,
                        "stab_hurst": settings_9,
                        "hl_hurst": settings_10
                        }
    settings_11 = deepcopy(settings_1); settings_11.pair_ranking = "ssd"
    settings_12 = deepcopy(settings_1); settings_12.pair_ranking = "zero_crossings"
    settings_13 = deepcopy(settings_1); settings_13.pair_ranking = "expt_profit"
    settings_14 = deepcopy(settings_1); settings_14.pair_ranking = "hurst_exp"
    settings_15 = deepcopy(settings_1); settings_15.pair_ranking = "sigma"
    order_of_rankings = {"ssd"                 : settings_11,
                         "zero_crossings"      : settings_12,
                         "expt_profit"         : settings_13,
                         "hurst_exp"           : settings_14,
                         "sigma"               : settings_15
                         }
    filter_dict = {}
    ranking_dict = {}
    open_pairs = {}
    blocked_pairs = []
    pair_log = pd.DataFrame()

    gate = EntryGate(z_arr.shape[1], z_score_threshold)
    for split_indx in range(start_time, len(dates)):
        today = dates[split_indx]
        last_close = close_data_raw.iloc[split_indx - 1]
        if settings.buy_delay:
            signal_date, fill_price = dates[split_indx - 1], open_data_raw.iloc[split_indx]
        else:
            signal_date, fill_price = today, close_data_raw.iloc[split_indx]
        sig_row = split_indx - 1 if settings.buy_delay else split_indx
        z_row = z_scores.iloc[sig_row]
        can_enter = gate.update(z_arr[sig_row], z_arr[sig_row - 1])

        to_be_closed = []
        now = dates.get_loc(signal_date)
        for key, item in open_pairs.items():
            if now - dates.get_loc(item) > settings.abs_time_max_days:
                to_be_closed.append(key)
        blocked_pairs = blocked_pairs + to_be_closed
        for key in to_be_closed:
            log_exit(key, "stoploss", fill_price, today)
            del open_pairs[key]
        to_be_closed = []
        for key in blocked_pairs:
            z_score = z_arr[sig_row, pair_col[key]]
            if abs(z_score) < settings.z_score_threshold:
                to_be_closed.append(key)
        for key in to_be_closed:
            blocked_pairs.remove(key)

        #make this liquidity filter only
        if (split_indx - start_time) % retest_time == 0:
            new_pairs = find_pairs(close_data[split_indx-pair_find_period:split_indx],
                                   close_data_raw[split_indx-pair_find_period:split_indx],
                                   volume_data.iloc[split_indx-pair_find_period:split_indx],
                                   settings_1,
                                   spreads.iloc[split_indx-pair_find_period:split_indx],
                                   z_scores.iloc[split_indx-pair_find_period:split_indx],
                                   betas.iloc[split_indx-pair_find_period:split_indx]
                                   )
            for filter_type, filter_settings in order_of_filters.items():
                filter_dict[filter_type] = find_pairs(close_data[split_indx-pair_find_period:split_indx],
                                                      close_data_raw[split_indx-pair_find_period:split_indx],
                                                      volume_data.iloc[split_indx-pair_find_period:split_indx],
                                                      filter_settings,
                                                      spreads.iloc[split_indx-pair_find_period:split_indx],
                                                      z_scores.iloc[split_indx-pair_find_period:split_indx],
                                                      betas.iloc[split_indx-pair_find_period:split_indx]
                                                      )
            for ranking_type, ranking_settings in order_of_rankings.items():
                ranked = list(find_pairs(close_data[split_indx-pair_find_period:split_indx],
                                         close_data_raw[split_indx-pair_find_period:split_indx],
                                         volume_data.iloc[split_indx-pair_find_period:split_indx],
                                         ranking_settings,
                                         spreads.iloc[split_indx-pair_find_period:split_indx],
                                         z_scores.iloc[split_indx-pair_find_period:split_indx],
                                         betas.iloc[split_indx-pair_find_period:split_indx]))
                ranking_dict[ranking_type] = {p: i / len(ranked) for i, p in enumerate(ranked)}  # 0 = best


        closed_today = []
        for (ticker_x, ticker_y), date in open_pairs.items():
            z_score = z_arr[sig_row, pair_col[(ticker_x,ticker_y)]]
            name_key = ticker_x+ticker_y+str(date)
            entry_alpha = pair_log.loc[name_key, "entry_alpha"]
            entry_beta = pair_log.loc[name_key, "entry_beta"]
            entry_standard_deviation = pair_log.loc[name_key, "entry_standard_deviation"]
            entry_mean_spread = pair_log.loc[name_key, "entry_mean_spread"]
            signal = pair_log.loc[name_key, "entry_signal"]
            exit_z = frozen_z(close_arr[sig_row, ticker_col[ticker_x]], close_arr[sig_row, ticker_col[ticker_y]],
                              entry_alpha, entry_beta,
                              entry_mean_spread, entry_standard_deviation
                              ) if settings.freeze_at_trade else z_scores[(ticker_x, ticker_y)]
            if should_exit(pos.entry_signal, exit_z, settings.z_score_exit):
                log_exit((ticker_x, ticker_y), "reversion", fill_price, today)
                closed_today.append((ticker_x,ticker_y))
        for key in closed_today:
            del open_pairs[key]

        for ticker_x, ticker_y in new_pairs:
            if (ticker_x, ticker_y) in open_pairs.keys():
                continue
            if (ticker_x, ticker_y) in closed_today:
                continue
            if (ticker_x, ticker_y) in blocked_pairs:
                continue

            col = pair_col[(ticker_x,ticker_y)]
            z_score = z_arr[sig_row, col]
            hedge_ratio = beta_arr[sig_row, col]
            if pd.isna(z_score) or pd.isna(hedge_ratio):
                continue
            if not can_enter[col]:
                continue
            if hedge_ratio < settings.min_max_hedgeratio[0] or hedge_ratio > settings.min_max_hedgeratio[1]:
                continue
            if abs(z_score) > max_z_score:
                continue

            #long ticker_y, short ticker_x
            signal = entry_signal(z_score, z_score_threshold)
            if signal == 0:
                continue
            open_pairs[(ticker_x, ticker_y)] = signal_date
            name = ticker_x + ticker_y + str(signal_date)
            temp_values = {"open": True,
                           "reason": None,
                           "entry_alpha": alpha_arr[sig_row, col],
                           "entry_beta": hedge_ratio,
                           "entry_standard_deviation": std_arr[sig_row, col],
                           "entry_mean_spread": mean_arr[sig_row, col],
                           "entry_signal": signal,
                           "entry_px_x": fill_price.at[ticker_x],
                           "entry_px_y": fill_price.at[ticker_y]}
            for filter_type in order_of_filters:
                temp_values[filter_type] = (ticker_x, ticker_y) in filter_dict[filter_type]
            for ranking_type in order_of_rankings:
                temp_values["rank_" + ranking_type] = ranking_dict[ranking_type].get((ticker_x, ticker_y), np.nan)
            for column, value in temp_values.items():
                pair_log.loc[name, column] = value
    print(pair_log)
    pair_log.to_csv("filter_data.csv")
