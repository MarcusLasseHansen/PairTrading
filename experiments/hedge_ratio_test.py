import numpy as np
import pandas as pd
import os
from dataclasses import replace

from modules.find_pairs import find_pairs
from modules.trading_rules import EntryGate, entry_signal, frozen_z, should_exit
from modules.z_score import get_trade_data

#Should probably just be merged with the filter_data part
def _run_data(settings, close_data_raw, open_data_raw, dollar_volume_data):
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

    pair_records = {}

    def log_exit(key, reason, fill_price, exit_date):
        name = f"{key[0]}_{key[1]}_{open_pairs[key].date()}"
        rec = pair_records[name]
        px_x, px_y = fill_price.at[key[0]], fill_price.at[key[1]]
        b = rec["entry_beta"]
        r_x = px_x / rec["entry_px_x"] - 1
        r_y = px_y / rec["entry_px_y"] - 1
        rec["open"] = False
        rec["reason"] = reason
        rec["exit_date"] = exit_date
        rec["gross_ret"] = -rec["entry_signal"] * (r_x - b * r_y) / (1 + b)

    from copy import deepcopy
    settings_1 = replace(
        original,
        coint=False,
        io_filter=False,
        near_size_filter=False,
        hl_filter=False,
        ret_corr=False,
        px_corr=False,
        hurst_filter=False,
        hedge_ratio_stability_filter=False,
        fdr_method="OFF",
        pair_ranking="ssd",
        max_find_pairs=999999,
    )
    settings_1 = deepcopy(settings_1); settings_1.hedge_ratio_stability_filter = True
    order_of_filters = {
        "hedge_rat_stab": settings_1,
    }
    settings_11 = deepcopy(settings_1); settings_11.pair_ranking = "ssd"; settings_11.hedge_ratio_stability_filter = True
    settings_12 = deepcopy(settings_1); settings_12.pair_ranking = "zero_crossings"; settings_12.hedge_ratio_stability_filter = True
    settings_13 = deepcopy(settings_1); settings_13.pair_ranking = "expt_profit"; settings_13.hedge_ratio_stability_filter = True
    settings_14 = deepcopy(settings_1); settings_14.pair_ranking = "hurst_exp"; settings_14.hedge_ratio_stability_filter = True
    settings_15 = deepcopy(settings_1); settings_15.pair_ranking = "sigma"; settings_15.hedge_ratio_stability_filter = True
    settings_16 = deepcopy(settings_1); settings_16.pair_ranking = "sigma"; settings_16.sigma_handle_frozen_spread = True; settings_16.hedge_ratio_stability_filter = True
    order_of_rankings = {
        "ssd": settings_11,
        "zero_crossings": settings_12,
        "expt_profit": settings_13,
        "hurst_exp": settings_14,
        "sigma": settings_15,
        "sigma_static_spread": settings_16,
    }
    filter_dict = {}
    ranking_dict = {}
    open_pairs = {}

    start_sig_row = start_time - 1 if settings.buy_delay else start_time
    gate = EntryGate(z_arr.shape[1], z_score_threshold, initial_z=z_arr[start_sig_row])
    for split_indx in range(start_time, len(dates)):
        today = dates[split_indx]
        if settings.buy_delay:
            signal_date, fill_price = dates[split_indx - 1], open_data_raw.iloc[split_indx]
        else:
            signal_date, fill_price = today, close_data_raw.iloc[split_indx]
        sig_row = split_indx - 1 if settings.buy_delay else split_indx
        can_enter = gate.update(z_arr[sig_row], z_arr[sig_row - 1])

        reverted_today = []
        for (ticker_x, ticker_y), entry_date in open_pairs.items():
            z_score = z_arr[sig_row, pair_col[(ticker_x, ticker_y)]]
            name_key = f"{ticker_x}_{ticker_y}_{entry_date.date()}"
            rec = pair_records[name_key]
            exit_z = frozen_z(
                close_arr[sig_row, ticker_col[ticker_x]],
                close_arr[sig_row, ticker_col[ticker_y]],
                rec["entry_alpha"], rec["entry_beta"],
                rec["entry_mean_spread"], rec["entry_standard_deviation"],
            ) if settings.freeze_at_trade else z_score
            if should_exit(rec["entry_signal"], exit_z, settings.z_score_exit):
                log_exit((ticker_x, ticker_y), "reversion", fill_price, today)
                reverted_today.append((ticker_x, ticker_y))
        for key in reverted_today:
            del open_pairs[key]

        now = dates.get_loc(signal_date)
        stopped_today = [
            key for key, entry_date in open_pairs.items()
            if now - dates.get_loc(entry_date) >= settings.abs_time_max_days
        ]
        for key in stopped_today:
            log_exit(key, "stoploss", fill_price, today)
            del open_pairs[key]
        gate.reset([pair_col[p] for p in stopped_today])
        closed_today = set(stopped_today + reverted_today)

        if (split_indx - start_time) % retest_time == 0:
            win_close = close_data[split_indx - pair_find_period:split_indx]
            win_raw = close_data_raw[split_indx - pair_find_period:split_indx]
            win_vol = dollar_volume_data.iloc[split_indx - pair_find_period:split_indx]
            win_sp = spreads.iloc[split_indx - pair_find_period:split_indx]
            win_z = z_scores.iloc[split_indx - pair_find_period:split_indx]
            win_b = betas.iloc[split_indx - pair_find_period:split_indx]

            new_pairs = find_pairs(win_close, win_raw, win_vol, settings_1, win_sp, win_z, win_b)
            for filter_type, filter_settings in order_of_filters.items():
                filter_dict[filter_type] = find_pairs(win_close, win_raw, win_vol, filter_settings, win_sp, win_z, win_b)
            for ranking_type, ranking_settings in order_of_rankings.items():
                ranked = list(find_pairs(win_close, win_raw, win_vol, ranking_settings, win_sp, win_z, win_b))
                ranking_dict[ranking_type] = {p: i / len(ranked) for i, p in enumerate(ranked)} #0 = best

        for ticker_x, ticker_y in new_pairs:
            if (ticker_x, ticker_y) in open_pairs:
                continue
            if (ticker_x, ticker_y) in closed_today:
                continue

            col = pair_col[(ticker_x, ticker_y)]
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

            signal = entry_signal(z_score, z_score_threshold)
            if signal == 0:
                continue
            open_pairs[(ticker_x, ticker_y)] = signal_date
            name = f"{ticker_x}_{ticker_y}_{signal_date.date()}"
            rec = {
                "open": True,
                "reason": None,
                "entry_date": signal_date,
                "exit_date": pd.NaT,
                "gross_ret": np.nan,
                "entry_alpha": alpha_arr[sig_row, col],
                "entry_beta": hedge_ratio,
                "entry_standard_deviation": std_arr[sig_row, col],
                "entry_mean_spread": mean_arr[sig_row, col],
                "entry_signal": signal,
                "entry_px_x": fill_price.at[ticker_x],
                "entry_px_y": fill_price.at[ticker_y],
            }
            for filter_type in order_of_filters:
                rec[filter_type] = (ticker_x, ticker_y) in filter_dict[filter_type]
            for ranking_type in order_of_rankings:
                rec["rank_" + ranking_type] = ranking_dict[ranking_type].get((ticker_x, ticker_y), np.nan)
            pair_records[name] = rec

    pair_log = pd.DataFrame.from_dict(pair_records, orient="index")
    print(pair_log)
    out_file = f"{settings.name}.csv"
    print(f"Saving filter data to {out_file}")
    pair_log.to_csv(out_file)


def run(settings, close_data_raw, open_data_raw, dollar_volume_data):
    if not os.path.isdir("hedge_rat_data"):
        if os.path.isfile("hedge_rat_data"):
            raise Exception(f"expected path ./hedge_rat_data/ is a file, unable to proceed")
        print(f"creating directory ./hedge_rat_data/")
        os.mkdir("hedge_rat_data")
    original = replace(settings)
    close_data = np.log(close_data_raw)
    dates = close_data_raw.index

    cutoffs = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]
    for method in ["rolling_OLS", "Kalman"]:
        print(method)
        for quantile_x in cutoffs:
            for quantile_y in cutoffs:
                print(f"moving quantile: {quantile_x} - stable quantile: {quantile_y}")
                run_settings = replace(original,
                                       method=method,
                                       hedge_ratio_moving_quantile=quantile_x,
                                       hedge_ratio_stable_quantile=quantile_y,
                                       name=f"hedge_rat_data/{method}_{quantile_x}_{quantile_y}")
                _run_data(run_settings, close_data_raw, open_data_raw, dollar_volume_data)
