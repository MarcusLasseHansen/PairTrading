import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt

from modules.backtest import portfolio, sharpe_ratio
from modules.data import download_data, get_data, download_rates, get_rates, download_benchmarks, get_benchmarks
from modules.z_score import get_trade_data
from modules.find_pairs import find_pairs
from modules.cointegration import calc_coint, significant_pairs
from settings import Settings


#In a function in case we want to do a parameter sweep
def start_main_loop(close_data_raw, open_data_raw, volume_data,
               close_data, settings, dates):
    train_time = settings.train_time
    init_time = settings.init_time
    pair_find_period = settings.pair_find_period
    start_time = settings.start_time
    ibkr_rates, risk_free_rates = get_rates(dates[start_time:], settings)
    benchmark_prices = get_benchmarks(dates[start_time:], settings)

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

    trade_portfolio = portfolio(dates[start_time:],
                                ibkr_rates, risk_free_rates, benchmark_prices, settings)
    retest_time = settings.retest_time
    z_score_threshold = settings.z_score_threshold
    max_z_score = settings.maximum_z_score
    for split_indx in range(start_time, len(dates)):
        today = dates[split_indx]
        last_close = close_data_raw.iloc[split_indx - 1]
        if settings.buy_delay:
            signal_date, fill_price = dates[split_indx - 1], open_data_raw.iloc[split_indx]
        else:
            signal_date, fill_price = today, close_data_raw.iloc[split_indx]
        sig_row = split_indx - 1 if settings.buy_delay else split_indx
        z_row = z_scores.iloc[sig_row]
        if split_indx == start_time:
            tradeable = np.zeros(z_arr.shape[1], dtype=bool)
        z_curr, z_prev = z_arr[sig_row], z_arr[sig_row - 1]
        tradeable |= (z_curr * z_prev <= 0) # from stack overflow, when z-score crosses/touches zero
        diverging = np.abs(z_curr) > z_score_threshold
        can_enter = tradeable.copy()
        armed &= ~diverging


        trade_portfolio.update_interest(last_close, today)
        trade_portfolio.stop_loss(signal_date,
                                  close_data_raw.loc[signal_date],
                                  today,
                                  fill_price,
                                  dates,
                                  z_row,
                                  close_data.iloc[sig_row])
        trade_portfolio.update_blocked_pairs(z_row)
        if (split_indx - start_time) % retest_time == 0:
            new_pairs = find_pairs(close_data[split_indx-pair_find_period:split_indx],
                                   close_data_raw[split_indx-pair_find_period:split_indx],
                                   volume_data.iloc[split_indx-pair_find_period:split_indx],
                                   settings,
                                   spreads.iloc[split_indx-pair_find_period:split_indx],
                                   z_scores.iloc[split_indx-pair_find_period:split_indx],
                                   betas.iloc[split_indx-pair_find_period:split_indx]
                                   )
        for (ticker_x, ticker_y), pos in list(trade_portfolio.positions.items()):
            z_score = z_arr[sig_row, pair_col[(ticker_x,ticker_y)]]
            exit_z = (((close_arr[sig_row, ticker_col[ticker_x]] - pos.entry_alpha - pos.entry_beta*close_arr[sig_row, ticker_col[ticker_y]])/(1+pos.entry_beta))-pos.entry_mean_spread)/pos.entry_standard_deviation if settings.freeze_at_trade else z_score
            if pos.entry_signal == 1 and exit_z < settings.z_score_exit:
                trade_portfolio.close_position((ticker_x,ticker_y),
                                               fill_price,
                                               signal_date,
                                               today,
                                               exit_z=exit_z)
            elif pos.entry_signal == -1 and exit_z > -settings.z_score_exit:
                trade_portfolio.close_position((ticker_x,ticker_y),
                                               fill_price,
                                               signal_date,
                                               today,
                                               exit_z=exit_z)
        if settings.rebalance_drift:
            trade_portfolio.rebalance(fill_price, betas.loc[signal_date])

        open_tickers = {t for p in trade_portfolio.positions.values() for t in (p.long_ticker, p.short_ticker)}
        for ticker_x, ticker_y in new_pairs:
            if ticker_x in open_tickers or ticker_y in open_tickers: # So we don't put all of our money in one stock
                continue
            if (ticker_x, ticker_y) in trade_portfolio.positions.keys():
                continue
            if (ticker_x, ticker_y) in trade_portfolio.blocked_pairs:
                continue
            if trade_portfolio.last_exit_signal_date.get((ticker_x, ticker_y)) ==  signal_date:
                continue
            col = pair_col[(ticker_x,ticker_y)]
            z_score = z_arr[sig_row, col]
            hedge_ratio = beta_arr[sig_row, col]
            if not can_enter[col]:
                  continue
            if pd.isna(z_score) or pd.isna(hedge_ratio):
                continue
            if hedge_ratio < settings.min_max_hedgeratio[0] or hedge_ratio > settings.min_max_hedgeratio[1]:
                continue
            if trade_portfolio.positions.get((ticker_x,ticker_y)):
                continue
            if abs(z_score) > max_z_score:
                continue

            #long ticker_y, short ticker_x
            if z_score > z_score_threshold:
                trade_portfolio.open_position((ticker_x,ticker_y),
                                              ticker_y, #long
                                              ticker_x, #short
                                              1/hedge_ratio,
                                              signal_date,
                                              today,
                                              fill_price,
                                              last_close,
                                              1,
                                              new_pairs[(ticker_x,ticker_y)],
                                              alpha_arr[sig_row, col],
                                              hedge_ratio,
                                              std_arr[sig_row, col],
                                              mean_arr[sig_row, col],
                                              z_score)
                open_tickers = {t for p in trade_portfolio.positions.values() for t in (p.long_ticker, p.short_ticker)}
                #long ticker_x, short ticker_y
            elif z_score < -z_score_threshold:
                trade_portfolio.open_position((ticker_x,ticker_y),
                                              ticker_x, #long
                                              ticker_y, #short
                                              hedge_ratio,
                                              signal_date,
                                              today,
                                              fill_price,
                                              last_close,
                                              -1,
                                              new_pairs[(ticker_x,ticker_y)],
                                              alpha_arr[sig_row, col],
                                              beta_arr[sig_row, col],
                                              std_arr[sig_row, col],
                                              mean_arr[sig_row, col],
                                              z_score)
                open_tickers = {t for p in trade_portfolio.positions.values() for t in (p.long_ticker, p.short_ticker)}
        trade_portfolio.record_metrics(today, close_data_raw.iloc[split_indx])
    return trade_portfolio

if __name__ == "__main__":
    settings = Settings()
    download_data(settings)
    download_rates(settings)
    download_benchmarks(settings)
    close_data_raw, open_data_raw, volume_data = get_data()
    close_data = np.log(close_data_raw)
    dates = close_data_raw.index

    if settings.calculation_type == "backtest":
        trade_portfolio = start_main_loop(close_data_raw, open_data_raw, volume_data,
                                     close_data, settings, dates)

        trade_portfolio.print_metrics(settings.accrue_interest)

        print("Saving trades to trade_log.csv")
        trade_portfolio.trade_log_df().to_csv("trade_log.csv", index=False)
        trade_portfolio.plot()

    elif settings.calculation_type == "kalman_comparison":
        settings.method = "rolling_OLS"
        rolling_ols_portfolio = start_main_loop(close_data_raw, open_data_raw, volume_data,
                                     close_data, settings, dates)
        settings.method = "Kalman"
        settings.init_time = 504
        kalman_portfolio = start_main_loop(close_data_raw, open_data_raw, volume_data,
                                     close_data, settings, dates)
        print("---KALMAN METRICS---")
        kalman_portfolio.print_metrics(settings.accrue_interest)
        print("---Rolling OLS METRICS---")
        rolling_ols_portfolio.print_metrics(settings.accrue_interest)
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)

        ax1.set_title("Equity curve without interest")
        ax1.minorticks_on()
        ax1.grid(which="major", axis="both", linewidth=0.8, alpha=0.7)
        ax1.grid(which="minor", axis="both", linewidth=0.5, alpha=0.3)
        ax1.plot(rolling_ols_portfolio.equity_no_int_curve, label = "Rolling OLS")
        ax1.plot(kalman_portfolio.equity_no_int_curve, label = "Kalman Filter")
        ax1.axhline(y=kalman_portfolio.settings.initial_capital, color='r')
        ax1.set_xlabel("Time")
        ax1.set_ylabel("Equity ($)")
        ax1.legend()

        daily_risk_free = (1 + kalman_portfolio.risk_free_rates) ** (1 / 252) - 1
        rf_curve = kalman_portfolio.initial_capital * (1 + daily_risk_free.shift(1, fill_value=0)).cumprod()
        daily_benchmark = (1 + kalman_portfolio.benchmark_rates) ** (1 / 252) - 1
        ax2.set_title("Equity curve with interest")
        ax2.minorticks_on()
        ax2.grid(which="major", axis="both", linewidth=0.8, alpha=0.7)
        ax2.grid(which="minor", axis="both", linewidth=0.5, alpha=0.3)
        ax2.plot(rolling_ols_portfolio.equity_curve, label = "Rolling OLS")
        ax2.plot(kalman_portfolio.equity_curve, label = "Kalman Filter")
        ax2.plot(rf_curve, label = "Risk free rate")
        ax2.set_xlabel("Time")
        ax2.set_ylabel("Equity ($)")
        ax2.legend()
        plt.show()
        plt.close(fig)

    elif settings.calculation_type == "kalman_parameter_gridsearch":
        times = [756, 615, 500, 331, 269, 219, 178, 145, 118, 96, 78, 63]
        hyperparameters = [7.00e-6, 1.06e-5, 1.60e-5, 3.66e-5, 5.53e-5, 8.37e-5, 1.27e-4, 1.91e-4, 2.89e-4, 4.37e-4, 6.61e-4, 1.00e-3] # log spaced to allow for more breadth (adaptability is nonlinear in a)
        zs = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25]
        time_stop = [10, 30, 50, 70, 90, 110, 130, 150, 170, 190, 210, 230, 250]
        init_z = pd.DataFrame(index = times)
        init_stop = pd.DataFrame(index = times)
        a_z = pd.DataFrame(index = hyperparameters)
        a_stop = pd.DataFrame(index = hyperparameters)
        init_z_trades = pd.DataFrame(index = times)
        init_stop_trades = pd.DataFrame(index = times)
        a_z_trades = pd.DataFrame(index = hyperparameters)
        a_stop_trades = pd.DataFrame(index = hyperparameters)
        print("time v z")
        settings.method = "rolling_OLS"
        for indx,_init_time in enumerate(times):
            for _z in zs:
                settings.init_time = _init_time
                settings.z_score_threshold = _z
                trade_portfolio = start_main_loop(close_data_raw, open_data_raw, volume_data,
                                             close_data, settings, dates)
                init_z.loc[_init_time, _z] = sharpe_ratio(trade_portfolio.equity_curve.pct_change(),trade_portfolio.risk_free_rates)
                init_z_trades.loc[_init_time, _z] = len(trade_portfolio.trade_log)
            print(f"{indx+1}/{len(times)}")
        print("init_z")
        print(init_z)
        init_z.to_csv("init_z.csv")
        init_z_trades.to_csv("init_z_trades.csv")
        settings = Settings()
        settings.method = "rolling_OLS"
        print("time v stop")
        for indx,_init_time in enumerate(times):
            for _stop in time_stop:
                settings.init_time = _init_time
                settings.abs_time_max_days = _stop
                trade_portfolio = start_main_loop(close_data_raw, open_data_raw, volume_data,
                                             close_data, settings, dates)
                init_stop.loc[_init_time, _stop] = sharpe_ratio(trade_portfolio.equity_curve.pct_change(),trade_portfolio.risk_free_rates)
                init_stop_trades.loc[_init_time, _stop] = len(trade_portfolio.trade_log)
            print(f"{indx+1}/{len(times)}")
        print("init_stop")
        print(init_stop)
        init_stop.to_csv("init_stop.csv")
        init_stop_trades.to_csv("init_stop_trades.csv")
        settings = Settings()
        settings.method = "Kalman"
        print("a v z")
        for indx,_a in enumerate(hyperparameters):
            for _z in zs:
                settings.kalman_a = _a
                settings.z_score_threshold = _z
                trade_portfolio = start_main_loop(close_data_raw, open_data_raw, volume_data,
                                             close_data, settings, dates)
                a_z.loc[_a, _z] = sharpe_ratio(trade_portfolio.equity_curve.pct_change(),trade_portfolio.risk_free_rates)
                a_z_trades.loc[_a, _z] = len(trade_portfolio.trade_log)
            print(f"{indx+1}/{len(hyperparameters)}")
        print("a_z")
        print(a_z)
        a_z.to_csv("a_z.csv")
        a_z_trades.to_csv("a_z_trades.csv")
        settings = Settings()
        settings.method = "Kalman"
        print("a v stop")
        for indx,_a in enumerate(hyperparameters):
            for _stop in time_stop:
                settings.kalman_a = _a
                settings.abs_time_max_days = _stop
                trade_portfolio = start_main_loop(close_data_raw, open_data_raw, volume_data,
                                             close_data, settings, dates)
                a_stop.loc[_a, _stop] = sharpe_ratio(trade_portfolio.equity_curve.pct_change(),trade_portfolio.risk_free_rates)
                a_stop_trades.loc[_a, _stop] = len(trade_portfolio.trade_log)
            print(f"{indx+1}/{len(hyperparameters)}")
        print("a_stop")
        print(a_stop)
        a_stop.to_csv("a_stop.csv")
        a_stop_trades.to_csv("a_stop_trades.csv")


    elif settings.calculation_type == "cointegration_persistence":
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
                                     volume_data.iloc[split_indx-settings.pair_find_period:split_indx],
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
                                                           volume_data.iloc[split_indx-settings.pair_find_period:split_indx],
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

    elif settings.calculation_type == "filter_prediction_data_gen":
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
        settings_1 = Settings()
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
        order_of_rankings = {"ssd"                 : settings_11,
                             "zero_crossings"      : settings_12,
                             "expt_profit"         : settings_13,
                             "hurst_exp"           : settings_14
                             }
        filter_dict = {}
        ranking_dict = {}
        open_pairs = {}
        blocked_pairs = []
        pair_log = pd.DataFrame()

        for split_indx in range(start_time, len(dates)):
            today = dates[split_indx]
            last_close = close_data_raw.iloc[split_indx - 1]
            if settings.buy_delay:
                signal_date, fill_price = dates[split_indx - 1], open_data_raw.iloc[split_indx]
            else:
                signal_date, fill_price = today, close_data_raw.iloc[split_indx]
            sig_row = split_indx - 1 if settings.buy_delay else split_indx
            z_row = z_scores.iloc[sig_row]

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
                entry_signal = pair_log.loc[name_key, "entry_signal"]
                exit_z = (((close_arr[sig_row, ticker_col[ticker_x]] - entry_alpha - entry_beta*close_arr[sig_row, ticker_col[ticker_y]])/(1+entry_beta))-entry_mean_spread)/entry_standard_deviation if settings.freeze_at_trade else z_score
                if entry_signal == 1 and exit_z < settings.z_score_exit:
                    log_exit((ticker_x, ticker_y), "reversion", fill_price, today)
                    closed_today.append((ticker_x,ticker_y))
                elif entry_signal == -1 and exit_z > -settings.z_score_exit:
                    log_exit((ticker_x, ticker_y), "reversion", fill_price, today)
                    closed_today.append((ticker_x, ticker_y))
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
                if hedge_ratio < settings.min_max_hedgeratio[0] or hedge_ratio > settings.min_max_hedgeratio[1]:
                    continue
                if abs(z_score) > max_z_score:
                    continue

                #long ticker_y, short ticker_x
                if z_score > z_score_threshold:
                    open_pairs[(ticker_x,ticker_y)] = signal_date
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "open"] = True
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "reason"] = None
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_alpha"] = alpha_arr[sig_row, col]
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_beta"] = hedge_ratio
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_standard_deviation"] = std_arr[sig_row, col]
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_mean_spread"] = mean_arr[sig_row, col]
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_signal"] = 1
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_px_x"] = fill_price.at[ticker_x]
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_px_y"] = fill_price.at[ticker_y]
                    for filter_type in order_of_filters.keys():
                        pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), filter_type] = (ticker_x,ticker_y) in filter_dict[filter_type]
                    for ranking_type in order_of_rankings.keys():
                        pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "rank_" + ranking_type] =  ranking_dict[ranking_type].get((ticker_x, ticker_y), np.nan)

                    #long ticker_x, short ticker_y
                elif z_score < -z_score_threshold:
                    open_pairs[(ticker_x,ticker_y)] = signal_date
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "open"] = True
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "reason"] = None
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_alpha"] = alpha_arr[sig_row, col]
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_beta"] = beta_arr[sig_row, col]
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_standard_deviation"] = std_arr[sig_row, col]
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_mean_spread"] = mean_arr[sig_row, col]
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_signal"] = -1
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_px_x"] = fill_price.at[ticker_x]
                    pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "entry_px_y"] = fill_price.at[ticker_y]
                    for filter_type in order_of_filters.keys():
                        pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), filter_type] = (ticker_x,ticker_y) in filter_dict[filter_type]
                    for ranking_type in order_of_rankings.keys():
                        pair_log.loc[ticker_x+ticker_y+str(open_pairs[ticker_x,ticker_y]), "rank_" + ranking_type] =  ranking_dict[ranking_type].get((ticker_x, ticker_y), np.nan)

        print(pair_log)
        pair_log.to_csv("filter_data.csv")

    else:
        raise Exception(f"Unkown calculation type: '{settings.calculation_type}' - expected 'ablation', 'sensitivty', or 'backtest'")
