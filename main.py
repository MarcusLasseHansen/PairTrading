import numpy as np
import pandas as pd
import json

from modules.backtest import portfolio, sharpe_ratio
from modules.data import download_data, get_data, download_rates, get_rates, download_benchmarks, get_benchmarks
from modules.z_score import get_trade_data
from modules.find_pairs import find_pairs
from settings import Settings


#In a function in case we want to do a parameter sweep
def start_loop(close_data_raw, open_data_raw, volume_data,
               close_data, settings, dates):
    train_time = settings.train_time
    init_time = settings.init_time
    pair_find_period = settings.pair_find_period

    ibkr_rates, risk_free_rates = get_rates(dates[init_time+pair_find_period:], settings)
    benchmark_prices = get_benchmarks(dates[init_time+pair_find_period:], settings)

    hashable_tickers = frozenset((k, tuple(v)) for k, v in settings.tickers.items())
    if settings.method == "Kalman":
        z_scores, betas, spreads, alphas, spread_means, spread_stds = get_trade_data(close_data, hashable_tickers ,train_time=train_time,init_time=init_time,backtest_type="kalman_basic",z_score_method = settings.kalman_z_score_method, a=settings.kalman_a)
    elif settings.method == "rolling_OLS":
        z_scores, betas, spreads, alphas, spread_means, spread_stds = get_trade_data(close_data, hashable_tickers ,train_time=train_time,init_time=init_time,backtest_type="rolling_ols",z_score_method = settings.kalman_z_score_method)
    else:
        raise Exception(f"Unkown z-score method: '{settings.method}' - expected 'rolling_OLS' or 'Kalman'")

    trade_portfolio = portfolio(dates[init_time+pair_find_period:],
                                ibkr_rates, risk_free_rates, benchmark_prices, settings)
    new_pairs = {}
    retest_time = settings.retest_time
    z_score_threshold = settings.z_score_threshold
    max_z_score = settings.maximum_z_score
    for split_indx in range(init_time+pair_find_period, len(dates)):
        today = dates[split_indx]
        last_close = close_data_raw.iloc[split_indx - 1]
        if settings.buy_delay:
            signal_date, fill_price = dates[split_indx - 1], open_data_raw.iloc[split_indx]
        else:
            signal_date, fill_price = today, close_data_raw.iloc[split_indx]

        trade_portfolio.update_interest(last_close, today)
        trade_portfolio.stop_loss(signal_date,
                                  close_data_raw.loc[signal_date],
                                  today,
                                  fill_price,
                                  dates,
                                  z_scores.loc[signal_date],
                                  close_data.loc[signal_date])
        trade_portfolio.update_blocked_pairs(z_scores.loc[signal_date])
        if (split_indx - init_time - pair_find_period) % retest_time == 0:
            new_pairs = find_pairs(close_data[split_indx-pair_find_period:split_indx],
                                   close_data_raw[split_indx-pair_find_period:split_indx],
                                   volume_data.iloc[split_indx-pair_find_period:split_indx],
                                   settings,
                                   spreads.iloc[split_indx-pair_find_period:split_indx],
                                   z_scores.iloc[split_indx-pair_find_period:split_indx],
                                   betas.iloc[split_indx-pair_find_period:split_indx]
                                   )
        for (ticker_x, ticker_y), pos in list(trade_portfolio.positions.items()):
            z_score = z_scores.at[signal_date, (ticker_x,ticker_y)]
            exit_z = (((close_data.at[signal_date, ticker_x] - pos.entry_alpha - pos.entry_beta*close_data.at[signal_date, ticker_y])/(1+pos.entry_beta))-pos.entry_mean_spread)/pos.entry_standard_deviation if settings.freeze_at_trade else z_score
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

        for ticker_x, ticker_y in new_pairs:
            open_tickers = {t for p in trade_portfolio.positions.values() for t in (p.long_ticker, p.short_ticker)}
            if ticker_x in open_tickers or ticker_y in open_tickers:
                continue
            if (ticker_x, ticker_y) in trade_portfolio.positions.keys():
                continue
            if (ticker_x, ticker_y) in trade_portfolio.blocked_pairs:
                continue
            if trade_portfolio.last_exit_signal_date.get((ticker_x, ticker_y)) ==  signal_date:
                continue
            z_score = z_scores.at[signal_date, (ticker_x,ticker_y)]
            hedge_ratio = betas.at[signal_date, (ticker_x,ticker_y)]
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
                                              alphas.at[signal_date, (ticker_x,ticker_y)],
                                              hedge_ratio,
                                              spread_stds.at[signal_date, (ticker_x,ticker_y)],
                                              spread_means.at[signal_date, (ticker_x,ticker_y)],
                                              z_score)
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
                                              alphas.at[signal_date, (ticker_x,ticker_y)],
                                              betas.at[signal_date, (ticker_x,ticker_y)],
                                              spread_stds.at[signal_date, (ticker_x,ticker_y)],
                                              spread_means.at[signal_date, (ticker_x,ticker_y)],
                                              z_score)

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
        trade_portfolio = start_loop(close_data_raw, open_data_raw, volume_data,
                                     close_data, settings, dates)

        trade_portfolio.print_metrics(settings.accrue_interest)

        print("Saving trades to trade_log.csv")
        trade_portfolio.trade_log_df().to_csv("trade_log.csv", index=False)
        trade_portfolio.plot()

    elif settings.calculation_type == "ablation":
        print("Running ablation table calculation, this might take a long time.")
        results = []
        def _run():
            config = {name: getattr(settings, name) for name in
                      ["freeze_at_trade", "io_filter", "near_size_filter", "hl_filter", "ret_corr", "hurst_filter", "hedge_ratio_stability_filter", "pair_ranking", "coint", "halflife_time_stoploss", "divergence_stop_loss"]}
            if settings.coint:
                config["fdr_method"], config["eg_coint_alpha"] = settings.fdr_method, settings.eg_coint_alpha
            try:
                trade_portfolio = start_loop(close_data_raw, open_data_raw, volume_data, close_data, settings, dates)
                results.append({"settings": config, "metrics": sharpe_ratio(trade_portfolio.equity_curve.pct_change(),trade_portfolio.risk_free_rates)})
            except Exception as e:
                results.append({"settings": config, "error": f"{type(e).__name__}: {e}"})
            print(f"Finished run {len(results)}")
        try:
            for freeze_at_trade in [True, False]:
                for io_filter in [True, False]:
                    for near_size_filter in [True, False]:
                        for hl_filter in [True, False]:
                            for ret_corr in [True, False]:
                                for hurst_filter in [True, False]:
                                    for hedge_ratio_stability_filter in [True, False]:
                                        for pair_ranking in ["min_spread_movement", "zero_crossings", "pvalue", "expt_profit", "hurst_exp"]:
                                            for coint in [True, False]:
                                                for halflife_time_stoploss in [True, False]:
                                                    for divergence_stop_loss in [True, False]:
                                                        settings.freeze_at_trade = freeze_at_trade
                                                        settings.io_filter = io_filter
                                                        settings.near_size_filter = near_size_filter
                                                        settings.hl_filter = hl_filter
                                                        settings.ret_corr = ret_corr
                                                        settings.hurst_filter = hurst_filter
                                                        settings.hedge_ratio_stability_filter = hedge_ratio_stability_filter
                                                        settings.pair_ranking = pair_ranking
                                                        settings.coint = coint
                                                        settings.halflife_time_stoploss = halflife_time_stoploss
                                                        settings.divergence_stop_loss = divergence_stop_loss
                                                        if coint:
                                                            for fdr_method in ["OFF", "BH", "BY"]:
                                                                settings.fdr_method = fdr_method
                                                                if fdr_method == "OFF":
                                                                    settings.eg_coint_alpha = 0.05
                                                                else:
                                                                    settings.eg_coint_alpha = 0.15
                                                                _run()
                                                        else:
                                                            if pair_ranking == "pvalue":
                                                                continue
                                                            _run()
        finally:
            with open("ablation.json", "w") as f:
                json.dump(results, f, indent=2)
            print(f"Saved {len(results)} runs to ablation.json")

    else:
        raise Exception(f"Unkown calculation type: '{settings.calculation_type}' - expected 'ablation', 'sensitivty', or 'backtest'g")
