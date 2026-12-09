import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
import os.path

from modules.backtest import portfolio
from modules.data import download_data, get_data, download_rates, get_rates, download_benchmarks, get_benchmarks
from modules.z_score import get_trade_data
from modules.find_pairs import find_pairs
from settings import Settings

if __name__ == "__main__":
    settings = Settings()
    download_data(settings)
    download_rates(settings)
    download_benchmarks(settings)
    close_data_raw, open_data_raw, volume_data = get_data()
    close_data = np.log(close_data_raw)
    train_time = settings.train_time
    init_time = settings.init_time
    if settings.method == "Kalman":
        z_scores, betas, spreads, alphas, spread_means, spread_stds = get_trade_data(close_data, settings.tickers,train_time=train_time,init_time=init_time,backtest_type="kalman_basic",z_score_method = settings.kalman_z_score_method)
    elif settings.method == "rolling_OLS":
        z_scores, betas, spreads, alphas, spread_means, spread_stds = get_trade_data(close_data, settings.tickers,train_time=train_time,init_time=init_time,backtest_type="rolling_ols",z_score_method = settings.kalman_z_score_method)
    else:
        import sys
        print(f"Unkown z-score method: '{settings.method}' - expected 'rolling_OLS' or 'Kalman'")
        sys.exit()
    retest_time = settings.retest_time
    pair_find_period = settings.pair_find_period
    z_score_threshold = settings.z_score_threshold
    max_z_score = settings.maximum_z_score

    dates = close_data_raw.index
    ibkr_rates, risk_free_rates = get_rates(dates[init_time+pair_find_period:], settings)
    benchmark_prices = get_benchmarks(dates[init_time+pair_find_period:], settings)
    trade_portfolio = portfolio(dates[init_time+pair_find_period:],
                                ibkr_rates, settings)
    new_pairs = {}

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
            z_score = z_scores.at[signal_date, (ticker_x,ticker_y)]
            hedge_ratio = betas.at[signal_date, (ticker_x,ticker_y)]
            if hedge_ratio < settings.min_max_hedgeratio[0] or hedge_ratio > settings.min_max_hedgeratio[1]:
                continue

            if trade_portfolio.positions.get((ticker_x,ticker_y)):
                continue
            if z_score > max_z_score:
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
    trade_portfolio.print_metrics(settings.accrue_interest, risk_free_rates, benchmark_prices)

    print("Saving trades to trade_log.csv")
    trade_portfolio.trade_log_df().to_csv("trade_log.csv", index=False)

    fig, ax = plt.subplots()
    ax.set_title("Equity curve")
    ax.minorticks_on()
    ax.grid(which="major", axis="both", linewidth=0.8, alpha=0.7)
    ax.grid(which="minor", axis="both", linewidth=0.5, alpha=0.3)
    ax.plot(trade_portfolio.equity_no_int_curve, label = "Strategy")
    ax.axhline(y=settings.initial_capital, color='r')
    ax.legend()
    plt.show()
    plt.close(fig)

    daily_risk_free = (1 + risk_free_rates) ** (1 / 252) - 1
    rf_curve = trade_portfolio.initial_capital * (1 + daily_risk_free.shift(1, fill_value=0)).cumprod()
    daily_benchmark = (1 + ibkr_rates) ** (1 / 252) - 1
    fig, ax = plt.subplots()
    ax.set_title("Equity curve")
    ax.minorticks_on()
    ax.grid(which="major", axis="both", linewidth=0.8, alpha=0.7)
    ax.grid(which="minor", axis="both", linewidth=0.5, alpha=0.3)
    ax.plot(trade_portfolio.equity_curve, label = "Strategy")
    ax.plot(rf_curve, label = "Risk free rate")
    ax.legend()
    plt.show()
    plt.close(fig)
