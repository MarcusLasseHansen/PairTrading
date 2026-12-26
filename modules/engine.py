import pandas as pd

from .backtest import Portfolio
from .cache import memory
from .data import get_benchmarks, get_rates
from .find_pairs import find_pairs
from .trading_rules import EntryGate, entry_signal, frozen_z, should_exit
from .z_score import get_trade_data


@memory.cache
def start_main_loop(close_data_raw, open_data_raw, dollar_volume_data,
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

    trade_portfolio = Portfolio(dates[start_time:],
                                ibkr_rates, risk_free_rates, benchmark_prices, settings)
    retest_time = settings.retest_time
    z_score_threshold = settings.z_score_threshold
    max_z_score = settings.maximum_z_score
    gate = EntryGate(z_arr.shape[1], z_score_threshold, initial_z=z_arr[start_time - 1 if settings.buy_delay else start_time])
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

        trade_portfolio.update_interest(last_close, today)
        for (ticker_x, ticker_y), pos in list(trade_portfolio.positions.items()):
            z_score = z_arr[sig_row, pair_col[(ticker_x, ticker_y)]]
            exit_z = frozen_z(close_arr[sig_row, ticker_col[ticker_x]], close_arr[sig_row, ticker_col[ticker_y]],
                              pos.entry_alpha, pos.entry_beta,
                              pos.entry_mean_spread, pos.entry_standard_deviation
                              ) if settings.freeze_at_trade else z_score
            if should_exit(pos.entry_signal, exit_z, settings.z_score_exit):
                trade_portfolio.close_position((ticker_x, ticker_y),
                                               fill_price,
                                               signal_date,
                                               today,
                                               exit_z=exit_z)
        stopped = trade_portfolio.stop_loss(signal_date,
                                  close_data_raw.loc[signal_date],
                                  today,
                                  fill_price,
                                  dates,
                                  z_row,
                                  close_data.iloc[sig_row])
        gate.reset([pair_col[p] for p in stopped])
        if (split_indx - start_time) % retest_time == 0:
            new_pairs = find_pairs(close_data[split_indx-pair_find_period:split_indx],
                                   close_data_raw[split_indx-pair_find_period:split_indx],
                                   dollar_volume_data.iloc[split_indx-pair_find_period:split_indx],
                                   settings,
                                   spreads.iloc[split_indx-pair_find_period:split_indx],
                                   z_scores.iloc[split_indx-pair_find_period:split_indx],
                                   betas.iloc[split_indx-pair_find_period:split_indx]
                                   )
            if new_pairs and settings.max_ranking_score < 1.0:
                n_pairs = len(new_pairs)
                new_pairs = {p: v for i, (p, v) in enumerate(new_pairs.items()) if i / n_pairs <= settings.max_ranking_score}

        if settings.rebalance_drift:
            trade_portfolio.rebalance(fill_price, betas.loc[signal_date])
        open_tickers = {t for p in trade_portfolio.positions.values() for t in (p.long_ticker, p.short_ticker)}
        for ticker_x, ticker_y in new_pairs:
            if ticker_x in open_tickers or ticker_y in open_tickers: # So we don't put all of our money in one stock
                continue
            if (ticker_x, ticker_y) in trade_portfolio.positions.keys():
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

            signal = entry_signal(z_score, z_score_threshold)
            if signal == 0:
                continue
            if signal == 1:
                long_ticker, short_ticker, beta = ticker_y, ticker_x, 1 / hedge_ratio
            else:
                long_ticker, short_ticker, beta = ticker_x, ticker_y, hedge_ratio
            trade_portfolio.open_position((ticker_x, ticker_y), long_ticker, short_ticker, beta,
                                          signal_date, today, fill_price, last_close, signal,
                                          new_pairs[(ticker_x, ticker_y)], alpha_arr[sig_row, col],
                                          hedge_ratio, std_arr[sig_row, col], mean_arr[sig_row, col],
                                          z_score)
            open_tickers = {t for p in trade_portfolio.positions.values() for t in (p.long_ticker, p.short_ticker)}
        trade_portfolio.record_metrics(today, close_data_raw.iloc[split_indx])
    return trade_portfolio
