import numpy as np
import pandas as pd
from modules.engine import start_main_loop
from dataclasses import replace
from statsmodels.api import OLS

def run(settings, close_data_raw, open_data_raw, volume_data):
    original = replace(settings)
    close_data = np.log(close_data_raw)
    dates = close_data_raw.index

    def daily_pnl_hac(trade_portfolio):
        # really sketchy way of doing newey west t-stat estimation
        # finds the mean by: y_t = \beta * 1 +\epsilon
        # then tests against the null hyptothesis of: \beta = 0
        daily_pnl = trade_portfolio.equity_no_int_curve.diff().dropna()
        if len(daily_pnl) < 2 or daily_pnl.std() == 0: return (np.nan, np.nan)
        lags = int(4 * (len(daily_pnl) / 100) ** (2 / 9))
        fit = OLS(daily_pnl.to_numpy(), np.ones(len(daily_pnl))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        return fit.tvalues[0], fit.pvalues[0]

    times = [960, 731, 557, 424, 323, 246, 187, 143, 109, 83, 63]
    hyperparameters = [1.87e-6, 3.51e-6, 6.58e-6, 1.23e-5, 2.31e-5, 4.33e-5, 8.11e-5, 1.52e-4, 2.85e-4, 5.34e-4, 1.00e-3] # changes adaptability nonlinearly, therefore we do a nonlinear grid
    zs = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25]
    time_stop = [10, 30, 50, 70, 90, 110, 130, 150, 170, 190, 210, 230, 250]
    init_z_tval = pd.DataFrame(index = times)
    init_z_pval = pd.DataFrame(index = times)
    init_stop_tval = pd.DataFrame(index = times)
    init_stop_pval = pd.DataFrame(index = times)
    a_z_tval = pd.DataFrame(index = hyperparameters)
    a_z_pval = pd.DataFrame(index = hyperparameters)
    a_stop_tval = pd.DataFrame(index = hyperparameters)
    a_stop_pval = pd.DataFrame(index = hyperparameters)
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
            tval, pval = daily_pnl_hac(trade_portfolio)
            init_z_tval.loc[_init_time, _z] = tval
            init_z_pval.loc[_init_time, _z] = pval
            init_z_trades.loc[_init_time, _z] = len(trade_portfolio.trade_log)
        print(f"{indx+1}/{len(times)}")
    print("init_z")
    print(init_z_tval)
    init_z_tval.to_csv("init_z.csv")
    init_z_pval.to_csv("init_z_pval.csv")
    init_z_trades.to_csv("init_z_trades.csv")
    settings = replace(original)
    settings.method = "rolling_OLS"
    print("time v stop")
    for indx,_init_time in enumerate(times):
        for _stop in time_stop:
            settings.init_time = _init_time
            settings.abs_time_max_days = _stop
            trade_portfolio = start_main_loop(close_data_raw, open_data_raw, volume_data,
                                              close_data, settings, dates)
            tval, pval = daily_pnl_hac(trade_portfolio)
            init_stop_tval.loc[_init_time, _stop] = tval
            init_stop_pval.loc[_init_time, _stop] = pval
            init_stop_trades.loc[_init_time, _stop] = len(trade_portfolio.trade_log)
        print(f"{indx+1}/{len(times)}")
    print("init_stop")
    print(init_stop_tval)
    init_stop_tval.to_csv("init_stop.csv")
    init_stop_pval.to_csv("init_stop_pval.csv")
    init_stop_trades.to_csv("init_stop_trades.csv")
    settings = replace(original)
    settings.method = "Kalman"
    print("a v z")
    for indx,_a in enumerate(hyperparameters):
        for _z in zs:
            settings.kalman_a = _a
            settings.z_score_threshold = _z
            trade_portfolio = start_main_loop(close_data_raw, open_data_raw, volume_data,
                                              close_data, settings, dates)
            tval, pval = daily_pnl_hac(trade_portfolio)
            a_z_tval.loc[_a, _z] = tval
            a_z_pval.loc[_a, _z] = pval
            a_z_trades.loc[_a, _z] = len(trade_portfolio.trade_log)
        print(f"{indx+1}/{len(hyperparameters)}")
    print("a_z")
    print(a_z_tval)
    a_z_tval.to_csv("a_z.csv")
    a_z_pval.to_csv("a_z_pval.csv")
    a_z_trades.to_csv("a_z_trades.csv")
    settings = replace(original)
    settings.method = "Kalman"
    print("a v stop")
    for indx,_a in enumerate(hyperparameters):
        for _stop in time_stop:
            settings.kalman_a = _a
            settings.abs_time_max_days = _stop
            trade_portfolio = start_main_loop(close_data_raw, open_data_raw, volume_data,
                                              close_data, settings, dates)
            tval, pval = daily_pnl_hac(trade_portfolio)
            a_stop_tval.loc[_a, _stop] = tval
            a_stop_pval.loc[_a, _stop] = pval
            a_stop_trades.loc[_a, _stop] = len(trade_portfolio.trade_log)
        print(f"{indx+1}/{len(hyperparameters)}")
    print("a_stop")
    print(a_stop_tval)
    a_stop_tval.to_csv("a_stop.csv")
    a_stop_pval.to_csv("a_stop_pval.csv")
    a_stop_trades.to_csv("a_stop_trades.csv")
