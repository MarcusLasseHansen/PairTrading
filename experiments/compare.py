import numpy as np
import matplotlib.pyplot as plt
from modules.engine import start_main_loop

def run(settings, close_data_raw, open_data_raw, volume_data):
    close_data = np.log(close_data_raw)
    dates = close_data_raw.index

    settings.method = "rolling_OLS"
    settings.hurst_limit = 0.40
    rolling_ols_portfolio = start_main_loop(close_data_raw, open_data_raw, volume_data,
                                     close_data, settings, dates)
    settings.method = "Kalman"
    settings.init_time = 504
    settings.hurst_limit = 0.20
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
