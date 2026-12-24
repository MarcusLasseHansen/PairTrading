import numpy as np
from modules.engine import start_main_loop

def run(settings, close_data_raw, open_data_raw, dollar_volume_data):
    close_data = np.log(close_data_raw)
    dates = close_data_raw.index
    trade_portfolio = start_main_loop(close_data_raw, open_data_raw, dollar_volume_data,
                                      close_data, settings, dates)
    trade_portfolio.print_metrics(settings.accrue_interest)
    print("Saving trades to trade_log.csv")
    trade_portfolio.trade_log_df().to_csv("trade_log.csv", index=False)
    trade_portfolio.plot()
