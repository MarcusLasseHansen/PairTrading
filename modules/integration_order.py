import pandas as pd
import numpy as np
import warnings
from joblib import Memory
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

#supress warning about data being very strongly non-stationary or stationary
warnings.filterwarnings("ignore", category=InterpolationWarning)

memory = Memory("./cache", verbose=0)

@memory.cache
def check_integration_order(ticker_data):
    out = pd.Series(np.nan, index=ticker_data.columns)
    results = []
    for ticker in ticker_data.columns:
        series = ticker_data[ticker].dropna()
        diff_series = series.diff().dropna()
        temp_res = {"ticker"    : ticker,
                    "n"         : len(series),
                    "adf_series" : None,
                    "kpss_series": None,
                    "adf_diff"  : None,
                    "kpss_diff" : None}
        if len(series) >= 30 and series.std() > 0: # if the tests have any strenght at all
            temp_res["adf_series"] = adfuller( series
                                             , regression="ct"
                                             , autolag="AIC"
                                             , result_object=False
                                             ) [1] < 0.05
            temp_res["kpss_series"] = kpss( series
                                          , regression="ct"
                                          , nlags="auto"
                                          , result_object=False
                                          ) [1] < 0.05
            temp_res["adf_diff"] = adfuller( diff_series
                                           , regression="c"
                                           , autolag="AIC"
                                           , result_object=False
                                            ) [1] < 0.05
            temp_res["kpss_diff"] = kpss( diff_series
                                        , regression="c"
                                        , nlags="auto"
                                        , result_object=False
                                        ) [1] < 0.05
        results.append(temp_res)
    results = pd.DataFrame(results).set_index("ticker")

    for ticker, dat in results.iterrows():
        series_stationary = dat.adf_series and not dat.kpss_series
        series_unit_root = (not dat.adf_series) and dat.kpss_series
        diff_stationary = dat.adf_diff and not dat.kpss_diff
        diff_unit_root = (not dat.adf_diff) and dat.kpss_diff
        if series_stationary:
            out[ticker] = 0.0
        elif series_unit_root and diff_stationary:
            out[ticker] = 1.0
        elif series_unit_root and diff_unit_root:
            out[ticker] = 2.0

    return out
