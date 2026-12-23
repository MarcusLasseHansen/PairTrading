import pandas as pd
import numpy as np
from statsmodels.api import OLS, add_constant


def calc_half_life(ticker_data, spreads, pairs):
    cols = list(ticker_data.columns)
    results = pd.DataFrame( columns = cols
                          , index   = cols
                          )

    #This could be sped up substantially, but for now it's fast enough
    for ticker_x, ticker_y in pairs:
        spread = spreads[(ticker_x, ticker_y)].dropna()
        if len(spread) < 200:
            continue
        lam = OLS(
            spread.diff().iloc[1:],
            add_constant(spread.shift(1).iloc[1:]),
        ).fit().params.iloc[1]
        lam += (4 + 3 * lam) / (len(spread) - 1)
        results.at[ticker_x, ticker_y] = np.log(0.5) / np.log(1+lam) if -1 < lam < 0 else np.nan

    return results
