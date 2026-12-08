import pandas as pd
import numpy as np
from statsmodels.api import OLS, add_constant


def calc_half_life(ticker_data, spreads, pairs):
    """
    NOT UP TO DATE, FIX LATER TODO

    Estimate the half-lifes of spreads in ticker-universe.

    Calculate estimated half-life of the spreads under the assumption
    that the spreads are AR(1). The hedge-ratios are constructed from a
    OLS, and the adjustment coefficient lambda for the Kendall
    small-sample bias correction is estimated from the spreads differenced.

    Notes
    ----------
    Needs long windows to be accurate, in my testing atleast 200 observations.
           Ideally 500 observations, however the dynamics of the spread has probably
           changed drastically by then.

    Parameters
    ----------
       ticker_data : Pandas.Dataframe
          Alligned ticker prices (log or raw) with one ticker per column.
    Returns
    ----------
       Pandas.DataFrame
          Estimated half-lifes of the pair-wise spreads, estimates
          are stored in the upper triangel of the matrix in accordance
          with the rest of this script.
    """
    cols = list(ticker_data.columns)
    results = pd.DataFrame( columns = cols
                          , index   = cols
                          )

    #This could be sped up substantially, but for now it's fast enough
    #Potentially use the spreads from the z-score calculation.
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
