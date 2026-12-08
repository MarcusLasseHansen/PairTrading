import pandas as pd
import numpy as np
import sys
from statsmodels.tsa.stattools import coint
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.vector_ar.vecm import coint_johansen
import warnings

def calc_coint(ticker_data, settings, a_pairs = None):
    """
    Calculate the pairwise cointegration of ticker universe using Engle-Granger or Johansen

    Since Engle-Granger is not symmetric a single direction of testing is chosen.
    this direction is kept consistent throughout the entire script. Since we are
    testing many pairs this is slow, it could definitly be sped up, but for now it's
    not worth it. The p-values practically needs false discovery control, which is
    handled by significant_pairs().

    Parameters
    ----------
       ticker_data : Pandas.Dataframe
          Alligned ticker prices (log or raw) with one ticker per column.
       method : str
          "eg" or "johan" to decide what test to use
       a_pairs : list(tuples)
          list of tulpes with pair names to be tested (ticker_x, ticker_y)
    Returns
    ----------
       Pandas.DataFrame
          Upper traingular matrix of cointegration p-values.
    """
    method = settings.coint_method
    cols = ticker_data.columns
    if a_pairs is None:
        pairs = [(x, y) for i, x in enumerate(list(cols)) for y in list(cols)[i+1:]]
    else:
        pairs = a_pairs
    results = pd.DataFrame(columns=cols, index=cols)
    for ticker_x, ticker_y in pairs:
        if method == "eg":
            results.at[ticker_x, ticker_y] = coint(ticker_data[ticker_x], ticker_data[ticker_y])[1]
        elif method == "johan":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
                res = coint_johansen(np.column_stack([ticker_data[ticker_x], ticker_data[ticker_y]]), 0, 1)
            if np.abs(np.imag(res.eig)).max() > 1e-10:
                results.at[ticker_x, ticker_y] = np.nan
                continue
            crit = res.cvt[0]   # crit = [90%, 95%, 99%]
            results.at[ticker_x, ticker_y] = res.lr1[0] / crit[settings.johan_coint_alpha] #Above one and it is cointegrated (statistically)
        else:
            import sys
            print(f"Could not find cointegration method {method}")
            sys.exit()
    return results

def significant_pairs(coint_df, settings):
    """
    Select pairs that are signifcant under the chosen FDR method

    Parameters
    ----------
       coint_df : Pandas.DataFrame
          Upper triagnular matrix of p-values from calc_coint
       pval_target : float
          target p-value cutoff
       method: str - "OFF", "BH", or "BY"

    Returns
    ----------
       list(tuple(str,str))
          Significant pairs (ticker_x, ticker_y) not sorted!
    """
    method = settings.fdr_method
    if not method in ["OFF", "BH", "BY"]:
        print("FDR method chosen for coint is wrong: ", method)
        import sys
        sys.exit()
    if method != "OFF" and settings.coint_method == "johan":
        import sys
        print("FDR is not able to be used with johansen cointegration tests, please use engle-granger setting: coint_method = 'eg'")
        sys.exit()
    cols = list(coint_df.columns)
    if settings.coint_method == "johan":
        return [(ticker_x, ticker_y) for i, ticker_x in enumerate(cols) for ticker_y in cols[i+1:] if coint_df.at[ticker_x, ticker_y] > 1]
    pval_target = settings.eg_coint_alpha
    pairs = [(ticker_x, ticker_y) for i, ticker_x in enumerate(cols) for ticker_y in cols[i+1:] if pd.notna(coint_df.at[ticker_x, ticker_y])]
    if len(pairs) == 0:
        return []
    p_values = np.array([coint_df.at[pair] for pair in pairs])
    if method == "OFF":
        reject = p_values <= pval_target
    else:
        if method == "BH":
            real_method = "fdr_bh"
        else:
            real_method = "fdr_by"
        reject = multipletests(p_values, alpha=pval_target, method=real_method)[0]
    return [pair for pair, significant in zip(pairs, reject) if significant]
