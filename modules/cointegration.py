import pandas as pd
import numpy as np
from joblib import Parallel, delayed
from .cache import memory
from statsmodels.tsa.stattools import coint
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.vector_ar.vecm import coint_johansen
import warnings

#for parrallelization
def _coint_pair(x, y, method, johan_alpha):
    if method == "eg":
        return coint(x, y)[1]
    elif method == "johan":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
            res = coint_johansen(np.column_stack([x, y]), 0, 1)
        if np.abs(np.imag(res.eig)).max() > 1e-10:
            return np.nan
        crit_r0 = res.cvt[0][johan_alpha]
        crit_r1 = res.cvt[1][johan_alpha]
        if res.lr1[1] > crit_r1:
            return 0.0  # both series appear I(0)
        return res.lr1[0] / crit_r0
    else:
        raise Exception(f"Could not find cointegration method {method}")

@memory.cache
def calc_coint(ticker_data, method, johan_coint_alpha, a_pairs = None, n_threads = -1):
    cols = ticker_data.columns
    if a_pairs is None:
        pairs = [(x, y) for i, x in enumerate(list(cols)) for y in list(cols)[i+1:]]
    else:
        pairs = a_pairs
    results = pd.DataFrame(columns=cols, index=cols)
    values = Parallel(n_jobs=n_threads)(
        delayed(_coint_pair)(ticker_data[x].values, ticker_data[y].values,
                             method, johan_coint_alpha)
        for x, y in pairs
    )
    for (ticker_x, ticker_y), v in zip(pairs, values):
        results.at[ticker_x, ticker_y] = v
    return results

def significant_pairs(coint_df, settings):
    method = settings.fdr_method
    if not method in ["OFF", "BH", "BY"]:
        raise Exception("FDR method chosen for coint is wrong:", method)
    if method != "OFF" and settings.coint_method == "johan":
        raise Exception("FDR is not able to be used with johansen cointegration tests, please use engle-granger setting: coint_method = 'eg'")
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
