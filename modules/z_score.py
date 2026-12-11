import pandas as pd
import numpy as np
from joblib import Memory

memory = Memory("./cache", verbose=0)

##TODO fix all docstrings, they're all out of date

@memory.cache
def get_trade_data( close_data,
                    tickers_frozenset,
                    train_time=125,
                    backtest_type="kalman_basic",
                    z_score_method = "spread",
                    init_time=500,
                    a=1e-5
                  ):
    """
    TODO: Out of date, rewrite
    Generate a z-score, hedge ratio and spread for every pair of tickers.

    Parameters
    ----------
       close_data : pandas.DataFrame
          Aligned close prices, one column per ticker.
       tickers_frozenset : Frozenset
          Basically a hashable version of a dictionary
       train_time : int, default 125
          Look-back window, in rows, for the rolling mean and standard
          deviation used to turn the spread into a z-score. Only used by
          "rolling_ols".
       backtest_type : {"kalman_basic", "rolling_ols", "kalman_partial_coint"}
          Signal-generation method. "kalman_partial_coint" is a legacy
          option that does not yet match the partial-cointegration model
          described by Palomar. (i cannot make myself delete it, it took too much time)
       init_time : int, default 500
          For "rolling_ols", the look-back window used to
          estimate the hedge ratio. For the Kalman methods, the number of
          leading rows used to initialise the filter
       a : float, default 1e-5
          Kalman process-noise scale: the state random-walk variances are
          a times their OLS-implied values. Hand-picked across a wide
          range of data, with a holdout-period in mind.
          I do not recall the period in which it was picked, however it is before 2022
          Ignored by "rolling_ols".

    Returns
    -------
    pandas.DataFrame
       tuple(pandas.DataFrame, pandas.DataFrame, pandas.DataFrame)
          z-scores, hedge ratios and spreads. Each is indexed like
          close_data_y), rows inside the init period are NaNs.
    """
    tickers = dict(tickers_frozenset)
    if backtest_type == "kalman_basic":  #baseline kalman
        result = []
        for bucket in tickers.values():
             result.append(kalman_filter(backtest_type, z_score_method, close_data[[ticker for ticker in close_data.columns if ticker in bucket]], init_time, a))
        return tuple(pd.concat(dfs, axis=1) for dfs in zip(*result))

    # Currently not up to date, should be fixed to match initiallitterature
    elif backtest_type == "kalman_partial_coint":  #partial coint as described by Palomar
        return kalman_filter(backtest_type, z_score_method, close_data, init_time, a)
    elif backtest_type == "rolling_ols":  #standard z-score generation strategy
        return rolling_ols(close_data, train_time, init_time)
    else:
        raise Exception("gen_signals backtest_type not appropriately defined")

def define_filter_variables(filter_type, init_time, a, y1, y2):
    ols_time = init_time
    y1_nomean = (y1.iloc[:ols_time] - (y1.iloc[:ols_time]).mean())
    y2_nomean = (y2.iloc[:ols_time] - (y2.iloc[:ols_time]).mean())
    gamma_ls = (y2_nomean.dot(y1_nomean)) / (y2_nomean.dot(y2_nomean))
    mu_ls = ((pd.Series(np.ones(ols_time), index=y1_nomean.index
                        ).dot(y1.iloc[:ols_time]-gamma_ls*y2.iloc[:ols_time]))
             / ols_time)
    eps_ls = y1.iloc[:init_time] - mu_ls - y2.iloc[:init_time]*gamma_ls
    var_mu = a * np.var(eps_ls, ddof=1)
    var_gamma = a * (np.var(eps_ls, ddof=1)/np.var(y2.iloc[:init_time], ddof=1))
    var_eps = np.var(eps_ls, ddof=1)

    #mu and gamma are assumed independent variables
    if filter_type == "kalman_basic":
        Z = np.array([[1.0, 0.0]])
        state = np.array([[mu_ls], [gamma_ls]])

        T = np.eye(2)  #Transition matrix

        R = np.array([[var_eps]])  #measurement noise covariance matrix
        #x = y2.iloc[:init_time].to_numpy()
        #P = np.array([[var_eps / init_time, 0.0],
        #              [0.0, var_eps / np.sum((x - x.mean())**2)]])
        P = np.array([[var_eps / init_time, 0.0],
                      [0.0, var_eps / (init_time * np.var(y2.iloc[:init_time], ddof=1))]])  #State covariance matrix
        Q = np.array([[var_mu, 0.0],
                      [0.0 ,var_gamma]])#  process noise matrix

    elif filter_type == "kalman_partial_coint":
        Z = np.array([[1.0, 0.0, 1.0]])
        state = np.array([[mu_ls], [gamma_ls], [eps_ls.iloc[-1]]])

        rho = 0.0
        if np.dot(eps_ls.iloc[:-1], eps_ls.iloc[:-1]) > 0.0:
            rho = np.clip(np.dot(eps_ls.iloc[:-1], eps_ls.iloc[1:]) / np.dot(eps_ls.iloc[:-1], eps_ls.iloc[:-1]), -0.995, 0.995)
        e = eps_ls.to_numpy()
        q_eps = np.var(e[1:] - rho*e[:-1], ddof=1)

        T = np.array([[1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0],
                      [0.0, 0.0, rho]])  #Transition matrix

        R = np.array([[0.0]])  #measurement noise covariance matrix
        P = np.array([[var_eps/init_time, 0.0, 0.0],
                      [0.0, var_eps / (init_time * np.var(y2.iloc[:init_time], ddof=1)),0.0],
                      [0.0, 0.0, q_eps / (1.0-rho*rho)]])  #State covariance matrix
        Q = np.array([[var_mu, 0.0, 0.0],
                      [0.0, var_gamma, 0.0],
                      [0.0, 0.0, q_eps]])  #process noise matrix
    return state, Z, T, R, P, Q


def kalman_filter(filter_type, z_score_method, close_data, init_time, a):
    """
    Track a time-varying hedge ratio for every pair with a Kalman filter.

    Follows Prof. Daniel P. Palomar's book on portfolio optimization:
    https://portfoliooptimizationbook.com/book/15.6-kalman-pairs-trading.html

    Parameters
    ----------
       filter_type : str - either "kalman_basic" or "kalman_partial_coint"
          State-space model to use.
       close_data : pandas.DataFrame
          Aligned close prices, one column per ticker.
       init_time : int
          Number of rows used to initialise the filter.
       a : float
          Process-noise scale - see get_trade_data.

    Returns
    -------
       tuple(pandas.DataFrame, pandas.DataFrame, pandas.DataFrame)
          Pairwise results in the format described in get_trade_data.
    """
    pairs = [(x, y) for i, x in enumerate(list(close_data.columns)) for y in list(close_data.columns)[i+1:]]
    index = close_data.index
    n_index, n_pairs = len(index), len(pairs)

    filter_size = 3
    if filter_type == "kalman_basic":
        filter_size = 2
    y1_full = np.empty((n_index, n_pairs))
    y2_full = np.empty((n_index, n_pairs))
    state  = np.empty((n_pairs, filter_size, 1))
    Z      = np.empty((n_pairs, 1, filter_size))
    T      = np.empty((n_pairs, filter_size, filter_size))
    R      = np.empty((n_pairs, 1, 1))
    P      = np.empty((n_pairs, filter_size, filter_size))
    Q      = np.empty((n_pairs, filter_size, filter_size))
    for j, (ticker_x, ticker_y) in enumerate(pairs):
        y1 = close_data[ticker_x]
        c = close_data[ticker_y].iloc[:init_time].mean()
        y2 = close_data[ticker_y]
        #y2 = close_data[ticker_y] - c #idk man
        y1_full[:, j] = y1.to_numpy()
        y2_full[:, j] = y2.to_numpy()
        state[j], Z[j], T[j], R[j], P[j], Q[j] = define_filter_variables(filter_type, init_time, a, y1, y2)
    I = np.eye(filter_size)
    transpose = lambda m: np.swapaxes(m, -1, -2) #Need to do this isntead of np.transpose for vectorized calculations due to their shape
    T_t = transpose(T)

    spreads = np.full((n_index, n_pairs), np.nan)
    errors = np.full((n_index, n_pairs), np.nan)
    betas = np.full((n_index, n_pairs), np.nan)
    alphas = np.full((n_index, n_pairs), np.nan)
    for date_indx in range(n_index):
        y1_t = y1_full[date_indx]
        y2_t = y2_full[date_indx]
        Z[:, 0, 1] = y2_t

        state_pred = T @ state
        P_pred = T @ P @ T_t + Q

        spreads[date_indx] = (1.0 / (1.0 + state_pred[:, 1, 0])) * (y1_t - state_pred[:, 1, 0] * y2_t - state_pred[:, 0, 0])
        if date_indx >= init_time:
            betas[date_indx] = state_pred[:, 1, 0] #note: using predicted gamma
            alphas[date_indx] = state_pred[:, 0, 0]
        errors[date_indx] = (y1_t[:, None, None] - Z @ state_pred)[:, 0, 0]

        #Updates
        Z_t = transpose(Z)
        K = P_pred @ Z_t @ np.linalg.inv(Z @ P_pred @ Z_t + R)
        state = state_pred + K @ (y1_t[:, None, None] - Z @ state_pred)
        P = (I - K @ Z) @ P_pred @ transpose(I - K @ Z) + K @ R @ transpose(K)

    betas, alphas, spreads, errors = tuple(pd.DataFrame(matrix,
                                                       index=close_data.index,
                                                       columns=pd.MultiIndex.from_tuples(pairs)
                                                       )
                                          for matrix in [betas, alphas, spreads, errors]
                                          )
    #Originally Palomar suggests using Chan's e / sqrt(Q*t) to normalize the z-score
    #However, Qt approximates to R as P decreases over time, which would measure the current
    #dates forecast error in units of the initial period's volatility. This ofcourse makes no sense.
    #The z-score is instead the forecast error over its rolling standard deviation.
    if z_score_method == "innovation":
        error_stds = errors.rolling(init_time).std().shift(1)
        z_scores = errors / error_stds
        #The spread is e/(1+beta). Mean = 0 and std = error_std/(1+beta) result in z_score=e/error_std
        spread_means = pd.DataFrame(0.0, index=errors.index, columns=errors.columns)
        spread_stds = error_stds / (1.0 + betas)
    elif z_score_method == "spread":
        spread_means = spreads.rolling(init_time).mean().shift(1)
        spread_stds = spreads.rolling(init_time).std().shift(1)
        z_scores = (spreads - spread_means) / spread_stds
    else:
        raise Exception(f"Not properly picked z_score calculation method for kalman filter: {z_score_method}")

    #remove warmup signals (we don't want to trade them)
    for df in (z_scores, spreads, alphas, spread_means, spread_stds):
        df.iloc[:init_time] = np.nan
    return z_scores, betas, spreads, alphas, spread_means, spread_stds

def rolling_ols(close_data, z_score_window, ols_window):
    """
    Estimate hedge ratios and z-scores for every pair with rolling OLS.
    For a pair (ticker_x, ticker_y), the hedge ratio at row t comes from an OLS
    fit of price_x on price_y over rows t - ols_window to
    t - 1. The spread at t uses that fit and the prices at t. The z-score is the spread
    standardised by its rolling mean and sample standard deviation over
    the last z_score_window rows, including t.

    Parameters
    ----------
       close_data : pandas.DataFrame
          Aligned close prices, one column per ticker.
       z_score_window : int
          Look-back window for the spreads mean and standard
          deviation.
       ols_window : int
          Look-back window for the hedge-ratio regression.
    Returns
    -------
       tuple(pandas.DataFrame, pandas.DataFrame, pandas.DataFrame)
          Pairwise results in the format described in get_trade_data.
    """
    pairs = [(x, y) for i, x in enumerate(list(close_data.columns)) for y in list(close_data.columns)[i+1:]]
    roll = close_data.rolling(ols_window)
    means = roll.mean().shift(1)
    vars  = roll.var().shift(1)

    #Note: Was done before with just statmodels OLS, but it was way too slow.
    #      This vectorization trick and closed form OLS was needed for proper
    #      compute times.
    betas = np.full((len(close_data), len(pairs)), np.nan)
    alphas = np.full((len(close_data), len(pairs)), np.nan)
    spreads = np.full((len(close_data), len(pairs)), np.nan)
    for indx, (ticker_x, ticker_y) in enumerate(pairs):
        x = close_data[ticker_x]
        y = close_data[ticker_y]
        beta = x.rolling(ols_window).cov(y).shift(1) / vars[ticker_y]
        alpha = means[ticker_x] - beta * means[ticker_y]
        betas[:, indx] = beta.to_numpy()
        alphas[:, indx] = alpha.to_numpy()
        spreads[:, indx] = ((x - alpha - beta * y) / (1 + beta)).to_numpy()

    cols = pd.MultiIndex.from_tuples(pairs)
    betas = pd.DataFrame(betas, index=close_data.index, columns=cols)
    alphas = pd.DataFrame(alphas, index=close_data.index, columns=cols)
    spreads = pd.DataFrame(spreads, index=close_data.index, columns=cols)
    spread_means = spreads.rolling(z_score_window).mean().shift(1)
    spread_stds = spreads.rolling(z_score_window).std().shift(1)
    z_scores = (spreads - spread_means) / spread_stds
    return z_scores, betas, spreads, alphas, spread_means, spread_stds
