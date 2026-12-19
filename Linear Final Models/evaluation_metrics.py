import numpy as np
import pandas as pd

from scipy.stats import norm, anderson

import lifelines
from lifelines.utils import concordance_index
from lifelines.statistics import logrank_test

import matplotlib.pyplot as plt

# -------------------------------------- Residuals for Anderson-Darling test statistics --------------------------------------

def compute_randomized_residuals_censoring(H_y, delta, seed = 42):
    rng = np.random.default_rng(seed)
    H_y = np.asarray(H_y, dtype=np.float64).flatten()
    delta = np.asarray(delta).flatten()

    cdf_y = np.clip(-np.expm1(-H_y), 0.0, 1.0 - 1e-7)
    u = np.empty_like(cdf_y)

    event_mask = (delta == 1)
    cens_mask = (delta == 0)
    u[event_mask] = cdf_y[event_mask]
    n_censored = np.sum(cens_mask)
    if n_censored > 0:
        u[cens_mask] = rng.uniform(low=cdf_y[cens_mask], high=1.0, size=n_censored)

    u = np.clip(u, 1e-7, 1.0 - 1e-7)
    return norm.ppf(u)

def compute_randomized_residuals_interval(H_lo, H_hi, delta, seed=42):
    rng = np.random.default_rng(seed)

    H_lo = np.asarray(H_lo, dtype=np.float64).flatten()
    H_hi = np.asarray(H_hi, dtype=np.float64).flatten()
    delta = np.asarray(delta).flatten()

    cdf_lo = np.clip(-np.expm1(-H_lo), 0.0, 1.0 - 1e-7)
    cdf_hi = np.clip(-np.expm1(-H_hi), 0.0, 1.0 - 1e-7)

    u = np.empty_like(cdf_hi)
    event_mask = (delta == 1)
    cens_mask = (delta == 0)

    if np.any(event_mask):
        u[event_mask] = rng.uniform(low=cdf_lo[event_mask], high=cdf_hi[event_mask])
    if np.any(cens_mask):
        u[cens_mask] = rng.uniform(low=cdf_hi[cens_mask], high=1.0)

    u = np.clip(u, 1e-7, 1.0 - 1e-7)
    return norm.ppf(u)


    
# -------------------------------------- Hartman et al (2022) - LTRC C-index --------------------------------------
import rpy2.robjects as ro
from rpy2.robjects import numpy2ri
from rpy2.robjects.conversion import localconverter

# Compiles Cstat.cpp via Rcpp once per session
ro.r('source("../LTRC_Cindex_R/hartman_cindex.R", chdir = TRUE)')
_get_C_r = ro.globalenv["get_C"]

def hartman_c_index(y, entry, risk, delta, tau_a = 0.0, tau_d = None):
    """
    Calls Hartman et al.'s get_C() via R/Rcpp.
    risk: higher mean higher risk / shorter survival (-RMST if using).
    """
    y = np.asarray(y, dtype=np.float64).flatten()
    entry = np.asarray(entry, dtype=np.float64).flatten()
    risk = np.asarray(risk, dtype=np.float64).flatten()
    delta = np.asarray(delta, dtype=np.float64).flatten()

    if tau_d is None:
        tau_d = float(np.quantile(y, 0.95))

    with localconverter(ro.default_converter + numpy2ri.converter):
        res = np.asarray(_get_C_r(y, entry, risk, delta, float(tau_a), float(tau_d)))

    return {
        "naive": float(res[0]),
        "risk_set": float(res[1]),
        "ipw_trunc": float(res[2]),
        "ipw_ltrc": float(res[3]),
    }


# def get_model_metrics(model_results, train_set = False, tau_a = None, tau_d = None):
#     # If user want to evaluate the metrics over the train set instead, we proceed by replacing all test results by train ones
#     if(train_set):
#         # Copy dict to avoid overwriting original object
#         model_results = model_results.copy()
#         # Virtually replace all test data in the dictionaries to be training data
#         model_results["y_test"] = model_results["y_train"]
#         model_results["delta_test"] = model_results["delta_train"]
#         model_results["entry_test"] = model_results["entry_train"]
#         model_results["S_ts_test"] = model_results["S_ts_train"]
#         model_results["w_ts_test"] = model_results["w_ts_train"]
#         model_results["S_test"] = model_results["S_train"]
#         model_results["H_test"] = model_results["H_train"]

#     ts_grid = model_results["ts_grid"].flatten()
    
#     km_baseline = lifelines.KaplanMeierFitter()
#     km_baseline.fit(model_results["y_test"], model_results["delta_test"], entry = model_results["entry_test"])
#     km_t = km_baseline.survival_function_at_times(ts_grid)

#     # RMSE-KM
#     S_ts_marg_test = np.average( model_results["S_ts_test"], axis = 1, weights = model_results["w_ts_test"] )
#     rmse_km = float(np.sqrt(np.mean((km_t - S_ts_marg_test) ** 2)))

#     # Randomized Normalized Quantile Residuals (Dunn-Smyth-Li)
#     rand_resid_norm = compute_randomized_residuals_censoring( model_results["H_test"], model_results["delta_test"] )
#     # Anderson Darling Test (AD-t) statistic
#     ad_test_statistic = anderson(rand_resid_norm, "norm", method="interpolate").statistic

#     # Hartman C-index Score
#     # tau_a: lower time bound (T_i > tau_a) keeping left-truncation IPW weights bounded in the left tail
#     # tau_d: upper time bound (T_i < tau_d) keeping censoring/at-risk IPW weights bounded in the right tail

#     # If the lower time was not specified, set it to be equal to the initial time window (3 months in our case)
#     if(tau_a is None):
#         tau_a = model_results["t0"]
#     # If the horizon was not specified, consider the 95% quantile for the observed test times distribution
#     if(tau_d is None):
#         tau_d = float(np.quantile(model_results["y_test"], 0.95))
    
#     # Integrate RMST over the evaluated horizon [t0, tau_d]
#     # Integrate only up to the fixed horizon defined by tau_d
#     grid_mask = ts_grid <= tau_d
#     t_sub = ts_grid[grid_mask]
#     S_sub = model_results["S_ts_test"][grid_mask, :]

#     rmst = np.trapezoid(S_sub, t_sub, axis = 0)
#     if(rmst.shape[0] == 1):
#         rmst = np.repeat(rmst, len(model_results["y_test"]))
#     hartman_cindex_value = hartman_c_index(y = model_results["y_test"], entry = model_results["entry_test"], risk = -rmst, delta = model_results["delta_test"], tau_a = tau_a, tau_d = tau_d)["ipw_ltrc"]

#     return {
#         "resid_norm": rand_resid_norm,
#         "rmse_km": rmse_km,
#         "ad": ad_test_statistic,
#         "cindex": hartman_cindex_value
#     }

def get_model_metrics(model_results, train_set = False, tau_a = None, tau_d = None, dt_grid = 1.0/120.0, include_c_index = True):
    # Swap train/test entries on a shallow copy when evaluating on the training set
    if train_set:
        model_results = model_results.copy()
        model_results["y_test"] = model_results["y_train"]
        model_results["delta_test"] = model_results["delta_train"]
        model_results["entry_test"] = model_results["entry_train"]
        model_results["S_ts_test"] = model_results["S_ts_train"]
        model_results["w_ts_test"] = model_results["w_ts_train"]
        model_results["S_test"] = model_results["S_train"]
        model_results["H_test"] = model_results["H_train"]

    ts_grid = np.asarray(model_results["ts_grid"], dtype=np.float64).flatten()
    y_eval = np.asarray(model_results["y_test"], dtype=np.float64).flatten()
    delta_eval = np.asarray(model_results["delta_test"], dtype=np.float64).flatten()
    entry_eval = np.asarray(model_results["L_test"], dtype=np.float64).flatten()
    w_eval = np.asarray(model_results["w_ts_test"], dtype=np.float64).flatten()
    S_ts_eval = np.asarray(model_results["S_ts_test"], dtype=np.float64)

    # Left-truncated Kaplan-Meier baseline
    km_baseline = lifelines.KaplanMeierFitter()
    km_baseline.fit(y_eval, delta_eval, entry = entry_eval)
    km_t = km_baseline.survival_function_at_times(ts_grid).to_numpy()

    # RMSE-KM
    S_ts_marg_test = np.average(S_ts_eval, axis=1, weights = w_eval)
    rmse_km = float(np.sqrt(np.mean((km_t - S_ts_marg_test) ** 2)))

    # Interval-Randomized Normalized Quantile Residuals (Dunn-Smyth)
    # H_hi = np.asarray(model_results["H_test"], dtype=np.float64).flatten()
    # gap = y_eval - entry_eval
    # H_lo = np.where(
    #     gap <= dt_grid + 1e-6,
    #     0.0,
    #     H_hi * (gap - dt_grid) / np.maximum(gap, 1e-12),
    # )

    # rand_resid_norm = compute_randomized_residuals_interval(H_lo, H_hi, delta_eval)
    rand_resid_norm = compute_randomized_residuals_censoring(model_results["H_test"], delta_eval)
    ad_test_statistic = float(anderson(rand_resid_norm, "norm", method="interpolate").statistic)

    return_dict = {
        "resid_norm": rand_resid_norm,
        "rmse_km": rmse_km,
        "ad": ad_test_statistic
    }
    
    if(include_c_index):
        # Hartman C-index Score
        # tau_a: lower time bound (T_i > tau_a) keeping left-truncation IPW weights bounded in the left tail
        # tau_d: upper time bound (T_i < tau_d) keeping censoring/at-risk IPW weights bounded in the right tail
        if tau_a is None:
            tau_a = float(model_results["t0"])
        if tau_d is None:
            tau_d = float(np.quantile(y_eval, 0.95))
    
        # Integrate RMST over the evaluated horizon [tau_a, tau_d]
        grid_mask = (ts_grid >= tau_a - 1e-7) & (ts_grid <= tau_d + 1e-7)
        t_sub = ts_grid[grid_mask]
        S_sub = S_ts_eval[grid_mask, :]
    
        rmst = np.trapezoid(S_sub, t_sub, axis=0)
        if rmst.shape[0] == 1:
            rmst = np.repeat(rmst, len(y_eval))
    
        hartman_cindex_value = hartman_c_index(
            y=y_eval,
            entry=entry_eval,
            risk=-rmst,
            delta=delta_eval,
            tau_a=tau_a,
            tau_d=tau_d,
        )["ipw_ltrc"]

        return_dict["cindex"] = hartman_cindex_value

    return return_dict

def plot_worm(residuals, ax = None, title = "Worm Plot"):
    '''
        Generates a worm plot (detrended Q-Q plot) with 95% confidence intervals.
    '''
    if(ax is None):
        fig, ax = plt.subplots(nrows = 1, ncols = 1, figsize = (8,6))
    
    # Remove NaNs if any
    res = residuals[~np.isnan(residuals)]
    n = len(res)
    
    # Sort residuals
    r_sorted = np.sort(res)
    
    # Calculate empirical probabilities and theoretical standard normal quantiles
    p = (np.arange(1, n + 1) - 0.5) / n
    z = norm.ppf(p)
    
    # Calculate the deviations (empirical - theoretical)
    deviation = r_sorted - z
    
    # Fit a cubic polynomial to the deviations to highlight the "worm" trend
    coeffs = np.polyfit(z, deviation, 3)
    trend = np.polyval(coeffs, z)
    
    # Calculate 95% pointwise confidence intervals
    se = np.sqrt(p * (1 - p) / n) / norm.pdf(z)
    upper_ci = 1.96 * se
    lower_ci = -1.96 * se
    
    # Plotting
    ax.scatter(z, deviation, alpha = 0.5, color = 'black', s = 10)
    ax.plot(z, trend, color = 'red', linewidth = 2, label = 'Fitted Trend')
    ax.plot(z, upper_ci, color = 'blue', linestyle = '--', linewidth = 1.5, label = '95% CI')
    ax.plot(z, lower_ci, color = 'blue', linestyle = '--', linewidth = 1.5)
    
    ax.axhline(0, color = 'gray', linestyle = '-', linewidth = 1)
    ax.set_title(title)
    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Deviation")
    ax.set_ylim([-1.5, 1.5]) # Standard limits for worm plots
    ax.grid(True, alpha = 0.3)