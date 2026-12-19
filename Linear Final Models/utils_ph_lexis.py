import os, sys
import warnings
import time

import pandas as pd
import numpy as np
import math

import pickle

from matplotlib import pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import plotly.graph_objects as go

import lifelines
from lifelines.utils import concordance_index
from lifelines.statistics import logrank_test
from sksurv.util import Surv
from sksurv.metrics import concordance_index_ipcw

import tensorflow as tf
import tensorflow_probability as tfp

config = tf.compat.v1.ConfigProto()
config.gpu_options.allow_growth = True
sess = tf.compat.v1.Session(config = config)

from tensorflow import keras
from tensorflow.keras import optimizers, initializers, regularizers, layers

import scipy.stats as stats
from scipy.stats import norm, t, probplot, pearsonr, spearmanr, rankdata
from scipy.stats import truncnorm as truncnorm_scipy
from scipy.stats import gamma as gamma_dist
from scipy.special import gamma

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold

import json
import gc
import glob
from pathlib import Path

import bct

def format_numpy(x):
    # Handle TensorFlow tensors (eager execution)
    if hasattr(x, "numpy") and callable(x.numpy):
        return x.numpy()

    # Handle pd.Series, lists, tuples, scalars, and existing np.ndarrays
    return np.asarray(x)

@tf.custom_gradient
def _neg_inv_mills(z):
    # Computes g'(z) = -phi(z) / S(z) = -r(z) with an exact, NaN-free derivative g''(z)
    threshold = tf.cast(8.0, z.dtype)
    log_2pi = tf.cast(1.8378770664093453, z.dtype)
    std_normal = tfp.distributions.Normal(
        loc=tf.cast(0.0, z.dtype),
        scale=tf.cast(1.0, z.dtype)
    )
    mask = z > threshold

    # Double-where prevents out-of-range inputs from ever entering the unused branch
    z_lo = tf.where(mask, tf.zeros_like(z), z)
    z_hi = tf.where(mask, z, tf.fill(tf.shape(z), threshold))

    # Exact branch (z <= 8): safe in float32, no underflow
    log_phi_lo = -0.5 * (log_2pi + tf.square(z_lo))
    r_lo = tf.exp(log_phi_lo - std_normal.log_survival_function(z_lo))

    # Asymptotic branch (z > 8)
    inv_z = 1.0 / z_hi
    inv_z2 = inv_z * inv_z
    r_hi = z_hi + inv_z * (1.0 - inv_z2 * (2.0 - 10.0 * inv_z2))

    r = tf.where(mask, r_hi, r_lo)

    def grad(upstream):
        # g''(z) = d/dz[-r(z)] = r(z) * (z - r(z))
        g2_lo = r_lo * (z_lo - r_lo)
        g2_hi = -1.0 + inv_z2 * (1.0 - inv_z2 * (6.0 - 50.0 * inv_z2))
        g2 = tf.where(mask, g2_hi, g2_lo)
        return upstream * g2

    return -r, grad


@tf.custom_gradient
def safe_log_sf(z):
    std_normal = tfp.distributions.Normal(
        loc=tf.cast(0.0, z.dtype),
        scale=tf.cast(1.0, z.dtype)
    )
    val = std_normal.log_survival_function(z)

    def grad(upstream):
        return upstream * _neg_inv_mills(z)

    return val, grad


def get_constant_gammas( gamma_11 ):
    '''
        Receive the vector of unconstrained gamma values and normalize it so we have a vector that sums to 12 (average 1)
    '''
    dtype = gamma_11.dtype
    
    # Concatenates the 11 unconstrained gammas to the unit
    logits = tf.concat([gamma_11, tf.zeros([1], dtype=dtype)], axis = 0)
    # Normalizing the logits array
    log_gamma = tf.math.log(tf.cast(12.0, dtype)) + tf.nn.log_softmax(logits)
    gamma = tf.math.exp(log_gamma)
    return gamma

def iota_t_LiMi(t, Li, Mi):
    """
        Shifts each individual time to its corresponding timeline according to L_i and M_i.
    """
    return tf.where(Li > 0, t - Li, t + Mi)

def gamma_i_t(t, Li, Mi, gammas, periodic = False):
    t = tf.cast(t, tf.float32)
    Li = tf.cast(Li, tf.float32)
    Mi = tf.cast(Mi, tf.float32)
    gammas = tf.cast(gammas, tf.float32)

    # Maps times into w coordinates for general gamma(t) function
    w = iota_t_LiMi(t, Li, Mi)
    # Wrap the cycle around [0,1] and ensure a repeating cycle if periodic = True
    w_eval = tf.math.floormod(w, tf.cast(1.0, tf.float32)) if periodic else w

    # Split the unit into len(gamma) (12 months) pieces
    num_gammas = tf.shape(gammas)[0]
    edges = tf.linspace(tf.cast(0.0, tf.float32), tf.cast(1.0, tf.float32), num_gammas + 1)

    w_shape = tf.shape(w)
    iota_idx = tf.searchsorted(edges[1:-1], tf.reshape(w_eval, [-1]), side="right")
    iota_idx = tf.reshape(iota_idx, w_shape)

    out = tf.gather(gammas, iota_idx)
    
    # Since this considers only the survival conditional to T > L_i, there when t < L_i we have zero risk
    return tf.where(t >= Li, out, tf.zeros_like(out))

def H0_exp(t, scale):
    eps = tf.constant(1.0e-7, dtype=tf.float32)
    t = tf.cast(t, tf.float32)
    scale = tf.cast(scale, tf.float32)
    return tf.maximum(t, 0.0) / (scale + eps)

def H0_weibull(t, shape, scale):
    eps = tf.constant(1.0e-7, dtype=tf.float32)
    t = tf.cast(t, tf.float32)
    shape = tf.cast(shape, tf.float32)
    scale = tf.cast(scale, tf.float32)

    pos = t > 0.0
    safe_t = tf.where(pos, t, tf.ones_like(t))
    val = tf.math.exp(shape * (tf.math.log(safe_t) - tf.math.log(scale + eps)))
    return tf.where(pos, val, tf.zeros_like(val))

def H0_lognormal(t, mu, scale):
    eps = tf.constant(1.0e-7, dtype=tf.float32)
    t = tf.cast(t, tf.float32)
    mu = tf.cast(mu, tf.float32)
    scale = tf.cast(scale, tf.float32)

    pos = t > 0.0
    safe_t = tf.where(pos, t, tf.ones_like(t))
    z = (tf.math.log(safe_t) - mu) / (scale + eps)
    val = -safe_log_sf(z)
    return tf.where(pos, val, tf.zeros_like(val))

def H0_loglogistic(t, shape, scale):
    eps = tf.constant(1.0e-7, dtype=tf.float32)
    t = tf.cast(t, tf.float32)
    shape = tf.cast(shape, tf.float32)
    scale = tf.cast(scale, tf.float32)

    pos = t > 0.0
    safe_t = tf.where(pos, t, tf.ones_like(t))
    val = tf.math.softplus(shape * (tf.math.log(safe_t) - tf.math.log(scale + eps)))
    return tf.where(pos, val, tf.zeros_like(val))


def get_H(t, Li, Mi, H0, gammas, r_z = 0.0):
    """
        Recover the cumulative hazard assuming a general PH framework with r_z = z^T beta. We assume the Lexis formulation according to months.
    """
    # Reshape everything to avoid undesired broadcasting when evaluating function
    t_shape = tf.shape(t)
    t_col = tf.reshape(tf.cast(t, tf.float32), [-1, 1])
    L_col = tf.reshape(tf.cast(Li, tf.float32), [-1, 1])
    M_col = tf.reshape(tf.cast(Mi, tf.float32), [-1, 1])
    gammas_row = tf.reshape(tf.cast(gammas, tf.float32), [1, -1])

    # Treats the linear predictor both in simple and PH cases
    r_z_t = tf.cast(r_z, tf.float32)
    if(r_z_t.shape.rank is not None and r_z_t.shape.rank > 0):
        r_z_t = tf.reshape(r_z_t, [-1, 1])

    # 12 monthly bins in calendar space w: [0, 1/12), ..., [11/12, +inf)
    inner = tf.range(1, 12, dtype = tf.float32) / 12.0
    jm1_12 = tf.reshape(tf.concat([[0.0], inner], axis = 0), [1, 12])
    j_12 = tf.reshape(tf.concat([inner, [float("inf")]], axis = 0), [1, 12])
    
    # Map calendar knots to tenure space and clamp to [L_i, t]
    shift = tf.where(L_col > 0.0, L_col, -M_col)
    a_ij = tf.clip_by_value(shift + jm1_12, L_col, t_col)  # (N, 12)
    b_ij = tf.clip_by_value(shift + j_12, L_col, t_col)    # (N, 12)

    H_base = tf.math.reduce_sum(gammas_row * (H0(b_ij) - H0(a_ij)), axis = -1, keepdims = True)
    H = tf.math.exp(r_z_t) * H_base
    return tf.reshape(H, t_shape)

def get_simple_model( dist, theta_init = None, warmup_times = None ):
    '''
        Return a simple model structure considering no covariates. Just the target distribution with independent parameters

        dist: Name of the distribution user wants to fit: ["exponential", "weibull", "lognormal", "loglogistic", "bs", "kwcwg"]
    '''
    dist = dist.lower()
    if(dist == "exponential"):
        parameters = {
            "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "raw_gammas": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": 11, "init": None, "warmup_time": None}
        }
        
        def loglikelihood_loss(model, nn_output, data):
            X, y, delta, L, M = data
            eps = tf.constant(1.0e-07, dtype=tf.float32)
    
            scale = model.get_variable("scale")
            raw_gammas = model.get_variable("raw_gammas")
            gammas = get_constant_gammas(raw_gammas)
    
            H_y = get_H(y, L, M, lambda u: H0_exp(u, scale), gammas, r_z = 0.0)
    
            gamma_i_y = gamma_i_t(y, L, M, gammas, periodic = False)
            log_gamma_i_y = tf.math.log(gamma_i_y + eps)
            
            log_h = -tf.math.log(scale + eps) + log_gamma_i_y
    
            loglik_terms = delta * log_h - H_y
            return -tf.reduce_sum(loglik_terms)

    elif(dist == "weibull"):
        parameters = {
            "shape": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "raw_gammas": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": 11, "init": None, "warmup_time": None}
        }
    
        def loglikelihood_loss(model, nn_output, data):
            X, y, delta, L, M = data
            eps = tf.constant(1.0e-07, dtype=tf.float32)
    
            shape = model.get_variable("shape")
            scale = model.get_variable("scale")
            raw_gammas = model.get_variable("raw_gammas")
            gammas = get_constant_gammas(raw_gammas)
    
            H_y = get_H(y, L, M, lambda u: H0_weibull(u, shape, scale), gammas, r_z = 0.0)
    
            gamma_i_y = gamma_i_t(y, L, M, gammas)
            log_gamma_i_y = tf.math.log(gamma_i_y + eps)
    
            log_h_base = tf.math.log(shape + eps) - shape * tf.math.log(scale + eps) + (shape - 1.0) * tf.math.log(y + eps)
            log_h = log_h_base + log_gamma_i_y
    
            loglik_terms = delta * log_h - H_y
            return -tf.reduce_sum(loglik_terms)
    
    elif(dist == "lognormal"):
        parameters = {
            "mu": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "raw_gammas": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": 11, "init": None, "warmup_time": None}
        }
    
        def loglikelihood_loss(model, nn_output, data):
            X, y, delta, L, M = data
            eps = tf.constant(1.0e-07, dtype=tf.float32)
    
            mu = model.get_variable("mu")
            scale = model.get_variable("scale")
            raw_gammas = model.get_variable("raw_gammas")
            gammas = get_constant_gammas(raw_gammas)
    
            H_y = get_H(y, L, M, lambda u: H0_lognormal(u, mu, scale), gammas, r_z = 0.0)
    
            gamma_i_y = gamma_i_t(y, L, M, gammas)
            log_gamma_i_y = tf.math.log(gamma_i_y + eps)
    
            log_y = tf.math.log(y + eps)
            z_y = (log_y - mu) / (scale + eps)
            std_normal = tfp.distributions.Normal(loc=tf.cast(0.0, tf.float32), scale=tf.cast(1.0, tf.float32))
            log_f_base = std_normal.log_prob(z_y) - tf.math.log(scale + eps) - log_y
            log_S_base = safe_log_sf(z_y)
            log_h_base = log_f_base - log_S_base
            log_h = log_h_base + log_gamma_i_y
    
            loglik_terms = delta * log_h - H_y
            return -tf.reduce_sum(loglik_terms)
            
    elif(dist == "loglogistic"):
        parameters = {
            "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "shape": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "raw_gammas": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": 11, "init": None, "warmup_time": None}
        }
    
        def loglikelihood_loss(model, nn_output, data):
            X, y, delta, L, M = data
            eps = tf.constant(1.0e-07, dtype=tf.float32)
    
            shape = model.get_variable("shape")
            scale = model.get_variable("scale")
            raw_gammas = model.get_variable("raw_gammas")
            gammas = get_constant_gammas(raw_gammas)
    
            H_y = get_H(y, L, M, lambda u: H0_loglogistic(u, shape, scale), gammas, r_z = 0.0)
    
            gamma_i_y = gamma_i_t(y, L, M, gammas)
            log_gamma_i_y = tf.math.log(gamma_i_y + eps)
    
            log_y = tf.math.log(y + eps)
            log_scale = tf.math.log(scale + eps)
            log_shape = tf.math.log(shape + eps)
            log_terms = tf.math.softplus(shape * (log_y - log_scale))
            log_h_base = log_shape - shape * log_scale + (shape - 1.0) * log_y - log_terms
            log_h = log_h_base + log_gamma_i_y
    
            loglik_terms = delta * log_h - H_y
            return -tf.reduce_sum(loglik_terms)    
    else:
        raise Exception("Error: Distribution {} is not available".format(dist))
        

    # Cycle through all parameters and set the initial value corresponding to a zero unconstrained value
    for par_name in parameters:
        # If initial theta was not given, consider the initial value to be zero on the unconstrained scale
        if(theta_init is None or par_name not in theta_init):
            parameters[par_name]["init"] = parameters[par_name]["link"]( 0.0 )
        # Otherwise, just set the given values to each parameter
        else:
            parameters[par_name]["init"] = theta_init[par_name]

        if(warmup_times is None or par_name not in warmup_times):
            parameters[par_name]["warmup_time"] = 0
        else:
            parameters[par_name]["warmup_time"] = warmup_times[par_name]
    
    return parameters, loglikelihood_loss


def get_PH_model( X, dist, theta_init = None, beta_init = None, warmup_times = None ):
    '''
        Given a design matrix for the variables we have the interest of interpreting and the desired proportional hazards
        distribution, we create the corresponding thetaflow native function definitions of that model, considering the
        vector of linear coefficients to be the exact same size as X.

        X: Design matrix for interpretable data
        dist: Name of the distribution user wants to fit: ["exponential", "weibull", "lognormal", "loglogistic", "bs"]
        theta_init: Vector of initial values for base distribution parameters. It expects a dict whose keys
                    correspond to the specific distribution chosen.
                    List of parameter names:
                        - exponential: scale
                        - weibull: shape, scale
                        - lognormal: mu, scale
                        - loglogistic: shape, scale
                        - bs (Birnbaum-Saunders): shape, scale
    '''
    dist = dist.lower()
    if(dist == "exponential"):
        nn_output_size = 1

        def softplus_inv(u):
            return tf.math.log(tf.math.exp(u) - 1)
        
        # parameters = {
        #     "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "nn", "shape": 1, "init": None, "warmup_time": 0},
        #     "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": beta_init, "warmup_time": 0}
        # }

        parameters = {
            "scale": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": None, "warmup_time": None},
            "raw_gammas": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": 11, "init": None, "warmup_time": None}
        }
        
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, z, y, delta, L, M = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)

            # Scale of the exponential distribution
            scale = model.get_variable("scale", nn_output)
            # Linear coefficients
            beta = model.get_variable("beta")[:,None]
            raw_gammas = model.get_variable("raw_gammas")
            gammas = get_constant_gammas(raw_gammas)

            r_z = tf.matmul(z, beta)
            H_y = get_H(y, L, M, lambda u: H0_exp(u, scale), gammas, r_z = r_z)

            gamma_i_y = gamma_i_t(y, L, M, gammas, periodic = False)
            log_gamma_i_y = tf.math.log(gamma_i_y + eps)
            log_h_base = -tf.math.log(scale + eps)
            log_h = r_z + log_h_base + log_gamma_i_y
            
            loglik_terms = delta * log_h - H_y
            return -tf.reduce_sum(loglik_terms)
            
    elif(dist == "weibull"):
        nn_output_size = 2

        def softplus_inv(u):
            return tf.math.log(tf.math.exp(u) - 1)
        
        # parameters = {
        #     "shape": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "nn", "shape": 1, "init": None, "warmup_time": 0},
        #     "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "nn", "shape": 1, "init": None, "warmup_time": 0},
        #     "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": beta_init, "warmup_time": 0}
        # }

        parameters = {
            "shape": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "scale": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": None, "warmup_time": None},
            "raw_gammas": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": 11, "init": None, "warmup_time": None}
        }
        
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, z, y, delta, L, M = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)
            
            shape = model.get_variable("shape", nn_output)
            scale = model.get_variable("scale", nn_output)
            beta = model.get_variable("beta")[:,None]
            raw_gammas = model.get_variable("raw_gammas")
            gammas = get_constant_gammas(raw_gammas)

            r_z = tf.matmul(z, beta)
            H_y = get_H(y, L, M, lambda u: H0_weibull(u, shape, scale), gammas, r_z = r_z)
            
            gamma_i_y = gamma_i_t(y, L, M, gammas)
            log_gamma_i_y = tf.math.log(gamma_i_y + eps)
    
            log_h_base = tf.math.log(shape + eps) - shape * tf.math.log(scale + eps) + (shape - 1.0) * tf.math.log(y + eps)
            log_h = r_z + log_h_base + log_gamma_i_y
            
            loglik_terms = delta * log_h - H_y
            return -tf.reduce_sum(loglik_terms)
            
    elif(dist == "lognormal"):
        nn_output_size = 2

        def softplus_inv(u):
            return tf.math.log(tf.math.exp(u) - 1)

        # parameters = {
        #     "mu": {"link": tf.identity, "link_inv": tf.identity, "par_type": "nn", "shape": 1, "init": None, "warmup_time": 0},
        #     "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "nn", "shape": 1, "init": None, "warmup_time": 0},
        #     "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": beta_init, "warmup_time": 0}
        # }
        
        parameters = {
            "mu": {"link": tf.identity, "link_inv": tf.identity, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "scale": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": None, "warmup_time": None},
            "raw_gammas": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": 11, "init": None, "warmup_time": None}
        }
            
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, z, y, delta, L, M = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)
            
            mu = model.get_variable("mu", nn_output)
            scale = model.get_variable("scale", nn_output)
            beta = model.get_variable("beta")[:,None]
            raw_gammas = model.get_variable("raw_gammas")
            gammas = get_constant_gammas(raw_gammas)

            r_z = tf.matmul(z, beta)
            H_y = get_H(y, L, M, lambda u: H0_lognormal(u, mu, scale), gammas, r_z = r_z)

            gamma_i_y = gamma_i_t(y, L, M, gammas)
            log_gamma_i_y = tf.math.log(gamma_i_y + eps)
            
            log_y = tf.math.log(y + eps)
            z_y = (log_y - mu) / (scale + eps)
            std_normal = tfp.distributions.Normal(loc=tf.cast(0.0, tf.float32), scale=tf.cast(1.0, tf.float32))
            log_f_base = std_normal.log_prob(z_y) - tf.math.log(scale + eps) - log_y
            log_S_base = safe_log_sf(z_y)
            log_h_base = log_f_base - log_S_base
            log_h = r_z + log_h_base + log_gamma_i_y
            
            loglik_terms = delta * log_h - H_y
            return -tf.reduce_sum(loglik_terms)
            
    elif(dist == "loglogistic"):
        nn_output_size = 2

        def softplus_inv(u):
            return tf.math.log(tf.math.exp(u) - 1)

        parameters = {
            "scale": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "shape": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": None, "warmup_time": None},
            "raw_gammas": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": 11, "init": None, "warmup_time": None}
        }
        
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, z, y, delta, L, M = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)
            
            scale = model.get_variable("scale", nn_output)
            shape = model.get_variable("shape", nn_output)
            beta = model.get_variable("beta")[:,None]
            raw_gammas = model.get_variable("raw_gammas")
            gammas = get_constant_gammas(raw_gammas)

            r_z = tf.matmul(z, beta)
            H_y = get_H(y, L, M, lambda u: H0_loglogistic(u, shape, scale), gammas, r_z = r_z)

            gamma_i_y = gamma_i_t(y, L, M, gammas)
            log_gamma_i_y = tf.math.log(gamma_i_y + eps)
    
            log_y = tf.math.log(y + eps)
            log_scale = tf.math.log(scale + eps)
            log_shape = tf.math.log(shape + eps)
            log_terms = tf.math.softplus(shape * (log_y - log_scale))
            log_h_base = log_shape - shape * log_scale + (shape - 1.0) * log_y - log_terms
            log_h = r_z + log_h_base + log_gamma_i_y
    
            loglik_terms = delta * log_h - H_y
            return -tf.reduce_sum(loglik_terms)

    # Cycle through all parameters and set the initial value corresponding to a zero unconstrained value
    for par_name in parameters:
        if(par_name != "beta"):
            # If initial theta was not given, consider the initial value to be zero on the unconstrained scale
            if(theta_init is None or par_name not in theta_init):
                parameters[par_name]["init"] = parameters[par_name]["link"]( 0.0 )
            # Otherwise, just set the given values to each parameter
            else:
                parameters[par_name]["init"] = theta_init[par_name]

        if(warmup_times is None or par_name not in warmup_times):
            parameters[par_name]["warmup_time"] = 0
        else:
            parameters[par_name]["warmup_time"] = warmup_times[par_name]

    # If beta init was not given, simply set all coefficients to zeros
    if(beta_init is None):
        parameters["beta"]["init"] = np.repeat(0.0, X.shape[1])
    else:
        parameters["beta"]["init"] = beta_init

    return parameters, loglikelihood_loss, nn_output_size


def build_PH_model( Z, dist, theta_init = None, beta_init = None, warmup_times = None ):

    parameters, loglikelihood_loss, nn_output_size = get_PH_model( Z, dist = dist, theta_init = theta_init, beta_init = beta_init, warmup_times = warmup_times )

    def neural_network(model, seed = None):
        # initializer = tf.keras.initializers.GlorotNormal(seed = seed)
        initializer = tf.keras.initializers.HeNormal(seed = seed)

        model.dense1 = layers.Dense(
            units = 128, 
            activation = "gelu",
            kernel_initializer = initializer
        )
        model.dense2 = layers.Dense(
            units = 64,
            activation = "gelu",
            kernel_initializer = initializer
        )
        model.dense3 = layers.Dense(
            units = 32,
            activation = "gelu",
            kernel_initializer = initializer
        )
        model.dense4 = layers.Dense(
            units = 8,
            activation = "gelu",
            kernel_initializer = initializer
        )
        model.output_layer = layers.Dense(
            units = nn_output_size,
            activation = None, # Linear, o exponente fica na Loss function
            use_bias = True,
            kernel_initializer = tf.keras.initializers.Zeros()
        )
    
    def neural_network_call(model, x_input, training = False):
        x = model.dense1(x_input)
        x = model.dense2(x)
        x = model.dense3(x)
        x = model.dense4(x)
        x = model.output_layer(x)
        return x
    
    def neural_network_call_nolast(model, x_input):
        x = model.dense1(x_input)
        x = model.dense2(x)
        x = model.dense3(x)
        x = model.dense4(x)
        return x

    return parameters, loglikelihood_loss, neural_network, neural_network_call, neural_network_call_nolast

def get_survival_exp(model, y_train, delta_train, L_train, M_train, z_train, X_train, y_test, delta_test, L_test, M_test, z_test, X_test, t0 = 0.0, ngrid = 100, simple = False, min_prob = 0.01):

    raw_gammas = model.predict("raw_gammas")
    gammas = get_constant_gammas( tf.cast(raw_gammas, tf.float32) )

    if(simple):
        scale_train = model.predict("scale")
        scale_test = model.predict("scale")
        r_z_train = 0.0
        r_z_test = 0.0
        exp_r_z_train = 1.0
        exp_r_z_test = 1.0
    else:
        scale_train = model.predict(X_train)["scale"].numpy().flatten()
        scale_test = model.predict(X_test)["scale"].numpy().flatten()
        beta = model.predict("beta")[:,None]

        r_z_train = np.dot( z_train, beta ).flatten()
        exp_r_z_train = np.exp(r_z_train)

        r_z_test = np.dot( z_test, beta ).flatten()
        exp_r_z_test = np.exp(r_z_test)

    ts_grid = np.linspace(t0, np.max(np.concatenate([y_train, y_test])), ngrid)[:,None]

    # Log baseline survival on the common grid (conditioned on t0)
    # The Kaplan-Meier estimates P(T > t | T_i > t_0), where t_0 is the threshold for the entire sample (the start of the study: 3 months)
    # In order to compare the Kaplan-Meier and our predicted curves, we must condition on t_0
    log_S0_ts_train = -ts_grid / scale_train
    log_S0_t0_train = -t0 / scale_train
    log_S0_ts_test = -ts_grid / scale_test
    log_S0_t0_test = -t0 / scale_test

    # Log baseline survival at observed and L times (conditioned on individual L)
    log_S0_L_train = - L_train / scale_train
    log_S0_L_test = - L_test / scale_test

    # Grid survival curves conditioned on common threshold t0
    # [ S_0(y) / S_0(t0) ]^{e^(z^T beta)}
    S_ts_train = np.exp( exp_r_z_train * (log_S0_ts_train - log_S0_t0_train) )
    S_ts_test = np.exp( exp_r_z_test * (log_S0_ts_test - log_S0_t0_test) )

    # Observed cumulative hazard and survival conditioned on individual L (Lexis seasonal formulation)
    scale_train_col = scale_train if simple else scale_train[:,None]
    scale_test_col = scale_test if simple else scale_test[:,None]

    H_train = get_H(y_train, L_train, M_train, lambda u: H0_exp(u, scale_train_col), gammas, r_z = r_z_train).numpy()
    H_test = get_H(y_test, L_test, M_test, lambda u: H0_exp(u, scale_test_col), gammas, r_z = r_z_test).numpy()

    S_train = np.exp(-H_train)
    S_test = np.exp(-H_test)

    # IPW-weighted marginal survival curves conditioned on t0
    if simple:
        w_ts_train = np.array([1.0])
        w_ts_test = np.array([1.0])
    else:
        # P(T > L_i | T > t0, x_i, z_i)
        S_L_t0_train = np.exp( exp_r_z_train * (log_S0_L_train - log_S0_t0_train) )
        S_L_t0_test = np.exp( exp_r_z_test * (log_S0_L_test - log_S0_t0_test) )

        # Inverse probability of truncation weights (clipped to limit variance from extreme L_i)
        w_ts_train = 1.0 / np.clip(S_L_t0_train, min_prob, 1.0)
        w_ts_test = 1.0 / np.clip(S_L_t0_test, min_prob, 1.0)
    
    return_dict = {
        "y_train": y_train.astype("float32"),
        "y_test": y_test.astype("float32"),
        "delta_train": delta_train.astype("float32"),
        "delta_test": delta_test.astype("float32"),
        "L_train": L_train.astype("float32"),
        "L_test": L_test.astype("float32"),
        "M_train": M_train.astype("float32"),
        "M_test": M_test.astype("float32"),
        "gammas": gammas,
        "ts_grid": ts_grid,
        "S_ts_train": S_ts_train,
        "S_ts_test": S_ts_test,
        "w_ts_train": w_ts_train,
        "w_ts_test": w_ts_test,
        "S_train": S_train,
        "S_test": S_test,
        "H_train": H_train,
        "H_test": H_test,
        "t0": t0,
        "min_prob": min_prob
    }
    # Convert all values in the dict to numpy
    return {key: format_numpy(return_dict[key]).astype("float32") for key in return_dict}

def get_survival_weibull(model, y_train, delta_train, L_train, M_train, z_train, X_train, y_test, delta_test, L_test, M_test, z_test, X_test, t0 = 0.0, ngrid = 100, simple = False, min_prob = 0.01):

    raw_gammas = model.predict("raw_gammas")
    gammas = get_constant_gammas( tf.cast(raw_gammas, tf.float32) )

    if(simple):
        shape_train = model.predict("shape")
        scale_train = model.predict("scale")
        shape_test = shape_train
        scale_test = scale_train
        r_z_train = 0.0
        r_z_test = 0.0
        exp_r_z_train = 1.0
        exp_r_z_test = 1.0
    else:
        preds_train = model.predict(X_train)
        shape_train = preds_train["shape"].numpy().flatten()
        scale_train = preds_train["scale"].numpy().flatten()

        preds_test = model.predict(X_test)
        shape_test = preds_test["shape"].numpy().flatten()
        scale_test = preds_test["scale"].numpy().flatten()

        beta = model.predict("beta")[:,None]

        r_z_train = np.dot( z_train, beta ).flatten()
        exp_r_z_train = np.exp(r_z_train)

        r_z_test = np.dot( z_test, beta ).flatten()
        exp_r_z_test = np.exp(r_z_test)

    ts_grid = np.linspace(t0, np.max(np.concatenate([y_train, y_test])), ngrid)[:,None]

    # Log baseline survival on the common grid (conditioned on t0): log S0(t) = -(t / lam)^k
    log_S0_ts_train = -(ts_grid / scale_train)**shape_train
    log_S0_t0_train = -(t0 / scale_train)**shape_train
    log_S0_ts_test = -(ts_grid / scale_test)**shape_test
    log_S0_t0_test = -(t0 / scale_test)**shape_test

    # Log baseline survival at observed and L times (conditioned on individual L)
    log_S0_L_train = -(L_train / scale_train)**shape_train
    log_S0_L_test = -(L_test / scale_test)**shape_test

    # Grid survival curves conditioned on common threshold t0
    S_ts_train = np.exp( exp_r_z_train * (log_S0_ts_train - log_S0_t0_train) )
    S_ts_test = np.exp( exp_r_z_test * (log_S0_ts_test - log_S0_t0_test) )

    # Observed cumulative hazard and survival conditioned on individual L (Lexis seasonal formulation)
    shape_train_col = shape_train if simple else shape_train[:,None]
    scale_train_col = scale_train if simple else scale_train[:,None]
    shape_test_col = shape_test if simple else shape_test[:,None]
    scale_test_col = scale_test if simple else scale_test[:,None]

    H_train = get_H(y_train, L_train, M_train, lambda u: H0_weibull(u, shape_train_col, scale_train_col), gammas, r_z = r_z_train).numpy()
    H_test = get_H(y_test, L_test, M_test, lambda u: H0_weibull(u, shape_test_col, scale_test_col), gammas, r_z = r_z_test).numpy()

    S_train = np.exp(-H_train)
    S_test = np.exp(-H_test)

    # IPW-weighted marginal survival curves conditioned on t0
    if simple:
        w_ts_train = np.array([1.0])
        w_ts_test = np.array([1.0])
    else:
        # P(T > L_i | T > t0, x_i, z_i)
        S_L_t0_train = np.exp( exp_r_z_train * (log_S0_L_train - log_S0_t0_train) )
        S_L_t0_test = np.exp( exp_r_z_test * (log_S0_L_test - log_S0_t0_test) )

        # Inverse probability of truncation weights (clipped to limit variance from extreme L_i)
        w_ts_train = 1.0 / np.clip(S_L_t0_train, min_prob, 1.0)
        w_ts_test = 1.0 / np.clip(S_L_t0_test, min_prob, 1.0)
    
    return_dict = {
        "y_train": y_train.astype("float32"),
        "y_test": y_test.astype("float32"),
        "delta_train": delta_train.astype("float32"),
        "delta_test": delta_test.astype("float32"),
        "L_train": L_train.astype("float32"),
        "L_test": L_test.astype("float32"),
        "M_train": M_train.astype("float32"),
        "M_test": M_test.astype("float32"),
        "gammas": gammas,
        "ts_grid": ts_grid,
        "S_ts_train": S_ts_train,
        "S_ts_test": S_ts_test,
        "w_ts_train": w_ts_train,
        "w_ts_test": w_ts_test,
        "S_train": S_train,
        "S_test": S_test,
        "H_train": H_train,
        "H_test": H_test,
        "t0": t0,
        "min_prob": min_prob
    }
    # Convert all values in the dict to numpy
    return {key: format_numpy(return_dict[key]).astype("float32") for key in return_dict}


def get_survival_lognormal(model, y_train, delta_train, L_train, M_train, z_train, X_train, y_test, delta_test, L_test, M_test, z_test, X_test, t0 = 0.0, ngrid = 100, simple = False, min_prob = 0.01):
    eps = 1.0e-7

    raw_gammas = model.predict("raw_gammas")
    gammas = get_constant_gammas( tf.cast(raw_gammas, tf.float32) )

    if(simple):
        mu_train = model.predict("mu")
        scale_train = model.predict("scale")
        mu_test = mu_train
        scale_test = scale_train
        r_z_train = 0.0
        r_z_test = 0.0
        exp_r_z_train = 1.0
        exp_r_z_test = 1.0
    else:
        preds_train = model.predict(X_train)
        mu_train = preds_train["mu"].numpy().flatten()
        scale_train = preds_train["scale"].numpy().flatten()

        preds_test = model.predict(X_test)
        mu_test = preds_test["mu"].numpy().flatten()
        scale_test = preds_test["scale"].numpy().flatten()

        beta = model.predict("beta")[:,None]

        r_z_train = np.dot( z_train, beta ).flatten()
        exp_r_z_train = np.exp(r_z_train)

        r_z_test = np.dot( z_test, beta ).flatten()
        exp_r_z_test = np.exp(r_z_test)

    ts_grid = np.linspace(t0, np.max(np.concatenate([y_train, y_test])), ngrid)[:,None]

    # Log baseline survival on the common grid (conditioned on t0): log S0(t) = log(1 - Phi((log t - mu) / scale))
    log_S0_ts_train = norm.logsf( np.log(ts_grid + eps), loc = mu_train, scale = scale_train )
    log_S0_t0_train = norm.logsf( np.log(t0 + eps), loc = mu_train, scale = scale_train )
    log_S0_ts_test = norm.logsf( np.log(ts_grid + eps), loc = mu_test, scale = scale_test )
    log_S0_t0_test = norm.logsf( np.log(t0 + eps), loc = mu_test, scale = scale_test )

    # Log baseline survival at observed and L times (conditioned on individual L)
    log_S0_L_train = norm.logsf( np.log(L_train + eps), loc = mu_train, scale = scale_train )
    log_S0_L_test = norm.logsf( np.log(L_test + eps), loc = mu_test, scale = scale_test )

    # Grid survival curves conditioned on common threshold t0
    S_ts_train = np.exp( exp_r_z_train * (log_S0_ts_train - log_S0_t0_train) )
    S_ts_test = np.exp( exp_r_z_test * (log_S0_ts_test - log_S0_t0_test) )

    # Observed cumulative hazard and survival conditioned on individual L (Lexis seasonal formulation)
    mu_train_col = mu_train if simple else mu_train[:,None]
    scale_train_col = scale_train if simple else scale_train[:,None]
    mu_test_col = mu_test if simple else mu_test[:,None]
    scale_test_col = scale_test if simple else scale_test[:,None]

    H_train = get_H(y_train, L_train, M_train, lambda u: H0_lognormal(u, mu_train_col, scale_train_col), gammas, r_z = r_z_train).numpy()
    H_test = get_H(y_test, L_test, M_test, lambda u: H0_lognormal(u, mu_test_col, scale_test_col), gammas, r_z = r_z_test).numpy()

    S_train = np.exp(-H_train)
    S_test = np.exp(-H_test)

    # IPW-weighted marginal survival curves conditioned on t0
    if simple:
        w_ts_train = np.array([1.0])
        w_ts_test = np.array([1.0])
    else:
        # P(T > L_i | T > t0, x_i, z_i)
        S_L_t0_train = np.exp( exp_r_z_train * (log_S0_L_train - log_S0_t0_train) )
        S_L_t0_test = np.exp( exp_r_z_test * (log_S0_L_test - log_S0_t0_test) )

        # Inverse probability of truncation weights (clipped to limit variance from extreme L_i)
        w_ts_train = 1.0 / np.clip(S_L_t0_train, min_prob, 1.0)
        w_ts_test = 1.0 / np.clip(S_L_t0_test, min_prob, 1.0)
    
    return_dict = {
        "y_train": y_train.astype("float32"),
        "y_test": y_test.astype("float32"),
        "delta_train": delta_train.astype("float32"),
        "delta_test": delta_test.astype("float32"),
        "L_train": L_train.astype("float32"),
        "L_test": L_test.astype("float32"),
        "M_train": M_train.astype("float32"),
        "M_test": M_test.astype("float32"),
        "gammas": gammas,
        "ts_grid": ts_grid,
        "S_ts_train": S_ts_train,
        "S_ts_test": S_ts_test,
        "w_ts_train": w_ts_train,
        "w_ts_test": w_ts_test,
        "S_train": S_train,
        "S_test": S_test,
        "H_train": H_train,
        "H_test": H_test,
        "t0": t0,
        "min_prob": min_prob
    }
    # Convert all values in the dict to numpy
    return {key: format_numpy(return_dict[key]).astype("float32") for key in return_dict}


def get_survival_loglogistic(model, y_train, delta_train, L_train, M_train, z_train, X_train, y_test, delta_test, L_test, M_test, z_test, X_test, t0 = 0.0, ngrid = 100, simple = False, min_prob = 0.01):

    eps = 1.0e-7

    raw_gammas = model.predict("raw_gammas")
    gammas = get_constant_gammas( tf.cast(raw_gammas, tf.float32) )

    if(simple):
        scale_train = model.predict("scale")
        shape_train = model.predict("shape")
        scale_test = scale_train
        shape_test = shape_train
        r_z_train = 0.0
        r_z_test = 0.0
        exp_r_z_train = 1.0
        exp_r_z_test = 1.0
    else:
        preds_train = model.predict(X_train)
        scale_train = preds_train["scale"].numpy().flatten()
        shape_train = preds_train["shape"].numpy().flatten()

        preds_test = model.predict(X_test)
        scale_test = preds_test["scale"].numpy().flatten()
        shape_test = preds_test["shape"].numpy().flatten()

        beta = model.predict("beta")[:,None]

        r_z_train = np.dot( z_train, beta ).flatten()
        exp_r_z_train = np.exp(r_z_train)

        r_z_test = np.dot( z_test, beta ).flatten()
        exp_r_z_test = np.exp(r_z_test)

    ts_grid = np.linspace(t0, np.max(np.concatenate([y_train, y_test])), ngrid)[:,None]

    log_scale_train = np.log(scale_train)
    log_scale_test = np.log(scale_test)

    # Log baseline survival on the common grid (conditioned on t0): log S0(t) = -softplus(b * (log(t) - log(a)))
    log_S0_ts_train = -np.logaddexp( 0.0, shape_train * (np.log(ts_grid + eps) - log_scale_train) )
    log_S0_t0_train = -np.logaddexp( 0.0, shape_train * (np.log(t0 + eps) - log_scale_train) )
    log_S0_ts_test = -np.logaddexp( 0.0, shape_test * (np.log(ts_grid + eps) - log_scale_test) )
    log_S0_t0_test = -np.logaddexp( 0.0, shape_test * (np.log(t0 + eps) - log_scale_test) )

    # Log baseline survival at observed and L times (conditioned on individual L)
    log_S0_L_train = -np.logaddexp( 0.0, shape_train * (np.log(L_train + eps) - log_scale_train) )
    log_S0_L_test = -np.logaddexp( 0.0, shape_test * (np.log(L_test + eps) - log_scale_test) )

    # Grid survival curves conditioned on common threshold t0
    S_ts_train = np.exp( exp_r_z_train * (log_S0_ts_train - log_S0_t0_train) )
    S_ts_test = np.exp( exp_r_z_test * (log_S0_ts_test - log_S0_t0_test) )

    # Observed cumulative hazard and survival conditioned on individual L (Lexis seasonal formulation)
    shape_train_col = shape_train if simple else shape_train[:,None]
    scale_train_col = scale_train if simple else scale_train[:,None]
    shape_test_col = shape_test if simple else shape_test[:,None]
    scale_test_col = scale_test if simple else scale_test[:,None]

    H_train = get_H(y_train, L_train, M_train, lambda u: H0_loglogistic(u, shape_train_col, scale_train_col), gammas, r_z = r_z_train).numpy()
    H_test = get_H(y_test, L_test, M_test, lambda u: H0_loglogistic(u, shape_test_col, scale_test_col), gammas, r_z = r_z_test).numpy()

    S_train = np.exp(-H_train)
    S_test = np.exp(-H_test)

    # IPW-weighted marginal survival curves conditioned on t0
    if simple:
        w_ts_train = np.array([1.0])
        w_ts_test = np.array([1.0])
    else:
        # P(T > L_i | T > t0, x_i, z_i)
        S_L_t0_train = np.exp( exp_r_z_train * (log_S0_L_train - log_S0_t0_train) )
        S_L_t0_test = np.exp( exp_r_z_test * (log_S0_L_test - log_S0_t0_test) )

        # Inverse probability of truncation weights (clipped to limit variance from extreme L_i)
        w_ts_train = 1.0 / np.clip(S_L_t0_train, min_prob, 1.0)
        w_ts_test = 1.0 / np.clip(S_L_t0_test, min_prob, 1.0)
    
    return_dict = {
        "y_train": y_train.astype("float32"),
        "y_test": y_test.astype("float32"),
        "delta_train": delta_train.astype("float32"),
        "delta_test": delta_test.astype("float32"),
        "L_train": L_train.astype("float32"),
        "L_test": L_test.astype("float32"),
        "M_train": M_train.astype("float32"),
        "M_test": M_test.astype("float32"),
        "gammas": gammas,
        "ts_grid": ts_grid,
        "S_ts_train": S_ts_train,
        "S_ts_test": S_ts_test,
        "w_ts_train": w_ts_train,
        "w_ts_test": w_ts_test,
        "S_train": S_train,
        "S_test": S_test,
        "H_train": H_train,
        "H_test": H_test,
        "t0": t0,
        "min_prob": min_prob
    }
    # Convert all values in the dict to numpy
    return {key: format_numpy(return_dict[key]).astype("float32") for key in return_dict}

from scipy.stats import norm
    
def summary_betas(model, colnames):
    beta_summary = model.summary()
    
    beta_hats = []
    beta_ses = []
    beta_statistics = []
    beta_pvalues = []
    beta_CIs = []
    for j, beta in enumerate(beta_summary.columns[1::4]):
        beta_hat = float( beta_summary.iloc[0,j*4+1] )
        se = float( beta_summary.iloc[0,j*4+2] )
    
        test_statistic = beta_hat / se
        p_value = 2.0 * (1.0 - norm.cdf(np.abs(test_statistic)))
        
        lower = float( beta_summary.iloc[0,j*4+3] )
        upper = float( beta_summary.iloc[0,j*4+4] )
    
        beta_hats.append( beta_hat )
        beta_ses.append( se )
        beta_statistics.append( test_statistic )
        beta_pvalues.append( p_value )
        beta_CIs.append("({} ; {})".format(np.round(lower,4), np.round(upper,4)))
    beta_summary = pd.DataFrame({"Coef": beta_hats, "Se": beta_ses, "Z": beta_statistics, "pvalue": beta_pvalues, "CI(95%)": beta_CIs})
    beta_summary.index = colnames
    beta_summary
    return beta_summary