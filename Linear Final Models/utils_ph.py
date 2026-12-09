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


def get_simple_model( dist, theta_init = None, warmup_times = None ):
    '''
        Return a simple model structure considering no covariates. Just the target distribution with independent parameters

        dist: Name of the distribution user wants to fit: ["exponential", "weibull", "lognormal", "loglogistic", "bs", "kwcwg"]
    '''
    dist = dist.lower()
    if(dist == "exponential"):
        parameters = {
            "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None}
        }
        
        def loglikelihood_loss(model, nn_output, data):
            X, y, delta, entry = data
            eps = tf.constant(1.0e-07, dtype=tf.float32)
        
            scale = model.get_variable("scale")
        
            log_h_base = -tf.math.log(scale + eps)
            log_S_base = -y / scale
            log_S_entry = -entry / scale
            
            loglik_terms = delta * log_h_base + log_S_base - log_S_entry
            return -tf.reduce_sum(loglik_terms)

    elif(dist == "weibull"):
        parameters = {
            "shape": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None}
        }
    
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, y, delta, entry = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)
            
            k = model.get_variable("shape")
            lam = model.get_variable("scale")
        
            log_h_base = tf.math.log(k) - k * tf.math.log(lam) + (k-1) * tf.math.log( y + eps )
            log_S_base = - (y / lam)**k
            log_S_entry = - (entry / lam)**k
            
            loglik_terms = delta * log_h_base + log_S_base - log_S_entry
            return -tf.reduce_sum(loglik_terms)
    
    elif(dist == "lognormal"):
        parameters = {
            "mu": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None}
        }
    
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, y, delta, entry = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)
            
            mu = model.get_variable("mu")
            scale = model.get_variable("scale")

            log_y = tf.math.log(y + eps)
            log_entry = tf.math.log(entry + eps)
            
            normal_dist = tfp.distributions.Normal(loc = mu, scale = scale)
            
            # Y ~ Lognormal(mu, sigma) => X = log(Y) ~ N(mu, sigma²)
            # P(Y > y) = P(log(Y) > log(y)) = P(X > log(y)) = S_N( log(y) )
            log_S_base = normal_dist.log_survival_function( log_y )
            # P(Y <= y) = Phi( (log(y) - mu) / sigma ) 
            # Therefore, f_Y(y) = phi( (log(y) - mu)/sigma ) * (y sigma)^(-1) => f_Y(y) = f_X( log_y ) / y
            log_f_base = normal_dist.log_prob(log_y) - log_y
            log_h_base = log_f_base - log_S_base

            log_S_entry = normal_dist.log_survival_function( log_entry )
            
            loglik_terms = delta * log_h_base + log_S_base - log_S_entry
            return -tf.reduce_sum(loglik_terms)
            
    elif(dist == "loglogistic"):
        parameters = {
            "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "shape": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None}
        }
    
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, y, delta, entry = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)
            
            a = model.get_variable("scale")
            b = model.get_variable("shape")

            log_y = tf.math.log(y + eps)
            log_entry = tf.math.log(entry + eps)
            
            log_b = tf.math.log(b)
            log_a = tf.math.log(a)

            log_terms = tf.math.softplus( b*( log_y - log_a ) )
            log_S_base = -log_terms
            log_h_base = log_b - b * log_a + (b-1) * log_y - log_terms

            log_terms_entry = tf.math.softplus( b*( log_entry - log_a ) )
            log_S_entry = -log_terms_entry
            
            loglik_terms = delta * log_h_base + log_S_base - log_S_entry
            return -tf.reduce_sum(loglik_terms)
            
    elif( dist == "bs" ):        
        parameters = {
            "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "shape": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None}
        }
    
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, y, delta, entry = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)
            
            a = model.get_variable("shape")
            b = model.get_variable("scale")
            
            pi = tf.constant( 3.141592653589793, dtype = tf.float32 )
            log_b = tf.math.log(b)
            log_a = tf.math.log(a)

            sqrt_b_y = tf.math.sqrt( b / (y+eps) )
            sqrt_y_b = tf.math.sqrt( y / b )
            normal_dist = tfp.distributions.Normal(loc = 0.0, scale = 1.0)
            z_score = (sqrt_y_b - sqrt_b_y) / a

            # When differentiating this function twice, there are severe numerical problems. i.e. our Hessian matrix will be problematic
            # To fix that, we explicitly use the inverse Mills ratio (equals to the hazard function) expansion as a taylor series
            # log_S_base = normal_dist.log_survival_function(z_score)
            log_S_base = safe_log_sf(z_score)
            
            log_f_base = -tf.math.log(2*tf.math.sqrt(2 * pi)) - log_a - log_b + \
                          tf.math.log( sqrt_b_y + tf.math.pow(sqrt_b_y, 3) ) - (y / b + b / (y + eps) - 2) / (2*a**2)
            log_h_base = log_f_base - log_S_base

            sqrt_b_entry = tf.math.sqrt( b / (entry+eps) )
            sqrt_entry_b = tf.math.sqrt( entry / b )
            z_score_entry = (sqrt_entry_b - sqrt_b_entry) / a
            # log_S_entry = normal_dist.log_survival_function(z_score_entry)
            log_S_entry = safe_log_sf(z_score_entry)

            loglik_terms = delta * log_h_base + log_S_base - log_S_entry
            return -tf.reduce_sum(loglik_terms)
    elif( dist == "bct" or dist == "box-cox-t" ):        
        def softplus_inv(u):
            return tf.math.log(tf.math.exp(u) - 1)

        parameters = {
            "mu": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "sigma": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "nu": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
            "tau": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
        }
    
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, y, delta, entry = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)
            
            mu = model.get_variable("mu")
            sigma = model.get_variable("sigma")
            nu = model.get_variable("nu")
            tau = model.get_variable("tau")

            target_shape = tf.shape(y)
            mu = tf.broadcast_to(mu, target_shape)
            sigma = tf.broadcast_to(sigma, target_shape)
            nu = tf.broadcast_to(nu, target_shape)
            tau = tf.broadcast_to(tau, target_shape)

            log_f_base = bct.log_pdf(y, mu, sigma, nu, tau)            
            log_S_base = bct.log_S(y, mu, sigma, nu, tau)            
            log_h_base = log_f_base - log_S_base

            log_S_entry = bct.log_S(entry, mu, sigma, nu, tau)  
            
            loglik_terms = delta * log_h_base + log_S_base - log_S_entry
            return -tf.reduce_sum(loglik_terms)

    # elif( dist == "inv-gaussian" ):
    #     parameters = {
    #         "mu": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
    #         "lam": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
    #     }

    #     def loglikelihood_loss(model, nn_output, data):
    #         X, y, delta = data
    #         eps = tf.constant(1.0e-7, dtype = tf.float32) 
            
    #         mu = model.get_variable("mu")
    #         lam = model.get_variable("lam")

    #         y_safe = y + eps

    #         inv_gaussian_dist = tfp.distributions.InverseGaussian(loc = mu, concentration = lam)
            
    #         f0 = inv_gaussian_dist.prob(y_safe)
    #         f0 = tf.clip_by_value(f0, 1e-15, 1e15)
    #         log_f0 = tf.math.log(f0)
            
    #         S0 = inv_gaussian_dist.survival_function(y_safe)
    #         S0 = tf.clip_by_value(S0, 1e-15, 1.0)
    #         log_S0 = tf.math.log(S0)
            
    #         log_h0 = log_f0 - log_S0

    #         loglik_terms = delta * log_h0 + log_S0
            
    #         return -tf.reduce_sum(loglik_terms)

    # elif(dist == "inv-weibull"):       
    #     parameters = {
    #         "shape": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
    #         "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None}
    #     }
    
    #     def loglikelihood_loss(model, nn_output, data):
    #         # Unpack your data tuple
    #         X, y, delta = data
    #         eps = tf.constant(1.0e-07, dtype = tf.float32)
            
    #         k = model.get_variable("shape")
    #         lam = model.get_variable("scale")
        
    #         log_S0 = tf.math.log( 1 - tf.math.exp( -1/(y * lam)**k ) )
    #         log_f0 = tf.math.log(k) - k * tf.math.log(lam) - (k+1) * tf.math.log(y + eps) - 1.0/(y * lam)**k
            
    #         loglik_terms = delta * log_f0 + (1-delta) * log_S0
    #         return -tf.reduce_sum(loglik_terms)
    # elif( dist == "inv-gompertz" ):
    #     parameters = {
    #         "shape": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None},
    #         "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "independent", "shape": 1, "init": None, "warmup_time": None}
    #     }
    
    #     def loglikelihood_loss(model, nn_output, data):
    #         X, y, delta = data
            
    #         eps = tf.constant(1.0e-7, dtype = tf.float32)
    #         y_safe = y + eps
            
    #         alpha = model.get_variable("shape")
    #         beta = model.get_variable("scale")
            
    #         alpha = tf.maximum(alpha, eps)
    #         beta = tf.maximum(beta, eps)

    #         beta_y = beta_y_raw = beta / y_safe
    #         e_beta_y_1 = tf.math.exp(beta_y) - 1.0
    #         alpha_beta = alpha / beta

    #         log_alpha = tf.math.log(alpha)
    #         log_y = tf.math.log(y_safe)
    #         log_f0 = log_alpha - 2.0 * log_y - alpha_beta * e_beta_y_1 + beta_y

    #         u = alpha_beta * e_beta_y_1
    #         S0 = 1.0 - tf.math.exp(-u)
    #         S0 = tf.clip_by_value(S0, 1e-15, 1.0)
    #         log_S0 = tf.math.log(S0)

    #         log_h0 = log_f0 - log_S0
    #         # log_f0 = tf.where(tf.math.is_finite(log_f0), log_f0, -250.0)
    #         # log_S0 = tf.where(tf.math.is_finite(log_S0), log_S0, -250.0)

    #         loglik_terms = delta * log_h0 + log_S0
            
    #         return -tf.reduce_sum(loglik_terms)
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
            "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": None, "warmup_time": None}
        }

        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, z, y, delta, entry = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)

            # Scale of the exponential distribution
            scale = model.get_variable("scale", nn_output)
            # Linear coefficients
            beta = model.get_variable("beta")[:,None]

            log_h0 = - tf.math.log(scale + eps)
            log_S0 = - y / scale
            log_S0_entry = - entry / scale

            r_z = tf.matmul(z, beta)
            loglik_terms = delta * ( r_z + log_h0 ) + tf.math.exp(r_z) * (log_S0 - log_S0_entry)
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
            "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": None, "warmup_time": None}
        }
    
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, z, y, delta, entry = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)
            
            k = model.get_variable("shape", nn_output)
            lam = model.get_variable("scale", nn_output)
            beta = model.get_variable("beta")[:,None]

            log_k = tf.math.log(k)
            log_lam = tf.math.log(lam)
            log_y = tf.math.log(y + eps)
            log_entry = tf.math.log(entry + eps)

            log_h0 = log_k - k * log_lam + (k-1)*log_y
            log_S0 = - (y / lam)**k
            log_S0_entry = - (entry / lam)**k
            
            r_z = tf.matmul(z, beta)
            loglik_terms = delta * ( r_z + log_h0 ) + tf.math.exp(r_z) * (log_S0 - log_S0_entry)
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
            "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": None, "warmup_time": None}
        }
    
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, z, y, delta, entry = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)
            
            mu = model.get_variable("mu", nn_output)
            scale = model.get_variable("scale", nn_output)
            beta = model.get_variable("beta")[:,None]

            normal_dist = tfp.distributions.Normal(loc = mu, scale = scale)

            log_y = tf.math.log(y + eps)
            log_entry = tf.math.log(entry + eps)
            
            # Y ~ Lognormal(mu, sigma) => X = log(Y) ~ N(mu, sigma²)
            # P(Y > y) = P(log(Y) > log(y)) = P(X > log(y)) = S_N( log(y) )
            log_S0 = normal_dist.log_survival_function(log_y)
            # P(Y <= y) = Phi( (log(y) - mu) / sigma ) 
            # Therefore, f_Y(y) = phi( (log(y) - mu)/sigma ) * (y sigma)^(-1) => f_Y(y) = f_X( log_y ) / y
            log_f0 = normal_dist.log_prob(log_y) - log_y
            log_h0 = log_f0 - log_S0

            log_S0_entry = normal_dist.log_survival_function(log_entry)
            
            r_z = tf.matmul(z, beta)
            loglik_terms = delta * ( r_z + log_h0 ) + tf.math.exp(r_z) * (log_S0 - log_S0_entry)
            return -tf.reduce_sum(loglik_terms)
            
    elif(dist == "loglogistic"):
        nn_output_size = 2

        def softplus_inv(u):
            return tf.math.log(tf.math.exp(u) - 1)
        
        # parameters = {
        #     "scale": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "nn", "shape": 1, "init": None, "warmup_time": 0},
        #     "shape": {"link": tf.math.exp, "link_inv": tf.math.log, "par_type": "nn", "shape": 1, "init": None, "warmup_time": 0},
        #     "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": beta_init, "warmup_time": 0}
        # }

        parameters = {
            "scale": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "shape": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": None, "warmup_time": None}
        }
    
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, z, y, delta, entry = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)
            
            a = model.get_variable("scale", nn_output)
            b = model.get_variable("shape", nn_output)
            beta = model.get_variable("beta")[:,None]

            log_y = tf.math.log(y + eps)
            log_entry = tf.math.log(entry + eps)
            
            log_b = tf.math.log(b)
            log_a = tf.math.log(a)
            log_terms = tf.math.softplus( b*( log_y - log_a ) )
            log_h0 = log_b - b * log_a + (b-1)*log_y - log_terms
            log_S0 = -log_terms

            log_terms_entry = tf.math.softplus( b*( log_entry - log_a ) )
            log_S0_entry = -log_terms_entry
            
            r_z = tf.matmul(z, beta)
            loglik_terms = delta * ( r_z + log_h0 ) + tf.math.exp(r_z) * (log_S0 - log_S0_entry)
            return -tf.reduce_sum(loglik_terms)
            
    elif( dist == "bs" ):
        nn_output_size = 2
        
        def softplus_inv(u):
            return tf.math.log(tf.math.exp(u) - 1)
        
        parameters = {
            "scale": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "shape": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": None, "warmup_time": None}
        }
    
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, z, y, delta, entry = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)
            
            a = model.get_variable("shape", nn_output)
            b = model.get_variable("scale", nn_output)
            beta = model.get_variable("beta")[:,None]

            pi = tf.constant( 3.141592653589793, dtype = tf.float32 )
            log_y = tf.math.log(y + eps)
            log_entry = tf.math.log(entry + eps)
            
            log_b = tf.math.log(b)
            log_a = tf.math.log(a)

            sqrt_b_y = tf.math.sqrt( b / (y+eps) )
            sqrt_y_b = tf.math.sqrt( y / b )
            log_f0 = -tf.math.log(2*tf.math.sqrt(2 * pi)) - log_a - log_b + tf.math.log( sqrt_b_y + tf.math.pow(sqrt_b_y, 3) ) - (y / b + b / (y + eps) - 2) / (2*a**2)
            z_score = (sqrt_y_b - sqrt_b_y) / a
            
            normal_dist = tfp.distributions.Normal(loc = 0.0, scale = 1.0)
            # log_S0 = normal_dist.log_survival_function(z_score)
            log_S0 = safe_log_sf(z_score)
            
            log_h0 = log_f0 - log_S0

            sqrt_b_entry = tf.math.sqrt( b / (entry+eps) )
            sqrt_entry_b = tf.math.sqrt( entry / b )
            z_score_entry = (sqrt_entry_b - sqrt_b_entry) / a
            # log_S0_entry = normal_dist.log_survival_function(z_score_entry)
            log_S0_entry = safe_log_sf(z_score_entry)
            
            r_z = tf.matmul(z, beta)
            loglik_terms = delta * ( r_z + log_h0 ) + tf.math.exp(r_z) * (log_S0 - log_S0_entry)
            return -tf.reduce_sum(loglik_terms)

    elif( dist == "bct" or dist == "box-cox-t" ):
        nn_output_size = 4

        def softplus_inv(u):
            return tf.math.log(tf.math.exp(u) - 1)

        parameters = {
            "mu": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "sigma": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "nu": {"link": tf.identity, "link_inv": tf.identity, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "tau": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
            "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": None, "warmup_time": None}
        }
    
        def loglikelihood_loss(model, nn_output, data):
            # Unpack your data tuple
            X, z, y, delta, entry = data
            eps = tf.constant(1.0e-07, dtype = tf.float32)
            
            mu = model.get_variable("mu", nn_output)
            sigma = model.get_variable("sigma", nn_output)
            nu = model.get_variable("nu", nn_output)
            tau = model.get_variable("tau", nn_output)
            beta = model.get_variable("beta")[:,None]

            log_f0 = bct.log_pdf(y, mu, sigma, nu, tau)
            log_S0 = bct.log_S(y, mu, sigma, nu, tau)
            log_h0 = log_f0 - log_S0

            log_S0_entry = bct.log_S(entry, mu, sigma, nu, tau)
            
            r_z = tf.matmul(z, beta)
            loglik_terms = delta * ( r_z + log_h0 ) + tf.math.exp(r_z) * (log_S0 - log_S0_entry)
            return -tf.reduce_sum(loglik_terms)
            
    # elif( dist == "inv-gaussian" ):
    #     nn_output_size = 2
        
    #     def softplus_inv(u):
    #         return tf.math.log(tf.math.exp(u) - 1)
        
    #     parameters = {
    #         "mu": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
    #         "lam": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
    #         "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": None, "warmup_time": None}
    #     }

    #     def loglikelihood_loss(model, nn_output, data):
    #         X, z, y, delta = data
    #         eps = tf.constant(1.0e-7, dtype = tf.float32) 
            
    #         mu = model.get_variable("mu", nn_output)
    #         lam = model.get_variable("lam", nn_output)
    #         beta = model.get_variable("beta")[:,None]
            
    #         y_safe = y + eps

    #         inv_gaussian_dist = tfp.distributions.InverseGaussian(loc = mu, concentration = lam)
            
    #         f0 = inv_gaussian_dist.prob(y_safe)
    #         f0 = tf.clip_by_value(f0, 1e-15, 1e15)
    #         log_f0 = tf.math.log(f0)
            
    #         S0 = inv_gaussian_dist.survival_function(y_safe)
    #         S0 = tf.clip_by_value(S0, 1e-15, 1.0)
    #         log_S0 = tf.math.log(S0)
            
    #         log_h0 = log_f0 - log_S0

    #         r_z = tf.matmul(z, beta)
    #         loglik_terms = delta * ( r_z + log_h0 ) + tf.math.exp(r_z) * log_S0
            
    #         return -tf.reduce_sum(loglik_terms)            
            
    # elif(dist == "inv-weibull"):
    #     nn_output_size = 2
        
    #     def softplus_inv(u):
    #         return tf.math.log(tf.math.exp(u) - 1)
        
    #     parameters = {
    #         "shape": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
    #         "scale": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
    #         "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": None, "warmup_time": None}
    #     }
    
    #     def loglikelihood_loss(model, nn_output, data):
    #         # Unpack your data tuple
    #         X, z, y, delta = data
    #         eps = tf.constant(1.0e-07, dtype = tf.float32)
            
    #         k = model.get_variable("shape", nn_output)
    #         lam = model.get_variable("scale", nn_output)
    #         beta = model.get_variable("beta")[:,None]
        
    #         log_f0 = tf.math.log(k) - k * tf.math.log(lam) - (k+1) * tf.math.log(y + eps) - 1.0/(y * lam)**k
    #         log_S0 = tf.math.log( 1 - tf.math.exp( -1/(y * lam)**k ) )
    #         log_h0 = log_f0 - log_S0
            
    #         r_z = tf.matmul(z, beta)
    #         loglik_terms = delta * ( r_z + log_h0 ) + tf.math.exp(r_z) * log_S0
            
    #         return -tf.reduce_sum(loglik_terms)
            
    # elif( dist == "inv-gompertz" ):
    #     nn_output_size = 2
        
    #     def softplus_inv(u):
    #         return tf.math.log(tf.math.exp(u) - 1)
        
    #     parameters = {
    #         "shape": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
    #         "scale": {"link": tf.math.softplus, "link_inv": softplus_inv, "par_type": "nn", "shape": 1, "init": None, "warmup_time": None},
    #         "beta": {"link": tf.identity, "link_inv": tf.identity, "par_type": "independent", "shape": X.shape[1], "init": None, "warmup_time": None}
    #     }
    
    #     def loglikelihood_loss(model, nn_output, data):
    #         X, z, y, delta = data
            
    #         eps = tf.constant(1.0e-7, dtype = tf.float32)
    #         y_safe = y + eps
            
    #         shape = model.get_variable("shape", nn_output)
    #         scale = model.get_variable("scale", nn_output)
    #         beta = model.get_variable("beta")[:,None]
            
    #         shape = tf.maximum(shape, eps)
    #         scale = tf.maximum(scale, eps)

    #         scale_y = scale / y_safe
    #         e_scale_y_1 = tf.math.exp(scale_y) - 1.0
    #         shape_scale = shape / scale

    #         log_shape = tf.math.log(shape)
    #         log_y = tf.math.log(y_safe)
    #         log_f0 = log_shape - 2.0 * log_y - shape_scale * e_scale_y_1 + scale_y

    #         u = shape_scale * e_scale_y_1
    #         S0 = 1.0 - tf.math.exp(-u)
    #         S0 = tf.clip_by_value(S0, 1e-15, 1.0)
    #         log_S0 = tf.math.log(S0)

    #         log_h0 = log_f0 - log_S0

    #         r_z = tf.matmul(z, beta)
    #         loglik_terms = delta * ( r_z + log_h0 ) + tf.math.exp(r_z) * log_S0
            
    #         return -tf.reduce_sum(loglik_terms)
        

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

def get_survival_exp(model, y_train, entry_train, z_train, X_train, y_test, entry_test, z_test, X_test, t0 = 0.25, ngrid = 100, simple = False, min_prob = 0.01):

    if(simple):
        scale_train = model.predict("scale")
        scale_test = model.predict("scale")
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

    # Log baseline survival at observed and entry times (conditioned on individual entry)
    log_S0_train = - y_train / scale_train
    log_S0_entry_train = - entry_train / scale_train
    log_S0_test = - y_test / scale_test
    log_S0_entry_test = - entry_test / scale_test

    # Grid survival curves conditioned on common threshold t0
    # [ S_0(y) / S_0(t0) ]^{e^(z^T beta)}
    S_ts_train = np.exp( exp_r_z_train * (log_S0_ts_train - log_S0_t0_train) )
    S_ts_test = np.exp( exp_r_z_test * (log_S0_ts_test - log_S0_t0_test) )

    # Observed cumulative hazard and survival conditioned on individual entry
    H_train = -exp_r_z_train * (log_S0_train - log_S0_entry_train)
    H_test = -exp_r_z_test * (log_S0_test - log_S0_entry_test)

    S_train = np.exp(-H_train)
    S_test = np.exp(-H_test)

    # IPW-weighted marginal survival curves conditioned on t0
    if simple:
        w_train = np.ones(len(y_train))
        w_test = np.ones(len(y_test))
        S_marg_ipw_train = S_ts_train.flatten()
        S_marg_ipw_test = S_ts_test.flatten()
    else:
        # P(T > L_i | T > t0, x_i, z_i)
        S_entry_t0_train = np.exp( exp_r_z_train * (log_S0_entry_train - log_S0_t0_train) )
        S_entry_t0_test = np.exp( exp_r_z_test * (log_S0_entry_test - log_S0_t0_test) )

        # Inverse probability of truncation weights (clipped to limit variance from extreme L_i)
        w_train = 1.0 / np.clip(S_entry_t0_train, min_prob, 1.0)
        w_test = 1.0 / np.clip(S_entry_t0_test, min_prob, 1.0)

        S_marg_ipw_train = np.average(S_ts_train, axis = 1, weights = w_train)
        S_marg_ipw_test = np.average(S_ts_test, axis = 1, weights = w_test)
    
    return {
        "ts_grid": ts_grid,
        "S_ts_train": S_ts_train,
        "S_ts_test": S_ts_test,
        "S_marg_ipw_train": S_marg_ipw_train,
        "S_marg_ipw_test": S_marg_ipw_test,
        "S_train": S_train,
        "S_test": S_test,
        "H_train": H_train,
        "H_test": H_test
    }

def get_survival_weibull(model, y_train, entry_train, z_train, X_train, y_test, entry_test, z_test, X_test, t0 = 0.25, ngrid = 100, simple = False, min_prob = 0.01):

    if(simple):
        shape_train = model.predict("shape")
        scale_train = model.predict("scale")
        shape_test = shape_train
        scale_test = scale_train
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

    # Log baseline survival at observed and entry times (conditioned on individual entry)
    log_S0_train = -(y_train / scale_train)**shape_train
    log_S0_entry_train = -(entry_train / scale_train)**shape_train
    log_S0_test = -(y_test / scale_test)**shape_test
    log_S0_entry_test = -(entry_test / scale_test)**shape_test

    # Grid survival curves conditioned on common threshold t0
    S_ts_train = np.exp( exp_r_z_train * (log_S0_ts_train - log_S0_t0_train) )
    S_ts_test = np.exp( exp_r_z_test * (log_S0_ts_test - log_S0_t0_test) )

    # Observed cumulative hazard and survival conditioned on individual entry
    H_train = -exp_r_z_train * (log_S0_train - log_S0_entry_train)
    H_test = -exp_r_z_test * (log_S0_test - log_S0_entry_test)

    S_train = np.exp(-H_train)
    S_test = np.exp(-H_test)

    # IPW-weighted marginal survival curves conditioned on t0
    if simple:
        w_train = np.ones(len(y_train))
        w_test = np.ones(len(y_test))
        S_marg_ipw_train = S_ts_train.flatten()
        S_marg_ipw_test = S_ts_test.flatten()
    else:
        # P(T > L_i | T > t0, x_i, z_i)
        S_entry_t0_train = np.exp( exp_r_z_train * (log_S0_entry_train - log_S0_t0_train) )
        S_entry_t0_test = np.exp( exp_r_z_test * (log_S0_entry_test - log_S0_t0_test) )

        # Inverse probability of truncation weights (clipped to limit variance from extreme L_i)
        w_train = 1.0 / np.clip(S_entry_t0_train, min_prob, 1.0)
        w_test = 1.0 / np.clip(S_entry_t0_test, min_prob, 1.0)

        S_marg_ipw_train = np.average(S_ts_train, axis = 1, weights = w_train)
        S_marg_ipw_test = np.average(S_ts_test, axis = 1, weights = w_test)
    
    return {
        "ts_grid": ts_grid,
        "S_ts_train": S_ts_train,
        "S_ts_test": S_ts_test,
        "S_marg_ipw_train": S_marg_ipw_train,
        "S_marg_ipw_test": S_marg_ipw_test,
        "S_train": S_train,
        "S_test": S_test,
        "H_train": H_train,
        "H_test": H_test
    }


def get_survival_lognormal(model, y_train, entry_train, z_train, X_train, y_test, entry_test, z_test, X_test, t0 = 0.25, ngrid = 100, simple = False, min_prob = 0.01):

    eps = 1.0e-7

    if(simple):
        mu_train = model.predict("mu")
        scale_train = model.predict("scale")
        mu_test = mu_train
        scale_test = scale_train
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

    # Log baseline survival at observed and entry times (conditioned on individual entry)
    log_S0_train = norm.logsf( np.log(y_train + eps), loc = mu_train, scale = scale_train )
    log_S0_entry_train = norm.logsf( np.log(entry_train + eps), loc = mu_train, scale = scale_train )
    log_S0_test = norm.logsf( np.log(y_test + eps), loc = mu_test, scale = scale_test )
    log_S0_entry_test = norm.logsf( np.log(entry_test + eps), loc = mu_test, scale = scale_test )

    # Grid survival curves conditioned on common threshold t0
    S_ts_train = np.exp( exp_r_z_train * (log_S0_ts_train - log_S0_t0_train) )
    S_ts_test = np.exp( exp_r_z_test * (log_S0_ts_test - log_S0_t0_test) )

    # Observed cumulative hazard and survival conditioned on individual entry
    H_train = -exp_r_z_train * (log_S0_train - log_S0_entry_train)
    H_test = -exp_r_z_test * (log_S0_test - log_S0_entry_test)

    S_train = np.exp(-H_train)
    S_test = np.exp(-H_test)

    # IPW-weighted marginal survival curves conditioned on t0
    if simple:
        w_train = np.ones(len(y_train))
        w_test = np.ones(len(y_test))
        S_marg_ipw_train = S_ts_train.flatten()
        S_marg_ipw_test = S_ts_test.flatten()
    else:
        # P(T > L_i | T > t0, x_i, z_i)
        S_entry_t0_train = np.exp( exp_r_z_train * (log_S0_entry_train - log_S0_t0_train) )
        S_entry_t0_test = np.exp( exp_r_z_test * (log_S0_entry_test - log_S0_t0_test) )

        # Inverse probability of truncation weights (clipped to limit variance from extreme L_i)
        w_train = 1.0 / np.clip(S_entry_t0_train, min_prob, 1.0)
        w_test = 1.0 / np.clip(S_entry_t0_test, min_prob, 1.0)

        S_marg_ipw_train = np.average(S_ts_train, axis = 1, weights = w_train)
        S_marg_ipw_test = np.average(S_ts_test, axis = 1, weights = w_test)
    
    return {
        "ts_grid": ts_grid,
        "S_ts_train": S_ts_train,
        "S_ts_test": S_ts_test,
        "S_marg_ipw_train": S_marg_ipw_train,
        "S_marg_ipw_test": S_marg_ipw_test,
        "S_train": S_train,
        "S_test": S_test,
        "H_train": H_train,
        "H_test": H_test
    }


def get_survival_loglogistic(model, y_train, entry_train, z_train, X_train, y_test, entry_test, z_test, X_test, t0 = 0.25, ngrid = 100, simple = False, min_prob = 0.01):

    eps = 1.0e-7

    if(simple):
        scale_train = model.predict("scale")
        shape_train = model.predict("shape")
        scale_test = scale_train
        shape_test = shape_train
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

    # Log baseline survival at observed and entry times (conditioned on individual entry)
    log_S0_train = -np.logaddexp( 0.0, shape_train * (np.log(y_train + eps) - log_scale_train) )
    log_S0_entry_train = -np.logaddexp( 0.0, shape_train * (np.log(entry_train + eps) - log_scale_train) )
    log_S0_test = -np.logaddexp( 0.0, shape_test * (np.log(y_test + eps) - log_scale_test) )
    log_S0_entry_test = -np.logaddexp( 0.0, shape_test * (np.log(entry_test + eps) - log_scale_test) )

    # Grid survival curves conditioned on common threshold t0
    S_ts_train = np.exp( exp_r_z_train * (log_S0_ts_train - log_S0_t0_train) )
    S_ts_test = np.exp( exp_r_z_test * (log_S0_ts_test - log_S0_t0_test) )

    # Observed cumulative hazard and survival conditioned on individual entry
    H_train = -exp_r_z_train * (log_S0_train - log_S0_entry_train)
    H_test = -exp_r_z_test * (log_S0_test - log_S0_entry_test)

    S_train = np.exp(-H_train)
    S_test = np.exp(-H_test)

    # IPW-weighted marginal survival curves conditioned on t0
    if simple:
        w_train = np.ones(len(y_train))
        w_test = np.ones(len(y_test))
        S_marg_ipw_train = S_ts_train.flatten()
        S_marg_ipw_test = S_ts_test.flatten()
    else:
        # P(T > L_i | T > t0, x_i, z_i)
        S_entry_t0_train = np.exp( exp_r_z_train * (log_S0_entry_train - log_S0_t0_train) )
        S_entry_t0_test = np.exp( exp_r_z_test * (log_S0_entry_test - log_S0_t0_test) )

        # Inverse probability of truncation weights (clipped to limit variance from extreme L_i)
        w_train = 1.0 / np.clip(S_entry_t0_train, min_prob, 1.0)
        w_test = 1.0 / np.clip(S_entry_t0_test, min_prob, 1.0)

        S_marg_ipw_train = np.average(S_ts_train, axis = 1, weights = w_train)
        S_marg_ipw_test = np.average(S_ts_test, axis = 1, weights = w_test)
    
    return {
        "ts_grid": ts_grid,
        "S_ts_train": S_ts_train,
        "S_ts_test": S_ts_test,
        "S_marg_ipw_train": S_marg_ipw_train,
        "S_marg_ipw_test": S_marg_ipw_test,
        "S_train": S_train,
        "S_test": S_test,
        "H_train": H_train,
        "H_test": H_test
    }

from scipy.stats import norm

def get_survival_bs(model, y_train, entry_train, z_train, X_train, y_test, entry_test, z_test, X_test, t0 = 0.25, ngrid = 100, simple = False, min_prob = 0.01):

    eps = 1.0e-7

    if(simple):
        shape_train = model.predict("shape")
        scale_train = model.predict("scale")
        shape_test = shape_train
        scale_test = scale_train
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

    # Log baseline survival on the common grid (conditioned on t0):
    # log S0(t) = log(1 - Phi( (sqrt(t/b) - sqrt(b/t)) / a ))
    z_ts_train = ( np.sqrt((ts_grid + eps) / scale_train) - np.sqrt(scale_train / (ts_grid + eps)) ) / shape_train
    z_t0_train = ( np.sqrt((t0 + eps) / scale_train) - np.sqrt(scale_train / (t0 + eps)) ) / shape_train
    log_S0_ts_train = norm.logsf(z_ts_train)
    log_S0_t0_train = norm.logsf(z_t0_train)

    z_ts_test = ( np.sqrt((ts_grid + eps) / scale_test) - np.sqrt(scale_test / (ts_grid + eps)) ) / shape_test
    z_t0_test = ( np.sqrt((t0 + eps) / scale_test) - np.sqrt(scale_test / (t0 + eps)) ) / shape_test
    log_S0_ts_test = norm.logsf(z_ts_test)
    log_S0_t0_test = norm.logsf(z_t0_test)

    # Log baseline survival at observed and entry times (conditioned on individual entry)
    z_train_obs = ( np.sqrt((y_train + eps) / scale_train) - np.sqrt(scale_train / (y_train + eps)) ) / shape_train
    z_entry_train = ( np.sqrt((entry_train + eps) / scale_train) - np.sqrt(scale_train / (entry_train + eps)) ) / shape_train
    log_S0_train = norm.logsf(z_train_obs)
    log_S0_entry_train = norm.logsf(z_entry_train)

    z_test_obs = ( np.sqrt((y_test + eps) / scale_test) - np.sqrt(scale_test / (y_test + eps)) ) / shape_test
    z_entry_test = ( np.sqrt((entry_test + eps) / scale_test) - np.sqrt(scale_test / (entry_test + eps)) ) / shape_test
    log_S0_test = norm.logsf(z_test_obs)
    log_S0_entry_test = norm.logsf(z_entry_test)

    # Grid survival curves conditioned on common threshold t0
    S_ts_train = np.exp( exp_r_z_train * (log_S0_ts_train - log_S0_t0_train) )
    S_ts_test = np.exp( exp_r_z_test * (log_S0_ts_test - log_S0_t0_test) )

    # Observed cumulative hazard and survival conditioned on individual entry
    H_train = -exp_r_z_train * (log_S0_train - log_S0_entry_train)
    H_test = -exp_r_z_test * (log_S0_test - log_S0_entry_test)

    S_train = np.exp(-H_train)
    S_test = np.exp(-H_test)

    # IPW-weighted marginal survival curves conditioned on t0
    if simple:
        w_train = np.ones(len(y_train))
        w_test = np.ones(len(y_test))
        S_marg_ipw_train = S_ts_train.flatten()
        S_marg_ipw_test = S_ts_test.flatten()
    else:
        # P(T > L_i | T > t0, x_i, z_i)
        S_entry_t0_train = np.exp( exp_r_z_train * (log_S0_entry_train - log_S0_t0_train) )
        S_entry_t0_test = np.exp( exp_r_z_test * (log_S0_entry_test - log_S0_t0_test) )

        # Inverse probability of truncation weights (clipped to limit variance from extreme L_i)
        w_train = 1.0 / np.clip(S_entry_t0_train, min_prob, 1.0)
        w_test = 1.0 / np.clip(S_entry_t0_test, min_prob, 1.0)

        S_marg_ipw_train = np.average(S_ts_train, axis = 1, weights = w_train)
        S_marg_ipw_test = np.average(S_ts_test, axis = 1, weights = w_test)
    
    return {
        "ts_grid": ts_grid,
        "S_ts_train": S_ts_train,
        "S_ts_test": S_ts_test,
        "S_marg_ipw_train": S_marg_ipw_train,
        "S_marg_ipw_test": S_marg_ipw_test,
        "S_train": S_train,
        "S_test": S_test,
        "H_train": H_train,
        "H_test": H_test
    }

def get_survival_bct(model, y_train, entry_train, z_train, X_train, y_test, entry_test, z_test, X_test, t0 = 0.25, ngrid = 100, simple = False, min_prob = 0.01):

    if(simple):
        mu_train = model.predict("mu")
        sigma_train = model.predict("sigma")
        nu_train = model.predict("nu")
        tau_train = model.predict("tau")

        mu_test = mu_train
        sigma_test = sigma_train
        nu_test = nu_train
        tau_test = tau_train

        exp_r_z_train = 1.0
        exp_r_z_test = 1.0
    else:
        preds_train = model.predict(X_train)
        mu_train = preds_train["mu"].numpy().flatten()
        sigma_train = preds_train["sigma"].numpy().flatten()
        nu_train = preds_train["nu"].numpy().flatten()
        tau_train = preds_train["tau"].numpy().flatten()

        preds_test = model.predict(X_test)
        mu_test = preds_test["mu"].numpy().flatten()
        sigma_test = preds_test["sigma"].numpy().flatten()
        nu_test = preds_test["nu"].numpy().flatten()
        tau_test = preds_test["tau"].numpy().flatten()

        beta = model.predict("beta")[:,None]

        r_z_train = np.dot( z_train, beta ).flatten()
        exp_r_z_train = np.exp(r_z_train)

        r_z_test = np.dot( z_test, beta ).flatten()
        exp_r_z_test = np.exp(r_z_test)

    ts_grid = np.linspace(t0, np.max(np.concatenate([y_train, y_test])), ngrid)[:,None]

    # Log baseline survival on the common grid (conditioned on t0)
    log_S0_ts_train = np.asarray( bct.log_S(ts_grid, mu_train, sigma_train, nu_train, tau_train) )
    log_S0_t0_train = np.asarray( bct.log_S(t0, mu_train, sigma_train, nu_train, tau_train) )
    log_S0_ts_test = np.asarray( bct.log_S(ts_grid, mu_test, sigma_test, nu_test, tau_test) )
    log_S0_t0_test = np.asarray( bct.log_S(t0, mu_test, sigma_test, nu_test, tau_test) )

    # Log baseline survival at observed and entry times (conditioned on individual entry)
    log_S0_train = np.asarray( bct.log_S(y_train, mu_train, sigma_train, nu_train, tau_train) )
    log_S0_entry_train = np.asarray( bct.log_S(entry_train, mu_train, sigma_train, nu_train, tau_train) )
    log_S0_test = np.asarray( bct.log_S(y_test, mu_test, sigma_test, nu_test, tau_test) )
    log_S0_entry_test = np.asarray( bct.log_S(entry_test, mu_test, sigma_test, nu_test, tau_test) )

    # Grid survival curves conditioned on common threshold t0
    S_ts_train = np.exp( exp_r_z_train * (log_S0_ts_train - log_S0_t0_train) )
    S_ts_test = np.exp( exp_r_z_test * (log_S0_ts_test - log_S0_t0_test) )

    # Observed cumulative hazard and survival conditioned on individual entry
    H_train = -exp_r_z_train * (log_S0_train - log_S0_entry_train)
    H_test = -exp_r_z_test * (log_S0_test - log_S0_entry_test)

    S_train = np.exp(-H_train)
    S_test = np.exp(-H_test)

    # IPW-weighted marginal survival curves conditioned on t0
    if simple:
        w_train = np.ones(len(y_train))
        w_test = np.ones(len(y_test))
        S_marg_ipw_train = S_ts_train.flatten()
        S_marg_ipw_test = S_ts_test.flatten()
    else:
        # P(T > L_i | T > t0, x_i, z_i)
        S_entry_t0_train = np.exp( exp_r_z_train * (log_S0_entry_train - log_S0_t0_train) )
        S_entry_t0_test = np.exp( exp_r_z_test * (log_S0_entry_test - log_S0_t0_test) )

        # Inverse probability of truncation weights (clipped to limit variance from extreme L_i)
        w_train = 1.0 / np.clip(S_entry_t0_train, min_prob, 1.0)
        w_test = 1.0 / np.clip(S_entry_t0_test, min_prob, 1.0)

        S_marg_ipw_train = np.average(S_ts_train, axis = 1, weights = w_train)
        S_marg_ipw_test = np.average(S_ts_test, axis = 1, weights = w_test)
    
    return {
        "ts_grid": ts_grid,
        "S_ts_train": S_ts_train,
        "S_ts_test": S_ts_test,
        "S_marg_ipw_train": S_marg_ipw_train,
        "S_marg_ipw_test": S_marg_ipw_test,
        "S_train": S_train,
        "S_test": S_test,
        "H_train": H_train,
        "H_test": H_test
    }
  
    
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