import tensorflow as tf
import tensorflow_probability as tfp

tfd = tfp.distributions

EPSILON = 1.0e-3

@tf.function
def boxcox_z(y, mu, sigma, nu, epsilon=EPSILON):
    is_nu_zero = tf.math.abs(nu) < epsilon
    safe_nu = tf.where(is_nu_zero, tf.constant(epsilon, dtype=tf.float32), nu)

    log_ratio = tf.math.log(y) - tf.math.log(mu)
    nu_log_ratio = tf.clip_by_value(safe_nu * log_ratio, -40.0, 40.0)

    pow_case = tf.math.expm1(nu_log_ratio) / (sigma * safe_nu)
    log_case = log_ratio / sigma
    z = tf.where(is_nu_zero, log_case, pow_case)
    return tf.clip_by_value(z, -1.0e4, 1.0e4)

@tf.function
def log_pdf_dmu(y, mu, sigma, nu, tau, epsilon=EPSILON):
    z = boxcox_z(y, mu, sigma, nu, epsilon=epsilon)
    w = (tau + 1.0) / (tau + tf.square(z))
    return (w * z) / (sigma * mu) + (nu / mu) * (w * tf.square(z) - 1.0)

@tf.function
def log_pdf_dsigma(y, mu, sigma, nu, tau, epsilon=EPSILON):
    is_nu_zero = tf.math.abs(nu) < epsilon
    safe_nu = tf.where(is_nu_zero, tf.constant(epsilon, dtype=tf.float32), nu)

    z = boxcox_z(y, mu, sigma, nu, epsilon=epsilon)
    w = (tau + 1.0) / (tau + tf.square(z))

    dist = tfd.StudentT(df=tau, loc=0.0, scale=1.0)
    arg_t = 1.0 / (sigma * tf.math.abs(safe_nu))
    h_sigma_nu_tau = tf.math.exp(dist.log_prob(arg_t) - dist.log_cdf(arg_t))

    trunc_term = tf.where(
        is_nu_zero,
        tf.zeros_like(z),
        h_sigma_nu_tau / (tf.square(sigma) * tf.math.abs(safe_nu)),
    )
    return (w * tf.square(z) - 1.0) / sigma + trunc_term
    

@tf.function
def log_pdf_dnu(y, mu, sigma, nu, tau, epsilon=EPSILON):
    is_nu_zero = tf.math.abs(nu) < epsilon
    safe_nu = tf.where(is_nu_zero, tf.constant(epsilon, dtype=tf.float32), nu)

    z = boxcox_z(y, mu, sigma, nu, epsilon=epsilon)
    w = (tau + 1.0) / (tau + tf.square(z))
    log_ratio = tf.math.log(y) - tf.math.log(mu)

    dist = tfd.StudentT(df=tau, loc=0.0, scale=1.0)
    arg_t = 1.0 / (sigma * tf.math.abs(safe_nu))
    h_sigma_nu_tau = tf.math.exp(dist.log_prob(arg_t) - dist.log_cdf(arg_t))

    dnu_nonzero = (
        w * tf.square(z) / safe_nu
        - log_ratio * (w * tf.square(z) + w * z / (sigma * safe_nu) - 1.0)
        + tf.math.sign(safe_nu) * h_sigma_nu_tau / (sigma * tf.square(safe_nu))
    )
    dnu_zero = log_ratio * (1.0 - 0.5 * w * tf.square(z))
    return tf.where(is_nu_zero, dnu_zero, dnu_nonzero)

@tf.function
def log_pdf_dtau(y, mu, sigma, nu, tau, epsilon=EPSILON):
    is_nu_zero = tf.math.abs(nu) < epsilon
    safe_nu = tf.where(is_nu_zero, tf.constant(epsilon, dtype=tf.float32), nu)

    z = boxcox_z(y, mu, sigma, nu, epsilon=epsilon)
    w = (tau + 1.0) / (tau + tf.square(z))
    arg_t = 1.0 / (sigma * tf.math.abs(safe_nu))

    # Finite-difference approximation for j(sigma, nu, tau) (Rigby & Stasinopoulos, 2006)
    tau_64 = tf.cast(tau, tf.float64)
    arg_t_64 = tf.cast(arg_t, tf.float64)
    h = tf.constant(1.0e-5, dtype=tf.float64)

    dist_plus = tfd.StudentT(df=tau_64 + h, loc=0.0, scale=1.0)
    dist_minus = tfd.StudentT(df=tau_64 - h, loc=0.0, scale=1.0)
    j_sigma_nu_tau_64 = (dist_plus.log_cdf(arg_t_64) - dist_minus.log_cdf(arg_t_64)) / (2.0 * h)
    # Cast function result back to float32
    j_sigma_nu_tau = tf.where(
        is_nu_zero,
        tf.zeros_like(z),
        tf.cast(j_sigma_nu_tau_64, tf.float32),
    )

    return (
        -0.5 * tf.math.log1p(tf.square(z) / tau)
        + w * tf.square(z) / (2.0 * tau)
        + 0.5 * tf.math.digamma((tau + 1.0) / 2.0)
        - 0.5 * tf.math.digamma(tau / 2.0)
        - 1.0 / (2.0 * tau)
        - j_sigma_nu_tau
    )

@tf.custom_gradient
def log_pdf(y, mu, sigma, nu, tau):
    # Enforce float32
    y = tf.cast(y, tf.float32)
    mu = tf.cast(mu, tf.float32)
    sigma = tf.cast(sigma, tf.float32)
    nu = tf.cast(nu, tf.float32)
    tau = tf.cast(tau, tf.float32)

    epsilon = 1.0e-3

    # Transform y into z using the Box-Cox transformation
    z = boxcox_z(y, mu, sigma, nu, epsilon = epsilon)

    is_nu_zero = (tf.math.abs(nu) < epsilon)
    # Ensures nu is never properly zero
    safe_nu = tf.where(is_nu_zero, tf.constant(epsilon, dtype = tf.float32), nu)
    
    # Create T distributions with tau degrees of freedom
    dist = tfp.distributions.StudentT(df = tau, loc = 0.0, scale = 1.0)
    
    # We use log_prob directly! Much more stable.
    log_f_z = dist.log_prob(z)

    arg_t = 1.0 / (sigma * tf.math.abs(safe_nu))
    log_cdf_arg_t = tf.where(is_nu_zero, tf.zeros_like(z), dist.log_cdf( arg_t ))
    
    # Log-Likelihood value
    log_pdf_y = (nu - 1.0) * tf.math.log(y) - nu * tf.math.log(mu) - tf.math.log(sigma) + log_f_z - log_cdf_arg_t

    def custom_derivative(upstream_grad): 
        dlog_pdf_y_mu = log_pdf_dmu(y, mu, sigma, nu, tau)
        dlog_pdf_y_sigma = log_pdf_dsigma(y, mu, sigma, nu, tau)
        dlog_pdf_y_nu = log_pdf_dnu(y, mu, sigma, nu, tau)
        dlog_pdf_y_tau = log_pdf_dtau(y, mu, sigma, nu, tau)
        
        grad_mu = upstream_grad * dlog_pdf_y_mu
        grad_sigma = upstream_grad * dlog_pdf_y_sigma
        grad_nu = upstream_grad * dlog_pdf_y_nu
        grad_tau = upstream_grad * dlog_pdf_y_tau
        
        # Return the derivatives of log_f_y with respect to all arguments (y is None since it is not our interest to differentiate in y)
        return None, grad_mu, grad_sigma, grad_nu, grad_tau
              
    return log_pdf_y, custom_derivative

@tf.function(reduce_retracing=True)
def pdf(y, mu, sigma, nu, tau, epsilon = 1.0e-3):
    y = tf.cast(y, tf.float32)
    mu = tf.cast(mu, tf.float32)
    sigma = tf.cast(sigma, tf.float32)
    nu = tf.cast(nu, tf.float32)
    tau = tf.cast(tau, tf.float32)

    z = boxcox_z(y, mu, sigma, nu, epsilon = epsilon)

    is_nu_zero = (tf.math.abs(nu) < epsilon) 
    # Ensures nu is never properly zero
    safe_nu = tf.where(is_nu_zero, tf.constant(epsilon, dtype = tf.float32), nu)
    
    dist = tfp.distributions.StudentT(df = tau, loc = 0.0, scale = 1.0)
    arg_t = 1.0 / (sigma * tf.math.abs(safe_nu))
    cdf_arg_t = tf.where(is_nu_zero, tf.ones_like(z), dist.cdf( arg_t ))
    pdf_z = dist.prob( z ) / cdf_arg_t
    
    return y**(nu-1)/(mu**nu*sigma) * pdf_z

@tf.custom_gradient
def log_S(y, mu, sigma, nu, tau):
    # Enforce float32
    y = tf.cast(y, tf.float32)
    mu = tf.cast(mu, tf.float32)
    sigma = tf.cast(sigma, tf.float32)
    nu = tf.cast(nu, tf.float32)
    tau = tf.cast(tau, tf.float32)

    epsilon = 1.0e-3
    dist = tfp.distributions.StudentT(df = tau, loc = 0.0, scale = 1.0)
    
    # Transform y into z using the Box-Cox transformation
    z = boxcox_z(y, mu, sigma, nu, epsilon = epsilon)

    is_nu_zero = (tf.math.abs(nu) < epsilon)
    # Ensures nu is never properly zero
    safe_nu = tf.where(is_nu_zero, tf.constant(epsilon, dtype = tf.float32), nu)

    c = 1.0 / (sigma*tf.math.abs(safe_nu))

    log_S_z = dist.log_survival_function(z)
    log_cdf_c_raw = dist.log_cdf(c)
    log_cdf_c = tf.where(is_nu_zero, tf.zeros_like(z), log_cdf_c_raw)
    
    log_S_y = log_S_z - log_cdf_c
    
    def custom_derivative(upstream_grad):
        # h_T(z) = f_T(z) / S_T(z)
        # h_T_z = tf.stop_gradient( tf.math.exp( dist.log_prob(z) - log_S_z ) )
        h_T_z = tf.math.exp( dist.log_prob(z) - log_S_z )
        # r_T(c) = f_T(c) / F_T(c)
        # r_T_c = tf.stop_gradient( tf.math.exp( dist.log_prob(c) - log_cdf_c_raw ) )
        r_T_c = tf.math.exp( dist.log_prob(c) - log_cdf_c_raw )
        
        log_ratio = tf.math.log(y) - tf.math.log(mu)
        nu_log_ratio = tf.clip_by_value(safe_nu * log_ratio, -40.0, 40.0)
        y_mu_nu = tf.where(is_nu_zero, tf.ones_like(z), tf.math.exp(nu_log_ratio))
        dlog_S_y_mu = y_mu_nu * h_T_z / (sigma * mu)
        
        trunc_sigma = tf.where(is_nu_zero, tf.zeros_like(z), r_T_c * c)
        dlog_S_y_sigma = (trunc_sigma + z * h_T_z) / sigma

        dz_dnu_nonzero = ( y_mu_nu * log_ratio - tf.math.expm1(nu_log_ratio) / safe_nu ) / (sigma * safe_nu)
        dz_dnu_zero = 0.5 * tf.square(log_ratio) / sigma
        dz_dnu = tf.where(is_nu_zero, dz_dnu_zero, dz_dnu_nonzero)
        trunc_nu = tf.where(is_nu_zero, tf.zeros_like(z), c / safe_nu * r_T_c)
        dlog_S_y_nu = trunc_nu - dz_dnu * h_T_z

        tau_64 = tf.cast(tau, tf.float64)
        c_64 = tf.cast(c, tf.float64)
        z_64 = tf.cast(z, tf.float64)
        h_step = tf.constant(1e-5, dtype = tf.float64)
        dist_plus = tfp.distributions.StudentT(df = tau_64 + h_step, loc = 0.0, scale = 1.0)
        dist_minus = tfp.distributions.StudentT(df = tau_64 - h_step, loc = 0.0, scale = 1.0)
        k_z_tau_64 = (dist_plus.log_survival_function(z_64) - dist_minus.log_survival_function(z_64)) / (2.0 * h_step)
        j_c_tau_64 = (dist_plus.log_cdf(c_64) - dist_minus.log_cdf(c_64)) / (2.0 * h_step)
        j_c_tau = tf.where(is_nu_zero, tf.zeros_like(z), tf.cast(j_c_tau_64, tf.float32))
        # dlog_S_y_tau = tf.stop_gradient( tf.cast(k_z_tau_64, tf.float32) - j_c_tau )
        dlog_S_y_tau = tf.cast(k_z_tau_64, tf.float32) - j_c_tau
        
        grad_mu = upstream_grad * dlog_S_y_mu
        grad_sigma = upstream_grad * dlog_S_y_sigma
        grad_nu = upstream_grad * dlog_S_y_nu
        grad_tau = upstream_grad * dlog_S_y_tau
        
        # Return the derivatives of log_f_y with respect to all arguments (y is None since it is not our interest to differentiate in y)
        return None, grad_mu, grad_sigma, grad_nu, grad_tau
              
    return log_S_y, custom_derivative

@tf.function(reduce_retracing=True)
def S(y, mu, sigma, nu, tau):
    return tf.math.exp(log_S(y, mu, sigma, nu, tau))
    
@tf.function(reduce_retracing=True)
def cdf(y, mu, sigma, nu, tau, epsilon = 1.0e-3):
    y = tf.cast(y, tf.float32)
    mu = tf.cast(mu, tf.float32)
    sigma = tf.cast(sigma, tf.float32)
    nu = tf.cast(nu, tf.float32)
    tau = tf.cast(tau, tf.float32)

    z = boxcox_z(y, mu, sigma, nu, epsilon = epsilon)

    is_nu_zero = (tf.math.abs(nu) < epsilon)
    # Ensures nu is never properly zero
    safe_nu = tf.where(is_nu_zero, tf.constant(epsilon, dtype = tf.float32), nu)
    
    dist = tfp.distributions.StudentT(df = tau, loc = 0.0, scale = 1.0)
    arg_t = 1.0 / (sigma * tf.math.abs(safe_nu))

    lower_limit = tf.where(
        tf.logical_and(tf.logical_not(is_nu_zero), safe_nu > 0),
        dist.cdf(-arg_t),
        tf.zeros_like(y)
    )
    denom = tf.where(is_nu_zero, tf.ones_like(y), dist.cdf(arg_t))
    
    return (dist.cdf(z) - lower_limit) / denom

@tf.function(reduce_retracing=True)
def ppf(q, mu, sigma, nu, tau, epsilon = 1.0e-3):
    q = tf.cast(q, tf.float32)
    mu = tf.cast(mu, tf.float32)
    sigma = tf.cast(sigma, tf.float32)
    nu = tf.cast(nu, tf.float32)
    tau = tf.cast(tau, tf.float32)
    
    # Tolerance for considering nu to be actually equal to zero
    is_nu_zero = (tf.math.abs(nu) < epsilon)
    
    # If nu is zero, replace it by 1.0e-7 to prevent division by zero
    safe_nu = tf.where(is_nu_zero, tf.constant(epsilon, dtype = tf.float32), nu)

    dist = tfp.distributions.StudentT(df = tau, loc = 0.0, scale = 1.0)
    arg_t = 1.0 / (sigma * tf.math.abs(safe_nu))
    cdf_arg_t = tf.where(is_nu_zero, tf.ones_like(q), dist.cdf( arg_t ))
    
    z_q = tf.where(
        is_nu_zero,
        dist.quantile(q),
        tf.where(
            safe_nu <= 0,
            dist.quantile( q * cdf_arg_t ),
            dist.quantile( 1 - (1-q) * cdf_arg_t )
        )
    )

    y_q = tf.where(
        is_nu_zero,
        mu * tf.math.exp(sigma * z_q),
        mu * (1 + sigma*safe_nu*z_q)**(1/safe_nu)
    )
    
    return y_q

    
