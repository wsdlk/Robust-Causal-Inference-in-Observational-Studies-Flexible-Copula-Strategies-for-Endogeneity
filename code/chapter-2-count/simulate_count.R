# =====================================================================
# Simulation study
#
# Models:
#   1. Naive QML
#   2. 2sCOPE-CountQML      (standardized Gaussian-copula control)
#   3. 2sCOPE-CountQML-NP   (nonparametric conditional-PIT control)
#   4. 2sCOPE-CountML       (standardized Gaussian-copula control)
#   5. 2sCOPE-CountML-NP    (nonparametric conditional-PIT control)
#
# IMPORTANT:
# Both GC and NP controls are on the STANDARD NORMAL scale.
#
# Therefore they share the same true delta.
# =====================================================================


# ---------------------------------------------------------------------
# 1. Packages
# ---------------------------------------------------------------------

library(Formula)
library(lme4)
library(mvtnorm)
library(np)


# =====================================================================
# 2. Helper functions
# =====================================================================


# ---------------------------------------------------------------------
# True quantile function for a two-component normal mixture
#
# F_P(p) =
#   pi * Phi((p-mu1)/sd1)
#   + (1-pi) * Phi((p-mu2)/sd2)
#
# The inverse has no closed form, so use numerical inversion.
# ---------------------------------------------------------------------

qnormMix <- function(u,
                     mean1,
                     sd1,
                     mean2,
                     sd2,
                     p.mix = 0.5) {
  
  # Avoid exactly 0 or 1
  u <- pmax(
    1e-10,
    pmin(1 - 1e-10, u)
  )
  
  # Mixture CDF
  Fmix <- function(x) {
    
    p.mix *
      pnorm(
        x,
        mean = mean1,
        sd = sd1
      ) +
      
      (1 - p.mix) *
      pnorm(
        x,
        mean = mean2,
        sd = sd2
      )
  }
  
  # Wide search interval
  lower <- min(
    mean1 - 10 * sd1,
    mean2 - 10 * sd2
  )
  
  upper <- max(
    mean1 + 10 * sd1,
    mean2 + 10 * sd2
  )
  
  # Numerically invert mixture CDF
  out <- vapply(
    u,
    function(prob) {
      
      uniroot(
        function(x) Fmix(x) - prob,
        interval = c(lower, upper)
      )$root
      
    },
    numeric(1)
  )
  
  return(out)
}


# ---------------------------------------------------------------------
# Empirical Gaussian-rank transformation
#
# X  -->  Phi^{-1}{F_hat_X(X)}
# ---------------------------------------------------------------------

normal_score <- function(x) {
  
  n <- length(x)
  
  u <- rank(
    x,
    ties.method = "average"
  ) / (n + 1)
  
  qnorm(u)
}


# ---------------------------------------------------------------------
# Extract P and W from a Formula object
#
# Example:
#
#     y ~ p + w | p
#
# First RHS  = variables in outcome model
# Second RHS = endogenous variable
# ---------------------------------------------------------------------

extract_pw <- function(formula, data) {
  
  F.formula <- as.Formula(formula)
  
  # Design matrix for outcome equation
  x <- as.matrix(
    model.matrix(
      F.formula,
      data = data,
      rhs = 1
    )
  )
  
  # Endogenous variable
  endox <- as.matrix(
    model.part(
      F.formula,
      data = data,
      rhs = 2
    )
  )
  
  # Remove intercept if Formula added one
  if ("(Intercept)" %in% colnames(endox)) {
    
    endox <- endox[
      ,
      colnames(endox) != "(Intercept)",
      drop = FALSE
    ]
  }
  
  # This simulation has one endogenous variable
  if (ncol(endox) != 1) {
    stop("This code assumes one endogenous variable.")
  }
  
  # Identify exogenous covariates
  exog_names <- setdiff(
    colnames(x),
    c(
      "(Intercept)",
      colnames(endox)
    )
  )
  
  if (length(exog_names) > 0) {
    
    w <- x[
      ,
      exog_names,
      drop = FALSE
    ]
    
  } else {
    
    w <- NULL
  }
  
  list(
    p = as.numeric(endox[, 1]),
    w = w
  )
}


# =====================================================================
# 3. Control-function estimators
# =====================================================================


# ---------------------------------------------------------------------
# Gaussian-copula control
#
# Step 1:
#   P -> Z_P = Phi^{-1}{F_P(P)}
#
# Step 2:
#   W -> Z_W = Phi^{-1}{F_W(W)}
#
# Step 3:
#   Regress Z_P on Z_W
#
# Step 4:
#   Obtain epsilon
#
# Step 5:
#   STANDARDIZE epsilon
#
#       S_GC = epsilon / sd(epsilon)
#
# This is the key modification.
# ---------------------------------------------------------------------

make_gc_control <- function(formula, data) {
  
  pw <- extract_pw(
    formula = formula,
    data = data
  )
  
  p <- pw$p
  w <- pw$w
  
  # ------------------------------------------------------------
  # Gaussianize P
  # ------------------------------------------------------------
  
  p_star <- normal_score(p)
  
  
  # ------------------------------------------------------------
  # No W case
  # ------------------------------------------------------------
  
  if (is.null(w)) {
    
    epsilon <- p_star -
      mean(p_star)
    
    gc_control <- as.numeric(
      scale(epsilon)
    )
    
    return(gc_control)
  }
  
  
  # ------------------------------------------------------------
  # Gaussianize W
  # ------------------------------------------------------------
  
  n <- nrow(w)
  k <- ncol(w)
  
  w_star <- matrix(
    NA_real_,
    nrow = n,
    ncol = k
  )
  
  for (j in seq_len(k)) {
    
    w_star[, j] <-
      normal_score(w[, j])
  }
  
  
  # ------------------------------------------------------------
  # First-stage regression
  #
  # Z_P = gamma0 + Z_W gamma + epsilon
  # ------------------------------------------------------------
  
  stage1 <- lm.fit(
    x = cbind(1, w_star),
    y = p_star
  )
  
  epsilon <- stage1$residuals
  
  
  # ------------------------------------------------------------
  # STANDARDIZE residual
  #
  # Var(S_GC) = 1
  # ------------------------------------------------------------
  
  gc_control <- as.numeric(
    scale(
      epsilon,
      center = TRUE,
      scale = TRUE
    )
  )
  
  return(gc_control)
}


# ---------------------------------------------------------------------
# Nonparametric control
#
# Estimate
#
#       F(P | W)
#
# nonparametrically and construct
#
#       S_NP =
#       Phi^{-1}{ F_hat(P | W) }
#
# The conditional PIT is naturally on a standard-normal scale.
# ---------------------------------------------------------------------

make_np_control <- function(formula, data) {
  
  pw <- extract_pw(
    formula = formula,
    data = data
  )
  
  p <- pw$p
  w <- pw$w
  
  n <- length(p)
  
  
  # ------------------------------------------------------------
  # No W: conditional CDF becomes marginal CDF
  # ------------------------------------------------------------
  
  if (is.null(w)) {
    
    u <- rank(
      p,
      ties.method = "average"
    ) / (n + 1)
    
    np_control <- qnorm(u)
    
    return(np_control)
  }
  
  
  # ------------------------------------------------------------
  # Prepare data for np package
  # ------------------------------------------------------------
  
  ydat_np <- data.frame(
    p = p
  )
  
  xdat_np <- as.data.frame(w)
  
  colnames(xdat_np) <- paste0(
    "w",
    seq_len(ncol(xdat_np))
  )
  
  
  # ------------------------------------------------------------
  # Select bandwidth for F(P | W)
  # ------------------------------------------------------------
  
  bw <- np::npcdistbw(
    ydat = ydat_np,
    xdat = xdat_np
  )
  
  
  # ------------------------------------------------------------
  # Estimate F(P_i | W_i)
  # at each observed point
  # ------------------------------------------------------------
  
  cdf_fit <- np::npcdist(
    bws = bw,
    txdat = xdat_np,
    tydat = ydat_np
  )
  
  
  Fhat <- as.numeric(
    cdf_fit$condist
  )
  
  
  # ------------------------------------------------------------
  # Check output
  # ------------------------------------------------------------
  
  if (length(Fhat) != n) {
    
    stop(
      "npcdist returned ",
      length(Fhat),
      " observations; expected ",
      n,
      "."
    )
  }
  
  
  if (any(!is.finite(Fhat))) {
    
    stop(
      "npcdist returned non-finite CDF values."
    )
  }
  
  
  # ------------------------------------------------------------
  # Keep probabilities away from 0 and 1
  # ------------------------------------------------------------
  
  bound <- 1 / (n + 1)
  
  Fhat <- pmax(
    bound,
    pmin(
      1 - bound,
      Fhat
    )
  )
  
  
  # ------------------------------------------------------------
  # Conditional-PIT control
  # ------------------------------------------------------------
  
  np_control <- qnorm(Fhat)
  
  
  if (any(!is.finite(np_control))) {
    
    stop(
      "NP control contains non-finite values."
    )
  }
  
  
  return(np_control)
}


# =====================================================================
# 4. Outcome models
# =====================================================================


# ---------------------------------------------------------------------
# Naive QML
# ---------------------------------------------------------------------

naive_qml <- function(formula, data) {
  
  F.formula <- as.Formula(formula)
  
  outcome_formula <- formula(
    F.formula,
    lhs = 1,
    rhs = 1
  )
  
  glm(
    outcome_formula,
    data = data,
    family = quasipoisson(
      link = "log"
    )
  )
}


# ---------------------------------------------------------------------
# CountQML with a supplied control function
#
# Works for either:
#
#   S_GC
# or
#   S_NP
# ---------------------------------------------------------------------

fit_count_qml <- function(formula,
                          data,
                          control) {
  
  F.formula <- as.Formula(formula)
  
  outcome_formula <- formula(
    F.formula,
    lhs = 1,
    rhs = 1
  )
  
  df2 <- data
  
  df2$control_function <- control
  
  
  second_stage_formula <- update(
    outcome_formula,
    . ~ . + control_function
  )
  
  
  glm(
    second_stage_formula,
    data = df2,
    family = quasipoisson(
      link = "log"
    )
  )
}


# ---------------------------------------------------------------------
# CountML with a supplied control function
#
# Works for either:
#
#   S_GC
# or
#   S_NP
#
# Observation-specific random effect integrates Gaussian
# residual heterogeneity.
# ---------------------------------------------------------------------

fit_count_ml <- function(formula,
                         data,
                         control) {
  
  F.formula <- as.Formula(formula)
  
  outcome_formula <- formula(
    F.formula,
    lhs = 1,
    rhs = 1
  )
  
  df2 <- data
  
  df2$control_function <- control
  
  df2$obs_id <- factor(
    seq_len(nrow(df2))
  )
  
  
  second_stage_formula <- update(
    outcome_formula,
    . ~ .
    + control_function
    + (1 | obs_id)
  )
  
  
  lme4::glmer(
    second_stage_formula,
    data = df2,
    family = poisson(
      link = "log"
    ),
    control = lme4::glmerControl(
      optimizer = "bobyqa"
    )
  )
}


# =====================================================================
# 5. Simulation settings
# =====================================================================

set.seed(123)

args <- commandArgs(trailingOnly = TRUE)
nsim <- if (length(args) >= 2L) as.integer(args[2L]) else 100L
n <- if (length(args) >= 1L) as.integer(args[1L]) else 4000L
stopifnot(is.finite(n), n > 1L, is.finite(nsim), nsim > 0L)


# ---------------------------------------------------------------------
# Structural parameters
# ---------------------------------------------------------------------

mu_true <- 1

alpha_true <- 1

beta_true <- -1


rho_xw <- 0.5

rho_xtau <- 0.5

sigma_tau <- 1


# ---------------------------------------------------------------------
# COMMON TRUE DELTA
#
# Both controls are standardized:
#
# S_GC =
#   epsilon / sqrt(1-rho_xw^2)
#
# S_NP =
#   Phi^{-1}{F(P | W)}
#
# Under Gaussian copula:
#
# S_GC = S_NP
#
# Therefore:
#
# delta =
# sigma_tau * rho_xtau /
# sqrt(1-rho_xw^2)
# ---------------------------------------------------------------------

delta_true <-
  sigma_tau *
  rho_xtau /
  sqrt(
    1 - rho_xw^2
  )


cat(
  "\nCommon true delta =",
  round(delta_true, 6),
  "\n\n"
)

# Should be:
#
# 0.577350


# ---------------------------------------------------------------------
# Additional heterogeneity
# ---------------------------------------------------------------------

rate_upsilon <- 5


# =====================================================================
# 6. Storage
# =====================================================================


estimates_naive_qml <- matrix(
  NA_real_,
  nrow = nsim,
  ncol = 3,
  dimnames = list(
    NULL,
    c(
      "Intercept",
      "Alpha",
      "Beta"
    )
  )
)


estimates_qml_gc <- matrix(
  NA_real_,
  nrow = nsim,
  ncol = 4,
  dimnames = list(
    NULL,
    c(
      "Intercept",
      "Alpha",
      "Beta",
      "Delta"
    )
  )
)


estimates_qml_np <- matrix(
  NA_real_,
  nrow = nsim,
  ncol = 4,
  dimnames = list(
    NULL,
    c(
      "Intercept",
      "Alpha",
      "Beta",
      "Delta"
    )
  )
)


estimates_ml_gc <- matrix(
  NA_real_,
  nrow = nsim,
  ncol = 4,
  dimnames = list(
    NULL,
    c(
      "Intercept",
      "Alpha",
      "Beta",
      "Delta"
    )
  )
)


estimates_ml_np <- matrix(
  NA_real_,
  nrow = nsim,
  ncol = 4,
  dimnames = list(
    NULL,
    c(
      "Intercept",
      "Alpha",
      "Beta",
      "Delta"
    )
  )
)


# =====================================================================
# 7. Main simulation loop
# =====================================================================

for (m in seq_len(nsim)) {
  
  cat(
    "Running simulation:",
    m,
    "of",
    nsim,
    "\n"
  )
  
  
  # -------------------------------------------------------------------
  # Latent Gaussian variables
  #
  # Column 1: latent P
  # Column 2: latent W
  # Column 3: latent tau
  # -------------------------------------------------------------------
  
  sigma_matrix <- matrix(
    c(
      1,
      rho_xw,
      rho_xtau,
      
      rho_xw,
      1,
      0,
      
      rho_xtau,
      0,
      1
    ),
    nrow = 3,
    byrow = TRUE
  )
  
  
  latent <- mvtnorm::rmvnorm(
    n,
    mean = c(
      0,
      0,
      0
    ),
    sigma = sigma_matrix
  )
  
  
  # -------------------------------------------------------------------
  # Endogenous variable P
  #
  # Mixture-normal marginal
  # Gaussian copula dependence is preserved.
  # -------------------------------------------------------------------
  
  p_obs <- qnormMix(
    u = pnorm(latent[, 1]),
    mean1 = -2,
    sd1 = 1,
    mean2 = 2,
    sd2 = 1,
    p.mix = 0.5
  )
  
  
  # -------------------------------------------------------------------
  # Exogenous W
  #
  # Exponential marginal
  # -------------------------------------------------------------------
  
  w_obs <- qexp(
    pnorm(latent[, 2])
  )
  
  
  # -------------------------------------------------------------------
  # Endogenous latent heterogeneity
  # -------------------------------------------------------------------
  
  tau <-
    sigma_tau *
    latent[, 3]
  
  
  # -------------------------------------------------------------------
  # Additional independent heterogeneity
  # -------------------------------------------------------------------
  
  upsilon <-
    rexp(
      n,
      rate = rate_upsilon
    ) -
    1 / rate_upsilon
  
  
  xi <- tau + upsilon
  
  
  # -------------------------------------------------------------------
  # Outcome
  # -------------------------------------------------------------------
  
  linpred <-
    mu_true +
    alpha_true * p_obs +
    beta_true * w_obs +
    xi
  
  
  lambda <- exp(
    linpred
  )
  
  
  y <- rpois(
    n,
    lambda = lambda
  )
  
  
  # -------------------------------------------------------------------
  # Analysis data
  # -------------------------------------------------------------------
  
  data_sim <- data.frame(
    y = y,
    p = p_obs,
    w = w_obs
  )
  
  
  formula_str <-
    "y ~ p + w | p"
  
  
  # ===================================================================
  # Construct controls
  # ===================================================================
  
  
  # -------------------------------------------------------------------
  # Gaussian-copula control
  #
  # STANDARDIZED residual
  # -------------------------------------------------------------------
  
  control_gc <- make_gc_control(
    formula = formula_str,
    data = data_sim
  )
  
  
  # -------------------------------------------------------------------
  # NP conditional-PIT control
  # -------------------------------------------------------------------
  
  control_np <- tryCatch(
    
    make_np_control(
      formula = formula_str,
      data = data_sim
    ),
    
    error = function(e) {
      
      message(
        "NP control failed in simulation ",
        m,
        ": ",
        conditionMessage(e)
      )
      
      NULL
    }
  )
  
  
  # -------------------------------------------------------------------
  # Diagnostic in first replication
  #
  # GC should have mean about 0, SD exactly 1.
  # NP should have mean near 0, SD near 1.
  # Their correlation should be high under Gaussian copula.
  # -------------------------------------------------------------------
  
  if (
    m == 1 &&
    !is.null(control_np)
  ) {
    
    cat(
      "\nControl-function diagnostics:\n"
    )
    
    print(
      round(
        data.frame(
          GC_mean = mean(control_gc),
          GC_SD = sd(control_gc),
          NP_mean = mean(control_np),
          NP_SD = sd(control_np),
          Correlation =
            cor(
              control_gc,
              control_np
            )
        ),
        4
      )
    )
    
    cat("\n")
  }
  
  
  # ===================================================================
  # Fit models
  # ===================================================================
  
  
  # -------------------------------------------------------------------
  # 1. Naive QML
  # -------------------------------------------------------------------
  
  naive_mod <- tryCatch(
    
    naive_qml(
      formula = formula_str,
      data = data_sim
    ),
    
    error = function(e) {
      
      message(
        "Naive QML failed: ",
        conditionMessage(e)
      )
      
      NULL
    }
  )
  
  
  # -------------------------------------------------------------------
  # 2. CountQML - Gaussian control
  # -------------------------------------------------------------------
  
  qml_gc_mod <- tryCatch(
    
    fit_count_qml(
      formula = formula_str,
      data = data_sim,
      control = control_gc
    ),
    
    error = function(e) {
      
      message(
        "CountQML-GC failed: ",
        conditionMessage(e)
      )
      
      NULL
    }
  )
  
  
  # -------------------------------------------------------------------
  # 3. CountQML - NP control
  # -------------------------------------------------------------------
  
  qml_np_mod <- NULL
  
  
  if (!is.null(control_np)) {
    
    qml_np_mod <- tryCatch(
      
      fit_count_qml(
        formula = formula_str,
        data = data_sim,
        control = control_np
      ),
      
      error = function(e) {
        
        message(
          "CountQML-NP failed: ",
          conditionMessage(e)
        )
        
        NULL
      }
    )
  }
  
  
  # -------------------------------------------------------------------
  # 4. CountML - Gaussian control
  # -------------------------------------------------------------------
  
  ml_gc_mod <- tryCatch(
    
    fit_count_ml(
      formula = formula_str,
      data = data_sim,
      control = control_gc
    ),
    
    error = function(e) {
      
      message(
        "CountML-GC failed: ",
        conditionMessage(e)
      )
      
      NULL
    }
  )
  
  
  # -------------------------------------------------------------------
  # 5. CountML - NP control
  # -------------------------------------------------------------------
  
  ml_np_mod <- NULL
  
  
  if (!is.null(control_np)) {
    
    ml_np_mod <- tryCatch(
      
      fit_count_ml(
        formula = formula_str,
        data = data_sim,
        control = control_np
      ),
      
      error = function(e) {
        
        message(
          "CountML-NP failed: ",
          conditionMessage(e)
        )
        
        NULL
      }
    )
  }
  
  
  # ===================================================================
  # Store estimates
  # ===================================================================
  
  
  if (!is.null(naive_mod)) {
    
    estimates_naive_qml[m, ] <-
      coef(naive_mod)
  }
  
  
  if (!is.null(qml_gc_mod)) {
    
    estimates_qml_gc[m, ] <-
      coef(qml_gc_mod)
  }
  
  
  if (!is.null(qml_np_mod)) {
    
    estimates_qml_np[m, ] <-
      coef(qml_np_mod)
  }
  
  
  if (!is.null(ml_gc_mod)) {
    
    estimates_ml_gc[m, ] <-
      lme4::fixef(
        ml_gc_mod
      )
  }
  
  
  if (!is.null(ml_np_mod)) {
    
    estimates_ml_np[m, ] <-
      lme4::fixef(
        ml_np_mod
      )
  }
}


# =====================================================================
# 8. True values
# =====================================================================


# ---------------------------------------------------------------------
# Conditional-mean intercept for QML
#
# This is NOT exactly mu_true because remaining heterogeneity
# enters through exp(xi).
# ---------------------------------------------------------------------

sigma_eta_sq <-
  sigma_tau^2 *
  (
    1 -
      rho_xtau^2 /
      (1 - rho_xw^2)
  )


# log E[exp(upsilon)]
log_mgf_upsilon <-
  -1 / rate_upsilon +
  log(
    rate_upsilon /
      (rate_upsilon - 1)
  )


mu_true_qml <-
  mu_true +
  0.5 * sigma_eta_sq +
  log_mgf_upsilon


# ---------------------------------------------------------------------
# Truth vectors
# ---------------------------------------------------------------------

true_naive <- c(
  NA,
  alpha_true,
  beta_true
)


true_qml <- c(
  mu_true_qml,
  alpha_true,
  beta_true,
  delta_true
)


# Because the remaining heterogeneity includes shifted exponential
# heterogeneity, the glmer Gaussian random-effect likelihood is not
# exactly the true likelihood. Therefore the ML intercept is left NA.
true_ml <- c(
  NA,
  alpha_true,
  beta_true,
  delta_true
)


# =====================================================================
# 9. Summary function
# =====================================================================

summarize_results <- function(estimates,
                              true_values,
                              model_name) {
  
  cat(
    "\n---",
    model_name,
    "---\n"
  )
  
  
  # Number of successful runs
  successful_runs <- colSums(
    is.finite(estimates)
  )
  
  
  # Monte Carlo mean
  mean_estimates <- apply(
    estimates,
    2,
    function(x) {
      
      if (!any(is.finite(x))) {
        return(NA_real_)
      }
      
      mean(
        x[
          is.finite(x)
        ]
      )
    }
  )
  
  
  # Monte Carlo standard deviation
  sd_estimates <- apply(
    estimates,
    2,
    function(x) {
      
      x <- x[
        is.finite(x)
      ]
      
      if (length(x) < 2) {
        return(NA_real_)
      }
      
      sd(x)
    }
  )
  
  
  # Bias
  bias <-
    mean_estimates -
    true_values
  
  
  # Standardized Monte Carlo bias
  t_bias <-
    abs(bias) /
    sd_estimates
  
  
  results <- data.frame(
    True = true_values,
    Mean_Est = mean_estimates,
    Std_Dev = sd_estimates,
    Bias = bias,
    T_Bias = t_bias,
    Successful_Runs = successful_runs
  )
  
  
  print(
    round(
      results,
      4
    )
  )
}


# =====================================================================
# 10. Print results
# =====================================================================

summarize_results(
  estimates_naive_qml,
  true_naive,
  "Naive QML"
)


summarize_results(
  estimates_qml_gc,
  true_qml,
  "2sCOPE-CountQML-GC"
)


summarize_results(
  estimates_qml_np,
  true_qml,
  "2sCOPE-CountQML-NP"
)


summarize_results(
  estimates_ml_gc,
  true_ml,
  "2sCOPE-CountML-GC"
)




summarize_results(
  estimates_ml_np,
  true_ml,
  "2sCOPE-CountML-NP"
)
