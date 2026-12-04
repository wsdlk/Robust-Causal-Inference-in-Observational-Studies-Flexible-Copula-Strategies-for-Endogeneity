#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(survival)
})

args <- commandArgs(trailingOnly = TRUE)
mode <- if (length(args) >= 1) args[[1]] else "calibration"
final_n <- if (length(args) >= 2) as.integer(args[[2]]) else 3000L
final_reps <- if (length(args) >= 3) as.integer(args[[3]]) else 1000L
kernel_bwmethod <- if (length(args) >= 4) args[[4]] else "normal-reference"

if (mode == "final" && (is.na(final_n) || is.na(final_reps) ||
                         final_n <= 0L || final_reps <= 0L)) {
  stop("For final mode, optional arguments must be positive integers: final <n> <reps>.")
}

set.seed(20260707)
options(warn = 1)

out_dir <- "simulation_outputs"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

normal_score <- function(x) {
  n <- length(x)
  p <- (rank(x, ties.method = "average") - 0.5) / n
  qnorm(p)
}

make_control <- function(d) {
  p_star <- normal_score(d$P)
  w_star <- normal_score(d$W)
  fit <- lm(p_star ~ w_star)
  r <- residuals(fit)
  d$Uhat <- as.numeric((r - mean(r)) / sd(r))
  d
}

make_kernel_control <- function(d, bwmethod = "normal-reference") {
  if (!requireNamespace("np", quietly = TRUE)) {
    stop("Package 'np' is required for the kernel conditional-CDF control.")
  }

  # Estimate F(P_i | W_i) directly, then map the fitted conditional rank to
  # the standard-normal scale. The finite-sample bound prevents qnorm(0/1).
  # A marginal normal-score transform of P is strictly increasing, so
  # F(P_i | W_i) = F(P_i^* | W_i). Estimating the latter avoids allowing the
  # long right tail of an exponential P margin to dominate the bandwidth.
  kernel_data <- data.frame(P_score = normal_score(d$P), W = d$W)
  bw <- np::npcdistbw(P_score ~ W, data = kernel_data, bwmethod = bwmethod)
  fit <- np::npcdist(bws = bw)
  eps <- max(1e-9, 0.5 / nrow(d))
  conditional_rank <- pmax(eps, pmin(1 - eps, as.numeric(fit$condist)))
  kernel_score <- qnorm(conditional_rank)

  # Centering and scaling are innocuous: the outcome intercept absorbs the
  # location shift and the control coefficient absorbs the scale change.
  d$Uhat_kernel <- as.numeric(scale(kernel_score))
  attr(d, "kernel_bw_p") <- unname(bw$ybw[1])
  attr(d, "kernel_bw_w") <- unname(bw$xbw[1])
  d
}

numeric_grad <- function(theta, fn) {
  g <- numeric(length(theta))
  names(g) <- names(theta)
  for (j in seq_along(theta)) {
    h <- 1e-5 * max(1, abs(theta[j]))
    up <- theta
    dn <- theta
    up[j] <- up[j] + h
    dn[j] <- dn[j] - h
    g[j] <- (fn(up) - fn(dn)) / (2 * h)
  }
  g
}

glm_eta <- function(beta, d) {
  eta <- beta["(Intercept)"] + beta["P"] * d$P + beta["W"] * d$W
  if ("U" %in% names(beta)) eta <- eta + beta["U"] * d$U
  if ("Uhat" %in% names(beta)) eta <- eta + beta["Uhat"] * d$Uhat
  if ("Uhat_kernel" %in% names(beta)) {
    eta <- eta + beta["Uhat_kernel"] * d$Uhat_kernel
  }
  as.numeric(eta)
}

ape_glm <- function(beta, d, link) {
  eta <- glm_eta(beta, d)
  alpha <- unname(beta["P"])
  if (link == "log") {
    mean(alpha * exp(eta))
  } else if (link == "logit") {
    pr <- plogis(eta)
    mean(alpha * pr * (1 - pr))
  } else {
    stop("Unknown link.")
  }
}

estimate_glm_ape <- function(d, estimator, outcome) {
  control <- switch(estimator,
                    naive = "",
                    oracle = " + U",
                    scope = " + Uhat",
                    kernel = " + Uhat_kernel")
  rhs <- paste0("P + W", control)
  fam <- if (outcome == "gamma") Gamma(link = "log") else binomial(link = "logit")
  link <- if (outcome == "gamma") "log" else "logit"
  fit <- glm(as.formula(paste0("Y ~ ", rhs)), family = fam, data = d,
             control = glm.control(maxit = 75))
  beta <- coef(fit)
  ape <- ape_glm(beta, d, link)
  v <- vcov(fit)
  f <- function(th) ape_glm(th, d, link)
  grad <- numeric_grad(beta, f)
  se <- as.numeric(sqrt(t(grad) %*% v %*% grad))
  c(ape = ape, se = se, alpha = unname(beta["P"]))
}

rmst_weibull_aft <- function(eta, sigma, tau) {
  lambda <- exp(eta)
  z <- (tau / lambda)^(1 / sigma)
  lambda * gamma(1 + sigma) * pgamma(z, shape = sigma)
}

surv_eta <- function(beta, d) {
  eta <- beta["(Intercept)"] + beta["P"] * d$P + beta["W"] * d$W
  if ("U" %in% names(beta)) eta <- eta + beta["U"] * d$U
  if ("Uhat" %in% names(beta)) eta <- eta + beta["Uhat"] * d$Uhat
  if ("Uhat_kernel" %in% names(beta)) {
    eta <- eta + beta["Uhat_kernel"] * d$Uhat_kernel
  }
  as.numeric(eta)
}

rmst_eta_derivative <- function(eta, sigma, tau) {
  h <- 1e-5 * pmax(1, abs(eta))
  (rmst_weibull_aft(eta + h, sigma, tau) -
     rmst_weibull_aft(eta - h, sigma, tau)) / (2 * h)
}

ape_survival <- function(theta, d, tau) {
  beta <- theta[names(theta) != "Log(scale)"]
  sigma <- exp(theta["Log(scale)"])
  eta <- surv_eta(beta, d)
  alpha <- unname(beta["P"])
  mean(alpha * rmst_eta_derivative(eta, sigma, tau))
}

estimate_survival_ape <- function(d, estimator, tau) {
  control <- switch(estimator,
                    naive = "",
                    oracle = " + U",
                    scope = " + Uhat",
                    kernel = " + Uhat_kernel")
  rhs <- paste0("P + W", control)
  maxiter <- 1000L
  fit <- survreg(as.formula(paste0("Surv(time, status) ~ ", rhs)),
                 data = d, dist = "weibull",
                 control = survreg.control(maxiter = maxiter))
  if (is.null(fit$iter) || fit$iter >= maxiter) {
    stop("Weibull AFT fit did not converge.")
  }
  theta <- c(coef(fit), "Log(scale)" = log(fit$scale))
  ape <- ape_survival(theta, d, tau)
  v <- vcov(fit)
  if (nrow(v) == length(theta)) {
    dimnames(v) <- list(names(theta), names(theta))
    f <- function(th) ape_survival(th, d, tau)
    grad <- numeric_grad(theta, f)
    se <- as.numeric(sqrt(t(grad) %*% v %*% grad))
  } else {
    se <- NA_real_
  }
  c(ape = ape, se = se, alpha = unname(theta["P"]))
}

params_for <- function(outcome, scenario = "moderate_exact") {
  common <- list(
    scenario = scenario,
    p_rate = 1.0,
    rho_pw = 0.447213595499958,
    beta_w = 0.2
  )
  if (scenario == "mild_exact") {
    common$rho_pw <- 0.536875492193159
  } else if (scenario == "strong_exact") {
    common$rho_pw <- 0.362446261154948
  } else if (scenario == "paper_tuned") {
    if (outcome == "gamma") {
      common$rho_pw <- 0.7
    } else if (outcome == "binary") {
      common$rho_pw <- 0.4
    } else {
      common$rho_pw <- 0.5
    }
  }

  if (outcome == "gamma") {
    if (scenario == "paper_tuned") {
      c(common, list(beta0 = 0.5, alpha = 0.1, gamma_u = 0.1, shape = 4.0))
    } else {
      c(common, list(beta0 = 0.75, alpha = 0.14, gamma_u = 0.45, shape = 3.00))
    }
  } else if (outcome == "binary") {
    if (scenario == "paper_tuned") {
      c(common, list(beta0 = -1.8, alpha = 0.5, gamma_u = 0.7))
    } else {
      c(common, list(beta0 = -1.75, alpha = 0.45, gamma_u = 0.65))
    }
  } else if (outcome == "survival") {
    c(common, list(beta0 = 2.3, alpha = -0.2, gamma_u = -0.4,
                   sigma_t = 0.7, tau = 8.0, target_censor = 0.3))
  } else {
    stop("Unknown outcome.")
  }
}

make_base_data <- function(n, pars) {
  # Correlation matrix for the joint latent pair (P_star, W_star).
  sigma_pw <- matrix(
    c(1, pars$rho_pw, pars$rho_pw, 1),
    nrow = 2,
    byrow = TRUE
  )
  # A Cholesky transform converts independent normal draws into the requested
  # bivariate normal draw without introducing a third DGP variable.
  independent_scores <- matrix(rnorm(2 * n), ncol = 2)
  copula_scores <- independent_scores %*% chol(sigma_pw)
  p_star <- copula_scores[, 1]
  W_star <- copula_scores[, 2]
  W <- W_star
  # Exponential inverse-CDF transform. Using the log upper-tail probability is
  # numerically stable even when p_star lies far in the right tail:
  # qexp(Phi(p_star), rate) = -log{1 - Phi(p_star)} / rate.
  P <- -pnorm(p_star, lower.tail = FALSE, log.p = TRUE) / pars$p_rate
  # The oracle control is derived only after the bivariate pair is generated.
  C_control <- (p_star - pars$rho_pw * W_star) /
    sqrt(1 - pars$rho_pw^2)
  data.frame(W = W, W_star = W_star, U = C_control, P = P, P_star = p_star)
}

generate_outcome <- function(d, outcome, pars) {
  if (outcome == "gamma") {
    eta <- pars$beta0 + pars$alpha * d$P + pars$beta_w * d$W + pars$gamma_u * d$U
    mu <- exp(eta)
    d$Y <- rgamma(nrow(d), shape = pars$shape, scale = mu / pars$shape)
  } else if (outcome == "binary") {
    eta <- pars$beta0 + pars$alpha * d$P + pars$beta_w * d$W + pars$gamma_u * d$U
    pr <- plogis(eta)
    d$Y <- rbinom(nrow(d), size = 1, prob = pr)
  } else if (outcome == "survival") {
    eta <- pars$beta0 + pars$alpha * d$P + pars$beta_w * d$W + pars$gamma_u * d$U
    ev <- log(-log(runif(nrow(d))))
    true_time <- exp(eta + pars$sigma_t * ev)
    censor_time <- calibrated_censoring(true_time, pars$target_censor)
    d$time <- pmin(true_time, censor_time)
    d$status <- as.integer(true_time <= censor_time)
    d$Y <- d$time
    d$censor_rate <- mean(d$status == 0)
  } else {
    stop("Unknown outcome.")
  }
  d
}

calibrated_censoring <- function(true_time, target) {
  n <- length(true_time)
  u <- runif(n)
  censor_rate_at <- function(rate) {
    c_time <- -log(u) / rate
    mean(c_time < true_time)
  }
  lower <- 1e-6
  upper <- 10
  while (censor_rate_at(upper) < target && upper < 1e5) upper <- upper * 2
  rate <- uniroot(function(x) censor_rate_at(x) - target,
                  c(lower, upper), tol = 1e-5)$root
  -log(u) / rate
}

true_ape <- function(d, outcome, pars) {
  eta <- pars$beta0 + pars$alpha * d$P + pars$beta_w * d$W + pars$gamma_u * d$U
  if (outcome == "gamma") {
    mean(pars$alpha * exp(eta))
  } else if (outcome == "binary") {
    pr <- plogis(eta)
    mean(pars$alpha * pr * (1 - pr))
  } else if (outcome == "survival") {
    mean(pars$alpha * rmst_eta_derivative(eta, pars$sigma_t, pars$tau))
  } else {
    stop("Unknown outcome.")
  }
}

one_rep <- function(rep_id, outcome, n, pars, kernel_bwmethod) {
  d <- make_base_data(n, pars)
  d <- make_control(d)
  d <- make_kernel_control(d, bwmethod = kernel_bwmethod)
  d <- generate_outcome(d, outcome, pars)
  truth <- true_ape(d, outcome, pars)
  aux <- data.frame(
    rep = rep_id,
    outcome = outcome,
    scenario = pars$scenario,
    sample_size = n,
    true_ape = truth,
    corr_u_uhat = cor(d$U, d$Uhat),
    corr_u_uhat_kernel = cor(d$U, d$Uhat_kernel),
    kernel_bw_p = attr(d, "kernel_bw_p"),
    kernel_bw_w = attr(d, "kernel_bw_w"),
    mean_p = mean(d$P),
    event_rate = if (outcome == "binary") mean(d$Y) else NA_real_,
    censor_rate = if (outcome == "survival") mean(d$status == 0) else NA_real_
  )
  rows <- list()
  for (estimator in c("naive", "oracle", "scope", "kernel")) {
    est <- tryCatch({
      if (outcome %in% c("gamma", "binary")) {
        estimate_glm_ape(d, estimator, outcome)
      } else {
        estimate_survival_ape(d, estimator, pars$tau)
      }
    }, error = function(e) {
      message(sprintf("Replicate %d, %s, %s failed: %s",
                      rep_id, outcome, estimator, conditionMessage(e)))
      c(ape = NA_real_, se = NA_real_, alpha = NA_real_)
    })
    rows[[estimator]] <- cbind(aux, data.frame(
      estimator = estimator,
      ape = unname(est["ape"]),
      se = unname(est["se"]),
      alpha_hat = unname(est["alpha"])
    ))
  }
  do.call(rbind, rows)
}

summarise_results <- function(raw) {
  split_raw <- split(raw, list(raw$outcome, raw$scenario, raw$estimator), drop = TRUE)
  out <- lapply(split_raw, function(x) {
    x <- x[is.finite(x$ape), ]
    err <- x$ape - x$true_ape
    coverage <- if (all(is.na(x$se))) {
      NA_real_
    } else {
      mean(x$true_ape >= x$ape - 1.96 * x$se &
             x$true_ape <= x$ape + 1.96 * x$se, na.rm = TRUE)
    }
    data.frame(
      outcome = x$outcome[1],
      scenario = x$scenario[1],
      estimator = x$estimator[1],
      sample_size = x$sample_size[1],
      n_reps = nrow(x),
      true_ape = mean(x$true_ape),
      mean_est = mean(x$ape),
      bias = mean(err),
      percent_bias = 100 * mean(err) / abs(mean(x$true_ape)),
      empirical_sd = sd(x$ape),
      mc_se = sd(err) / sqrt(nrow(x)),
      rmse = sqrt(mean(err^2)),
      mean_model_se = mean(x$se, na.rm = TRUE),
      coverage = coverage,
      corr_u_uhat = mean(x$corr_u_uhat),
      corr_u_uhat_kernel = mean(x$corr_u_uhat_kernel),
      kernel_bw_p = mean(x$kernel_bw_p),
      kernel_bw_w = mean(x$kernel_bw_w),
      event_rate = mean(x$event_rate, na.rm = TRUE),
      censor_rate = mean(x$censor_rate, na.rm = TRUE)
    )
  })
  ans <- do.call(rbind, out)
  rownames(ans) <- NULL
  ans[order(ans$outcome, ans$scenario,
            match(ans$estimator, c("naive", "oracle", "scope", "kernel"))), ]
}

score_calibration <- function(summary_df) {
  wide <- reshape(summary_df[, c("outcome", "scenario", "estimator", "percent_bias", "rmse", "corr_u_uhat")],
                  idvar = c("outcome", "scenario"), timevar = "estimator", direction = "wide")
  wide$scope_abs_bias <- abs(wide$percent_bias.scope)
  wide$oracle_abs_bias <- abs(wide$percent_bias.oracle)
  wide$naive_abs_bias <- abs(wide$percent_bias.naive)
  wide$score <- wide$scope_abs_bias + wide$oracle_abs_bias + 0.25 * wide$rmse.scope -
    0.10 * wide$naive_abs_bias
  wide[order(wide$outcome, wide$score), ]
}

latex_escape <- function(x) {
  gsub("_", "\\\\_", x, fixed = TRUE)
}

make_latex_tables <- function(summary_df, file) {
  pretty_est <- c(naive = "Naive", oracle = "Oracle",
                  scope = "2sCOPE-GC", kernel = "2sCOPE-Kernel")
  lines <- c(
    "% Auto-generated by simulations_2scope_glm.R",
    "% Values are Monte Carlo summaries of derivative APEs."
  )
  for (outcome in c("gamma", "binary", "survival")) {
    dat <- summary_df[summary_df$outcome == outcome & summary_df$scenario == "paper_tuned", ]
    dat <- dat[match(c("naive", "oracle", "scope", "kernel"), dat$estimator), ]
    caption <- switch(outcome,
                      gamma = "Gamma log-link simulation results.",
                      binary = "Binary logit simulation results.",
                      survival = "Weibull AFT survival simulation results.")
    label <- paste0("tab:sim_", outcome)
    lines <- c(lines,
      "",
      "\\begin{table}[H]",
      "\\centering",
      paste0("\\caption{", caption, "}"),
      paste0("\\label{", label, "}"),
      "\\small",
      "\\begin{tabular}{lrrrrr}",
      "\\toprule",
      "Estimator & True & Mean & Bias & Rel. bias (\\%) & RMSE \\\\",
      "\\midrule"
    )
    for (i in seq_len(nrow(dat))) {
      lines <- c(lines, paste0(
        pretty_est[dat$estimator[i]], " & ",
        sprintf("%.3f", dat$true_ape[i]), " & ",
        sprintf("%.3f", dat$mean_est[i]), " & ",
        sprintf("%.3f", dat$bias[i]), " & ",
        sprintf("%.1f", dat$percent_bias[i]), " & ",
        sprintf("%.3f", dat$rmse[i]), " \\\\"
      ))
    }
    n_text <- sprintf("Each replicate used n = %d.", unique(dat$sample_size)[1])
    valid_reps <- dat$n_reps
    if (length(unique(valid_reps)) == 1L) {
      reps_text <- sprintf("All estimator rows used %d valid Monte Carlo replicates.",
                           unique(valid_reps)[1])
    } else {
      reps_text <- paste0(
        "Valid Monte Carlo replicates were ",
        paste(sprintf("%s = %d", pretty_est[dat$estimator], valid_reps), collapse = ", "),
        "."
      )
    }
    if (outcome == "binary") {
      note <- sprintf("Mean event rate was %.2f.", unique(round(dat$event_rate, 2))[1])
    } else if (outcome == "survival") {
      note <- sprintf("Mean censoring was %.2f; RMST was restricted at tau = %.1f.",
                      unique(round(dat$censor_rate, 2))[1], params_for("survival")$tau)
    } else {
      note <- sprintf("The Gamma outcome used a log link and shape parameter %.1f.",
                      params_for("gamma", "paper_tuned")$shape)
    }
    exposure_note <- sprintf(
      paste0("The continuous endogenous exposure had an Exponential(1) margin; ",
             "the latent Gaussian-copula correlation between the exposure and W was %.1f."),
      params_for(outcome, "paper_tuned")$rho_pw
    )
    lines <- c(lines,
      "\\bottomrule",
      "\\end{tabular}",
      paste0("\\begin{flushleft}\\footnotesize Note: ", note,
             " ", exposure_note, " ", n_text, " ", reps_text,
             " 2sCOPE-GC uses the latent Gaussian-copula regression residual. 2sCOPE-Kernel uses the normal score of a kernel estimate of the conditional exposure CDF with a normal-reference bandwidth. True is the Monte Carlo mean of the data-generating derivative APE; Mean is the mean estimated derivative APE; Bias is Mean minus True; Rel. bias is 100 times Bias divided by the absolute value of True; RMSE is root mean squared error.\\end{flushleft}"),
      "\\end{table}"
    )
  }
  writeLines(lines, file)
}

run_grid <- function(outcomes, scenarios, n, reps, kernel_bwmethod) {
  all_rows <- list()
  k <- 1
  total <- length(outcomes) * length(scenarios) * reps
  counter <- 0
  for (outcome in outcomes) {
    for (scenario in scenarios) {
      pars <- params_for(outcome, scenario)
      for (r in seq_len(reps)) {
        counter <- counter + 1
        if (counter %% 20 == 0) {
          cat(sprintf("[%s] completed %d of %d replicates\n", Sys.time(), counter, total))
          flush.console()
        }
        all_rows[[k]] <- one_rep(r, outcome, n, pars, kernel_bwmethod)
        k <- k + 1
      }
    }
  }
  do.call(rbind, all_rows)
}

if (mode == "calibration") {
  raw <- run_grid(
    outcomes = c("gamma", "binary", "survival"),
    scenarios = c("mild_exact", "moderate_exact", "strong_exact", "paper_tuned"),
    n = 1200,
    reps = 50,
    kernel_bwmethod = kernel_bwmethod
  )
  summary_df <- summarise_results(raw)
  score_df <- score_calibration(summary_df)
  write.csv(raw, file.path(out_dir, "calibration_estimates.csv"), row.names = FALSE)
  write.csv(summary_df, file.path(out_dir, "calibration_summary.csv"), row.names = FALSE)
  write.csv(score_df, file.path(out_dir, "calibration_scores.csv"), row.names = FALSE)
  print(summary_df)
  print(score_df)
} else if (mode == "final") {
  cat(sprintf(paste0("Running final simulations with n = %d and reps = %d per outcome; ",
                     "kernel bandwidth method = %s.\n"),
              final_n, final_reps, kernel_bwmethod))
  raw <- run_grid(
    outcomes = c("gamma", "binary", "survival"),
    scenarios = c("paper_tuned"),
    n = final_n,
    reps = final_reps,
    kernel_bwmethod = kernel_bwmethod
  )
  summary_df <- summarise_results(raw)
  write.csv(raw, file.path(out_dir, "final_estimates.csv"), row.names = FALSE)
  write.csv(summary_df, file.path(out_dir, "final_summary.csv"), row.names = FALSE)
  make_latex_tables(summary_df, file.path(out_dir, "final_latex_tables.tex"))
  print(summary_df)
} else if (mode == "tables") {
  summary_file <- file.path(out_dir, "final_summary.csv")
  if (!file.exists(summary_file)) {
    stop("Cannot find simulation_outputs/final_summary.csv. Run final mode before tables mode.")
  }
  summary_df <- read.csv(summary_file)
  make_latex_tables(summary_df, file.path(out_dir, "final_latex_tables.tex"))
  cat("Wrote simulation_outputs/final_latex_tables.tex from final_summary.csv.\n")
} else {
  stop("Mode must be 'calibration', 'final', or 'tables'.")
}
