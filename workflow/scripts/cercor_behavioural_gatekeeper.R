#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(performance)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 11L) {
  stop("Expected 11 paths: input CSV and 10 output files.")
}

input_csv <- args[[1]]
models_path <- args[[2]]
coefficients_path <- args[[3]]
lrt_path <- args[[4]]
r2_path <- args[[5]]
ci_path <- args[[6]]
diagnostics_path <- args[[7]]
qq_path <- args[[8]]
influence_path <- args[[9]]
decision_path <- args[[10]]
session_path <- args[[11]]

for (path in args[-1]) {
  if (file.exists(path)) stop(sprintf("Refusing to overwrite output: %s", path))
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
}

atomic_target <- function(path) paste0(path, ".tmp-", Sys.getpid())
atomic_finish <- function(temp, path) {
  if (!file.rename(temp, path)) stop(sprintf("Atomic rename failed: %s", path))
}
atomic_csv <- function(value, path) {
  temp <- atomic_target(path)
  on.exit(unlink(temp), add = TRUE)
  write.csv(value, temp, row.names = FALSE, na = "")
  atomic_finish(temp, path)
}
atomic_json <- function(value, path) {
  temp <- atomic_target(path)
  on.exit(unlink(temp), add = TRUE)
  write_json(value, temp, auto_unbox = TRUE, pretty = TRUE, digits = 17, null = "null", na = "null")
  atomic_finish(temp, path)
}
atomic_rds <- function(value, path) {
  temp <- atomic_target(path)
  on.exit(unlink(temp), add = TRUE)
  saveRDS(value, temp, compress = "xz")
  atomic_finish(temp, path)
}
atomic_text <- function(value, path) {
  temp <- atomic_target(path)
  on.exit(unlink(temp), add = TRUE)
  writeLines(value, temp, useBytes = TRUE)
  atomic_finish(temp, path)
}
bind_rows_fill <- function(frames) {
  columns <- unique(unlist(lapply(frames, names), use.names = FALSE))
  normalized <- lapply(frames, function(frame) {
    for (column in setdiff(columns, names(frame))) frame[[column]] <- NA
    frame[, columns, drop = FALSE]
  })
  do.call(rbind, normalized)
}

data <- read.csv(input_csv, stringsAsFactors = FALSE, check.names = FALSE, na.strings = "<NA>")
synthetic_test <- identical(Sys.getenv("RATE_CERCOR_BEHAVIOURAL_SYNTHETIC_TEST"), "1")
required <- c(
  "event_id", "subject_id", "dyad_id", "self_rate", "other_rate_within",
  "other_rate_between", "latency", "time_within_run", "run", "duration_s",
  "lag2_available", "other_rate_lag2_within", "other_rate_lag2_between",
  "self_rate_z", "other_rate_within_z"
)
missing <- setdiff(required, names(data))
if (length(missing)) stop(sprintf("Analysis CSV is missing: %s", paste(missing, collapse = ", ")))
if (!synthetic_test && (nrow(data) != 4747L || length(unique(data$subject_id)) != 30L || length(unique(data$dyad_id)) != 15L)) {
  stop("Primary sample identity failed in the R backend.")
}
if (synthetic_test && (nrow(data) < 200L || length(unique(data$subject_id)) < 10L || length(unique(data$dyad_id)) < 5L)) {
  stop("Synthetic integration data are too small for backend validation.")
}
if (anyDuplicated(data$event_id)) stop("Duplicate event IDs in analysis input.")
data$subject_id <- factor(data$subject_id)
data$dyad_id <- factor(data$dyad_id)
data$lag2_available <- as.logical(data$lag2_available)
joint_data <- data[data$lag2_available, , drop = FALSE]
if (!synthetic_test && nrow(joint_data) != 4642L) stop("Joint lag-2 sample must contain 4,642 rows.")
if (synthetic_test && nrow(joint_data) < 180L) stop("Synthetic joint sample is too small.")

optimizer_control <- function(name) {
  if (identical(name, "bobyqa")) {
    lmerControl(optimizer = "bobyqa", calc.derivs = TRUE, optCtrl = list(maxfun = 200000L))
  } else if (identical(name, "nloptwrap")) {
    lmerControl(optimizer = "nloptwrap", calc.derivs = TRUE, optCtrl = list(maxeval = 200000L))
  } else stop("Unknown optimizer")
}

extract_diagnostics <- function(model, optimizer) {
  optinfo <- model@optinfo
  code <- optinfo$conv$opt
  if (is.list(code)) code <- code$code
  code <- suppressWarnings(as.integer(code[[1]]))
  messages <- optinfo$conv$lme4$messages
  if (is.null(messages)) messages <- character()
  gradient <- optinfo$derivs$gradient
  hessian <- optinfo$derivs$Hessian
  scaled_gradient <- tryCatch(
    as.numeric(solve(chol(hessian), gradient)),
    error = function(e) rep(NA_real_, length(gradient))
  )
  eigenvalues <- tryCatch(
    eigen(hessian, symmetric = TRUE, only.values = TRUE)$values,
    error = function(e) NA_real_
  )
  finite_hessian <- all(is.finite(hessian)) && all(is.finite(eigenvalues))
  positive_definite <- finite_hessian && min(eigenvalues) > 0
  eigen_ratio <- if (positive_definite) min(eigenvalues) / max(eigenvalues) else NA_real_
  likelihood <- as.numeric(logLik(model))
  estimates_finite <- all(is.finite(fixef(model))) && all(is.finite(getME(model, "theta")))
  max_scaled_gradient <- if (length(scaled_gradient) && all(is.finite(scaled_gradient))) {
    max(abs(scaled_gradient))
  } else Inf
  acceptable <- isTRUE(code == 0L) && length(messages) == 0L && estimates_finite &&
    is.finite(likelihood) && max_scaled_gradient <= 0.002 && positive_definite &&
    is.finite(eigen_ratio) && eigen_ratio >= 1e-6
  list(
    optimizer = optimizer,
    optimizer_code = code,
    lme4_messages = as.list(messages),
    estimates_and_likelihood_finite = estimates_finite && is.finite(likelihood),
    log_likelihood = likelihood,
    raw_gradient = as.list(as.numeric(gradient)),
    scaled_gradient = as.list(as.numeric(scaled_gradient)),
    maximum_absolute_scaled_gradient = max_scaled_gradient,
    raw_hessian = lapply(seq_len(nrow(hessian)), function(i) as.list(as.numeric(hessian[i, ]))),
    hessian_eigenvalues = as.list(as.numeric(eigenvalues)),
    hessian_finite = finite_hessian,
    hessian_positive_definite = positive_definite,
    hessian_minimum_to_maximum_eigenvalue_ratio = eigen_ratio,
    singular = isTRUE(isSingular(model, tol = 1e-4)),
    accepted = acceptable
  )
}

fit_once <- function(formula, model_data, optimizer) {
  fit <- tryCatch(
    lmerTest::lmer(
      formula = formula,
      data = model_data,
      REML = FALSE,
      control = optimizer_control(optimizer)
    ),
    error = function(e) e
  )
  if (inherits(fit, "error")) {
    return(list(model = NULL, diagnostics = list(
      optimizer = optimizer, accepted = FALSE, singular = NA,
      fitting_error = conditionMessage(fit)
    )))
  }
  list(model = fit, diagnostics = extract_diagnostics(fit, optimizer))
}

fit_optimizer_sequence <- function(formula, model_data, focal) {
  primary <- fit_once(formula, model_data, "bobyqa")
  attempts <- list(primary$diagnostics)
  selected <- primary
  if (!isTRUE(primary$diagnostics$accepted)) {
    retry <- fit_once(formula, model_data, "nloptwrap")
    attempts <- c(attempts, list(retry$diagnostics))
    if (isTRUE(primary$diagnostics$accepted) && isTRUE(retry$diagnostics$accepted)) {
      ll_diff <- abs(as.numeric(logLik(primary$model)) - as.numeric(logLik(retry$model)))
      b1 <- unname(fixef(primary$model)[[focal]])
      b2 <- unname(fixef(retry$model)[[focal]])
      coef_diff <- abs(b1 - b2)
      tolerance <- 1e-4 * (1 + abs(b1))
      if (ll_diff > 1e-4 || coef_diff > tolerance) {
        stop("Optimizers materially disagree; stopped without selecting a result.")
      }
      selected <- primary
    } else if (isTRUE(retry$diagnostics$accepted)) {
      selected <- retry
    }
  }
  list(model = selected$model, diagnostics = selected$diagnostics, attempts = attempts)
}

random_terms <- c(
  "(1 | subject_id) + (0 + other_rate_within | subject_id) + (1 | dyad_id)",
  "(1 | subject_id) + (1 | dyad_id)",
  "(1 | subject_id)"
)
random_labels <- c(
  "uncorrelated_participant_intercept_slope_plus_dyad_intercept",
  "participant_intercept_plus_dyad_intercept",
  "participant_intercept_only"
)

make_formula <- function(outcome, fixed, random) {
  as.formula(sprintf("%s ~ %s + %s", outcome, paste(fixed, collapse = " + "), random))
}

dyad_at_boundary <- function(model) {
  vc <- as.data.frame(VarCorr(model))
  rows <- vc$grp == "dyad_id" & is.na(vc$var2)
  any(rows) && max(vc$sdcor[rows], na.rm = TRUE) <= 1e-4
}

fit_confirmatory_family <- function(model_data, outcome, full_fixed, reduced_fixed, focal, label) {
  all_attempts <- list()
  for (level in seq_along(random_terms)) {
    full_formula <- make_formula(outcome, full_fixed, random_terms[[level]])
    reduced_formula <- make_formula(outcome, reduced_fixed, random_terms[[level]])
    full <- fit_optimizer_sequence(full_formula, model_data, focal)
    reduced <- fit_optimizer_sequence(reduced_formula, model_data, focal)
    all_attempts[[random_labels[[level]]]] <- list(full = full$attempts, reduced = reduced$attempts)
    converged <- isTRUE(full$diagnostics$accepted) && isTRUE(reduced$diagnostics$accepted)
    singular <- converged && (isTRUE(full$diagnostics$singular) || isTRUE(reduced$diagnostics$singular))
    if (converged && !singular) {
      return(list(
        full = full$model, reduced = reduced$model,
        full_diagnostics = full$diagnostics, reduced_diagnostics = reduced$diagnostics,
        optimizer_attempts = all_attempts, random_level = level,
        random_structure = random_labels[[level]], label = label
      ))
    }
    if (level == 2L && (singular || !converged)) {
      fitted_models <- Filter(Negate(is.null), list(full$model, reduced$model))
      boundary <- length(fitted_models) > 0L && any(vapply(fitted_models, dyad_at_boundary, logical(1)))
      if (!boundary) {
        stop(sprintf("%s did not establish dyad variance at the boundary; participant-only fallback is prohibited.", label))
      }
    }
  }
  stop(sprintf("No acceptable prespecified random-effects structure for %s.", label))
}

fit_same_structure <- function(model_data, outcome, fixed, focal, random_level, label, standardized = FALSE) {
  random <- random_terms[[random_level]]
  if (standardized && random_level == 1L) {
    random <- "(1 | subject_id) + (0 + other_rate_within_z | subject_id) + (1 | dyad_id)"
  }
  result <- fit_optimizer_sequence(make_formula(outcome, fixed, random), model_data, focal)
  if (!isTRUE(result$diagnostics$accepted) || isTRUE(result$diagnostics$singular)) {
    stop(sprintf("%s did not support the random structure established by its confirmatory family.", label))
  }
  list(model = result$model, diagnostics = result$diagnostics, attempts = result$attempts)
}

primary_full_fixed <- c("other_rate_within", "other_rate_between", "latency", "time_within_run", "run")
primary_reduced_fixed <- setdiff(primary_full_fixed, "other_rate_within")
primary <- fit_confirmatory_family(
  data, "self_rate", primary_full_fixed, primary_reduced_fixed,
  "other_rate_within", "primary_adjacent_rate"
)

duration <- fit_same_structure(
  data, "self_rate", c(primary_full_fixed, "duration_s"), "other_rate_within",
  primary$random_level, "duration_adjusted_legacy_sensitivity"
)
standardized <- fit_same_structure(
  data, "self_rate_z",
  c("other_rate_within_z", "other_rate_between", "latency", "time_within_run", "run"),
  "other_rate_within_z", primary$random_level, "primary_standardized_refit", standardized = TRUE
)

joint_full_fixed <- c(
  "other_rate_within", "other_rate_between", "other_rate_lag2_within",
  "other_rate_lag2_between", "latency", "time_within_run", "run"
)
joint_reduced_fixed <- setdiff(joint_full_fixed, "other_rate_within")
joint <- fit_confirmatory_family(
  joint_data, "self_rate", joint_full_fixed, joint_reduced_fixed,
  "other_rate_within", "joint_lag2_specificity"
)

coefficient_table <- function(model, label) {
  tab <- as.data.frame(coef(summary(model, ddf = "Satterthwaite")))
  tab$term <- rownames(tab)
  rownames(tab) <- NULL
  names(tab) <- c("estimate", "std_error", "df", "statistic", "p_value", "term")
  tab$model <- label
  tab$inference_role <- "supporting_coefficient_level_Satterthwaite_not_confirmatory"
  tab[, c("model", "term", "estimate", "std_error", "statistic", "df", "p_value", "inference_role")]
}

coefficients <- do.call(rbind, list(
  coefficient_table(primary$full, "primary_adjacent_rate"),
  coefficient_table(duration$model, "duration_adjusted_legacy_sensitivity"),
  coefficient_table(standardized$model, "primary_standardized_refit"),
  coefficient_table(joint$full, "joint_lag2_specificity")
))

lrt_row <- function(family, label) {
  if (nobs(family$full) != nobs(family$reduced) ||
      !identical(rownames(model.frame(family$full)), rownames(model.frame(family$reduced)))) {
    stop(sprintf("%s full and reduced models do not use identical rows.", label))
  }
  comparison <- anova(family$reduced, family$full, refit = FALSE)
  df <- comparison$Df[[2]]
  if (!isTRUE(df == 1)) stop(sprintf("%s LRT did not have exactly one degree of freedom.", label))
  data.frame(
    model = label,
    focal_term = "other_rate_within",
    likelihood_ratio_chi_square = comparison$Chisq[[2]],
    df = df,
    p_value = comparison$`Pr(>Chisq)`[[2]],
    confirmatory_decision_gate = TRUE,
    stringsAsFactors = FALSE
  )
}
lrt <- rbind(lrt_row(primary, "primary_adjacent_rate"), lrt_row(joint, "joint_lag2_specificity"))

r2_values <- function(model) {
  value <- performance::r2_nakagawa(model)
  c(marginal = unname(value$R2_marginal), conditional = unname(value$R2_conditional))
}
r2_rows <- list()
for (entry in list(
  list(model = primary$full, label = "primary_adjacent_rate", role = "full"),
  list(model = primary$reduced, label = "primary_adjacent_rate", role = "reduced_without_adjacent_within"),
  list(model = duration$model, label = "duration_adjusted_legacy_sensitivity", role = "full"),
  list(model = joint$full, label = "joint_lag2_specificity", role = "full"),
  list(model = joint$reduced, label = "joint_lag2_specificity", role = "reduced_without_adjacent_within")
)) {
  value <- r2_values(entry$model)
  r2_rows[[length(r2_rows) + 1L]] <- data.frame(
    model = entry$label, role = entry$role, marginal_r2 = value[["marginal"]],
    conditional_r2 = value[["conditional"]], stringsAsFactors = FALSE
  )
}
r2 <- do.call(rbind, r2_rows)
for (label in c("primary_adjacent_rate", "joint_lag2_specificity")) {
  full <- r2[r2$model == label & r2$role == "full", "marginal_r2"]
  reduced <- r2[r2$model == label & grepl("reduced", r2$role), "marginal_r2"]
  r2 <- rbind(r2, data.frame(
    model = label, role = "incremental_adjacent_within_full_minus_reduced",
    marginal_r2 = full - reduced, conditional_r2 = NA_real_, stringsAsFactors = FALSE
  ))
}

profile_or_bootstrap_ci <- function(model, focal, label) {
  method <- "profile_likelihood"
  value <- tryCatch(
      suppressMessages(confint(model, parm = focal, level = 0.95, method = "profile", signames = FALSE)),
    error = function(e) NULL
  )
  if (is.null(value)) {
    method <- "parametric_bootstrap_2000"
    set.seed(2026090341L)
    value <- tryCatch(
      suppressMessages(confint(model, parm = focal, level = 0.95, method = "boot", nsim = 2000L, boot.type = "perc", signames = FALSE)),
      error = function(e) stop(sprintf("Profile CI and frozen bootstrap fallback failed for %s: %s", label, conditionMessage(e)))
    )
  }
  data.frame(model = label, term = focal, confidence_level = 0.95, method = method,
             lower = value[1, 1], upper = value[1, 2], stringsAsFactors = FALSE)
}
confidence_intervals <- rbind(
  profile_or_bootstrap_ci(primary$full, "other_rate_within", "primary_adjacent_rate"),
  profile_or_bootstrap_ci(joint$full, "other_rate_within", "joint_lag2_specificity")
)

design_diagnostics <- function(model) {
  matrix <- model.matrix(model)
  rank <- qr(matrix)$rank
  non_intercept <- matrix[, colnames(matrix) != "(Intercept)", drop = FALSE]
  scaled <- scale(non_intercept)
  scaled <- scaled[, apply(scaled, 2, function(x) all(is.finite(x))), drop = FALSE]
  condition_number <- if (ncol(scaled)) kappa(scaled, exact = TRUE) else NA_real_
  vif <- if (ncol(scaled) > 1L) {
    inverse <- tryCatch(solve(cor(scaled)), error = function(e) matrix(NA_real_, ncol(scaled), ncol(scaled)))
    setNames(as.numeric(diag(inverse)), colnames(scaled))
  } else setNames(1, colnames(scaled))
  list(
    rows = nrow(matrix), columns = ncol(matrix), rank = rank, full_rank = rank == ncol(matrix),
    condition_number_method = "2-norm condition number of centered unit-SD non-intercept fixed-effects columns",
    condition_number = condition_number,
    condition_warning = is.finite(condition_number) && condition_number > 30,
    condition_severe = is.finite(condition_number) && condition_number > 100,
    vif = as.list(vif),
    vif_warning_terms = as.list(names(vif)[is.finite(vif) & vif > 5]),
    vif_severe_terms = as.list(names(vif)[is.finite(vif) & vif > 10])
  )
}

residual_diagnostics <- function(model, model_data, label) {
  residual <- residuals(model)
  fitted <- fitted(model)
  standardized <- residual / sigma(model)
  centered <- residual - mean(residual)
  sd_value <- sd(residual)
  skewness <- mean(centered^3) / sd_value^3
  excess_kurtosis <- mean(centered^4) / sd_value^4 - 3
  qq_rank <- rank(standardized, ties.method = "first")
  list(
    summary = list(
      model = label, residual_minimum = min(residual), residual_q1 = unname(quantile(residual, 0.25)),
      residual_median = median(residual), residual_mean = mean(residual),
      residual_q3 = unname(quantile(residual, 0.75)), residual_maximum = max(residual),
      fitted_minimum = min(fitted), fitted_maximum = max(fitted),
      residual_fitted_correlation = cor(residual, fitted),
      residual_skewness = skewness, residual_excess_kurtosis = excess_kurtosis,
      maximum_absolute_standardized_residual = max(abs(standardized)),
      proportion_absolute_standardized_residual_above_3 = mean(abs(standardized) > 3),
      flag_absolute_standardized_residual_above_5 = any(abs(standardized) > 5),
      flag_more_than_1_percent_above_3 = mean(abs(standardized) > 3) > 0.01,
      flag_absolute_skewness_above_1 = abs(skewness) > 1,
      flag_excess_kurtosis_above_3 = excess_kurtosis > 3
    ),
    points = data.frame(
      model = label, event_id = model_data$event_id,
      fitted_value = fitted, residual = residual,
      standardized_residual = standardized,
      qq_order = qq_rank,
      qq_theoretical_quantile = qnorm(ppoints(length(residual)))[qq_rank],
      stringsAsFactors = FALSE
    )
  )
}

participant_influence <- function(model, model_data, focal, optimizer, label) {
  participants <- sort(unique(as.character(model_data$subject_id)))
  full_beta <- fixef(model)
  full_se <- sqrt(diag(vcov(model)))
  inverse_covariance <- solve(as.matrix(vcov(model)))
  p <- length(full_beta)
  rows <- vector("list", length(participants))
  for (i in seq_along(participants)) {
    participant <- participants[[i]]
    subset <- droplevels(model_data[as.character(model_data$subject_id) != participant, , drop = FALSE])
    fit <- fit_once(formula(model), subset, optimizer)
    if (is.null(fit$model) || !isTRUE(fit$diagnostics$accepted)) {
      rows[[i]] <- data.frame(
        model = label, participant = participant, converged = FALSE,
        cooks_distance = NA_real_, maximum_absolute_dfbeta = NA_real_,
        focal_coefficient = NA_real_, focal_relative_change = NA_real_,
        sign_reversal = NA, cooks_flag = NA, dfbeta_flag = NA,
        relative_change_flag = NA, stringsAsFactors = FALSE
      )
      next
    }
    beta <- fixef(fit$model)[names(full_beta)]
    delta <- full_beta - beta
    cook <- as.numeric(t(delta) %*% inverse_covariance %*% delta / p)
    dfbeta <- delta / full_se
    focal_full <- unname(full_beta[[focal]])
    focal_loo <- unname(beta[[focal]])
    relative <- if (focal_full == 0) Inf else abs(focal_loo - focal_full) / abs(focal_full)
    sign_reversal <- sign(focal_loo) != sign(focal_full)
    row <- data.frame(
      model = label, participant = participant, converged = TRUE,
      cooks_distance = cook, maximum_absolute_dfbeta = max(abs(dfbeta)),
      focal_coefficient = focal_loo, focal_relative_change = relative,
      sign_reversal = sign_reversal, cooks_flag = cook > (4 / 30),
      dfbeta_flag = max(abs(dfbeta)) > (2 / sqrt(30)),
      relative_change_flag = relative > 0.5, stringsAsFactors = FALSE
    )
    for (term in names(dfbeta)) row[[paste0("dfbeta__", make.names(term))]] <- unname(dfbeta[[term]])
    rows[[i]] <- row
  }
  bind_rows_fill(rows)
}

primary_residual <- residual_diagnostics(primary$full, data, "primary_adjacent_rate")
joint_residual <- residual_diagnostics(joint$full, joint_data, "joint_lag2_specificity")
qq <- rbind(primary_residual$points, joint_residual$points)
primary_influence <- participant_influence(
  primary$full, data, "other_rate_within", primary$full_diagnostics$optimizer, "primary_adjacent_rate"
)
joint_influence <- participant_influence(
  joint$full, joint_data, "other_rate_within", joint$full_diagnostics$optimizer, "joint_lag2_specificity"
)
influence <- bind_rows_fill(list(primary_influence, joint_influence))

random_diagnostics <- function(model) {
  as.data.frame(VarCorr(model))
}
diagnostics <- list(
  criteria = list(
    optimizer_code = 0, maximum_absolute_scaled_gradient = 0.002,
    minimum_hessian_eigenvalue_ratio = 1e-6, singularity_tolerance = 1e-4,
    warnings_only_no_observation_deletion = TRUE
  ),
  primary = list(
    random_structure = primary$random_structure,
    full = primary$full_diagnostics, reduced = primary$reduced_diagnostics,
    optimizer_attempts = primary$optimizer_attempts,
    design = design_diagnostics(primary$full), residual = primary_residual$summary,
    random_effects = random_diagnostics(primary$full)
  ),
  joint = list(
    random_structure = joint$random_structure,
    full = joint$full_diagnostics, reduced = joint$reduced_diagnostics,
    optimizer_attempts = joint$optimizer_attempts,
    design = design_diagnostics(joint$full), residual = joint_residual$summary,
    random_effects = random_diagnostics(joint$full)
  ),
  duration_adjusted_legacy_sensitivity = duration$diagnostics,
  standardized_refit = standardized$diagnostics,
  counts = list(
    primary_rows = nrow(data), joint_rows = nrow(joint_data), lag2_missing = nrow(data) - nrow(joint_data),
    participant = as.list(table(data$subject_id)), dyad = as.list(table(data$dyad_id))
  ),
  influence_flags = list(
    cooks_distance_above_4_over_30 = sum(influence$cooks_flag, na.rm = TRUE),
    absolute_dfbeta_above_2_over_sqrt_30 = sum(influence$dfbeta_flag, na.rm = TRUE),
    leave_one_out_sign_reversals = sum(influence$sign_reversal, na.rm = TRUE),
    leave_one_out_relative_change_above_50_percent = sum(influence$relative_change_flag, na.rm = TRUE),
    failed_leave_one_out_fits = sum(!influence$converged)
  )
)

primary_beta <- coefficients$estimate[coefficients$model == "primary_adjacent_rate" & coefficients$term == "other_rate_within"]
joint_beta <- coefficients$estimate[coefficients$model == "joint_lag2_specificity" & coefficients$term == "other_rate_within"]
lag2_beta <- coefficients$estimate[coefficients$model == "joint_lag2_specificity" & coefficients$term == "other_rate_lag2_within"]
primary_p <- lrt$p_value[lrt$model == "primary_adjacent_rate"]
joint_p <- lrt$p_value[lrt$model == "joint_lag2_specificity"]
primary_supported <- isTRUE(primary_beta > 0 && primary_p < 0.05)
joint_supported <- isTRUE(joint_beta > 0 && joint_p < 0.05)
decision <- list(
  confirmatory_test = "ML likelihood-ratio test; df=1; reduced removes only other_rate_within fixed effect",
  alpha = 0.05,
  primary = list(coefficient = primary_beta, lrt_p_value = primary_p, positive_supported = primary_supported),
  joint_specificity = list(
    adjacent_within_coefficient = joint_beta, lag2_within_supporting_coefficient = lag2_beta,
    adjacent_conditional_lrt_p_value = joint_p, adjacent_positive_supported_conditional_on_lag2 = joint_supported
  ),
  local_convergence_claim = if (primary_supported) "supported_by_primary_gate" else "attenuate_or_remove_local_behavioural_convergence_claim",
  temporal_locality = if (primary_supported && joint_supported) "adjacent_effect_survives_conditional_lag2_gate" else "temporal_locality_not_established_shared_context_remains_plausible",
  between_component_role = "contextual_or_habitual_similarity_not_turn_level_convergence",
  duration_adjusted_sensitivity_role = "potentially_overadjusted_legacy_sensitivity_cannot_override_primary",
  standalone_adjacent_or_lag2_models_fitted = FALSE
)

models <- list(
  primary_full = primary$full, primary_reduced = primary$reduced,
  duration_adjusted_legacy_sensitivity = duration$model,
  primary_standardized_refit = standardized$model,
  joint_full = joint$full, joint_reduced = joint$reduced,
  metadata = list(
    primary_random_structure = primary$random_structure,
    joint_random_structure = joint$random_structure,
    all_models_maximum_likelihood = TRUE
  )
)

atomic_rds(models, models_path)
atomic_csv(coefficients, coefficients_path)
atomic_csv(lrt, lrt_path)
atomic_csv(r2, r2_path)
atomic_csv(confidence_intervals, ci_path)
atomic_json(diagnostics, diagnostics_path)
atomic_csv(qq, qq_path)
atomic_csv(influence, influence_path)
atomic_json(decision, decision_path)
atomic_text(capture.output(sessionInfo()), session_path)
