#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(jsonlite)
  library(lme4)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 8L) {
  stop(
    "Expected 8 paths: model objects, analysis table, coefficients, saved CIs, ",
    "likelihood-ratio tests, panel-C output, panel-D output, and metadata output."
  )
}

models_path <- args[[1]]
analysis_path <- args[[2]]
coefficients_path <- args[[3]]
saved_ci_path <- args[[4]]
lrt_path <- args[[5]]
prediction_path <- args[[6]]
coefficient_plot_path <- args[[7]]
metadata_path <- args[[8]]

for (path in args[6:8]) {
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
  write_json(
    value, temp, auto_unbox = TRUE, pretty = TRUE, digits = 17,
    null = "null", na = "null"
  )
  atomic_finish(temp, path)
}

models <- readRDS(models_path)
analysis <- read.csv(
  analysis_path, stringsAsFactors = FALSE, check.names = FALSE,
  na.strings = "<NA>"
)
coefficients <- read.csv(coefficients_path, stringsAsFactors = FALSE, check.names = FALSE)
saved_ci <- read.csv(saved_ci_path, stringsAsFactors = FALSE, check.names = FALSE)
lrt <- read.csv(lrt_path, stringsAsFactors = FALSE, check.names = FALSE)

required_models <- c("primary_full", "joint_full")
if (!all(required_models %in% names(models))) {
  stop("Saved model object does not contain primary_full and joint_full.")
}
primary <- models$primary_full
joint <- models$joint_full
if (nobs(primary) != 4747L || nobs(joint) != 4642L) {
  stop("Saved behavioural model sample sizes are not 4,747 and 4,642.")
}
if (
  nrow(analysis) != 4747L || length(unique(analysis$subject_id)) != 30L ||
  length(unique(analysis$dyad_id)) != 15L || sum(as.logical(analysis$lag2_available)) != 4642L
) {
  stop("Authoritative behavioural analysis-table identity check failed.")
}

primary_terms <- names(fixef(primary))
expected_primary_terms <- c(
  "(Intercept)", "other_rate_within", "other_rate_between", "latency",
  "time_within_run", "run"
)
if (!identical(primary_terms, expected_primary_terms)) {
  stop("Primary fixed-effect design does not match the frozen specification.")
}

reference_values <- list(
  other_rate_between = 0,
  latency = mean(model.frame(primary)$latency),
  time_within_run = mean(model.frame(primary)$time_within_run),
  run = mean(model.frame(primary)$run)
)
x_support <- range(model.frame(primary)$other_rate_within)
prediction_data <- data.frame(
  other_rate_within = seq(x_support[[1]], x_support[[2]], length.out = 200L),
  other_rate_between = reference_values$other_rate_between,
  latency = reference_values$latency,
  time_within_run = reference_values$time_within_run,
  run = reference_values$run
)
fixed_formula <- suppressWarnings(lme4::nobars(formula(primary)))
fixed_terms <- delete.response(terms(fixed_formula))
design <- model.matrix(fixed_terms, prediction_data)
design <- design[, primary_terms, drop = FALSE]
beta <- fixef(primary)[primary_terms]
fixed_covariance <- as.matrix(vcov(primary))[primary_terms, primary_terms, drop = FALSE]
prediction_data$predicted_self_rate <- as.numeric(design %*% beta)
prediction_variance <- rowSums((design %*% fixed_covariance) * design)
if (any(!is.finite(prediction_variance)) || any(prediction_variance < -1e-12)) {
  stop("Non-finite or negative prediction variance from the complete design matrix.")
}
prediction_data$mean_confidence_se <- sqrt(pmax(prediction_variance, 0))
critical_value <- qnorm(0.975)
prediction_data$confidence_lower <- prediction_data$predicted_self_rate -
  critical_value * prediction_data$mean_confidence_se
prediction_data$confidence_upper <- prediction_data$predicted_self_rate +
  critical_value * prediction_data$mean_confidence_se
prediction_data$confidence_level <- 0.95
prediction_data$prediction_level <- "population_fixed_effects_only"
prediction_data$uncertainty_type <- "mean_confidence_interval"

select_coefficient <- function(model_label, term) {
  row <- coefficients[coefficients$model == model_label & coefficients$term == term, , drop = FALSE]
  if (nrow(row) != 1L) {
    stop(sprintf("Expected one coefficient row for %s / %s.", model_label, term))
  }
  model <- if (identical(model_label, "primary_adjacent_rate")) primary else joint
  if (!isTRUE(all.equal(row$estimate[[1]], unname(fixef(model)[[term]]), tolerance = 1e-12))) {
    stop(sprintf("Saved coefficient disagrees with saved model for %s / %s.", model_label, term))
  }
  row
}

select_saved_ci <- function(model_label, term) {
  row <- saved_ci[saved_ci$model == model_label & saved_ci$term == term, , drop = FALSE]
  if (nrow(row) != 1L) {
    stop(sprintf("Expected one saved confidence interval for %s / %s.", model_label, term))
  }
  if (!identical(row$method[[1]], "profile_likelihood")) {
    stop("Panel D requires a consistent profile-likelihood CI method.")
  }
  row
}

primary_coefficient <- select_coefficient("primary_adjacent_rate", "other_rate_within")
joint_adjacent_coefficient <- select_coefficient("joint_lag2_specificity", "other_rate_within")
joint_lag2_coefficient <- select_coefficient("joint_lag2_specificity", "other_rate_lag2_within")
primary_ci <- select_saved_ci("primary_adjacent_rate", "other_rate_within")
joint_adjacent_ci <- select_saved_ci("joint_lag2_specificity", "other_rate_within")

lag2_saved_ci <- saved_ci[
  saved_ci$model == "joint_lag2_specificity" &
    saved_ci$term == "other_rate_lag2_within",
  , drop = FALSE
]
lag2_ci_was_computed <- nrow(lag2_saved_ci) == 0L
if (lag2_ci_was_computed) {
  lag2_value <- tryCatch(
    suppressMessages(confint(
      joint, parm = "other_rate_lag2_within", level = 0.95,
      method = "profile", signames = FALSE
    )),
    error = function(error) {
      stop(sprintf(
        "Missing saved lag-2 CI and profile-likelihood computation failed: %s",
        conditionMessage(error)
      ))
    }
  )
  lag2_ci <- data.frame(
    model = "joint_lag2_specificity",
    term = "other_rate_lag2_within",
    confidence_level = 0.95,
    method = "profile_likelihood",
    lower = lag2_value[1, 1],
    upper = lag2_value[1, 2],
    stringsAsFactors = FALSE
  )
} else {
  if (nrow(lag2_saved_ci) != 1L || !identical(lag2_saved_ci$method[[1]], "profile_likelihood")) {
    stop("Saved lag-2 confidence interval is not one profile-likelihood interval.")
  }
  lag2_ci <- lag2_saved_ci
}

make_panel_d_row <- function(label, sample_size, coefficient, interval, source) {
  data.frame(
    row_label = label,
    sample_size = sample_size,
    model = coefficient$model[[1]],
    term = coefficient$term[[1]],
    estimate = coefficient$estimate[[1]],
    confidence_level = interval$confidence_level[[1]],
    ci_method = interval$method[[1]],
    confidence_lower = interval$lower[[1]],
    confidence_upper = interval$upper[[1]],
    interval_source = source,
    units = "change in self syllables/s per 1 syllable/s change in partner rate",
    stringsAsFactors = FALSE
  )
}

panel_d <- rbind(
  make_panel_d_row(
    "Adjacent partner rate — primary model", 4747L,
    primary_coefficient, primary_ci, "saved_behavioural_confidence_intervals"
  ),
  make_panel_d_row(
    "Adjacent partner rate — joint lag-2 model", 4642L,
    joint_adjacent_coefficient, joint_adjacent_ci,
    "saved_behavioural_confidence_intervals"
  ),
  make_panel_d_row(
    "Lag-2 partner rate — joint lag-2 model", 4642L,
    joint_lag2_coefficient, lag2_ci,
    if (lag2_ci_was_computed) {
      "computed_from_saved_joint_full_model"
    } else {
      "saved_behavioural_confidence_intervals"
    }
  )
)

primary_lrt <- lrt[
  lrt$model == "primary_adjacent_rate" & lrt$focal_term == "other_rate_within",
  , drop = FALSE
]
if (nrow(primary_lrt) != 1L || !isTRUE(primary_lrt$confirmatory_decision_gate[[1]])) {
  stop("Primary confirmatory likelihood-ratio test was not found.")
}

metadata <- list(
  software = list(
    R = R.version.string,
    lme4 = as.character(packageVersion("lme4")),
    lmerTest = as.character(packageVersion("lmerTest")),
    jsonlite = as.character(packageVersion("jsonlite"))
  ),
  source_models = list(primary = "primary_full", joint = "joint_full"),
  sample_sizes = list(primary = 4747L, joint_lag2 = 4642L, participants = 30L, dyads = 15L),
  primary_formula = paste(deparse(formula(primary)), collapse = " "),
  joint_formula = paste(deparse(formula(joint)), collapse = " "),
  panel_c = list(
    focal_predictor = "other_rate_within",
    observed_support = list(minimum = x_support[[1]], maximum = x_support[[2]]),
    reference_values = reference_values,
    random_effects_included = FALSE,
    confidence_level = 0.95,
    uncertainty = paste(
      "Wald confidence interval for the population fixed-effect mean using",
      "the complete fixed-effect design matrix and vcov(primary_full)"
    ),
    confirmatory_ml_likelihood_ratio = list(
      statistic = primary_lrt$likelihood_ratio_chi_square[[1]],
      df = primary_lrt$df[[1]],
      p_value = primary_lrt$p_value[[1]]
    )
  ),
  panel_d = list(
    confidence_interval_method = "profile_likelihood",
    lag2_interval_computed_for_figure = lag2_ci_was_computed,
    lag2_interval_computation = if (lag2_ci_was_computed) {
      "confint(saved joint_full, parm='other_rate_lag2_within', level=0.95, method='profile')"
    } else {
      "reused saved profile-likelihood interval"
    },
    no_direct_adjacent_vs_lag2_test = TRUE
  )
)

atomic_csv(prediction_data, prediction_path)
atomic_csv(panel_d, coefficient_plot_path)
atomic_json(metadata, metadata_path)
