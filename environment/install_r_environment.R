args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop(
    "usage: Rscript environment/install_r_environment.R ",
    "/absolute/R-library /absolute/source-cache"
  )
}

target_library <- normalizePath(args[[1]], mustWork = TRUE)
source_cache <- normalizePath(args[[2]], mustWork = TRUE)
if (length(list.files(target_library, all.files = TRUE, no.. = TRUE)) != 0L) {
  stop(sprintf("Target R library is not empty: %s", target_library))
}

lock <- read.delim(
  file.path("environment", "r-packages-reproducibility.lock.tsv"),
  stringsAsFactors = FALSE,
  check.names = FALSE
)
expected_r <- lock$version[lock$package == "R"]
if (length(expected_r) != 1L || as.character(getRversion()) != expected_r) {
  stop(sprintf("R: expected %s, observed %s", expected_r, getRversion()))
}

packages <- lock[lock$package != "R" & lock$status != "recommended", , drop = FALSE]
install_order <- c(
  "R6", "RColorBrewer", "labeling", "viridisLite", "glue", "cli",
  "cpp11", "farver", "jsonlite", "numDeriv", "rbibutils", "Rcpp",
  "S7", "withr", "insight", "rlang", "lifecycle", "isoband", "nloptr",
  "minqa", "RcppEigen", "Rdpack", "Matrix", "reformulas", "gtable",
  "vctrs", "scales", "ggplot2", "datawizard", "bayestestR", "lme4",
  "lmerTest", "performance"
)
if (!setequal(packages$package, install_order)) {
  stop("Installer order does not exactly cover the non-recommended lock entries")
}

repo <- "https://cloud.r-project.org"
available <- available.packages(repos = repo, type = "source")
Sys.setenv(R_LIBS_USER = target_library, R_LIBS_SITE = target_library)
.libPaths(c(target_library, .Library))

sha256_file <- function(path) {
  output <- system2("shasum", c("-a", "256", path), stdout = TRUE, stderr = TRUE)
  status <- attr(output, "status")
  if (!is.null(status) && status != 0L) {
    stop(sprintf("Could not hash %s: %s", path, paste(output, collapse = "\n")))
  }
  strsplit(output[[1]], "[[:space:]]+")[[1]][[1]]
}

records <- vector("list", length(install_order))
for (index in seq_along(install_order)) {
  package <- install_order[[index]]
  expected <- packages$version[match(package, packages$package)]
  filename <- sprintf("%s_%s.tar.gz", package, expected)
  current <- package %in% rownames(available) && available[package, "Version"] == expected
  url <- if (current) {
    sprintf("%s/src/contrib/%s", repo, filename)
  } else {
    sprintf("%s/src/contrib/Archive/%s/%s", repo, package, filename)
  }
  tarball <- file.path(source_cache, filename)
  if (!file.exists(tarball)) {
    message(sprintf("Downloading %s %s", package, expected))
    download.file(url, tarball, mode = "wb", method = "libcurl")
  }

  description_root <- tempfile(sprintf("%s-description-", package))
  dir.create(description_root)
  untar(tarball, files = sprintf("%s/DESCRIPTION", package), exdir = description_root)
  description <- read.dcf(file.path(description_root, package, "DESCRIPTION"))
  observed_source <- unname(description[1L, "Version"])
  unlink(description_root, recursive = TRUE)
  if (!identical(observed_source, expected)) {
    stop(sprintf(
      "%s source version mismatch: expected %s, observed %s",
      package, expected, observed_source
    ))
  }

  message(sprintf("Installing %s %s", package, expected))
  install.packages(
    tarball,
    repos = NULL,
    type = "source",
    lib = target_library,
    dependencies = FALSE,
    quiet = FALSE
  )
  observed_installed <- utils::packageDescription(
    package,
    lib.loc = target_library,
    fields = "Version"
  )
  if (!identical(observed_installed, expected)) {
    stop(sprintf(
      "%s installed version mismatch: expected %s, observed %s",
      package, expected, observed_installed
    ))
  }
  records[[index]] <- data.frame(
    package = package,
    version = expected,
    source_url = url,
    source_sha256 = sha256_file(tarball),
    stringsAsFactors = FALSE
  )
}

source(file.path("environment", "verify_r_environment.R"), local = new.env())
record_table <- do.call(rbind, records)
manifest_path <- file.path(dirname(target_library), "r_environment_manifest.json")
jsonlite::write_json(
  list(
    status = "success",
    created_at_utc = format(Sys.time(), tz = "UTC", usetz = TRUE),
    r_version = as.character(getRversion()),
    platform = R.version$platform,
    library = target_library,
    lock_file = normalizePath(
      file.path("environment", "r-packages-reproducibility.lock.tsv"),
      mustWork = TRUE
    ),
    sources = record_table
  ),
  manifest_path,
  auto_unbox = TRUE,
  pretty = TRUE
)
message(sprintf("Verified isolated R environment: %s", manifest_path))
