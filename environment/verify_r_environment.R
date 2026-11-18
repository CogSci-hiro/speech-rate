lock <- read.delim(
  file.path("environment", "r-packages-reproducibility.lock.tsv"),
  stringsAsFactors = FALSE,
  check.names = FALSE
)

expected_r <- lock$version[lock$package == "R"]
if (as.character(getRversion()) != expected_r) {
  stop(sprintf("R: expected %s, observed %s", expected_r, getRversion()))
}

packages <- lock[lock$package != "R", , drop = FALSE]
isolated_library <- Sys.getenv("R_LIBS_USER")
if (!nzchar(isolated_library) || !dir.exists(isolated_library)) {
  stop("R_LIBS_USER must identify the existing isolated reproduction library")
}
isolated_library <- normalizePath(isolated_library, mustWork = TRUE)
for (index in seq_len(nrow(packages))) {
  package <- packages$package[index]
  expected <- packages$version[index]
  if (!requireNamespace(package, quietly = TRUE)) {
    stop(sprintf("Missing R package %s (expected version %s)", package, expected))
  }
  observed <- utils::packageDescription(package, fields = "Version")
  if (observed != expected) {
    stop(sprintf("%s: expected %s, observed %s", package, expected, observed))
  }
  if (packages$status[index] != "recommended") {
    package_path <- normalizePath(find.package(package), mustWork = TRUE)
    prefix <- paste0(isolated_library, .Platform$file.sep)
    if (!startsWith(package_path, prefix)) {
      stop(sprintf(
        "%s resolved outside isolated library: %s", package, package_path
      ))
    }
  }
}

for (package in c("jsonlite", "performance", "lmerTest", "lme4", "Matrix")) {
  if (!requireNamespace(package, quietly = TRUE)) {
    stop(sprintf("Could not import %s", package))
  }
}
cat("R environment verified\n")
