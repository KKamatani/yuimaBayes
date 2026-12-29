#!/usr/bin/env Rscript
# Independent scalar OU benchmark using exact Euler AR(1) sufficient statistics.

scalar_ou_benchmark <- function(output, replicates = 5000L, seed = 20261216L) {
  cfg <- jsonlite::read_json(file.path(output, "config.json"), simplifyVector = TRUE)
  original <- read.csv(file.path(output, "ou1", "data.csv"))$x1
  truth <- read.csv(file.path(output, "ou1", "truth.csv"))
  theta <- truth$truth[truth$parameter == "theta1"]
  sigma <- truth$truth[truth$parameter == "sigma1"]
  known_noise <- 0.15
  phi <- 1 - theta * cfg$dt
  innovation_sd <- sqrt((sigma^2 + known_noise^2) * cfg$dt)
  estimate <- function(x) {
    previous <- head(x, -1L); following <- tail(x, -1L)
    phi_hat <- sum(previous * following) / sum(previous^2)
    variance_hat <- mean((following - phi_hat * previous)^2) / cfg$dt
    c(theta = (1 - phi_hat) / cfg$dt,
      sigma = sqrt(max(0, variance_hat - known_noise^2)))
  }
  observed <- estimate(original)
  RNGkind("Mersenne-Twister", "Inversion", "Rejection")
  set.seed(seed)
  draws <- t(vapply(seq_len(replicates), function(i) {
    path <- c(0, as.numeric(stats::filter(rnorm(cfg$n, sd = innovation_sd),
                                         filter = phi, method = "recursive", init = 0)))
    estimate(path)
  }, numeric(2)))
  colnames(draws) <- c("theta", "sigma")
  table <- data.frame(replicate = seq_len(replicates), draws)
  write.csv(table, file.path(output, "scalar-ou-replications.csv"), row.names = FALSE)
  summary <- data.frame(
    parameter = c("theta1", "sigma1"), truth = c(theta, sigma),
    original_estimate = unname(observed),
    mean = colMeans(draws), bias = colMeans(draws) - c(theta, sigma),
    rmse = sqrt(colMeans(sweep(draws, 2L, c(theta, sigma), "-")^2)),
    q025 = apply(draws, 2L, quantile, 0.025),
    median = apply(draws, 2L, median), q975 = apply(draws, 2L, quantile, 0.975),
    fraction_at_least_original = colMeans(sweep(draws, 2L, observed, ">=")),
    replicates = replicates, seed = seed
  )
  write.csv(summary, file.path(output, "scalar-ou-benchmark.csv"), row.names = FALSE)
  print(summary, row.names = FALSE)
  invisible(summary)
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (!length(args)) stop("Usage: Rscript scalar-ou-benchmark.R OUTPUT [REPLICATES] [SEED]")
  scalar_ou_benchmark(args[1], if (length(args) >= 2L) as.integer(args[2]) else 5000L,
                     if (length(args) >= 3L) as.integer(args[3]) else 20261216L)
}

