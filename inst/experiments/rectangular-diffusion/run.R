#!/usr/bin/env Rscript
# Reproducible simulation study for rectangular diffusion coefficients.

parse_options <- function(args) {
  defaults <- list(output = "rectangular-diffusion-results", package_dir = "",
                   cases = "ou1,nonlinear2,ou3", n = 1000L, dt = 0.05,
                   chains = 4L, iter = 2000L, warmup = 1000L, cores = 2L,
                   seed = 20261215L, prepare_only = FALSE)
  if (length(args) %% 2L) stop("Options must be supplied as --name value pairs.")
  for (i in seq_along(args)[seq_along(args) %% 2L == 1L]) {
    key <- gsub("-", "_", sub("^--", "", args[i]))
    if (!key %in% names(defaults)) stop("Unknown option: ", args[i])
    value <- args[i + 1L]
    defaults[[key]] <- if (is.logical(defaults[[key]])) {
      tolower(value) == "true"
    } else if (is.integer(defaults[[key]])) {
      as.integer(value)
    } else if (is.numeric(defaults[[key]])) as.numeric(value) else value
  }
  stopifnot(defaults$n > 10L, defaults$dt > 0, defaults$chains >= 2L,
            defaults$iter > defaults$warmup, defaults$warmup >= 100L,
            defaults$cores >= 1L)
  defaults
}

make_case <- function(id) {
  if (id == "ou1") {
    d <- 1L; r <- 2L
    truth <- c(theta1 = 1, sigma1 = 0.5)
    diffusion <- matrix(c("sigma1", "0.15"), 1, 2)
    G <- function(x, p) matrix(c(p[["sigma1"]], 0.15), 1, 2)
    title <- "Scalar OU: one state and two noise sources"
  } else if (id == "nonlinear2") {
    d <- 2L; r <- 3L
    truth <- c(theta1 = 1.1, theta2 = 0.8, sigma1 = 0.4, sigma2 = 0.5, rho = 0.3)
    diffusion <- matrix(c(
      "sigma1*sqrt(1+x1^2)", "0", "0.10",
      "rho*sigma2*sqrt(1+x2^2)", "sigma2*sqrt((1-rho^2)*(1+x2^2))", "0.15"
    ), 2, 3, byrow = TRUE)
    G <- function(x, p) matrix(c(
      p[["sigma1"]] * sqrt(1 + x[1]^2), 0, 0.10,
      p[["rho"]] * p[["sigma2"]] * sqrt(1 + x[2]^2),
      p[["sigma2"]] * sqrt((1 - p[["rho"]]^2) * (1 + x[2]^2)), 0.15
    ), 2, 3, byrow = TRUE)
    title <- "State-dependent diffusion: two states and three noise sources"
  } else if (id == "ou3") {
    d <- 3L; r <- 4L
    truth <- c(theta1 = 0.8, theta2 = 1.1, theta3 = 1.3,
               sigma1 = 0.4, sigma2 = 0.6, sigma3 = 0.5, rho = 0.35)
    diffusion <- matrix(c(
      "sigma1", "0", "0", "0.10",
      "rho*sigma2", "sigma2*sqrt(1-rho^2)", "0", "0.15",
      "0", "0", "sigma3", "0.20"
    ), 3, 4, byrow = TRUE)
    G <- function(x, p) matrix(c(
      p[["sigma1"]], 0, 0, 0.10,
      p[["rho"]] * p[["sigma2"]], p[["sigma2"]] * sqrt(1-p[["rho"]]^2), 0, 0.15,
      0, 0, p[["sigma3"]], 0.20
    ), 3, 4, byrow = TRUE)
    title <- "Correlated OU: three states and four noise sources"
  } else stop("Unknown case: ", id)

  states <- paste0("x", seq_len(d))
  drift_names <- paste0("theta", seq_len(d))
  diffusion_names <- setdiff(names(truth), drift_names)
  drift <- function(x, p) -unlist(p[drift_names]) * x
  model <- yuima::setModel(drift = paste0("-", drift_names, "*", states),
                           diffusion = diffusion,
                           state.variable = states, solve.variable = states)
  bounds <- lapply(names(truth), function(nm) {
    if (nm == "rho") c(-0.95, 0.95) else if (startsWith(nm, "theta")) c(0.02, 5) else c(0.02, 3)
  })
  names(bounds) <- names(truth)
  priors <- lapply(names(truth), function(nm) {
    if (nm == "rho") "normal(0, 0.5)" else if (startsWith(nm, "theta")) "normal(0, 2)" else "student_t(4, 0, 1)"
  })
  names(priors) <- names(truth)
  list(id = id, title = title, d = d, r = r, truth = truth, G = G,
       drift = drift, model = model, states = states, bounds = bounds,
       priors = priors, drift_names = drift_names, diffusion_names = diffusion_names)
}

simulate_case <- function(spec, n, dt, seed) {
  RNGkind("Mersenne-Twister", "Inversion", "Rejection")
  set.seed(seed)
  x <- matrix(0, n + 1L, spec$d, dimnames = list(NULL, spec$states))
  for (i in seq_len(n)) {
    x[i+1L, ] <- x[i, ] + spec$drift(x[i, ], as.list(spec$truth)) * dt +
      as.vector(spec$G(x[i, ], as.list(spec$truth)) %*% rnorm(spec$r)) * sqrt(dt)
  }
  stopifnot(all(is.finite(x)))
  times <- (0:n) * dt
  object <- yuima::setYuima(model = spec$model,
                            data = yuima::setData(zoo::zoo(x, order.by = times)))
  list(object = object, x = x, times = times, dt = dt)
}

reference_loglik <- function(spec, data, pars, zero_drift = FALSE) {
  values <- vapply(seq_len(nrow(data$x) - 1L), function(i) {
    x <- data$x[i, ]
    b <- if (zero_drift) rep(0, spec$d) else spec$drift(x, pars)
    residual <- data$x[i+1L, ] - x - b * data$dt
    G <- spec$G(x, pars)
    U <- chol(tcrossprod(G) * data$dt)
    z <- backsolve(U, residual, transpose = TRUE)
    -0.5 * (spec$d * log(2*pi) + 2 * sum(log(diag(U))) + sum(z^2))
  }, numeric(1))
  sum(values)
}

log_prior <- function(pars) {
  sum(vapply(names(pars), function(nm) {
    if (nm == "rho") dnorm(pars[[nm]], 0, 0.5, log = TRUE) else if (startsWith(nm, "theta")) {
      dnorm(pars[[nm]], 0, 2, log = TRUE)
    } else dt(pars[[nm]], df = 4, log = TRUE)
  }, numeric(1)))
}

fit_summary <- function(sf, spec, stage, case_dir, max_treedepth = 12L) {
  pars <- if (stage == "diffusion") spec$diffusion_names else if (stage == "drift") spec$drift_names else names(spec$truth)
  a <- rstan::extract(sf, pars = pars, permuted = FALSE, inc_warmup = FALSE)
  a <- a[, , pars, drop = FALSE]
  draws <- posterior::as_draws_array(a)
  s <- as.data.frame(posterior::summarise_draws(
    draws, "mean", "sd",
    q025 = function(z) unname(quantile(z, 0.025)),
    q975 = function(z) unname(quantile(z, 0.975)),
    "rhat", "ess_bulk", "ess_tail", "mcse_mean"
  ))
  s$case <- spec$id; s$stage <- stage
  s$truth <- unname(spec$truth[s$variable])
  s$error <- s$mean - s$truth
  s$truth_in_interval <- s$q025 <= s$truth & s$truth <= s$q975

  sampler <- rstan::get_sampler_params(sf, inc_warmup = FALSE)
  chain_diagnostics <- do.call(rbind, lapply(seq_along(sampler), function(k) {
    z <- sampler[[k]]
    data.frame(case = spec$id, stage = stage, chain = k,
               divergences = sum(z[, "divergent__"]),
               max_depth_hits = sum(z[, "treedepth__"] >= max_treedepth),
               ebfmi = mean(diff(z[, "energy__"])^2) / var(z[, "energy__"]),
               mean_acceptance = mean(z[, "accept_stat__"]))
  }))
  d <- data.frame(case = spec$id, stage = stage, parameters = nrow(s),
                   max_rhat = max(s$rhat), min_bulk_ess = min(s$ess_bulk),
                   min_tail_ess = min(s$ess_tail),
                   max_mcse_to_sd = max(s$mcse_mean / s$sd),
                   divergences = sum(chain_diagnostics$divergences),
                   max_depth_hits = sum(chain_diagnostics$max_depth_hits),
                   min_ebfmi = min(chain_diagnostics$ebfmi))
  d$pass <- with(d, is.finite(max_rhat) & max_rhat < 1.01 &
                   min_bulk_ess > 400 & min_tail_ess > 400 &
                   divergences == 0 & max_depth_hits == 0 & min_ebfmi > 0.3)
  write.csv(s, file.path(case_dir, paste0(stage, "-posterior.csv")), row.names = FALSE)
  write.csv(chain_diagnostics, file.path(case_dir, paste0(stage, "-chains.csv")), row.names = FALSE)
  con <- gzfile(file.path(case_dir, paste0(stage, "-draws.csv.gz")), "wt")
  tryCatch(write.csv(as.data.frame(posterior::as_draws_df(draws)), con, row.names = FALSE),
           finally = close(con))
  writeLines(rstan::get_stancode(sf), file.path(case_dir, paste0(stage, ".stan")))

  trace_data <- do.call(rbind, lapply(seq_len(dim(a)[3]), function(j) {
    data.frame(iteration = rep(seq_len(dim(a)[1]), dim(a)[2]),
               chain = rep(seq_len(dim(a)[2]), each = dim(a)[1]),
               variable = dimnames(a)[[3]][j], value = as.vector(a[, , j]))
  }))
  trace <- ggplot2::ggplot(trace_data, ggplot2::aes(iteration, value, colour = factor(chain))) +
    ggplot2::geom_line(linewidth = 0.25, alpha = 0.65) +
    ggplot2::facet_wrap(~variable, scales = "free_y", ncol = 2) +
    ggplot2::scale_colour_brewer(palette = "Dark2") +
    ggplot2::labs(title = paste(spec$id, "-", stage, "posterior traces"),
                  x = "Post-warmup iteration", y = "Value", colour = "Chain") +
    ggplot2::theme_minimal(base_size = 11)
  ggplot2::ggsave(file.path(case_dir, paste0(stage, "-traces.png")), trace,
                  width = 10, height = max(3.5, 2 * ceiling(nrow(s)/2)), dpi = 140)
  list(summary = s, diagnostics = d)
}

check_likelihood <- function(sf, spec, data, stage, plugin = NULL) {
  p1 <- as.list(spec$truth); p2 <- lapply(p1, function(z) z * 1.12)
  sampled <- if (stage == "diffusion") spec$diffusion_names else if (stage == "drift") spec$drift_names else names(p1)
  object <- data$object
  if (stage == "diffusion") object@model@drift <- as.expression(rep(0, spec$d))
  if (stage == "drift") {
    p1[spec$diffusion_names] <- as.list(plugin[spec$diffusion_names])
    p2[spec$diffusion_names] <- as.list(plugin[spec$diffusion_names])
  }
  log_stan <- function(p) rstan::log_prob(sf, rstan::unconstrain_pars(sf, p[sampled]), adjust_transform = FALSE)
  delta_stan <- log_stan(p2) - log_stan(p1) -
    (log_prior(p2[sampled]) - log_prior(p1[sampled]))
  q1 <- as.numeric(yuima::quasilogl(object, param = p1))
  q2 <- as.numeric(yuima::quasilogl(object, param = p2))
  ref1 <- reference_loglik(spec, data, p1, stage == "diffusion")
  ref2 <- reference_loglik(spec, data, p2, stage == "diffusion")
  result <- data.frame(case = spec$id, stage = stage,
                       stan_difference = delta_stan, qmle_difference = q2-q1,
                       reference_difference = ref2-ref1,
                       stan_qmle_error = abs(delta_stan - (q2-q1)),
                       qmle_reference_error = max(abs(q1-ref1), abs(q2-ref2)))
  result$pass <- result$stan_qmle_error < 1e-6 & result$qmle_reference_error < 1e-6
  result
}

main <- function() {
  cfg <- parse_options(commandArgs(trailingOnly = TRUE))
  required <- c("yuima", "rstan", "posterior", "ggplot2", "jsonlite", "pkgload")
  missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing)) stop("Install required packages: ", paste(missing, collapse = ", "))
  script_arg <- grep("^--file=", commandArgs(), value = TRUE)[1]
  script_file <- normalizePath(sub("^--file=", "", script_arg))
  script_dir <- dirname(script_file)
  package_dir <- if (nzchar(cfg$package_dir)) normalizePath(cfg$package_dir) else
    normalizePath(file.path(script_dir, "..", "..", ".."))
  if (file.exists(file.path(package_dir, "R", "bayes.R"))) {
    pkgload::load_all(package_dir, quiet = TRUE)
  } else library(yuimaBayes)
  options(mc.cores = cfg$cores)
  out <- cfg$output
  if (file.exists(file.path(out, "config.json"))) stop("Output already contains a run; choose a new output directory.")
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  out <- normalizePath(out)
  log_event <- function(...) {
    msg <- paste(format(Sys.time(), "%Y-%m-%d %H:%M:%S", tz = "UTC"), "UTC", paste(..., collapse = " "))
    cat(msg, "\n"); flush.console()
    cat(msg, "\n", file = file.path(out, "progress.log"), append = TRUE)
  }
  warning_rows <- list()
  record_warnings <- function(label, expr) {
    withCallingHandlers(expr, warning = function(w) {
      warning_rows[[length(warning_rows)+1L]] <<- data.frame(stage = label, message = conditionMessage(w))
      log_event("WARNING", label, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  }
  ids <- strsplit(cfg$cases, ",", fixed = TRUE)[[1]]
  config_out <- cfg[setdiff(names(cfg), c("output", "package_dir"))]
  config_out$created_utc <- format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
  config_out$packages <- lapply(required, function(p) as.character(utils::packageVersion(p)))
  names(config_out$packages) <- required
  if (file.exists(file.path(package_dir, "R", "bayes.R"))) {
    config_out$source_md5 <- unname(tools::md5sum(file.path(package_dir, "R", "bayes.R")))
    file.copy(file.path(package_dir, "R", "bayes.R"), file.path(out, "source-bayes.R"))
  }
  jsonlite::write_json(config_out, file.path(out, "config.json"), pretty = TRUE, auto_unbox = TRUE)
  writeLines(capture.output(sessionInfo()), file.path(out, "session-info.txt"))
  all_summary <- all_diagnostics <- all_qmle <- all_checks <- all_timing <- all_cases <- list()
  for (case_id in ids) {
    index <- match(case_id, c("ou1", "nonlinear2", "ou3"))
    spec <- make_case(case_id)
    case_dir <- file.path(out, case_id)
    dir.create(case_dir, showWarnings = FALSE)
    log_event("START", case_id, spec$title)
    data <- simulate_case(spec, cfg$n, cfg$dt, cfg$seed + 100L * index)
    write.csv(data.frame(time = data$times, data$x), file.path(case_dir, "data.csv"), row.names = FALSE)
    write.csv(data.frame(parameter = names(spec$truth), truth = unname(spec$truth)),
               file.path(case_dir, "truth.csv"), row.names = FALSE)
    jsonlite::write_json(list(drift = paste0("-theta", seq_len(spec$d), "*", spec$states),
                              diffusion = lapply(spec$model@diffusion, function(row) as.character(row)),
                              bounds = spec$bounds, priors = spec$priors),
                         file.path(case_dir, "model.json"), pretty = TRUE, auto_unbox = TRUE)
    all_cases[[case_id]] <- data.frame(case = case_id, title = spec$title, d = spec$d, r = spec$r,
                                       parameters = length(spec$truth), intervals = cfg$n,
                                       dt = cfg$dt, horizon = cfg$n * cfg$dt,
                                       data_seed = cfg$seed + 100L * index)
    start <- lapply(names(spec$truth), function(nm) {
      if (nm == "rho") 0 else if (startsWith(nm, "theta")) 1 else 0.7
    }); names(start) <- names(spec$truth)
    lower <- lapply(spec$bounds, "[", 1L); upper <- lapply(spec$bounds, "[", 2L)
    for (joint in c(TRUE, FALSE)) {
      label <- if (joint) "qmle_joint" else "qmle_adaptive"
      log_event(case_id, label)
      elapsed <- system.time(q <- record_warnings(paste(case_id, label),
        yuima::qmle(data$object, start = start, lower = lower, upper = upper,
                    joint = joint)))[["elapsed"]]
      estimates <- stats4::coef(q)
      qrow <- data.frame(case = case_id, method = label, parameter = names(estimates),
                         estimate = unname(estimates), truth = unname(spec$truth[names(estimates)]))
      all_qmle[[paste(case_id, label)]] <- qrow
      write.csv(qrow, file.path(case_dir, paste0(label, ".csv")), row.names = FALSE)
      all_timing[[paste(case_id, label)]] <- data.frame(case = case_id, method = label, seconds = elapsed)
    }
    independent <- reference_loglik(spec, data, as.list(spec$truth))
    qmle_ll <- as.numeric(yuima::quasilogl(data$object, param = as.list(spec$truth)))
    stopifnot(abs(independent - qmle_ll) < 1e-6)
    if (cfg$prepare_only) {
      log_event("PREPARATION PASSED", case_id, "independent likelihood error:", abs(independent-qmle_ll))
      next
    }
    log_event(case_id, "Bayes joint: compiling and sampling")
    elapsed <- system.time(joint_fit <- record_warnings(paste(case_id, "bayes_joint"),
      yuimaBayes::bayes(data$object, bounds = spec$bounds, priors = spec$priors,
                        default_prior = NULL, chains = cfg$chains, iter = cfg$iter,
                        warmup = cfg$warmup, seed = cfg$seed + 100L * index + 1L,
                        control = list(adapt_delta = 0.99, max_treedepth = 12))))[["elapsed"]]
    z <- fit_summary(joint_fit@fit, spec, "joint", case_dir)
    all_summary[[paste(case_id, "joint")]] <- z$summary
    all_diagnostics[[paste(case_id, "joint")]] <- z$diagnostics
    all_checks[[paste(case_id, "joint")]] <- check_likelihood(joint_fit@fit, spec, data, "joint")
    all_timing[[paste(case_id, "bayes_joint")]] <- data.frame(case = case_id, method = "bayes_joint", seconds = elapsed)
    log_event(case_id, "JOINT COMPLETED", "Rhat", signif(z$diagnostics$max_rhat, 5),
               "min ESS", round(z$diagnostics$min_bulk_ess), "divergences", z$diagnostics$divergences)

    log_event(case_id, "Bayes adaptive: compiling and sampling both stages")
    elapsed <- system.time(adaptive_fit <- record_warnings(paste(case_id, "bayes_adaptive"),
      yuimaBayes::bayes(data$object, bounds = spec$bounds, priors = spec$priors,
                        default_prior = NULL, adaptive = TRUE, chains = cfg$chains,
                        iter = cfg$iter, warmup = cfg$warmup,
                        seed = cfg$seed + 100L * index + 2L,
                        control = list(adapt_delta = 0.99, max_treedepth = 12))))[["elapsed"]]
    for (stage in c("diffusion", "drift")) {
      sf <- if (stage == "diffusion") adaptive_fit@fit$stage1 else adaptive_fit@fit$stage2
      z <- fit_summary(sf, spec, stage, case_dir)
      all_summary[[paste(case_id, stage)]] <- z$summary
      all_diagnostics[[paste(case_id, stage)]] <- z$diagnostics
      all_checks[[paste(case_id, stage)]] <- check_likelihood(sf, spec, data, stage, adaptive_fit@fit$plugin)
      log_event(case_id, toupper(stage), "COMPLETED", "Rhat", signif(z$diagnostics$max_rhat, 5),
                 "min ESS", round(z$diagnostics$min_bulk_ess), "divergences", z$diagnostics$divergences)
    }
    all_timing[[paste(case_id, "bayes_adaptive")]] <- data.frame(case = case_id, method = "bayes_adaptive", seconds = elapsed)
    for (table in c("summary", "diagnostics", "checks", "qmle", "timing", "cases")) {
      rows <- get(paste0("all_", table))
      write.csv(do.call(rbind, rows), file.path(out, paste0(table, ".csv")), row.names = FALSE)
    }
    rm(joint_fit, adaptive_fit); gc()
    log_event("FINISHED", case_id)
  }
  for (table in c("summary", "diagnostics", "checks", "qmle", "timing", "cases")) {
    rows <- get(paste0("all_", table))
    if (length(rows)) write.csv(do.call(rbind, rows), file.path(out, paste0(table, ".csv")), row.names = FALSE)
  }
  warnings <- if (length(warning_rows)) do.call(rbind, warning_rows) else data.frame(stage=character(), message=character())
  write.csv(warnings, file.path(out, "warnings.csv"), row.names = FALSE)
  if (!cfg$prepare_only) {
    source(file.path(script_dir, "report.R"), local = TRUE)
    write_experiment_report(out)
  }
  log_event("ALL CASES COMPLETED")
}
if (sys.nframe() == 0L) main()

