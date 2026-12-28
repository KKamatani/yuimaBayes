# The log-price model has a shared volatility and, optionally, a free drift.
# Its name, Sigma, also exercises a collision with the generated covariance.
# The fixed observed path lets us check the Stan targets analytically.
shared_times <- c(0, 0.10, 0.30, 0.40, 0.55, 0.80, 1.00)
shared_x <- c(0, 0.13, 0.02, -0.20, -0.05, 0.14, 0.32)

shared_model <- function(drift) {
  model <- yuima::setModel(drift = drift, diffusion = "Sigma",
                           state.variable = "x", solve.variable = "x")
  path <- zoo::zoo(shared_x, order.by = shared_times)
  suppressWarnings(yuima::setYuima(model = model, data = yuima::setData(path),
                                  variable_data_mapping = list(x = 1)))
}

shared_fit <- function(model, ...) {
  yuimaBayes::bayes(model, bounds = list(Sigma = c(0, Inf)),
                    default_prior = "normal(0, 2)", chains = 2, cores = 1,
                    iter = 2000, seed = 317, control = list(adapt_delta = 0.95), ...)
}

# Compare log densities up to their additive constant on the constrained scale.
shared_log_density <- function(fit, pars) {
  rstan::log_prob(fit, rstan::unconstrain_pars(fit, pars), adjust_transform = FALSE)
}

test_that("a shared-only model returns its centered diffusion fit", {
  fit <- shared_fit(shared_model("-Sigma^2 / 2"), adaptive = TRUE)
  stages <- fit@fit
  expect_named(stages, c("stage1", "stage2", "plugin", "split"))
  expect_s4_class(stages$stage1, "stanfit")
  expect_null(stages$stage2)
  expect_identical(stages$split, list(diffusion = "Sigma", drift = character(0)))

  draws <- rstan::extract(stages$stage1)
  expect_setequal(setdiff(names(draws), "lp__"), "Sigma")
  expect_equal(stages$plugin, c(Sigma = mean(draws$Sigma)))
  expect_equal(stats::coef(fit), stages$plugin)

  stage1_target <- function(sigma) {
    sum(dnorm(diff(shared_x), 0, sigma * sqrt(diff(shared_times)), log = TRUE)) +
      dnorm(sigma, 0, 2, log = TRUE)
  }
  expect_equal(shared_log_density(stages$stage1, list(Sigma = 0.5)) -
                 shared_log_density(stages$stage1, list(Sigma = 0.9)),
               stage1_target(0.5) - stage1_target(0.9))

  expect_output(print(fit), "Stage 1")
  expect_output(print(fit), "Stage 2 skipped")
  expect_identical(fit@yuima@model@parameter@common, "Sigma")
  grDevices::pdf(NULL)
  tryCatch(expect_identical(graphics::plot(fit), fit), finally = grDevices::dev.off())
})

test_that("a shared volatility is fixed in both coefficients in stage 2", {
  model <- shared_model("mu - Sigma^2 / 2")
  fit <- shared_fit(model, adaptive = TRUE, diffusion_pars = "Sigma")
  stages <- fit@fit
  expect_identical(stages$split, list(diffusion = "Sigma", drift = "mu"))
  expect_s4_class(stages$stage2, "stanfit")

  diffusion_draws <- rstan::extract(stages$stage1)
  drift_draws <- rstan::extract(stages$stage2)
  expect_setequal(setdiff(names(diffusion_draws), "lp__"), "Sigma")
  expect_setequal(setdiff(names(drift_draws), "lp__"), "mu")
  expect_equal(stages$plugin, c(Sigma = mean(diffusion_draws$Sigma)))
  expect_equal(stats::coef(fit), c(stages$plugin, mu = mean(drift_draws$mu)))

  stage2_target <- function(mu) {
    sigma <- stages$plugin[["Sigma"]]
    dt <- diff(shared_times)
    sum(dnorm(diff(shared_x), (mu - sigma^2 / 2) * dt, sigma * sqrt(dt), log = TRUE)) +
      dnorm(mu, 0, 2, log = TRUE)
  }
  expect_equal(shared_log_density(stages$stage2, list(mu = 0.3)) -
                 shared_log_density(stages$stage2, list(mu = -0.6)),
               stage2_target(0.3) - stage2_target(-0.6))
  expect_output(print(fit), "Stage 2 \\(drift given diffusion\\)")
  grDevices::pdf(NULL)
  tryCatch(expect_identical(graphics::plot(fit), fit), finally = grDevices::dev.off())
})

test_that("joint estimation includes information from the shared drift", {
  fit <- shared_fit(shared_model("-Sigma^2 / 2"))
  expect_s4_class(fit@fit, "stanfit")
  expect_equal(stats::coef(fit), c(Sigma = mean(rstan::extract(fit@fit)$Sigma)))

  joint_target <- function(sigma) {
    dt <- diff(shared_times)
    sum(dnorm(diff(shared_x), -sigma^2 / 2 * dt, sigma * sqrt(dt), log = TRUE)) +
      dnorm(sigma, 0, 2, log = TRUE)
  }
  expect_equal(shared_log_density(fit@fit, list(Sigma = 0.5)) -
                 shared_log_density(fit@fit, list(Sigma = 0.9)),
               joint_target(0.5) - joint_target(0.9))
  # The full Euler target is not the centered Stage 1 target at finite dt.
  centered_target <- function(sigma) {
    sum(dnorm(diff(shared_x), 0, sigma * sqrt(diff(shared_times)), log = TRUE)) +
      dnorm(sigma, 0, 2, log = TRUE)
  }
  expect_gt(abs((joint_target(0.5) - joint_target(0.9)) -
                  (centered_target(0.5) - centered_target(0.9))), 0.01)
})

test_that("an explicit split cannot omit diffusion or include drift-only parameters", {
  model <- shared_model("mu - Sigma^2 / 2")
  expect_error(shared_fit(model, adaptive = TRUE, diffusion_pars = "mu"), "Sigma")
  expect_error(shared_fit(model, adaptive = TRUE, diffusion_pars = c("mu", "Sigma")), "mu|drift")
  model <- shared_model("mu - theta*x - Sigma^2 / 2")
  expect_error(shared_fit(model, adaptive = TRUE, diffusion_pars = c("mu", "Sigma")),
               "drift-only parameters: mu")
  expect_error(shared_fit(model, adaptive = TRUE, diffusion_pars = "unknown"),
               "not found among model parameters")
})

test_that("a fixed drift also needs only the diffusion stage", {
  fit <- shared_fit(shared_model("0.2"), adaptive = TRUE, diffusion_pars = "Sigma")
  expect_null(fit@fit$stage2)
  expect_identical(fit@fit$split$drift, character(0))
  expect_equal(stats::coef(fit), fit@fit$plugin)
  expected <- function(sigma) {
    sum(dnorm(diff(shared_x), 0, sigma * sqrt(diff(shared_times)), log = TRUE)) +
      dnorm(sigma, 0, 2, log = TRUE)
  }
  expect_equal(shared_log_density(fit@fit$stage1, list(Sigma = 0.5)) -
                 shared_log_density(fit@fit$stage1, list(Sigma = 0.9)),
               expected(0.5) - expected(0.9))
})

test_that("multiple shared parameters support rectangular diffusion and explicit ordering", {
  values <- cbind(shared_x, c(0, -0.08, 0.14, 0.05, -0.12, 0.20, 0.10))
  model <- yuima::setModel(
    drift = c("-Sigma*x1", "-dX*x2"),
    diffusion = matrix(c("Sigma", "0", "0.1", "0", "dX", "0.2"),
                       nrow = 2, byrow = TRUE),
    state.variable = c("x1", "x2"), solve.variable = c("x1", "x2")
  )
  object <- suppressWarnings(yuima::setYuima(
    model = model, data = yuima::setData(zoo::zoo(values, shared_times)),
    variable_data_mapping = list(x1 = 1, x2 = 2)
  ))
  fit <- yuimaBayes::bayes(
    object, adaptive = TRUE, diffusion_pars = c("dX", "Sigma", "dX"),
    bounds = list(Sigma = c(0, Inf), dX = c(0, Inf)),
    default_prior = "normal(0, 2)", chains = 2, cores = 1,
    iter = 2000, seed = 318, control = list(adapt_delta = 0.95)
  )
  expect_null(fit@fit$stage2)
  expect_identical(fit@fit$split, list(diffusion = c("dX", "Sigma"), drift = character(0)))
  expect_named(fit@fit$plugin, c("dX", "Sigma"))
  draws <- rstan::extract(fit@fit$stage1)
  expected_means <- c(dX = mean(draws$dX), Sigma = mean(draws$Sigma))
  expect_equal(fit@fit$plugin, expected_means)
  expect_equal(stats::coef(fit), expected_means)
  expect_setequal(setdiff(names(draws), "lp__"), c("dX", "Sigma"))
  target <- function(pars) {
    G <- matrix(c(pars$Sigma, 0, 0.1, 0, pars$dX, 0.2), 2, byrow = TRUE)
    increments <- diff(values)
    dt <- diff(shared_times)
    sum(vapply(seq_along(dt), function(i) {
      L <- t(chol(tcrossprod(G) * dt[i]))
      z <- forwardsolve(L, increments[i, ])
      -log(2*pi) - sum(log(diag(L))) - sum(z^2)/2
    }, numeric(1))) + sum(dnorm(unlist(pars), 0, 2, log = TRUE))
  }
  p1 <- list(dX = 0.4, Sigma = 0.5)
  p2 <- list(dX = 0.7, Sigma = 0.9)
  expect_equal(shared_log_density(fit@fit$stage1, p1) -
                 shared_log_density(fit@fit$stage1, p2), target(p1) - target(p2),
               tolerance = 1e-8)
})
