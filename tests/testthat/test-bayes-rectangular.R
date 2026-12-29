rectangular_ou <- function(d, n = 200L) {
  states <- paste0("x", seq_len(d))
  drift_pars <- paste0("theta", seq_len(d))
  diffusion_pars <- paste0("sigma", seq_len(d))
  # Also exercise collision handling for the generated covariance name.
  diffusion_pars[d] <- "Sigma"
  G <- matrix("0", nrow = d, ncol = d + 1L)
  diag(G) <- diffusion_pars
  G[, d + 1L] <- as.character(seq_len(d) / 10)
  mod <- yuima::setModel(
    drift = paste0("-", drift_pars, "*", states),
    diffusion = G,
    state.variable = states, solve.variable = states
  )
  truth <- as.list(c(
    stats::setNames(0.8 + seq_len(d) / 10, drift_pars),
    stats::setNames(0.4 + seq_len(d) / 10, diffusion_pars)
  ))
  samp <- suppressWarnings(yuima::setSampling(Initial = 0, n = n, delta = 0.1))
  set.seed(701)
  sim <- yuima::simulate(yuima::setYuima(model = mod, sampling = samp),
                         xinit = rep(0, d), true.parameter = truth)
  list(sim = sim, truth = truth, drift = drift_pars, diffusion = diffusion_pars,
       bounds = stats::setNames(rep(list(c(0, Inf)), d), diffusion_pars))
}

stan_log_density <- function(fit, pars) {
  rstan::log_prob(fit, rstan::unconstrain_pars(fit, pars),
                  adjust_transform = FALSE)
}

expect_qmle_likelihood_difference <- function(fit, sim, p1, p2,
                                               sampled = names(p1)) {
  # Differences remove parameter-independent normalizing constants omitted
  # by Stan. No priors or transformation Jacobians enter this comparison.
  stan_difference <- stan_log_density(fit, p2[sampled]) -
    stan_log_density(fit, p1[sampled])
  qmle_difference <- as.numeric(yuima::quasilogl(sim, param = p2) -
                                 yuima::quasilogl(sim, param = p1))
  expect_equal(stan_difference, qmle_difference, tolerance = 1e-7)
}

test_that("3 states and 4 noise sources use the qmle covariance in both modes", {
  ex <- rectangular_ou(3L)
  p2 <- lapply(ex$truth, function(x) x * 1.15)

  joint <- bayes(ex$sim, bounds = ex$bounds, default_prior = NULL,
                 chains = 2, iter = 600, seed = 702,
                 control = list(adapt_delta = 0.95))
  expect_s4_class(joint@fit, "stanfit")
  expect_setequal(names(coef(joint)), names(ex$truth))
  expect_true(all(is.finite(coef(joint))))
  expect_qmle_likelihood_difference(joint@fit, ex$sim, ex$truth, p2)

  adaptive <- bayes(ex$sim, bounds = ex$bounds, default_prior = NULL,
                    adaptive = TRUE, chains = 2, iter = 600, seed = 703,
                    control = list(adapt_delta = 0.95))
  expect_s4_class(adaptive@fit$stage1, "stanfit")
  expect_s4_class(adaptive@fit$stage2, "stanfit")
  expect_setequal(names(coef(adaptive)), names(ex$truth))
  expect_true(all(is.finite(coef(adaptive))))

  zero_drift <- ex$sim
  zero_drift@model@drift <- as.expression(rep(0, 3L))
  expect_qmle_likelihood_difference(adaptive@fit$stage1, zero_drift,
                                    ex$truth, p2, ex$diffusion)
  plugged1 <- ex$truth
  plugged2 <- p2
  plugged1[ex$diffusion] <- as.list(adaptive@fit$plugin)
  plugged2[ex$diffusion] <- as.list(adaptive@fit$plugin)
  expect_qmle_likelihood_difference(adaptive@fit$stage2, ex$sim,
                                    plugged1, plugged2, ex$drift)
})

test_that("a scalar state can have multiple noise sources", {
  ex <- rectangular_ou(1L)
  fit <- bayes(ex$sim, bounds = ex$bounds, default_prior = NULL,
               chains = 2, iter = 600, seed = 704,
               control = list(adapt_delta = 0.95))
  expect_true(all(is.finite(coef(fit))))
  expect_setequal(names(coef(fit)), names(ex$truth))
  p2 <- lapply(ex$truth, function(x) x * 1.2)
  expect_qmle_likelihood_difference(fit@fit, ex$sim, ex$truth, p2)
})

test_that("too few noise sources are rejected before Stan compilation", {
  ex <- rectangular_ou(3L, n = 5L)
  ex$sim@model@diffusion <- lapply(ex$sim@model@diffusion, function(row) row[1:2])
  ex$sim@model@noise.number <- 2L
  for (adaptive in c(FALSE, TRUE)) {
    expect_error(bayes(ex$sim, adaptive = adaptive),
                 "noise dimension is smaller than state dimension")
  }
})
