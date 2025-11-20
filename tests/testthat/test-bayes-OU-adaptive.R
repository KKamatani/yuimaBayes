# tests/testthat/test-OU-adaptive.R
test_that("1D OU with adaptive diffusion runs", {
  mod <- yuima::setModel(
    drift          = "theta*(mu - x)",
    diffusion      = "sigma",
    time.variable  = "t",
    state.variable = "x",
    solve.variable = "x"
  )
  samp <- suppressWarnings(
    yuima::setSampling(Initial = 0, delta = 1/200, n = 200)
  )
  yuima  <- yuima::setYuima(model = mod, sampling = samp)

  set.seed(1)
  sim <- yuima::simulate(
    yuima, xinit = 0,
    true.parameter = list(theta = 1, mu = 0, sigma = 0.3)
  )

  fit <- yuimaBayes::bayes(
    sim,
    bounds             = list(sigma = c(0, Inf)),
    priors             = list(sigma = "student_t(3, 0, 0.5)"),
    default_prior      = "student_t(3, 0, 2.5)",
    adaptive = TRUE,
    chains             = 2,
    iter               = 600,
    control            = list(adapt_delta = 0.95)
  )

  expect_true(inherits(fit, "bayes.yuima"))
  expect_true(is.list(fit@fit))
  expect_true(inherits(fit@fit$stage1, "stanfit"))
  expect_true(inherits(fit@fit$stage2, "stanfit"))

  est <- coef(fit)
  expect_true(all(c("sigma", "theta", "mu") %in% names(est)))

  out <- capture.output(print(fit))
  expect_true(length(out) > 0)
})