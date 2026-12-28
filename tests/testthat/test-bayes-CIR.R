test_that("CIR joint estimation fits end-to-end", {
  # Gaussian Euler transitions for dX = kappa*(theta-X)*dt + sigma*sqrt(X)*dW.
  mod <- yuima::setModel(
    drift          = "kappa*(theta - x)",
    diffusion      = "sigma*sqrt(x)",
    time.variable  = "t",
    state.variable = "x",
    solve.variable = "x"
  )
  yuima <- yuima::setYuima(
    model = mod,
    sampling = yuima::setSampling(Terminal = 2, n = 250)
  )
  set.seed(42)
  sim <- yuima::simulate(
    yuima, xinit = 0.5,
    true.parameter = list(kappa = 3.0, theta = 1.2, sigma = 0.4)
  )
  fit <- bayes(
    sim,
    bounds = list(kappa = c(0, Inf), theta = c(0, Inf), sigma = c(0, Inf)),
    priors = list(kappa = "student_t(3, 0, 2)",
                  theta = "student_t(3, 0, 2)",
                  sigma = "student_t(3, 0, 0.5)"),
    default_prior = NULL,
    chains = 2, iter = 1000, seed = 42,
    control = list(adapt_delta = 0.95)
  )
  expect_s4_class(fit, "bayes.yuima")
  expect_s4_class(fit@fit, "stanfit")
  expect_setequal(names(coef(fit)), c("kappa", "theta", "sigma"))
  expect_true(all(is.finite(coef(fit))))
})
