test_that("CIR adaptive diffusion fits end-to-end", {
  skip_if_not_installed("yuima")

  mod <- yuima::setModel(
    drift          = "kappa*(theta - x)",
    diffusion      = "sigma*sqrt(x)",
    time.variable  = "t",
    state.variable = "x",
    solve.variable = "x"
  )

  yuima <- yuima::setYuima(
    model    = mod,
    sampling = yuima::setSampling(Terminal = 2, n = 250)
  )

  set.seed(42)
  sim <- yuima::simulate(
    yuima, 
    xinit          = 0.5,
    true.parameter = list(
      kappa = 3.0,
      theta = 1.2,
      sigma = 0.4
    )
  )

  bounds <- list(
    kappa = c(0, Inf),
    theta = c(0, Inf),
    sigma = c(0, Inf)
  )
  priors <- list(
    kappa = "student_t(3, 0, 2)",
    theta = "student_t(3, 0, 2)",
    sigma = "student_t(3, 0, 0.5)"
  )

  fit <- yuimaBayes::bayes(
    sim,
    bounds             = bounds,
    priors             = priors,
    default_prior      = NULL,
    adaptive = TRUE,
    chains             = 2,
    iter               = 800
  )

  expect_true(inherits(fit, "bayes.yuima"))
  expect_true(is.list(fit@fit))
  expect_true(inherits(fit@fit$stage1, "stanfit"))
  expect_true(inherits(fit@fit$stage2, "stanfit"))

  est <- coef(fit)
  expect_true(all(c("sigma", "kappa", "theta") %in% names(est)))

  out <- capture.output(print(fit))
  expect_true(length(out) > 0)
})