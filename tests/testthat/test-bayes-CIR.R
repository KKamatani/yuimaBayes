
## Build the CIR model
#   dX_t = κ(θ − X_t) dt + σ √X_t dW_t
#     • κ, θ, σ > 0
#   Note: This uses a Gaussian Euler transition; positivity is encouraged by
#   bounds/priors but not hard-enforced by the likelihood approximation.

mod <- setModel(
  drift          = "kappa*(theta - x)",
  diffusion      = "sigma*sqrt(x)",
  time.variable  = "t",
  state.variable = "x",
  solve.variable = "x"
)

yuima <- setYuima(
  model    = mod,
  sampling = setSampling(Terminal = 2, n = 250)
)

set.seed(42)
sim <- simulate(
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

fit <- bayes(
  sim,
  bounds        = bounds,
  priors        = priors,
  default_prior = NULL, 
  chains        = 4,
  iter          = 2000
)

print(fit@fit)
