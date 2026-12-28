<!-- README.md is generated from README.Rmd. Please edit README.Rmd. -->

# yuimaBayes

Bayesian inference for stochastic differential equation models defined
with [yuima](https://github.com/yuimaproject/yuima), using Stan through
`rstan`.

`yuimaBayes` generates a Gaussian Euler transition likelihood from a
model’s drift and diffusion coefficients. It supports joint estimation
of all model parameters and adaptive estimation in two stages: diffusion
parameters first, then any remaining drift parameters conditional on the
estimated diffusion.

## Installation

A working C++ toolchain compatible with your installed version of
`rstan` is required to compile the generated Stan models. Install the
package from GitHub:

``` r
install.packages("remotes")
remotes::install_github("KKamatani/yuimaBayes")
```

To install a source checkout, first install the dependencies listed in
`DESCRIPTION`, then run `R CMD INSTALL .` from the package directory.

## Quick start

The following example simulates a one-dimensional Ornstein-Uhlenbeck
process. All examples are shown without running MCMC during README
generation.

``` r
library(yuima)
library(yuimaBayes)

model <- setModel(
  drift = "-theta*x",
  diffusion = "sigma",
  state.variable = "x",
  solve.variable = "x"
)
sampling <- setSampling(Initial = 0, Terminal = 20, n = 400)

set.seed(101)
sim <- simulate(
  setYuima(model = model, sampling = sampling),
  xinit = 0,
  true.parameter = list(theta = 1, sigma = 0.4)
)
```

Estimate the drift and diffusion parameters jointly:

``` r
fit <- bayes(
  sim,
  bounds = list(theta = c(0, Inf), sigma = c(0, Inf)),
  priors = list(theta = "normal(0, 2)", sigma = "student_t(3, 0, 0.5)"),
  chains = 2,
  iter = 1000,
  seed = 102,
  control = list(adapt_delta = 0.95)
)

coef(fit)                       # Posterior means
print(fit)                      # Stan summary
plot(fit)                       # Posterior summary plot
rstan::traceplot(fit@fit)        # Inspect the chains
```

The iteration count is illustrative. Check convergence diagnostics for
the model and data being analysed before interpreting the posterior
summaries.

## Adaptive estimation

Set `adaptive = TRUE` to estimate diffusion parameters from a centred
Gaussian increment likelihood, then estimate the remaining drift
parameters using the Euler transition likelihood. The second stage fixes
the diffusion parameters at their first-stage posterior means; it does
not propagate their posterior uncertainty. Parameters shared by the
drift and diffusion belong to the first stage and are fixed in both
coefficients during the second stage. This follows the parameter
grouping used by the two-stage non-CARMA estimator in [YUIMA PR
\#27](https://github.com/yuimaproject/yuima/pull/27).

``` r
fit_adaptive <- bayes(
  sim,
  adaptive = TRUE,
  bounds = list(theta = c(0, Inf), sigma = c(0, Inf)),
  priors = list(theta = "normal(0, 2)", sigma = "student_t(3, 0, 0.5)"),
  chains = 2,
  iter = 1000,
  seed = 103,
  control = list(adapt_delta = 0.95)
)

coef(fit_adaptive)
print(fit_adaptive)
```

By default, `diffusion_pars` is read from the yuima model’s diffusion
parameter names. Supply it explicitly when necessary, for example
`diffusion_pars = c("sigma1", "sigma2")`. It must include the unknown
coefficients used by the diffusion expressions, including shared
parameters, and must not contain drift-only parameters. Invalid
partitions are rejected before Stan compilation. A drift-only parameter
has no information from the Stage 1 likelihood; with independent priors,
its Stage 1 posterior would only reproduce its prior. Adaptive
estimation requires at least one diffusion parameter.

When all model parameters occur in the diffusion, Stage 1 completes the
fit. For example, a log-price model with `drift = "-sigma^2/2"` and
`diffusion = "sigma"` has a single shared parameter:

``` r
shared_model <- setModel(
  drift = "-sigma^2/2", diffusion = "sigma",
  state.variable = "x", solve.variable = "x"
)
set.seed(106)
shared_sim <- simulate(
  setYuima(model = shared_model, sampling = sampling),
  xinit = 0, true.parameter = list(sigma = 0.4)
)
shared_fit <- bayes(
  shared_sim, adaptive = TRUE, bounds = list(sigma = c(0, Inf)),
  priors = list(sigma = "student_t(3, 0, 0.5)"),
  chains = 2, iter = 1000, seed = 107,
  control = list(adapt_delta = 0.95)
)
is.null(shared_fit@fit$stage2)  # TRUE: no drift-only parameters
shared_fit@fit$split$drift     # character(0)
coef(shared_fit)              # Stage 1 posterior mean of sigma
```

The centred Stage 1 quasi-likelihood omits the drift from the increment
mean. It is a high-frequency approximation and does not give the same
finite-sample posterior as joint estimation. Use `adaptive = FALSE` to
include drift information about shared parameters. Stage 1 can identify
parameters only through `G %*% t(G)`; for example, the positive bound
above resolves the sign ambiguity of scalar volatility. See the
[statistical and API design notes](inst/docs/adaptive-estimation.md) for
the stage targets and limitations.

## State, noise, and parameter dimensions

The state dimension `d`, Brownian noise dimension `r`, and number of
unknown scalar coefficients may differ. Supply the diffusion coefficient
`G` as a `d` by `r` matrix. For an observation interval `dt`, the
transition has mean `x + drift(x) * dt` and covariance
`G(x) %*% t(G(x)) * dt`.

This example has two state variables, three noise sources, and four
unknown coefficients:

``` r
rectangular_model <- setModel(
  drift = c("-theta1*x1", "-theta2*x2"),
  diffusion = matrix(
    c("sigma1", "0",      "0.1",
      "0",      "sigma2", "0.2"),
    nrow = 2, ncol = 3, byrow = TRUE
  ),
  state.variable = c("x1", "x2"),
  solve.variable = c("x1", "x2")
)

set.seed(104)
rectangular_sim <- simulate(
  setYuima(model = rectangular_model, sampling = sampling),
  xinit = c(0, 0),
  true.parameter = list(theta1 = 1, theta2 = 1.2, sigma1 = 0.5, sigma2 = 0.7)
)
```

``` r
rectangular_fit <- bayes(
  rectangular_sim,
  bounds = list(
    theta1 = c(0, Inf), theta2 = c(0, Inf),
    sigma1 = c(0, Inf), sigma2 = c(0, Inf)
  ),
  chains = 2,
  iter = 1000,
  seed = 105,
  control = list(adapt_delta = 0.95)
)
coef(rectangular_fit)
```

The same model can be estimated with `adaptive = TRUE`. As in the
ordinary nondegenerate diffusion likelihood used by `yuima::qmle()`,
`G %*% t(G)` must be positive definite at the observed states and
parameter values being evaluated. The noise dimension must be at least
the state dimension, but this alone does not ensure a positive-definite
covariance. Models with fewer noise sources than states are rejected
before Stan compilation. Degenerate diffusions require a different
likelihood.

## Bounds and priors

`bounds` is a named list of lower and upper limits, such as
`list(sigma = c(0, Inf), rho = c(-1, 1))`. Use `-Inf` for an unbounded
lower limit and `Inf` for an unbounded upper limit. Unlisted parameters
have no Stan bounds.

`priors` maps parameter names to Stan distribution expressions without a
trailing semicolon. Unlisted parameters, including entries set to
`NULL`, receive `default_prior`, which defaults to `"normal(0, 5)"`. Set
an individual entry to `FALSE` to suppress its prior. Set
`default_prior = NULL` to suppress default priors; explicitly supplied
priors still apply. For likelihood-only inference, also leave `priors`
empty.

## Returned objects

`bayes()` returns an S4 object of class `bayes.yuima`:

| Slot | Contents |
|----|----|
| `fit` | A `stanfit` in joint mode; a list containing `stage1`, `stage2`, `plugin`, and `split` in adaptive mode. |
| `call` | The original function call. |
| `yuima` | The input model and data. |

In adaptive mode, `stage1` is always a `stanfit`. `stage2` is a
`stanfit` when drift-only parameters remain, and `NULL` otherwise.
`plugin` contains the named Stage 1 posterior means. `split$diffusion`
and `split$drift` record the parameter groups; the latter is
`character(0)` when Stage 2 is skipped.

`coef()` returns named posterior means, with each parameter appearing
once. `print()` and `plot()` display the stages that were fitted. Access
the underlying Stan fits for further diagnostics or posterior draws:

``` r
joint_draws <- rstan::extract(fit@fit)
diffusion_draws <- rstan::extract(fit_adaptive@fit$stage1)
if (!is.null(fit_adaptive@fit$stage2)) {
  drift_draws <- rstan::extract(fit_adaptive@fit$stage2)
}
```

See `help("bayes", package = "yuimaBayes")` for the full interface.
Additional arguments in `...` are forwarded to `rstan::sampling()`.

## Scope and limitations

- The likelihood is a Gaussian Euler approximation, not an exact
  transition density for an arbitrary SDE.
- Input observations and time indices must be complete, with positive
  time increments and one data column per state variable.
- Each unknown coefficient has a separate scalar name, such as `theta11`
  or `sigma2`. Indexed vector or matrix parameter declarations are not
  supported.
- Coefficient expressions must be compatible with Stan syntax after
  state variable substitution. The generator does not translate
  arbitrary R functions or currently support explicit dependence on the
  time variable.
- Successful sampling calls do not establish convergence. Inspect
  divergences, effective sample sizes, R-hat, and trace plots before
  using estimates.

## Development and validation

After installing the package dependencies and `testthat`, run the tests
from the source directory:

``` sh
Rscript -e 'testthat::test_local()'
```

The tests compile Stan models and run MCMC, so they require a working
C++ toolchain and take longer than ordinary unit tests. See [the
validation record](tests/README.md) for covered cases, likelihood
comparisons against `yuima::quasilogl()`, and the limitations of the
recorded sampling runs.

For parameter-recovery experiments with four-chain diagnostics, see the
[simulation study](inst/experiments/rectangular-diffusion/README.md). It
compares joint and adaptive Bayesian inference with QMLE on
independently generated data and saves numerical results, posterior
draws, and figures.

## License

GPL-3, as specified in `DESCRIPTION`.
