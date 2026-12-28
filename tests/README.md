# Validation record

## Shared-parameter adaptive estimation

Validation date: 2026-12-15. Environment: R 4.6.1, yuima 1.15.35,
rstan 2.39.1, testthat 3.3.2.

The shared-parameter regression file completed six cases and 40 assertions
with no failures or sampling warnings. The original shared-only error was
also reproduced against the implementation preceding this change, before
Stan compilation.

The nine existing OU, CIR, and rectangular cases were rerun together and
passed all 41 assertions. Across the two runs, all 15 cases and 81 assertions
passed, with no failures, errors, or skips. The existing suite emitted 25
warnings: two YUIMA time-interval redefinition warnings and 23 Stan diagnostic
warnings, including divergent transitions and low effective sample sizes.
These execution checks do not establish convergence of the existing short
MCMC examples. The shared-parameter tests emitted no warnings.

`R CMD check --no-manual --no-tests --no-examples` completed with Status: OK.
Tests were run separately; the help-page MCMC examples were not executed.

| Case | Check |
|---|---|
| Shared-only log-price model | Stage 1 draws and means, `stage2 = NULL`, empty drift split, and analytic centered log density. |
| Shared volatility and a drift-only parameter | The volatility plug-in is used in both coefficients; Stage 2 matches its analytic conditional log density. |
| Explicit joint estimation | Full Euler log density includes the shared drift term and differs from the centered target. |
| Invalid parameter partitions | Missing diffusion names, unknown names, and added drift-only names produce errors. |
| Fixed drift | Adaptive estimation completes after Stage 1. |
| Two states, three noise sources, two shared parameters | Analytic multivariate density, explicit parameter ordering, duplicate names, and `Sigma`/`dX` collisions. |

The public `coef()`, `print()`, and `plot()` methods are exercised for both
one-stage and two-stage adaptive results. The scalar data checks use an
irregular observation grid. Stan targets include the specified priors and
exclude transformation Jacobians; differences remove additive constants.
These are regression checks of the requested distributions, not a study of
frequentist coverage or a claim that every supported posterior converges.

Run the focused tests from the package source directory:

```sh
Rscript -e 'testthat::test_local(filter = "shared-adaptive")'
```

The README code chunks parse successfully, and all three simulation examples
execute. MCMC examples in the README are not evaluated during document
generation; actual Stan execution is covered by the regression tests. See
the [statistical and API design notes](../inst/docs/adaptive-estimation.md)
for the stage targets and the interpretation of shared parameters.

## Rectangular diffusion validation

This record describes the validation of rectangular diffusion coefficients in
yuimaBayes. It covers joint estimation and adaptive two-stage estimation under
the positive-definite Euler covariance assumption.

## Model assumptions

The state has dimension `d`, the Brownian motion has dimension `r`, and the
diffusion coefficient `G` has shape `d` by `r`. Both estimation modes use the
covariance `G %*% t(G) * dt`. The covariance must be positive definite at the
states and parameter values being evaluated. Models with `r < d` are rejected
before Stan compilation; `r >= d` alone does not establish nondegeneracy.

Each unknown coefficient is represented by a named scalar parameter. In
adaptive mode, the second-stage likelihood conditions on the first-stage
posterior means of the diffusion parameters.

## Coverage and recorded results

Validation date: 2026-12-15. Environment: R 4.6.1, yuima 1.15.35, rstan 2.39.1.

| Case | Recorded result |
|---|---|
| Three states, four noise sources, six unknown coefficients | Joint and adaptive estimation completed with finite coefficient estimates. |
| Joint, diffusion-stage, and drift-stage log-likelihood differences | Matched differences from `yuima::quasilogl()` at the tested parameter values, with tolerance `1e-7`. |
| One state and two noise sources | Joint estimation completed; the likelihood comparison passed. |
| Fewer noise sources than states | Both modes reported the expected error before compilation. |
| Existing scalar OU, two-dimensional OU, and CIR cases | Joint and adaptive regression assertions passed. |
| `R CMD check --no-manual --no-tests --no-examples` | Status: OK. Tests were run separately. |

The nine test cases contain 41 passing assertions: 15 in the rectangular
cases and 26 in the OU/CIR regression cases. These results were obtained
across targeted runs. The CIR joint test was rerun after correcting its
namespace-qualified calls and adding explicit assertions.

Likelihood comparisons use differences between two parameter points to cancel
parameter-independent normalizing constants omitted by Stan. They disable
priors and transformation Jacobians. The diffusion-stage comparison uses zero
drift; the drift-stage comparison holds diffusion parameters at their plug-in
values. These checks assess the generated likelihood, independently of the
quality of the sampled posterior summaries.

## Sampling diagnostics

The recorded runs are execution and likelihood regression checks, not evidence
that every fitted posterior has converged. The scalar rectangular case
reported low tail effective sample size. Existing OU/CIR cases reported low
effective sample sizes, and some OU runs also reported divergent transitions
or the maximum tree depth being exceeded.

For substantive inference, inspect diagnostics for the chosen model and data,
resolve divergences, and obtain adequate effective sample sizes before
reporting posterior summaries. Passing the assertions above does not replace
that assessment.

## Reproducing the checks

Install the package dependencies from `DESCRIPTION` and `testthat`, and run
these commands from the package source directory:

```sh
Rscript -e 'testthat::test_local()'
R CMD build .
R CMD check --no-manual --no-tests --no-examples yuimaBayes_0.0.1.0000.tar.gz
```

The last command checks package structure, loading, code, and documentation;
it deliberately omits tests and examples because tests are run separately.
Use `R CMD check --no-manual` without the other exclusions for a check that
also runs tests and examples. Stan compilation requires a compatible C++
toolchain. Sampling diagnostics can vary between runs, especially for tests
without a fixed Stan seed.
