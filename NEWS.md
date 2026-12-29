# yuimaBayes 0.0.1.0000

- Allow adaptive estimation when all parameters occur in the diffusion,
  including models containing only shared drift/diffusion parameters.
  Return the Stage 1 fit with `stage2 = NULL` and an empty drift partition.
- Support this result in `coef()`, `print()`, and `plot()`, and document its
  centred quasi-likelihood and distinction from joint estimation.
- Reject diffusion partitions that omit diffusion parameters or include
  drift-only parameters, rather than compiling an invalid Stan model or
  treating a prior-only estimate as a diffusion estimate.
- Preserve parameter names and ordering in diffusion plug-in estimates, and
  avoid collisions when a model parameter is named `dX`.
- Accept univariate observed paths stored as zoo vectors by retaining an
  explicit single-column matrix during likelihood construction.
- Add analytic log-density regression tests for shared-only, mixed, fixed-drift,
  and multivariate rectangular models, including the public result methods.
- Support rectangular diffusion coefficients in joint and adaptive Bayesian
  estimation. State and Brownian noise dimensions may differ, provided the
  Euler covariance is positive definite.
- Reject models with fewer noise sources than state variables before Stan
  compilation.
- Use the generated covariance variable name consistently in the diffusion
  stage, including when a model parameter is named `Sigma`.
- Add likelihood regression comparisons against `yuima::quasilogl()` and
  correct the CIR joint-estimation test.
- Document installation, both estimation modes, model assumptions, and the
  scope of validation in English.
