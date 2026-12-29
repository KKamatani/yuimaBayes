# Rectangular diffusion experiment

This experiment tests parameter recovery and MCMC diagnostics for:

- A scalar OU model with two Brownian noise sources and two unknown coefficients.
- A two-state model with three noise sources, state-dependent diffusion, and five unknown coefficients.
- A three-state OU model with four noise sources and seven unknown coefficients, including correlation.

The data generator is implemented independently with numeric Euler updates.
Each case compares joint and adaptive Bayesian inference with the corresponding
yuima QMLE estimates. It also checks the generated likelihood against both
yuima::quasilogl() and an independent Gaussian calculation.

## Running from a source checkout

Install the dependencies in DESCRIPTION, plus pkgload, posterior, ggplot2, and
jsonlite. A working rstan C++ toolchain is required. From the package root:

    Rscript inst/experiments/rectangular-diffusion/run.R --output ../rectangular-results

Defaults: 1,000 intervals, time step 0.05, four chains, 2,000 iterations per
chain including 1,000 warmup iterations, and two CPU workers. The script loads
the local package source. It does not run Git commands.

Settings can be changed explicitly:

    Rscript inst/experiments/rectangular-diffusion/run.R --output ../rectangular-run-2 --seed 20261216 --n 2000 --dt 0.05 --iter 4000 --warmup 2000 --cores 2

Select cases with --cases ou1,nonlinear2,ou3. To validate only data generation,
QMLE calls, and the independent likelihood calculation before running Stan,
use --prepare-only true. Supply --package-dir when the source checkout is not
at the default location relative to the script.

Use a new output directory for each run. Outputs include a report, numerical
tables, chain diagnostics, compressed posterior draws, generated Stan code,
trace plots, and parameter-comparison plots. All output is written to the
specified directory; generated results need not be placed in the repository.

## Interpretation

The simulation scheme matches the Euler likelihood. These runs assess
implementation and finite-sample parameter recovery, not approximation error
for exact SDE transitions. There is one dataset per case. Repeated datasets
are needed to assess bias, RMSE, and interval coverage rates.

Adaptive drift intervals are conditional on the estimated diffusion.
Inspect all recorded diagnostics before interpreting posterior summaries.
The report retains warnings and failed criteria instead of treating a
successful sampling call as evidence of convergence.

To regenerate figures and the report from saved tables without repeating MCMC:

    Rscript -e 'source("inst/experiments/rectangular-diffusion/report.R"); write_experiment_report("../rectangular-results")'

An optional scalar OU benchmark compares the observed-path QMLE with
closed-form Euler MLEs from independent AR(1) simulations:

    Rscript inst/experiments/rectangular-diffusion/scalar-ou-benchmark.R ../rectangular-results 5000 20261216

Regenerate the report afterward to include the benchmark. This evaluates
sampling variation of scalar MLEs; it does not estimate Bayesian coverage.

