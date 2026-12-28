#' @title Bayesian inference for \pkg{yuima} objects via Stan
#'
#' @importFrom methods new setClass setGeneric setMethod
#'
#' @description
#' This function generates Stan code on the fly and performs Bayesian
#' inference for (possibly multivariate) stochastic differential equations
#' stored in a \pkg{yuima} object.
#'
#' Each model parameter appearing in the drift or diffusion specification is
#' declared as its own scalar parameter in Stan, so posterior draws retain
#' their symbolic names and can be inspected directly in the Stan output.
#'
#' In addition to standard joint Bayesian estimation, an optional
#' \emph{adaptive} mode is provided. In this two–stage mode the
#' diffusion parameters are first estimated by Bayesian inference (Stage 1),
#' and their posterior means are extracted. If drift-only parameters remain,
#' Stage 2 samples them with the diffusion estimates fixed throughout the
#' Euler-type transition. This mirrors the
#' adaptive two–step procedures used in quasi-likelihood theory, but is
#' implemented entirely within Stan.
#'
#' @details
#' The function parses the drift and diffusion components stored in
#' \code{object@model} and constructs a Gaussian Euler–type one–step
#' transition density. From this it auto–generates a Stan program with
#' one (by default unconstrained) real parameter for each model symbol,
#' optionally applying Stan bounds as requested via \code{bounds}. Any
#' parameter not listed in \code{bounds} remains unconstrained.
#'
#' When \code{adaptive = FALSE} (the default), all parameters are
#' estimated jointly using a single Stan model.
#'
#' When \code{adaptive = TRUE}, the set of parameters is split
#' into two disjoint subsets: \code{diffusion_pars} and the remaining
#' \dQuote{drift} parameters.
#'
#' \itemize{
#'   \item \strong{Stage 1 (diffusion)}:
#'     A diffusion–only Stan model is fit in which increments
#'     \eqn{\Delta X_t} are modelled as centred Gaussian random variables
#'     with covariance driven by the diffusion coefficient, i.e.
#'     \eqn{\Delta X_t \approx \mathcal N(0, \Sigma(\alpha)\,\Delta t)}.
#'     This high-frequency approximation omits the drift from the increment
#'     mean. Parameters shared by the drift and diffusion are estimated here.
#'     Their information from the data in this stage comes through the
#'     diffusion covariance. The posterior means are then extracted.
#'
#'   \item \strong{Stage 2 (drift given diffusion)}:
#'     The Euler–type transition is used, but the diffusion
#'     parameters are fixed at their Stage 1 means wherever they occur,
#'     including in the drift. Only drift-only parameters are sampled.
#'     If none remain, Stage 1 completes the fit and Stage 2 is skipped.
#' }
#' Stage 2 conditions on the diffusion estimates and does not propagate
#' their posterior uncertainty.
#' Use \code{adaptive = FALSE} to include drift information about shared
#' parameters in their finite-sample Euler posterior. Stage 1 identifies
#' parameters only through the diffusion covariance: for example, a positive
#' bound on a scalar volatility resolves its sign ambiguity.
#'
#' The resulting \code{"bayes.yuima"} object stores the Stan fits
#' internally. The \code{print()} method and the S3 plot method
#' \code{plot.bayes.yuima()} are implemented so that joint and adaptive
#' fits can be inspected in a unified way:
#'
#' \itemize{
#'   \item In joint mode, \code{print(fit)} displays the usual Stan summary,
#'         and \code{plot(fit)} calls \code{rstan::stan_plot()} on the
#'         underlying \code{stanfit}.
#'   \item In adaptive mode, \code{print(fit)} and \code{plot(fit)} summarize
#'         the stages that were fitted. \code{coef(fit)} returns their named
#'         posterior means, with each shared parameter appearing once.
#' }
#'
#' If finer control over the Stan outputs is desired, the underlying
#' \code{stanfit} objects are accessible and can be passed directly to
#' \pkg{rstan} diagnostic functions such as \code{traceplot()} and
#' \code{pairs()}.
#'
#' @section Model dimensions:
#' The state dimension \eqn{d}, Brownian noise dimension \eqn{r}, and number
#' of scalar model parameters may differ. The diffusion coefficient must be
#' a \eqn{d \times r} matrix, with \eqn{r} taken from the \pkg{yuima} model.
#' Both joint and adaptive estimation use the covariance
#' \eqn{G G^\top \Delta t}. As in the ordinary nondegenerate diffusion
#' likelihood used by \code{yuima::qmle()}, \eqn{G G^\top} must be positive
#' definite at the observed states and parameter values being evaluated.
#' In particular, \eqn{r < d} is not supported. Degenerate diffusions require
#' a different likelihood. Each unknown coefficient is specified by its own
#' scalar name, such as \code{theta11} or \code{sigma2}.
#' Coefficient expressions must be compatible with Stan syntax after state
#' variable substitution. Arbitrary R functions, explicit dependence on the
#' time variable, and indexed vector or matrix parameters are not supported
#' by the current code generator.
#'
#' @section Parameter bounds:
#' Supply \code{bounds} as a named list, for example
#' \code{list(sigma = c(0, Inf), rho = c(-1, 1))}. Each entry is interpreted
#' as \eqn{(\mathrm{lower}, \mathrm{upper})}. Use \code{-Inf} for an
#' unbounded lower limit and \code{Inf} for an unbounded upper limit.
#' Bounds are translated into Stan type constraints, e.g.
#' \code{real<lower=0>} or \code{real<lower=0, upper=1>}.
#'
#' @section Priors:
#' You may pass \code{priors} as a named list mapping parameter names to
#' Stan distribution strings (without the trailing semicolon), e.g.
#' \code{list(sigma = "student_t(3, 0, 0.5)", rho = "uniform(-1, 1)")}.
#' Any parameter not listed in \code{priors}, or whose entry is \code{NULL},
#' receives \code{default_prior}. Use \code{FALSE} to suppress a prior for
#' an individual parameter. Setting \code{default_prior = NULL} omits default
#' priors; explicitly supplied priors still apply. For likelihood-only
#' inference, also leave \code{priors} empty.
#'
#' @name bayes
#' @aliases bayes,yuima-method
#' @docType methods
#'
#' @param object A \code{yuima} object containing the model and data.
#' @param chains Number of MCMC chains (forwarded to Stan). Default \code{4}.
#' @param iter   Number of iterations \emph{per chain}. Default \code{2000}.
#' @param bounds Named list like \code{list(sigma = c(0, Inf), rho = c(-1, 1))}
#'               giving \eqn{(\mathrm{lower},\,\mathrm{upper})} for any subset
#'               of parameters. Use \code{-Inf} and \code{Inf} for unbounded
#'               lower and upper limits, respectively.
#' @param priors Named list mapping parameter names to a Stan distribution
#'               string (no semicolon). Use \code{FALSE} for a specific
#'               parameter to suppress its prior even if \code{default_prior}
#'               is set. A \code{NULL} entry uses the default prior.
#' @param default_prior Single distribution string applied to all parameters not
#'               listed in \code{priors}. Default \code{"normal(0, 5)"}.
#'               Set \code{NULL} to apply no default prior.
#' @param adaptive Logical; if \code{TRUE}, perform two–stage
#'               adaptive Bayesian estimation: first estimate diffusion
#'               parameters only (Stage 1), then plug in their point estimates
#'               and estimate any remaining drift parameters (Stage 2).
#'               If none remain, Stage 2 is skipped. Default \code{FALSE}
#'               for joint estimation.
#' @param diffusion_pars Character vector of parameter names to be treated as
#'               diffusion parameters when \code{adaptive = TRUE}.
#'               Must include every parameter occurring in the diffusion
#'               and no drift-only parameters. Ordering and duplicates are
#'               allowed; each parameter is estimated once. If omitted,
#'               the diffusion parameters are inferred from the \code{yuima}
#'               model (\code{object@model@parameter@diffusion}) whenever
#'               possible. Ignored when \code{adaptive = FALSE}.
#' @param ...    Further arguments passed to \code{\link[rstan]{sampling}}.
#'
#' @return
#' An S4 object of class \code{"bayes.yuima"} with slots:
#' \itemize{
#'   \item \code{fit}:
#'     \itemize{
#'       \item In joint mode (\code{adaptive = FALSE}): the fitted
#'             Stan object returned by \code{rstan::sampling()} (a
#'             \code{stanfit}).
#'       \item In adaptive mode (\code{adaptive = TRUE}): a list
#'             with elements \code{stage1}, \code{stage2}, \code{plugin},
#'             and \code{split}. The first two contain the respective
#'             \code{stanfit} objects, \code{plugin} stores the named
#'             Stage 1 posterior means, and \code{split} records the two
#'             parameter groups. With no remaining drift parameters,
#'             \code{stage2} is \code{NULL} and \code{split$drift} is
#'             \code{character(0)}.
#'     }
#'   \item \code{call}: the original function call.
#'   \item \code{yuima}: the input \code{yuima} object.
#' }
#'
#' @seealso
#' \pkg{yuima};
#' \code{\link[yuima:setModel]{setModel}},
#' \code{\link[yuima:setYuima]{setYuima}},
#' \code{\link[yuima:simulate]{simulate}};
#' \code{\link[zoo:index]{index}};
#' \code{\link[rstan]{sampling}}, \code{\link[rstan]{stan_model}}
#'
#' @examples
#' \donttest{
#' if (requireNamespace("yuima", quietly = TRUE) &&
#'     requireNamespace("rstan",  quietly = TRUE)) {
#'   library(yuima)
#'
#'   ## 1D Ornstein–Uhlenbeck model
#'   mod <- setModel(
#'     drift          = "theta * (mu - x)",
#'     diffusion      = "sigma",
#'     time.variable  = "t",
#'     state.variable = "x",
#'     solve.variable = "x"
#'   )
#'
#'   set.seed(1)
#'   samp <- setSampling(Initial = 0, n = 200, delta = 0.01)
#'   yuima  <- setYuima(model = mod, sampling = samp)
#'   sim  <- simulate(yuima, xinit = 0,
#'                    true.parameter = list(theta = 1, mu = 0, sigma = 0.3))
#'
#'   ## Joint estimation:
#'   fit_joint <- bayes(
#'     sim,
#'     bounds        = list(sigma = c(0, Inf)),
#'     priors        = list(sigma = "student_t(3, 0, 0.5)"),
#'     default_prior = "student_t(3, 0, 2.5)",
#'     chains        = 2,
#'     iter          = 800,
#'     control       = list(adapt_delta = 0.95)
#'   )
#'
#'   print(fit_joint)
#'   plot(fit_joint)
#'
#'   ## Adaptive diffusion mode (two–stage):
#'   fit_adapt <- bayes(
#'     sim,
#'     bounds             = list(sigma = c(0, Inf)),
#'     priors             = list(sigma = "student_t(3, 0, 0.5)"),
#'     default_prior      = "student_t(3, 0, 2.5)",
#'     adaptive = TRUE,
#'     ## diffusion_pars omitted: inferred from the yuima model
#'     chains             = 2,
#'     iter               = 800,
#'     control            = list(adapt_delta = 0.95)
#'   )
#'
#'   print(fit_adapt)
#'   plot(fit_adapt)
#' }
#' }
#'
#' @import            yuima
#' @importClassesFrom yuima  yuima
#' @importFrom        zoo     index
#' @importFrom        rstan   sampling stan_model
#' @export
NULL


setGeneric("bayes", function(object, ...) standardGeneric("bayes"))

setClass("bayes.yuima",
         slots = c(fit   = "ANY",
                   call  = "language",
                   yuima = "yuima"))

## Internal helper: build Stan prior lines
.bayes_build_prior_lines <- function(param_names, priors, default_prior) {
  out <- character(0)
  for (nm in param_names) {
    pr <- if (length(priors) && !is.null(priors[[nm]])) priors[[nm]] else default_prior
    if (is.null(pr) || identical(pr, FALSE)) next
    if (!is.character(pr) || length(pr) != 1L)
      stop("Each prior must be a length-1 character like \"normal(0, 5)\" or FALSE.")
    out <- c(out, sprintf("  %s ~ %s;", nm, pr))
  }
  out
}

## Internal helper: build Stan parameter lines with bounds
.bayes_make_param_lines <- function(param_names, lower_vec, upper_vec) {
  vapply(seq_along(param_names), function(i) {
    lo <- lower_vec[i]; up <- upper_vec[i]; nm <- param_names[i]
    if (is.na(lo) && is.na(up)) {
      sprintf("  real %s;", nm)
    } else if (is.na(lo)) {
      sprintf("  real<upper=%s> %s;", up, nm)
    } else if (is.na(up)) {
      sprintf("  real<lower=%s> %s;", lo, nm)
    } else {
      sprintf("  real<lower=%s, upper=%s> %s;", lo, up, nm)
    }
  }, character(1))
}

#' @rdname bayes
#' @export
setMethod(
  "bayes", "yuima",
  function(object,
           chains             = 4,
           iter               = 2000,
           bounds             = list(),
           priors             = list(),
           default_prior      = "normal(0, 5)",
           adaptive = FALSE,
           diffusion_pars     = NULL,
           ...) {

    if (!requireNamespace("rstan", quietly = TRUE))
      stop("Package 'rstan' is required but not installed.", call. = FALSE)

    ## 1 ─ data ---------------------------------------------------------------
    Y  <- as.matrix(zoo::coredata(object@data@original.data))
    ts <- zoo::index(object@data@original.data)
    if (anyNA(Y) || anyNA(ts))
      stop("Data or index contains NA.", call. = FALSE)

    N  <- nrow(Y) - 1L
    D  <- ncol(Y)
    noise_dim <- object@model@noise.number
    dt <- as.numeric(diff(ts))

    if (length(dt) != N)
      stop("Length of dt must equal N.", call. = FALSE)
    if (length(noise_dim) != 1L || is.na(noise_dim) || noise_dim < 1L)
      stop("The model must specify a positive noise dimension.", call. = FALSE)

    Y_prev <- Y[-nrow(Y), , drop = FALSE]
    Y_next <- Y[-1,       , drop = FALSE]

    ## 2 ─ helper: expression → string ----------------------------------------
    extract_txt <- function(slot) {
      if (is.list(slot))
        return(unlist(lapply(slot, extract_txt), use.names = FALSE))
      if (inherits(slot, "expression"))
        return(vapply(slot, function(e) paste(deparse(e), collapse = ""), character(1)))
      if (is.call(slot) || is.name(slot))
        return(paste(deparse(slot), collapse = ""))
      stop("Cannot parse slot class ", class(slot)[1])
    }

    ## 3 ─ drift / diffusion raw strings --------------------------------------
    drift_raw <- extract_txt(object@model@drift)
    diff_raw  <- extract_txt(object@model@diffusion)
    if (length(diff_raw) == 1L && D * noise_dim > 1L) {
      inner <- sub("^c\\((.*)\\)$", "\\1", diff_raw)
      diffusion_exprs <- trimws(strsplit(inner, ",")[[1]])
    } else {
      diffusion_exprs <- diff_raw
    }
    if (length(drift_raw) != D)
      stop("Drift length must equal state dimension D.")
    if (length(diffusion_exprs) != D * noise_dim)
      stop("Diffusion entry count must equal state dimension times noise dimension.")
    if (noise_dim < D)
      stop("The diffusion covariance G %*% t(G) must be positive definite: ",
           "noise dimension is smaller than state dimension.", call. = FALSE)

    ## 4 ─ parameter names -----------------------------------------------------
    state_vars  <- object@model@state.variable
    time_var    <- object@model@time.variable
    parameters_in <- function(exprs) {
      syms <- lapply(exprs, function(txt) all.vars(parse(text = txt)))
      setdiff(unlist(syms, use.names = FALSE), c(state_vars, time_var))
    }
    diff_symbols <- parameters_in(diffusion_exprs)
    param_names <- union(parameters_in(drift_raw), diff_symbols)

    ## 4a ─ bounds; NA means “no bound” ---------------------------------------
    lower_vec <- rep(NA_character_, length(param_names))
    upper_vec <- rep(NA_character_, length(param_names))

    if (length(bounds)) {
      bad <- setdiff(names(bounds), param_names)
      if (length(bad))
        stop("bounds names not parameters: ", paste(bad, collapse = ", "))
      for (nm in names(bounds)) {
        idx <- match(nm, param_names)
        lo  <- bounds[[nm]][1]; up <- bounds[[nm]][2]
        if (!is.null(lo) && is.finite(lo)) lower_vec[idx] <- as.character(lo)
        if (!is.null(up) && is.finite(up)) upper_vec[idx] <- as.character(up)
      }
    }

    ## 4b ─ collision-proof work names ----------------------------------------
    reserved <- c(param_names, state_vars, time_var, "pi", "e", "N", "D")
    make_safe <- function(base) {
      nm <- base
      while (nm %in% reserved) nm <- paste0(nm, "_tmp")
      reserved <<- c(reserved, nm); nm
    }
    x_work     <- make_safe("x")
    mu_work    <- make_safe("mu_pred")
    G_work     <- make_safe("G")
    Sigma_work <- make_safe("Sigma")

    ## 4c ─ substitute state vars only ----------------------------------------
    subst_state <- function(txt) {
      s <- txt
      for (j in seq_along(state_vars))
        s <- gsub(paste0("\\b", state_vars[j], "\\b"),
                  paste0(x_work, "[", j, "]"), s, perl = TRUE)
      s
    }

    ## 5 ─ priors (check names) -----------------------------------------------
    if (length(priors)) {
      bad <- setdiff(names(priors), param_names)
      if (length(bad))
        stop("priors names not parameters: ", paste(bad, collapse = ", "))
    }

    ## 6 ─ joint mode ---------------------------------------------------------
    if (!adaptive) {
      param_lines <- .bayes_make_param_lines(param_names, lower_vec, upper_vec)
      prior_lines <- .bayes_build_prior_lines(param_names, priors, default_prior)

      lines <- c(
        "// auto-generated by bayes.yuima",
        "data {",
        "  int<lower=1> N;",
        "  int<lower=1> D;",
        "  matrix[N, D] y_prev;",
        "  matrix[N, D] y_next;",
        "  vector[N] dt;",
        "}",
        "parameters {",
        param_lines,
        "}",
        "model {",
        prior_lines,
        "",
        "  for (i in 1:N) {",
        sprintf("    vector[D] %s = y_prev[i]';", x_work),
        sprintf("    vector[D] %s;", mu_work),
        sprintf("    matrix[D, %d] %s;", noise_dim, G_work),
        sprintf("    matrix[D, D] %s;", Sigma_work)
      )

      for (j in seq_len(D)) {
        code <- subst_state(drift_raw[j])
        lines <- c(lines,
          sprintf("    %s[%d] = %s[%d] + (%s) * dt[i];",
                  mu_work, j, x_work, j, code))
      }
      for (j in seq_len(D)) for (k in seq_len(noise_dim)) {
        idx  <- (j - 1) * noise_dim + k
        code <- subst_state(diffusion_exprs[idx])
        lines <- c(lines,
          sprintf("    %s[%d, %d] = %s;", G_work, j, k, code))
      }
      lines <- c(lines,
        sprintf("    %s = %s * %s' * dt[i];", Sigma_work, G_work, G_work),
        sprintf("    y_next[i] ~ multi_normal(%s, %s);", mu_work, Sigma_work),
        "  }",
        "}"
      )
      stan_code <- paste(lines, collapse = "\n")

      sm  <- rstan::stan_model(model_code = stan_code, model_name = "yuima_bayes")
      fit <- rstan::sampling(
        sm,
        data    = list(N = N, D = D,
                       y_prev = Y_prev,
                       y_next = Y_next,
                       dt     = as.vector(dt)),
        chains  = chains,
        iter    = iter,
        refresh = 0,
        ...
      )

      return(new("bayes.yuima",
                 fit   = fit,
                 call  = match.call(),
                 yuima = object))
    }

    ## 7 ─ adaptive diffusion mode --------------------------------------------
    ## If diffusion_pars is not provided, infer it from the yuima model.
    if (is.null(diffusion_pars) || !length(diffusion_pars)) {
      param_obj <- object@model@parameter
      auto_diff <- param_obj@diffusion  # names belonging to diffusion coeff.

      if (!length(auto_diff)) {
        stop("adaptive = TRUE but no diffusion parameters were ",
             "found in object@model@parameter@diffusion. ",
             "Please specify diffusion_pars explicitly.")
      }

      diffusion_pars <- auto_diff
    }

    bad_diff <- setdiff(diffusion_pars, param_names)
    if (length(bad_diff))
      stop("diffusion_pars not found among model parameters: ",
           paste(bad_diff, collapse = ", "))

    theta_diff  <- unique(diffusion_pars)
    theta_drift <- setdiff(param_names, theta_diff)
    missing_diff <- setdiff(diff_symbols, theta_diff)
    if (length(missing_diff))
      stop("diffusion_pars must include the diffusion coefficient parameters: ",
           paste(missing_diff, collapse = ", "), call. = FALSE)
    extra_diff <- setdiff(theta_diff, diff_symbols)
    if (length(extra_diff))
      stop("diffusion_pars must not include drift-only parameters: ",
           paste(extra_diff, collapse = ", "), call. = FALSE)

    ## --- Stage 1: diffusion-only model (ΔX ~ N(0, Σ dt)) --------------------

    dX_work     <- make_safe("dX")
    idx_diff    <- match(theta_diff, param_names)
    lower_diff  <- lower_vec[idx_diff]
    upper_diff  <- upper_vec[idx_diff]
    param_lines1 <- .bayes_make_param_lines(theta_diff, lower_diff, upper_diff)
    prior_lines1 <- .bayes_build_prior_lines(theta_diff, priors, default_prior)

    lines1 <- c(
      "// auto-generated by bayes.yuima (stage1: diffusion)",
      "data {",
      "  int<lower=1> N;",
      "  int<lower=1> D;",
      "  matrix[N, D] y_prev;",
      "  matrix[N, D] y_next;",
      "  vector[N] dt;",
      "}",
      "parameters {",
      param_lines1,
      "}",
      "model {",
      prior_lines1,
      "",
      "  for (i in 1:N) {",
      sprintf("    vector[D] %s = y_prev[i]';", x_work),
      sprintf("    vector[D] %s = (y_next[i] - y_prev[i])';", dX_work),
      sprintf("    matrix[D, %d] %s;", noise_dim, G_work),
      sprintf("    matrix[D, D] %s;", Sigma_work)
    )

    for (j in seq_len(D)) for (k in seq_len(noise_dim)) {
      idx  <- (j - 1) * noise_dim + k
      code <- subst_state(diffusion_exprs[idx])
      lines1 <- c(lines1,
        sprintf("    %s[%d, %d] = %s;", G_work, j, k, code))
    }

    lines1 <- c(lines1,
      sprintf("    %s = %s * %s' * dt[i];", Sigma_work, G_work, G_work),
      sprintf("    %s ~ multi_normal(rep_vector(0, D), %s);", dX_work, Sigma_work),
      "  }",
      "}"
    )

    stan_code1 <- paste(lines1, collapse = "\n")

    sm1  <- rstan::stan_model(model_code = stan_code1,
                              model_name = "yuima_bayes_stage1")
    fit1 <- rstan::sampling(
      sm1,
      data    = list(N = N, D = D,
                     y_prev = Y_prev,
                     y_next = Y_next,
                     dt     = as.vector(dt)),
      chains  = chains,
      iter    = iter,
      refresh = 0,
      ...
    )

    summ1 <- rstan::summary(fit1, pars = theta_diff)$summary
    theta_diff_hat <- stats::setNames(summ1[theta_diff, "mean"], theta_diff)
    result <- new("bayes.yuima",
                  fit = list(stage1 = fit1, stage2 = NULL, plugin = theta_diff_hat,
                             split = list(diffusion = theta_diff, drift = theta_drift)),
                  call = match.call(), yuima = object)
    # Shared parameters belong to Stage 1. With no drift-only parameters,
    # there is no conditional posterior left to sample.
    if (!length(theta_drift))
      return(result)

    ## --- Stage 2: drift only, diffusion plugged in as data ------------------

    idx_drift   <- match(theta_drift, param_names)
    lower_drift <- lower_vec[idx_drift]
    upper_drift <- upper_vec[idx_drift]
    param_lines2 <- .bayes_make_param_lines(theta_drift, lower_drift, upper_drift)
    prior_lines2 <- .bayes_build_prior_lines(theta_drift, priors, default_prior)

    diff_data_lines <- vapply(theta_diff, function(nm) {
      sprintf("  real %s;", nm)
    }, character(1))

    data_block2 <- c(
      "data {",
      "  int<lower=1> N;",
      "  int<lower=1> D;",
      "  matrix[N, D] y_prev;",
      "  matrix[N, D] y_next;",
      "  vector[N] dt;",
      diff_data_lines,
      "}"
    )

    lines2 <- c(
      "// auto-generated by bayes.yuima (stage2: drift given diffusion)",
      data_block2,
      "parameters {",
      param_lines2,
      "}",
      "model {",
      prior_lines2,
      "",
      "  for (i in 1:N) {",
      sprintf("    vector[D] %s = y_prev[i]';", x_work),
      sprintf("    vector[D] %s;", mu_work),
      sprintf("    matrix[D, %d] %s;", noise_dim, G_work),
      sprintf("    matrix[D, D] %s;", Sigma_work)
    )

    for (j in seq_len(D)) {
      code <- subst_state(drift_raw[j])
      lines2 <- c(lines2,
        sprintf("    %s[%d] = %s[%d] + (%s) * dt[i];",
                mu_work, j, x_work, j, code))
    }
    for (j in seq_len(D)) for (k in seq_len(noise_dim)) {
      idx  <- (j - 1) * noise_dim + k
      code <- subst_state(diffusion_exprs[idx])
      lines2 <- c(lines2,
        sprintf("    %s[%d, %d] = %s;", G_work, j, k, code))
    }
    lines2 <- c(lines2,
      sprintf("    %s = %s * %s' * dt[i];", Sigma_work, G_work, G_work),
      sprintf("    y_next[i] ~ multi_normal(%s, %s);", mu_work, Sigma_work),
      "  }",
      "}"
    )

    stan_code2 <- paste(lines2, collapse = "\n")

    sm2  <- rstan::stan_model(model_code = stan_code2,
                              model_name = "yuima_bayes_stage2")

    stan_data2 <- list(
      N      = N,
      D      = D,
      y_prev = Y_prev,
      y_next = Y_next,
      dt     = as.vector(dt)
    )
    for (nm in theta_diff)
      stan_data2[[nm]] <- theta_diff_hat[[nm]]

    result@fit$stage2 <- rstan::sampling(
      sm2,
      data    = stan_data2,
      chains  = chains,
      iter    = iter,
      refresh = 0,
      ...
    )

    result
  }
)

## ----------------------------------------------------------------------
## Printing / plotting for joint and adaptive modes
## ----------------------------------------------------------------------

## Helper: detect whether a bayes.yuima object is adaptive
.is_adaptive_bayes_yuima <- function(object) {
  f <- object@fit
  is.list(f) && !is.null(f$stage1) && "stage2" %in% names(f) &&
    !is.null(f$split$diffusion) && !is.null(f$split$drift)
}

#' @rdname bayes
#' @importFrom methods show
#' @export
setMethod("show", "bayes.yuima", function(object) {
  f <- object@fit

  if (!.is_adaptive_bayes_yuima(object)) {
    ## Joint mode: print the underlying Stan fit.
    print(f)
    return(invisible(object))
  }

  ## adaptive mode
  cat("Adaptive Bayesian estimation for yuima object\n")
  cat("  diffusion parameters:",
      paste(f$split$diffusion, collapse = ", "), "\n")
  cat("  drift parameters    :",
      if (length(f$split$drift)) paste(f$split$drift, collapse = ", ") else "(none)",
      "\n\n")

  cat("Stage 1 (diffusion) summary:\n")
  s1 <- rstan::summary(f$stage1, pars = f$split$diffusion)$summary
  print(s1)
  if (is.null(f$stage2)) {
    cat("\nStage 2 skipped (no drift-only parameters).\n")
    return(invisible(object))
  }

  cat("\nStage 2 (drift given diffusion) summary:\n")
  s2 <- rstan::summary(f$stage2, pars = f$split$drift)$summary
  print(s2)

  invisible(object)
})

#' Plot posterior summaries for a bayes.yuima fit
#'
#' This S3 method enables \code{plot(fit)} for \code{"bayes.yuima"} objects.
#'
#' \itemize{
#'   \item In joint mode (\code{adaptive = FALSE}), it calls
#'         \code{rstan::stan_plot()} on the underlying \code{stanfit}.
#'   \item In adaptive mode (\code{adaptive = TRUE}), \code{plot(fit)} plots
#'         the diffusion parameters and, if Stage 2 was fitted, the remaining
#'         drift parameters. When both stages are present, the plots appear
#'         side by side if \pkg{gridExtra} is available.
#' }
#'
#' For more specialised diagnostics, the underlying Stan outputs
#' (\code{fit@fit} in joint mode, or \code{fit@fit$stage1} /
#' \code{fit@fit$stage2} in adaptive mode) can be used directly with
#' \pkg{rstan} functions such as \code{traceplot()} and \code{pairs()}.
#'
#' @param x A \code{bayes.yuima} object.
#' @param ... Further arguments passed to \code{rstan::stan_plot}.
#' @importFrom gridExtra grid.arrange
#' @method plot bayes.yuima
#' @export
plot.bayes.yuima <- function(x, ...) {
  if (!inherits(x, "bayes.yuima")) {
    stop("plot.bayes.yuima() expects an object of class 'bayes.yuima'.",
         call. = FALSE)
  }

  ## Joint mode: just plot the underlying stanfit
  if (!.is_adaptive_bayes_yuima(x)) {
    sf <- x@fit
    p  <- rstan::stan_plot(sf, ...)
    print(p)
    return(invisible(x))
  }

  ## Adaptive mode: diffusion + drift
  f      <- x@fit
  diff_n <- f$split$diffusion
  drift_n<- f$split$drift

  p1 <- rstan::stan_plot(f$stage1, pars = diff_n, ...)
  if (is.null(f$stage2)) {
    print(p1)
    return(invisible(x))
  }
  p2 <- rstan::stan_plot(f$stage2, pars = drift_n, ...)

  if (requireNamespace("gridExtra", quietly = TRUE)) {
    gridExtra::grid.arrange(p1, p2, ncol = 2)
  } else {
    cat("Posterior for diffusion parameters (Stage 1):\n")
    print(p1)
    cat("\nPosterior for drift parameters (Stage 2, given diffusion plug-in):\n")
    print(p2)
  }

  invisible(x)
}

#' @rdname bayes
#' @export
#' @method coef bayes.yuima
coef.bayes.yuima <- function(object, ...) {
  f <- object@fit

  mean_from_stanfit <- function(sf, pars = NULL) {
    draws <- rstan::extract(sf, permuted = TRUE, inc_warmup = FALSE)
    nm <- setdiff(names(draws), "lp__")
    if (!is.null(pars)) nm <- intersect(nm, pars)
    if (length(nm) == 0L) stop("No parameters selected in stanfit (nm is empty).")
    stats::setNames(vapply(nm, function(p) mean(draws[[p]]), numeric(1)), nm)
  }

  ## joint
  if (!.is_adaptive_bayes_yuima(object)) {
    return(mean_from_stanfit(f))
  }

  ## adaptive
  theta_diff  <- f$split$diffusion
  theta_drift <- f$split$drift
  diffusion_mean <- mean_from_stanfit(f$stage1, theta_diff)
  if (is.null(f$stage2)) return(diffusion_mean)
  c(diffusion_mean, mean_from_stanfit(f$stage2, theta_drift))
}
