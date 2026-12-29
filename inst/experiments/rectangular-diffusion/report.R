# Render portable figures and an English report from saved experiment tables.

write_experiment_report <- function(out) {
  read <- function(name) read.csv(file.path(out, paste0(name, ".csv")), check.names = FALSE)
  s <- read("summary"); d <- read("diagnostics"); q <- read("qmle")
  checks <- read("checks"); cases <- read("cases"); timing <- read("timing")
  cfg <- jsonlite::read_json(file.path(out, "config.json"), simplifyVector = TRUE)
  s$method <- ifelse(s$stage == "joint", "Bayes joint", "Bayes adaptive")
  q$method_label <- ifelse(q$method == "qmle_joint", "QMLE joint", "QMLE adaptive")
  plots <- character()
  for (id in cases$case) {
    si <- s[s$case == id, ]; qi <- q[q$case == id, ]
    qi$variable <- qi$parameter
    truth <- unique(si[c("variable", "truth")])
    si$method <- factor(si$method, levels=c("Bayes joint", "Bayes adaptive", "QMLE joint", "QMLE adaptive"))
    qi$method_label <- factor(qi$method_label, levels=levels(si$method))
    p <- ggplot2::ggplot(si, ggplot2::aes(x=mean, y=method, colour=method)) +
      ggplot2::geom_vline(data=truth, ggplot2::aes(xintercept=truth),
                          linetype="dashed", colour="#333333") +
      ggplot2::geom_segment(ggplot2::aes(x=q025, xend=q975, yend=method), linewidth=0.9) +
      ggplot2::geom_point(size=2.5) +
      ggplot2::geom_point(data=qi, ggplot2::aes(x=estimate, y=method_label, colour=method_label),
                          inherit.aes=FALSE, shape=18, size=2.8) +
      ggplot2::facet_wrap(~variable, scales="free_x", ncol=2) +
      ggplot2::scale_y_discrete(limits=rev(levels(si$method))) +
      ggplot2::scale_colour_manual(values=c("Bayes joint"="#0072B2", "Bayes adaptive"="#D55E00",
                                           "QMLE joint"="#009E73", "QMLE adaptive"="#CC79A7")) +
      ggplot2::labs(title=cases$title[cases$case==id],
                    subtitle="Points: posterior means or QMLE estimates; bars: 95% credible intervals; dashed line: truth",
                    x="Parameter value", y=NULL) +
      ggplot2::theme_minimal(base_size=11) +
      ggplot2::theme(legend.position="none", panel.grid.minor=ggplot2::element_blank())
    height <- max(4, 2.4*ceiling(nrow(truth)/2))
    ggplot2::ggsave(file.path(out, id, "estimates.png"), p, width=11, height=height, dpi=160)
    ggplot2::ggsave(file.path(out, id, "estimates.pdf"), p, width=11, height=height)
    plots <- c(plots, paste0("![", id, " estimates](", id, "/estimates.png)"))
  }

  markdown_table <- function(x, digits=4L) {
    x[] <- lapply(x, function(v) {
      if (is.numeric(v)) format(signif(v,digits), trim=TRUE, scientific=FALSE) else as.character(v)
    })
    c(paste0("| ",paste(names(x),collapse=" | ")," |"),
      paste0("| ",paste(rep("---",ncol(x)),collapse=" | ")," |"),
      apply(x,1,function(row) paste0("| ",paste(row,collapse=" | ")," |")))
  }
  benchmark_section <- character()
  if (file.exists(file.path(out, "scalar-ou-benchmark.csv"))) {
    benchmark <- read.csv(file.path(out, "scalar-ou-benchmark.csv"))
    replications <- read.csv(file.path(out, "scalar-ou-replications.csv"))
    histogram_data <- rbind(data.frame(parameter="theta1", value=replications$theta),
                            data.frame(parameter="sigma1", value=replications$sigma))
    lines <- rbind(data.frame(parameter=benchmark$parameter, value=benchmark$truth, reference="Truth"),
                   data.frame(parameter=benchmark$parameter, value=benchmark$original_estimate, reference="Original-path QMLE"))
    p <- ggplot2::ggplot(histogram_data, ggplot2::aes(value)) +
      ggplot2::geom_histogram(bins=50, fill="#8DB3C6", colour="white", linewidth=0.15) +
      ggplot2::geom_vline(data=lines, ggplot2::aes(xintercept=value, colour=reference), linewidth=0.8) +
      ggplot2::facet_wrap(~parameter, scales="free", ncol=2) +
      ggplot2::scale_colour_manual(values=c("Truth"="#0072B2", "Original-path QMLE"="#D55E00")) +
      ggplot2::labs(title="Independent scalar OU replication benchmark", x="Closed-form Euler MLE",
                    y="Datasets", colour=NULL) + ggplot2::theme_minimal(base_size=11) +
      ggplot2::theme(legend.position="bottom")
    ggplot2::ggsave(file.path(out, "scalar-ou-benchmark.png"), p, width=10, height=4.5, dpi=160)
    benchmark_section <- c("## Additional scalar OU replication benchmark", "",
      "The scalar drift interval excluded the true value. The original path is retained. Its QMLE also agrees with the closed-form Euler AR(1) maximum-likelihood estimate, so the discrepancy is not specific to the Bayesian implementation.", "",
      paste0("A separate benchmark generates ", format(benchmark$replicates[1], big.mark=","), " datasets with the same initial condition, time grid, and true scalar model using the equivalent AR(1) recursion and aggregated Gaussian noise. It evaluates closed-form, unconstrained Euler MLEs; it does not run Bayesian inference on these additional datasets. The reported tail frequency is descriptive, not an estimate of Bayesian interval coverage."), "",
      markdown_table(benchmark[,c("parameter","truth","original_estimate","mean","bias","rmse","q025","q975","fraction_at_least_original","replicates")]), "",
      "![Scalar OU replication benchmark](scalar-ou-benchmark.png)", "")
  }
  stats <- aggregate(cbind(truth_in_interval=as.numeric(s$truth_in_interval)), s[c("case","method")], sum)
  names(stats)[3] <- "intervals_containing_truth"
  total <- aggregate(variable~case+method, s, length); names(total)[3] <- "parameters"
  stats <- merge(stats,total,by=c("case","method"))
  estimates <- s[,c("case","variable","method","truth","mean","q025","q975","mcse_mean","rhat","ess_bulk","ess_tail")]
  names(estimates)[2] <- "parameter"
  write.csv(estimates,file.path(out,"estimates.csv"),row.names=FALSE)
  q_join <- q[,c("case","parameter","method_label","estimate")]
  bayes_join <- s[,c("case","variable","method","mean")]
  names(bayes_join)[2] <- "parameter"
  names(bayes_join)[4] <- "estimate"
  names(q_join)[3] <- "method"
  comparison <- rbind(bayes_join,q_join)
  write.csv(comparison,file.path(out,"point-estimates.csv"),row.names=FALSE)

  report <- c(
    "# Rectangular diffusion experiment",
    "",
    "This reproducible experiment compares Bayesian joint estimation, adaptive two-stage estimation, and the corresponding yuima QMLE estimates on independently generated Euler data.",
    "",
    "## Design",
    "",
    markdown_table(cases[,c("case","d","r","parameters","intervals","dt","horizon","data_seed")]),
    "",
    paste0("Each Stan fit uses ",cfg$chains," chains, ",cfg$iter," iterations per chain, and ",
           cfg$warmup," warmup iterations per chain. There are ",
           cfg$chains*(cfg$iter-cfg$warmup)," retained draws per stage. Sampling uses adapt_delta = 0.99 and max_treedepth = 12."),
    "",
    "Data are generated by a separate numeric Euler simulator, not by the inference code. The same observed path is used for all four estimation methods within a case. Each state starts at zero. The conditional Gaussian likelihood is therefore matched to the data-generating scheme; this is not a study of discretization error for exact continuous-time SDE observations.",
    "",
    "Drift coefficients have normal(0, 2) priors, diffusion scales have student_t(4, 0, 1) priors, and the correlation parameter has a normal(0, 0.5) prior. Bounds are (0.02, 5) for drift coefficients, (0.02, 3) for diffusion scales, and (-0.95, 0.95) for correlation. The bounds and priors are fixed before sampling; the QMLE uses the same bounds and fixed starting values that do not use the true parameter values.",
    "",
    "Adaptive stage 1 uses centred increments, omitting drift. Stage 2 conditions on stage-1 posterior means. Its intervals do not propagate diffusion-parameter uncertainty. These stages need not give the same estimates as joint estimation.",
    "",
    "## Sampling diagnostics",
    "",
    paste0("Stages meeting all recorded criteria: ",sum(d$pass)," / ",nrow(d),"."),
    "",
    "The chosen criteria are rank-normalized R-hat < 1.01, bulk and tail ESS > 400, zero divergences, zero maximum-depth hits, and E-BFMI > 0.3 in every chain. These criteria and their limitations are described in the [Stan diagnostic guide](https://mc-stan.org/learn-stan/diagnostics-warnings.html). R-hat is computed with the [posterior package](https://mc-stan.org/posterior/reference/rhat.html). Passing them is evidence of adequate exploration in these runs, not proof for all models.",
    "",
    markdown_table(d[,c("case","stage","max_rhat","min_bulk_ess","min_tail_ess","divergences","max_depth_hits","min_ebfmi","pass")]),
    "",
    "## Likelihood verification",
    "",
    paste0("Checks passing: ",sum(checks$pass)," / ",nrow(checks),". Maximum absolute Stan-versus-QMLE difference error: ",
           format(max(checks$stan_qmle_error),scientific=TRUE,digits=4),
           "; maximum QMLE-versus-independent Gaussian log-likelihood error: ",
           format(max(checks$qmle_reference_error),scientific=TRUE,digits=4),"."),
    "",
    "The checks compare two parameter points. Stan prior contributions are subtracted and transformation Jacobians are disabled. Parameter-independent constants cancel in the Stan comparison. QMLE log likelihoods are also compared directly with a separate Cholesky-based Gaussian calculation. Both error thresholds are 1e-6.",
    "",
    markdown_table(checks[,c("case","stage","stan_qmle_error","qmle_reference_error","pass")]),
    "",
    "## Parameter recovery",
    "",
    "The figures compare posterior means and 95% equal-tail credible intervals with the true values and QMLE point estimates. Posterior means can differ from QMLE because of priors, finite samples, and the distinction between a mean and an optimum.",
    "",
    markdown_table(stats),
    "",
    "There is one simulated dataset per case. The counts above are descriptive checks, not estimates of frequentist coverage. Bias, RMSE, and coverage rates require repeated datasets. A true value outside one interval is not, by itself, evidence of an implementation error.",
    "",
    unlist(lapply(plots,function(x)c(x,""))),
    benchmark_section,
    "## Reproducibility and files",
    "",
    "- config.json: dimensions, sampling settings, seeds, package versions, and a source checksum.",
    "- cases.csv, estimates.csv, qmle.csv, diagnostics.csv, checks.csv: numerical results.",
    "- timing.csv: wall-clock time, including Stan compilation for Bayesian calls; these are not algorithm-only speed benchmarks.",
    "- Each case directory: input data, truth, coefficient expressions, posterior draws, generated Stan programs, chain diagnostics, trace plots, and estimate plots.",
    "- warnings.csv and progress.log: warnings and execution milestones.",
    "- source-bayes.R: the inference source used in the run.",
    "",
    "The source experiment script accepts command-line settings for the seed, data length, time step, chains, iterations, warmup, and output directory. Use a new output directory for each run.",
    "",
    "## Wall-clock measurements",
    "",
    markdown_table(timing)
  )
  writeLines(report,file.path(out,"REPORT.md"))
}

