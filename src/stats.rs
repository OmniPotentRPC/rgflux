//! Batch means, effective sample size (`n_eff`), and stationarity diagnostics.
//!
//! Correlated molecular-dynamics and Markov-chain observables underestimate
//! uncertainty when treated as independent draws. This module provides
//! non-overlapping batch means, Geyer's initial-monotone-sequence effective
//! sample size, and Geweke's two-window stationarity check.
//!
//! The functions take one series. [`crate::pafi`] propagates the errors of its
//! planes to the free-energy profile, the barrier and the rate, with the
//! weights of its quadrature.
//!
//! ## Example
//!
//! ```rust
//! use rgflux::stats::{StatsConfig, batch_means, check_stationarity, effective_sample_size};
//!
//! let samples: Vec<f64> = (0..128)
//!     .map(|k| if k % 2 == 0 { 1.0 } else { -1.0 })
//!     .collect();
//! let est = batch_means(&samples, &StatsConfig::default())?;
//! assert_eq!(est.mean, 0.0);
//! let n_eff = effective_sample_size(&samples)?;
//! assert!(n_eff >= 1.0);
//! let stat = check_stationarity(&samples, &StatsConfig::default())?;
//! assert!(stat.is_stationary);
//! # Ok::<(), rgflux::FluxError>(())
//! ```
//!
//! ## References
//!
//! - Goswami, R. (2025). *Bayesian hierarchical models for quantitative
//!   estimates for performance metrics applied to saddle search algorithms*.
//!   AIP Advances, 15, 085210. <https://doi.org/10.1063/5.0283639>
//! - Flyvbjerg, H., and Petersen, H. G. (1989). *Error estimates on averages
//!   of correlated data*. The Journal of Chemical Physics, 91, 461–466.
//!   <https://doi.org/10.1063/1.457480>
//! - Geyer, C. J. (1992). *Practical Markov Chain Monte Carlo*. Statistical
//!   Science, 7, 473–483. <https://doi.org/10.1214/ss/1177011137>
//! - Geweke, J. (1992). *Evaluating the Accuracy of Sampling-Based Approaches
//!   to the Calculation of Posterior Moments*. In *Bayesian Statistics 4*,
//!   Oxford University Press, 169–193.
//!   <https://doi.org/10.1093/oso/9780198522669.003.0010>
//! - Flegal, J. M., Haran, M., and Jones, G. L. (2008). *Markov Chain Monte
//!   Carlo: Can We Trust the Third Significant Figure?* Statistical Science,
//!   23, 250–260. <https://doi.org/10.1214/08-STS257>
//! - Chodera, J. D. (2016). *A Simple Method for Automated Equilibration
//!   Detection in Molecular Simulations*. Journal of Chemical Theory and
//!   Computation, 12, 1799–1805. <https://doi.org/10.1021/acs.jctc.5b00784>

use crate::error::FluxError;

/// Relative flatness tolerance for sample spread: `64 * f64::EPSILON` (`2^-46`),
/// bounding accumulated IEEE-754 binary64 rounding in centered deviations.
pub const SERIES_FLAT_TOL: f64 = 64.0 * f64::EPSILON;

/// Relative variance floor: [`SERIES_FLAT_TOL`] squared (`2^-92`), below which
/// sample second moments represent floating-point rounding noise.
pub const VARIANCE_REL_FLOOR: f64 = SERIES_FLAT_TOL * SERIES_FLAT_TOL;

/// Default target floor on batch count when automatic batch sizing is active.
pub const DEFAULT_MIN_BATCHES: usize = 16;

/// Default leading fraction of the window in Geweke's stationarity test.
pub const DEFAULT_FIRST_FRACTION: f64 = 0.25;

/// Default trailing fraction of the window in Geweke's stationarity test.
pub const DEFAULT_LAST_FRACTION: f64 = 0.50;

/// Default maximum `|z|` score before rejecting stationarity.
pub const DEFAULT_MAX_Z_SCORE: f64 = 3.0;

/// Minimum window length required to split two non-overlapping sub-windows
/// with at least two observations per sub-window.
pub const MIN_STATIONARITY_SAMPLES: usize = 4;

/// Configuration for batch-means standard errors and stationarity checks.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct StatsConfig {
    /// Target minimum number of non-overlapping batches when `n` is large enough (`>= 2`).
    ///
    /// Default: [`DEFAULT_MIN_BATCHES`] (`16`).
    pub min_batches: usize,
    /// Explicit batch width (`>= 1`), or `None` for automatic `max(ceil(2 * tau_int), floor(sqrt(n)))`.
    ///
    /// Default: `None`.
    pub batch_size: Option<usize>,
    /// Leading window fraction `(0, 1)` compared in Geweke's stationarity test.
    ///
    /// Default: [`DEFAULT_FIRST_FRACTION`] (`0.25`).
    pub stationarity_first_fraction: f64,
    /// Trailing window fraction `(0, 1)` compared in Geweke's stationarity test.
    ///
    /// Default: [`DEFAULT_LAST_FRACTION`] (`0.50`).
    pub stationarity_last_fraction: f64,
    /// Maximum allowed `|z|` score in [`check_stationarity`].
    ///
    /// Default: [`DEFAULT_MAX_Z_SCORE`] (`3.0`).
    pub max_z_score: f64,
    /// Refuse to report a standard error when the series is too short to
    /// resolve its correlation time (unclosed Geyer IPS, insufficient
    /// independent correlation blocks, or non-plateaued Flyvbjerg-Petersen
    /// blocking curve).
    ///
    /// Default: `true`.
    pub require_resolved_correlation: bool,
    /// Explicit minimum effective sample count `n_eff = n / (2 * tau_int)`
    /// required when [`Self::require_resolved_correlation`] is enabled, or
    /// `None` to use `min(min_batches, 4).max(2)`.
    ///
    /// Default: `None`.
    pub min_effective_samples: Option<f64>,
}

impl Default for StatsConfig {
    fn default() -> Self {
        Self {
            min_batches: DEFAULT_MIN_BATCHES,
            batch_size: None,
            stationarity_first_fraction: DEFAULT_FIRST_FRACTION,
            stationarity_last_fraction: DEFAULT_LAST_FRACTION,
            max_z_score: DEFAULT_MAX_Z_SCORE,
            require_resolved_correlation: true,
            min_effective_samples: None,
        }
    }
}

with_setters!(StatsConfig {
    with_min_batches => min_batches: val usize,
    with_batch_size => batch_size: opt usize,
    with_stationarity_first_fraction => stationarity_first_fraction: val f64,
    with_stationarity_last_fraction => stationarity_last_fraction: val f64,
    with_max_z_score => max_z_score: val f64,
    with_require_resolved_correlation => require_resolved_correlation: val bool,
    with_min_effective_samples => min_effective_samples: opt f64,
});

/// Result of a non-overlapping batch-means uncertainty estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct BatchEstimate {
    /// Full-sample arithmetic mean.
    pub mean: f64,
    /// Block-averaged standard error of [`Self::mean`].
    pub standard_error: f64,
    /// Asymptotic variance constant `sigma_BM^2 = n * SE^2`.
    pub variance: f64,
    /// Number of non-overlapping batches formed.
    pub batch_count: usize,
    /// Observations per batch. The last batch also holds the remainder.
    pub batch_size: usize,
    /// Total observations in the input slice.
    pub n_samples: usize,
    /// Geyer initial-monotone-sequence effective sample size `n_eff`.
    pub n_eff: f64,
    /// Estimated integrated autocorrelation time `tau_int` (`g = 2 * tau_int >= 1`).
    pub tau_int: f64,
}

/// Diagnostic returned by [`check_stationarity`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct StationarityReport {
    /// Whether `z_score <= max_z_score`.
    pub is_stationary: bool,
    /// Absolute Geweke two-window score `|mean_first - mean_second| / hypot(se_first, se_second)`.
    pub z_score: f64,
    /// Configured `max_z_score` threshold.
    pub max_z_score: f64,
    /// Ordinary-least-squares slope per sample index across the window.
    pub drift_slope: f64,
    /// Mean of the leading sub-window.
    pub first_mean: f64,
    /// Mean of the trailing sub-window.
    pub second_mean: f64,
}

/// Diagnostic returned by [`check_correlation_time`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct CorrelationReport {
    /// Whether the series is long enough to resolve its slow autocorrelation mode.
    pub is_resolved: bool,
    /// Estimated integrated autocorrelation time `tau_int` (`g = 2 * tau_int >= 1`).
    pub tau_int: f64,
    /// Estimated effective sample size `n_eff = n_samples / (2 * tau_int)`.
    pub n_eff: f64,
    /// Minimum effective sample count required by the test.
    pub min_effective_samples: f64,
    /// Total observations in the input slice.
    pub n_samples: usize,
    /// Whether Geyer's initial positive sequence closed (`Gamma_m <= 0`) before lag `n / 2`.
    pub ips_closed: bool,
    /// Whether the Flyvbjerg-Petersen blocking standard error reached a plateau.
    pub blocking_plateau_resolved: bool,
    /// Refusal reason when [`Self::is_resolved`] is `false`.
    pub reason: Option<&'static str>,
}

fn stat_error(err: eindir_sample::Error) -> FluxError {
    match err {
        eindir_sample::Error::EmptySeries => FluxError::EmptyInput("stats sample slice is empty"),
        eindir_sample::Error::NonFinite => FluxError::NonFinite("stats sample slice"),
        other => FluxError::from(other),
    }
}

fn screen_samples(samples: &[f64]) -> Result<(), FluxError> {
    if samples.is_empty() {
        return Err(FluxError::EmptyInput("stats sample slice is empty"));
    }
    if samples.iter().any(|value| !value.is_finite()) {
        return Err(FluxError::NonFinite("stats sample slice"));
    }
    Ok(())
}

fn core_config(config: &StatsConfig) -> eindir_sample::diagnostics::StatsConfig {
    eindir_sample::diagnostics::StatsConfig::default()
        .with_min_batches(config.min_batches)
        .with_batch_size(config.batch_size)
        .with_stationarity_first_fraction(config.stationarity_first_fraction)
        .with_stationarity_last_fraction(config.stationarity_last_fraction)
        .with_max_z_score(config.max_z_score)
        .with_require_resolved_correlation(config.require_resolved_correlation)
        .with_min_effective_samples(config.min_effective_samples)
}

fn report_from(report: eindir_sample::diagnostics::CorrelationReport) -> CorrelationReport {
    CorrelationReport {
        is_resolved: report.is_resolved,
        tau_int: report.tau_int,
        n_eff: report.n_eff,
        min_effective_samples: report.min_effective_samples,
        n_samples: report.n_samples,
        ips_closed: report.ips_closed,
        blocking_plateau_resolved: report.blocking_plateau_resolved,
        reason: report.reason,
    }
}

fn estimate_from(estimate: eindir_sample::diagnostics::BatchEstimate) -> BatchEstimate {
    BatchEstimate {
        mean: estimate.mean,
        standard_error: estimate.standard_error,
        variance: estimate.variance,
        batch_count: estimate.batch_count,
        batch_size: estimate.batch_size,
        n_samples: estimate.n_samples,
        n_eff: estimate.n_eff,
        tau_int: estimate.tau_int,
    }
}

fn stationarity_from(report: eindir_sample::diagnostics::StationarityReport) -> StationarityReport {
    StationarityReport {
        is_stationary: report.is_stationary,
        z_score: report.z_score,
        max_z_score: report.max_z_score,
        drift_slope: report.drift_slope,
        first_mean: report.first_mean,
        second_mean: report.second_mean,
    }
}

/// Test whether `samples` spans enough correlation times to report a reliable standard error.
///
/// The numbers are the sampler crate's Geyer and Flyvbjerg-Petersen checks.
pub fn check_correlation_time(
    samples: &[f64],
    config: &StatsConfig,
) -> Result<CorrelationReport, FluxError> {
    screen_samples(samples)?;
    eindir_sample::diagnostics::check_correlation_time(samples, &core_config(config))
        .map(report_from)
        .map_err(stat_error)
}

/// Estimate the effective sample size `n_eff = n / (2 * tau_int)` of a stationary series.
///
/// Uses Geyer's (1992) initial monotone sequence estimator. Constant or
/// anti-correlated series return `samples.len() as f64`.
pub fn effective_sample_size(samples: &[f64]) -> Result<f64, FluxError> {
    screen_samples(samples)?;
    eindir_sample::effective_sample_size(samples).map_err(stat_error)
}

/// Compute the mean, non-overlapping batch-means standard error, and `n_eff` of `samples`.
///
/// Follows Flegal, Haran, and Jones (2008). A series whose values all lie within
/// [`SERIES_FLAT_TOL`] of the first sample is that constant: its mean is the first
/// sample and its standard error is zero.
///
/// When [`StatsConfig::require_resolved_correlation`] is enabled (the default),
/// returns [`FluxError::UnresolvedCorrelation`] if the series is too short to
/// resolve its slow autocorrelation mode instead of understating the error.
pub fn batch_means(samples: &[f64], config: &StatsConfig) -> Result<BatchEstimate, FluxError> {
    screen_samples(samples)?;
    eindir_sample::batch_means(samples, &core_config(config))
        .map(estimate_from)
        .map_err(stat_error)
}

/// Test stationarity of a candidate plateau or equilibrium window via Geweke's two-window score.
///
/// Compares the leading `stationarity_first_fraction` and trailing
/// `stationarity_last_fraction` sub-windows using their batch-means standard
/// errors, alongside the ordinary-least-squares linear drift slope.
pub fn check_stationarity(
    samples: &[f64],
    config: &StatsConfig,
) -> Result<StationarityReport, FluxError> {
    screen_samples(samples)?;
    eindir_sample::diagnostics::check_stationarity(samples, &core_config(config))
        .map(stationarity_from)
        .map_err(stat_error)
}

/// Survival function of a chi-square law with `degrees_of_freedom` degrees.
///
/// This is the regularized incomplete gamma function `Q(a, y)` at
/// `y = statistic / 2` and integer or half-integer `a`.
pub(crate) fn chi_square_survival(statistic: f64, degrees_of_freedom: usize) -> f64 {
    eindir_sample::diagnostics::chi_square_survival(statistic, degrees_of_freedom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn chi_square_tail_matches_tabulated_quantiles() {
        // 95% and 99.9% points of the chi-square distribution.
        for (dof, x, p) in [
            (1, 3.841_458_820_694_124, 0.05),
            (3, 7.814_727_903_251_179, 0.05),
            (10, 18.307_038_053_275_146, 0.05),
            (100, 124.342_113_404_004_07, 0.05),
            (1, 10.827_566_170_662_733, 0.001),
            (5, 20.515_005_652_432_873, 0.001),
        ] {
            let tail = chi_square_survival(x, dof);
            assert!((tail / p - 1.0).abs() < 1.0e-12, "dof {dof}: {tail}");
        }
        // Two degrees of freedom are exponential.
        assert!((chi_square_survival(9.0, 2) / (-4.5_f64).exp() - 1.0).abs() < 1.0e-14);
        assert_eq!(chi_square_survival(0.0, 4), 1.0);
        // Forty-digit values of the incomplete gamma function. In both cases
        // e^-y alone underflows.
        for (dof, x, p) in [
            (4000, 4000.0, 0.497_026_451_555_797_47),
            (9001, 10_000.0, 3.198_970_377_890_525e-13),
        ] {
            let tail = chi_square_survival(x, dof);
            assert!((tail / p - 1.0).abs() < 1.0e-11, "dof {dof}: {tail:e}");
        }
    }

    #[test]
    fn an_infinite_chi_square_is_zero_and_a_nan_is_nan() {
        for dof in [0, 1, 2, 3, 10] {
            assert_eq!(chi_square_survival(f64::INFINITY, dof), 0.0, "dof {dof}");
            let tail = chi_square_survival(f64::NAN, dof);
            assert!(tail.is_nan(), "dof {dof} gave {tail}");
        }
    }

    fn box_muller(rng: &mut StdRng) -> f64 {
        let u1: f64 = 1.0 - rng.random::<f64>();
        let u2: f64 = rng.random::<f64>();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    #[test]
    fn rejects_empty_and_non_finite_inputs() {
        assert_eq!(
            batch_means(&[], &StatsConfig::default()),
            Err(FluxError::EmptyInput("stats sample slice is empty"))
        );
        assert_eq!(
            effective_sample_size(&[1.0, f64::NAN]),
            Err(FluxError::NonFinite("stats sample slice"))
        );
    }

    #[test]
    fn constant_series_has_zero_error_and_is_stationary() {
        let xs = vec![0.75_f64; 64];
        let est = batch_means(&xs, &StatsConfig::default()).expect("valid constant series");
        assert_eq!(est.mean, 0.75);
        assert_eq!(est.standard_error, 0.0);
        assert_eq!(est.n_eff, 64.0);
        let rep = check_stationarity(&xs, &StatsConfig::default()).expect("stationary");
        assert!(rep.is_stationary);
        assert_eq!(rep.z_score, 0.0);
    }

    #[test]
    fn constant_series_is_returned_without_summation_rounding() {
        for (value, count) in [(0.1_f64, 10_usize), (0.4, 7), (0.3, 3), (-0.7, 11)] {
            let xs = vec![value; count];
            let est = batch_means(&xs, &StatsConfig::default()).expect("valid constant series");
            assert_eq!(est.mean, value, "{count} copies of {value}");
            assert_eq!(est.standard_error, 0.0);
            assert_eq!(est.variance, 0.0);
            assert_eq!(est.batch_count, count);
            assert_eq!(est.batch_size, 1);
            assert_eq!(est.n_samples, count);
        }
    }

    #[test]
    fn series_flat_to_rounding_is_its_first_sample() {
        let anchor = 0.4_f64;
        let nudged = anchor + 4.0 * f64::EPSILON;
        let xs = [anchor, nudged, anchor, anchor, nudged, anchor, anchor];
        let est = batch_means(&xs, &StatsConfig::default()).expect("valid flat series");
        assert_eq!(est.mean, anchor);
        assert_eq!(est.standard_error, 0.0);
        assert_eq!(est.n_eff, 7.0);
    }

    #[test]
    fn one_deviating_record_is_in_the_error_wherever_it_sits() {
        // One record x among zeros has the mean x / n. In a block of w records
        // it gives the error (x / n) sqrt((n / w - 1) / (a - 1)). 2000 records
        // make 45 blocks of 44, the last of them with 20 more.
        let n = 2000;
        for (at, w) in [
            (1999, 64.0),
            (1980, 64.0),
            (1936, 64.0),
            (1935, 44.0),
            (0, 44.0),
        ] {
            let mut series = vec![0.0; n];
            series[at] = 1.0;
            let est = batch_means(&series, &StatsConfig::default()).expect("one spike");
            assert_eq!((est.batch_count, est.batch_size), (45, 44));
            let expected = est.mean * ((n as f64 / w - 1.0) / 44.0_f64).sqrt();
            assert!(
                (est.standard_error / expected - 1.0).abs() < 1.0e-12,
                "record {at}: {} instead of {expected}",
                est.standard_error
            );
        }
    }

    #[test]
    fn a_longer_last_block_leaves_the_variance_unbiased() {
        // Blocks of 7, 7 and 13 independent records. Two degrees of freedom
        // give one estimate of the variance a standard deviation of one.
        let mut rng = StdRng::seed_from_u64(11);
        let config = StatsConfig::default()
            .with_batch_size(7)
            .with_require_resolved_correlation(false);
        let replicas = 40_000;
        let mean = (0..replicas)
            .map(|_| {
                let series: Vec<f64> = (0..27).map(|_| box_muller(&mut rng)).collect();
                batch_means(&series, &config)
                    .expect("three blocks")
                    .variance
            })
            .sum::<f64>()
            / f64::from(replicas);
        let bound = 5.0 / f64::from(replicas).sqrt();
        assert!((mean - 1.0).abs() < bound, "{mean} +- {bound}");
    }

    #[test]
    fn ar1_chain_reduces_n_eff_and_detects_linear_drift() {
        let mut rng = StdRng::seed_from_u64(42);
        let rho = 0.8_f64;
        let sigma_eps = (1.0 - rho * rho).sqrt();
        let n = 4_000_usize;
        let mut x = 0.0_f64;
        let mut chain = Vec::with_capacity(n);
        for _ in 0..n {
            x = rho * x + sigma_eps * box_muller(&mut rng);
            chain.push(x);
        }

        let est = batch_means(&chain, &StatsConfig::default()).expect("ar1 batch means");
        // Exact asymptotic variance of AR(1) with marginal variance 1 is (1+rho)/(1-rho) = 9,
        // so n_eff ~ 4000 / 9 = 444.4 and SE ~ 3 / sqrt(4000) = 0.0474.
        assert!(est.n_eff > 200.0 && est.n_eff < 900.0);
        assert!(est.standard_error > 0.03 && est.standard_error < 0.07);

        let stationary = check_stationarity(&chain, &StatsConfig::default()).expect("stationary");
        assert!(stationary.is_stationary);

        let drifting: Vec<f64> = chain
            .iter()
            .enumerate()
            .map(|(k, &v)| v + 0.002 * (k as f64))
            .collect();
        let drifted = check_stationarity(&drifting, &StatsConfig::default()).expect("drift check");
        assert!(!drifted.is_stationary);
        assert!(drifted.z_score > DEFAULT_MAX_Z_SCORE);
        assert!(drifted.drift_slope > 0.0);
    }

    #[test]
    fn slow_mode_series_shorter_than_relaxation_refuses_to_report_error() {
        let mut rng = StdRng::seed_from_u64(7);
        let rho = 0.999_f64;
        let sigma_eps = (1.0 - rho * rho).sqrt();
        let n = 800_usize;
        let mut x = 0.0_f64;
        let mut slow_ar1 = Vec::with_capacity(n);
        for _ in 0..n {
            x = rho * x + sigma_eps * box_muller(&mut rng);
            slow_ar1.push(x);
        }

        let report =
            check_correlation_time(&slow_ar1, &StatsConfig::default()).expect("correlation report");
        assert!(!report.is_resolved);
        assert!(report.reason.is_some());
        let err = batch_means(&slow_ar1, &StatsConfig::default())
            .expect_err("slow AR(1) shorter than relaxation must refuse to report an error");
        assert!(matches!(err, FluxError::UnresolvedCorrelation { .. }));

        // Slow half-period cosine and linear drift also fail the correlation-time gate.
        let half_cos: Vec<f64> = (0..n)
            .map(|k| (std::f64::consts::PI * (k as f64) / (n as f64)).cos())
            .collect();
        assert!(matches!(
            batch_means(&half_cos, &StatsConfig::default()),
            Err(FluxError::UnresolvedCorrelation { .. })
        ));
        let drift: Vec<f64> = (0..n).map(|k| 0.005 * (k as f64)).collect();
        assert!(matches!(
            batch_means(&drift, &StatsConfig::default()),
            Err(FluxError::UnresolvedCorrelation { .. })
        ));

        // Two-timescale series: fast zero-mean noise (which causes Geyer IPS to
        // truncate early) superposed on an unresolved slow relaxation mode.
        let mut ts_rng = StdRng::seed_from_u64(0x77d9_2026);
        let mut two_scale = Vec::with_capacity(4_000);
        let mut slow_state = 0.0_f64;
        for _ in 0..4_000 {
            let fast = box_muller(&mut ts_rng);
            slow_state =
                0.999 * slow_state + (1.0 - 0.999_f64 * 0.999_f64).sqrt() * box_muller(&mut ts_rng);
            two_scale.push(fast + 0.4 * slow_state);
        }
        let ts_report = check_correlation_time(&two_scale, &StatsConfig::default())
            .expect("two-timescale correlation report");
        assert!(!ts_report.is_resolved);
        assert!(!ts_report.blocking_plateau_resolved);
        assert!(matches!(
            batch_means(&two_scale, &StatsConfig::default()),
            Err(FluxError::UnresolvedCorrelation { .. })
        ));

        // Explicit opt-out still allows diagnostic callers to inspect raw block estimates.
        let raw = batch_means(
            &slow_ar1,
            &StatsConfig::default().with_require_resolved_correlation(false),
        )
        .expect("opt-out raw estimate");
        assert!(raw.standard_error.is_finite());

        // Invalid min_effective_samples (< 2) is rejected.
        assert!(matches!(
            batch_means(
                &slow_ar1,
                &StatsConfig::default().with_min_effective_samples(1.5),
            ),
            Err(FluxError::InvalidConfig(_))
        ));
    }

    #[test]
    fn converged_correlated_series_passes_correlation_time_test() {
        let mut rng = StdRng::seed_from_u64(42);
        let rho = 0.8_f64;
        let sigma_eps = (1.0 - rho * rho).sqrt();
        let n = 4_000_usize;
        let mut x = 0.0_f64;
        let mut chain = Vec::with_capacity(n);
        for _ in 0..n {
            x = rho * x + sigma_eps * box_muller(&mut rng);
            chain.push(x);
        }

        let report =
            check_correlation_time(&chain, &StatsConfig::default()).expect("correlation report");
        assert!(report.is_resolved);
        assert!(report.ips_closed);
        assert!(report.blocking_plateau_resolved);
        assert!(report.reason.is_none());
        let est = batch_means(&chain, &StatsConfig::default()).expect("converged series");
        assert!(est.standard_error > 0.03 && est.standard_error < 0.07);
    }
}
