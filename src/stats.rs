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

fn validate_samples(samples: &[f64]) -> Result<(), FluxError> {
    if samples.is_empty() {
        return Err(FluxError::EmptyInput("stats sample slice is empty"));
    }
    for &x in samples {
        if !x.is_finite() {
            return Err(FluxError::NonFinite("stats sample slice"));
        }
    }
    Ok(())
}

fn validate_config(config: &StatsConfig) -> Result<(), FluxError> {
    if config.min_batches < 2 {
        return Err(FluxError::InvalidConfig(
            "StatsConfig::min_batches must be at least 2",
        ));
    }
    if let Some(bs) = config.batch_size
        && bs == 0
    {
        return Err(FluxError::InvalidConfig(
            "StatsConfig::batch_size must be at least 1",
        ));
    }
    if !config.stationarity_first_fraction.is_finite()
        || !config.stationarity_last_fraction.is_finite()
        || config.stationarity_first_fraction <= 0.0
        || config.stationarity_last_fraction <= 0.0
        || config.stationarity_first_fraction + config.stationarity_last_fraction >= 1.0
            && (config.stationarity_first_fraction + config.stationarity_last_fraction - 1.0)
                > SERIES_FLAT_TOL
    {
        return Err(FluxError::InvalidConfig(
            "StatsConfig stationarity fractions must be positive and sum to at most 1",
        ));
    }
    if !config.max_z_score.is_finite() || config.max_z_score <= 0.0 {
        return Err(FluxError::InvalidConfig(
            "StatsConfig::max_z_score must be finite and positive",
        ));
    }
    if let Some(min_eff) = config.min_effective_samples
        && (!min_eff.is_finite() || min_eff < 2.0)
    {
        return Err(FluxError::InvalidConfig(
            "StatsConfig::min_effective_samples must be finite and at least 2",
        ));
    }
    Ok(())
}

fn mean_and_max_dev(samples: &[f64]) -> (f64, f64) {
    let n = samples.len() as f64;
    let mean = samples.iter().copied().sum::<f64>() / n;
    let mut max_dev = 0.0_f64;
    for &x in samples {
        let dev = (x - mean).abs();
        if dev > max_dev {
            max_dev = dev;
        }
    }
    (mean, max_dev)
}

/// Integrated autocorrelation time `tau_int`, statistical inefficiency `n_eff`,
/// and whether Geyer's (1992) initial positive sequence closed (`Gamma_m <= 0`)
/// before reaching lag `n / 2`.
fn geyer_inefficiency(samples: &[f64], mean: f64) -> (f64, f64, bool) {
    let n = samples.len();
    if n < 4 {
        return (0.5, n as f64, true);
    }
    let scale = 1.0 + mean.abs();
    let gamma0 = samples
        .iter()
        .map(|&x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    if gamma0 <= VARIANCE_REL_FLOOR * scale * scale {
        return (0.5, n as f64, true);
    }

    let autocov = |lag: usize| -> f64 {
        let mut acc = 0.0_f64;
        for i in 0..(n - lag) {
            acc += (samples[i] - mean) * (samples[i + lag] - mean);
        }
        acc / (n as f64)
    };

    let mut pair_sum_prev = gamma0 + autocov(1);
    if pair_sum_prev <= gamma0 {
        return (0.5, n as f64, true);
    }

    let mut sum_pairs = pair_sum_prev;
    let mut m = 1_usize;
    let mut ips_closed = 3 >= n / 2;
    while 2 * m + 1 < n / 2 {
        let raw_pair = autocov(2 * m) + autocov(2 * m + 1);
        if raw_pair <= 0.0 {
            ips_closed = true;
            break;
        }
        let monotone_pair = if raw_pair < pair_sum_prev {
            raw_pair
        } else {
            pair_sum_prev
        };
        sum_pairs += monotone_pair;
        pair_sum_prev = monotone_pair;
        m += 1;
    }

    let raw_g = (-gamma0 + 2.0 * sum_pairs) / gamma0;
    let g = if raw_g < 1.0 { 1.0 } else { raw_g };
    let tau_int = 0.5 * g;
    let raw_neff = (n as f64) / g;
    let n_eff = if raw_neff < 1.0 {
        1.0
    } else if raw_neff > n as f64 {
        n as f64
    } else {
        raw_neff
    };
    (tau_int, n_eff, ips_closed)
}

struct BlockingSummary {
    plateau_resolved: bool,
    /// `(standard_error, block_count, block_size)` at each halving level.
    levels: Vec<(f64, usize, usize)>,
}

/// Flyvbjerg-Petersen (1989) blocking plateau analysis.
///
/// Repeatedly averages adjacent pairs while keeping at least `min_blocks`
/// blocks (clamped to `[4, 8]`, so resolved slow modes with ~10–20 effective
/// blocks can reach their coarsest plateau). A correlated series whose blocking
/// standard error is still climbing monotonically across the last two doublings
/// by more than `2 * sigma` has not resolved its slow mode.
fn blocking_analysis(samples: &[f64], min_blocks: usize) -> BlockingSummary {
    let min_fp_blocks = min_blocks.clamp(4, 8);
    if samples.len() < 4 * min_fp_blocks {
        return BlockingSummary {
            plateau_resolved: true,
            levels: Vec::new(),
        };
    }
    let mut level = samples.to_vec();
    let mut block_size = 1_usize;
    let mut estimates: Vec<(f64, usize, usize)> = Vec::new();
    while level.len() >= min_fp_blocks {
        let count = level.len() as f64;
        let mean = level.iter().copied().sum::<f64>() / count;
        let sq = level
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>();
        let se = (sq / ((count - 1.0) * count)).sqrt();
        estimates.push((se, level.len(), block_size));
        level = (0..level.len() / 2)
            .map(|pair| 0.5 * (level[2 * pair] + level[2 * pair + 1]))
            .collect();
        block_size = block_size.saturating_mul(2);
    }
    if estimates.len() < 3 || estimates[0].0 == 0.0 {
        return BlockingSummary {
            plateau_resolved: true,
            levels: estimates,
        };
    }
    let len = estimates.len();
    let (prev2, _, _) = estimates[len - 3];
    let (prev1, _, _) = estimates[len - 2];
    let (last, blocks, _) = estimates[len - 1];
    // Sampling uncertainty of the final blocking level SE (Flyvbjerg & Petersen 1989).
    // A 2-sigma rise across two consecutive doublings distinguishes an unresolved
    // slow-mode climb (~2x over two doublings) from single-plane finite-block noise.
    let sigma = last / (2.0 * (blocks as f64 - 1.0)).sqrt();
    let still_climbing = last > prev1 && prev1 > prev2;
    BlockingSummary {
        plateau_resolved: !(still_climbing && (last - prev2) > 2.0 * sigma),
        levels: estimates,
    }
}

fn default_min_effective_samples(config: &StatsConfig, n: usize) -> f64 {
    (config.min_batches.min(4).min(n)).max(2) as f64
}

fn evaluate_correlation(
    samples: &[f64],
    config: &StatsConfig,
    tau_int: f64,
    n_eff: f64,
    ips_closed: bool,
) -> (CorrelationReport, Option<BlockingSummary>) {
    let n = samples.len();
    let required_n_eff = config
        .min_effective_samples
        .unwrap_or_else(|| default_min_effective_samples(config, n));
    let correlated = tau_int > 0.5 + SERIES_FLAT_TOL;
    let corr_width = ((2.0 * tau_int).ceil() as usize).max(1);
    let blocking = if correlated && tau_int > 1.0 {
        Some(blocking_analysis(samples, config.min_batches))
    } else {
        None
    };
    let plateau_ok = blocking.as_ref().is_none_or(|b| b.plateau_resolved);

    let reason = if correlated && n >= 32 && !ips_closed {
        Some("autocorrelation sequence did not decay within half the series")
    } else if correlated && 2 * corr_width > n {
        Some("fewer than two correlation widths fit in the series")
    } else if correlated && config.batch_size.is_none() && n_eff < required_n_eff {
        Some("effective sample count is below the minimum independent blocks")
    } else if correlated
        && config.batch_size.is_some()
        && let Some(min_eff) = config.min_effective_samples
        && n_eff < min_eff
    {
        Some("effective sample count is below min_effective_samples")
    } else if correlated && config.batch_size.is_none() && !plateau_ok {
        Some("Flyvbjerg-Petersen blocking standard error has not reached a plateau")
    } else {
        None
    };

    (
        CorrelationReport {
            is_resolved: reason.is_none(),
            tau_int,
            n_eff,
            min_effective_samples: required_n_eff,
            n_samples: n,
            ips_closed,
            blocking_plateau_resolved: plateau_ok,
            reason,
        },
        blocking,
    )
}

/// Test whether `samples` spans enough correlation times to report a reliable standard error.
///
/// Combines Geyer's (1992) initial positive sequence termination, effective
/// sample sufficiency `n_eff = n / (2 * tau_int)`, and the Flyvbjerg-Petersen
/// (1989) blocking plateau check.
pub fn check_correlation_time(
    samples: &[f64],
    config: &StatsConfig,
) -> Result<CorrelationReport, FluxError> {
    validate_samples(samples)?;
    validate_config(config)?;

    let n = samples.len();
    let anchor = samples[0];
    let mut spread = 0.0_f64;
    for &sample in &samples[1..] {
        let deviation = (sample - anchor).abs();
        if deviation > spread {
            spread = deviation;
        }
    }
    if spread <= SERIES_FLAT_TOL * (1.0 + anchor.abs()) {
        return Ok(CorrelationReport {
            is_resolved: true,
            tau_int: 0.5,
            n_eff: n as f64,
            min_effective_samples: config
                .min_effective_samples
                .unwrap_or_else(|| default_min_effective_samples(config, n)),
            n_samples: n,
            ips_closed: true,
            blocking_plateau_resolved: true,
            reason: None,
        });
    }

    let (mean, _) = mean_and_max_dev(samples);
    let (tau_int, n_eff, ips_closed) = geyer_inefficiency(samples, mean);
    let (report, _blocking) = evaluate_correlation(samples, config, tau_int, n_eff, ips_closed);
    Ok(report)
}

/// Batch count, variance constant and standard error for batches of
/// `batch_size` records.
///
/// The last batch also takes the records that do not fill another one, so
/// every record is in the error. A batch counts with its width, because the
/// variance of its mean falls with the width.
fn batch_stats_for_width(samples: &[f64], batch_size: usize) -> (usize, f64, f64) {
    let n = samples.len();
    let batch_count = n / batch_size;
    let width = batch_size as f64;
    let batches: Vec<(f64, f64)> = (1..=batch_count)
        .map(|b| {
            let end = if b == batch_count { n } else { b * batch_size };
            let batch = &samples[(b - 1) * batch_size..end];
            let size = batch.len() as f64;
            (size / width, batch.iter().sum::<f64>() / size)
        })
        .collect();
    let total: f64 = batches.iter().map(|(weight, _)| weight).sum();
    let grand = batches
        .iter()
        .map(|(weight, mean)| weight * mean)
        .sum::<f64>()
        / total;
    let sq_sum = batches
        .iter()
        .map(|(weight, mean)| {
            let d = mean - grand;
            weight * d * d
        })
        .sum::<f64>();
    let variance = width * sq_sum / ((batch_count - 1) as f64);
    let standard_error = (variance / (n as f64)).sqrt();
    (batch_count, variance, standard_error)
}

/// Estimate the effective sample size `n_eff = n / (2 * tau_int)` of a stationary series.
///
/// Uses Geyer's (1992) initial monotone sequence estimator. Constant or
/// anti-correlated series return `samples.len() as f64`.
pub fn effective_sample_size(samples: &[f64]) -> Result<f64, FluxError> {
    validate_samples(samples)?;
    let (mean, max_dev) = mean_and_max_dev(samples);
    let scale = 1.0 + mean.abs();
    if max_dev <= SERIES_FLAT_TOL * scale {
        return Ok(samples.len() as f64);
    }
    let (_tau_int, n_eff, _ips_closed) = geyer_inefficiency(samples, mean);
    Ok(n_eff)
}

/// Compute the mean, non-overlapping batch-means standard error, and `n_eff` of `samples`.
///
/// Follows Flegal, Haran, and Jones (2008): `sigma_BM^2 = (b / (a - 1)) * sum (Y_j - Y_bar)^2`
/// over `a` batches of width `b`, yielding `SE = sqrt(sigma_BM^2 / n)`. When `a b < n`,
/// the last batch also takes the remaining records, and its square counts with its
/// width over `b`. A series whose values all lie within [`SERIES_FLAT_TOL`] of the
/// first sample is that constant: its mean is the first sample and its standard
/// error is zero.
///
/// When [`StatsConfig::require_resolved_correlation`] is enabled (the default),
/// returns [`FluxError::UnresolvedCorrelation`] if the series is too short to
/// resolve its slow autocorrelation mode instead of understating the error.
pub fn batch_means(samples: &[f64], config: &StatsConfig) -> Result<BatchEstimate, FluxError> {
    validate_samples(samples)?;
    validate_config(config)?;

    let n = samples.len();
    let anchor = samples[0];
    let mut spread = 0.0_f64;
    for &sample in &samples[1..] {
        let deviation = (sample - anchor).abs();
        if deviation > spread {
            spread = deviation;
        }
    }
    // A series constant up to rounding is that constant. Summing identical
    // non-dyadic values and dividing does not round back to the value.
    if spread <= SERIES_FLAT_TOL * (1.0 + anchor.abs()) {
        return Ok(BatchEstimate {
            mean: anchor,
            standard_error: 0.0,
            variance: 0.0,
            batch_count: n,
            batch_size: 1,
            n_samples: n,
            n_eff: n as f64,
            tau_int: 0.5,
        });
    }

    let (mean, _) = mean_and_max_dev(samples);

    let (mut tau_int, mut n_eff, ips_closed) = geyer_inefficiency(samples, mean);

    let blocking = if config.require_resolved_correlation {
        let (corr, blocking) = evaluate_correlation(samples, config, tau_int, n_eff, ips_closed);
        if let Some(reason) = corr.reason {
            return Err(FluxError::UnresolvedCorrelation {
                tau_int: corr.tau_int,
                n_eff: corr.n_eff,
                n_samples: corr.n_samples,
                min_effective_samples: corr.min_effective_samples,
                reason,
            });
        }
        blocking
    } else {
        None
    };

    let mut batch_size = match config.batch_size {
        Some(bs) => {
            if n / bs < 2 {
                return Err(FluxError::InvalidConfig(
                    "StatsConfig::batch_size leaves fewer than 2 batches",
                ));
            }
            bs
        }
        None => {
            let corr_width = {
                let raw = (2.0 * tau_int).ceil() as usize;
                if raw < 1 { 1 } else { raw }
            };
            if n < 2 * config.min_batches && corr_width <= 1 {
                1
            } else {
                let sqrt_width = {
                    let raw = (n as f64).sqrt().floor() as usize;
                    if raw < 1 { 1 } else { raw }
                };
                let target = if corr_width > sqrt_width {
                    corr_width
                } else {
                    sqrt_width
                };
                let max_for_min_batches = if n >= 2 * config.min_batches {
                    n / config.min_batches
                } else {
                    n / 2
                };
                let chosen = if corr_width > max_for_min_batches {
                    corr_width
                } else if target > max_for_min_batches {
                    max_for_min_batches
                } else {
                    target
                };
                let half_n = n / 2;
                if chosen > half_n {
                    half_n
                } else if chosen < 1 {
                    1
                } else {
                    chosen
                }
            }
        }
    };

    let (mut batch_count, mut variance, mut standard_error) =
        batch_stats_for_width(samples, batch_size);

    // Geyer's initial positive sequence stops at the first non-positive pair,
    // so an oscillatory spectrum hides a slower mode and the automatic width
    // understates its error. The coarsest Flyvbjerg-Petersen level is a noisy
    // single point; the largest coarser level with at least 16 blocks is the
    // slow mode. Its excess has to clear one standard error of that level.
    // On the grid 0, 0.5, 1, 1.25, 1.5 and 1.75 that multiple is the one that
    // keeps both thermostats inside three binomial standard errors of the
    // Student share and puts the root-mean-square of z nearest to 1, from
    // `cargo test --locked --release --test thermostat_independence --
    // --ignored --nocapture --test-threads=1 flat_kinetic_share`.
    const BLOCKING_EXCESS_SIGMAS: f64 = 1.0;
    if config.batch_size.is_none()
        && let Some(summary) = blocking
        && let Some(&(se_blk, m_blk, b_blk)) = summary
            .levels
            .iter()
            .filter(|&&(_, m, b)| b > batch_size && m >= 16)
            .max_by(|left, right| left.0.total_cmp(&right.0))
    {
        let sigma_blk = se_blk / (2.0 * (m_blk as f64 - 1.0)).sqrt();
        if se_blk - standard_error > BLOCKING_EXCESS_SIGMAS * sigma_blk {
            batch_size = b_blk;
            (batch_count, variance, standard_error) = batch_stats_for_width(samples, batch_size);
            tau_int = tau_int.max(0.5 * (batch_size as f64));
            n_eff = n_eff.min((n as f64) / (batch_size as f64));
        }
    }

    Ok(BatchEstimate {
        mean,
        standard_error,
        variance,
        batch_count,
        batch_size,
        n_samples: n,
        n_eff,
        tau_int,
    })
}

fn ols_slope(samples: &[f64], mean_y: f64) -> f64 {
    let n = samples.len();
    if n < 2 {
        return 0.0;
    }
    let mean_x = 0.5 * ((n - 1) as f64);
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (i, &y) in samples.iter().enumerate() {
        let dx = (i as f64) - mean_x;
        num += dx * (y - mean_y);
        den += dx * dx;
    }
    if den <= 0.0 { 0.0 } else { num / den }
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
    validate_samples(samples)?;
    validate_config(config)?;

    let n = samples.len();
    if n < MIN_STATIONARITY_SAMPLES {
        return Err(FluxError::InvalidConfig(
            "check_stationarity requires at least 4 samples",
        ));
    }

    let (mean, max_dev) = mean_and_max_dev(samples);
    let scale = 1.0 + mean.abs();
    if max_dev <= SERIES_FLAT_TOL * scale {
        return Ok(StationarityReport {
            is_stationary: true,
            z_score: 0.0,
            max_z_score: config.max_z_score,
            drift_slope: 0.0,
            first_mean: mean,
            second_mean: mean,
        });
    }

    let raw_first = ((n as f64) * config.stationarity_first_fraction).floor() as usize;
    let n_first = if raw_first < 2 { 2 } else { raw_first };
    let raw_second = ((n as f64) * config.stationarity_last_fraction).floor() as usize;
    let max_second = n - n_first;
    let n_second = if raw_second < 2 {
        2
    } else if raw_second > max_second {
        max_second
    } else {
        raw_second
    };

    let sub_config = StatsConfig::default()
        .with_min_batches(config.min_batches)
        .with_require_resolved_correlation(false);
    let first_est = batch_means(&samples[..n_first], &sub_config)?;
    let second_est = batch_means(&samples[n - n_second..], &sub_config)?;
    let drift_slope = ols_slope(samples, mean);

    let diff = (first_est.mean - second_est.mean).abs();
    let denom =
        rgsafemath_core::hypot_certified(first_est.standard_error, second_est.standard_error);
    let z_score = if denom <= SERIES_FLAT_TOL * scale {
        if diff <= SERIES_FLAT_TOL * scale {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        diff / denom
    };

    Ok(StationarityReport {
        is_stationary: z_score <= config.max_z_score,
        z_score,
        max_z_score: config.max_z_score,
        drift_slope,
        first_mean: first_est.mean,
        second_mean: second_est.mean,
    })
}

/// Probability that a chi-square variable with `degrees_of_freedom >= 1`
/// exceeds `statistic`.
///
/// This is the regularized incomplete gamma function `Q(a, y)` at
/// `y = statistic / 2` and integer or half-integer `a`, where it is a finite
/// sum of positive terms: `Q(m, y) = e^-y sum_{j=0}^{m-1} y^j / j!` and
/// `Q(m + 1/2, y) = erfc(sqrt y) + e^-y sum_{j=1}^{m} y^{j-1/2} / Gamma(j + 1/2)`.
/// The terms are built in logarithms, so neither factor over- or underflows.
pub(crate) fn chi_square_survival(statistic: f64, degrees_of_freedom: usize) -> f64 {
    let y = 0.5 * statistic;
    if y <= 0.0 {
        return 1.0;
    }
    let (mut total, mut log_term, order) = if degrees_of_freedom.is_multiple_of(2) {
        (0.0, -y, 0.0)
    } else {
        // Gamma(3/2) = sqrt(pi) / 2.
        let log_gamma =
            0.5 * rgsafemath_core::ln_certified(std::f64::consts::PI) - std::f64::consts::LN_2;
        (
            rgsafemath_core::erfc_certified(y.sqrt()),
            0.5 * rgsafemath_core::ln_certified(y) - y - log_gamma,
            0.5,
        )
    };
    for j in 1..=degrees_of_freedom / 2 {
        total += rgsafemath_core::exp_certified(log_term);
        log_term += rgsafemath_core::ln_certified(y / (j as f64 + order));
    }
    total.min(1.0)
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
