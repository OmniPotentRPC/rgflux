//! Between-chain stationarity and the block-error correction.
//!
//! The block means of one column are a group per chain. Comparing those
//! groups is Fisher's analysis of variance, the same statistic Gelman and
//! Rubin, Statistical Science 7, 457 (1992), doi:10.1214/ss/1177011136, put
//! under R-hat. Rank-normalized split R-hat, and its folded form, follow
//! Vehtari, Gelman, Simpson, Carpenter and Bürkner, Bayesian Analysis 16,
//! 667 (2021), doi:10.1214/20-BA1221. The zero-lugsail batch variance is the
//! r = 2, c = 1/2 case of Vats and Flegal, Biometrika 109, 1 (2022),
//! doi:10.1093/biomet/asab049: `2 Σ_b − Σ_{b/2}`.

use crate::stats::SERIES_FLAT_TOL;

/// Upper `probability` quantile of the Fisher F law with the given degrees.
///
/// `P(F <= x) = I_z(d1 / 2, d2 / 2)` with `z = d1 x / (d1 x + d2)`. The root
/// is taken in `z`, or in `1 - z` when that is the smaller one, so the search
/// stays inside `[0, 1]` and a probability near 0 or 1 keeps the digits of
/// the tail that [`rgsafemath_core::beta_inc_certified`] returns.
pub(crate) fn f_quantile(probability: f64, d1: f64, d2: f64) -> f64 {
    if !(probability > 0.0 && probability < 1.0 && d1 > 0.0 && d2 > 0.0) {
        return f64::NAN;
    }
    let a = 0.5 * d1;
    let b = 0.5 * d2;
    let upper = probability > 0.5;
    let target = if upper {
        1.0 - probability
    } else {
        probability
    };
    let (left, right) = if upper { (b, a) } else { (a, b) };
    let mut low = 0.0;
    let mut high = 1.0;
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        if mid == low || mid == high {
            break;
        }
        let (lower, _) = rgsafemath_core::beta_inc_certified(left, right, mid, 1.0 - mid);
        if lower < target {
            low = mid;
        } else {
            high = mid;
        }
    }
    let z = high;
    if upper {
        (1.0 - z) * d2 / (d1 * z)
    } else {
        z * d2 / (d1 * (1.0 - z))
    }
}

/// Sokal's integrated autocorrelation time, and whether the sum still saw a
/// positive autocorrelation when it hit its lag cap. A capped sum has not
/// resolved the correlation time. Records that differ only by the rounding of
/// terms of order one count as constant, as a force that cancels to zero does.
pub(crate) fn integrated_correlation(values: &[f64]) -> (f64, bool) {
    let n = values.len();
    if n < 4 {
        return (0.5, false);
    }
    let anchor = values[0];
    let rounding = SERIES_FLAT_TOL * (1.0 + anchor.abs());
    if values
        .iter()
        .all(|value| (value - anchor).abs() <= rounding)
    {
        return (0.5, false);
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    let mut variance = 0.0;
    for value in values {
        let delta = value - mean;
        variance += delta * delta;
    }
    variance /= n as f64;
    let mut tau = 0.5_f64;
    let mut lag = 1usize;
    while lag < n / 4 || (n / 4 == 1 && lag == 1) {
        let mut covariance = 0.0;
        for index in 0..(n - lag) {
            covariance += (values[index] - mean) * (values[index + lag] - mean);
        }
        covariance /= (n - lag) as f64;
        if covariance / variance <= 0.0 {
            return (tau.max(0.5), false);
        }
        tau += covariance / variance;
        lag += 1;
    }
    (tau.max(0.5), true)
}

#[cfg(test)]
fn rank_normalize(chains: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut order = Vec::new();
    for (chain_index, chain) in chains.iter().enumerate() {
        for (draw, value) in chain.iter().enumerate() {
            order.push((*value, chain_index, draw));
        }
    }
    order.sort_by(|left, right| left.0.total_cmp(&right.0));
    let total = order.len();
    let mut normalized = chains
        .iter()
        .map(|chain| vec![0.0; chain.len()])
        .collect::<Vec<_>>();
    let mut start = 0;
    while start < total {
        let mut end = start;
        while end + 1 < total && order[end + 1].0 == order[start].0 {
            end += 1;
        }
        // Average of the 1-based ranks, so ties share one score.
        let rank = 0.5 * ((start + 1) + (end + 1)) as f64;
        let score =
            rgsafemath_core::normal_quantile_certified((rank - 0.375) / (total as f64 + 0.25));
        for item in &order[start..=end] {
            normalized[item.1][item.2] = score;
        }
        start = end + 1;
    }
    normalized
}

#[cfg(test)]
fn classical_rhat(chains: &[Vec<f64>]) -> f64 {
    let count = chains.len();
    let length = chains[0].len();
    if count < 2 || length < 2 {
        return 1.0;
    }
    let means: Vec<f64> = chains
        .iter()
        .map(|chain| chain.iter().sum::<f64>() / length as f64)
        .collect();
    let grand = means.iter().sum::<f64>() / count as f64;
    let between = length as f64 / (count - 1) as f64
        * means.iter().map(|mean| (mean - grand).powi(2)).sum::<f64>();
    let within = chains
        .iter()
        .zip(&means)
        .map(|(chain, mean)| {
            chain
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / (length - 1) as f64
        })
        .sum::<f64>()
        / count as f64;
    if within <= 0.0 {
        return if between <= 0.0 { 1.0 } else { f64::INFINITY };
    }
    let variance = (length - 1) as f64 / length as f64 * within + between / length as f64;
    (variance / within).sqrt()
}

/// Rank-normalized split R-hat. `None` when a chain is too short to split
/// into halves of two draws.
#[cfg(test)]
pub(crate) fn split_rhat(chains: &[Vec<f64>]) -> Option<f64> {
    if chains.len() < 2 {
        return None;
    }
    let length = chains.iter().map(Vec::len).min()?;
    let length = length - length % 2;
    if length < 4 {
        return None;
    }
    let halves: Vec<Vec<f64>> = chains
        .iter()
        .flat_map(|chain| {
            [
                chain[..length / 2].to_vec(),
                chain[length / 2..length].to_vec(),
            ]
        })
        .collect();
    Some(classical_rhat(&rank_normalize(&halves)))
}

/// Split R-hat of the absolute deviation from the pooled median.
#[cfg(test)]
pub(crate) fn folded_split_rhat(chains: &[Vec<f64>]) -> Option<f64> {
    let mut pooled: Vec<f64> = chains.iter().flatten().copied().collect();
    if pooled.is_empty() {
        return None;
    }
    pooled.sort_by(|left, right| left.total_cmp(right));
    let median = pooled[pooled.len() / 2];
    let folded: Vec<Vec<f64>> = chains
        .iter()
        .map(|chain| chain.iter().map(|value| (value - median).abs()).collect())
        .collect();
    split_rhat(&folded)
}

/// The R-hat a stationary comparison is allowed to reach.
///
/// `1.01` is the recommendation for a long chain. The Fisher critical value
/// of `B / W` at `alpha` is wider when the halves are short, and the limit
/// is the larger of the two so a short stationary run is not refused for
/// the width of the null.
#[cfg(test)]
pub(crate) fn rhat_limit(split_chains: usize, split_length: usize, alpha: f64) -> f64 {
    if split_chains < 2 || split_length < 2 {
        return f64::INFINITY;
    }
    let d1 = (split_chains - 1) as f64;
    let d2 = (split_chains * (split_length - 1)) as f64;
    let critical = f_quantile(1.0 - alpha, d1, d2);
    let length = split_length as f64;
    let from_null = (((length - 1.0) / length) + critical / length).sqrt();
    // 1.01 is the long-chain recommendation. On a short half it is below
    // the null and would refuse a stationary comparison.
    if split_length >= 50 {
        from_null.max(1.01)
    } else {
        from_null
    }
}

/// Whether the chains disagree in location or in scale.
#[cfg(test)]
pub(crate) fn chains_disagree(chains: &[Vec<f64>], alpha: f64) -> Option<f64> {
    let rank = split_rhat(chains)?;
    let folded = folded_split_rhat(chains)?;
    let split_chains = chains.len() * 2;
    let split_length = chains.iter().map(Vec::len).min().unwrap_or(0) / 2;
    let limit = rhat_limit(split_chains, split_length, alpha);
    let worst = rank.max(folded);
    (worst > limit).then_some(worst)
}

/// Standard error of the mean of `groups` contiguous, equally long groups,
/// when those groups do not share a mean.
///
/// A one-way analysis of variance gives `F` on
/// `(groups - 1, groups * (length - 1))` degrees of freedom. Above the
/// upper `alpha` quantile the group means differ, and the standard error of
/// their average is `sd(group means) / sqrt(groups)`. Equal copies, a group
/// shorter than two, and a comparison that does not exceed the quantile
/// return `None`: the block standard error is then the one to report.
pub(crate) fn chain_mean_error(values: &[f64], groups: usize, alpha: f64) -> Option<f64> {
    if groups < 2 || !(alpha > 0.0 && alpha < 1.0) || !values.len().is_multiple_of(groups) {
        return None;
    }
    let per_group = values.len() / groups;
    if per_group < 2 || values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut means = vec![0.0; groups];
    for (index, value) in values.iter().enumerate() {
        means[index / per_group] += *value;
    }
    let per_group_f = per_group as f64;
    for mean in &mut means {
        *mean /= per_group_f;
    }
    let grand = means.iter().sum::<f64>() / groups as f64;
    let mut between = 0.0;
    for mean in &means {
        let delta = *mean - grand;
        between += delta * delta;
    }
    between *= per_group_f;
    let mut within = 0.0;
    for (index, value) in values.iter().enumerate() {
        let delta = *value - means[index / per_group];
        within += delta * delta;
    }
    let df1 = (groups - 1) as f64;
    let df2 = (groups * (per_group - 1)) as f64;
    let within_mean = within / df2;
    let fisher = if within_mean == 0.0 {
        if between == 0.0 {
            return None;
        }
        f64::INFINITY
    } else {
        between / df1 / within_mean
    };
    let critical = f_quantile(1.0 - alpha, df1, df2);
    if fisher.partial_cmp(&critical) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let variance = between / per_group_f / df1;
    Some((variance / groups as f64).sqrt())
}

/// Standard error of the mean from non-overlapping blocks of `width`.
pub(crate) fn block_standard_error(values: &[f64], width: usize) -> f64 {
    if width == 0 || values.len() < 2 * width {
        return 0.0;
    }
    let blocks = values.len() / width;
    let mut means = Vec::with_capacity(blocks);
    for block in 0..blocks {
        let slice = &values[block * width..(block + 1) * width];
        means.push(slice.iter().sum::<f64>() / width as f64);
    }
    let mean = means.iter().sum::<f64>() / blocks as f64;
    let variance = means
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (blocks - 1) as f64;
    (variance / blocks as f64).sqrt()
}

/// Multiplier that turns a batch-means standard error into the zero-lugsail
/// error at the same block width. One when the half-width estimate is not
/// smaller, so the reported error never shrinks.
pub(crate) fn lugsail_factor(values: &[f64], width: usize) -> f64 {
    let wide = block_standard_error(values, width);
    let narrow = block_standard_error(values, (width / 2).max(1));
    if wide <= 0.0 || narrow <= 0.0 {
        return 1.0;
    }
    let variance = 2.0 * wide * wide - narrow * narrow;
    if variance <= wide * wide {
        1.0
    } else {
        variance.sqrt() / wide
    }
}

/// Scale the deviations of `values` around their mean.
pub(crate) fn scale_deviations(values: &mut [f64], factor: f64) {
    if values.len() < 2 || !factor.is_finite() || (factor - 1.0).abs() <= 1.0e-12 {
        return;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    for value in values {
        *value = mean + (*value - mean) * factor;
    }
}

#[cfg(test)]
mod tests {
    use super::{
        chain_mean_error, chains_disagree, f_quantile, folded_split_rhat, integrated_correlation,
        lugsail_factor, split_rhat,
    };

    #[test]
    fn records_equal_to_rounding_are_not_correlated() {
        for value in [0.1, 1.344, -7.3, 63.5, -1234.5678] {
            for records in [14, 2000] {
                let series = vec![value; records];
                assert_eq!(integrated_correlation(&series), (0.5, false), "{value}");
            }
        }
        let mut cancelled = vec![0.0; 14];
        cancelled[8..].fill(4.0 * f64::EPSILON);
        assert_eq!(integrated_correlation(&cancelled), (0.5, false));
        cancelled[8..].fill(1.0e-6);
        assert!(integrated_correlation(&cancelled).0 > 1.0);
    }

    #[test]
    fn the_inverse_normal_matches_the_95_percent_point() {
        let value = rgsafemath_core::normal_quantile_certified(0.975);
        // 1.959963984540054 is the reference value already used for this
        // probability. The certified quantile has to stay inside the same
        // residual.
        assert!((value - 1.959_963_984_540_054).abs() < 5.0e-9, "{value}");
    }

    /// `I_z(1, b) = 1 - (1 - z)^b` and `I_z(a, 1) = z^a`, so `d1 = 2` and
    /// `d2 = 2` each have a closed quantile. The tails run down to `1e-8`.
    #[test]
    fn the_fisher_quantile_matches_the_closed_forms() {
        let (lower, _) = rgsafemath_core::beta_inc_certified(2.0, 3.0, 0.4, 0.6);
        let x = 0.4_f64;
        let incomplete = x * x / 2.0 - 2.0 * x * x * x / 3.0 + x * x * x * x / 4.0;
        let exact_beta = incomplete * 12.0;
        assert!(
            (lower - exact_beta).abs() < 1.0e-12,
            "{lower} against {exact_beta}"
        );

        let cases: [(f64, f64); 5] = [
            (2.0, 10.0),
            (2.0, 2.0),
            (10.0, 2.0),
            (5.0, 2.0),
            (2.0, 40.0),
        ];
        let tails: [f64; 4] = [0.5, 0.05, 1.0e-4, 1.0e-8];
        for (d1, d2) in cases {
            for tail in tails {
                for probability in [tail, 1.0 - tail] {
                    // `1 - (1 - z)^b` and `z^a` use `ln(1 + ·)` and `expm1`,
                    // so a tail of `1e-8` does not cancel.
                    let closed = if d1 == 2.0 {
                        let b = 0.5 * d2;
                        let log_complement = rgsafemath_core::ln1p_certified(-probability) / b;
                        let one_minus_z = log_complement.exp();
                        let z = -rgsafemath_core::expm1_certified(log_complement);
                        z * d2 / (2.0 * one_minus_z)
                    } else {
                        let a = 0.5 * d1;
                        let ln_z = rgsafemath_core::ln1p_certified(probability - 1.0) / a;
                        let one_minus_z = -rgsafemath_core::expm1_certified(ln_z);
                        let z = if probability > 0.5 {
                            1.0 - one_minus_z
                        } else {
                            ln_z.exp()
                        };
                        z * 2.0 / (d1 * one_minus_z)
                    };
                    let value = f_quantile(probability, d1, d2);
                    let gap = (value - closed).abs() / closed.abs().max(1.0);
                    assert!(
                        gap < 1.0e-10,
                        "F({probability}, {d1}, {d2}) = {value} against {closed}"
                    );
                }
            }
        }
    }

    #[test]
    fn separated_chains_disagree_and_copies_do_not() {
        let mut shared = Vec::new();
        let mut split = Vec::new();
        for chain in 0..4 {
            let mut draws = Vec::new();
            let mut other = Vec::new();
            let mut state = 0.2 * chain as f64;
            for step in 0..80 {
                state = 0.2 * state + ((step * 17 + chain * 13) % 10) as f64 / 10.0 - 0.45;
                draws.push(state);
                other.push(state + if chain < 2 { -3.0 } else { 3.0 });
            }
            shared.push(draws);
            split.push(other);
        }
        assert!(split_rhat(&shared).unwrap() < 1.2);
        assert!(folded_split_rhat(&shared).is_some());
        assert!(chains_disagree(&split, 1.0e-3).is_some());
        assert!(chains_disagree(&shared, 1.0e-3).is_none());
    }

    /// Two wells of block means do not share a mean. The error is then the
    /// standard error of the two well means, here exactly 5.
    #[test]
    fn separated_block_groups_use_the_group_means() {
        let mut split = vec![0.0; 20];
        split.extend(std::iter::repeat_n(10.0, 20));
        let error = chain_mean_error(&split, 2, 2.824e-4).expect("the wells differ");
        assert!((error - 5.0).abs() < 1.0e-12, "{error}");
        let copies = vec![0.0; 40];
        assert!(chain_mean_error(&copies, 2, 2.824e-4).is_none());
        let mut jitter = Vec::with_capacity(40);
        for index in 0..40 {
            jitter.push(if index % 2 == 0 { 0.0 } else { 1.0 });
        }
        assert!(chain_mean_error(&jitter, 2, 2.824e-4).is_none());
    }

    #[test]
    fn the_lugsail_factor_does_not_shrink_an_independent_series() {
        let values: Vec<f64> = (0..400)
            .map(|index| ((index * 37) % 11) as f64 - 5.0)
            .collect();
        let factor = lugsail_factor(&values, 20);
        assert!(factor >= 1.0, "{factor}");
    }
}
