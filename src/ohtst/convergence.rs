//! Between-chain stationarity and the block-error correction.
//!
//! Rank-normalized split R-hat, and its folded form, follow Vehtari, Gelman,
//! Simpson, Carpenter and Bürkner, Bayesian Analysis 16, 667 (2021),
//! doi:10.1214/20-BA1221, after Gelman and Rubin, Statistical Science 7, 457
//! (1992), doi:10.1214/ss/1177011136. The zero-lugsail batch variance is the
//! r = 2, c = 1/2 case of Vats and Flegal, Biometrika 109, 1 (2022),
//! doi:10.1093/biomet/asab049: `2 Σ_b − Σ_{b/2}`.

/// `Φ^{-1}(p)` for the rank scores. Acklam's rational approximation.
#[allow(clippy::excessive_precision)]
pub(crate) fn inverse_normal(probability: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_300_536e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    let p = probability.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
    let plow = 0.02425;
    if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        return (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    }
    if p > 1.0 - plow {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        return -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    }
    let q = p - 0.5;
    let r = q * q;
    (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
        / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
}

/// `ln Γ(z)` by the Lanczos approximation with the reflection formula.
fn ln_gamma(z: f64) -> f64 {
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * z).sin()).ln() - ln_gamma(1.0 - z);
    }
    let z = z - 1.0;
    let mut sum = COEFFICIENTS[0];
    for (index, coefficient) in COEFFICIENTS.iter().enumerate().skip(1) {
        sum += coefficient / (z + index as f64);
    }
    let t = z + 7.5;
    (2.0 * std::f64::consts::PI).sqrt().ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

/// Continued fraction for the incomplete beta (Lentz).
fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 3.0e-14;
    const FLOOR: f64 = 1.0e-30;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FLOOR {
        d = FLOOR;
    }
    d = 1.0 / d;
    let mut h = d;
    for step in 1..=MAX_ITER {
        let m = step as f64;
        let m2 = 2.0 * m;
        let mut aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FLOOR {
            d = FLOOR;
        }
        c = 1.0 + aa / c;
        if c.abs() < FLOOR {
            c = FLOOR;
        }
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FLOOR {
            d = FLOOR;
        }
        c = 1.0 + aa / c;
        if c.abs() < FLOOR {
            c = FLOOR;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta `I_x(a, b)`.
fn regularized_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let log_front = a * x.ln() + b * (1.0 - x).ln() - ln_gamma(a) - ln_gamma(b) + ln_gamma(a + b);
    let front = log_front.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        front * beta_fraction(a, b, x) / a
    } else {
        1.0 - front * beta_fraction(b, a, 1.0 - x) / b
    }
}

/// Upper `probability` quantile of the Fisher F law with the given degrees.
pub(crate) fn f_quantile(probability: f64, d1: f64, d2: f64) -> f64 {
    let probability = probability.clamp(1.0e-12, 1.0 - 1.0e-12);
    let cdf = |x: f64| {
        let z = d1 * x / (d1 * x + d2);
        regularized_beta(0.5 * d1, 0.5 * d2, z)
    };
    let (mut low, mut high) = (0.0, 1.0);
    while cdf(high) < probability {
        high *= 2.0;
    }
    for _ in 0..80 {
        let middle = 0.5 * (low + high);
        if cdf(middle) < probability {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// Sokal's integrated autocorrelation time, and whether the sum still saw a
/// positive autocorrelation when it hit its lag cap. A capped sum has not
/// resolved the correlation time.
pub(crate) fn integrated_correlation(values: &[f64]) -> (f64, bool) {
    let n = values.len();
    if n < 4 {
        return (0.5, false);
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    let mut variance = 0.0;
    for value in values {
        let delta = value - mean;
        variance += delta * delta;
    }
    variance /= n as f64;
    if variance < 1.0e-30 {
        return (0.5, false);
    }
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
        let score = inverse_normal((rank - 0.375) / (total as f64 + 0.25));
        for item in &order[start..=end] {
            normalized[item.1][item.2] = score;
        }
        start = end + 1;
    }
    normalized
}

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
pub(crate) fn chains_disagree(chains: &[Vec<f64>], alpha: f64) -> Option<f64> {
    let rank = split_rhat(chains)?;
    let folded = folded_split_rhat(chains)?;
    let split_chains = chains.len() * 2;
    let split_length = chains.iter().map(Vec::len).min().unwrap_or(0) / 2;
    let limit = rhat_limit(split_chains, split_length, alpha);
    let worst = rank.max(folded);
    (worst > limit).then_some(worst)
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
        chains_disagree, f_quantile, folded_split_rhat, inverse_normal, ln_gamma, lugsail_factor,
        regularized_beta, split_rhat,
    };

    #[test]
    fn the_inverse_normal_matches_the_95_percent_point() {
        let value = inverse_normal(0.975);
        // The rational value at 0.975 is 1.9599639886035463. Its residual
        // from 1.959963984540054 is 4.06e-9, printed by this test.
        assert!((value - 1.959_963_984_540_054).abs() < 5.0e-9, "{value}");
    }

    #[test]
    fn the_fisher_quantile_matches_f95_of_2_and_10() {
        let value = f_quantile(0.95, 2.0, 10.0);
        assert!((value - 4.102_821_015).abs() < 1.0e-6, "{value}");
        let ln_factorial = ln_gamma(6.0);
        assert!(
            (ln_factorial - 120.0_f64.ln()).abs() < 1.0e-10,
            "{ln_factorial}"
        );
        // I_0.4(2, 3) = 0.5248, from the incomplete-beta recurrence.
        let beta = regularized_beta(2.0, 3.0, 0.4);
        assert!((beta - 0.5248).abs() < 1.0e-4, "{beta}");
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

    #[test]
    fn the_lugsail_factor_does_not_shrink_an_independent_series() {
        let values: Vec<f64> = (0..400)
            .map(|index| ((index * 37) % 11) as f64 - 5.0)
            .collect();
        let factor = lugsail_factor(&values, 20);
        assert!(factor >= 1.0, "{factor}");
    }
}
