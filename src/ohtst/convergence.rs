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

pub(crate) use eindir_sample::diagnostics::{
    chain_mean_error, integrated_correlation, lugsail_factor, scale_deviations,
};

#[cfg(test)]
pub(crate) use eindir_sample::diagnostics::{
    block_standard_error, chains_disagree, f_quantile, folded_split_rhat, rhat_limit, split_rhat,
};

#[cfg(test)]
mod tests {
    use super::{
        block_standard_error, chain_mean_error, chains_disagree, f_quantile, folded_split_rhat,
        integrated_correlation, lugsail_factor, rhat_limit, split_rhat,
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
        assert!(rhat_limit(8, 40, 0.05) >= 1.01);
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
        assert_eq!(block_standard_error(&copies, 2), 0.0);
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
