//! Reversible rate estimates against closed forms, the conditions of the
//! maximum, an independent dense fit, and sampled trajectories.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rgflux::FluxError;
use rgflux::network::{
    NetworkConfig, RateEdge, RateTableConfig, ReversibleFit, StateKind, build_rate_table,
    fit_reversible_counts, fit_reversible_rates,
};
use rgsafemath_core::erfc_certified;

/// Energies in units of the thermal energy.
fn unit() -> NetworkConfig {
    NetworkConfig::default().with_temperature(1.0)
}

fn assert_close(got: f64, expected: f64, relative: f64, what: &str) {
    assert!(
        (got - expected).abs() <= relative * expected.abs(),
        "{what}: {got:e} against {expected:e}"
    );
}

fn find(fit: &ReversibleFit, from: usize, to: usize) -> &RateEdge {
    fit.edges
        .iter()
        .find(|edge| (edge.from, edge.to) == (from, to))
        .expect("a fitted edge")
}

fn edge(from: usize, to: usize, rate: f64) -> RateEdge {
    RateEdge::new(from, to, rate).expect("valid rate")
}

fn sampled(from: usize, to: usize, rate: f64, log_error: f64) -> RateEdge {
    edge(from, to, rate)
        .with_log_error(log_error)
        .expect("valid error")
}

/// Inverse of a symmetric positive definite matrix.
fn inverse(mut a: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut b: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    for k in 0..n {
        let pivot = a[k][k];
        for j in 0..n {
            a[k][j] /= pivot;
            b[k][j] /= pivot;
        }
        for i in (0..n).filter(|&i| i != k) {
            let factor = a[i][k];
            for j in 0..n {
                a[i][j] -= factor * a[k][j];
                b[i][j] -= factor * b[k][j];
            }
        }
    }
    b
}

/// Rates in detailed balance written as `ln k_ij = f_ij - ln p_i` with
/// `p_0 = 1`: one free flux per pair and one free population per state.
struct LogLinear {
    n: usize,
    pairs: Vec<(usize, usize)>,
}

impl LogLinear {
    /// Coefficients of `ln k` for the channel `from -> to`.
    fn row(&self, from: usize, to: usize) -> Vec<f64> {
        let mut row = vec![0.0; self.pairs.len() + self.n - 1];
        let key = (from.min(to), from.max(to));
        let at = self.pairs.iter().position(|&pair| pair == key);
        row[at.expect("a pair")] = 1.0;
        if from > 0 {
            row[self.pairs.len() + from - 1] = -1.0;
        }
        row
    }

    /// Covariance of the parameters for the information `w` per channel.
    fn covariance(&self, information: &[(usize, usize, f64)]) -> Vec<Vec<f64>> {
        let size = self.pairs.len() + self.n - 1;
        let mut matrix = vec![vec![0.0; size]; size];
        for &(from, to, weight) in information {
            let row = self.row(from, to);
            for i in 0..size {
                for j in 0..size {
                    matrix[i][j] += weight * row[i] * row[j];
                }
            }
        }
        inverse(matrix)
    }

    fn variance(&self, covariance: &[Vec<f64>], from: usize, to: usize) -> f64 {
        let row = self.row(from, to);
        let mut sum = 0.0;
        for (i, a) in row.iter().enumerate() {
            for (j, b) in row.iter().enumerate() {
                sum += a * b * covariance[i][j];
            }
        }
        sum
    }

    /// Variance of `ln(p_i / p_j)`.
    fn population_variance(&self, covariance: &[Vec<f64>], i: usize, j: usize) -> f64 {
        let at = |state: usize| (state > 0).then(|| self.pairs.len() + state - 1);
        let entry = |a: Option<usize>, b: Option<usize>| match (a, b) {
            (Some(a), Some(b)) => covariance[a][b],
            _ => 0.0,
        };
        entry(at(i), at(i)) + entry(at(j), at(j)) - 2.0 * entry(at(i), at(j))
    }
}

/// Four states, five pairs, two independent cycles.
const POPULATIONS: [f64; 4] = [0.5, 0.25, 0.15, 0.1];
const FLUXES: [(usize, usize, f64); 5] = [
    (0, 1, 1.0),
    (0, 2, 0.5),
    (1, 2, 0.8),
    (1, 3, 0.3),
    (2, 3, 0.6),
];
const CYCLES: usize = 2;

fn model() -> LogLinear {
    LogLinear {
        n: 4,
        pairs: FLUXES.iter().map(|&(i, j, _)| (i, j)).collect(),
    }
}

fn reversible_rates() -> Vec<RateEdge> {
    FLUXES
        .iter()
        .flat_map(|&(i, j, flux)| {
            [
                edge(i, j, flux / POPULATIONS[i]),
                edge(j, i, flux / POPULATIONS[j]),
            ]
        })
        .collect()
}

/// Residence times and jump counts of one trajectory of fixed length.
fn observe(edges: &[RateEdge], duration: f64, seed: u64) -> (Vec<f64>, Vec<(usize, usize, f64)>) {
    let table = build_rate_table(4, edges, &NetworkConfig::default()).expect("valid network");
    let config = RateTableConfig::default()
        .with_max_steps(usize::MAX)
        .with_seed(seed);
    let mut times = vec![0.0; 4];
    let mut counts = [[0_u32; 4]; 4];
    let mut clock = 0.0;
    for jump in table.walk(0, &config).expect("walk") {
        times[jump.from] += jump.residence_time.min(duration - clock);
        clock += jump.residence_time;
        if clock >= duration {
            break;
        }
        counts[jump.from][jump.to] += 1;
    }
    let mut list = Vec::new();
    for (from, row) in counts.iter().enumerate() {
        for (to, &count) in row.iter().enumerate().filter(|&(_, &count)| count > 0) {
            list.push((from, to, f64::from(count)));
        }
    }
    (times, list)
}

/// Largest gap between the empirical distribution of `values` and the
/// uniform one, and the gap that is exceeded with probability `1e-7`
/// (Massart 1990).
fn uniform_gap(mut values: Vec<f64>) -> (f64, f64) {
    values.sort_by(f64::total_cmp);
    let n = values.len() as f64;
    let gap = values
        .iter()
        .enumerate()
        .fold(0.0_f64, |gap, (rank, &value)| {
            gap.max((value - rank as f64 / n).abs())
                .max((value - (rank as f64 + 1.0) / n).abs())
        });
    (gap, ((2.0_f64 / 1.0e-7).ln() / (2.0 * n)).sqrt())
}

#[test]
fn two_states_keep_their_observed_rates() {
    // Without a cycle detailed balance is no constraint.
    let fit = fit_reversible_counts(&[3.0, 8.0], &[(0, 1, 40.0), (1, 0, 39.0)], &unit())
        .expect("connected");
    assert_close(find(&fit, 0, 1).rate, 40.0 / 3.0, 1.0e-14, "rate");
    assert_close(find(&fit, 1, 0).rate, 39.0 / 8.0, 1.0e-14, "rate");
    for (from, to, count) in [(0, 1, 40.0_f64), (1, 0, 39.0)] {
        let error = find(&fit, from, to).log_error.expect("an error");
        assert_close(error, count.sqrt().recip(), 1.0e-13, "error");
    }
    assert_eq!(fit.test.degrees_of_freedom, 0);
    assert_eq!(fit.test.p_value, None);
    assert!(fit.test.statistic.expect("a statistic") < 1.0e-12);
    // p_1 / p_0 = k_01 / k_10, so state 1 is the lower one.
    let expected = ((40.0 / 3.0) / (39.0 / 8.0_f64)).ln();
    assert_eq!(fit.free_energies[1], 0.0);
    assert_close(fit.free_energies[0], expected, 1.0e-13, "free energy");
    let errors = fit.free_energy_errors.expect("errors");
    assert_eq!(errors[1], 0.0);
    assert_close(
        errors[0],
        (1.0 / 40.0 + 1.0 / 39.0_f64).sqrt(),
        1.0e-13,
        "its error",
    );
}

#[test]
fn a_biased_cycle_matches_its_closed_form() {
    // a jumps along and b against each step of a symmetric cycle: the fit is
    // symmetric, k = (a + b) / 2T, and all of the bias is in the statistic.
    for (a, b, time) in [
        (70.0_f64, 30.0_f64, 2.0),
        (12.0, 11.0, 0.3),
        (5.0e5, 4.0e5, 1.0e-9),
    ] {
        let counts = [
            (0, 1, a),
            (1, 2, a),
            (2, 0, a),
            (1, 0, b),
            (2, 1, b),
            (0, 2, b),
        ];
        let fit = fit_reversible_counts(&[time; 3], &counts, &unit()).expect("connected");
        assert_eq!(fit.edges.len(), 6);
        for edge in &fit.edges {
            assert_close(edge.rate, (a + b) / (2.0 * time), 1.0e-13, "rate");
            let variance = edge.log_error.expect("an error").powi(2);
            assert_close(variance, 5.0 / (3.0 * (a + b)), 1.0e-13, "variance");
        }
        assert!(
            fit.free_energies
                .iter()
                .all(|energy| energy.abs() < 1.0e-13)
        );
        let mean = 0.5 * (a + b);
        let statistic = 6.0 * (a * (a / mean).ln() + b * (b / mean).ln());
        assert_close(
            fit.test.statistic.expect("statistic"),
            statistic,
            1.0e-9,
            "statistic",
        );
        assert_eq!(fit.test.degrees_of_freedom, 1);
        let p = erfc_certified((0.5 * statistic).sqrt());
        assert_close(
            fit.test.p_value.expect("p"),
            p,
            1.0e-9 * (1.0 + statistic),
            "p-value",
        );
        let shift = (mean / b).ln();
        assert_close(fit.test.largest_shift, shift, 1.0e-12, "shift");
        println!("a = {a}, b = {b}: G^2 = {statistic:.3}, p = {p:.2e}");
    }
}

#[test]
fn given_populations_combine_both_directions() {
    let energies = vec![0.0, 0.7, -0.4];
    let config = unit().with_free_energies(energies.clone());
    let times = [4.0, 1.5, 0.0];
    let counts = [(0, 1, 20.0), (1, 0, 22.0), (1, 2, 9.0)];
    let fit = fit_reversible_counts(&times, &counts, &config).expect("fit");
    let population = |state: usize| (-energies[state]).exp();
    for (i, j, both) in [(0, 1, 42.0), (1, 2, 9.0)] {
        // x = C / (T_i / p_i + T_j / p_j), in either direction.
        let flux = both / (times[i] / population(i) + times[j] / population(j));
        assert_close(find(&fit, i, j).rate, flux / population(i), 1.0e-14, "rate");
        assert_close(find(&fit, j, i).rate, flux / population(j), 1.0e-14, "rate");
        for (from, to) in [(i, j), (j, i)] {
            let error = find(&fit, from, to).log_error.expect("an error");
            assert_close(error, f64::sqrt(1.0 / both), 1.0e-14, "error");
        }
    }
    // State 2 was never occupied: its channel back is implied, and the pair
    // tests nothing.
    assert_eq!(fit.test.completed, 1);
    assert_eq!(fit.test.degrees_of_freedom, 1);
    assert_eq!(fit.free_energies, energies);
    assert_eq!(fit.free_energy_errors, None);
}

#[test]
fn a_count_fit_meets_the_conditions_of_the_maximum() {
    // ln k_ij = f_ij - ln p_i is a log-linear Poisson model. Its likelihood is
    // concave, and it is maximal where the jumps of every pair and the exits
    // of every state equal their expectation.
    let mut rng = StdRng::seed_from_u64(31);
    let model = model();
    for _ in 0..50 {
        let times: Vec<f64> = (0..4)
            .map(|_| 10.0_f64.powf(rng.random_range(-3.0..3.0)))
            .collect();
        let counts: Vec<(usize, usize, f64)> = FLUXES
            .iter()
            .flat_map(|&(i, j, _)| [(i, j), (j, i)])
            .map(|(i, j)| (i, j, f64::from(rng.random_range(1..2000_u32))))
            .collect();
        let fit = fit_reversible_counts(&times, &counts, &unit()).expect("connected");
        let expected = |i: usize, j: usize| find(&fit, i, j).rate * times[i];
        for &(i, j, _) in &FLUXES {
            let seen: f64 = counts
                .iter()
                .filter(|c| (c.0.min(c.1), c.0.max(c.1)) == (i, j))
                .map(|c| c.2)
                .sum();
            assert_close(
                expected(i, j) + expected(j, i),
                seen,
                1.0e-12,
                "jumps of a pair",
            );
            let gap = (find(&fit, i, j).rate / find(&fit, j, i).rate).ln()
                - (fit.free_energies[i] - fit.free_energies[j]);
            assert!(gap.abs() < 1.0e-12, "detailed balance: {gap:e}");
        }
        for state in 0..4 {
            let seen: f64 = counts.iter().filter(|c| c.0 == state).map(|c| c.2).sum();
            let fitted: f64 = fit
                .edges
                .iter()
                .filter(|edge| edge.from == state)
                .map(|edge| expected(edge.from, edge.to))
                .sum();
            assert_close(fitted, seen, 1.0e-10, "exits of a state");
        }

        let information: Vec<(usize, usize, f64)> = fit
            .edges
            .iter()
            .map(|edge| (edge.from, edge.to, expected(edge.from, edge.to)))
            .collect();
        let covariance = model.covariance(&information);
        for edge in &fit.edges {
            let variance = edge.log_error.expect("an error").powi(2);
            let dense = model.variance(&covariance, edge.from, edge.to);
            assert_close(variance, dense, 1.0e-8, "variance of a rate");
        }
        let lowest = (0..4)
            .find(|&s| fit.free_energies[s] == 0.0)
            .expect("lowest");
        let errors = fit.free_energy_errors.as_ref().expect("errors");
        for state in (0..4).filter(|&state| state != lowest) {
            let dense = model.population_variance(&covariance, state, lowest);
            assert_close(
                errors[state].powi(2),
                dense,
                1.0e-8,
                "variance of a population",
            );
        }
    }
}

#[test]
fn weakly_connected_basins_converge() {
    // Two triangles joined by one bridge. A bridge closes no cycle, so its
    // two rates stay the observed ones however many jumps the basins hold.
    for internal in [1.0e3, 1.0e6, 1.0e9, 1.0e12] {
        let mut counts = vec![(2, 3, 3.0), (3, 2, 2.0)];
        for base in [0, 3] {
            for (k, bias) in [(0, 1.0), (1, 1.1), (2, 0.9)] {
                let (i, j) = (base + k, base + (k + 1) % 3);
                counts.push((i, j, internal * bias));
                counts.push((j, i, internal));
            }
        }
        let times = [1.0, 2.0, 4.0, 300.0, 200.0, 100.0];
        let fit = fit_reversible_counts(&times, &counts, &unit()).expect("connected");
        assert_close(find(&fit, 2, 3).rate, 3.0 / 4.0, 1.0e-6, "bridge");
        assert_close(find(&fit, 3, 2).rate, 2.0 / 300.0, 1.0e-6, "bridge");
        let error = find(&fit, 2, 3).log_error.expect("an error");
        assert_close(error, f64::sqrt(1.0 / 3.0), 1.0e-6, "its error");
        assert_eq!(fit.test.degrees_of_freedom, 2);
    }
}

#[test]
fn errors_and_test_of_a_count_fit_have_their_nominal_coverage() {
    let truth = reversible_rates();
    let (replicas, duration) = (400_u32, 2000.0);
    let mut squared = [0.0; 10];
    let mut energy = [0.0; 4];
    let mut p_values = Vec::new();
    let mut statistics = 0.0;
    let mut gain = 0.0;
    for seed in 0..replicas {
        let (times, counts) = observe(&truth, duration, u64::from(seed));
        let fit = fit_reversible_counts(&times, &counts, &unit()).expect("connected");
        for (sum, exact) in squared.iter_mut().zip(&truth) {
            let fitted = find(&fit, exact.from, exact.to);
            let error = fitted.log_error.expect("an error");
            *sum += ((fitted.rate / exact.rate).ln() / error).powi(2);
            let seen = counts
                .iter()
                .find(|c| (c.0, c.1) == (exact.from, exact.to))
                .expect("jumps");
            gain += error * error * seen.2;
        }
        let errors = fit.free_energy_errors.expect("errors");
        assert_eq!(errors[0], 0.0);
        for state in 1..4 {
            let exact = (POPULATIONS[0] / POPULATIONS[state]).ln();
            energy[state] += ((fit.free_energies[state] - exact) / errors[state]).powi(2);
        }
        assert_eq!(fit.test.degrees_of_freedom, CYCLES);
        statistics += fit.test.statistic.expect("statistic");
        p_values.push(fit.test.p_value.expect("p"));
    }
    let replicas = f64::from(replicas);
    // A mean of squared standard normals has the variance 2 / R. The counts
    // exceed 600, so the asymptotic errors are off by well under one percent.
    let allowed = 5.0 * (2.0 / replicas).sqrt();
    for sum in squared.iter().chain(&energy[1..]) {
        let mean = sum / replicas;
        assert!((mean - 1.0).abs() < allowed, "squared deviation {mean}");
    }
    let mean = statistics / replicas;
    let spread = (2.0 * CYCLES as f64 / replicas).sqrt();
    assert!(
        (mean - CYCLES as f64).abs() < 5.0 * spread,
        "statistic {mean}"
    );
    let (gap, bound) = uniform_gap(p_values);
    let gain = gain / (10.0 * replicas);
    println!("mean statistic {mean:.3} for {CYCLES} constraints, p-values within {gap:.3}");
    println!("variance of ln k relative to the single counts: {gain:.3}");
    assert!(gap < bound, "{gap} against {bound}");
    // Ten counts determine eight parameters, so the variances relative to the
    // single counts average 8 / 10 when they are weighted by the counts.
    assert!((gain - 0.8).abs() < 0.02, "{gain}");
}

#[test]
fn a_driven_cycle_is_flagged() {
    let mut driven = reversible_rates();
    // 0 -> 1 twice as fast: the cycles through that pair carry a current.
    driven[0].rate *= 2.0;
    let (times, counts) = observe(&driven, 2000.0, 9);
    let fit = fit_reversible_counts(&times, &counts, &unit()).expect("connected");
    let p = fit.test.p_value.expect("p");
    println!("driven: statistic {:?}, p {p:.1e}", fit.test.statistic);
    assert!(p < 1.0e-12, "{p}");
}

#[test]
fn a_rate_fit_is_the_weighted_projection() {
    // One cycle with equal errors: its affinity spreads over six logarithms.
    let affinity = 0.3_f64;
    let edges = [
        sampled(0, 1, 2.0 * affinity.exp(), 0.1),
        sampled(1, 0, 1.0, 0.1),
        sampled(1, 2, 3.0, 0.1),
        sampled(2, 1, 1.5, 0.1),
        sampled(2, 0, 1.0, 0.1),
        sampled(0, 2, 4.0, 0.1),
    ];
    let fit = fit_reversible_rates(3, &edges, &unit()).expect("connected");
    for (given, sign) in edges.iter().zip([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]) {
        let fitted = find(&fit, given.from, given.to);
        let shift = (fitted.rate / given.rate).ln();
        assert!((shift - sign * affinity / 6.0).abs() < 1.0e-14, "{shift}");
        // One of six directions is fixed by the constraint.
        let variance = fitted.log_error.expect("an error").powi(2);
        assert_close(variance, 0.01 * 5.0 / 6.0, 1.0e-13, "variance");
    }
    assert_eq!(fit.test.degrees_of_freedom, 1);
    let statistic = affinity * affinity / 0.06;
    assert_close(
        fit.test.statistic.expect("statistic"),
        statistic,
        1.0e-12,
        "statistic",
    );

    // Unequal errors, against the normal equations of the log-linear model.
    let mut rng = StdRng::seed_from_u64(41);
    let model = model();
    for _ in 0..50 {
        let edges: Vec<RateEdge> = reversible_rates()
            .iter()
            .map(|exact| {
                let error = 10.0_f64.powf(rng.random_range(-2.0..0.0));
                let rate = exact.rate * (error * rng.random_range(-2.0..2.0)).exp();
                sampled(exact.from, exact.to, rate, error)
            })
            .collect();
        let fit = fit_reversible_rates(4, &edges, &unit()).expect("connected");
        let weight = |edge: &RateEdge| edge.log_error.expect("an error").powi(-2);
        let information: Vec<_> = edges.iter().map(|e| (e.from, e.to, weight(e))).collect();
        let covariance = model.covariance(&information);
        let mut right = vec![0.0; covariance.len()];
        for edge in &edges {
            for (sum, x) in right.iter_mut().zip(model.row(edge.from, edge.to)) {
                *sum += x * weight(edge) * edge.rate.ln();
            }
        }
        let parameters: Vec<f64> = covariance
            .iter()
            .map(|row| row.iter().zip(&right).map(|(a, b)| a * b).sum())
            .collect();
        for edge in &fit.edges {
            let row = model.row(edge.from, edge.to);
            let dense: f64 = row.iter().zip(&parameters).map(|(a, b)| a * b).sum();
            assert!(
                (edge.rate.ln() - dense).abs() < 1.0e-9,
                "{} against {dense}",
                edge.rate.ln()
            );
            let variance = edge.log_error.expect("an error").powi(2);
            let dense = model.variance(&covariance, edge.from, edge.to);
            assert_close(variance, dense, 1.0e-8, "variance of a rate");
        }
        let lowest = (0..4)
            .find(|&s| fit.free_energies[s] == 0.0)
            .expect("lowest");
        let errors = fit.free_energy_errors.as_ref().expect("errors");
        for state in (0..4).filter(|&state| state != lowest) {
            let dense = model.population_variance(&covariance, state, lowest);
            assert_close(
                errors[state].powi(2),
                dense,
                1.0e-8,
                "variance of a population",
            );
        }
    }
}

#[test]
fn errors_and_test_of_a_rate_fit_have_their_nominal_coverage() {
    let truth = reversible_rates();
    let errors = [0.05, 0.3, 0.1, 0.1, 0.02, 0.4, 0.25, 0.08, 0.15, 0.15];
    let mut rng = StdRng::seed_from_u64(53);
    let mut normal = move || {
        let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
        radius * (std::f64::consts::TAU * rng.random::<f64>()).cos()
    };
    let replicas = 2000;
    let mut squared = [0.0; 10];
    let mut p_values = Vec::new();
    for _ in 0..replicas {
        let edges: Vec<RateEdge> = truth
            .iter()
            .zip(errors)
            .map(|(e, error)| sampled(e.from, e.to, e.rate * (error * normal()).exp(), error))
            .collect();
        let fit = fit_reversible_rates(4, &edges, &unit()).expect("connected");
        assert_eq!(fit.test.degrees_of_freedom, CYCLES);
        p_values.push(fit.test.p_value.expect("p"));
        for (sum, exact) in squared.iter_mut().zip(&truth) {
            let fitted = find(&fit, exact.from, exact.to);
            let error = fitted.log_error.expect("an error");
            *sum += ((fitted.rate / exact.rate).ln() / error).powi(2);
        }
    }
    // The model is linear and Gaussian, so both laws are exact.
    let allowed = 5.0 * (2.0 / f64::from(replicas)).sqrt();
    for sum in squared {
        let mean = sum / f64::from(replicas);
        assert!((mean - 1.0).abs() < allowed, "squared deviation {mean}");
    }
    let (gap, bound) = uniform_gap(p_values);
    println!("p-values within {gap:.3} of the uniform law, bound {bound:.3}");
    assert!(gap < bound, "{gap} against {bound}");
}

#[test]
fn a_table_with_free_energies_is_in_detailed_balance() {
    let energies = vec![0.0, 0.4, 1.3, 2.0];
    let thermal = 0.025;
    let config = NetworkConfig::default()
        .with_temperature(290.0)
        .with_boltzmann(thermal / 290.0)
        .with_free_energies(energies.iter().map(|e| e * thermal).collect::<Vec<_>>());
    let mut rng = StdRng::seed_from_u64(61);
    let edges: Vec<RateEdge> = reversible_rates()
        .iter()
        .map(|e| edge(e.from, e.to, e.rate * rng.random_range(0.5..2.0)))
        .collect();
    let table = build_rate_table(4, &edges, &config).expect("table");
    let partition: f64 = energies.iter().map(|e| (-e).exp()).sum();
    for &(i, j, _) in &FLUXES {
        let ratio = (energies[i] - energies[j]).exp();
        assert_close(table.rate(i, j) / table.rate(j, i), ratio, 1.0e-13, "ratio");
        // Without errors the geometric mean of the two fluxes is kept.
        let given = |from: usize, to: usize| {
            let found = edges.iter().find(|e| (e.from, e.to) == (from, to));
            found.expect("an edge").rate
        };
        let kept = table.rate(i, j) * table.rate(j, i) / (given(i, j) * given(j, i));
        assert_close(kept, 1.0, 1.0e-13, "geometric mean");
    }
    for (weight, energy) in table
        .stationary_distribution()
        .expect("one class")
        .iter()
        .zip(&energies)
    {
        assert_close(*weight, (-energy).exp() / partition, 1.0e-12, "population");
    }
    let test = table.balance().expect("a test");
    assert_eq!(
        (test.statistic, test.p_value, test.completed),
        (None, None, 0)
    );
    assert_eq!(test.degrees_of_freedom, FLUXES.len());

    let free = build_rate_table(4, &edges, &config.with_enforce_detailed_balance(false));
    let free = free.expect("table");
    assert_eq!(free.balance(), None);
    assert!(edges.iter().all(|e| free.rate(e.from, e.to) == e.rate));
}

#[test]
fn the_less_certain_direction_gives_way() {
    let config = unit().with_free_energies(vec![0.0, 1.0]);
    // Detailed balance asks for k_01 = k_10 / e. Here it is off by e^0.5.
    let forward = (-0.5_f64).exp();
    let fit = |forward_error: f64, backward_error: f64| {
        let edges = [
            sampled(0, 1, forward, forward_error),
            sampled(1, 0, 1.0, backward_error),
        ];
        fit_reversible_rates(2, &edges, &config).expect("fit")
    };
    let even = fit(0.2, 0.2);
    assert_close(
        find(&even, 0, 1).rate,
        forward * (-0.25_f64).exp(),
        1.0e-14,
        "even",
    );
    assert_close(find(&even, 1, 0).rate, 0.25_f64.exp(), 1.0e-14, "even");
    let skewed = fit(0.4, 0.2);
    // Variances 0.16 and 0.04 split the violation 4 to 1.
    assert_close(
        find(&skewed, 0, 1).rate,
        forward * (-0.4_f64).exp(),
        1.0e-14,
        "skewed",
    );
    assert_close(find(&skewed, 1, 0).rate, 0.1_f64.exp(), 1.0e-14, "skewed");
    let error = find(&skewed, 0, 1).log_error.expect("an error");
    assert_close(error * error, 0.16 * 0.04 / 0.2, 1.0e-13, "variance");
    assert_close(
        skewed.test.statistic.expect("statistic"),
        0.25 / 0.2,
        1.0e-13,
        "statistic",
    );
    // An exact direction stays.
    let exact = fit(0.0, 0.2);
    assert_eq!(find(&exact, 0, 1).rate, forward);
    assert_eq!(find(&exact, 0, 1).log_error, Some(0.0));
    let both = [sampled(0, 1, 1.0, 0.0), sampled(1, 0, 1.0, 0.0)];
    fit_reversible_rates(2, &both, &config).expect_err("two exact rates");
    let mixed = [sampled(0, 1, 1.0, 0.1), edge(1, 0, 1.0)];
    fit_reversible_rates(2, &mixed, &config).expect_err("one error only");
    // Parallel channels add up, and so do their errors.
    let parallel = [
        sampled(0, 1, 1.0, 0.1),
        sampled(0, 1, 3.0, 0.2),
        sampled(1, 0, 1.0, 1.0e6),
    ];
    let fit = fit_reversible_rates(2, &parallel, &config).expect("fit");
    let variance = find(&fit, 0, 1).log_error.expect("an error").powi(2);
    assert_close(
        variance,
        (0.1 * 0.1 + 0.6 * 0.6) / 16.0,
        1.0e-9,
        "parallel channels",
    );
}

#[test]
fn an_unmeasured_direction_follows_and_a_sink_stays_a_sink() {
    let config = unit().with_free_energies(vec![0.0, 2.0, f64::NEG_INFINITY]);
    let edges = [edge(0, 1, 0.3), edge(1, 2, 5.0)];
    let table = build_rate_table(3, &edges, &config).expect("table");
    assert_eq!(table.rate(0, 1), 0.3);
    assert_close(table.rate(1, 0), 0.3 * 2.0_f64.exp(), 1.0e-14, "completed");
    assert_eq!(table.rate(1, 2), 5.0);
    assert_eq!(table.kinds()[2], StateKind::Absorbing);
    assert_eq!(table.balance().expect("a test").completed, 1);

    let out_of_a_sink = [edge(2, 1, 1.0)];
    build_rate_table(3, &out_of_a_sink, &config).expect_err("a sink is never left");
    let out_of_a_sink = [edge(1, 2, 1.0), edge(2, 1, 1.0)];
    build_rate_table(3, &out_of_a_sink, &config).expect_err("a sink is never left");
    let sinks = unit().with_free_energies(vec![f64::NEG_INFINITY; 2]);
    build_rate_table(2, &[edge(0, 1, 1.0)], &sinks).expect_err("two sinks");
    // A reverse rate below the smallest double is an error, not a zero.
    let deep = unit().with_free_energies(vec![0.0, -2000.0]);
    build_rate_table(2, &[edge(0, 1, 1.0)], &deep).expect_err("underflow");
    build_rate_table(2, &[edge(1, 0, 1.0)], &deep).expect_err("overflow");

    let times = [1.0, 1.0, 0.0];
    let counts = [(0, 1, 4.0), (1, 2, 6.0)];
    let fit = fit_reversible_counts(&times, &counts, &config).expect("fit");
    // Every jump into the sink counts, and none comes back.
    assert_close(find(&fit, 1, 2).rate, 6.0, 1.0e-15, "into the sink");
    assert!(!fit.edges.iter().any(|edge| edge.from == 2));
}

#[test]
fn a_floor_removes_a_reversible_pair_as_a_whole() {
    let config = unit()
        .with_free_energies(vec![0.0, 10.0, 0.0])
        .with_min_rate(1.0e-2);
    // 0 -> 1 is slow, but it is the way out of state 0; 0 <-> 2 is slow both ways.
    let edges = [edge(0, 1, 1.0e-3), edge(0, 2, 5.0e-3)];
    let table = build_rate_table(3, &edges, &config).expect("table");
    assert_eq!(table.rate(0, 1), 1.0e-3);
    assert_close(
        table.rate(1, 0),
        1.0e-3 * 10.0_f64.exp(),
        1.0e-14,
        "fast return",
    );
    assert_eq!((table.rate(0, 2), table.rate(2, 0)), (0.0, 0.0));
    assert_eq!(table.pruned_rates(), &[5.0e-3, 0.0, 5.0e-3]);
    assert_eq!(table.kinds()[2], StateKind::Frozen);

    // Without detailed balance each channel stands on its own.
    let both = [edge(0, 1, 1.0e-3), edge(1, 0, 1.0)];
    let plain = unit().with_min_rate(1.0e-2);
    let table = build_rate_table(2, &both, &plain).expect("table");
    assert_eq!(table.kinds(), &[StateKind::Frozen, StateKind::Active]);
}

#[test]
fn data_that_cannot_fix_the_populations_are_refused() {
    // Pairs seen in one direction only say nothing about the populations.
    let error = fit_reversible_rates(
        3,
        &[edge(0, 1, 1.0), edge(1, 0, 1.0), edge(1, 2, 1.0)],
        &unit(),
    )
    .expect_err("one-way pair");
    assert!(
        matches!(error, FluxError::NotConnected { parts: 2, .. }),
        "{error}"
    );
    let error = fit_reversible_counts(&[1.0; 3], &[(0, 1, 5.0), (1, 0, 5.0), (1, 2, 1.0)], &unit())
        .expect_err("no way back");
    assert!(
        matches!(error, FluxError::NotConnected { parts: 2, .. }),
        "{error}"
    );
    // A one-way cycle connects the states: the counts bound every ratio.
    let ring = [(0, 1, 5.0), (1, 2, 5.0), (2, 0, 5.0)];
    let fit = fit_reversible_counts(&[1.0; 3], &ring, &unit()).expect("strongly connected");
    assert_eq!(fit.test.completed, 3);
    assert_close(
        find(&fit, 0, 1).rate,
        2.5,
        1.0e-13,
        "half of the jumps each way",
    );

    let missing_time = fit_reversible_counts(&[1.0, 0.0], &[(0, 1, 1.0), (1, 0, 1.0)], &unit());
    missing_time.expect_err("jumps without residence time");
    fit_reversible_counts(&[-1.0, 1.0], &[(0, 1, 1.0)], &unit()).expect_err("negative time");
    let error = fit_reversible_counts(&[1.0; 2], &[(0, 1, 1.0), (1, 0, -1.0)], &unit())
        .expect_err("negative count");
    assert!(
        matches!(error, FluxError::InvalidEdge { index: 1, .. }),
        "{error}"
    );
    RateEdge::new(0, 1, 1.0)
        .expect("valid")
        .with_log_error(-0.1)
        .expect_err("negative error");
    RateEdge::new(0, 1, 1.0)
        .expect("valid")
        .with_log_error(f64::NAN)
        .expect_err("undefined error");
}
