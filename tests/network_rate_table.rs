//! Event tables against exact arithmetic, closed forms, and the Markov chain
//! tree theorem.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rgflux::FluxError;
use rgflux::network::{
    NetworkConfig, RateEdge, RateTable, RateTableConfig, StateKind, WalkEnd, build_rate_table,
};
use rgsafemath_core::exact_sum_f64;

/// Rounding unit.
const U: f64 = f64::EPSILON / 2.0;

/// Entrywise relative error of the elimination on `n` states (Alfa, Xue, and
/// Ye 2001).
fn elimination_bound(n: usize) -> f64 {
    let n = n as f64;
    2.0 / 3.0 * (2.0 * n + 5.0) * (n + 2.0) * (n + 3.0) * U
}

/// Deviation that the mean of `n` numbers in `[0, 1]`, or the largest gap of
/// an empirical distribution function of `n` numbers, exceeds with a
/// probability of at most `1e-7` (Hoeffding 1963; Massart 1990).
fn deviation(n: usize) -> f64 {
    ((2.0_f64 / 1.0e-7).ln() / (2.0 * n as f64)).sqrt()
}

fn table(n_states: usize, edges: &[(usize, usize, f64)]) -> RateTable {
    let edges: Vec<RateEdge> = edges
        .iter()
        .map(|&(from, to, rate)| RateEdge::new(from, to, rate).expect("valid rate"))
        .collect();
    build_rate_table(n_states, &edges, &NetworkConfig::default()).expect("valid network")
}

fn assert_close(got: f64, expected: f64, relative: f64, what: &str) {
    assert!(
        (got - expected).abs() <= relative * expected.abs(),
        "{what}: {got:e} against {expected:e}, relative {:e} > {relative:e}",
        (got / expected - 1.0).abs()
    );
}

/// Gaussian elimination with partial pivoting.
fn dense_solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for k in 0..n {
        let pivot = (k..n)
            .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
            .expect("a row is left");
        a.swap(k, pivot);
        b.swap(k, pivot);
        for i in k + 1..n {
            let factor = a[i][k] / a[k][k];
            let (upper, lower) = a.split_at_mut(i);
            for (entry, &above) in lower[0][k..].iter_mut().zip(&upper[k][k..]) {
                *entry -= factor * above;
            }
            b[i] -= factor * b[k];
        }
    }
    for k in (0..n).rev() {
        let known: f64 = (k + 1..n).map(|j| a[k][j] * b[j]).sum();
        b[k] = (b[k] - known) / a[k][k];
    }
    b
}

/// `-Q` on the states of `open`, with the escape rates on the diagonal.
fn assembled(table: &RateTable, open: &[usize]) -> Vec<Vec<f64>> {
    open.iter()
        .map(|&i| {
            open.iter()
                .map(|&j| {
                    if i == j {
                        table.escape_rates()[i]
                    } else {
                        -table.rate(i, j)
                    }
                })
                .collect()
        })
        .collect()
}

/// Every way to give each state of `movers` one of its channels so that no
/// cycle closes, as `(product of the rates, where each state ends up)`.
///
/// The sums of these products over all choices with a given property are the
/// numerators and denominators of the exact solutions (Markov chain tree
/// theorem and its all-minors form). They hold positive terms only.
fn forests(table: &RateTable, movers: &[usize]) -> Vec<(f64, Vec<usize>)> {
    let n = table.n_states();
    let channels: Vec<Vec<(usize, f64)>> = movers
        .iter()
        .map(|&state| table.channels(state).collect())
        .collect();
    let mut found = Vec::new();
    let mut choice = vec![0; movers.len()];
    if channels.iter().any(Vec::is_empty) {
        return found;
    }
    loop {
        let mut next: Vec<usize> = (0..n).collect();
        let mut weight = 1.0;
        for ((&state, &pick), channels) in movers.iter().zip(&choice).zip(&channels) {
            next[state] = channels[pick].0;
            weight *= channels[pick].1;
        }
        // n steps reach the end of every path; a cycle never rests.
        let end: Vec<usize> = (0..n)
            .map(|start| (0..n).fold(start, |state, _| next[state]))
            .collect();
        if end.iter().all(|&state| next[state] == state) {
            found.push((weight, end));
        }
        let Some(at) = (0..movers.len()).find(|&at| choice[at] + 1 < channels[at].len()) else {
            return found;
        };
        choice[at] += 1;
        choice[..at].fill(0);
    }
}

fn total(forests: &[(f64, Vec<usize>)], keep: impl Fn(&[usize]) -> bool) -> f64 {
    let kept: Vec<f64> = forests
        .iter()
        .filter(|(_, end)| keep(end))
        .map(|&(weight, _)| weight)
        .collect();
    exact_sum_f64(&kept)
}

/// Connected network of `n` states with rates over thirty decades.
fn wide_network(n: usize, rng: &mut StdRng) -> RateTable {
    let rate = |rng: &mut StdRng| 10.0_f64.powf(rng.random_range(-15.0..15.0));
    let mut edges = Vec::new();
    for i in 0..n {
        edges.push((i, (i + 1) % n, rate(rng)));
        for j in 0..n {
            if j != i && j != (i + 1) % n && rng.random_bool(0.6) {
                edges.push((i, j, rate(rng)));
            }
        }
    }
    table(n, &edges)
}

#[test]
fn a_bad_edge_is_named_with_its_position() {
    let good = RateEdge::new(0, 1, 1.0).expect("valid");
    let mut negative = good.clone();
    negative.rate = -1.0;
    let mut undefined = good.clone();
    undefined.rate = f64::NAN;
    for (bad, words) in [
        (RateEdge::new(0, 2, 1.0).expect("valid rate"), "outside"),
        (RateEdge::new(7, 1, 1.0).expect("valid rate"), "outside"),
        (RateEdge::new(1, 1, 1.0).expect("valid rate"), "itself"),
        (negative, "non-negative"),
        (undefined, "finite"),
    ] {
        let edges = [good.clone(), bad.clone()];
        let error = build_rate_table(2, &edges, &NetworkConfig::default()).expect_err("bad edge");
        assert!(
            matches!(error, FluxError::InvalidEdge { index: 1, from, to, .. }
                if from == bad.from && to == bad.to),
            "{error}"
        );
        assert!(error.to_string().contains(words), "{error}");
    }
}

#[test]
fn bad_configurations_are_refused() {
    let edge = [RateEdge::new(0, 1, 1.0).expect("valid")];
    let base = NetworkConfig::default();
    for config in [
        base.clone().with_temperature(0.0),
        base.clone().with_temperature(f64::NAN),
        base.clone().with_boltzmann(-1.0),
        base.clone().with_min_rate(-1.0),
        base.clone().with_min_rate(f64::INFINITY),
        base.clone().with_free_energies(vec![0.0]),
        base.clone().with_free_energies(vec![0.0, f64::NAN]),
        base.clone().with_free_energies(vec![0.0, f64::INFINITY]),
    ] {
        build_rate_table(2, &edge, &config).expect_err("bad configuration");
    }
    assert!(matches!(
        build_rate_table(0, &[], &base),
        Err(FluxError::EmptyInput(_))
    ));
    // Each rate is finite and their sum is not.
    let huge = [
        RateEdge::new(0, 1, f64::MAX).expect("valid"),
        RateEdge::new(0, 2, f64::MAX).expect("valid"),
    ];
    assert!(matches!(
        build_rate_table(3, &huge, &base),
        Err(FluxError::NonFinite("escape rate of a state"))
    ));
}

#[test]
fn parallel_channels_add_up_in_any_order() {
    // In this order a plain sum loses both ones: 2^53 + 1 is a tie.
    let large = f64::powi(2.0, 53);
    let edges = [
        (0, 1, large),
        (0, 1, 1.0),
        (0, 1, 1.0),
        (0, 2, 3.0),
        (1, 0, 0.0),
    ];
    assert_eq!(edges[..3].iter().fold(0.0, |s, e| s + e.2), large);
    let first = table(3, &edges);
    assert_eq!(first.rate(0, 1), large + 2.0);
    assert_eq!(first.targets(), &[2, 1]);
    // An edge of rate zero is not a channel.
    assert_eq!(first.kinds()[1], StateKind::Absorbing);

    let mut reversed = edges;
    reversed.reverse();
    assert_eq!(first, table(3, &reversed));
}

#[test]
fn a_state_without_channels_says_why() {
    let edges = [
        RateEdge::new(0, 1, 5.0).expect("valid"),
        RateEdge::new(0, 2, 1.0e-3).expect("valid"),
        RateEdge::new(2, 0, 1.0e-4).expect("valid"),
        RateEdge::new(2, 1, 2.0e-4).expect("valid"),
    ];
    let config = NetworkConfig::default().with_min_rate(1.0e-3);
    let table = build_rate_table(4, &edges, &config).expect("valid network");
    assert_eq!(
        table.kinds(),
        &[
            StateKind::Active,
            StateKind::Absorbing,
            StateKind::Frozen,
            StateKind::Isolated
        ]
    );
    // The floor itself is not below the floor.
    assert_eq!(table.rate(0, 2), 1.0e-3);
    assert_eq!(table.escape_rates()[2], 0.0);
    assert_eq!(table.pruned_rates(), &[0.0, 0.0, 1.0e-4 + 2.0e-4, 0.0]);
    assert_eq!(table.smallest_probability(2), None);
    assert_eq!(table.select(2, 0.5).expect("valid draw"), None);
    assert_eq!(table.residence_time(2, 0.5).expect("valid draw"), None);

    let mut walk = table.walk(2, &RateTableConfig::default()).expect("walk");
    assert_eq!(walk.run_until(|state| state == 1), WalkEnd::Trapped);
    assert_eq!((walk.state(), walk.jumps(), walk.elapsed()), (2, 0, 0.0));
}

#[test]
fn a_rare_channel_keeps_its_share_of_the_table() {
    let large = f64::powi(2.0, 70);
    let table = table(5, &[(0, 1, large), (0, 2, 1.0), (0, 3, 2.0), (0, 4, 4.0)]);
    // In descending order every sum is 2^70 and three channels have no width.
    assert_eq!(table.cumulative(), &[1.0, 3.0, 7.0, large]);
    assert_eq!(table.targets(), &[2, 3, 4, 1]);
    assert_eq!(table.smallest_probability(0), Some(1.0 / large));
    for (u, target) in [
        (0.0, 2),
        (0.5 / large, 2),
        (1.0 / large, 3),
        (3.0 / large, 4),
        (6.9 / large, 4),
        (7.0 / large, 1),
        (1.0 - U, 1),
    ] {
        assert_eq!(
            table.select(0, u).expect("valid draw"),
            Some(target),
            "{u:e}"
        );
    }
    for u in [-0.1, 1.0, f64::NAN] {
        table.select(0, u).expect_err("not in [0, 1)");
        table.residence_time(0, u).expect_err("not in [0, 1)");
    }
    table.select(5, 0.5).expect_err("no such state");
}

/// Smallest double at which the draw passes the first `m` channels.
fn threshold(table: &RateTable, position: &[usize], m: usize) -> f64 {
    let (mut below, mut above) = (0.0_f64.to_bits(), 1.0_f64.to_bits());
    while above - below > 1 {
        let middle = below + (above - below) / 2;
        let target = table
            .select(0, f64::from_bits(middle))
            .expect("valid draw")
            .expect("a channel");
        if position[target] >= m {
            above = middle;
        } else {
            below = middle;
        }
    }
    f64::from_bits(above)
}

#[test]
fn every_channel_has_its_probability_within_the_stated_bound() {
    // A uniform number truncated to 53 significant bits lies below a double X
    // with probability X exactly, so the thresholds of the draw are the
    // probabilities a walk realizes. No frequency test can see p = 1e-30.
    let mut rng = StdRng::seed_from_u64(11);
    let mut rarest = 1.0_f64;
    let mut worst = 0.0_f64;
    for _ in 0..200 {
        let channels = rng.random_range(1..=40);
        let edges: Vec<(usize, usize, f64)> = (1..=channels)
            .map(|to| (0, to, 10.0_f64.powf(rng.random_range(-15.0..15.0))))
            .collect();
        let table = table(channels + 1, &edges);
        let rates: Vec<f64> = edges.iter().map(|edge| edge.2).collect();
        assert_eq!(table.escape_rates()[0], exact_sum_f64(&rates));
        assert!(table.cumulative().windows(2).all(|pair| pair[0] < pair[1]));

        let mut position = vec![usize::MAX; channels + 1];
        for (at, &target) in table.targets().iter().enumerate() {
            position[target] = at;
        }
        let bound = table.probability_error_bound(0);
        assert_eq!(bound, 8.0 * channels as f64 * U);
        let mut start = 0.0;
        for (m, (_, rate)) in table.channels(0).enumerate() {
            let end = threshold(&table, &position, m + 1);
            let width = exact_sum_f64(&[end, -start]);
            let probability = rate / table.escape_rates()[0];
            assert_close(width, probability, bound, "probability");
            worst = worst.max((width / probability - 1.0).abs() / U);
            rarest = rarest.min(probability);
            start = end;
        }
        assert_eq!(start, 1.0);
    }
    println!("rarest channel {rarest:e}, largest error {worst:.1} u");
    assert!(rarest < 1.0e-28);
}

#[test]
fn walks_choose_channels_and_times_with_the_right_law() {
    // Every state leads back to state 0, whose events are the sample.
    let rates = [0.3, 2.0, 0.05, 1.1];
    let mut edges: Vec<(usize, usize, f64)> = (0..4).map(|k| (0, k + 1, rates[k])).collect();
    edges.extend((1..5).map(|state| (state, 0, 1.0e3)));
    let table = table(5, &edges);
    let escape: f64 = rates.iter().sum();

    let draws = 400_000;
    let config = RateTableConfig::default()
        .with_max_steps(2 * draws)
        .with_seed(5);
    let mut hits = [0_usize; 5];
    let mut times = Vec::with_capacity(draws);
    for jump in table
        .walk(0, &config)
        .expect("walk")
        .filter(|j| j.from == 0)
    {
        hits[jump.to] += 1;
        times.push(jump.residence_time);
    }
    assert_eq!(times.len(), draws);
    for (k, rate) in rates.iter().enumerate() {
        let gap = hits[k + 1] as f64 / draws as f64 - rate / escape;
        assert!(gap.abs() < deviation(draws), "channel {k}: {gap:e}");
    }
    times.sort_by(f64::total_cmp);
    let gap = times.iter().enumerate().fold(0.0_f64, |gap, (rank, time)| {
        let law = -(-escape * time).exp_m1();
        let (below, above) = (rank as f64 / draws as f64, (rank + 1) as f64 / draws as f64);
        gap.max((law - below).abs()).max((law - above).abs())
    });
    println!("largest gap of the residence-time law {gap:.2e}");
    assert!(gap < deviation(draws), "{gap:e}");
    // The channel says nothing about the time: the two draws are independent.
    let mean = |wanted: usize| {
        let (sum, count) = table
            .walk(0, &config)
            .expect("walk")
            .filter(|j| j.from == 0 && j.to == wanted)
            .fold((0.0, 0), |(sum, n), j| (sum + j.residence_time, n + 1));
        (sum / f64::from(count), f64::from(count))
    };
    for target in 1..5 {
        let (mean, count) = mean(target);
        // The standard deviation of an exponential time is its mean.
        assert!(
            (mean * escape - 1.0).abs() < 5.5 / count.sqrt(),
            "{target}: {mean}"
        );
    }
}

#[test]
fn a_walk_repeats_with_its_seed_and_stops_at_its_limit() {
    let table = table(3, &[(0, 1, 1.0), (1, 0, 2.0), (1, 2, 1.0), (2, 0, 1.0)]);
    let config = RateTableConfig::default().with_max_steps(50).with_seed(3);
    let run =
        |config: &RateTableConfig| -> Vec<_> { table.walk(0, config).expect("walk").collect() };
    let first = run(&config);
    assert_eq!(first.len(), 50);
    assert_eq!(first, run(&config));
    assert_ne!(first, run(&config.with_seed(4)));
    assert!(first.windows(2).all(|pair| pair[0].to == pair[1].from));

    let mut walk = table.walk(0, &config).expect("walk");
    assert_eq!(walk.run_until(|_| false), WalkEnd::StepLimit);
    assert_eq!(walk.jumps(), 50);
    let times: Vec<f64> = first.iter().map(|jump| jump.residence_time).collect();
    assert_close(
        walk.elapsed(),
        exact_sum_f64(&times),
        2.0 * U,
        "elapsed time",
    );
    let mut walk = table.walk(2, &config).expect("walk");
    assert_eq!(walk.run_until(|state| state == 2), WalkEnd::Reached);
    assert_eq!(walk.jumps(), 0);

    table.walk(3, &config).expect_err("no such state");
    table
        .walk(0, &config.with_max_steps(0))
        .expect_err("no steps");
}

#[test]
fn the_exported_generator_closes_exactly() {
    let mut rng = StdRng::seed_from_u64(23);
    let mut plain_misses = 0;
    for n in 2..30 {
        let table = wide_network(n, &mut rng);
        let generator = table.generator();
        assert_eq!(generator.offsets.len(), n + 1);
        assert_eq!(generator.columns.len(), table.rates().len() + n);
        let mut off_diagonal = Vec::new();
        for row in 0..n {
            let span = generator.offsets[row]..generator.offsets[row + 1];
            let columns = &generator.columns[span.clone()];
            let values = &generator.values[span];
            assert!(columns.windows(2).all(|pair| pair[0] < pair[1]));
            let at = columns.binary_search(&row).expect("a diagonal entry");
            let mut others = values.to_vec();
            let diagonal = others.remove(at);
            assert_eq!(exact_sum_f64(&others) + diagonal, 0.0);
            plain_misses += usize::from(others.iter().sum::<f64>() + diagonal != 0.0);
            for (&column, &value) in columns.iter().zip(values).filter(|&(&c, _)| c != row) {
                assert_eq!(value, table.rate(row, column));
                off_diagonal.push((row, column, value));
            }
        }
        assert_eq!(table.off_diagonal(), off_diagonal);
        let entries: Vec<_> = generator.triplets().filter(|&(i, j, _)| i != j).collect();
        assert_eq!(entries, off_diagonal);
    }
    // A diagonal from an ordinary sum would leave most of these rows open.
    assert!(plain_misses > 100, "{plain_misses}");
    // A sink has an explicit zero, not a negative one.
    let sink = table(2, &[(0, 1, 2.0)]).generator();
    assert_eq!(
        sink.triplets().collect::<Vec<_>>(),
        [(0, 0, -2.0), (0, 1, 2.0), (1, 1, 0.0)]
    );
    assert!(sink.values[2].is_sign_positive());
}

#[test]
fn birth_death_times_and_committors_match_their_sums() {
    // Up with rate p, down with rate q, reflecting at 0, absorbing at N.
    let ladder = |n: usize, p: f64, q: f64| {
        let mut edges: Vec<(usize, usize, f64)> = (0..n).map(|i| (i, i + 1, p)).collect();
        edges.extend((1..n).map(|i| (i, i - 1, q)));
        table(n + 1, &edges)
    };
    for (n, p, q) in [
        (10, 1.0e-3, 1.0),
        (10, 1.0, 1.0),
        (40, 1.0, 0.25),
        (25, 0.5, 3.0),
    ] {
        let table = ladder(n, p, q);
        let ratio = q / p;
        // t_i - t_{i+1} = (1/p) sum_{j <= i} (q/p)^j.
        let rise = |i: usize| (0..=i).map(|j| ratio.powi(j as i32)).sum::<f64>() / p;
        let times = table.mean_first_passage_times(&[n]).expect("times");
        for (start, &time) in times.iter().enumerate() {
            let exact: f64 = (start..n).map(rise).sum();
            assert_close(time, exact, elimination_bound(n), "first-passage time");
        }
        let committors = table.committors(&[0], &[n]).expect("committors");
        let climb = |i: usize| (0..i).map(|j| ratio.powi(j as i32)).sum::<f64>();
        for (start, &value) in committors.iter().enumerate() {
            assert_close(
                value,
                climb(start) / climb(n),
                elimination_bound(n),
                "committor",
            );
        }
    }

    // The deep ladder, whose slowest time is 1e30 times its fastest: the same
    // equations with the diagonal assembled have no correct digit left.
    let table = ladder(10, 1.0e-3, 1.0);
    let open: Vec<usize> = (0..10).collect();
    let plain = dense_solve(assembled(&table, &open), vec![1.0; 10])[0];
    let exact = table.mean_first_passage_times(&[10]).expect("times")[0];
    println!("deep ladder: {exact:e} by elimination, {plain:e} from the generator");
    assert!((plain / exact - 1.0).abs() > 0.5, "{plain:e}");
    assert!(plain < 0.0, "{plain:e}");
}

#[test]
fn a_superbasin_keeps_its_slow_exits() {
    // Two states exchange with rate f and leave slowly with e1 and e2.
    let (f, e1, e2) = (1.0e15, 1.0, 1.0e-5);
    let table = table(4, &[(0, 1, f), (1, 0, f), (0, 2, e1), (1, 3, e2)]);
    let delta = f * (e1 + e2) + e1 * e2;
    let times = table.mean_first_passage_times(&[2, 3]).expect("times");
    assert_close(
        times[0],
        (2.0 * f + e2) / delta,
        elimination_bound(2),
        "exit time",
    );
    assert_close(
        times[1],
        (2.0 * f + e1) / delta,
        elimination_bound(2),
        "exit time",
    );
    let through_e1 = table.committors(&[3], &[2]).expect("committors");
    let through_e2 = table.committors(&[2], &[3]).expect("committors");
    assert_close(
        through_e1[0],
        e1 * (f + e2) / delta,
        elimination_bound(2),
        "exit through e1",
    );
    assert_close(
        through_e2[0],
        f * e2 / delta,
        elimination_bound(2),
        "exit through e2",
    );

    // The diagonal f + e2 rounds to f, so the assembled generator has lost its
    // second exit and describes a chain with the exit time 2 / e1.
    assert_eq!(table.escape_rates()[1], f);
    let plain = dense_solve(assembled(&table, &[0, 1]), vec![1.0, 1.0])[0];
    println!(
        "superbasin: {} by elimination, {plain} from the generator",
        times[0]
    );
    assert_close(plain, 2.0 / e1, 1.0e-12, "chain without its second exit");
}

#[test]
fn random_networks_match_the_tree_theorem() {
    let mut rng = StdRng::seed_from_u64(99);
    let mut worst = 0.0_f64;
    for case in 0..240 {
        let n = 3 + case % 4;
        let table = wide_network(n, &mut rng);
        let goal = n - 1;
        let open: Vec<usize> = (0..goal).collect();
        let mut check = |got: f64, exact: f64, states: usize, what: &str| {
            assert_close(got, exact, elimination_bound(states), what);
            worst = worst.max((got / exact - 1.0).abs() / U);
        };

        // Time spent in j before the goal, summed over j.
        let all = total(&forests(&table, &open), |_| true);
        let times = table.mean_first_passage_times(&[goal]).expect("times");
        for &start in &open {
            let visits: Vec<f64> = open
                .iter()
                .map(|&j| {
                    let movers: Vec<usize> = open.iter().copied().filter(|&i| i != j).collect();
                    total(&forests(&table, &movers), |end| end[start] == j)
                })
                .collect();
            check(
                times[start],
                exact_sum_f64(&visits) / all,
                goal,
                "first-passage time",
            );
        }

        let inner: Vec<usize> = (1..goal).collect();
        let paths = forests(&table, &inner);
        let committors = table.committors(&[0], &[goal]).expect("committors");
        for &start in &inner {
            let reached = total(&paths, |end| end[start] == goal);
            if reached == 0.0 {
                assert_eq!(committors[start], 0.0);
            } else {
                check(
                    committors[start],
                    reached / total(&paths, |_| true),
                    goal,
                    "committor",
                );
            }
        }

        let trees: Vec<f64> = (0..n)
            .map(|root| {
                let movers: Vec<usize> = (0..n).filter(|&i| i != root).collect();
                total(&forests(&table, &movers), |_| true)
            })
            .collect();
        let weights = table.stationary_distribution().expect("stationary");
        for (&weight, tree) in weights.iter().zip(&trees) {
            check(weight, tree / exact_sum_f64(&trees), n, "stationary weight");
        }
    }
    println!("largest relative error {worst:.1} u");
}

/// Three states with rates in both directions, and the closed forms of the
/// spanning trees of a triangle.
struct Triangle {
    forward: [f64; 3],
    backward: [f64; 3],
}

impl Triangle {
    /// `forward[i]` leads from `i` to `i + 1`, `backward[i]` from `i` to `i - 1`.
    fn table(&self) -> RateTable {
        let edges: Vec<(usize, usize, f64)> = (0..3)
            .flat_map(|i| {
                [
                    (i, (i + 1) % 3, self.forward[i]),
                    (i, (i + 2) % 3, self.backward[i]),
                ]
            })
            .collect();
        table(3, &edges)
    }

    /// Sum over the three spanning trees directed towards `root`.
    fn tree(&self, root: usize) -> f64 {
        let (next, last) = ((root + 1) % 3, (root + 2) % 3);
        self.backward[next] * self.forward[last]
            + self.backward[next] * self.backward[last]
            + self.forward[next] * self.forward[last]
    }

    fn weight(&self, state: usize) -> f64 {
        self.tree(state) / (0..3).map(|root| self.tree(root)).sum::<f64>()
    }

    /// Net rate of the cycle `0 -> 1 -> 2 -> 0`.
    fn current(&self) -> f64 {
        self.weight(0) * self.forward[0] - self.weight(1) * self.backward[1]
    }
}

#[test]
fn a_three_state_cycle_matches_closed_forms_and_a_long_trajectory() {
    // Rates s_ij / p_i with a symmetric s, and the same with one driven step.
    let reversible = Triangle {
        forward: [1.5 / 0.5, 0.6 / 0.3, 0.9 / 0.2],
        backward: [0.9 / 0.5, 1.5 / 0.3, 0.6 / 0.2],
    };
    assert!(reversible.current().abs() < 1.0e-15);
    let mut driven = Triangle { ..reversible };
    driven.forward[0] *= 8.0;
    assert!(driven.current() > 0.5);

    for (triangle, seed) in [(reversible, 17), (driven, 18)] {
        let table = triangle.table();
        let weights = table.stationary_distribution().expect("stationary");
        for (state, &weight) in weights.iter().enumerate() {
            assert_close(
                weight,
                triangle.weight(state),
                elimination_bound(3),
                "weight",
            );
        }
        // t_i = (k_{j0} + k_{j i} + k_{i j}) / tree(0) for {i, j} = {1, 2}.
        let times = table.mean_first_passage_times(&[0]).expect("times");
        let swap = triangle.forward[1] + triangle.backward[2];
        let exact = [
            0.0,
            (triangle.forward[2] + swap) / triangle.tree(0),
            (triangle.backward[1] + swap) / triangle.tree(0),
        ];
        assert_close(times[1], exact[1], elimination_bound(2), "time from 1");
        assert_close(times[2], exact[2], elimination_bound(2), "time from 2");
        let committor = table.committors(&[0], &[2]).expect("committors")[1];
        let split = triangle.forward[1] / table.escape_rates()[1];
        assert_close(committor, split, elimination_bound(1), "committor");

        // Variance of the time average of each state's indicator f: twice the
        // integral of its autocovariance, 2 sum_j p_j f_j g_j with -Q g = f
        // (Whitt 1992). The constant in g drops out, so g_0 = 0.
        let spread: Vec<f64> = (0..3)
            .map(|state| {
                let f: Vec<f64> = (0..3)
                    .map(|j| f64::from(u8::from(j == state)) - weights[state])
                    .collect();
                let g = dense_solve(assembled(&table, &[1, 2]), vec![f[1], f[2]]);
                2.0 * (weights[1] * f[1] * g[0] + weights[2] * f[2] * g[1])
            })
            .collect();

        let duration = 2.0e5;
        let config = RateTableConfig::default()
            .with_max_steps(usize::MAX)
            .with_seed(seed);
        let mut occupied = [0.0; 3];
        let mut clock = 0.0;
        // Passages to state 0 from the first arrival in each other state after
        // the last visit to 0. They are independent by the Markov property.
        let mut started: [Option<f64>; 3] = [None; 3];
        let mut passages: [Vec<f64>; 3] = Default::default();
        let mut splits = [0_usize; 2];
        for jump in table.walk(0, &config).expect("walk") {
            let stay = jump.residence_time.min(duration - clock);
            occupied[jump.from] += stay;
            clock += jump.residence_time;
            if clock >= duration {
                break;
            }
            if jump.from == 1 {
                splits[usize::from(jump.to == 2)] += 1;
            }
            if jump.to == 0 {
                for (start, passages) in started.iter_mut().zip(&mut passages) {
                    passages.extend(start.take().map(|start| clock - start));
                }
            } else {
                started[jump.to].get_or_insert(clock);
            }
        }
        for state in 0..3 {
            let error = (spread[state] / duration).sqrt();
            let gap = occupied[state] / duration - weights[state];
            println!(
                "state {state}: occupancy off by {:.2} standard errors",
                gap / error
            );
            assert!(
                gap.abs() < 5.0 * error,
                "state {state}: {gap:e}, error {error:e}"
            );
        }
        // E t^2 solves -Q x = 2 t.
        let second = dense_solve(
            assembled(&table, &[1, 2]),
            vec![2.0 * exact[1], 2.0 * exact[2]],
        );
        for state in 1..3 {
            let count = passages[state].len() as f64;
            assert!(count > 1.0e5, "{count}");
            let variance = second[state - 1] - exact[state] * exact[state];
            let error = (variance / count).sqrt();
            let gap = passages[state].iter().sum::<f64>() / count - exact[state];
            println!(
                "state {state}: passage time off by {:.2} standard errors",
                gap / error
            );
            assert!(
                gap.abs() < 5.0 * error,
                "state {state}: {gap:e}, error {error:e}"
            );
        }
        let visits = splits[0] + splits[1];
        let gap = splits[1] as f64 / visits as f64 - split;
        println!("committor off by {gap:.2e} in {visits} visits");
        assert!(gap.abs() < deviation(visits), "{gap:e}");
    }
}

#[test]
fn a_long_trajectory_agrees_with_the_committors_and_times_of_a_driven_network() {
    // Six states, two of them ends, with cycles that carry a current.
    let table = table(
        6,
        &[
            (0, 1, 1.0),
            (0, 2, 0.4),
            (1, 0, 2.0),
            (1, 2, 1.5),
            (1, 3, 0.7),
            (2, 1, 0.3),
            (2, 4, 1.1),
            (3, 2, 2.5),
            (3, 5, 0.9),
            (4, 1, 0.8),
            (4, 3, 1.7),
            (4, 5, 0.2),
            (5, 3, 0.6),
            (5, 0, 0.5),
        ],
    );
    let committors = table.committors(&[0], &[5]).expect("committors");
    let times = table.mean_first_passage_times(&[5]).expect("times");
    let open = [0, 1, 2, 3, 4];
    let twice: Vec<f64> = open.iter().map(|&state| 2.0 * times[state]).collect();
    let second = dense_solve(assembled(&table, &open), twice);
    // The equations themselves, solved independently.
    let direct = dense_solve(assembled(&table, &open), vec![1.0; 5]);
    let into_goal: Vec<f64> = (1..5).map(|state| table.rate(state, 5)).collect();
    let direct_split = dense_solve(assembled(&table, &[1, 2, 3, 4]), into_goal);
    for state in 0..5 {
        assert_close(times[state], direct[state], 1.0e-13, "dense times");
    }
    for state in 1..5 {
        assert_close(
            committors[state],
            direct_split[state - 1],
            1.0e-13,
            "dense committors",
        );
    }

    let wanted = 60_000;
    let config = RateTableConfig::default()
        .with_max_steps(usize::MAX)
        .with_seed(2);
    let mut walk = table.walk(5, &config).expect("walk");
    let mut clock = 0.0;
    let mut started: [Option<f64>; 6] = [None; 6];
    let mut passages: [Vec<f64>; 6] = Default::default();
    let mut pending = [false; 6];
    let mut outcomes = [[0_usize; 2]; 6];
    while passages[..5].iter().any(|list| list.len() < wanted) {
        let jump = walk.next().expect("no trap");
        clock += jump.residence_time;
        if jump.to == 5 {
            for (start, passages) in started.iter_mut().zip(&mut passages) {
                passages.extend(start.take().map(|start| clock - start));
            }
        } else {
            started[jump.to].get_or_insert(clock);
        }
        if jump.to == 0 || jump.to == 5 {
            for (pending, outcomes) in pending.iter_mut().zip(&mut outcomes) {
                if std::mem::take(pending) {
                    outcomes[usize::from(jump.to == 5)] += 1;
                }
            }
        } else {
            pending[jump.to] = true;
        }
    }
    for state in 0..5 {
        // The first `wanted` passages are a sample of fixed size.
        let mean = passages[state][..wanted].iter().sum::<f64>() / wanted as f64;
        let variance = second[state] - times[state] * times[state];
        let error = (variance / wanted as f64).sqrt();
        let gap = mean - times[state];
        println!(
            "state {state}: passage time off by {:.2} standard errors",
            gap / error
        );
        assert!(
            gap.abs() < 5.0 * error,
            "state {state}: {gap:e}, error {error:e}"
        );
    }
    for state in 1..5 {
        let visits = outcomes[state][0] + outcomes[state][1];
        let gap = outcomes[state][1] as f64 / visits as f64 - committors[state];
        println!("state {state}: committor off by {gap:.2e} in {visits} visits");
        assert!(gap.abs() < deviation(visits), "state {state}: {gap:e}");
    }
}

#[test]
fn independent_walks_follow_the_two_state_relaxation() {
    let (a, b, t) = (2.0, 0.5, 0.7);
    let table = table(2, &[(0, 1, a), (1, 0, b)]);
    let rate = a + b;
    let decay = (-rate * t).exp();
    let stay = (b + a * decay) / rate;
    let occupied = b * t / rate + a * (1.0 - decay) / (rate * rate);
    let runs = 400_000;
    let (mut found, mut time) = (0_usize, 0.0);
    for seed in 0..runs {
        let config = RateTableConfig::default().with_seed(seed as u64);
        let (mut clock, mut state) = (0.0, 0);
        for jump in table.walk(0, &config).expect("walk") {
            if state == 0 {
                time += jump.residence_time.min(t - clock);
            }
            clock += jump.residence_time;
            if clock >= t {
                break;
            }
            state = jump.to;
        }
        found += usize::from(state == 0);
    }
    let gap = found as f64 / runs as f64 - stay;
    println!("return probability off by {gap:.2e}");
    assert!(gap.abs() < deviation(runs), "{gap:e}");
    // The occupied time of a run lies in [0, t].
    let gap = time / runs as f64 - occupied;
    println!("occupied time off by {gap:.2e}");
    assert!(gap.abs() < t * deviation(runs), "{gap:e}");
}

#[test]
fn unreachable_targets_and_traps_are_explicit() {
    // 0 <-> 1 -> 2, 1 -> 3 -> 4, and 5 on its own.
    let table = table(
        6,
        &[
            (0, 1, 1.0),
            (1, 0, 1.0),
            (1, 2, 1.0),
            (1, 3, 1.0),
            (3, 4, 2.0),
        ],
    );
    let times = table.mean_first_passage_times(&[2]).expect("times");
    let never = f64::INFINITY;
    assert_eq!(times, vec![never, never, 0.0, never, never, never]);
    // 4 catches what 2 does not.
    let times = table.mean_first_passage_times(&[2, 4]).expect("times");
    assert_eq!(times[5], never);
    assert_eq!(times[3], 0.5);
    // t_0 = 1 + t_1 and 3 t_1 = 1 + t_0 + 1/2.
    assert_close(times[1], 1.25, elimination_bound(3), "time from 1");
    assert_close(times[0], 2.25, elimination_bound(3), "time from 0");
    // A target that is passed on the way out ends the clock.
    let times = table.mean_first_passage_times(&[1]).expect("times");
    assert_eq!(times, vec![1.0, 0.0, never, never, never, never]);

    // Ending in 4 counts as not reaching 2.
    let committors = table.committors(&[4], &[2]).expect("committors");
    assert_close(committors[0], 0.5, elimination_bound(2), "committor");
    assert_eq!(committors[2..], [1.0, 0.0, 0.0, 0.0]);

    let error = table.stationary_distribution().expect_err("three sinks");
    assert!(
        matches!(error, FluxError::NotConnected { parts: 3, .. }),
        "{error}"
    );
    table.mean_first_passage_times(&[]).expect_err("no target");
    table
        .mean_first_passage_times(&[6])
        .expect_err("no such state");
    table.committors(&[2], &[2]).expect_err("both ends");
}

#[test]
fn a_single_sink_holds_the_whole_stationary_weight() {
    let table = table(3, &[(0, 1, 1.0), (1, 0, 1.0), (1, 2, 1.0e-9)]);
    assert_eq!(
        table.stationary_distribution().expect("one sink"),
        vec![0.0, 0.0, 1.0]
    );
}
