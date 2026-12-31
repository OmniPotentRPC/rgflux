//! Rates that satisfy detailed balance, estimated from sampled data.

use rgsafemath_core::exact_sum_f64;

use super::elimination::{Elimination, communicating_classes};
use super::{Channel, NetworkConfig, RateEdge, merge_edges};
use crate::error::FluxError;
use crate::stats::chi_square_survival;

/// Newton steps allowed for the populations of [`fit_reversible_counts`].
const MAX_NEWTON_STEPS: usize = 200;

/// How far the input of a reversible fit was from detailed balance.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct BalanceTest {
    /// Likelihood-ratio statistic `G^2` of counts, or the weighted sum of
    /// squared residuals of rates with errors. `None` for rates without
    /// errors.
    pub statistic: Option<f64>,
    /// Constraints that detailed balance put on the data: one per pair of
    /// states measured in both directions, less the populations that were
    /// estimated from the same data.
    pub degrees_of_freedom: usize,
    /// Probability of a larger [`Self::statistic`] when the dynamics is
    /// reversible, from the asymptotic chi-square law. `None` without a
    /// statistic or without constraints. A small value means that the data
    /// contradict detailed balance, and the fitted rates with them.
    pub p_value: Option<f64>,
    /// Largest `|ln k_fit - ln k_given|` over the measured directions.
    pub largest_shift: f64,
    /// Channels that were not measured and follow from their reverse.
    pub completed: usize,
}

impl BalanceTest {
    fn new(
        statistic: Option<f64>,
        degrees_of_freedom: usize,
        largest_shift: f64,
        completed: usize,
    ) -> Self {
        Self {
            statistic,
            degrees_of_freedom,
            p_value: statistic
                .filter(|_| degrees_of_freedom > 0)
                .map(|value| chi_square_survival(value, degrees_of_freedom)),
            largest_shift,
            completed,
        }
    }
}

/// Reversible rates with the populations they balance.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ReversibleFit {
    /// Both directions of every pair, sorted by `(from, to)`. Each edge
    /// carries the standard error of its logarithm when the input had errors.
    pub edges: Vec<RateEdge>,
    /// Free energy of each state. As given in
    /// [`NetworkConfig::free_energies`], or estimated from the data with the
    /// lowest state at zero.
    pub free_energies: Vec<f64>,
    /// Standard error of each estimated free energy relative to the lowest
    /// state. `None` when the free energies were given or the input had no
    /// errors.
    pub free_energy_errors: Option<Vec<f64>>,
    /// Distance of the input from detailed balance.
    pub test: BalanceTest,
}

/// Pair of states `low < high` with what was measured in each direction.
struct Pair<T> {
    low: usize,
    high: usize,
    forward: Option<T>,
    backward: Option<T>,
}

fn pair_up<T: Copy>(directed: &[((usize, usize), T)]) -> Vec<Pair<T>> {
    let find = |key: (usize, usize)| {
        directed
            .binary_search_by_key(&key, |entry| entry.0)
            .ok()
            .map(|at| directed[at].1)
    };
    let mut keys: Vec<(usize, usize)> = directed
        .iter()
        .map(|&((from, to), _)| (from.min(to), from.max(to)))
        .collect();
    keys.sort_unstable();
    keys.dedup();
    keys.into_iter()
        .map(|(low, high)| Pair {
            low,
            high,
            forward: find((low, high)),
            backward: find((high, low)),
        })
        .collect()
}

/// `ln(p_high / p_low)` of a pair from its free energies.
///
/// Infinite when one state is a sink. Two sinks have no ratio.
fn log_population_ratio(
    free_energies: &[f64],
    low: usize,
    high: usize,
    thermal: f64,
) -> Result<f64, FluxError> {
    let ratio = (free_energies[low] - free_energies[high]) / thermal;
    if ratio.is_nan() {
        return Err(FluxError::InvalidConfig(
            "a rate connects two states of free energy -inf",
        ));
    }
    Ok(ratio)
}

/// Rate of the reverse channel, `rate * exp(log_ratio)` with
/// `log_ratio <= 0`.
fn reverse_rate(rate: f64, log_ratio: f64) -> Result<f64, FluxError> {
    let reverse = rate * rgsafemath_core::exp_certified(log_ratio);
    if reverse > 0.0 || log_ratio == f64::NEG_INFINITY {
        Ok(reverse)
    } else {
        Err(FluxError::InvalidConfig(
            "the free energies put a reverse rate below the smallest double; mark a sink with -inf",
        ))
    }
}

/// Populations estimated along with the rates.
///
/// The covariance of the log populations is the inverse `G` of the grounded
/// information matrix, a weighted graph Laplacian. The variance of a
/// difference, `G_ii + G_jj - 2 G_ij`, is the effective resistance between
/// the two states.
struct Populations {
    /// Free energies with the lowest state at zero.
    free_energies: Vec<f64>,
    /// Standard error of each free energy relative to the lowest state.
    errors: Vec<f64>,
    /// Variance of `ln(p_i / p_j)` for every pair, in the order of the pairs.
    pair_variances: Vec<f64>,
}

impl Populations {
    fn new<T>(
        log_weights: &[f64],
        thermal: f64,
        information: &Elimination,
        pairs: &[Pair<T>],
    ) -> Self {
        let n = log_weights.len();
        let lowest = (0..n).fold(0, |best, state| {
            if log_weights[state] > log_weights[best] {
                state
            } else {
                best
            }
        });
        let mut own = vec![0.0; n];
        let mut to_lowest = vec![0.0; n];
        let mut across = vec![0.0; pairs.len()];
        let mut column = vec![0.0; n];
        let mut next = 0;
        for state in 0..n {
            column.fill(0.0);
            column[state] = 1.0;
            information.solve(&mut column);
            own[state] = column[state];
            to_lowest[state] = column[lowest];
            // The pairs are sorted by their lower state.
            while next < pairs.len() && pairs[next].low == state {
                across[next] = column[pairs[next].high];
                next += 1;
            }
        }
        let resistance = |i: usize, j: usize, cross: f64| (own[i] + own[j] - 2.0 * cross).max(0.0);
        Self {
            free_energies: log_weights
                .iter()
                .map(|weight| thermal * (log_weights[lowest] - weight))
                .collect(),
            errors: (0..n)
                .map(|state| thermal * resistance(state, lowest, to_lowest[state]).sqrt())
                .collect(),
            pair_variances: pairs
                .iter()
                .zip(&across)
                .map(|(pair, &cross)| resistance(pair.low, pair.high, cross))
                .collect(),
        }
    }
}

/// Symmetric adjacency rows of the weighted edges.
fn symmetric_rows(
    n: usize,
    edges: impl Iterator<Item = (usize, usize, f64)>,
) -> Vec<Vec<(usize, f64)>> {
    let mut rows = vec![Vec::new(); n];
    for (i, j, weight) in edges {
        rows[i].push((j, weight));
        rows[j].push((i, weight));
    }
    for row in &mut rows {
        row.sort_by_key(|&(j, _)| j);
    }
    rows
}

fn neighbours(rows: &[Vec<(usize, f64)>]) -> Vec<Vec<usize>> {
    rows.iter()
        .map(|row| row.iter().map(|&(j, _)| j).collect())
        .collect()
}

fn directed_edge(
    from: usize,
    to: usize,
    rate: f64,
    variance: Option<f64>,
) -> Result<RateEdge, FluxError> {
    let mut edge = RateEdge::new(from, to, rate)?;
    edge.log_error = variance.map(f64::sqrt);
    Ok(edge)
}

/// Closest rates in detailed balance to a set of measured rates.
///
/// The logarithms `a_ij = ln k_ij` are taken as independent Gaussian
/// measurements with the variances `s_ij` of [`RateEdge::log_error`], and
/// their weighted least-squares fit under
/// `ln(k_ij / k_ji) = ln(p_j / p_i)` is returned. With `r` the violation of
/// that identity by a pair, the fit moves `ln k_ij` by
/// `-r s_ij / (s_ij + s_ji)`: the less certain direction gives way. Without
/// errors both directions move by the same amount, which keeps the geometric
/// mean of the two one-way fluxes. A direction that was not measured follows
/// from its reverse.
///
/// The populations `p` come from [`NetworkConfig::free_energies`]. Without
/// them they are estimated from the same rates, which needs the pairs
/// measured in both directions to connect all states, and the errors include
/// their uncertainty:
///
/// `Var(ln k_ij) = s_ij s_ji / (s_ij + s_ji) + (s_ij / (s_ij + s_ji))^2 R_ij`,
///
/// where `R_ij` is the effective resistance between the two states in the
/// graph with conductances `1 / (s_ij + s_ji)`, and `R_ij = 0` for given
/// populations. Kenney and Beckstein (2023) fit kinetic cycle models in the
/// same way.
///
/// Parallel edges are summed first, with their errors combined to first
/// order. Errors must be given for every edge or for none.
///
/// # Errors
///
/// Returns an error for an invalid edge or configuration, for errors on some
/// edges only, for a pair whose two errors are both zero, for a rate out of
/// a state of free energy `-inf`, and [`FluxError::NotConnected`] when the
/// populations cannot be estimated.
pub fn fit_reversible_rates(
    n_states: usize,
    edges: &[RateEdge],
    config: &NetworkConfig,
) -> Result<ReversibleFit, FluxError> {
    config.validate(n_states)?;
    let channels = merge_edges(n_states, edges)?;
    let known = edges.iter().filter(|edge| edge.log_error.is_some()).count();
    if known != 0 && known != edges.len() {
        return Err(FluxError::InvalidConfig(
            "log errors must be given for every edge or for none",
        ));
    }
    let with_errors = known > 0;
    let directed: Vec<((usize, usize), Channel)> =
        channels.iter().map(|&c| ((c.from, c.to), c)).collect();
    let pairs = pair_up(&directed);
    // An unknown error counts as one unit, so both directions weigh the same.
    let variance = |channel: Option<Channel>| {
        channel.map_or(f64::INFINITY, |channel| channel.variance.unwrap_or(1.0))
    };
    for pair in &pairs {
        if variance(pair.forward) + variance(pair.backward) == 0.0 {
            return Err(FluxError::InvalidConfig(
                "the log errors of a pair cannot both be zero",
            ));
        }
    }
    let thermal = config.boltzmann * config.temperature;

    let populations = match &config.free_energies {
        Some(_) => None,
        None => {
            let two_way = || {
                pairs.iter().filter_map(|pair| {
                    let (forward, backward) = (pair.forward?, pair.backward?);
                    let weight = 1.0 / (variance(pair.forward) + variance(pair.backward));
                    let asymmetry = log_ratio(forward.rate, backward.rate);
                    Some((pair.low, pair.high, weight, asymmetry))
                })
            };
            let rows = symmetric_rows(n_states, two_way().map(|(i, j, w, _)| (i, j, w)));
            let parts = communicating_classes(&neighbours(&rows)).1;
            if parts != 1 {
                return Err(FluxError::NotConnected {
                    context: "pairs measured in both directions",
                    parts,
                });
            }
            let information =
                Elimination::recurrent(rows).map_err(|_| FluxError::NonFinite("log errors"))?;
            let mut log_weights = vec![0.0; n_states];
            for (low, high, weight, asymmetry) in two_way() {
                log_weights[low] -= weight * asymmetry;
                log_weights[high] += weight * asymmetry;
            }
            information.solve(&mut log_weights);
            Some(Populations::new(
                &log_weights,
                thermal,
                &information,
                &pairs,
            ))
        }
    };
    let free_energies = match (&config.free_energies, &populations) {
        (Some(given), _) => given.clone(),
        (None, Some(estimated)) => estimated.free_energies.clone(),
        (None, None) => Vec::new(),
    };

    let mut fitted = Vec::with_capacity(2 * pairs.len());
    let mut chi_square = Vec::new();
    let mut two_way = 0;
    let mut completed = 0;
    let mut largest_shift = 0.0_f64;
    for (at, pair) in pairs.iter().enumerate() {
        let (low, high) = (pair.low, pair.high);
        let ratio = log_population_ratio(&free_energies, low, high, thermal)?;
        let (s_forward, s_backward) = (variance(pair.forward), variance(pair.backward));
        let (forward, backward, share) = match (pair.forward, pair.backward) {
            (Some(forward), Some(backward)) => {
                if ratio.is_infinite() {
                    return Err(FluxError::InvalidConfig(
                        "a rate leaves a state of free energy -inf",
                    ));
                }
                let total = s_forward + s_backward;
                let share = s_forward / total;
                let residual = log_ratio(forward.rate, backward.rate) - ratio;
                two_way += 1;
                chi_square.push(residual * residual / total);
                largest_shift = largest_shift.max(residual.abs() * share.max(s_backward / total));
                (
                    forward.rate * rgsafemath_core::exp_certified(-share * residual),
                    backward.rate * rgsafemath_core::exp_certified(residual * s_backward / total),
                    share,
                )
            }
            (Some(forward), None) => {
                if ratio == f64::NEG_INFINITY {
                    return Err(FluxError::InvalidConfig(
                        "a rate leaves a state of free energy -inf",
                    ));
                }
                completed += usize::from(ratio.is_finite());
                (forward.rate, implied_reverse(forward.rate, -ratio)?, 0.0)
            }
            (None, Some(backward)) => {
                if ratio == f64::INFINITY {
                    return Err(FluxError::InvalidConfig(
                        "a rate leaves a state of free energy -inf",
                    ));
                }
                completed += usize::from(ratio.is_finite());
                (implied_reverse(backward.rate, ratio)?, backward.rate, 1.0)
            }
            (None, None) => continue,
        };
        let errors = with_errors.then(|| {
            // 1/s adds: the precision of both directions acts on the flux.
            let flux = 1.0 / (1.0 / s_forward + 1.0 / s_backward);
            let resistance = populations
                .as_ref()
                .map_or(0.0, |estimated| estimated.pair_variances[at]);
            (
                flux + share * share * resistance,
                flux + (1.0 - share) * (1.0 - share) * resistance,
            )
        });
        if forward > 0.0 {
            fitted.push(directed_edge(low, high, forward, errors.map(|e| e.0))?);
        }
        if backward > 0.0 {
            fitted.push(directed_edge(high, low, backward, errors.map(|e| e.1))?);
        }
    }
    fitted.sort_by_key(|edge| (edge.from, edge.to));
    let estimated = populations.as_ref().map_or(0, |_| n_states - 1);
    Ok(ReversibleFit {
        edges: fitted,
        free_energies,
        free_energy_errors: populations
            .filter(|_| with_errors)
            .map(|estimated| estimated.errors),
        test: BalanceTest::new(
            with_errors.then(|| exact_sum_f64(&chi_square)),
            two_way - estimated,
            largest_shift,
            completed,
        ),
    })
}

/// `ln(a / b)` of two positive rates, also when the quotient leaves the
/// range of doubles.
fn log_ratio(a: f64, b: f64) -> f64 {
    let quotient = a / b;
    if quotient.is_normal() {
        rgsafemath_core::ln_certified(quotient)
    } else {
        rgsafemath_core::ln_certified(a) - rgsafemath_core::ln_certified(b)
    }
}

/// Rate opposite to a measured one, `rate * exp(log_ratio)`.
fn implied_reverse(rate: f64, log_ratio: f64) -> Result<f64, FluxError> {
    if log_ratio <= 0.0 {
        return reverse_rate(rate, log_ratio);
    }
    let reverse = rate * rgsafemath_core::exp_certified(log_ratio);
    if reverse.is_finite() {
        Ok(reverse)
    } else {
        Err(FluxError::NonFinite("rate implied by detailed balance"))
    }
}

/// Maximum-likelihood reversible rates of an observed trajectory.
///
/// `residence_times[i]` is the total time `T_i` spent in state `i` and each
/// entry of `counts` is `(from, to, jumps)`. Repeated pairs are summed, and a
/// count may be fractional, for example when correlated recrossings carry
/// weights. The likelihood of a fully observed path depends on nothing else
/// (Albert 1962):
///
/// `ln L = sum_ij (N_ij ln k_ij - k_ij T_i)`.
///
/// Detailed balance sets `k_ij = x_ij / p_i` with symmetric `x`. With
/// `C_ij = N_ij + N_ji`, the maximum over `x` is
///
/// `k_ij = C_ij / (T_i + T_j p_i / p_j)`, `Var(ln k_ij) = 1 / C_ij`
///
/// for the populations of [`NetworkConfig::free_energies`]. It uses the jumps
/// of both directions, so one direction is enough, and it differs from the
/// rate of the averaged counts, which is biased whenever the residence times
/// are not in proportion to the populations (Trendelkamp-Schroer et al.
/// 2015 make the same point for transition matrices).
///
/// Without free energies the populations are estimated too. With
/// `u_i = T_i / p_i` the remaining likelihood is that of a Bradley-Terry
/// comparison model,
///
/// `ln L = sum_i N_i ln u_i - sum_{i<j} C_ij ln(u_i + u_j)`,
///
/// which is concave in `ln u` and has one maximum exactly when the observed
/// jumps lead from every state to every other (Ford's condition, Hunter
/// 2004). Newton steps with backtracking find it. Fixed-point iterations for
/// this model slow down with the spectral gap of the comparison graph, which
/// is small for metastable networks. At the maximum the total escape rate of
/// every state is the observed `N_i / T_i`. The errors follow from the
/// observed information:
///
/// `Var(ln k_ij) = 1 / C_ij + (u_j / (u_i + u_j))^2 R_ij`,
///
/// where `R_ij` is the effective resistance between the two states in the
/// graph with conductances `C_ij u_i u_j / (u_i + u_j)^2`. They are
/// asymptotic: do not rely on them for a pair seen only a few times.
///
/// # Errors
///
/// Returns an error for invalid input, for jumps out of a state without
/// residence time, for a jump out of a state of free energy `-inf`, and
/// [`FluxError::NotConnected`] when the populations are not given and the
/// jumps do not connect every state to every other.
pub fn fit_reversible_counts(
    residence_times: &[f64],
    counts: &[(usize, usize, f64)],
    config: &NetworkConfig,
) -> Result<ReversibleFit, FluxError> {
    let n = residence_times.len();
    config.validate(n)?;
    if residence_times.iter().any(|t| !t.is_finite()) {
        return Err(FluxError::NonFinite("residence times"));
    }
    if residence_times.iter().any(|&t| t < 0.0) {
        return Err(FluxError::InvalidConfig(
            "a residence time must not be negative",
        ));
    }
    let edges: Vec<RateEdge> = counts
        .iter()
        .map(|&(from, to, jumps)| RateEdge {
            from,
            to,
            rate: jumps,
            log_error: None,
        })
        .collect();
    let directed: Vec<((usize, usize), f64)> = merge_edges(n, &edges)?
        .into_iter()
        .map(|channel| ((channel.from, channel.to), channel.rate))
        .collect();
    if directed
        .iter()
        .any(|&((from, _), _)| residence_times[from] == 0.0)
    {
        return Err(FluxError::InvalidConfig(
            "a state with observed jumps has no residence time",
        ));
    }
    let pairs = pair_up(&directed);
    let thermal = config.boltzmann * config.temperature;
    let count = |jumps: Option<f64>| jumps.unwrap_or(0.0);

    let populations = match &config.free_energies {
        Some(_) => None,
        None => {
            let mut successors = vec![Vec::new(); n];
            for &((from, to), _) in &directed {
                successors[from].push(to);
            }
            let parts = communicating_classes(&successors).1;
            if parts != 1 {
                return Err(FluxError::NotConnected {
                    context: "observed jumps",
                    parts,
                });
            }
            let (strengths, information) = comparison_strengths(n, &pairs)?;
            let log_weights: Vec<f64> = residence_times
                .iter()
                .zip(&strengths)
                .map(|(time, strength)| rgsafemath_core::ln_certified(*time) - strength)
                .collect();
            Some(Populations::new(
                &log_weights,
                thermal,
                &information,
                &pairs,
            ))
        }
    };
    let free_energies = match (&config.free_energies, &populations) {
        (Some(given), _) => given.clone(),
        (None, Some(estimated)) => estimated.free_energies.clone(),
        (None, None) => Vec::new(),
    };

    let mut fitted = Vec::with_capacity(2 * pairs.len());
    let mut deviance = Vec::new();
    let mut constraints = 0;
    let mut completed = 0;
    let mut largest_shift = 0.0_f64;
    for (at, pair) in pairs.iter().enumerate() {
        let (low, high) = (pair.low, pair.high);
        let total = count(pair.forward) + count(pair.backward);
        let ratio = log_population_ratio(&free_energies, low, high, thermal)?;
        if (ratio == f64::INFINITY && pair.backward.is_some())
            || (ratio == f64::NEG_INFINITY && pair.forward.is_some())
        {
            return Err(FluxError::InvalidConfig(
                "a jump leaves a state of free energy -inf",
            ));
        }
        // The exponent is never positive, so neither rate can overflow.
        let (time_low, time_high) = (residence_times[low], residence_times[high]);
        let (forward, backward) = if ratio >= 0.0 {
            let forward = total / (time_low + time_high * rgsafemath_core::exp_certified(-ratio));
            (forward, reverse_rate(forward, -ratio)?)
        } else {
            let backward = total / (time_high + time_low * rgsafemath_core::exp_certified(ratio));
            (reverse_rate(backward, ratio)?, backward)
        };
        if !(forward.is_finite() && backward.is_finite()) {
            return Err(FluxError::NonFinite("reversible rate"));
        }
        // Both directions can be seen, so the pair carries two counts for
        // one flux.
        constraints += usize::from(time_low > 0.0 && time_high > 0.0 && ratio.is_finite());
        for (jumps, time, rate) in [
            (pair.forward, time_low, forward),
            (pair.backward, time_high, backward),
        ] {
            match jumps {
                Some(jumps) => {
                    let shift = log_ratio(jumps / time, rate);
                    deviance.push(2.0 * jumps * shift);
                    largest_shift = largest_shift.max(shift.abs());
                }
                None => completed += usize::from(rate > 0.0),
            }
        }
        // u_low / u_high with u = T / p.
        let lead = rgsafemath_core::ln_certified(time_low)
            - rgsafemath_core::ln_certified(time_high)
            + ratio;
        let resistance = populations
            .as_ref()
            .map_or(0.0, |estimated| estimated.pair_variances[at]);
        let spread = |other: f64| Some(1.0 / total + other * other * resistance);
        if forward > 0.0 {
            fitted.push(directed_edge(low, high, forward, spread(logistic(-lead)))?);
        }
        if backward > 0.0 {
            fitted.push(directed_edge(high, low, backward, spread(logistic(lead)))?);
        }
    }
    fitted.sort_by_key(|edge| (edge.from, edge.to));
    let estimated = populations.as_ref().map_or(0, |_| n - 1);
    Ok(ReversibleFit {
        edges: fitted,
        free_energies,
        free_energy_errors: populations.map(|estimated| estimated.errors),
        test: BalanceTest::new(
            Some(exact_sum_f64(&deviance).max(0.0)),
            constraints - estimated,
            largest_shift,
            completed,
        ),
    })
}

/// `e^x / (1 + e^x)` to full relative accuracy for any `x`.
fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + rgsafemath_core::exp_certified(-x))
}

/// Maximize `sum_{i<j} N_ij ln s_ij + N_ji ln s_ji` with
/// `s_ij = e^{v_i} / (e^{v_i} + e^{v_j})` over `v` up to a constant, and
/// return the factored information at the maximum.
///
/// Both the score and the gain of a step are summed from differences within
/// each pair. A basin with many internal jumps and few across its border
/// moves as a whole at the end, and its internal terms are then zero instead
/// of cancelling.
fn comparison_strengths(
    n: usize,
    pairs: &[Pair<f64>],
) -> Result<(Vec<f64>, Elimination), FluxError> {
    const STALLED: FluxError = FluxError::NotConverged("populations of a reversible network");
    const UNRESOLVED: FluxError = FluxError::NonFinite("information of the observed jumps");
    let jumps: Vec<(usize, usize, f64, f64)> = pairs
        .iter()
        .map(|pair| {
            let (forward, backward) = (pair.forward.unwrap_or(0.0), pair.backward.unwrap_or(0.0));
            (pair.low, pair.high, forward, backward)
        })
        .collect();
    let mut strengths = vec![0.0_f64; n];
    for _ in 0..MAX_NEWTON_STEPS {
        let shares: Vec<(f64, f64)> = jumps
            .iter()
            .map(|&(i, j, ..)| {
                let lead = strengths[i] - strengths[j];
                (logistic(lead), logistic(-lead))
            })
            .collect();
        let mut score = vec![0.0; n];
        for (&(i, j, forward, backward), &(share, rest)) in jumps.iter().zip(&shares) {
            let surplus = forward * rest - backward * share;
            score[i] += surplus;
            score[j] -= surplus;
        }
        let rows = symmetric_rows(
            n,
            jumps
                .iter()
                .zip(&shares)
                .map(|(&(i, j, forward, backward), &(share, rest))| {
                    (i, j, (forward + backward) * share * rest)
                }),
        );
        let information = Elimination::recurrent(rows).map_err(|_| UNRESOLVED)?;
        let mut step = score.clone();
        information.solve(&mut step);
        // Squared length of the step in standard errors.
        let decrement: f64 = score.iter().zip(&step).map(|(g, d)| g * d).sum();
        if !decrement.is_finite() {
            return Err(UNRESOLVED);
        }
        // Newton's method squares the distance, so the step taken from here
        // leaves about 1e-12 standard errors.
        let last = decrement <= 1.0e-12;
        let gain = |scale: f64| -> f64 {
            jumps
                .iter()
                .zip(&shares)
                .map(|(&(i, j, forward, backward), &(share, _))| {
                    let lead = scale * (step[i] - step[j]);
                    forward * lead
                        - (forward + backward)
                            * rgsafemath_core::ln1p_certified(
                                share * rgsafemath_core::expm1_certified(lead),
                            )
                })
                .sum()
        };
        let mut scale = 1.0;
        let enough = |scale: f64| gain(scale) > 1.0e-4 * scale * decrement;
        while !last && !enough(scale) {
            scale *= 0.5;
            if scale < 1.0e-12 {
                return Err(STALLED);
            }
        }
        for (value, change) in strengths.iter_mut().zip(&step) {
            *value += scale * change;
        }
        if last {
            return Ok((strengths, information));
        }
    }
    Err(STALLED)
}
