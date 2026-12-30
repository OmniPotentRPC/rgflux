//! Rate networks, reversible rate estimates, and kinetic Monte Carlo tables.
//!
//! Elementary rates `k_{i -> j}` between numbered states form a master
//! equation. [`build_rate_table`] turns them into a [`RateTable`], which
//! draws rejection-free kinetic Monte Carlo (kMC) trajectories
//! ([`RateTable::walk`]), solves the long-time quantities of the same chain
//! without sampling ([`RateTable::mean_first_passage_times`],
//! [`RateTable::committors`], [`RateTable::stationary_distribution`]), and
//! exports its rate matrix ([`RateTable::off_diagonal`],
//! [`RateTable::generator`]).
//!
//! ## Event table
//!
//! With `k_i = sum_j k_{i -> j}` and two uniform numbers `u_1`, `u_2`, the
//! next event out of state `i` is the channel `m` with
//! `C_{m-1} <= u_1 k_i < C_m`, where `C_m` are the running sums of the rates,
//! after the time `-ln(1 - u_2) / k_i` (Bortz, Kalos, and Lebowitz 1975;
//! Gillespie 1977).
//!
//! The rates of a table do not change, and a state has few channels, so a
//! binary search in sorted sums is the fitting choice. An alias table
//! (Walker 1977; Vose 1991) draws in constant time, but it stores two numbers
//! per channel instead of one and cuts the channels into pieces. A uniform
//! number then no longer maps monotonically to a channel, and rare channels
//! no longer sit at the lower end, where uniform numbers are finest.
//! Composition-rejection (Slepoy, Thompson, and Plimpton 2008) is made for
//! thousands of channels whose rates change after every event, and it uses an
//! unbounded number of uniform numbers per draw. Where the channels are few,
//! simple searches are also the fastest (Mauch and Stalzer 2011).
//!
//! The channels of a state are sorted by rate before they are summed, and the
//! sums are compensated. A rate of 1 next to one of `2^70` therefore keeps
//! its exact share of the table. [`RateTable::smallest_probability`] and
//! [`RateTable::probability_error_bound`] report how rare the rarest channel
//! is and how well its probability is realized.
//!
//! ## States and channels
//!
//! Parallel edges between the same two states add up. An edge of rate zero is
//! not a channel. An edge from a state to itself, an index outside the
//! network and a rate that is negative or not finite are errors
//! ([`FluxError::InvalidEdge`]). A state without outgoing channels is legal
//! and named by [`RateTable::kinds`]: [`StateKind::Absorbing`],
//! [`StateKind::Isolated`], or [`StateKind::Frozen`] when
//! [`NetworkConfig::min_rate`] removed all of its exits.
//!
//! ## Detailed balance
//!
//! Rates that come from sampling violate `p_i k_{i -> j} = p_j k_{j -> i}` by
//! their errors. Which correction is right depends on what was sampled, so
//! the caller supplies one of these:
//!
//! - rates and the free energy of every state
//!   ([`NetworkConfig::free_energies`]). [`build_rate_table`] then moves each
//!   pair onto detailed balance, the direction with the larger
//!   [`RateEdge::log_error`] by more ([`fit_reversible_rates`]).
//! - rates with errors but no free energies. [`fit_reversible_rates`]
//!   estimates the populations from the rates themselves.
//! - jump counts and residence times of trajectories.
//!   [`fit_reversible_counts`] returns the maximum-likelihood reversible
//!   rates, with given or estimated populations.
//!
//! Rates alone do not determine the populations of a network with cycles
//! unless they already obey detailed balance, so without free energies
//! [`build_rate_table`] leaves the rates as they are. Both fits report a
//! [`BalanceTest`]: a small [`BalanceTest::p_value`] means that the data
//! contradict detailed balance and the correction hides a driven or
//! mis-sampled cycle.
//!
//! ## Long-time quantities
//!
//! Mean first-passage times, committors, and stationary distributions are
//! solved by elimination on the off-diagonal rates, with every pivot summed
//! afresh instead of being updated by subtraction (Grassmann, Taksar, and
//! Heyman 1985). The entrywise relative error is bounded by a cubic
//! polynomial in the number of states times the rounding unit, whatever the
//! condition number (O'Cinneide 1993; Alfa, Xue, and Ye 2001). A Gaussian
//! elimination on the assembled generator has no such bound: on a network
//! with rates of `1` and `10^-3` it can return a negative time. The order of
//! elimination does not enter the bound, so the state that can create the
//! fewest new rates goes first (Markowitz 1957). Which states reach each other
//! follows from one depth-first search (Tarjan 1972).
//!
//! ## Example
//!
//! ```rust
//! use rgflux::network::{NetworkConfig, RateEdge, RateTableConfig, StateKind, build_rate_table};
//!
//! // A shallow and a deep state, and a sink that only the shallow one feeds.
//! let edges = [
//!     RateEdge::new(0, 1, 3.0)?,
//!     RateEdge::new(1, 0, 1.0)?,
//!     RateEdge::new(0, 2, 1.0)?,
//! ];
//! let table = build_rate_table(3, &edges, &NetworkConfig::default())?;
//! assert_eq!(table.escape_rates(), &[4.0, 1.0, 0.0]);
//! assert_eq!(table.kinds()[2], StateKind::Absorbing);
//! // The rarer channel comes first in the table of state 0.
//! assert_eq!(table.select(0, 0.2)?, Some(2));
//! assert_eq!(table.select(0, 0.3)?, Some(1));
//!
//! // t_0 = 1/4 + 3/4 t_1 and t_1 = 1 + t_0, so t = (4, 5, 0).
//! let times = table.mean_first_passage_times(&[2])?;
//! assert_eq!(times, vec![4.0, 5.0, 0.0]);
//!
//! // The same time from trajectories. Its variance is 22 here.
//! let replicas = 20_000;
//! let mut total = 0.0;
//! for seed in 0..replicas {
//!     let mut walk = table.walk(0, &RateTableConfig::default().with_seed(seed))?;
//!     walk.run_until(|state| state == 2);
//!     total += walk.elapsed();
//! }
//! let mean = total / replicas as f64;
//! assert!((mean - 4.0).abs() < 4.0 * (22.0 / replicas as f64).sqrt());
//! # Ok::<(), rgflux::FluxError>(())
//! ```
//!
//! ## References
//!
//! - Goswami, R. (2025). *Efficient Exploration of Chemical Kinetics*.
//!   arXiv:2510.21368. <https://doi.org/10.48550/arXiv.2510.21368>
//! - Goswami, R. (2025). *Managing concurrency for high throughput adaptive
//!   kinetic monte carlo*. ACS SciMeetings.
//!   <https://doi.org/10.1021/scimeetings.5c11344>
//! - Goswami, R., et al. (2026). *TheochemUI/eOn: v2.9.0.1*. Zenodo.
//!   <https://doi.org/10.5281/zenodo.18529496>
//! - Bortz, A. B., Kalos, M. H., and Lebowitz, J. L. (1975). *A new algorithm
//!   for Monte Carlo simulation of Ising spin systems*. Journal of
//!   Computational Physics, 17, 10-18.
//!   <https://doi.org/10.1016/0021-9991(75)90060-1>
//! - Gillespie, D. T. (1976). *A general method for numerically simulating the
//!   stochastic time evolution of coupled chemical reactions*. Journal of
//!   Computational Physics, 22, 403-434.
//!   <https://doi.org/10.1016/0021-9991(76)90041-3>
//! - Gillespie, D. T. (1977). *Exact stochastic simulation of coupled chemical
//!   reactions*. The Journal of Physical Chemistry, 81, 2340-2361.
//!   <https://doi.org/10.1021/j100540a008>
//! - Walker, A. J. (1977). *An Efficient Method for Generating Discrete Random
//!   Variables with General Distributions*. ACM Transactions on Mathematical
//!   Software, 3, 253-256. <https://doi.org/10.1145/355744.355749>
//! - Vose, M. D. (1991). *A linear algorithm for generating random numbers
//!   with a given distribution*. IEEE Transactions on Software Engineering,
//!   17, 972-975. <https://doi.org/10.1109/32.92917>
//! - Slepoy, A., Thompson, A. P., and Plimpton, S. J. (2008). *A constant-time
//!   kinetic Monte Carlo algorithm for simulation of large biochemical
//!   reaction networks*. The Journal of Chemical Physics, 128, 205101.
//!   <https://doi.org/10.1063/1.2919546>
//! - Mauch, S., and Stalzer, M. (2011). *Efficient Formulations for Exact
//!   Stochastic Simulation of Chemical Systems*. IEEE/ACM Transactions on
//!   Computational Biology and Bioinformatics, 8, 27-35.
//!   <https://doi.org/10.1109/TCBB.2009.47>
//! - Ogita, T., Rump, S. M., and Oishi, S. (2005). *Accurate Sum and Dot
//!   Product*. SIAM Journal on Scientific Computing, 26, 1955-1988.
//!   <https://doi.org/10.1137/030601818>
//! - Albert, A. (1962). *Estimating the Infinitesimal Generator of a
//!   Continuous Time, Finite State Markov Process*. The Annals of Mathematical
//!   Statistics, 33, 727-753. <https://doi.org/10.1214/aoms/1177704594>
//! - Hunter, D. R. (2004). *MM algorithms for generalized Bradley-Terry
//!   models*. The Annals of Statistics, 32, 384-406.
//!   <https://doi.org/10.1214/aos/1079120141>
//! - Trendelkamp-Schroer, B., Wu, H., Paul, F., and Noé, F. (2015).
//!   *Estimation and uncertainty of reversible Markov models*. The Journal of
//!   Chemical Physics, 143, 174101. <https://doi.org/10.1063/1.4934536>
//! - Kenney, I. M., and Beckstein, O. (2023). *Thermodynamically consistent
//!   determination of free energies and rates in kinetic cycle models*.
//!   Biophysical Reports, 3, 100120.
//!   <https://doi.org/10.1016/j.bpr.2023.100120>
//! - Grassmann, W. K., Taksar, M. I., and Heyman, D. P. (1985). *Regenerative
//!   Analysis and Steady State Distributions for Markov Chains*. Operations
//!   Research, 33, 1107-1116. <https://doi.org/10.1287/opre.33.5.1107>
//! - O'Cinneide, C. A. (1993). *Entrywise perturbation theory and error
//!   analysis for Markov chains*. Numerische Mathematik, 65, 109-120.
//!   <https://doi.org/10.1007/BF01385743>
//! - Alfa, A. S., Xue, J., and Ye, Q. (2001). *Accurate computation of the
//!   smallest eigenvalue of a diagonally dominant M-matrix*. Mathematics of
//!   Computation, 71, 217-236. <https://doi.org/10.1090/S0025-5718-01-01325-4>
//! - Nguyen, G. T., and Poloni, F. (2015). *Componentwise accurate fluid queue
//!   computations using doubling algorithms*. Numerische Mathematik, 130,
//!   763-792. <https://doi.org/10.1007/s00211-014-0675-4>
//! - Markowitz, H. M. (1957). *The Elimination Form of the Inverse and its
//!   Application to Linear Programming*. Management Science, 3, 255-269.
//!   <https://doi.org/10.1287/mnsc.3.3.255>
//! - Tarjan, R. (1972). *Depth-First Search and Linear Graph Algorithms*. SIAM
//!   Journal on Computing, 1, 146-160. <https://doi.org/10.1137/0201010>
//! - Henkelman, G., and Jónsson, H. (2001). *Long time scale kinetic Monte
//!   Carlo simulations without lattice approximation and predefined event
//!   table*. The Journal of Chemical Physics, 115, 9657-9666.
//!   <https://doi.org/10.1063/1.1415500>
//! - Vineyard, G. H. (1957). *Frequency factors and isotope effects in solid
//!   state rate processes*. Journal of Physics and Chemistry of Solids, 3,
//!   121-127. <https://doi.org/10.1016/0022-3697(57)90059-8>

mod capacity;
mod elimination;
mod reversible;
mod table;

use rgsafemath_core::exact_sum_f64;

use crate::error::FluxError;

pub use capacity::{
    CapacityBracket, CapacityNetwork, CapacityPcgConfig, CapacityPreconditioner,
    CapacitySolveResult, SpanningForest, StarMeshCapacity, capacity_bracket_f64,
    capacity_bracket_wide, shortest_resistance_forest, solve_capacity_pcg,
    star_mesh_capacity_ledger,
};
pub use reversible::{BalanceTest, ReversibleFit, fit_reversible_counts, fit_reversible_rates};
pub use table::{Generator, Jump, RateTable, StateKind, Walk, WalkEnd};

/// Configuration for assembling a master-equation rate network.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct NetworkConfig {
    /// Absolute temperature `T > 0`.
    ///
    /// Default: `300.0`.
    pub temperature: f64,
    /// Boltzmann constant `k_B > 0` in the unit of [`Self::free_energies`]
    /// per unit of temperature.
    ///
    /// Default: `1.0`.
    pub boltzmann: f64,
    /// Enforce detailed balance across reverse edges when
    /// [`Self::free_energies`] are supplied.
    ///
    /// Default: `true`.
    pub enforce_detailed_balance: bool,
    /// Optional minimum rate floor below which negligible channels are
    /// pruned, `>= 0`.
    ///
    /// The floor applies to the rate of a pair of states after parallel edges
    /// are summed. Where detailed balance is enforced, a pair is pruned only
    /// when both directions lie below the floor: dropping one alone would
    /// turn the slow escape from a deep state into a trap.
    ///
    /// Default: `None`.
    pub min_rate: Option<f64>,
    /// Free energy `F_i` of every state, which gives it the population
    /// `p_i` proportional to `exp(-F_i / (k_B T))`. Only differences matter.
    /// Negative infinity marks a perfect sink, a state that is never left.
    ///
    /// Default: `None`.
    pub free_energies: Option<Vec<f64>>,
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            temperature: 300.0,
            boltzmann: 1.0,
            enforce_detailed_balance: true,
            min_rate: None,
            free_energies: None,
        }
    }
}

with_setters!(NetworkConfig {
    with_temperature => temperature: val f64,
    with_boltzmann => boltzmann: val f64,
    with_enforce_detailed_balance => enforce_detailed_balance: val bool,
    with_min_rate => min_rate: opt f64,
    with_free_energies => free_energies: opt Vec<f64>,
});

impl NetworkConfig {
    fn validate(&self, n_states: usize) -> Result<(), FluxError> {
        if n_states == 0 {
            return Err(FluxError::EmptyInput("states of the rate network"));
        }
        if !(self.temperature.is_finite() && self.temperature > 0.0) {
            return Err(FluxError::InvalidConfig(
                "temperature must be finite and positive",
            ));
        }
        if !(self.boltzmann.is_finite() && self.boltzmann > 0.0) {
            return Err(FluxError::InvalidConfig(
                "boltzmann must be finite and positive",
            ));
        }
        if self
            .min_rate
            .is_some_and(|floor| !(floor.is_finite() && floor >= 0.0))
        {
            return Err(FluxError::InvalidConfig(
                "min_rate must be finite and non-negative",
            ));
        }
        if let Some(energies) = &self.free_energies {
            if energies.len() != n_states {
                return Err(FluxError::Shape {
                    expected: n_states,
                    got: energies.len(),
                    context: "free energies of the states",
                });
            }
            if energies
                .iter()
                .any(|energy| energy.is_nan() || *energy == f64::INFINITY)
            {
                return Err(FluxError::NonFinite("free energies of the states"));
            }
        }
        Ok(())
    }
}

/// Configuration for kinetic Monte Carlo (kMC) residence-time rate tables.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct RateTableConfig {
    /// Maximum kMC steps per trajectory (`>= 1`).
    ///
    /// Default: `100_000`.
    pub max_steps: usize,
    /// Deterministic PRNG seed for event selection and residence-time draws.
    ///
    /// Default: `1`.
    pub seed: u64,
}

impl Default for RateTableConfig {
    fn default() -> Self {
        Self {
            max_steps: 100_000,
            seed: 1,
        }
    }
}

with_setters!(RateTableConfig {
    with_max_steps => max_steps: val usize,
    with_seed => seed: val u64,
});

/// Directed elementary transition edge in a kinetic rate network.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RateEdge {
    /// Source basin index.
    pub from: usize,
    /// Target basin index.
    pub to: usize,
    /// First-order transition rate constant `k_{from -> to} >= 0`.
    pub rate: f64,
    /// Standard error of `ln k`, that is the relative standard error of the
    /// rate. `None` when it is not known.
    pub log_error: Option<f64>,
}

impl RateEdge {
    /// Construct a validated elementary transition edge without an error.
    pub fn new(from: usize, to: usize, rate: f64) -> Result<Self, FluxError> {
        if !rate.is_finite() {
            return Err(FluxError::NonFinite("RateEdge::rate"));
        }
        if rate < 0.0 {
            return Err(FluxError::InvalidConfig(
                "RateEdge::rate must be non-negative",
            ));
        }
        Ok(Self {
            from,
            to,
            rate,
            log_error: None,
        })
    }

    /// Set the standard error of `ln k`, finite and `>= 0`.
    pub fn with_log_error(mut self, log_error: f64) -> Result<Self, FluxError> {
        if !log_error.is_finite() {
            return Err(FluxError::NonFinite("RateEdge::log_error"));
        }
        if log_error < 0.0 {
            return Err(FluxError::InvalidConfig(
                "RateEdge::log_error must be non-negative",
            ));
        }
        self.log_error = Some(log_error);
        Ok(self)
    }
}

/// Every parallel edge between two states, as one rate.
#[derive(Clone, Copy, Debug)]
struct Channel {
    from: usize,
    to: usize,
    rate: f64,
    /// Variance of `ln rate`.
    variance: Option<f64>,
}

/// Check the edges and sum the parallel ones. The result is sorted by
/// `(from, to)`, holds positive rates only and does not depend on the order
/// of the input.
fn merge_edges(n_states: usize, edges: &[RateEdge]) -> Result<Vec<Channel>, FluxError> {
    for (index, edge) in edges.iter().enumerate() {
        let reason = if edge.from >= n_states || edge.to >= n_states {
            "a state index lies outside the network"
        } else if edge.from == edge.to {
            "a state cannot jump to itself"
        } else if !edge.rate.is_finite() || edge.rate < 0.0 {
            "the rate or count must be finite and non-negative"
        } else if edge
            .log_error
            .is_some_and(|error| !(error.is_finite() && error >= 0.0))
        {
            "the log error must be finite and non-negative"
        } else {
            continue;
        };
        return Err(FluxError::InvalidEdge {
            index,
            from: edge.from,
            to: edge.to,
            reason,
        });
    }
    let mut sorted: Vec<&RateEdge> = edges.iter().filter(|edge| edge.rate > 0.0).collect();
    sorted.sort_by_key(|edge| (edge.from, edge.to));
    sorted
        .chunk_by(|a, b| (a.from, a.to) == (b.from, b.to))
        .map(|parallel| {
            let rates: Vec<f64> = parallel.iter().map(|edge| edge.rate).collect();
            let rate = exact_sum_f64(&rates);
            if !rate.is_finite() {
                return Err(FluxError::NonFinite("sum of parallel rates"));
            }
            // First-order propagation: each rate moves the sum by its share.
            let variance = parallel
                .iter()
                .map(|edge| Some((edge.rate / rate * edge.log_error?).powi(2)))
                .sum();
            Ok(Channel {
                from: parallel[0].from,
                to: parallel[0].to,
                rate,
                variance,
            })
        })
        .collect()
}

/// Build the event table of the network with `n_states` states.
///
/// Parallel edges are summed, detailed balance is enforced with
/// [`fit_reversible_rates`] when [`NetworkConfig::enforce_detailed_balance`]
/// is set and [`NetworkConfig::free_energies`] are given, and channels below
/// [`NetworkConfig::min_rate`] are pruned, in this order. The table does not
/// depend on the order of `edges`.
///
/// # Errors
///
/// Returns [`FluxError::InvalidEdge`] with the position of a bad edge, an
/// error for an invalid configuration, the errors of [`fit_reversible_rates`]
/// where it applies, and [`FluxError::NonFinite`] when the rates out of a
/// state add up to more than the largest double.
pub fn build_rate_table(
    n_states: usize,
    edges: &[RateEdge],
    config: &NetworkConfig,
) -> Result<RateTable, FluxError> {
    config.validate(n_states)?;
    let floor = config.min_rate.unwrap_or(0.0);
    if config.enforce_detailed_balance && config.free_energies.is_some() {
        let fit = fit_reversible_rates(n_states, edges, config)?;
        let channels = merge_edges(n_states, &fit.edges)?;
        return RateTable::assemble(n_states, &channels, floor, true, Some(fit.test));
    }
    let channels = merge_edges(n_states, edges)?;
    RateTable::assemble(n_states, &channels, floor, false, None)
}
