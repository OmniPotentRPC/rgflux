//! Rejection-free event table of a rate network.

use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};
use rgsafemath_core::{Sum2, exact_sum_f64};

use super::elimination::{Elimination, communicating_classes, reaching};
use super::reversible::BalanceTest;
use super::{Channel, RateTableConfig};
use crate::error::FluxError;

/// What a state can do in a [`RateTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateKind {
    /// At least one channel leaves the state.
    Active,
    /// Channels lead in and none was given that leads out: a sink.
    Absorbing,
    /// Channels that lead out were given, and every one of them lies below
    /// [`super::NetworkConfig::min_rate`]. The state holds a trajectory for
    /// longer than the inverse of that floor, but it is not a true sink:
    /// [`RateTable::pruned_rates`] has the rate that was dropped.
    Frozen,
    /// No channel leads in or out.
    Isolated,
}

/// Generator of the chain in compressed sparse row form.
///
/// Row `i` holds the rates `k_{i -> j}` and the diagonal `-k_i` in ascending
/// column order. Every row has a diagonal entry, which is zero for a state
/// without channels. The diagonal is the negative of the correctly rounded
/// sum of the other entries of its row, so
/// `rgsafemath_core::exact_sum_f64(off_diagonal) + diagonal` is exactly zero
/// and no other double brings the row closer to closure.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Generator {
    /// Start of each row in [`Self::columns`] and [`Self::values`], one more
    /// entry than there are states.
    pub offsets: Vec<usize>,
    /// Column of each entry, ascending within a row.
    pub columns: Vec<usize>,
    /// Value of each entry.
    pub values: Vec<f64>,
}

impl Generator {
    /// Every entry as `(row, column, value)`, diagonal included.
    pub fn triplets(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        self.offsets
            .windows(2)
            .enumerate()
            .flat_map(move |(row, span)| {
                (span[0]..span[1]).map(move |at| (row, self.columns[at], self.values[at]))
            })
    }
}

/// One event of a trajectory.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Jump {
    /// State the trajectory left.
    pub from: usize,
    /// State it entered.
    pub to: usize,
    /// Time it spent in [`Self::from`].
    pub residence_time: f64,
}

/// Why a [`Walk`] stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WalkEnd {
    /// The stopping condition held in the current state.
    Reached,
    /// No channel leaves the current state.
    Trapped,
    /// [`RateTableConfig::max_steps`] events were drawn.
    StepLimit,
}

/// Kinetic Monte Carlo trajectory over a [`RateTable`].
///
/// Each event uses two uniform numbers, the first for the channel and the
/// second for the residence time (Bortz, Kalos, and Lebowitz 1975; Gillespie
/// 1977). Both carry 53 significant bits at every magnitude, so a channel
/// rarer than the `2^-53` spacing of an ordinary uniform generator still
/// fires with its own probability.
#[derive(Clone, Debug)]
pub struct Walk<'a> {
    table: &'a RateTable,
    rng: StdRng,
    state: usize,
    elapsed: Sum2,
    jumps: usize,
    max_steps: usize,
}

impl Walk<'_> {
    /// Current state.
    pub fn state(&self) -> usize {
        self.state
    }

    /// Time since the start, as a compensated sum of the residence times.
    pub fn elapsed(&self) -> f64 {
        self.elapsed.value()
    }

    /// Number of events drawn since the start.
    pub fn jumps(&self) -> usize {
        self.jumps
    }

    /// Draw events until `stop` holds in the current state, no channel is
    /// left, or the step limit is reached. The state the walk is in when the
    /// call is made is tested first.
    pub fn run_until(&mut self, stop: impl Fn(usize) -> bool) -> WalkEnd {
        loop {
            if stop(self.state) {
                return WalkEnd::Reached;
            }
            if self.next().is_none() {
                return if self.table.row(self.state).is_empty() {
                    WalkEnd::Trapped
                } else {
                    WalkEnd::StepLimit
                };
            }
        }
    }
}

impl Iterator for Walk<'_> {
    type Item = Jump;

    fn next(&mut self) -> Option<Jump> {
        if self.jumps >= self.max_steps {
            return None;
        }
        let from = self.state;
        let to = self.table.pick(from, full_uniform(&mut self.rng))?;
        let residence_time = self.table.wait(from, full_uniform(&mut self.rng));
        self.state = to;
        self.elapsed.add(residence_time);
        self.jumps += 1;
        Some(Jump {
            from,
            to,
            residence_time,
        })
    }
}

/// Uniform number in `(0, 1)` with 53 significant bits at every magnitude.
///
/// Leading zero bits are replaced by fresh ones, so the spacing shrinks with
/// the number instead of staying at `2^-53`.
fn full_uniform(rng: &mut StdRng) -> f64 {
    let mut zeros = 0;
    let mut bits = rng.next_u64();
    if bits == 0 {
        zeros = 64;
        bits = rng.next_u64() | 1;
    }
    let lead = u64::from(bits.leading_zeros());
    bits <<= lead;
    if lead > 11 {
        bits |= rng.next_u64() >> (64 - lead);
    }
    (bits >> 11) as f64 * f64::from_bits((1023 - 53 - lead - zeros) << 52)
}

/// Rejection-free event table built by [`super::build_rate_table`].
///
/// The channels of each state are stored in ascending order of their rates
/// with running compensated sums, and one uniform number picks a channel by
/// binary search. The ascending order is what keeps rare channels: the
/// `m`-th smallest rate is at least `1/m` of the sum it completes, so its
/// share of the table has a relative error of a few `m` units in the last
/// place, whatever the span of the rates. In any other order a small rate can
/// vanish in a large sum.
///
/// The raw rates stay next to the sums. The long-time quantities
/// ([`Self::mean_first_passage_times`], [`Self::committors`],
/// [`Self::stationary_distribution`]) are computed from them by elimination
/// without subtraction, so none of them loses digits to the spread of the
/// time scales.
#[derive(Clone, Debug, PartialEq)]
pub struct RateTable {
    offsets: Vec<usize>,
    targets: Vec<usize>,
    rates: Vec<f64>,
    cumulative: Vec<f64>,
    escape: Vec<f64>,
    pruned: Vec<f64>,
    kinds: Vec<StateKind>,
    balance: Option<BalanceTest>,
}

impl RateTable {
    /// `channels` are sorted by `(from, to)`, positive and free of repeats.
    /// With `reversible`, the two directions of a pair are pruned together.
    pub(super) fn assemble(
        n_states: usize,
        channels: &[Channel],
        floor: f64,
        reversible: bool,
        balance: Option<BalanceTest>,
    ) -> Result<Self, FluxError> {
        let reverse = |channel: &Channel| {
            channels
                .binary_search_by_key(&(channel.to, channel.from), |c| (c.from, c.to))
                .map_or(0.0, |at| channels[at].rate)
        };
        let mut table = Self {
            offsets: Vec::with_capacity(n_states + 1),
            targets: Vec::with_capacity(channels.len()),
            rates: Vec::with_capacity(channels.len()),
            cumulative: Vec::with_capacity(channels.len()),
            escape: Vec::with_capacity(n_states),
            pruned: Vec::with_capacity(n_states),
            kinds: Vec::with_capacity(n_states),
            balance,
        };
        table.offsets.push(0);
        let mut entered = vec![false; n_states];
        let mut rest = channels;
        for state in 0..n_states {
            let (own, others) = rest.split_at(rest.partition_point(|c| c.from == state));
            rest = others;
            let (mut kept, dropped): (Vec<&Channel>, Vec<&Channel>) = own
                .iter()
                .partition(|c| c.rate >= floor || (reversible && reverse(c) >= floor));
            kept.sort_by(|a, b| a.rate.total_cmp(&b.rate).then(a.to.cmp(&b.to)));
            let start = table.rates.len();
            let mut sum = Sum2::new();
            for channel in &kept {
                entered[channel.to] = true;
                sum.add(channel.rate);
                table.targets.push(channel.to);
                table.rates.push(channel.rate);
                table.cumulative.push(sum.value());
            }
            let total = exact_sum_f64(&table.rates[start..]);
            if !total.is_finite() {
                return Err(FluxError::NonFinite("escape rate of a state"));
            }
            if let Some(last) = table.cumulative[start..].last_mut() {
                *last = total;
            }
            let lost: Vec<f64> = dropped.iter().map(|c| c.rate).collect();
            table.offsets.push(table.rates.len());
            table.escape.push(total);
            table.pruned.push(exact_sum_f64(&lost));
            table.kinds.push(if !kept.is_empty() {
                StateKind::Active
            } else if !lost.is_empty() {
                StateKind::Frozen
            } else {
                StateKind::Isolated
            });
        }
        for (kind, entered) in table.kinds.iter_mut().zip(entered) {
            if *kind == StateKind::Isolated && entered {
                *kind = StateKind::Absorbing;
            }
        }
        Ok(table)
    }

    fn row(&self, state: usize) -> std::ops::Range<usize> {
        self.offsets[state]..self.offsets[state + 1]
    }

    /// Number of states.
    pub fn n_states(&self) -> usize {
        self.escape.len()
    }

    /// What each state can do.
    pub fn kinds(&self) -> &[StateKind] {
        &self.kinds
    }

    /// Total rate out of each state, `k_i = sum_j k_{i -> j}`, correctly
    /// rounded. Zero for a state without channels.
    pub fn escape_rates(&self) -> &[f64] {
        &self.escape
    }

    /// Total rate that [`super::NetworkConfig::min_rate`] removed from each
    /// state.
    pub fn pruned_rates(&self) -> &[f64] {
        &self.pruned
    }

    /// Start of each state's channels in [`Self::targets`], [`Self::rates`]
    /// and [`Self::cumulative`], one more entry than there are states.
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Target of every channel, state by state, in ascending order of rate.
    pub fn targets(&self) -> &[usize] {
        &self.targets
    }

    /// Rate of every channel, in the order of [`Self::targets`].
    pub fn rates(&self) -> &[f64] {
        &self.rates
    }

    /// Running sums of [`Self::rates`], restarted at each state. The last sum
    /// of a state is its entry in [`Self::escape_rates`].
    pub fn cumulative(&self) -> &[f64] {
        &self.cumulative
    }

    /// Channels of `state` as `(target, rate)` in ascending order of rate,
    /// empty for a state that has none or is not in the table.
    pub fn channels(&self, state: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let row = if state < self.n_states() {
            self.row(state)
        } else {
            0..0
        };
        row.map(|at| (self.targets[at], self.rates[at]))
    }

    /// Rate `k_{from -> to}`, zero when there is no such channel.
    pub fn rate(&self, from: usize, to: usize) -> f64 {
        self.channels(from)
            .find(|&(target, _)| target == to)
            .map_or(0.0, |(_, rate)| rate)
    }

    /// How far the input was from detailed balance, when it was enforced.
    pub fn balance(&self) -> Option<&BalanceTest> {
        self.balance.as_ref()
    }

    /// Probability of the rarest channel of `state`, `None` without channels.
    pub fn smallest_probability(&self, state: usize) -> Option<f64> {
        let (_, rate) = self.channels(state).next()?;
        Some(rate / self.escape[state])
    }

    /// Largest relative error with which a [`Walk`] realizes the probability
    /// of any channel of `state`: `8 n u` for `n` channels, `u = 2^-53`.
    ///
    /// Each stored sum is within `u` of the exact one to first order (Ogita,
    /// Rump, and Oishi 2005), the uniform number adds `2 u` and its product
    /// with the escape rate `u`. The `m`-th smallest rate is at least `1/m`
    /// of the sum it completes, so a relative shift of both ends of its
    /// interval by `4 u` changes the width by at most `4 (2m - 1) u`; the
    /// escape rate adds a common `u`.
    ///
    /// A caller that passes its own uniform number to [`Self::select`] adds
    /// the spacing of that number, `2^-53` in absolute terms for the usual
    /// generators.
    pub fn probability_error_bound(&self, state: usize) -> f64 {
        4.0 * f64::EPSILON * self.channels(state).count() as f64
    }

    fn check_draw(&self, state: usize, u: f64) -> Result<(), FluxError> {
        self.check_state(state)?;
        if !(0.0..1.0).contains(&u) {
            return Err(FluxError::InvalidConfig(
                "a uniform number must lie in [0, 1)",
            ));
        }
        Ok(())
    }

    fn check_state(&self, state: usize) -> Result<(), FluxError> {
        if state < self.n_states() {
            Ok(())
        } else {
            Err(FluxError::InvalidConfig(
                "a state index lies outside the rate table",
            ))
        }
    }

    /// Target of the event that the uniform number `u` in `[0, 1)` selects,
    /// `None` when no channel leaves `state`.
    ///
    /// The channel `m` with `C_{m-1} <= u k_i < C_m` is found by binary
    /// search in the running sums `C`, so the target is a monotone step
    /// function of `u`.
    pub fn select(&self, state: usize, u: f64) -> Result<Option<usize>, FluxError> {
        self.check_draw(state, u)?;
        Ok(self.pick(state, u))
    }

    fn pick(&self, state: usize, u: f64) -> Option<usize> {
        let row = self.row(state);
        let last = row.len().checked_sub(1)?;
        // For u < 1 the product rounds below a normal escape rate. A
        // subnormal one can round back up to it.
        let threshold = u * self.escape[state];
        let at = self.cumulative[row.clone()].partition_point(|&sum| sum <= threshold);
        Some(self.targets[row.start + at.min(last)])
    }

    /// Residence time `-ln(1 - u) / k_i` for the uniform number `u` in
    /// `[0, 1)`, `None` when no channel leaves `state`.
    pub fn residence_time(&self, state: usize, u: f64) -> Result<Option<f64>, FluxError> {
        self.check_draw(state, u)?;
        Ok((!self.row(state).is_empty()).then(|| self.wait(state, u)))
    }

    fn wait(&self, state: usize, u: f64) -> f64 {
        -rgsafemath_core::ln1p_certified(-u) / self.escape[state]
    }

    /// Start a trajectory in `start`.
    ///
    /// The seed fixes the trajectory. Give every replica its own seed.
    pub fn walk(&self, start: usize, config: &RateTableConfig) -> Result<Walk<'_>, FluxError> {
        self.check_state(start)?;
        if config.max_steps == 0 {
            return Err(FluxError::InvalidConfig("max_steps must be at least 1"));
        }
        Ok(Walk {
            table: self,
            rng: StdRng::seed_from_u64(config.seed),
            state: start,
            elapsed: Sum2::new(),
            jumps: 0,
            max_steps: config.max_steps,
        })
    }

    /// Off-diagonal rates as `(from, to, rate)`, sorted by `(from, to)`.
    pub fn off_diagonal(&self) -> Vec<(usize, usize, f64)> {
        let mut triplets: Vec<(usize, usize, f64)> = (0..self.n_states())
            .flat_map(|from| self.channels(from).map(move |(to, rate)| (from, to, rate)))
            .collect();
        triplets.sort_by_key(|&(from, to, _)| (from, to));
        triplets
    }

    /// Generator of the master equation `dp/dt = p Q`.
    pub fn generator(&self) -> Generator {
        let mut offsets = vec![0];
        let mut columns = Vec::with_capacity(self.rates.len() + self.n_states());
        let mut values = Vec::with_capacity(columns.capacity());
        for state in 0..self.n_states() {
            let mut row: Vec<(usize, f64)> = self.channels(state).collect();
            row.push((state, 0.0 - self.escape[state]));
            row.sort_by_key(|&(column, _)| column);
            columns.extend(row.iter().map(|entry| entry.0));
            values.extend(row.iter().map(|entry| entry.1));
            offsets.push(columns.len());
        }
        Generator {
            offsets,
            columns,
            values,
        }
    }

    fn members(&self, states: &[usize], context: &'static str) -> Result<Vec<bool>, FluxError> {
        if states.is_empty() {
            return Err(FluxError::EmptyInput(context));
        }
        let mut member = vec![false; self.n_states()];
        for &state in states {
            self.check_state(state)?;
            member[state] = true;
        }
        Ok(member)
    }

    fn sources(&self) -> Vec<Vec<usize>> {
        let mut sources = vec![Vec::new(); self.n_states()];
        for state in 0..self.n_states() {
            for (target, _) in self.channels(state) {
                sources[target].push(state);
            }
        }
        sources
    }

    /// Solve `A x = b` on the states that `open` names, where every channel
    /// to another state counts as an exit. Each open state must be able to
    /// leave the set. Entries outside it stay zero.
    fn solve_open(
        &self,
        open: &[bool],
        source: impl Fn(usize) -> f64,
        context: &'static str,
    ) -> Result<Vec<f64>, FluxError> {
        let states: Vec<usize> = (0..self.n_states()).filter(|&s| open[s]).collect();
        let mut local = vec![usize::MAX; self.n_states()];
        for (at, &state) in states.iter().enumerate() {
            local[state] = at;
        }
        let mut rows = Vec::with_capacity(states.len());
        let mut exits = Vec::with_capacity(states.len());
        for &state in &states {
            let mut row = Vec::new();
            let mut leaving = Sum2::new();
            for (target, rate) in self.channels(state) {
                if open[target] {
                    row.push((local[target], rate));
                } else {
                    leaving.add(rate);
                }
            }
            row.sort_by_key(|&(target, _)| target);
            rows.push(row);
            exits.push(leaving.value());
        }
        let mut values: Vec<f64> = states.iter().map(|&state| source(state)).collect();
        // The states can leave the set, so only an underflow stops the
        // elimination.
        Elimination::absorbing(rows, exits)
            .map_err(|_| FluxError::NonFinite(context))?
            .solve(&mut values);
        if values.iter().any(|value| !value.is_finite()) {
            return Err(FluxError::NonFinite(context));
        }
        let mut solution = vec![0.0; self.n_states()];
        for (&state, value) in states.iter().zip(values) {
            solution[state] = value;
        }
        Ok(solution)
    }

    /// States from which a trajectory can end up where no state of `target`
    /// is reachable.
    fn at_risk(&self, target: &[bool]) -> Vec<bool> {
        let sources = self.sources();
        let goals = (0..self.n_states()).filter(|&state| target[state]);
        let arrives = reaching(goals, &sources, |_| false);
        let lost = (0..self.n_states()).filter(|&state| !arrives[state]);
        reaching(lost, &sources, |state| target[state])
    }

    /// Whether a trajectory from each state can miss all of `targets`.
    pub(crate) fn can_miss(&self, targets: &[usize]) -> Result<Vec<bool>, FluxError> {
        Ok(self.at_risk(&self.members(targets, "absorbing states")?))
    }

    /// Mean time to reach any of `targets` from each state.
    ///
    /// Zero on the targets and infinite where a trajectory can end up
    /// somewhere from which no target is reachable. Elsewhere the times solve
    /// `sum_j k_{i -> j} (t_i - t_j) = 1`.
    pub fn mean_first_passage_times(&self, targets: &[usize]) -> Result<Vec<f64>, FluxError> {
        let target = self.members(targets, "first-passage targets")?;
        let at_risk = self.at_risk(&target);
        let certain: Vec<bool> = (0..self.n_states())
            .map(|state| !target[state] && !at_risk[state])
            .collect();
        let mut times = self.solve_open(&certain, |_| 1.0, "mean first-passage time")?;
        for (time, &risk) in times.iter_mut().zip(&at_risk) {
            if risk {
                *time = f64::INFINITY;
            }
        }
        Ok(times)
    }

    /// Probability of reaching `to` before `from` out of each state, the
    /// forward committor.
    ///
    /// One on `to`, zero on `from` and on every state that cannot reach `to`
    /// without passing `from`. A trajectory that ends in another trap counts
    /// as not reaching `to`. Small probabilities keep their relative
    /// accuracy; for one minus a committor close to one, swap the two sets.
    pub fn committors(&self, from: &[usize], to: &[usize]) -> Result<Vec<f64>, FluxError> {
        let origin = self.members(from, "committor origin states")?;
        let goal = self.members(to, "committor goal states")?;
        if origin.iter().zip(&goal).any(|(&a, &b)| a && b) {
            return Err(FluxError::InvalidConfig(
                "a state is both the origin and the goal of a committor",
            ));
        }
        let mut open = reaching(to.iter().copied(), &self.sources(), |state| origin[state]);
        for (open, &goal) in open.iter_mut().zip(&goal) {
            *open &= !goal;
        }
        let into_goal = |state: usize| {
            let mut sum = Sum2::new();
            for (target, rate) in self.channels(state) {
                if goal[target] {
                    sum.add(rate);
                }
            }
            sum.value()
        };
        let mut committors = self.solve_open(&open, into_goal, "committor")?;
        for (value, &goal) in committors.iter_mut().zip(&goal) {
            // The exact value lies in [0, 1]; rounding can pass one.
            *value = if goal { 1.0 } else { value.min(1.0) };
        }
        Ok(committors)
    }

    /// Stationary distribution `p Q = 0`, normalized to one.
    ///
    /// It is unique when the states that a trajectory cannot leave for good
    /// form a single class; the transient states have weight zero. With more
    /// than one such class the error reports their number.
    pub fn stationary_distribution(&self) -> Result<Vec<f64>, FluxError> {
        let successors: Vec<Vec<usize>> = (0..self.n_states())
            .map(|state| self.channels(state).map(|(target, _)| target).collect())
            .collect();
        let (class, classes) = communicating_classes(&successors);
        let mut closed = vec![true; classes];
        for (state, targets) in successors.iter().enumerate() {
            if targets.iter().any(|&target| class[target] != class[state]) {
                closed[class[state]] = false;
            }
        }
        let recurrent = closed.iter().filter(|&&closed| closed).count();
        if recurrent != 1 {
            return Err(FluxError::NotConnected {
                context: "stationary distribution",
                parts: recurrent,
            });
        }
        let states: Vec<usize> = (0..self.n_states())
            .filter(|&state| closed[class[state]])
            .collect();
        let mut local = vec![usize::MAX; self.n_states()];
        for (at, &state) in states.iter().enumerate() {
            local[state] = at;
        }
        let rows = states
            .iter()
            .map(|&state| {
                let mut row: Vec<(usize, f64)> = self
                    .channels(state)
                    .map(|(target, rate)| (local[target], rate))
                    .collect();
                row.sort_by_key(|&(target, _)| target);
                row
            })
            .collect();
        let weights = Elimination::recurrent(rows)
            .map_err(|_| FluxError::NonFinite("stationary distribution"))?
            .stationary_weights();
        let mut total = Sum2::new();
        for &weight in &weights {
            total.add(weight);
        }
        let total = total.value();
        if !total.is_finite() {
            return Err(FluxError::NonFinite("stationary distribution"));
        }
        let mut distribution = vec![0.0; self.n_states()];
        for (&state, weight) in states.iter().zip(weights) {
            distribution[state] = weight / total;
        }
        Ok(distribution)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_uniform_number_reaches_below_the_53_bit_grid() {
        let mut rng = StdRng::seed_from_u64(7);
        let draws = 1 << 20;
        let mut below = 0;
        for _ in 0..draws {
            let u = full_uniform(&mut rng);
            assert!(u > 0.0 && u < 1.0);
            // On the 2^-53 grid a number below 2^-12 has at most 41
            // significant bits, so its last 12 fraction bits are zero.
            if u < f64::powi(2.0, -12) && u.to_bits() & 0xfff != 0 {
                below += 1;
            }
        }
        // 2^20 draws put 256 numbers below 2^-12, all but 2^-12 of them with
        // a bit in the lowest twelve: Poisson, so 256 - 6 * 16 at least.
        assert!(below >= 160, "{below}");
    }
}
