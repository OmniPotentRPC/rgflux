//! Subtraction-free elimination on the rates of a continuous-time chain.
//!
//! A chain is given by its off-diagonal rates `r_ij` and by the rate `e_i`
//! from each state into the absorbing set. Eliminating state `k` sends every
//! passage through it straight on:
//!
//! `s_k = e_k + sum_j r_kj`, `r_ij += r_ik r_kj / s_k`, `e_i += r_ik e_k / s_k`.
//!
//! The pivot `s_k` is summed afresh from the rates that remain (Grassmann,
//! Taksar, and Heyman 1985) and no diagonal is ever formed, so every
//! intermediate is a sum, a product or a quotient of non-negative numbers.
//! For `A x = b` with `A = diag(e + sum_j r_j) - r` and `b >= 0` the computed
//! `x` carries the entrywise relative error
//!
//! `|dx_i| / x_i <= (2/3)(2n + 5)(n + 2)(n + 3) u + O(u^2)`, `u = 2^-53`,
//!
//! whatever the condition number of `A` (Alfa, Xue, and Ye 2001, restated as
//! theorem 4.1 of Nguyen and Poloni 2015). The bound does not depend on the
//! order of elimination, so the order may keep the fill low: the next state is
//! the one with the smallest count of Markowitz (1957).

use std::collections::BTreeSet;

/// One eliminated state.
#[derive(Clone, Debug)]
struct Step {
    state: usize,
    /// Every rate that left the state when it was eliminated.
    pivot: f64,
    /// `(i, r_ik / s_k)` for the states that still fed it.
    inflow: Vec<(usize, f64)>,
    /// `(j, r_kj)` for the states it still fed.
    outflow: Vec<(usize, f64)>,
}

/// Factored chain, reusable for any number of right-hand sides.
#[derive(Clone, Debug)]
pub(super) struct Elimination {
    steps: Vec<Step>,
    kept: Option<usize>,
}

impl Elimination {
    /// Factor a chain in which every state can reach the absorbing set.
    ///
    /// Each row is sorted by target, without repeats and without its own
    /// state. `Err(k)` names a state that nothing leaves any more.
    pub(super) fn absorbing(rows: Vec<Vec<(usize, f64)>>, exits: Vec<f64>) -> Result<Self, usize> {
        Self::eliminate(rows, exits, false)
    }

    /// Factor a chain without exits in which every state reaches every other,
    /// keeping one state as the reference.
    pub(super) fn recurrent(rows: Vec<Vec<(usize, f64)>>) -> Result<Self, usize> {
        let exits = vec![0.0; rows.len()];
        Self::eliminate(rows, exits, true)
    }

    fn eliminate(
        mut rows: Vec<Vec<(usize, f64)>>,
        mut exits: Vec<f64>,
        keep_one: bool,
    ) -> Result<Self, usize> {
        let n = rows.len();
        let mut sources: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, row) in rows.iter().enumerate() {
            for &(j, _) in row {
                sources[j].push(i);
            }
        }
        // The count of Markowitz (1957) for a pivot on the diagonal: the largest
        // number of entries the step can create.
        let mut fill: Vec<usize> = (0..n).map(|i| rows[i].len() * sources[i].len()).collect();
        let mut queue: BTreeSet<(usize, usize)> =
            fill.iter().enumerate().map(|(i, &f)| (f, i)).collect();
        let mut steps = Vec::with_capacity(n);
        while let Some((_, k)) = queue.pop_first() {
            if keep_one && queue.is_empty() {
                return Ok(Self {
                    steps,
                    kept: Some(k),
                });
            }
            let outflow = std::mem::take(&mut rows[k]);
            let pivot = outflow.iter().fold(exits[k], |sum, &(_, rate)| sum + rate);
            if pivot <= 0.0 {
                return Err(k);
            }
            let feeding = std::mem::take(&mut sources[k]);
            let mut inflow = Vec::with_capacity(feeding.len());
            for &i in &feeding {
                let Ok(at) = rows[i].binary_search_by_key(&k, |&(j, _)| j) else {
                    continue;
                };
                let share = rows[i][at].1 / pivot;
                inflow.push((i, share));
                exits[i] += share * exits[k];
                rows[i] = reroute(&rows[i], k, share, &outflow, i, |j| sources[j].push(i));
            }
            for &(j, _) in &outflow {
                sources[j].retain(|&i| i != k);
            }
            for i in feeding.into_iter().chain(outflow.iter().map(|&(j, _)| j)) {
                let now = rows[i].len() * sources[i].len();
                if now != fill[i] {
                    queue.remove(&(fill[i], i));
                    queue.insert((now, i));
                    fill[i] = now;
                }
            }
            steps.push(Step {
                state: k,
                pivot,
                inflow,
                outflow,
            });
        }
        Ok(Self { steps, kept: None })
    }

    /// Overwrite `b` with the solution of `A x = b`.
    ///
    /// On a recurrent chain `A` is singular: `b` must be orthogonal to the
    /// stationary vector, and the solution is the one that vanishes at the
    /// reference state.
    pub(super) fn solve(&self, b: &mut [f64]) {
        for step in &self.steps {
            let carried = b[step.state];
            for &(i, share) in &step.inflow {
                b[i] += share * carried;
            }
        }
        if let Some(reference) = self.kept {
            b[reference] = 0.0;
        }
        for step in self.steps.iter().rev() {
            let onward: f64 = step.outflow.iter().map(|&(j, rate)| rate * b[j]).sum();
            b[step.state] = (b[step.state] + onward) / step.pivot;
        }
    }

    /// Stationary weights of a recurrent chain, largest near one, not
    /// normalized.
    pub(super) fn stationary_weights(&self) -> Vec<f64> {
        const LARGE: f64 = 1.0e150;
        // 2^-512: a power of two keeps every bit of a normal number.
        const SHRINK: f64 = f64::from_bits((1023 - 512) << 52);
        let mut weights = vec![0.0; self.steps.len() + usize::from(self.kept.is_some())];
        if let Some(reference) = self.kept {
            weights[reference] = 1.0;
        }
        for step in self.steps.iter().rev() {
            let weight: f64 = step
                .inflow
                .iter()
                .map(|&(i, share)| weights[i] * share)
                .sum();
            weights[step.state] = weight;
            if weight > LARGE {
                for value in &mut weights {
                    *value *= SHRINK;
                }
            }
        }
        weights
    }
}

/// `row` without `through`, plus `share` times `onward` without `own`.
///
/// `created` receives each target that `row` did not have before. A return
/// to the state itself is not progress, so it is dropped rather than kept as
/// a diagonal.
fn reroute(
    row: &[(usize, f64)],
    through: usize,
    share: f64,
    onward: &[(usize, f64)],
    own: usize,
    mut created: impl FnMut(usize),
) -> Vec<(usize, f64)> {
    let mut merged = Vec::with_capacity(row.len() + onward.len());
    let mut kept = row.iter().filter(|entry| entry.0 != through).peekable();
    let mut added = onward.iter().filter(|entry| entry.0 != own).peekable();
    loop {
        match (kept.peek(), added.peek()) {
            (Some(&&(j, rate)), Some(&&(l, extra))) if j == l => {
                merged.push((j, rate + share * extra));
                kept.next();
                added.next();
            }
            (Some(&&(j, rate)), Some(&&(l, _))) if j < l => {
                merged.push((j, rate));
                kept.next();
            }
            (_, Some(&&(l, extra))) => {
                created(l);
                merged.push((l, share * extra));
                added.next();
            }
            (Some(&&entry), None) => {
                merged.push(entry);
                kept.next();
            }
            (None, None) => return merged,
        }
    }
}

/// States from which `starts` can be reached, following `sources` backward
/// and never passing on from a state that `blocked` names.
pub(super) fn reaching(
    starts: impl IntoIterator<Item = usize>,
    sources: &[Vec<usize>],
    blocked: impl Fn(usize) -> bool,
) -> Vec<bool> {
    let mut found = vec![false; sources.len()];
    let mut stack: Vec<usize> = Vec::new();
    for start in starts {
        if !std::mem::replace(&mut found[start], true) {
            stack.push(start);
        }
    }
    while let Some(state) = stack.pop() {
        for &source in &sources[state] {
            if !blocked(source) && !std::mem::replace(&mut found[source], true) {
                stack.push(source);
            }
        }
    }
    found
}

/// Communicating class of every state and the number of classes: the strongly
/// connected components by the depth-first search of Tarjan (1972), without
/// recursion.
///
/// A class is numbered only after every class it leads to, so class `0` has
/// no way out.
pub(super) fn communicating_classes(successors: &[Vec<usize>]) -> (Vec<usize>, usize) {
    const UNSEEN: usize = usize::MAX;
    let n = successors.len();
    let mut order = vec![UNSEEN; n];
    let mut lowest = vec![0; n];
    let mut class = vec![UNSEEN; n];
    let mut open: Vec<usize> = Vec::new();
    let mut frames: Vec<(usize, usize)> = Vec::new();
    let mut seen = 0;
    let mut classes = 0;
    for root in 0..n {
        if order[root] != UNSEEN {
            continue;
        }
        frames.push((root, 0));
        while let Some(frame) = frames.last_mut() {
            let (state, edge) = *frame;
            if edge == 0 {
                order[state] = seen;
                lowest[state] = seen;
                seen += 1;
                open.push(state);
            }
            if let Some(&next) = successors[state].get(edge) {
                frame.1 += 1;
                if order[next] == UNSEEN {
                    frames.push((next, 0));
                } else if class[next] == UNSEEN {
                    lowest[state] = lowest[state].min(order[next]);
                }
                continue;
            }
            frames.pop();
            if let Some(&(parent, _)) = frames.last() {
                lowest[parent] = lowest[parent].min(lowest[state]);
            }
            if lowest[state] == order[state] {
                while let Some(member) = open.pop() {
                    class[member] = classes;
                    if member == state {
                        break;
                    }
                }
                classes += 1;
            }
        }
    }
    (class, classes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_follow_the_direction_of_the_channels() {
        // 0 <-> 1 -> 2 <-> 3, and 4 on its own.
        let successors = vec![vec![1], vec![0, 2], vec![3], vec![2], vec![]];
        let (class, count) = communicating_classes(&successors);
        assert_eq!(count, 3);
        assert_eq!(class[0], class[1]);
        assert_eq!(class[2], class[3]);
        assert!(class[2] < class[0], "a class is numbered after its targets");
        assert_ne!(class[4], class[0]);
        assert_ne!(class[4], class[2]);
    }

    #[test]
    fn a_long_chain_does_not_recurse() {
        let n = 200_000;
        let successors: Vec<Vec<usize>> = (0..n)
            .map(|i| if i + 1 < n { vec![i + 1] } else { vec![0] })
            .collect();
        assert_eq!(communicating_classes(&successors).1, 1);
    }

    #[test]
    fn a_closed_pair_without_exits_is_named() {
        let rows = vec![vec![(1, 1.0)], vec![(0, 1.0)], vec![]];
        let trapped = Elimination::absorbing(rows, vec![0.0, 0.0, 1.0]).expect_err("no way out");
        assert!(trapped < 2);
    }

    #[test]
    fn weights_past_the_exponent_range_are_rescaled() {
        // Each state is 1e200 times as likely as the one before it.
        let rows = vec![
            vec![(1, 1.0e100)],
            vec![(0, 1.0e-100), (2, 1.0e100)],
            vec![(1, 1.0e-100)],
        ];
        let chain = Elimination::recurrent(rows).expect("one class");
        let weights = chain.stationary_weights();
        assert!(weights.iter().all(|w| w.is_finite()), "{weights:?}");
        let ratio = weights[1] / weights[2];
        assert!((ratio - 1.0e-200).abs() < 1.0e-214, "{ratio:e}");
    }
}
