//! Stein control variates for the plane estimators.
//!
//! On a plane without walls the restricted Boltzmann density `ρ` decays at
//! infinity, so for any smooth in-plane field `φ`,
//! `⟨φ · P∇V⟩ = kT ⟨∇_∥ · φ⟩`, with `P` the projector onto the plane's
//! free directions (Barp et al., Bernoulli 28, 2181 (2022), on manifolds).
//! A linear model of the plane,
//!
//! `ν · ∇V ≈ u + h · r`, `r ≈ B P∇V`,
//!
//! for the arm `r` from a reference point, turns the fields `a` and
//! `(u + h · r) Bᵀe_j` into the estimators
//!
//! `⟨ν · ∇V⟩ ≈ mean[ν · ∇V - a · P∇V]`,
//!
//! `-⟨(ν · ∇V) r⟩ ≈ mean[-(ν · ∇V) r] + B mean[(u + h · r) P∇V - kT h]`.
//!
//! The constant `a` has no divergence. The second field has the divergence
//! `(B h)_j`, which gives the term `kT h`. The estimators are unbiased whatever
//! the model is, as long as it does not depend on the records it is applied to.
//! These are the zero-variance control variates of Assaraf and Caffarel
//! (Phys. Rev. Lett. 83, 4682 (1999)) and of Mira, Solgi and Imparato
//! (Stat. Comput. 23, 653 (2013)) on a plane. Two sources give the model:
//!
//! - [`HarmonicReference`] takes a Hessian `H₀` fixed before sampling,
//!   usually the saddle's: `H_∥ = P H₀ P`, `h = P H₀ ν`, `a = H_∥⁻¹ h`,
//!   `B = H_∥⁻¹` and `u = 0`. On a harmonic surface with Hessian `H₀` the
//!   mean force has zero variance. When `p` is the in-plane mean, so has the
//!   torque about the centroid, which is why the optimizer pivots on the
//!   previous centroid. The solves use only Hessian actions.
//! - [`GradientRegression`] fits the model to the sampled gradients, so it
//!   needs no Hessian and adapts to an anharmonic plane. On a harmonic
//!   surface both estimates have zero variance for every plane and pivot.
//!
//! Both solve their linear systems by conjugate gradients.

use std::ops::Range;

use ndarray::{Array1, Array2, ArrayView1, Axis, s};

use super::anharmonic::hessian_action;
use crate::parallel::try_map;
use rgsaddle::stats::Rng;
use rgsaddle::{PointSurface, SaddleError};

/// Random directions along which the held-out error of a torque fit is
/// measured.
const PROBES: usize = 3;

/// The torque part of a linear model of the plane, see the
/// [module docs](self).
pub(crate) trait PlaneModel {
    /// `h`.
    fn coupling(&self) -> &Array1<f64>;

    /// `B w` for `w` in the plane. `None` when the model has no inverse.
    fn arm(&mut self, w: &Array1<f64>) -> Result<Option<Array1<f64>>, SaddleError>;

    /// What the control variate adds to a block torque, from the block mean
    /// of `(u + h · r) P∇V`.
    fn torque(
        &mut self,
        weighted: ArrayView1<f64>,
        thermal: f64,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let mut centred = weighted.to_owned();
        centred.scaled_add(-thermal, self.coupling());
        self.arm(&centred)
    }
}

/// A Hessian fixed before sampling, for the control variates of
/// [`sample_plane`](crate::ohtst::sample_plane): the Hessian of the
/// sampled surface at [`Self::point`], usually the saddle.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct HarmonicReference {
    /// Where the Hessian is taken, in the coordinates of the sampled
    /// surface.
    pub point: Array1<f64>,
    /// Gradient-difference step for Hessian actions when the surface has
    /// no analytic one, in its length unit.
    pub hvp_step: f64,
    /// Relative residual at which the conjugate-gradient solves stop.
    pub tolerance: f64,
}

impl HarmonicReference {
    /// The Hessian at `point`, with a difference step of `1e-4` and a
    /// solve tolerance of `1e-8`.
    #[must_use]
    pub fn new(point: Array1<f64>) -> Self {
        Self {
            point,
            hvp_step: 1.0e-4,
            tolerance: 1.0e-8,
        }
    }

    /// Set [`Self::point`].
    #[must_use]
    pub fn with_point(mut self, point: Array1<f64>) -> Self {
        self.point = point;
        self
    }

    /// Set [`Self::hvp_step`].
    #[must_use]
    pub fn with_hvp_step(mut self, hvp_step: f64) -> Self {
        self.hvp_step = hvp_step;
        self
    }

    /// Set [`Self::tolerance`].
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    pub(crate) fn check(&self) -> Result<(), SaddleError> {
        if !self.point.iter().all(|x| x.is_finite()) {
            return Err(SaddleError::NonFinite("harmonic reference point"));
        }
        if !(self.hvp_step.is_finite() && self.hvp_step > 0.0) {
            return Err(SaddleError::Invalid(
                "the reference difference step must be finite and positive".into(),
            ));
        }
        if !(self.tolerance > 0.0 && self.tolerance < 1.0) {
            return Err(SaddleError::Invalid(
                "the reference solve tolerance must lie in (0, 1)".into(),
            ));
        }
        Ok(())
    }
}

/// The reference Hessian restricted to one plane.
pub(crate) struct PlaneControl<'a, S> {
    surface: &'a S,
    reference: &'a HarmonicReference,
    held: Vec<Array1<f64>>,
    /// `h = P H₀ ν`.
    coupling: Array1<f64>,
    /// `a = H_∥⁻¹ h`.
    coefficient: Array1<f64>,
    pub(crate) evaluations: usize,
}

impl<'a, S: PointSurface> PlaneControl<'a, S> {
    /// `held` is orthonormal and starts with the plane normal. `None` when
    /// `H_∥` is not positive along the first solve.
    pub(crate) fn new(
        surface: &'a S,
        reference: &'a HarmonicReference,
        held: &[Array1<f64>],
    ) -> Result<Option<Self>, SaddleError> {
        let normal = &held[0];
        if reference.point.len() != normal.len() {
            return Err(SaddleError::Shape(
                "the harmonic reference differs in length from the plane".into(),
            ));
        }
        let mut control = Self {
            surface,
            reference,
            held: held.to_vec(),
            coupling: Array1::zeros(normal.len()),
            coefficient: Array1::zeros(normal.len()),
            evaluations: 0,
        };
        let mut coupling = control.apply(normal)?;
        control.project(&mut coupling);
        let Some(coefficient) = control.arm(&coupling)? else {
            return Ok(None);
        };
        control.coupling = coupling;
        control.coefficient = coefficient;
        Ok(Some(control))
    }

    /// Mean of `ν · ∇V` over a block after its control variate, from the
    /// block means of `ν · ∇V` and `P∇V`.
    pub(crate) fn force(&self, along: f64, gradient: ArrayView1<f64>) -> f64 {
        along - self.coefficient.dot(&gradient)
    }

    fn project(&self, v: &mut Array1<f64>) {
        for direction in &self.held {
            let c = direction.dot(v);
            v.scaled_add(-c, direction);
        }
    }

    fn apply(&mut self, v: &Array1<f64>) -> Result<Array1<f64>, SaddleError> {
        hessian_action(
            self.surface,
            self.reference.point.view(),
            v,
            self.reference.hvp_step,
            &mut self.evaluations,
        )
    }
}

impl<S: PointSurface> PlaneModel for PlaneControl<'_, S> {
    fn coupling(&self) -> &Array1<f64> {
        &self.coupling
    }

    /// `H_∥⁻¹ w`. `None` when a search direction meets non-positive
    /// curvature.
    fn arm(&mut self, w: &Array1<f64>) -> Result<Option<Array1<f64>>, SaddleError> {
        let (surface, reference) = (self.surface, self.reference);
        let held = std::mem::take(&mut self.held);
        let mut evaluations = 0;
        let solution = conjugate_gradients(
            |v| {
                hessian_action(
                    surface,
                    reference.point.view(),
                    v,
                    reference.hvp_step,
                    &mut evaluations,
                )
            },
            w,
            &held,
            reference.tolerance,
        );
        self.held = held;
        self.evaluations += evaluations;
        solution
    }
}

/// Stein control variates fitted to the sampled gradients.
///
/// With `P` the projector onto the free directions of the plane and `r` the
/// arm from a reference point, the block averages become
///
/// `⟨ν · ∇V⟩ ≈ mean[ν · ∇V - a · P∇V]`,
///
/// `-⟨(ν · ∇V) r⟩ ≈ mean[-(ν · ∇V) r] + B mean[(u + h · r) P∇V - kT h]`,
///
/// where the added terms have mean zero for any `a`, `B`, `u` and `h`. Three
/// regressions give those, so no Hessian is needed: `a` of `ν · ∇V` on
/// `P∇V`, the line `u + h · r` of `ν · ∇V` on the arm, and `B` of
/// `(ν · ∇V) r` on `(u + h · r) P∇V`. The arm starts at the mean
/// configuration of the plane, cleaned by its own control variate. On a
/// harmonic plane every relation is linear, so nothing is left of the
/// variance once the records outnumber the free directions; on an anharmonic
/// plane the fit is the best linear model at the sampled temperature rather
/// than at one stationary point.
///
/// - *Unbiased.* The blocks are split into [`Self::folds`] contiguous folds.
///   The model applied to a fold has seen neither its records nor those
///   within the correlation width of it.
/// - *Regularized.* Every fit is a ridge regression that leaves out two
///   folds. The ridge of a fold is the candidate of [`Self::ridges`] with
///   the smallest prediction error on the second fold, summed over the
///   choices of that fold, separately for the force and the torque.
///   Leaving the records uncontrolled is always a candidate, and the one
///   that wins when the records are too few to support a fit.
/// - *Averaged.* The model of a fold is the mean of the fits that scored
///   its ridge, the averaging of Jung and Hu, J. Nonparametr. Stat. 27, 167
///   (2015), doi:10.1080/10485252.2015.1010532. The squared error is
///   convex, so the mean model is expected to do no worse than the error
///   that chose the ridge, however few the records are.
///
/// Regularized zero-variance control variates and the cost of leaving the
/// regularization out are the subject of South, Oates, Mira and Drovandi,
/// Bayesian Anal. 18, 865 (2023), doi:10.1214/22-BA1328.
///
/// A plane needs three blocks to be fitted. With fewer the estimates stay
/// uncontrolled. The identity behind the fields has a surface term on a
/// hard wall, so a sampler with a region refuses control variates.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct GradientRegression {
    /// Folds of the cross-fitting, at least three. There is a fit for every
    /// pair, so the cost grows with the square, and each fit leaves out
    /// `2 / folds` of the records.
    pub folds: usize,
    /// Candidate ridges, in units of the mean variance of the regressors
    /// along the free directions of the plane.
    pub ridges: Vec<f64>,
    /// Relative residual at which the conjugate-gradient solves stop.
    pub tolerance: f64,
}

impl Default for GradientRegression {
    /// Ten folds, ridges from `1e-6` to `1` and a solve tolerance of `1e-8`.
    fn default() -> Self {
        Self {
            folds: 10,
            ridges: vec![1.0e-6, 1.0e-4, 1.0e-2, 1.0],
            tolerance: 1.0e-8,
        }
    }
}

impl GradientRegression {
    /// Set [`Self::folds`].
    #[must_use]
    pub fn with_folds(mut self, folds: usize) -> Self {
        self.folds = folds;
        self
    }

    /// Set [`Self::ridges`].
    #[must_use]
    pub fn with_ridges(mut self, ridges: Vec<f64>) -> Self {
        self.ridges = ridges;
        self
    }

    /// Set [`Self::tolerance`].
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// The first setting outside its domain.
    pub(crate) fn check(&self) -> Result<(), &'static str> {
        if self.folds < 3 {
            return Err("a gradient regression needs at least three folds");
        }
        if self.ridges.is_empty() || !self.ridges.iter().all(|r| r.is_finite() && *r >= 0.0) {
            return Err("a gradient regression needs finite, non-negative ridges");
        }
        if !(self.tolerance > 0.0 && self.tolerance < 1.0) {
            return Err("the regression solve tolerance must lie in (0, 1)");
        }
        Ok(())
    }

    /// Controlled estimates of every block of `records`. `None` when the
    /// plane has no free direction or fewer than three blocks.
    pub(crate) fn apply(
        &self,
        records: &PlaneRecords,
        torques: bool,
    ) -> Result<Option<BlockEstimates>, SaddleError> {
        let blocks = records.along.len() / records.width;
        if records.free == 0 || blocks < 3 {
            return Ok(None);
        }
        let n = records.arms.ncols();
        let folds = self.folds.min(blocks);
        let fold = |j: usize| j * blocks / folds..(j + 1) * blocks / folds;
        // An infinite ridge leaves the records as they are.
        let mut ridges = self.ridges.clone();
        ridges.push(f64::INFINITY);
        ridges.sort_by(|a, b| b.total_cmp(a));
        let mut rng = Rng::new(1);
        let probes = Array2::from_shape_simple_fn((PROBES, n), || rng.normal());
        let fitter = Fitter {
            records,
            ridges: &ridges,
            shadows: records.arms.dot(&probes.t()),
            probes,
            torques,
            tolerance: self.tolerance,
        };

        let pairs: Vec<(usize, usize)> = (0..folds)
            .flat_map(|j| (j + 1..folds).map(move |k| (j, k)))
            .collect();
        let fits: Vec<Vec<Fit>> = try_map(pairs.len(), |pair| {
            let (j, k) = pairs[pair];
            fitter.fits([fold(j), fold(k)])
        })?;

        // The errors on one fold of a pair score the ridges of the other.
        let mut totals = vec![vec![Score::default(); ridges.len()]; folds];
        for (&(j, k), fits) in pairs.iter().zip(&fits) {
            for (ridge, fit) in fits.iter().enumerate() {
                totals[j][ridge].add(&fit.held_out[1].score);
                totals[k][ridge].add(&fit.held_out[0].score);
            }
        }
        let chosen: Vec<[usize; 2]> = totals
            .iter()
            .map(|totals| {
                [
                    Score::best(totals, |score| score.force),
                    Score::best(totals, |score| score.torque),
                ]
            })
            .collect();

        // The model of a fold is the mean of the fits that scored its ridge.
        // One more fit to all the other folds would not do: it has more
        // records than any of those, and a weak ridge that was right below
        // the number of regressors can be useless just above it.
        let weight = 1.0 / (folds - 1) as f64;
        let mut estimates = BlockEstimates {
            along: vec![0.0; blocks],
            torques: Array2::zeros((if torques { blocks } else { 0 }, n)),
        };
        let mut references = vec![Array1::<f64>::zeros(n); folds];
        for (&(j, k), fits) in pairs.iter().zip(&fits) {
            for (side, j) in [j, k].into_iter().enumerate() {
                let [force, torque] = chosen[j];
                for (sum, along) in estimates.along[fold(j)]
                    .iter_mut()
                    .zip(&fits[force].held_out[side].along)
                {
                    *sum += weight * along;
                }
                if torques {
                    estimates
                        .torques
                        .slice_mut(s![fold(j), ..])
                        .scaled_add(weight, &fits[torque].held_out[side].torques);
                    references[j].scaled_add(weight, &fits[torque].reference);
                }
            }
        }
        if torques {
            for (j, reference) in references.iter().enumerate() {
                for block in fold(j) {
                    estimates
                        .torques
                        .row_mut(block)
                        .scaled_add(-estimates.along[block], reference);
                }
            }
        }
        Ok(Some(estimates))
    }
}

/// Records of one plane, one row each, in whole blocks.
pub(crate) struct PlaneRecords {
    /// `ν · ∇V`.
    pub(crate) along: Vec<f64>,
    /// `P (q - p)`.
    pub(crate) arms: Array2<f64>,
    /// `P∇V`.
    pub(crate) gradients: Array2<f64>,
    /// Free directions of the plane.
    pub(crate) free: usize,
    pub(crate) thermal: f64,
    /// Records in a block.
    pub(crate) width: usize,
    /// Records over which the series is correlated.
    pub(crate) guard: usize,
}

/// Controlled estimates, one per block.
pub(crate) struct BlockEstimates {
    /// Means of `ν · ∇V`.
    pub(crate) along: Vec<f64>,
    /// Means of `-(ν · ∇V) (q - p)`, one row per block.
    pub(crate) torques: Array2<f64>,
}

/// Summed squared prediction errors on held-out records.
#[derive(Clone, Copy, Default)]
struct Score {
    force: f64,
    torque: f64,
}

impl Score {
    fn add(&mut self, other: &Self) {
        self.force += other.force;
        self.torque += other.torque;
    }

    /// The first of the smallest errors. The candidates come in descending
    /// order of the ridge, so a tie goes to the stronger one.
    fn best(scores: &[Self], error: impl Fn(&Self) -> f64) -> usize {
        let mut best = 0;
        for candidate in 1..scores.len() {
            if error(&scores[candidate]) < error(&scores[best]) {
                best = candidate;
            }
        }
        best
    }
}

/// What one fit gives on the two folds it leaves out.
struct Fit {
    /// Where the arm starts, from the plane's point.
    reference: Array1<f64>,
    held_out: [HeldOut; 2],
}

struct HeldOut {
    score: Score,
    /// Controlled block means of `ν · ∇V`.
    along: Vec<f64>,
    /// Controlled block means of `-(ν · ∇V) r`, for the arm `r` from the
    /// reference.
    torques: Array2<f64>,
}

/// The regressors of a ridge regression at its training records, centred.
struct Regressors {
    rows: Array2<f64>,
    mean: Array1<f64>,
    /// `X Xᵀ / N` when the records are fewer than the coordinates and
    /// `Xᵀ X / N`, the covariance `C`, otherwise. The fits are the same.
    gram: Array2<f64>,
    /// Mean variance along the free directions, the unit of the ridges.
    variance: f64,
    tolerance: f64,
}

impl Regressors {
    fn new(mut rows: Array2<f64>, free: usize, tolerance: f64) -> Self {
        let mean = rows
            .mean_axis(Axis(0))
            .unwrap_or_else(|| Array1::zeros(rows.ncols()));
        rows -= &mean;
        let count = rows.nrows().max(1) as f64;
        let gram = if rows.nrows() < rows.ncols() {
            rows.dot(&rows.t())
        } else {
            rows.t().dot(&rows)
        } / count;
        let variance = gram.diag().sum() / free as f64;
        Self {
            rows,
            mean,
            gram,
            variance,
            tolerance,
        }
    }

    fn by_record(&self) -> bool {
        self.rows.nrows() < self.rows.ncols()
    }

    /// `(G + μ)⁻¹ b`. Zero for an infinite ridge, for regressors that do not
    /// vary, and where the solve breaks down.
    fn solve(&self, b: &Array1<f64>, ridge: f64) -> Array1<f64> {
        let shift = ridge * self.variance;
        if !(shift.is_finite() && self.variance > 0.0) {
            return Array1::zeros(b.len());
        }
        let action = |v: &Array1<f64>| {
            let mut out = self.gram.dot(v);
            out.scaled_add(shift, v);
            Ok(out)
        };
        conjugate_gradients(action, b, &[], self.tolerance)
            .ok()
            .flatten()
            .unwrap_or_else(|| Array1::zeros(b.len()))
    }

    /// `(C + μ)⁻¹ mean[(x - x̄) y]` for a response `y` with one entry per
    /// training record.
    fn slope(&self, y: &Array1<f64>, ridge: f64) -> Array1<f64> {
        let count = self.rows.nrows().max(1) as f64;
        if self.by_record() {
            let centred = y - y.mean().unwrap_or(0.0);
            self.rows.t().dot(&self.solve(&centred, ridge)) / count
        } else {
            self.solve(&(self.rows.t().dot(y) / count), ridge)
        }
    }

    /// The training weights `β` with `β · y = w · slope(y)` for every `y`.
    fn weights(&self, w: &Array1<f64>, ridge: f64) -> Array1<f64> {
        let count = self.rows.nrows().max(1) as f64;
        if self.by_record() {
            self.solve(&self.rows.dot(w), ridge) / count
        } else {
            self.rows.dot(&self.solve(w, ridge)) / count
        }
    }
}

/// What every fit of one plane shares.
struct Fitter<'a> {
    records: &'a PlaneRecords,
    /// The candidates, in descending order.
    ridges: &'a [f64],
    probes: Array2<f64>,
    /// Every arm along every probe.
    shadows: Array2<f64>,
    torques: bool,
    tolerance: f64,
}

impl Fitter<'_> {
    /// The fits that leave out the blocks in `held_out`, one per ridge.
    fn fits(&self, held_out: [Range<usize>; 2]) -> Result<Vec<Fit>, SaddleError> {
        let records = self.records;
        let width = records.width;
        let folds = held_out.map(|blocks| blocks.start * width..blocks.end * width);
        let training: Vec<usize> = (0..records.along.len() / width * width)
            .filter(|i| {
                folds
                    .iter()
                    .all(|fold| i + records.guard < fold.start || *i >= fold.end + records.guard)
            })
            .collect();
        let regressors = |rows: &Array2<f64>| {
            Regressors::new(
                rows.select(Axis(0), &training),
                records.free,
                self.tolerance,
            )
        };
        let along: Array1<f64> = training.iter().map(|&i| records.along[i]).collect();
        let gradients = regressors(&records.gradients);
        let arms = self.torques.then(|| regressors(&records.arms));
        self.ridges
            .iter()
            .map(|&ridge| {
                let slope = gradients.slope(&along, ridge);
                let mut fit = Fit {
                    reference: Array1::zeros(records.arms.ncols()),
                    held_out: folds
                        .clone()
                        .map(|fold| self.force(fold, &slope, &along, &gradients.mean)),
                };
                if let Some(arms) = &arms {
                    let model =
                        RegressionModel::new(records, &training, &along, &gradients, arms, ridge);
                    self.torque(&mut fit, &folds, &training, model)?;
                }
                Ok(fit)
            })
            .collect()
    }

    /// Errors and block means of `ν · ∇V` on one fold.
    fn force(
        &self,
        fold: Range<usize>,
        slope: &Array1<f64>,
        along: &Array1<f64>,
        centre: &Array1<f64>,
    ) -> HeldOut {
        let records = self.records;
        let width = records.width;
        let residuals = &ArrayView1::from(&records.along[fold.clone()])
            - &records.gradients.slice(s![fold.clone(), ..]).dot(slope);
        let level = along.mean().unwrap_or(0.0) - slope.dot(centre);
        HeldOut {
            score: Score {
                force: residuals.iter().map(|r| (r - level).powi(2)).sum(),
                torque: 0.0,
            },
            along: residuals
                .exact_chunks(width)
                .into_iter()
                .map(|block| block.sum() / width as f64)
                .collect(),
            torques: Array2::zeros((
                if self.torques { fold.len() / width } else { 0 },
                slope.len(),
            )),
        }
    }

    /// Errors and block means of `-(ν · ∇V) r` on both folds.
    fn torque(
        &self,
        fit: &mut Fit,
        folds: &[Range<usize>; 2],
        training: &[usize],
        mut model: RegressionModel,
    ) -> Result<(), SaddleError> {
        let records = self.records;
        let width = records.width;
        let shifts = self.probes.dot(&model.reference);
        for (shadow, shift) in self.shadows.columns().into_iter().zip(&shifts) {
            let response = |i: usize| records.along[i] * (shadow[i] - shift);
            let observed: Array1<f64> = training.iter().map(|&i| response(i)).collect();
            let slope = model.weighted.slope(&observed, model.ridge);
            let level = observed.mean().unwrap_or(0.0) - slope.dot(&model.weighted.mean);
            for (held_out, fold) in fit.held_out.iter_mut().zip(folds) {
                let along = records.gradients.slice(s![fold.clone(), ..]).dot(&slope);
                held_out.score.torque += fold
                    .clone()
                    .zip(&along)
                    .map(|(i, along)| (response(i) - level - model.line[i] * along).powi(2))
                    .sum::<f64>();
            }
        }
        for (held_out, fold) in fit.held_out.iter_mut().zip(folds) {
            for (block, mut torque) in held_out.torques.rows_mut().into_iter().enumerate() {
                let first = fold.start + block * width;
                let mut weighted = Array1::zeros(torque.len());
                for i in first..first + width {
                    let along = records.along[i] / width as f64;
                    torque.scaled_add(-along, &records.arms.row(i));
                    torque.scaled_add(along, &model.reference);
                    weighted.scaled_add(model.line[i] / width as f64, &records.gradients.row(i));
                }
                if let Some(correction) = model.torque(weighted.view(), records.thermal)? {
                    torque += &correction;
                }
            }
        }
        fit.reference = model.reference;
        Ok(())
    }
}

/// The torque model of one fit.
struct RegressionModel<'a> {
    ridge: f64,
    /// `ν · ∇V` at the training records.
    along: &'a Array1<f64>,
    arms: &'a Regressors,
    /// Where the arm starts, from the plane's point.
    reference: Array1<f64>,
    /// `h`.
    coupling: Array1<f64>,
    /// `u + h · r` at every record.
    line: Array1<f64>,
    /// The regression on `(u + h · r) P∇V`.
    weighted: Regressors,
}

impl<'a> RegressionModel<'a> {
    fn new(
        records: &PlaneRecords,
        training: &[usize],
        along: &'a Array1<f64>,
        gradients: &Regressors,
        arms: &'a Regressors,
        ridge: f64,
    ) -> Self {
        // The mean arm after its control variate: the in-plane minimum of a
        // harmonic plane.
        let cleaning = gradients.weights(&gradients.mean, ridge);
        let reference = &arms.mean - &arms.rows.t().dot(&cleaning);
        let coupling = arms.slope(along, ridge);
        // The regression line does not depend on where the arm starts.
        let level = along.mean().unwrap_or(0.0) - coupling.dot(&arms.mean);
        let line = records.arms.dot(&coupling) + level;
        let mut weighted = records.gradients.select(Axis(0), training);
        for (mut row, &i) in weighted.rows_mut().into_iter().zip(training) {
            row *= line[i];
        }
        Self {
            ridge,
            along,
            arms,
            reference,
            coupling,
            line,
            weighted: Regressors::new(weighted, records.free, gradients.tolerance),
        }
    }
}

impl PlaneModel for RegressionModel<'_> {
    fn coupling(&self) -> &Array1<f64> {
        &self.coupling
    }

    fn arm(&mut self, w: &Array1<f64>) -> Result<Option<Array1<f64>>, SaddleError> {
        let weights = self.weighted.weights(w, self.ridge) * self.along;
        let mut arm = self.arms.rows.t().dot(&weights);
        arm.scaled_add(weights.sum(), &(&self.arms.mean - &self.reference));
        Ok(Some(arm))
    }
}

/// Solve `P H P x = P b` on the complement of the orthonormal `held`
/// directions by conjugate gradients, for `H` given by its action. Stops
/// at a relative residual of `tolerance` or after `2 m + 10` steps, `m`
/// the free dimension. `None` when a search direction meets non-positive
/// curvature.
pub(crate) fn conjugate_gradients<F>(
    mut apply: F,
    b: &Array1<f64>,
    held: &[Array1<f64>],
    tolerance: f64,
) -> Result<Option<Array1<f64>>, SaddleError>
where
    F: FnMut(&Array1<f64>) -> Result<Array1<f64>, SaddleError>,
{
    let project = |v: &mut Array1<f64>| {
        for direction in held {
            let c = direction.dot(v);
            v.scaled_add(-c, direction);
        }
    };
    let n = b.len();
    let mut r = b.clone();
    project(&mut r);
    let target = tolerance * r.dot(&r).sqrt();
    let mut x = Array1::zeros(n);
    if target == 0.0 {
        return Ok(Some(x));
    }
    let mut p = r.clone();
    let mut rr = r.dot(&r);
    let free = n.saturating_sub(held.len());
    for _ in 0..2 * free + 10 {
        let mut ap = apply(&p)?;
        project(&mut ap);
        let curvature = p.dot(&ap);
        if curvature.is_nan() || curvature <= 0.0 {
            return Ok(None);
        }
        let step = rr / curvature;
        x.scaled_add(step, &p);
        r.scaled_add(-step, &ap);
        let next = r.dot(&r);
        if next.sqrt() <= target {
            break;
        }
        p *= next / rr;
        p += &r;
        rr = next;
    }
    project(&mut x);
    Ok(Some(x))
}
