//! The maximum of the plane free energy, by Riemannian trust region on
//! rgmin's product manifold.
//!
//! A plane is a pivot `c` and a point `(ν, d)` of `S(U) × R`, the plane
//! `{q : ν · (q - c) = d}`. `S(U)` is the unit sphere of the subspace `U`
//! of normals that the sampler leaves free: the complement of its held
//! modes, rgmin's `ManifoldKind::sphere_excluding`, or the span of
//! [`PlaneOptimizerConfig::rotation_basis`] off them,
//! `ManifoldKind::sphere_within`. The offset `d` is a Euclidean factor
//! of weight one, so a trust radius is a length along the normal. The
//! weight of the sphere factor, or its `TangentMetric`, comes from
//! [`PlaneMetric`]. A plane that only turns or only moves keeps one
//! factor.
//!
//! Moving the pivot within the plane leaves the plane where it is. With
//! [`PlaneOptimizerConfig::recenter`] the gauge hook of rgmin's
//! `minimize_rtr_gauged` puts the pivot of every accepted plane at the
//! centroid of its sample with `d = 0`, so the plane turns about that
//! centroid, where turning and moving decouple in the harmonic limit.
//!
//! The trust region minimizes `-A`. Its gradient is the sampled one,
//! `∂A/∂d = ⟨ν · ∇V⟩` and `∂A/∂ν` the torque about the pivot, which is
//! [`PlaneSample::grad_normal`] of the plane. Every plane is sampled with
//! the same seed and burn-in, so the samples of nearby planes share their
//! noise, and the change of `A` from the current plane to a trial is the
//! trapezoid of their gradients along the chord between them. The trust
//! region compares that change with its model to accept the trial and to
//! size the next radius. The model Hessian is the harmonic one of
//! [`PlaneMetric::Harmonic`], or one curvature per factor measured along
//! every trial step.
//!
//! The test of the two halves of a sample refuses up to two in a thousand
//! equilibrated samples by chance, and a search takes tens of them. A
//! refused plane is therefore sampled again, with the next seed, up to
//! [`PlaneOptimizerConfig::retries`] times. A sampler that goes on from its
//! last configuration, as [`AnalyticSurfaceSampler`] does, has the refused
//! run as a longer burn-in, so a plane that was still relaxing can pass as
//! well. A plane that stays refused ends the search with its error.
//!
//! Sample sizing and convergence use separate tests. The sample size follows
//! the norm test of Byrd, Chin, Nocedal and Wu, Math. Program. 134, 127
//! (2012), doi:10.1007/s10107-012-0572-5:
//! when the variance of the mean gradient at an accepted plane exceeds
//! `θ² |g|²`, the sample grows by that ratio, up to
//! [`PlaneOptimizerConfig::max_records`], and the plane is sampled again.
//!
//! Convergence tests the translational and the orientational block of each
//! accepted plane, with `σ` the block error of the gradient `g`, `h` the
//! model curvature and `k` the [`PlaneOptimizerConfig::confidence`]. The
//! gradient must satisfy `|g| ≤ k σ`, and the step that reached the plane
//! `|s| ≤ k σ / h`, the same bound propagated through the model. The step
//! alone would not do. Inside the trust region it is `H⁻¹ g` and carries
//! the size of the gradient, but a step cut at the trust radius is shorter
//! and says nothing about it. An absolute step length `t`, the
//! [`PlaneOptimizerConfig::tolerance`], may stand in for the noise: then
//! `|s| ≤ t` and `|g| ≤ h t`, which keeps the next model step
//! `|H⁻¹ g| ≤ |g| / h` below `t` as well. Both must hold for
//! [`PlaneOptimizerConfig::patience`] accepted planes in a row. Iteration
//! and evaluation caps return a finite [`PlaneOptimum`] with a typed
//! [`PlaneOptimizerStatus`] rather than turning sampling noise into an
//! unbounded run.

use std::cell::RefCell;
use std::sync::Arc;

use ndarray::{Array1, Array2, ArrayView1, s};
use rgmin::manifold::{ManifoldKind, ProductFactor, ProductManifold, TangentMetric};
use rgmin::rtr::{RtrOptions, minimize_rtr_gauged};

use crate::ohtst::anharmonic::hessian_action;
use crate::ohtst::control::HarmonicReference;
#[cfg(test)]
use crate::ohtst::sample::sample_plane_with_sampler;
use crate::ohtst::sample::{
    AnalyticSurfaceSampler, LangevinConfig, PlaneSample, SampleOrigin, held_directions,
    mean_and_error, sample_plane_with_origin,
};
use rgsaddle::error::SaddleError;
use rgsaddle::minmode::PointSurface;
use rgsaddle::nichols::sym_eigh;
use rgsaddle::projector::HyperplaneSampler;
use rgsaddle::projector::{Hyperplane, orthonormal_rows};

/// Geometry of the normal in [`PlaneOptimizer`]. The offset along the
/// normal always has weight one.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub enum PlaneMetric {
    /// Weight `ℓ²` on the turn of the normal, with
    /// `ℓ = max_translation / max_rotation` of the
    /// [`PlaneOptimizerConfig`]: turning by the largest rotation is as far
    /// as moving by the largest translation. The model Hessian of each
    /// factor is a curvature measured from the change of the gradient
    /// along each trial step.
    #[default]
    Blocks,
    /// The harmonic Hessian at the reference point, usually the saddle,
    /// as a `TangentMetric`: `G = (kT/|λ₁|)(I + |λ₁| H∥⁺)` on the tangent
    /// space of the normal, with `λ₁ = νᵀH₀ν` at the start normal and
    /// `H∥` the Hessian within the start plane, off the held modes. `|λ₁|`
    /// times this metric, with `|λ₁|` on the offset, is the second
    /// derivative of `-A` for a quadratic saddle about its centroid, so the
    /// trust-region step is a harmonic Newton step. `H∥` comes from
    /// [`PlaneOptimizerConfig::metric_rank`] Lanczos steps of Hessian
    /// actions; directions they do not reach take `H∥⁺ = 0`.
    Harmonic(HarmonicReference),
}

/// Settings of [`PlaneOptimizer`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct PlaneOptimizerConfig {
    /// Sampling of each plane. Its records are the first sample size.
    /// Every plane has this burn-in and, until a sample is refused, this
    /// seed. [`PlaneOptimizer::run`] starts the first plane from its own
    /// point and every later one from the last configuration of the sample
    /// before.
    pub sampler: LangevinConfig,
    /// How often a plane is sampled again when its sample is refused with
    /// [`SaddleError::NotEquilibrated`]. Each further sample raises the seed
    /// by one, and the planes after it keep that seed.
    pub retries: usize,
    /// Largest sample, in records.
    pub max_records: usize,
    /// `θ` of the norm test. Zero keeps the sample size fixed.
    pub norm_test: f64,
    /// Largest trust radius, a mass-weighted length: the longest move of
    /// the plane along its normal in one step. The first radius is an
    /// eighth of it.
    pub max_translation: f64,
    /// Turn of the normal, in radians, that [`PlaneMetric::Blocks`] counts
    /// as long as [`Self::max_translation`].
    pub max_rotation: f64,
    /// Metric of the normal.
    pub metric: PlaneMetric,
    /// Lanczos steps of the in-plane Hessian for [`PlaneMetric::Harmonic`],
    /// one Hessian action each. At least the free dimension of the plane
    /// gives `H∥` exactly.
    pub metric_rank: usize,
    /// Rows spanning the directions the normal may take, such as the
    /// unstable mode and the softest modes in the plane. Their part along
    /// the held modes is dropped, and the start normal must lie in their
    /// span. `None` lets the normal take any direction off the held modes.
    pub rotation_basis: Option<Array2<f64>>,
    /// Move the plane along its normal.
    pub translate: bool,
    /// Turn the normal. Without translation the plane turns about its
    /// point.
    pub rotate: bool,
    /// Turn each accepted plane about the centroid of its sample: move the
    /// pivot there and the offset to zero. Applies only when
    /// [`Self::translate`] is set, because a plane that cannot move turns
    /// about its point.
    pub recenter: bool,
    /// `k` in the convergence test: at an accepted plane each gradient
    /// block is below `k` standard errors, and the step that reached the
    /// plane is below `k` errors propagated through the model curvature.
    pub confidence: f64,
    /// Step length `t` that counts as converged whatever the noise: a step
    /// below it passes, and so does a gradient block whose next model step
    /// would be below it. It is absolute. For the move of the plane it is a
    /// mass-weighted length, in the unit of [`Self::max_translation`], and
    /// for the turn of the normal an angle in radians. A plane that is off
    /// the maximum by `t` lies `h t² / 2` below it, with `h` the curvature of
    /// the free energy there, so `t` well below `(2 kT / h)^½` leaves the
    /// rate as it is. Zero, the default, converges by the noise alone.
    pub tolerance: f64,
    /// Converged accepted planes in a row that end [`PlaneOptimizer::run`].
    pub patience: usize,
    /// Outer trust-region iterations of [`PlaneOptimizer::run`], one trial
    /// plane each.
    pub max_iterations: usize,
    /// Hard cap on reported force/energy evaluations. It has to admit the
    /// first sample and, for [`PlaneMetric::Harmonic`], the Hessian actions
    /// of the metric before it.
    pub max_evaluations: usize,
}

impl Default for PlaneOptimizerConfig {
    fn default() -> Self {
        Self {
            sampler: LangevinConfig::default(),
            retries: 3,
            max_records: 16_000,
            norm_test: 0.5,
            max_translation: 0.1,
            max_rotation: 0.05,
            metric: PlaneMetric::Blocks,
            metric_rank: 32,
            rotation_basis: None,
            translate: true,
            rotate: true,
            recenter: true,
            confidence: 2.0,
            tolerance: 0.0,
            patience: 3,
            max_iterations: 100,
            max_evaluations: 10_000_000,
        }
    }
}

impl PlaneOptimizerConfig {
    /// Set [`Self::sampler`].
    #[must_use]
    pub fn with_sampler(mut self, sampler: LangevinConfig) -> Self {
        self.sampler = sampler;
        self
    }

    /// Set [`Self::retries`].
    #[must_use]
    pub fn with_retries(mut self, retries: usize) -> Self {
        self.retries = retries;
        self
    }

    /// Set [`Self::max_records`].
    #[must_use]
    pub fn with_max_records(mut self, max_records: usize) -> Self {
        self.max_records = max_records;
        self
    }

    /// Set [`Self::norm_test`].
    #[must_use]
    pub fn with_norm_test(mut self, norm_test: f64) -> Self {
        self.norm_test = norm_test;
        self
    }

    /// Set [`Self::max_translation`].
    #[must_use]
    pub fn with_max_translation(mut self, max_translation: f64) -> Self {
        self.max_translation = max_translation;
        self
    }

    /// Set [`Self::max_rotation`].
    #[must_use]
    pub fn with_max_rotation(mut self, max_rotation: f64) -> Self {
        self.max_rotation = max_rotation;
        self
    }

    /// Set [`Self::metric`].
    #[must_use]
    pub fn with_metric(mut self, metric: PlaneMetric) -> Self {
        self.metric = metric;
        self
    }

    /// Set [`Self::metric_rank`].
    #[must_use]
    pub fn with_metric_rank(mut self, metric_rank: usize) -> Self {
        self.metric_rank = metric_rank;
        self
    }

    /// Set [`Self::rotation_basis`].
    #[must_use]
    pub fn with_rotation_basis(mut self, rotation_basis: Array2<f64>) -> Self {
        self.rotation_basis = Some(rotation_basis);
        self
    }

    /// Set [`Self::translate`].
    #[must_use]
    pub fn with_translate(mut self, translate: bool) -> Self {
        self.translate = translate;
        self
    }

    /// Set [`Self::rotate`].
    #[must_use]
    pub fn with_rotate(mut self, rotate: bool) -> Self {
        self.rotate = rotate;
        self
    }

    /// Set [`Self::recenter`].
    #[must_use]
    pub fn with_recenter(mut self, recenter: bool) -> Self {
        self.recenter = recenter;
        self
    }

    /// Set [`Self::confidence`].
    #[must_use]
    pub fn with_confidence(mut self, confidence: f64) -> Self {
        self.confidence = confidence;
        self
    }

    /// Set [`Self::tolerance`].
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Set [`Self::patience`].
    #[must_use]
    pub fn with_patience(mut self, patience: usize) -> Self {
        self.patience = patience;
        self
    }

    /// Set [`Self::max_iterations`].
    #[must_use]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Set [`Self::max_evaluations`].
    #[must_use]
    pub fn with_max_evaluations(mut self, max_evaluations: usize) -> Self {
        self.max_evaluations = max_evaluations;
        self
    }

    /// Evaluations of one sample of `records` records.
    fn sample_cost(&self, records: usize) -> usize {
        self.sampler
            .burn_in
            .saturating_add(self.sampler.stride.saturating_mul(records))
            .saturating_add(1)
    }

    fn check(&self, dim: usize) -> Result<(), SaddleError> {
        self.sampler.check()?;
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !(positive(self.max_translation)
            && positive(self.max_rotation)
            && positive(self.confidence))
        {
            return Err(SaddleError::Invalid(
                "plane optimizer radii and confidence must be finite and positive".into(),
            ));
        }
        if !(self.norm_test.is_finite()
            && self.norm_test >= 0.0
            && self.tolerance.is_finite()
            && self.tolerance >= 0.0)
        {
            return Err(SaddleError::Invalid(
                "norm-test θ and tolerance must be finite and non-negative".into(),
            ));
        }
        if !(self.translate || self.rotate) {
            return Err(SaddleError::Invalid(
                "the plane optimizer has to translate, rotate, or both".into(),
            ));
        }
        if self.patience == 0
            || self.max_records < self.sampler.records
            || self.max_iterations == 0
            || self.max_evaluations < self.sample_cost(self.sampler.records)
        {
            return Err(SaddleError::Invalid(
                "optimizer caps must admit one iteration and the first sample".into(),
            ));
        }
        if let PlaneMetric::Harmonic(reference) = &self.metric {
            reference.check()?;
            if reference.point.len() != dim {
                return Err(SaddleError::Shape(
                    "the harmonic reference differs in length from the plane".into(),
                ));
            }
            if self.rotate && self.metric_rank == 0 {
                return Err(SaddleError::Invalid(
                    "the harmonic metric needs at least one Lanczos step".into(),
                ));
            }
        }
        if let Some(basis) = &self.rotation_basis
            && (basis.ncols() != dim || basis.iter().any(|v| !v.is_finite()))
        {
            return Err(SaddleError::Shape(
                "rotation basis rows must be finite and as long as the plane".into(),
            ));
        }
        Ok(())
    }
}

/// One accepted plane of [`PlaneOptimizer::run`], after any resampling.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct PlaneTrace {
    /// The plane.
    pub plane: Hyperplane,
    /// Mean force along the normal.
    pub normal_force: f64,
    /// Its block error.
    pub normal_force_error: f64,
    /// Length of the torque about the pivot, `∂A/∂ν` on the tangent space
    /// of the normal. Zero when the plane does not turn.
    pub rotation: f64,
    /// Root-sum-square block error of that torque.
    pub rotation_error: f64,
    /// Records in the sample.
    pub records: usize,
}

/// The converged plane of [`PlaneOptimizer::run`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneOptimizerStatus {
    /// Every gradient block and the step to the plane passed the
    /// convergence test for the configured patience, or the gradient
    /// vanished exactly.
    Converged,
    /// The outer iteration cap was reached with a finite last estimate.
    MaxIterations,
    /// Another sample would exceed the force/energy evaluation cap.
    MaxEvaluations,
}

/// The last plane estimate returned by [`PlaneOptimizer::run`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct PlaneOptimum {
    /// Why the optimizer stopped.
    pub status: PlaneOptimizerStatus,
    /// The last accepted plane.
    pub plane: Hyperplane,
    /// Its sample.
    pub sample: PlaneSample,
    /// Outer trust-region iterations that sampled a trial plane.
    pub iterations: usize,
    /// Conjugate-gradient iterations of the trust-region subproblems.
    pub inner_iterations: usize,
    /// Trial planes the trust region accepted.
    pub accepted: usize,
    /// Samples taken: of the start, of the trials, the larger ones of the
    /// norm test and the refused ones.
    pub samples: usize,
    /// Samples among them that were refused as not equilibrated.
    pub refused: usize,
    /// Surface evaluations over the run, Hessian actions of the metric
    /// included. A run that the sampler refuses itself counts with the
    /// evaluations set aside for it.
    pub evaluations: usize,
    /// Every accepted plane, the start first.
    pub trace: Vec<PlaneTrace>,
}

/// Stochastic ascent of the plane free energy by rgmin's Riemannian trust
/// region on the product of the sphere of normals and the offset.
#[derive(Clone, Debug)]
pub struct PlaneOptimizer {
    plane: Hyperplane,
    config: PlaneOptimizerConfig,
}

impl PlaneOptimizer {
    /// Start at `plane`.
    pub fn new(plane: &Hyperplane, config: PlaneOptimizerConfig) -> Result<Self, SaddleError> {
        config.check(plane.dim())?;
        Ok(Self {
            plane: plane.clone(),
            config,
        })
    }

    /// The start plane.
    pub fn plane(&self) -> &Hyperplane {
        &self.plane
    }

    /// The settings.
    pub fn config(&self) -> &PlaneOptimizerConfig {
        &self.config
    }

    /// Climb `A` on `surface` until [`PlaneOptimizerConfig::patience`]
    /// accepted planes in a row pass the convergence test. An iteration or
    /// evaluation cap returns the last finite plane with
    /// [`PlaneOptimizerStatus::MaxIterations`] or
    /// [`PlaneOptimizerStatus::MaxEvaluations`].
    ///
    /// # Errors
    ///
    /// [`SaddleError::NotEquilibrated`] when a plane and all its
    /// [`PlaneOptimizerConfig::retries`] have not equilibrated in the mean
    /// force or, with [`PlaneOptimizerConfig::rotate`], fail
    /// [`PlaneSample::check_torque`]. A plane that only moves has no use for
    /// the torque. [`SaddleError::InsufficientEffectiveSamples`] when the
    /// force on a plane is too correlated for the blocks.
    pub fn run<S: PointSurface>(&self, surface: &S) -> Result<PlaneOptimum, SaddleError> {
        let config = &self.config;
        let dim = self.plane.dim();
        let held = held_directions(
            surface,
            self.plane.point(),
            None,
            config.sampler.hold_excluded,
        )?;
        let subspace = Subspace::new(dim, held, config.rotation_basis.as_ref(), config.rotate)?;
        let normal = subspace.start(self.plane.normal())?;
        let mut evaluations = 0;
        let (model, metric) = match &config.metric {
            PlaneMetric::Blocks => (
                Model::Secant {
                    rotation: 0.0,
                    offset: 0.0,
                },
                None,
            ),
            PlaneMetric::Harmonic(reference) => {
                let rank = if config.rotate { config.metric_rank } else { 0 };
                let metric = Arc::new(HarmonicRotation::new(
                    surface,
                    reference,
                    &subspace,
                    normal.view(),
                    config.sampler.thermal,
                    rank,
                    &mut evaluations,
                )?);
                let first_sample = config.sample_cost(config.sampler.records);
                if evaluations.saturating_add(first_sample) > config.max_evaluations {
                    return Err(SaddleError::Invalid(
                        "optimizer caps must admit the harmonic metric and the first sample".into(),
                    ));
                }
                let model = Model::Harmonic {
                    curvature: metric.curvature,
                    metric: Arc::clone(&metric),
                };
                (model, Some(metric))
            }
        };
        let layout = Layout {
            dim,
            rotate: config.rotate,
            translate: config.translate,
            normal,
            subspace,
        };
        let mut sampler = AnalyticSurfaceSampler::new(surface, config.sampler.clone())
            .with_start(self.plane.point().to_owned());
        self.run_engine(&mut sampler, layout, model, metric, evaluations)
    }

    /// Climb `A` using an engine-neutral constrained sampler.
    ///
    /// The generic engine path uses the block metric. A harmonic metric
    /// additionally needs Hessian actions and remains available through
    /// [`Self::run`] for analytic [`PointSurface`] references.
    ///
    /// # Errors
    ///
    /// Those of [`Self::run`], and [`SaddleError::Invalid`] for
    /// [`PlaneMetric::Harmonic`].
    pub fn run_with_sampler<E: HyperplaneSampler>(
        &self,
        sampler: &mut E,
    ) -> Result<PlaneOptimum, SaddleError> {
        let config = &self.config;
        if matches!(config.metric, PlaneMetric::Harmonic(_)) {
            return Err(SaddleError::Invalid(
                "a generic plane sampler cannot construct the harmonic optimizer metric".into(),
            ));
        }
        let dim = self.plane.dim();
        let held = constrained_basis(sampler, &self.plane)?;
        let subspace = Subspace::new(dim, held, config.rotation_basis.as_ref(), config.rotate)?;
        let normal = subspace.start(self.plane.normal())?;
        let layout = Layout {
            dim,
            rotate: config.rotate,
            translate: config.translate,
            normal,
            subspace,
        };
        self.run_engine(
            sampler,
            layout,
            Model::Secant {
                rotation: 0.0,
                offset: 0.0,
            },
            None,
            0,
        )
    }

    fn run_engine<E: HyperplaneSampler>(
        &self,
        sampler: &mut E,
        layout: Layout,
        model: Model,
        metric: Option<Arc<HarmonicRotation>>,
        evaluations: usize,
    ) -> Result<PlaneOptimum, SaddleError> {
        let config = &self.config;
        let manifold = layout.manifold(config, metric)?;
        let x0 = layout.pack(layout.normal.view(), 0.0);
        let climb = RefCell::new(Climb {
            sampler,
            config,
            pivot: self.plane.point().to_owned(),
            layout,
            records: config.sampler.records,
            seed: config.sampler.seed,
            model,
            current: None,
            trial: None,
            tested: false,
            streak: 0,
            status: None,
            accepted_step: None,
            trials: 0,
            samples: 0,
            refused: 0,
            evaluations,
            trace: Vec::new(),
            blocks: Blocks::default(),
            error: None,
        });
        let options = RtrOptions::default()
            .with_radius_max(config.max_translation)
            .with_grad_tol(0.0)
            .with_max_iter(config.max_iterations);
        let result = minimize_rtr_gauged(
            &manifold,
            x0,
            |x| climb.borrow_mut().value(x),
            |x| climb.borrow_mut().gradient(x),
            |_, v| climb.borrow().hessian(v),
            |x| climb.borrow_mut().gauge(x),
            options,
        );
        let climb = climb.into_inner();
        if let Some(error) = climb.error {
            return Err(error);
        }
        let Some(current) = climb.current else {
            return Err(SaddleError::Solver("no plane was sampled".into()));
        };
        let status = climb.status.unwrap_or(if result.grad_norm == 0.0 {
            PlaneOptimizerStatus::Converged
        } else {
            PlaneOptimizerStatus::MaxIterations
        });
        Ok(PlaneOptimum {
            status,
            plane: current.plane,
            sample: current.sample,
            iterations: climb.trials,
            inner_iterations: result.inner_iterations,
            accepted: result.accepted,
            samples: climb.samples,
            refused: climb.refused,
            evaluations: climb.evaluations,
            trace: climb.trace,
        })
    }
}

/// Optimize a dividing plane through an engine-neutral constrained sampler.
pub fn optimize_plane<E: HyperplaneSampler>(
    sampler: &mut E,
    initial: &Hyperplane,
    config: &PlaneOptimizerConfig,
) -> Result<PlaneOptimum, SaddleError> {
    PlaneOptimizer::new(initial, config.clone())?.run_with_sampler(sampler)
}

/// Orthonormal held modes reported by the sampler, including any component
/// along the plane normal so [`Subspace::start`] can reject that overlap.
fn constrained_basis<E: HyperplaneSampler>(
    sampler: &mut E,
    plane: &Hyperplane,
) -> Result<Vec<Array1<f64>>, SaddleError> {
    let dim = plane.dim();
    let directions = sampler.constrained_directions(plane)?;
    let mut rows = Array2::zeros((directions.len(), dim));
    for (index, direction) in directions.iter().enumerate() {
        if direction.len() != dim {
            return Err(SaddleError::Shape(
                "constrained directions differ in length from the plane".into(),
            ));
        }
        if direction.iter().any(|value| !value.is_finite()) {
            return Err(SaddleError::NonFinite("constrained direction"));
        }
        rows.row_mut(index).assign(direction);
    }
    Ok(orthonormal_rows(rows.view(), dim))
}

/// The directions the normal may take.
#[derive(Clone, Debug)]
struct Subspace {
    /// Orthonormal held modes of the sampler.
    held: Vec<Array1<f64>>,
    /// Orthonormal basis of the rotation subspace off the held modes.
    within: Option<Vec<Array1<f64>>>,
}

impl Subspace {
    fn new(
        dim: usize,
        held: Vec<Array1<f64>>,
        rotation_basis: Option<&Array2<f64>>,
        rotate: bool,
    ) -> Result<Self, SaddleError> {
        if rotate && held.len() + 1 >= dim {
            return Err(SaddleError::Invalid(
                "the held modes leave the normal no room to turn".into(),
            ));
        }
        let within = match rotation_basis {
            None => None,
            Some(basis) => {
                let mut rows = basis.clone();
                for mut row in rows.rows_mut() {
                    for mode in &held {
                        let c = mode.dot(&row);
                        row.scaled_add(-c, mode);
                    }
                }
                let basis = orthonormal_rows(rows.view(), dim);
                if basis.is_empty() {
                    return Err(SaddleError::Invalid(
                        "the rotation basis lies in the held modes".into(),
                    ));
                }
                Some(basis)
            }
        };
        Ok(Self { held, within })
    }

    /// `P_U v`.
    fn project(&self, v: ArrayView1<f64>) -> Array1<f64> {
        match &self.within {
            Some(basis) => {
                let mut out = Array1::zeros(v.len());
                for b in basis {
                    out.scaled_add(b.dot(&v), b);
                }
                out
            }
            None => {
                let mut out = v.to_owned();
                for mode in &self.held {
                    let c = mode.dot(&out);
                    out.scaled_add(-c, mode);
                }
                out
            }
        }
    }

    /// `v` on the tangent space of `S(U)` at `normal`.
    fn tangent(&self, normal: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
        let mut out = self.project(v);
        let c = normal.dot(&out);
        out.scaled_add(-c, &normal);
        out
    }

    /// The start normal on `S(U)`.
    fn start(&self, normal: ArrayView1<f64>) -> Result<Array1<f64>, SaddleError> {
        let inside = self.project(normal);
        let outside = &normal - &inside;
        if outside.dot(&outside).sqrt() > 1.0e-6 {
            return Err(SaddleError::Invalid(match self.within {
                Some(_) => "the start normal lies outside the rotation basis".into(),
                None => "the plane normal has a component along a held mode; take Hyperplane::orthogonal_to first".into(),
            }));
        }
        let norm = inside.dot(&inside).sqrt();
        Ok(inside / norm)
    }

    fn kind(&self, dim: usize) -> Result<ManifoldKind, SaddleError> {
        let rows = self.within.as_ref().unwrap_or(&self.held);
        let mut basis = Array2::zeros((rows.len(), dim));
        for (mut row, b) in basis.rows_mut().into_iter().zip(rows) {
            row.assign(b);
        }
        let kind = if self.within.is_some() {
            ManifoldKind::sphere_within(basis)
        } else {
            ManifoldKind::sphere_excluding(basis)
        };
        kind.map_err(|e| SaddleError::Invalid(format!("the sphere of normals: {e}")))
    }
}

/// What the packed point of the product holds: the normal when the plane
/// turns, then the offset when it moves.
struct Layout {
    dim: usize,
    rotate: bool,
    translate: bool,
    /// The start normal, which a plane that does not turn keeps.
    normal: Array1<f64>,
    subspace: Subspace,
}

impl Layout {
    fn len(&self) -> usize {
        usize::from(self.translate) + if self.rotate { self.dim } else { 0 }
    }

    fn normal(&self, x: &Array1<f64>) -> Array1<f64> {
        if self.rotate {
            x.slice(s![..self.dim]).to_owned()
        } else {
            self.normal.clone()
        }
    }

    fn pack(&self, normal: ArrayView1<f64>, offset: f64) -> Array1<f64> {
        let mut x = Array1::zeros(self.len());
        if self.rotate {
            x.slice_mut(s![..self.dim]).assign(&normal);
        }
        if self.translate {
            x[self.len() - 1] = offset;
        }
        x
    }

    fn plane(&self, pivot: &Array1<f64>, x: &Array1<f64>) -> Result<Hyperplane, SaddleError> {
        let normal = self.normal(x);
        let offset = if self.translate { x[x.len() - 1] } else { 0.0 };
        Hyperplane::new(pivot + &(&normal * offset), normal)
    }

    /// `∇A` in the packing, from the torque about the pivot and the mean
    /// normal force.
    fn gradient(
        &self,
        normal: ArrayView1<f64>,
        torque: ArrayView1<f64>,
        normal_force: f64,
    ) -> Array1<f64> {
        let mut g = Array1::zeros(self.len());
        if self.rotate {
            g.slice_mut(s![..self.dim])
                .assign(&self.subspace.tangent(normal, torque));
        }
        if self.translate {
            g[self.len() - 1] = -normal_force;
        }
        g
    }

    fn manifold(
        &self,
        config: &PlaneOptimizerConfig,
        metric: Option<Arc<HarmonicRotation>>,
    ) -> Result<ProductManifold, SaddleError> {
        let mut factors = Vec::with_capacity(2);
        if self.rotate {
            let sphere = ProductFactor::new(self.subspace.kind(self.dim)?, self.dim);
            factors.push(match metric {
                Some(metric) => sphere.with_metric(metric),
                None => {
                    let arm = config.max_translation / config.max_rotation;
                    sphere.with_weight(arm * arm)
                }
            });
        }
        if self.translate {
            factors.push(ProductFactor::new(ManifoldKind::Euclidean, 1));
        }
        ProductManifold::new(factors)
            .map_err(|e| SaddleError::Invalid(format!("the plane manifold: {e}")))
    }
}

/// The model Hessian of `-A`.
enum Model {
    /// A curvature per factor, from the last trial step that measured a
    /// positive one; zero until then, which sends the step to the edge of
    /// the trust region.
    Secant { rotation: f64, offset: f64 },
    /// `|λ₁|` times the harmonic metric.
    Harmonic {
        curvature: f64,
        metric: Arc<HarmonicRotation>,
    },
}

impl Model {
    /// Fit the curvatures to the change of `∇A` along a trial step.
    fn update(&mut self, layout: &Layout, step: &Array1<f64>, change: &Array1<f64>) {
        let Self::Secant { rotation, offset } = self else {
            return;
        };
        if layout.rotate {
            let s = step.slice(s![..layout.dim]);
            let length = s.dot(&s);
            let k = -change.slice(s![..layout.dim]).dot(&s) / length;
            if length > 0.0 && k.is_finite() && k > 0.0 {
                *rotation = k;
            }
        }
        if layout.translate {
            let last = step.len() - 1;
            let k = -change[last] / step[last];
            if step[last] != 0.0 && k.is_finite() && k > 0.0 {
                *offset = k;
            }
        }
    }

    /// Curvature of the turn and of the offset, the smallest eigenvalue of
    /// the model Hessian on each. A turn has `|λ₁| G` with
    /// `G = s I + Σ_k w_k y_k y_kᵀ`, whose smallest eigenvalue is `s`.
    fn curvatures(&self) -> (f64, f64) {
        match self {
            Self::Secant { rotation, offset } => (*rotation, *offset),
            Self::Harmonic { curvature, metric } => (*curvature * metric.scale, *curvature),
        }
    }
}

/// One sampled plane.
struct Iterate {
    /// Its packed point.
    x: Array1<f64>,
    plane: Hyperplane,
    sample: PlaneSample,
    /// `∇A` in the packing.
    gradient: Array1<f64>,
    /// `-A` from the start, by trapezoids along the accepted steps.
    value: f64,
}

/// Gradient blocks of an accepted plane and their errors.
#[derive(Clone, Copy, Default)]
struct Blocks {
    translation: f64,
    translation_error: f64,
    rotation: f64,
    rotation_error: f64,
}

#[derive(Clone, Copy, Default)]
struct AcceptedStep {
    translation: f64,
    rotation: f64,
}

/// The state the trust region's callbacks share.
struct Climb<'a, E> {
    sampler: &'a mut E,
    config: &'a PlaneOptimizerConfig,
    layout: Layout,
    pivot: Array1<f64>,
    records: usize,
    seed: u64,
    model: Model,
    current: Option<Iterate>,
    trial: Option<Iterate>,
    /// The current plane has had its convergence test.
    tested: bool,
    streak: usize,
    /// Why the run ends. Once it is set no plane is sampled any more.
    status: Option<PlaneOptimizerStatus>,
    accepted_step: Option<AcceptedStep>,
    /// Trial planes sampled.
    trials: usize,
    samples: usize,
    refused: usize,
    evaluations: usize,
    trace: Vec<PlaneTrace>,
    blocks: Blocks,
    error: Option<SaddleError>,
}

impl<E: HyperplaneSampler> Climb<'_, E> {
    fn reserve_sample(&mut self, records: usize) -> bool {
        let cost = self.config.sample_cost(records);
        if self.evaluations.saturating_add(cost) > self.config.max_evaluations {
            self.status = Some(PlaneOptimizerStatus::MaxEvaluations);
            false
        } else {
            true
        }
    }

    /// Sample the plane at `x`.
    ///
    /// A refusal that the sampler itself raised is drawn again at the next
    /// seed and the same length. A refusal that the estimator raised, because
    /// the records have not equilibrated or cannot resolve a correlation
    /// time, lengthens the same trajectory instead of replacing it.
    fn sample(&mut self, x: &Array1<f64>) -> Result<Iterate, SaddleError> {
        let plane = self.layout.plane(&self.pivot, x)?;
        let mut retries = self.config.retries;
        let sample = loop {
            let (origin, refusal) = match self.sample_once(&plane) {
                Ok(sample) => break sample,
                Err(staged) => staged,
            };
            let not_equilibrated = matches!(refusal, SaddleError::NotEquilibrated { .. });
            let too_few = matches!(refusal, SaddleError::InsufficientEffectiveSamples { .. });
            let from_estimator = origin == SampleOrigin::Estimator && (not_equilibrated || too_few);
            let from_sampler = origin == SampleOrigin::Sampler && not_equilibrated;
            if !from_estimator && !from_sampler {
                return Err(refusal);
            }
            self.refused += 1;
            let longer = self.records.saturating_mul(2).min(self.config.max_records);
            // A short correlated record is continued at twice the length.
            // Lengthening a run that is already at the cap, or an
            // equilibrated false alarm, does not help: draw the next seed.
            let lengthen = from_estimator && longer > self.records;
            let reseed = !lengthen && not_equilibrated;
            if !lengthen && !reseed || retries == 0 {
                return Err(refusal);
            }
            let next = if lengthen { longer } else { self.records };
            if !self.reserve_sample(next) {
                return Err(refusal);
            }
            retries -= 1;
            self.records = next;
            if reseed {
                self.seed = self.seed.wrapping_add(1);
            }
        };
        let gradient = self.layout.gradient(
            plane.normal(),
            sample.grad_normal.view(),
            sample.normal_force,
        );
        Ok(Iterate {
            x: x.clone(),
            plane,
            sample,
            gradient,
            value: 0.0,
        })
    }

    /// One run on `plane`, tested for what the search uses.
    fn sample_once(
        &mut self,
        plane: &Hyperplane,
    ) -> Result<PlaneSample, (SampleOrigin, SaddleError)> {
        let settings = self
            .config
            .sampler
            .clone()
            .with_records(self.records)
            .with_seed(self.seed);
        let sample = sample_plane_with_origin(self.sampler, plane, &settings);
        self.samples += 1;
        // A refusal does not say what the run cost.
        self.evaluations += match &sample {
            Ok(sample) => sample.evaluations,
            Err(_) => self.config.sample_cost(self.records),
        };
        let sample = sample?;
        if self.layout.rotate {
            sample
                .check_torque()
                .map_err(|error| (SampleOrigin::Estimator, error))?;
        }
        Ok(sample)
    }

    /// Put the pivot at the centroid of the plane's sample, the offset to
    /// zero, and the torque about the centroid.
    fn recenter(&mut self, iterate: &mut Iterate) -> Result<(), SaddleError> {
        let normal = iterate.plane.normal().to_owned();
        let centroid = iterate.plane.project(iterate.sample.centroid.view());
        let lever = &centroid - &iterate.plane.point();
        let torque = &iterate.sample.grad_normal - &(lever * iterate.sample.normal_force);
        iterate.plane = Hyperplane::new(centroid.clone(), normal.clone())?;
        if self.layout.translate {
            let last = iterate.x.len() - 1;
            iterate.x[last] = 0.0;
        }
        iterate.gradient =
            self.layout
                .gradient(normal.view(), torque.view(), iterate.sample.normal_force);
        self.pivot = centroid;
        Ok(())
    }

    fn current_plane(&self) -> Result<&Iterate, SaddleError> {
        self.current.as_ref().ok_or_else(|| {
            SaddleError::Solver("no current plane is set in the plane optimizer".into())
        })
    }

    fn value(&mut self, x: &Array1<f64>) -> f64 {
        if self.error.is_some() {
            return f64::NAN;
        }
        self.try_value(x).unwrap_or_else(|error| {
            self.error = Some(error);
            f64::NAN
        })
    }

    fn try_value(&mut self, x: &Array1<f64>) -> Result<f64, SaddleError> {
        match &self.current {
            None => {
                let mut start = self.sample(x)?;
                if self.config.recenter && self.config.translate {
                    self.recenter(&mut start)?;
                }
                self.current = Some(start);
                self.tested = false;
                return Ok(0.0);
            }
            // The trust region rejects what is left of its iterations.
            Some(_) if self.status.is_some() => return Ok(f64::INFINITY),
            Some(current) if current.x == *x => return Ok(current.value),
            Some(_) => {}
        }
        if !self.reserve_sample(self.records) {
            return Ok(f64::INFINITY);
        }
        let mut trial = match self.sample(x) {
            Ok(trial) => trial,
            Err(_) if self.status.is_some() => return Ok(f64::INFINITY),
            Err(error) => return Err(error),
        };
        self.trials += 1;
        let current = self.current_plane()?;
        let step = x - &current.x;
        let rise = 0.5 * (&current.gradient + &trial.gradient).dot(&step);
        trial.value = current.value - rise;
        let change = &trial.gradient - &current.gradient;
        // A trial that is about to be rejected measured the curvature too.
        // The updated model reproduces the trapezoid on that chord, so the
        // next step is the maximum of the interpolant. The refuted
        // curvature would send it past the maximum again, only shorter.
        self.model.update(&self.layout, &step, &change);
        let value = trial.value;
        self.trial = Some(trial);
        Ok(value)
    }

    fn gauge(&mut self, x: &mut Array1<f64>) {
        if self.error.is_some() {
            return;
        }
        if let Err(error) = self.try_gauge(x) {
            self.error = Some(error);
        }
    }

    fn try_gauge(&mut self, x: &mut Array1<f64>) -> Result<(), SaddleError> {
        let current = self.current.as_ref().ok_or_else(|| {
            SaddleError::Solver("no current plane is set in the plane optimizer".into())
        })?;
        if current.x == *x {
            // The step was below the rounding of the plane, which has been
            // sampled. It counts as a step of length zero.
            self.accepted_step = Some(AcceptedStep::default());
            self.tested = false;
            return Ok(());
        }
        let mut trial = match self.trial.take() {
            Some(trial) if trial.x == *x => trial,
            _ => {
                return Err(SaddleError::Solver(
                    "the trust region accepted a plane that was not sampled".into(),
                ));
            }
        };
        let step = &trial.x - &current.x;
        let rotation = if self.layout.rotate {
            step.slice(s![..self.layout.dim])
                .dot(&step.slice(s![..self.layout.dim]))
                .sqrt()
        } else {
            0.0
        };
        let translation = if self.layout.translate {
            step[step.len() - 1].abs()
        } else {
            0.0
        };
        self.accepted_step = Some(AcceptedStep {
            translation,
            rotation,
        });
        if self.config.recenter && self.config.translate {
            self.recenter(&mut trial)?;
            x.assign(&trial.x);
        }
        self.current = Some(trial);
        self.tested = false;
        Ok(())
    }

    fn gradient(&mut self, x: &Array1<f64>) -> Array1<f64> {
        if self.error.is_some() {
            return Array1::from_elem(x.len(), f64::NAN);
        }
        self.try_gradient(x).unwrap_or_else(|error| {
            self.error = Some(error);
            Array1::from_elem(x.len(), f64::NAN)
        })
    }

    fn try_gradient(&mut self, x: &Array1<f64>) -> Result<Array1<f64>, SaddleError> {
        if self.current.as_ref().is_none_or(|current| current.x != *x) {
            return Err(SaddleError::Solver(
                "the trust region asked for the gradient off the current plane".into(),
            ));
        }
        if !self.tested {
            self.tested = true;
            self.test()?;
        }
        if self.status.is_some() {
            return Ok(Array1::zeros(x.len()));
        }
        let current = self.current_plane()?;
        Ok(-&current.gradient)
    }

    /// Grow the sample by the norm test, test the blocks, and record the
    /// plane. A sample that the norm test wants larger than the evaluation
    /// cap admits does not converge. The plane then keeps the sample it has.
    fn test(&mut self) -> Result<(), SaddleError> {
        let mut blocks = self.blocks()?;
        if let Some(records) = self.grown(&blocks)
            && self.reserve_sample(records)
        {
            self.records = records;
            let current = self.current_plane()?;
            let (x, value) = (current.x.clone(), current.value);
            match self.sample(&x) {
                Ok(mut again) => {
                    again.value = value;
                    if self.config.recenter && self.config.translate {
                        self.recenter(&mut again)?;
                    }
                    self.current = Some(again);
                    blocks = self.blocks()?;
                }
                Err(_) if self.status.is_some() => {}
                Err(error) => return Err(error),
            }
        }
        let (rotation_curvature, translation_curvature) = self.model.curvatures();
        let tolerance = self.config.tolerance;
        let settled = |step: f64, gradient: f64, error: f64, curvature: f64| {
            let noise = self.config.confidence * error;
            if curvature.is_finite() && curvature > 0.0 {
                (step <= noise / curvature || step <= tolerance)
                    && (gradient <= noise || gradient <= curvature * tolerance)
            } else {
                step <= tolerance && gradient <= noise
            }
        };
        let within = self.accepted_step.is_some_and(|step| {
            (!self.layout.translate
                || settled(
                    step.translation,
                    blocks.translation,
                    blocks.translation_error,
                    translation_curvature,
                ))
                && (!self.layout.rotate
                    || settled(
                        step.rotation,
                        blocks.rotation,
                        blocks.rotation_error,
                        rotation_curvature,
                    ))
        });
        self.streak = if within { self.streak + 1 } else { 0 };
        if self.status.is_none() && self.streak >= self.config.patience {
            self.status = Some(PlaneOptimizerStatus::Converged);
        }
        self.blocks = blocks;
        let current = self.current_plane()?;
        self.trace.push(PlaneTrace {
            plane: current.plane.clone(),
            normal_force: current.sample.normal_force,
            normal_force_error: current.sample.normal_force_error,
            rotation: blocks.rotation,
            rotation_error: blocks.rotation_error,
            records: current.sample.records,
        });
        Ok(())
    }

    /// Sample size the norm test asks for, when it is larger.
    fn grown(&self, blocks: &Blocks) -> Option<usize> {
        if self.config.norm_test == 0.0 || self.records >= self.config.max_records {
            return None;
        }
        let variance = blocks.translation_error.powi(2) + blocks.rotation_error.powi(2);
        let signal =
            self.config.norm_test.powi(2) * (blocks.translation.powi(2) + blocks.rotation.powi(2));
        if variance <= signal {
            return None;
        }
        let grown = if signal > 0.0 {
            (self.records as f64 * variance / signal).ceil()
        } else {
            f64::INFINITY
        };
        let records = (grown.min(self.config.max_records as f64) as usize).max(self.records);
        (records > self.records).then_some(records)
    }

    fn blocks(&self) -> Result<Blocks, SaddleError> {
        let current = self.current_plane()?;
        let sample = &current.sample;
        let mut blocks = Blocks::default();
        if self.layout.translate {
            blocks.translation = sample.normal_force.abs();
            blocks.translation_error = sample.normal_force_error;
        }
        if self.layout.rotate {
            let dim = self.layout.dim;
            let torque = current.gradient.slice(s![..dim]);
            blocks.rotation = torque.dot(&torque).sqrt();
            let rows = if self.config.recenter && self.config.translate {
                &sample.centroid_block_gradients
            } else {
                &sample.block_gradients
            };
            let normal = current.plane.normal();
            let rows: Vec<Array1<f64>> = rows
                .rows()
                .into_iter()
                .map(|row| self.layout.subspace.tangent(normal, row.slice(s![dim..])))
                .collect();
            let variance: f64 = (0..dim)
                .map(|i| {
                    let column: Vec<f64> = rows.iter().map(|row| row[i]).collect();
                    mean_and_error(&column).1.powi(2)
                })
                .sum();
            blocks.rotation_error = variance.sqrt();
        }
        Ok(blocks)
    }

    fn hessian(&self, v: &Array1<f64>) -> Array1<f64> {
        let dim = self.layout.dim;
        let mut out = Array1::zeros(v.len());
        let (rotation, offset) = match &self.model {
            Model::Secant { rotation, offset } => (*rotation, *offset),
            Model::Harmonic { curvature, .. } => (*curvature, *curvature),
        };
        if self.layout.rotate {
            let turn = v.slice(s![..dim]).to_owned();
            let image = match &self.model {
                Model::Harmonic { metric, .. } => metric.full(&turn),
                Model::Secant { .. } => turn,
            };
            out.slice_mut(s![..dim]).assign(&(image * rotation));
        }
        if self.layout.translate {
            let last = v.len() - 1;
            out[last] = offset * v[last];
        }
        out
    }
}

/// The harmonic metric of [`PlaneMetric::Harmonic`]:
/// `M = s I + Σ_k w_k y_k y_kᵀ` with `s = kT/|λ₁|` and Ritz pairs
/// `(θ_k, y_k)` of `H∥`, `w_k = kT/θ_k`, compressed to the tangent space
/// of `S(U)` at each normal.
struct HarmonicRotation {
    /// `|λ₁|`.
    curvature: f64,
    scale: f64,
    modes: Vec<Array1<f64>>,
    weights: Vec<f64>,
    subspace: Subspace,
    /// For a rotation basis `B`: the coordinates `Z = [B y_k]` and
    /// `K = (s W⁻¹ + Z Zᵀ)⁻¹`, so that `(B M Bᵀ)⁻¹ = (I - Zᵀ K Z) / s`.
    within: Option<(Array2<f64>, Array2<f64>)>,
}

impl HarmonicRotation {
    fn new<S: PointSurface>(
        surface: &S,
        reference: &HarmonicReference,
        subspace: &Subspace,
        normal: ArrayView1<f64>,
        thermal: f64,
        rank: usize,
        evaluations: &mut usize,
    ) -> Result<Self, SaddleError> {
        let dim = normal.len();
        let at = reference.point.view();
        let step = reference.hvp_step;
        let normal = normal.to_owned();
        let lambda = normal.dot(&hessian_action(surface, at, &normal, step, evaluations)?);
        if lambda.is_nan() || lambda >= 0.0 {
            return Err(SaddleError::Invalid(format!(
                "the reference Hessian is not negative along the start normal: {lambda:.3e}"
            )));
        }
        let free = |v: &Array1<f64>| {
            let mut out = v.clone();
            for mode in subspace.held.iter().chain(std::iter::once(&normal)) {
                let c = mode.dot(&out);
                out.scaled_add(-c, mode);
            }
            out
        };
        let steps = rank.min(dim.saturating_sub(1 + subspace.held.len()));
        let mut basis: Vec<Array1<f64>> = Vec::with_capacity(steps);
        let mut diagonal = Vec::with_capacity(steps);
        let mut off = Vec::with_capacity(steps);
        let mut q = free(&probe(dim));
        let norm = q.dot(&q).sqrt();
        if steps > 0 && norm > 0.0 {
            q /= norm;
            loop {
                let mut w = free(&hessian_action(surface, at, &q, step, evaluations)?);
                diagonal.push(q.dot(&w));
                basis.push(q);
                for _ in 0..2 {
                    for b in &basis {
                        let c = b.dot(&w);
                        w.scaled_add(-c, b);
                    }
                }
                let beta = w.dot(&w).sqrt();
                let scale = diagonal.iter().fold(lambda.abs(), |m, d| m.max(d.abs()));
                if basis.len() == steps || beta.is_nan() || beta <= 1.0e-10 * scale {
                    break;
                }
                off.push(beta);
                q = w / beta;
            }
        }
        let mut modes = Vec::new();
        let mut weights = Vec::new();
        if !diagonal.is_empty() {
            let m = diagonal.len();
            let mut tridiagonal = Array2::zeros((m, m));
            for (i, d) in diagonal.iter().enumerate() {
                tridiagonal[(i, i)] = *d;
            }
            for (i, b) in off.iter().enumerate() {
                tridiagonal[(i, i + 1)] = *b;
                tridiagonal[(i + 1, i)] = *b;
            }
            let (theta, vectors) = sym_eigh(tridiagonal.view())?;
            let top = theta.iter().fold(0.0_f64, |m, t| m.max(t.abs()));
            for (k, &value) in theta.iter().enumerate() {
                if value < -1.0e-8 * top {
                    return Err(SaddleError::Invalid(format!(
                        "the reference Hessian has a negative direction in the start plane: {value:.3e}"
                    )));
                }
                if value <= 1.0e-8 * top {
                    continue;
                }
                let mut y = Array1::zeros(dim);
                for (j, b) in basis.iter().enumerate() {
                    y.scaled_add(vectors[(j, k)], b);
                }
                let length = y.dot(&y).sqrt();
                modes.push(y / length);
                weights.push(thermal / value);
            }
        }
        let scale = thermal / lambda.abs();
        let within = subspace.within.as_ref().map(|rows| {
            let mut coords = Array2::zeros((modes.len(), rows.len()));
            for (k, y) in modes.iter().enumerate() {
                for (i, b) in rows.iter().enumerate() {
                    coords[(k, i)] = b.dot(y);
                }
            }
            let mut kernel = coords.dot(&coords.t());
            for (k, w) in weights.iter().enumerate() {
                kernel[(k, k)] += scale / w;
            }
            (coords, kernel)
        });
        let within = match within {
            None => None,
            Some((coords, kernel)) => Some((coords, spd_inverse(&kernel)?)),
        };
        Ok(Self {
            curvature: lambda.abs(),
            scale,
            modes,
            weights,
            subspace: subspace.clone(),
            within,
        })
    }

    /// `M v` in the ambient space.
    fn full(&self, v: &Array1<f64>) -> Array1<f64> {
        let mut out = v * self.scale;
        for (y, w) in self.modes.iter().zip(&self.weights) {
            out.scaled_add(w * y.dot(v), y);
        }
        out
    }

    /// `M⁻¹ v` in the ambient space.
    fn inverse(&self, v: &Array1<f64>) -> Array1<f64> {
        let mut out = v.clone();
        for (y, w) in self.modes.iter().zip(&self.weights) {
            out.scaled_add(-w / (self.scale + w) * y.dot(v), y);
        }
        out / self.scale
    }
}

impl TangentMetric for HarmonicRotation {
    fn apply(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        let v = self.subspace.tangent(x.view(), v.view());
        self.subspace.tangent(x.view(), self.full(&v).view())
    }

    /// The tangent `y` with `P M y = r`: `y = M⁻¹(r - C μ)` with `C` the
    /// normal and the held modes, `μ` from `Cᵀ y = 0`. With a rotation
    /// basis the same holds in its coordinates with `C` the normal alone.
    fn solve(&self, x: &Array1<f64>, r: &Array1<f64>) -> Array1<f64> {
        let r = self.subspace.tangent(x.view(), r.view());
        match (&self.within, &self.subspace.within) {
            (Some((coords, kernel)), Some(rows)) => {
                let to =
                    |v: &Array1<f64>| -> Array1<f64> { rows.iter().map(|b| b.dot(v)).collect() };
                let inverse = |v: &Array1<f64>| -> Array1<f64> {
                    let z = coords.dot(v);
                    (v - &coords.t().dot(&kernel.dot(&z))) / self.scale
                };
                let (normal, r) = (to(x), to(&r));
                let z = inverse(&r);
                let u = inverse(&normal);
                let mu = normal.dot(&z) / normal.dot(&u);
                let y = z - u * mu;
                let mut out = Array1::zeros(x.len());
                for (b, c) in rows.iter().zip(&y) {
                    out.scaled_add(*c, b);
                }
                out
            }
            _ => {
                let constraints: Vec<&Array1<f64>> =
                    std::iter::once(x).chain(&self.subspace.held).collect();
                let z = self.inverse(&r);
                let u: Vec<Array1<f64>> = constraints.iter().map(|c| self.inverse(c)).collect();
                let k = constraints.len();
                let mut schur = Array2::zeros((k, k));
                let mut rhs = Array1::zeros(k);
                for (i, c) in constraints.iter().enumerate() {
                    rhs[i] = c.dot(&z);
                    for (j, uj) in u.iter().enumerate() {
                        schur[(i, j)] = c.dot(uj);
                    }
                }
                let mu = spd_solve(&schur, &rhs).unwrap_or_else(|| Array1::zeros(k));
                let mut y = z;
                for (m, uj) in mu.iter().zip(&u) {
                    y.scaled_add(-m, uj);
                }
                y
            }
        }
    }
}

/// A fixed start for Lanczos, SplitMix64 uniforms on `[-1, 1)`.
fn probe(dim: usize) -> Array1<f64> {
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    (0..dim)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            2.0 * ((z >> 11) as f64 / (1u64 << 53) as f64) - 1.0
        })
        .collect()
}

/// Row-major entries of a square matrix. A view that is not contiguous is
/// copied in that order, which is the order [`rgsafemath_core::SpdFactor`] reads.
fn row_major(a: &Array2<f64>) -> Option<Vec<f64>> {
    if a.nrows() != a.ncols() {
        return None;
    }
    let mut entries = Vec::with_capacity(a.len());
    for row in a.rows() {
        for value in row {
            entries.push(*value);
        }
    }
    Some(entries)
}

fn spd_factor(a: &Array2<f64>) -> Option<rgsafemath_core::SpdFactor> {
    let entries = row_major(a)?;
    rgsafemath_core::SpdFactor::factor(entries, a.nrows(), rgsafemath_core::StorageOrder::RowMajor)
        .ok()
}

fn spd_solve(a: &Array2<f64>, b: &Array1<f64>) -> Option<Array1<f64>> {
    if b.len() != a.nrows() {
        return None;
    }
    let factor = spd_factor(a)?;
    let mut x = b.to_vec();
    factor
        .solve(&mut x, 1, rgsafemath_core::StorageOrder::ColMajor)
        .ok()?;
    Some(Array1::from_vec(x))
}

fn spd_inverse(a: &Array2<f64>) -> Result<Array2<f64>, SaddleError> {
    let n = a.nrows();
    let factor = spd_factor(a).ok_or_else(|| {
        SaddleError::Solver("the harmonic metric is not positive definite".into())
    })?;
    let inverse = factor
        .inverse()
        .map_err(|_| SaddleError::Solver("the harmonic metric is not positive definite".into()))?;
    Array2::from_shape_vec((n, n), inverse)
        .map_err(|_| SaddleError::Solver("the harmonic metric is not positive definite".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ohtst::{ExactGaussianPlaneSampler, QuadraticModel};
    use ndarray::array;
    use rgsaddle::projector::{
        HyperplaneEnsemble, HyperplaneObservation, HyperplaneSampleBudget, HyperplaneSampler,
    };
    use rgsaddle::stats::Rng;
    use std::ops::Range;

    /// `V = -½ x² + y² + 1.5 z²`: the free energy of a plane is
    /// `(kT/2) ln|νᵀH⁻¹ν| + (ν · p)² / (2 νᵀH⁻¹ν)`, a maximum at `ν = e_x`
    /// through the origin.
    struct HarmonicSaddle;

    impl PointSurface for HarmonicSaddle {
        fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let g = array![-q[0], 2.0 * q[1], 3.0 * q[2]];
            Ok((
                0.5 * (-q[0] * q[0] + 2.0 * q[1] * q[1] + 3.0 * q[2] * q[2]),
                g,
            ))
        }
    }

    /// `V = -x²/2 + y²`. For a unit normal `ν` and signed offset `d`,
    /// the constrained Gaussian has
    /// `A = d²/(2 νᵀH⁻¹ν) + (kT/2) ln(-νᵀH⁻¹ν) + constant`.
    /// Its unique unoriented optimum is `d = 0`, `[ν] = [e_x]`.
    struct HarmonicSaddle2d;

    impl PointSurface for HarmonicSaddle2d {
        fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Ok((-0.5 * q[0] * q[0] + q[1] * q[1], array![-q[0], 2.0 * q[1]]))
        }
    }

    /// At `x = 0`, `kT = 0.2`, the constrained `y` variance is `0.1`.
    /// The true normal mean is zero while finite samples remain noisy.
    struct NoisyZeroMean;

    impl PointSurface for NoisyZeroMean {
        fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (x, y) = (q[0], q[1]);
            Ok((
                -0.5 * x * x + y * y + 0.2 * x * (y * y - 0.1),
                array![-x + 0.2 * (y * y - 0.1), 2.0 * y + 0.4 * x * y],
            ))
        }
    }

    /// `A = -d²/2` for a plane that moves along `e_x`, read through
    /// Gaussian noise. The budget's seed fixes the draws, so all planes see
    /// the same noise and the curvature along a step is exactly one.
    struct NoisyRidge {
        noise: f64,
    }

    impl HyperplaneSampler for NoisyRidge {
        fn sample_hyperplane(
            &mut self,
            plane: &Hyperplane,
            budget: &HyperplaneSampleBudget,
        ) -> Result<HyperplaneEnsemble, SaddleError> {
            let mut rng = Rng::new(budget.seed);
            let point = plane.point().to_owned();
            let still = Array1::zeros(point.len());
            let observations = (0..budget.samples)
                .map(|_| {
                    HyperplaneObservation::default()
                        .with_constraint_force(point[0] + self.noise * rng.normal())
                        .with_position(point.clone())
                        .with_projected_force(still.clone())
                })
                .collect();
            Ok(HyperplaneEnsemble::new(observations, budget.samples, 1.0))
        }
    }

    fn ridge_config() -> PlaneOptimizerConfig {
        PlaneOptimizerConfig::default()
            .with_sampler(LangevinConfig::default().with_records(400).with_blocks(16))
            .with_max_records(400)
            .with_rotate(false)
    }

    fn config() -> PlaneOptimizerConfig {
        PlaneOptimizerConfig::default()
            .with_sampler(
                LangevinConfig::default()
                    .with_thermal(0.2)
                    .with_time_step(0.3)
                    .with_burn_in(200)
                    .with_records(1000),
            )
            .with_max_translation(0.1)
            .with_max_rotation(0.1)
            .with_tolerance(1.0e-6)
            .with_max_iterations(200)
    }

    fn assert_at_the_saddle_plane(optimum: &PlaneOptimum) {
        assert_eq!(optimum.status, PlaneOptimizerStatus::Converged);
        let nu = optimum.plane.normal();
        let tilt = (nu[1] * nu[1] + nu[2] * nu[2]).sqrt();
        let offset = optimum.plane.distance(array![0.0, 0.0, 0.0].view());
        assert!(tilt < 1.0e-4, "tilt {tilt}");
        assert!(offset.abs() < 1.0e-4, "offset {offset}");
        assert_eq!(optimum.trace.len(), optimum.accepted + 1);
        assert!(optimum.samples > optimum.iterations);
    }

    #[test]
    fn harmonic_saddle_plane_is_found() {
        let start = Hyperplane::new(array![0.3, 0.1, -0.2], array![1.0, 0.3, -0.25]).unwrap();
        let optimum = PlaneOptimizer::new(&start, config())
            .unwrap()
            .run(&HarmonicSaddle)
            .unwrap();
        assert_at_the_saddle_plane(&optimum);
        let first = optimum.trace[0].plane.normal();
        assert!((first.dot(&start.normal()) - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn trait_level_optimizer_uses_exact_plane_samples() {
        let start = Hyperplane::new(array![0.05, 0.0, 0.0], array![1.0, 0.04, -0.03]).unwrap();
        let model = QuadraticModel::new(
            array![0.0, 0.0, 0.0],
            Array2::from_diag(&array![-1.0, 2.0, 3.0]),
        );
        let mut sampler = ExactGaussianPlaneSampler::new(model).unwrap();
        let config = config()
            .with_sampler(
                LangevinConfig::default()
                    .with_thermal(0.2)
                    .with_records(600)
                    .with_blocks(12),
            )
            .with_max_records(600)
            .with_tolerance(2.0e-6);
        let optimum = optimize_plane(&mut sampler, &start, &config).unwrap();
        assert_at_the_saddle_plane(&optimum);
    }

    /// Independent records of the exact Gaussian have nothing to equilibrate,
    /// so every refusal here is a false alarm. A search of a few hundred
    /// meets one.
    #[test]
    fn a_false_alarm_does_not_end_the_search() {
        let start = Hyperplane::new(array![0.05, 0.0, 0.0], array![1.0, 0.04, -0.03]).unwrap();
        let model = QuadraticModel::new(
            array![0.0, 0.0, 0.0],
            Array2::from_diag(&array![-1.0, 2.0, 3.0]),
        );
        let mut refused = 0;
        for seed in 0..200 {
            let mut sampler = ExactGaussianPlaneSampler::new(model.clone()).unwrap();
            let config = config()
                .with_sampler(
                    LangevinConfig::default()
                        .with_thermal(0.2)
                        .with_records(600)
                        .with_blocks(12)
                        .with_seed(seed),
                )
                .with_max_records(600)
                .with_tolerance(2.0e-6);
            let optimum = optimize_plane(&mut sampler, &start, &config)
                .unwrap_or_else(|error| panic!("seed {seed}: {error}"));
            assert_at_the_saddle_plane(&optimum);
            refused += optimum.refused;
        }
        assert!(refused > 0, "no sample raised a false alarm");
    }

    /// [`NoisyRidge`] that refuses the runs whose numbers are in `refused`
    /// and keeps the seed of every run.
    struct RefusingRidge {
        refused: Range<usize>,
        seeds: Vec<u64>,
    }

    impl RefusingRidge {
        fn new(refused: Range<usize>) -> Self {
            Self {
                refused,
                seeds: Vec::new(),
            }
        }
    }

    impl HyperplaneSampler for RefusingRidge {
        fn sample_hyperplane(
            &mut self,
            plane: &Hyperplane,
            budget: &HyperplaneSampleBudget,
        ) -> Result<HyperplaneEnsemble, SaddleError> {
            let run = self.seeds.len();
            self.seeds.push(budget.seed);
            if self.refused.contains(&run) {
                return Err(SaddleError::NotEquilibrated {
                    equilibration_steps: 0,
                    drift: 1.0,
                    standard_error: 0.1,
                    sigma_multiple: 4.0,
                });
            }
            NoisyRidge { noise: 0.4 }.sample_hyperplane(plane, budget)
        }
    }

    /// Two runs of the third plane are refused. The third passes, the planes
    /// after it keep its seed, and the two are in the counts.
    #[test]
    fn a_refused_plane_is_sampled_again_with_the_next_seed() {
        let start = Hyperplane::new(array![0.3, 0.0], array![1.0, 0.0]).unwrap();
        let config = ridge_config().with_norm_test(0.0);
        let mut sampler = RefusingRidge::new(2..4);
        let optimum = optimize_plane(&mut sampler, &start, &config).unwrap();
        assert_eq!(optimum.status, PlaneOptimizerStatus::Converged);
        assert_eq!(optimum.refused, 2);
        assert_eq!(optimum.samples, sampler.seeds.len());
        assert_eq!(optimum.samples, 1 + optimum.iterations + 2);
        let seed = config.sampler.seed;
        assert_eq!(sampler.seeds[..5], [seed, seed, seed, seed + 1, seed + 2]);
        assert!(sampler.seeds[5..].iter().all(|&later| later == seed + 2));
        assert!(sampler.seeds.len() > 5, "no plane after the refused one");
        let records = config.sampler.records;
        assert_eq!(
            optimum.evaluations,
            2 * config.sample_cost(records) + (optimum.samples - 2) * records
        );
    }

    #[test]
    fn a_plane_that_stays_refused_ends_the_search() {
        let start = Hyperplane::new(array![0.3, 0.0], array![1.0, 0.0]).unwrap();
        for (first, retries) in [(0, 0), (0, 2), (1, 0), (1, 2)] {
            let mut sampler = RefusingRidge::new(first..usize::MAX);
            let config = ridge_config().with_norm_test(0.0).with_retries(retries);
            let error = optimize_plane(&mut sampler, &start, &config).unwrap_err();
            assert!(
                matches!(error, SaddleError::NotEquilibrated { .. }),
                "{error}"
            );
            assert_eq!(sampler.seeds.len(), first + 1 + retries);
        }
    }

    /// The cap admits the start and a first trial. The trial is refused and
    /// there is nothing left to sample it again, so the start is the result.
    #[test]
    fn the_evaluation_cap_ends_the_repetitions_of_a_trial() {
        let start = Hyperplane::new(array![0.3, 0.0], array![1.0, 0.0]).unwrap();
        let config = ridge_config().with_norm_test(0.0);
        let config = config
            .clone()
            .with_max_evaluations(2 * config.sample_cost(config.sampler.records));
        let mut sampler = RefusingRidge::new(1..usize::MAX);
        let optimum = optimize_plane(&mut sampler, &start, &config).unwrap();
        assert_eq!(optimum.status, PlaneOptimizerStatus::MaxEvaluations);
        assert_eq!((optimum.samples, optimum.refused), (2, 1));
        assert_eq!((optimum.iterations, optimum.accepted), (0, 0));
        assert!(optimum.evaluations <= config.max_evaluations);
        let moved = &optimum.plane.point() - &start.point();
        assert!(moved.dot(&moved).sqrt() < 1.0e-12, "moved by {moved}");
    }

    /// The norm test wants more records for the start plane. That sample is
    /// refused, and the cap admits no other: the first one stays.
    #[test]
    fn the_evaluation_cap_ends_the_repetitions_of_a_larger_sample() {
        let start = Hyperplane::new(array![0.0, 0.0], array![1.0, 0.0]).unwrap();
        let config = ridge_config().with_max_records(800);
        let config = config
            .clone()
            .with_max_evaluations(400 + config.sample_cost(800));
        let first =
            sample_plane_with_sampler(&mut NoisyRidge { noise: 0.4 }, &start, &config.sampler)
                .unwrap();
        let mut sampler = RefusingRidge::new(1..usize::MAX);
        let optimum = optimize_plane(&mut sampler, &start, &config).unwrap();
        assert_eq!(optimum.status, PlaneOptimizerStatus::MaxEvaluations);
        assert_eq!((optimum.samples, optimum.refused), (2, 1));
        assert_eq!(
            (optimum.sample.records, optimum.sample.normal_force),
            (first.records, first.normal_force)
        );
        assert_eq!(optimum.trace.len(), 1);
        assert!(optimum.evaluations <= config.max_evaluations);
    }

    /// The cap admits one sample, and it is refused: there is no plane to
    /// return.
    #[test]
    fn a_refused_start_under_the_evaluation_cap_is_an_error() {
        let start = Hyperplane::new(array![0.3, 0.0], array![1.0, 0.0]).unwrap();
        let config = ridge_config();
        let config = config
            .clone()
            .with_max_evaluations(config.sample_cost(config.sampler.records));
        let mut sampler = RefusingRidge::new(0..usize::MAX);
        let error = optimize_plane(&mut sampler, &start, &config).unwrap_err();
        assert!(
            matches!(error, SaddleError::NotEquilibrated { .. }),
            "{error}"
        );
        assert_eq!(sampler.seeds.len(), 1);
    }

    /// The block error is `0.4 / √400 = 0.02` and the trust radius holds
    /// every step at 0.02, so each step from `d = 1` is below two
    /// propagated errors although the normal force is 50 errors from zero.
    #[test]
    fn steps_cut_at_the_trust_radius_do_not_converge() {
        let start = Hyperplane::new(array![1.0, 0.0], array![1.0, 0.0]).unwrap();
        let config = ridge_config()
            .with_max_translation(0.02)
            .with_max_iterations(400);
        let optimum = optimize_plane(&mut NoisyRidge { noise: 0.4 }, &start, &config).unwrap();
        assert_eq!(optimum.status, PlaneOptimizerStatus::Converged);
        let (force, error) = (
            optimum.sample.normal_force,
            optimum.sample.normal_force_error,
        );
        assert!(
            force.abs() <= config.confidence * error,
            "normal force {force} with error {error} after {} accepted planes",
            optimum.accepted
        );
    }

    /// The first radius is one, so the first trial goes from `d = 0.1` to
    /// `-0.9`, where `A` is lower, and is rejected. It still measured the
    /// curvature, which puts the second trial on the maximum. Without it
    /// the second trial would step to the edge of the smaller radius, past
    /// the maximum again.
    #[test]
    fn a_rejected_trial_measures_the_curvature() {
        let start = Hyperplane::new(array![0.1, 0.0], array![1.0, 0.0]).unwrap();
        let config = ridge_config()
            .with_max_translation(8.0)
            .with_max_iterations(2);
        let optimum = optimize_plane(&mut NoisyRidge { noise: 0.0 }, &start, &config).unwrap();
        assert_eq!((optimum.iterations, optimum.accepted), (2, 1));
        let offset = optimum.plane.point()[0];
        assert!(offset.abs() < 1.0e-14, "offset {offset}");
    }

    /// The same two trials from `d = 1/8`, whose steps are exact in binary:
    /// the accepted plane has no gradient left and the run ends there.
    #[test]
    fn a_vanished_gradient_is_converged() {
        let start = Hyperplane::new(array![0.125, 0.0], array![1.0, 0.0]).unwrap();
        let config = ridge_config().with_max_translation(8.0);
        let optimum = optimize_plane(&mut NoisyRidge { noise: 0.0 }, &start, &config).unwrap();
        assert_eq!((optimum.iterations, optimum.accepted), (2, 1));
        assert_eq!(optimum.sample.normal_force, 0.0);
        assert_eq!(optimum.status, PlaneOptimizerStatus::Converged);
    }

    #[test]
    fn noisy_zero_mean_optimum_terminates_under_the_force_call_cap() {
        let start = Hyperplane::new(array![0.02, 0.0], array![1.0, 0.03]).unwrap();
        let sampling = LangevinConfig::default()
            .with_thermal(0.2)
            .with_time_step(0.1)
            .with_burn_in(200)
            .with_stride(4)
            .with_records(600)
            .with_blocks(12)
            .with_seed(73);
        let mut sampler = AnalyticSurfaceSampler::new(&NoisyZeroMean, sampling.clone());
        let config = PlaneOptimizerConfig::default()
            .with_sampler(sampling)
            .with_max_records(2_400)
            .with_max_iterations(120)
            .with_max_evaluations(500_000)
            .with_tolerance(2.0e-4);
        let optimum = optimize_plane(&mut sampler, &start, &config).unwrap();
        assert_eq!(optimum.status, PlaneOptimizerStatus::Converged);
        assert!(optimum.evaluations <= config.max_evaluations);
        assert!(optimum.plane.distance(array![0.0, 0.0].view()).abs() < 0.01);
        assert!(optimum.plane.normal()[1].abs() < 0.01);
    }

    #[test]
    fn iteration_cap_returns_the_last_finite_estimate() {
        let start = Hyperplane::new(array![0.3, 0.1, -0.2], array![1.0, 0.3, -0.25]).unwrap();
        let optimum = PlaneOptimizer::new(&start, config().with_max_iterations(1))
            .unwrap()
            .run(&HarmonicSaddle)
            .unwrap();
        assert_eq!(optimum.status, PlaneOptimizerStatus::MaxIterations);
        assert!(optimum.sample.normal_force.is_finite());
    }

    #[test]
    fn evaluation_cap_returns_the_last_finite_estimate() {
        let start = Hyperplane::new(array![0.05, 0.0, 0.0], array![1.0, 0.04, -0.03]).unwrap();
        let model = QuadraticModel::new(
            array![0.0, 0.0, 0.0],
            Array2::from_diag(&array![-1.0, 2.0, 3.0]),
        );
        let mut sampler = ExactGaussianPlaneSampler::new(model).unwrap();
        let sampling = LangevinConfig::default().with_records(600).with_blocks(12);
        let first_sample_cap = sampling.burn_in + sampling.stride * sampling.records + 1;
        let config = PlaneOptimizerConfig::default()
            .with_sampler(sampling)
            .with_max_records(600)
            .with_max_evaluations(first_sample_cap);
        let optimum = optimize_plane(&mut sampler, &start, &config).unwrap();
        assert_eq!(optimum.status, PlaneOptimizerStatus::MaxEvaluations);
        assert!(optimum.evaluations <= config.max_evaluations);
        assert!(optimum.sample.normal_force.is_finite());
    }

    /// At `d = 0` the norm test asks for a larger sample than the cap
    /// admits. The start plane has still been sampled, so the trace holds
    /// it.
    #[test]
    fn a_plane_whose_larger_sample_is_refused_is_in_the_trace() {
        let start = Hyperplane::new(array![0.0, 0.0], array![1.0, 0.0]).unwrap();
        let config = ridge_config()
            .with_max_records(40_000)
            .with_max_evaluations(3000);
        let optimum = optimize_plane(&mut NoisyRidge { noise: 0.4 }, &start, &config).unwrap();
        assert_eq!(optimum.status, PlaneOptimizerStatus::MaxEvaluations);
        assert!(optimum.evaluations <= config.max_evaluations);
        assert_eq!(optimum.trace.len(), optimum.accepted + 1);
        assert_eq!(
            optimum.trace[0].normal_force_error,
            optimum.sample.normal_force_error
        );
    }

    /// The cap admits the start and refuses the first trial.
    #[test]
    fn an_iteration_without_a_sample_is_not_counted() {
        let start = Hyperplane::new(array![0.3, 0.0], array![1.0, 0.0]).unwrap();
        let config = ridge_config()
            .with_norm_test(0.0)
            .with_max_evaluations(2800);
        let optimum = optimize_plane(&mut NoisyRidge { noise: 0.4 }, &start, &config).unwrap();
        assert_eq!(optimum.status, PlaneOptimizerStatus::MaxEvaluations);
        assert_eq!(optimum.samples, 1);
        assert_eq!(optimum.iterations + 1, optimum.samples);
    }

    /// A plane that only turns, with a cap below the first trial. The trust
    /// region shrinks its radius for every refused trial, until a step
    /// leaves the normal as it is.
    #[test]
    fn a_refused_turn_ends_at_the_cap() {
        let start = Hyperplane::new(array![0.0, 0.0], array![0.6, 0.8]).unwrap();
        let sampling = LangevinConfig::default().with_records(40).with_blocks(4);
        let first_sample = sampling.burn_in + sampling.stride * sampling.records + 1;
        let config = PlaneOptimizerConfig::default()
            .with_sampler(sampling)
            .with_max_records(40)
            .with_translate(false)
            .with_max_evaluations(first_sample);
        let optimum = optimize_plane(&mut TurningRidge { peak: 0.5 }, &start, &config).unwrap();
        assert_eq!(optimum.status, PlaneOptimizerStatus::MaxEvaluations);
        assert_eq!((optimum.iterations, optimum.accepted), (0, 0));
        assert_eq!((optimum.samples, optimum.trace.len()), (1, 1));
    }

    /// `A = -(θ - peak - 10⁻¹⁷)² / 2` in the angle `θ` of the normal,
    /// without noise.
    struct TurningRidge {
        peak: f64,
    }

    impl HyperplaneSampler for TurningRidge {
        fn sample_hyperplane(
            &mut self,
            plane: &Hyperplane,
            budget: &HyperplaneSampleBudget,
        ) -> Result<HyperplaneEnsemble, SaddleError> {
            let normal = plane.normal();
            let miss = normal[1].atan2(normal[0]) - self.peak - 1.0e-17;
            let arm = array![-normal[1], normal[0]];
            let record = HyperplaneObservation::default()
                .with_constraint_force(-miss)
                .with_position(&plane.point() + &arm)
                .with_projected_force(Array1::zeros(2));
            Ok(HyperplaneEnsemble::new(
                vec![record; budget.samples],
                budget.samples,
                1.0,
            ))
        }
    }

    /// The first trial, a trust radius from the start, measures the
    /// curvature. The step to the maximum is then 10⁻¹⁷, which leaves the
    /// normal as it is: the trial is the current plane and is not sampled.
    #[test]
    fn a_step_below_the_rounding_of_the_plane_is_converged() {
        let start = Hyperplane::new(array![0.0, 0.0], array![0.6, 0.8]).unwrap();
        let peak = start.normal()[1].atan2(start.normal()[0]);
        let config = PlaneOptimizerConfig::default()
            .with_sampler(LangevinConfig::default().with_records(40).with_blocks(4))
            .with_max_records(40)
            .with_translate(false)
            .with_tolerance(1.0e-12);
        let optimum = optimize_plane(&mut TurningRidge { peak }, &start, &config).unwrap();
        assert_eq!(optimum.status, PlaneOptimizerStatus::Converged);
        assert_eq!(optimum.plane.normal(), start.normal());
        assert_eq!(optimum.trace.len(), optimum.accepted + 1);
        assert_eq!(optimum.iterations + 1, optimum.samples);
    }

    /// Three Hessian actions of two evaluations each, then the first sample
    /// of 151: the harmonic metric needs a cap of 157.
    #[test]
    fn the_evaluation_cap_counts_the_harmonic_metric() {
        let start = Hyperplane::new(array![0.3, 0.1, -0.2], array![1.0, 0.3, -0.25]).unwrap();
        let reference = HarmonicReference::new(array![0.0, 0.0, 0.0]);
        let run = |cap| {
            let config = PlaneOptimizerConfig::default()
                .with_sampler(
                    LangevinConfig::default()
                        .with_thermal(0.2)
                        .with_time_step(0.3)
                        .with_burn_in(50)
                        .with_stride(1)
                        .with_records(100)
                        .with_blocks(4),
                )
                .with_metric(PlaneMetric::Harmonic(reference.clone()))
                .with_max_evaluations(cap);
            PlaneOptimizer::new(&start, config)
                .unwrap()
                .run(&HarmonicSaddle)
        };
        let refused = run(156);
        assert!(
            matches!(refused, Err(SaddleError::Invalid(_))),
            "{:?}",
            refused.map(|optimum| (optimum.status, optimum.evaluations))
        );
        let optimum = run(157).unwrap();
        assert_eq!(optimum.status, PlaneOptimizerStatus::MaxEvaluations);
        assert_eq!(optimum.evaluations, 157);
    }

    #[test]
    fn analytic_two_dimensional_plane_is_found() {
        let start = Hyperplane::new(array![0.2, -0.1], array![1.0, 0.15]).unwrap();
        let optimum = PlaneOptimizer::new(&start, config())
            .unwrap()
            .run(&HarmonicSaddle2d)
            .unwrap();
        let normal = optimum.plane.normal();
        assert!(normal[1].abs() < 1.0e-4, "normal = {normal:?}");
        assert!(
            optimum.plane.distance(array![0.0, 0.0].view()).abs() < 1.0e-4,
            "point = {:?}",
            optimum.plane.point()
        );
    }

    #[test]
    fn the_harmonic_metric_finds_the_saddle_plane() {
        let start = Hyperplane::new(array![0.3, 0.1, -0.2], array![1.0, 0.3, -0.25]).unwrap();
        let reference = HarmonicReference::new(array![0.0, 0.0, 0.0]);
        let config = config().with_metric(PlaneMetric::Harmonic(reference));
        let optimum = PlaneOptimizer::new(&start, config)
            .unwrap()
            .run(&HarmonicSaddle)
            .unwrap();
        assert_at_the_saddle_plane(&optimum);
    }

    /// `H∥ = diag(2, 3)` in the plane `x = 0` and `λ₁ = -1`, so
    /// `G = (kT/|λ₁|)(I + |λ₁| H∥⁻¹)` is diagonal with `kT (1, 1.5, 4/3)`.
    /// It inverts on every tangent space, inside a rotation basis too.
    #[test]
    fn the_harmonic_metric_inverts_on_the_tangent_space() {
        let normal = array![1.0, 0.0, 0.0];
        let reference = HarmonicReference::new(array![0.0, 0.0, 0.0]);
        let kt = 0.2;
        for basis in [None, Some(array![[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])] {
            let subspace = Subspace::new(3, Vec::new(), basis.as_ref(), true).unwrap();
            let mut evaluations = 0;
            let metric = HarmonicRotation::new(
                &HarmonicSaddle,
                &reference,
                &subspace,
                normal.view(),
                kt,
                8,
                &mut evaluations,
            )
            .unwrap();
            assert!((metric.curvature - 1.0).abs() < 1.0e-6);
            assert_eq!(evaluations, 2 * 3);
            let image = metric.full(&array![1.0, 1.0, 1.0]);
            let exact = array![kt, 1.5 * kt, 4.0 / 3.0 * kt];
            assert!(
                (&image - &exact).iter().all(|e| e.abs() < 1.0e-6),
                "{image}"
            );
            let at = subspace.project(array![0.8, 0.36, 0.48].view());
            let at = &at / at.dot(&at).sqrt();
            let v = subspace.tangent(at.view(), array![0.1, -0.7, 0.4].view());
            let gv = metric.apply(&at, &v);
            let back = metric.solve(&at, &gv);
            assert!(
                (&back - &v).iter().all(|e| e.abs() < 1.0e-10),
                "{back} against {v}"
            );
            assert!(gv.dot(&v) > 0.0);
        }
    }

    /// The convergence test divides a gradient error by the curvature, so
    /// each factor's curvature is the smallest eigenvalue of the model
    /// Hessian on it: `kT` for a turn and `|λ₁|` for the offset. Here
    /// `|λ₁| G = kT diag(1.5, 4/3)` on the tangent space of `e_x`.
    #[test]
    fn harmonic_curvatures_bound_the_model_hessian_from_below() {
        let normal = array![1.0, 0.0, 0.0];
        let kt = 0.2;
        let subspace = Subspace::new(3, Vec::new(), None, true).unwrap();
        let metric = HarmonicRotation::new(
            &HarmonicSaddle,
            &HarmonicReference::new(array![0.0, 0.0, 0.0]),
            &subspace,
            normal.view(),
            kt,
            8,
            &mut 0,
        )
        .unwrap();
        let model = Model::Harmonic {
            curvature: metric.curvature,
            metric: Arc::new(metric),
        };
        let (rotation, offset) = model.curvatures();
        assert!((rotation - kt).abs() < 1.0e-6, "rotation {rotation}");
        assert!((offset - 1.0).abs() < 1.0e-6, "offset {offset}");
        let Model::Harmonic { curvature, metric } = &model else {
            unreachable!()
        };
        for (turn, exact) in [
            (array![0.0, 1.0, 0.0], 1.5 * kt),
            (array![0.0, 0.0, 1.0], 4.0 / 3.0 * kt),
        ] {
            let along = curvature * turn.dot(&metric.apply(&normal, &turn));
            assert!((along - exact).abs() < 1.0e-6, "{along} against {exact}");
            assert!(rotation <= along);
        }
    }

    #[test]
    fn rotation_alone_turns_about_the_point() {
        let start = Hyperplane::new(array![0.0, 0.4, 0.0], array![1.0, 0.2, 0.0]).unwrap();
        let optimum = PlaneOptimizer::new(&start, config().with_translate(false))
            .unwrap()
            .run(&HarmonicSaddle)
            .unwrap();
        assert_eq!(optimum.plane.point(), start.point());
        assert!(optimum.plane.normal()[1].abs() < 1.0e-4);
    }

    #[test]
    fn a_rotation_basis_keeps_the_normal_in_its_span() {
        let start = Hyperplane::new(array![0.1, 0.0, 0.2], array![1.0, 0.3, 0.0]).unwrap();
        let config = config().with_rotation_basis(array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let optimum = PlaneOptimizer::new(&start, config.clone())
            .unwrap()
            .run(&HarmonicSaddle)
            .unwrap();
        assert_eq!(optimum.plane.normal()[2], 0.0);
        assert!(optimum.plane.normal()[1].abs() < 1.0e-4);
        let outside = Hyperplane::new(array![0.0, 0.0, 0.0], array![1.0, 0.0, 0.3]).unwrap();
        let error = PlaneOptimizer::new(&outside, config)
            .unwrap()
            .run(&HarmonicSaddle)
            .unwrap_err();
        assert!(error.to_string().contains("rotation basis"), "{error}");
    }

    #[test]
    fn settings_are_checked() {
        let start = Hyperplane::new(array![0.0, 0.0, 0.0], array![1.0, 0.0, 0.0]).unwrap();
        for config in [
            config().with_translate(false).with_rotate(false),
            config().with_max_rotation(0.0),
            config().with_patience(0),
            config().with_rotation_basis(array![[1.0, 0.0]]),
            config().with_metric(PlaneMetric::Harmonic(HarmonicReference::new(array![0.0]))),
        ] {
            assert!(PlaneOptimizer::new(&start, config).is_err());
        }
    }

    /// One held direction in two dimensions fills the sphere of normals.
    struct HoldsTheOnlyTurn {
        sampled: bool,
    }

    impl HyperplaneSampler for HoldsTheOnlyTurn {
        fn sample_hyperplane(
            &mut self,
            _plane: &Hyperplane,
            _budget: &HyperplaneSampleBudget,
        ) -> Result<HyperplaneEnsemble, SaddleError> {
            self.sampled = true;
            Err(SaddleError::Invalid(
                "the optimizer sampled despite a full constraint".into(),
            ))
        }

        fn constrained_directions(
            &mut self,
            _plane: &Hyperplane,
        ) -> Result<Vec<Array1<f64>>, SaddleError> {
            Ok(vec![array![0.0, 1.0]])
        }
    }

    #[test]
    fn a_full_constraint_stops_the_optimizer_before_sampling() {
        let plane = Hyperplane::new(array![0.0, 0.0], array![1.0, 0.0]).unwrap();
        let optimizer = PlaneOptimizer::new(&plane, PlaneOptimizerConfig::default()).unwrap();
        let mut sampler = HoldsTheOnlyTurn { sampled: false };
        let error = optimizer
            .run_with_sampler(&mut sampler)
            .expect_err("the held direction fills the sphere");
        assert!(error.to_string().contains("no room to turn"), "{error}");
        assert!(!sampler.sampled);
    }
}
