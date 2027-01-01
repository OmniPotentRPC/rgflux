//! Sample a force surface as a posterior.
//!
//! [`SurfaceTarget`] adapts [`ForceSurface`] to the shared sampler's
//! [`eindir_sample::Target`]. Every [`rgsaddle::PointSurface`] is a
//! [`ForceSurface`], so the same adapter covers it. [`sample_surface`] runs
//! that sampler's warmup and frozen draws without the caller naming the
//! sampler crate. A surface error other than a non-finite energy or force
//! is the value `sample_surface` returns. A non-finite energy or force
//! during a draw is a divergence. A start that is not finite is an error.
//! One chain returns its draws. Rank R-hat needs two chains, and asking the
//! shared sampler for it on one chain returns an error.

use eindir_sample::UnitNormal;
use ndarray::ArrayView1;
use rand::SeedableRng;

use crate::engine::ForceSurface;
use crate::error::FluxError;

/// A [`ForceSurface`] seen as a potential `U` with gradient `dU/dq`.
///
/// The surface returns the physical force `F = -dU/dq`. This adapter stores
/// `U` and writes `dU/dq = -F`.
#[derive(Clone, Debug)]
pub struct SurfaceTarget<S> {
    surface: S,
    dim: usize,
    cell: Option<[f64; 9]>,
}

impl<S> SurfaceTarget<S>
where
    S: ForceSurface,
{
    /// Adapt `surface` on configurations of length `dim`.
    ///
    /// # Errors
    ///
    /// [`FluxError::InvalidConfig`] when `dim` is zero.
    pub fn new(surface: S, dim: usize) -> Result<Self, FluxError> {
        if dim == 0 {
            return Err(FluxError::InvalidConfig(
                "a posterior target has at least one coordinate",
            ));
        }
        Ok(Self {
            surface,
            dim,
            cell: None,
        })
    }

    /// Evaluate the surface in this periodic cell.
    #[must_use]
    pub fn with_cell(mut self, cell: [f64; 9]) -> Self {
        self.cell = Some(cell);
        self
    }

    /// Borrow the surface.
    #[must_use]
    pub fn surface(&self) -> &S {
        &self.surface
    }
}

impl<S> eindir_sample::Target for SurfaceTarget<S>
where
    S: ForceSurface,
{
    fn dim(&self) -> usize {
        self.dim
    }

    fn evaluate(
        &mut self,
        q: &[f64],
        gradient: &mut [f64],
    ) -> Result<eindir_sample::Evaluation, eindir_sample::Error> {
        if q.len() != self.dim || gradient.len() != self.dim {
            return Err(eindir_sample::Error::Dimension {
                expected: self.dim,
                got: q.len().max(gradient.len()),
            });
        }
        match self
            .surface
            .energy_and_forces(ArrayView1::from(q), self.cell.as_ref())
        {
            Ok((energy, forces)) => {
                if forces.len() != self.dim {
                    return Err(eindir_sample::Error::Dimension {
                        expected: self.dim,
                        got: forces.len(),
                    });
                }
                for (slot, force) in gradient.iter_mut().zip(forces.iter()) {
                    *slot = -force;
                }
                Ok(eindir_sample::Evaluation::Energy(energy))
            }
            Err(FluxError::NonFinite(_)) => Ok(eindir_sample::Evaluation::Energy(f64::NAN)),
            Err(err) => Err(eindir_sample::Error::target(err)),
        }
    }
}

/// Separates chain `index` from `seed`.
///
/// The mixer is the shared sampler's. Successive chains do not share a generator.
#[must_use]
pub fn chain_seed(seed: u64, index: usize) -> u64 {
    eindir_sample::chain_seed(seed, index as u64)
}

/// Fraction of the harmonic length `sqrt(kT / k)` used to spread a later chain.
///
/// The earlier start used a quarter of `sqrt(kT)`. The same quarter of the
/// curvature length stays inside a harmonic well.
const DISPERSION_FRACTION: f64 = 0.25;

/// Halving steps before a non-finite dispersed start sits on the anchor.
const WALK_BACK: usize = 64;

/// Offset that separates a dispersed start's generator from its chain.
const START_STREAM: u64 = 0x9E37_79B9;

/// Reject a start that has any non-finite coordinate.
fn finite_start(start: &[f64]) -> Result<(), FluxError> {
    if start.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(FluxError::NonFinite("posterior start"))
    }
}

/// Draw a posterior on `surface`, starting at `start`, at temperature `thermal`.
///
/// Chain 0 starts at `start`. Each later chain starts at a dispersed point.
/// The width on a coordinate is a quarter of `sqrt(kT / k)`, where `k` is
/// that coordinate's curvature from [`eindir_sample::diagonal_curvature`].
/// A flat or negative curvature has no positive length, so that coordinate
/// stays at `start`. One chain spends nothing on the spread. Further chains
/// share one diagonal probe, which evaluates the force twice per coordinate
/// and reuses the gradient already stored on the first chain. A dispersed
/// point whose energy or force is not finite moves halfway toward `start`,
/// at most 64 times, and then tries `start`. Any other surface error is
/// returned. Every chain's generator is `StdRng`
/// seeded by [`chain_seed`]. One chain returns its draws and does not report
/// R-hat. The surface force is negated into the potential gradient.
///
/// The surface is evaluated with no cell. For a periodic surface, pass a
/// [`ForceSurface`] that supplies its own cell to the inner surface.
///
/// # Errors
///
/// [`FluxError::NonFinite`] when any coordinate of `start` is not finite,
/// before a surface call or a dispersion. [`FluxError`] when `chains` is
/// zero, or the start, the plan, or a surface call cannot run.
pub fn sample_surface<S>(
    surface: S,
    start: &[f64],
    thermal: f64,
    plan: &eindir_sample::SamplePlan,
    chains: usize,
    seed: u64,
) -> Result<eindir_sample::Sample, FluxError>
where
    S: ForceSurface + Clone + Send,
{
    if chains == 0 {
        return Err(FluxError::InvalidConfig(
            "a posterior needs at least one chain",
        ));
    }
    finite_start(start)?;
    let (first_target, first_chain, first_rng) =
        place_chain(surface.clone(), start, start, thermal, seed, 0, false)?;
    let widths = if chains == 1 {
        None
    } else {
        Some(dispersion_widths(
            &surface,
            first_chain.position(),
            first_chain.gradient(),
            thermal,
        )?)
    };
    let mut slots = Vec::with_capacity(chains);
    slots.push(eindir_sample::Slot::new(
        first_target,
        first_chain,
        first_rng,
    ));
    if let Some(widths) = widths {
        for index in 1..chains {
            let guess = dispersed_start(start, &widths, seed, index);
            let (target, chain, rng) =
                place_chain(surface.clone(), &guess, start, thermal, seed, index, true)?;
            slots.push(eindir_sample::Slot::new(target, chain, rng));
        }
    }
    eindir_sample::sample(&mut slots, plan, |_| false).map_err(FluxError::from)
}

/// Draw a posterior from caller-given `starts`, one slice per chain.
///
/// Chain `index` uses [`chain_seed`]`(seed, index)`. One chain returns its
/// draws. A non-finite energy or force during a draw is a divergence. Any
/// other surface error is the error this function returns. The surface is
/// evaluated with no cell, as in [`sample_surface`].
///
/// # Errors
///
/// [`FluxError::NonFinite`] when any coordinate of a start is not finite,
/// before a surface call. [`FluxError`] when `starts` is empty, the slices
/// disagree in length, or a start, the plan, or a surface call cannot run.
pub fn sample_surface_from<S>(
    surface: S,
    starts: &[&[f64]],
    thermal: f64,
    plan: &eindir_sample::SamplePlan,
    seed: u64,
) -> Result<eindir_sample::Sample, FluxError>
where
    S: ForceSurface + Clone + Send,
{
    if starts.is_empty() {
        return Err(FluxError::InvalidConfig(
            "a posterior needs at least one chain",
        ));
    }
    let dim = starts[0].len();
    if starts.iter().any(|start| start.len() != dim) {
        return Err(FluxError::InvalidConfig(
            "posterior starts differ in length",
        ));
    }
    for start in starts {
        finite_start(start)?;
    }
    let mut slots = Vec::with_capacity(starts.len());
    for (index, start) in starts.iter().enumerate() {
        let (target, chain, rng) =
            place_chain(surface.clone(), start, start, thermal, seed, index, false)?;
        slots.push(eindir_sample::Slot::new(target, chain, rng));
    }
    eindir_sample::sample(&mut slots, plan, |_| false).map_err(FluxError::from)
}

/// Start one chain at `guess`.
///
/// `walk` is set only for a dispersed start. A caller start is tried at
/// `anchor` and does not move. A dispersed start whose energy or force is
/// not finite moves halfway toward `anchor`, at most [`WALK_BACK`] times,
/// and then tries `anchor`. Any other error is returned.
fn place_chain<S>(
    surface: S,
    guess: &[f64],
    anchor: &[f64],
    thermal: f64,
    seed: u64,
    index: usize,
    walk: bool,
) -> Result<(SurfaceTarget<S>, eindir_sample::Chain, rand::rngs::StdRng), FluxError>
where
    S: ForceSurface,
{
    let mut target = SurfaceTarget::new(surface, guess.len())?;
    if guess.len() != anchor.len() {
        return Err(FluxError::InvalidConfig(
            "a posterior start differs in length from its anchor",
        ));
    }
    let mut rng = rand::rngs::StdRng::seed_from_u64(chain_seed(seed, index));
    let mut point = guess.to_vec();
    let halvings = if walk { WALK_BACK } else { 0 };
    for _ in 0..halvings {
        if point.iter().zip(anchor).all(|(left, right)| left == right) {
            break;
        }
        if !point.iter().copied().all(f64::is_finite) {
            break;
        }
        match eindir_sample::Chain::from_target(&mut target, &point, thermal, &mut rng) {
            Ok(chain) => return Ok((target, chain, rng)),
            Err(eindir_sample::Error::NonFinite) => {}
            Err(err) => return Err(FluxError::from(err)),
        }
        for (slot, origin) in point.iter_mut().zip(anchor) {
            *slot = 0.5 * (*slot + *origin);
        }
    }
    point.clone_from_slice(anchor);
    eindir_sample::Chain::from_target(&mut target, &point, thermal, &mut rng)
        .map(|chain| (target, chain, rng))
        .map_err(FluxError::from)
}

/// Widths for a later chain, from the curvature at `origin`.
///
/// The probe evaluates the force twice per coordinate. A curvature that is
/// not finite and positive gives width 0.
fn dispersion_widths<S>(
    surface: &S,
    origin: &[f64],
    gradient: &[f64],
    thermal: f64,
) -> Result<Vec<f64>, FluxError>
where
    S: ForceSurface + Clone,
{
    let dim = origin.len();
    if dim == 0 || !(thermal.is_finite() && thermal > 0.0) {
        return Ok(vec![0.0; dim]);
    }
    let mut target = SurfaceTarget::new(surface.clone(), dim)?;
    let mut hessian = vec![0.0; dim];
    let mut low = vec![0.0; dim];
    let mut high = vec![0.0; dim];
    let mut low_grad = vec![0.0; dim];
    let mut high_grad = vec![0.0; dim];
    let mut buffers = eindir_sample::gle_mass::CurvatureBuffers {
        hessian: &mut hessian,
        low: &mut low,
        high: &mut high,
        low_grad: &mut low_grad,
        high_grad: &mut high_grad,
    };
    eindir_sample::diagonal_curvature(&mut target, origin, gradient, None, &mut buffers)
        .map_err(FluxError::from)?;
    Ok(hessian
        .iter()
        .map(|curvature| {
            if *curvature > 0.0 && thermal.is_finite() && thermal > 0.0 {
                DISPERSION_FRACTION * (thermal / *curvature).sqrt()
            } else {
                0.0
            }
        })
        .collect())
}

/// Move `origin` by one normal draw on each width.
fn dispersed_start(origin: &[f64], widths: &[f64], seed: u64, index: usize) -> Vec<f64> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(eindir_sample::chain_seed(
        seed,
        (index as u64).wrapping_add(START_STREAM),
    ));
    origin
        .iter()
        .zip(widths)
        .map(|(center, width)| center + width * rng.unit_normal())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use eindir_sample::Target;
    use ndarray::{Array1, ArrayView1};

    #[derive(Clone)]
    struct Bowl;

    impl ForceSurface for Bowl {
        fn energy_and_forces(
            &self,
            positions: ArrayView1<'_, f64>,
            _cell: Option<&[f64; 9]>,
        ) -> Result<(f64, Array1<f64>), FluxError> {
            let energy = 0.5 * positions.dot(&positions);
            Ok((energy, positions.to_owned().mapv(|q| -q)))
        }
    }

    #[test]
    fn the_surface_gradient_is_the_negated_force() {
        let mut target = SurfaceTarget::new(Bowl, 2).expect("dimension");
        let mut gradient = [0.0; 2];
        let energy = target
            .evaluate(&[0.5, -0.25], &mut gradient)
            .expect("evaluation");
        assert_eq!(energy, eindir_sample::Evaluation::Energy(0.15625));
        assert_eq!(gradient, [0.5, -0.25]);
    }

    #[test]
    fn a_harmonic_surface_returns_a_finite_draw() {
        let kernel =
            eindir_sample::Kernel::Hmc(eindir_sample::HmcConfig::new(0.5, 1).expect("kernel"));
        let plan = eindir_sample::SamplePlan::new(kernel)
            .with_search(false)
            .with_draws(4);
        let sample = sample_surface(Bowl, &[0.0], 1.0, &plan, 1, 7).expect("sample");
        assert_eq!(sample.dim, 1);
        assert_eq!(sample.kept, 4);
        assert!(sample.draws.iter().all(|value| value.is_finite()));
        assert_eq!(sample.divergences, 0);
    }

    #[test]
    fn a_harmonic_surface_matches_a_temperature_other_than_one() {
        let thermal = 2.5;
        let kernel =
            eindir_sample::Kernel::Hmc(eindir_sample::HmcConfig::new(0.4, 4).expect("kernel"));
        let plan = eindir_sample::SamplePlan::new(kernel)
            .with_search(false)
            .with_warmup(400)
            .with_draws(4_000);
        let sample = sample_surface(Bowl, &[0.0], thermal, &plan, 4, 11).expect("sample");
        assert_eq!(sample.chains, 4);
        let count = sample.draws.len() as f64;
        let mean = sample.draws.iter().sum::<f64>() / count;
        let second = sample.draws.iter().map(|q| q * q).sum::<f64>() / count;
        let variance = second - mean * mean;
        assert!(mean.abs() < 0.15, "mean {mean}");
        assert!(
            (variance - thermal).abs() < 0.35,
            "variance {variance} against kT {thermal}"
        );
    }

    #[test]
    fn one_chain_returns_draws_and_rank_rhat_is_refused() {
        let kernel =
            eindir_sample::Kernel::Hmc(eindir_sample::HmcConfig::new(0.5, 1).expect("kernel"));
        let plan = eindir_sample::SamplePlan::new(kernel)
            .with_search(false)
            .with_draws(8);
        let sample = sample_surface(Bowl, &[0.25], 1.0, &plan, 1, 3).expect("sample");
        assert_eq!(sample.chains, 1);
        assert_eq!(sample.draws.len(), 8);
        assert!(sample.draws.iter().all(|value| value.is_finite()));
        let refused = eindir_sample::bulk_rhat(&[&sample.draws]);
        assert!(matches!(refused, Err(eindir_sample::Error::Invalid(_))));
    }

    #[test]
    fn caller_given_starts_use_chain_seed() {
        let kernel =
            eindir_sample::Kernel::Hmc(eindir_sample::HmcConfig::new(0.4, 2).expect("kernel"));
        let plan = eindir_sample::SamplePlan::new(kernel)
            .with_search(false)
            .with_draws(2);
        let first = [0.1_f64];
        let second = [-0.4_f64];
        let sample = sample_surface_from(Bowl, &[&first, &second], 1.0, &plan, chain_seed(9, 0))
            .expect("sample");
        assert_eq!(sample.chains, 2);
        assert_eq!(sample.kept, 2);
        assert!(sample.draws.iter().all(|value| value.is_finite()));
        assert_ne!(chain_seed(9, 0), chain_seed(9, 1));
    }

    #[derive(Clone)]
    struct Hole {
        limit: f64,
    }

    impl ForceSurface for Hole {
        fn energy_and_forces(
            &self,
            positions: ArrayView1<'_, f64>,
            _cell: Option<&[f64; 9]>,
        ) -> Result<(f64, Array1<f64>), FluxError> {
            let x = positions[0];
            if x.abs() > self.limit {
                return Ok((f64::NAN, Array1::from_vec(vec![f64::NAN])));
            }
            Ok((0.5 * x * x, Array1::from_vec(vec![-x])))
        }
    }

    #[test]
    fn a_non_finite_dispersed_start_moves_back() {
        let kernel =
            eindir_sample::Kernel::Hmc(eindir_sample::HmcConfig::new(0.2, 1).expect("kernel"));
        let plan = eindir_sample::SamplePlan::new(kernel)
            .with_search(false)
            .with_draws(2);
        let sample =
            sample_surface(Hole { limit: 0.2 }, &[0.0], 16.0, &plan, 8, 5).expect("sample");
        assert_eq!(sample.chains, 8);
        assert!(sample.draws.iter().all(|value| value.is_finite()));
        let outside = sample_surface(Hole { limit: 0.2 }, &[1.0], 1.0, &plan, 1, 1);
        assert!(
            matches!(outside, Err(FluxError::NonFinite(_))),
            "a non-finite anchor should fail"
        );
        let far = place_chain(Hole { limit: 0.2 }, &[1.0e6], &[0.0], 1.0, 2, 1, true).expect("far");
        assert!(far.1.position()[0].abs() <= 0.2);
    }

    #[derive(Clone)]
    struct Stop;

    impl ForceSurface for Stop {
        fn energy_and_forces(
            &self,
            _positions: ArrayView1<'_, f64>,
            _cell: Option<&[f64; 9]>,
        ) -> Result<(f64, Array1<f64>), FluxError> {
            Err(FluxError::InvalidConfig("the surface stopped"))
        }
    }

    #[test]
    fn a_surface_error_is_returned() {
        let kernel =
            eindir_sample::Kernel::Hmc(eindir_sample::HmcConfig::new(0.2, 1).expect("kernel"));
        let plan = eindir_sample::SamplePlan::new(kernel)
            .with_search(false)
            .with_draws(1);
        let err = sample_surface(Stop, &[0.0], 1.0, &plan, 4, 3).expect_err("stop");
        assert!(matches!(
            err,
            FluxError::InvalidConfig("the surface stopped")
        ));
    }

    #[derive(Clone)]
    struct Scaled {
        factor: f64,
    }

    impl ForceSurface for Scaled {
        fn energy_and_forces(
            &self,
            positions: ArrayView1<'_, f64>,
            _cell: Option<&[f64; 9]>,
        ) -> Result<(f64, Array1<f64>), FluxError> {
            let y = positions[0] / self.factor;
            Ok((0.5 * y * y, Array1::from_vec(vec![-y / self.factor])))
        }
    }

    #[test]
    fn a_coordinate_rescaling_rescales_the_spread() {
        let thermal = 1.0;
        let narrow =
            dispersion_widths(&Scaled { factor: 1.0 }, &[0.0], &[0.0], thermal).expect("narrow");
        let wide =
            dispersion_widths(&Scaled { factor: 1.0e3 }, &[0.0], &[0.0], thermal).expect("wide");
        assert!(
            (wide[0] / narrow[0] - 1.0e3).abs() < 1.0e-6,
            "widths {narrow:?} {wide:?}"
        );
        let left = dispersed_start(&[0.0], &narrow, 4, 1);
        let right = dispersed_start(&[0.0], &wide, 4, 1);
        assert!(
            (right[0] / left[0] - 1.0e3).abs() < 1.0e-6,
            "starts {left:?} {right:?}"
        );
    }

    #[derive(Clone)]
    struct Flat;

    impl ForceSurface for Flat {
        fn energy_and_forces(
            &self,
            positions: ArrayView1<'_, f64>,
            _cell: Option<&[f64; 9]>,
        ) -> Result<(f64, Array1<f64>), FluxError> {
            Ok((0.0, Array1::zeros(positions.len())))
        }
    }

    #[derive(Clone)]
    struct Hill;

    impl ForceSurface for Hill {
        fn energy_and_forces(
            &self,
            positions: ArrayView1<'_, f64>,
            _cell: Option<&[f64; 9]>,
        ) -> Result<(f64, Array1<f64>), FluxError> {
            let x = positions[0];
            Ok((-0.5 * x * x, Array1::from_vec(vec![x])))
        }
    }

    #[test]
    fn a_flat_or_negative_curvature_does_not_spread() {
        let flat = dispersion_widths(&Flat, &[0.0], &[0.0], 1.0).expect("flat");
        let hill = dispersion_widths(&Hill, &[0.0], &[0.0], 1.0).expect("hill");
        assert_eq!(flat, vec![0.0]);
        assert_eq!(hill, vec![0.0]);
        let harmonic = dispersion_widths(&Bowl, &[0.0], &[0.0], 1.0).expect("bowl");
        assert!((harmonic[0] - 0.25).abs() < 1.0e-9, "{harmonic:?}");
    }

    #[derive(Clone)]
    struct Counted {
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl ForceSurface for Counted {
        fn energy_and_forces(
            &self,
            positions: ArrayView1<'_, f64>,
            _cell: Option<&[f64; 9]>,
        ) -> Result<(f64, Array1<f64>), FluxError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let x = positions[0];
            Ok((0.5 * x * x, Array1::from_vec(vec![-x])))
        }
    }

    #[test]
    fn one_chain_does_not_probe_curvature() {
        let kernel =
            eindir_sample::Kernel::Hmc(eindir_sample::HmcConfig::new(0.5, 1).expect("kernel"));
        let plan = eindir_sample::SamplePlan::new(kernel)
            .with_search(false)
            .with_warmup(0)
            .with_draws(0);
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let surface = Counted {
            calls: calls.clone(),
        };
        sample_surface(surface.clone(), &[0.0], 1.0, &plan, 1, 2).expect("one");
        let through = calls.load(std::sync::atomic::Ordering::SeqCst);
        calls.store(0, std::sync::atomic::Ordering::SeqCst);
        let mut target = SurfaceTarget::new(surface, 1).expect("target");
        let mut rng = rand::rngs::StdRng::seed_from_u64(chain_seed(2, 0));
        let chain =
            eindir_sample::Chain::from_target(&mut target, &[0.0], 1.0, &mut rng).expect("chain");
        let mut slots = [eindir_sample::Slot::new(target, chain, rng)];
        eindir_sample::sample(&mut slots, &plan, |_| false).expect("sample");
        assert_eq!(through, calls.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn a_non_finite_start_is_an_error() {
        let kernel =
            eindir_sample::Kernel::Hmc(eindir_sample::HmcConfig::new(0.2, 1).expect("kernel"));
        let plan = eindir_sample::SamplePlan::new(kernel)
            .with_search(false)
            .with_draws(1);
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let surface = Counted {
            calls: calls.clone(),
        };
        for start in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err =
                sample_surface(surface.clone(), &[start], 1.0, &plan, 1, 1).expect_err("start");
            assert!(matches!(err, FluxError::NonFinite(_)), "{err:?}");
        }
        let bad = [0.0, f64::NAN];
        let err = sample_surface(surface.clone(), &bad, 1.0, &plan, 2, 1).expect_err("coord");
        assert!(matches!(err, FluxError::NonFinite(_)), "{err:?}");
        let first = [0.0_f64];
        let second = [f64::NAN];
        let err =
            sample_surface_from(surface, &[&first, &second], 1.0, &plan, 1).expect_err("from");
        assert!(matches!(err, FluxError::NonFinite(_)), "{err:?}");
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    }
}
