//! Own-frame plane sampling and transmission corrections for Cartesian PAFI.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgsaddle::arc_path::PathFrame;

use super::*;
use crate::engine::{HyperplaneConstraint, RigidPlane, uniform_translations};
use crate::ohtst::{
    AnalyticSurfaceDynamics, EndState, TransmissionCoefficient, TransmissionConfig,
    transmission_coefficient,
};

/// Planes taken from the frames of a path.
///
/// Implemented for [`ArcPath`], which lives in rgsaddle.
pub trait FramePath {
    /// The frames of the path, reactant first.
    ///
    /// rgsaddle keeps the frames inside its spline, so they are read back at the knots.
    /// A knot whose tangent vanished is an error.
    fn frames(&self) -> Result<Vec<PathFrame>, SaddleError>;

    /// The planes of [`pafi_frames`].
    ///
    /// The normal is the unit tangent of the parabola through the frame and its two neighbours, in the arc length of the chords, and the curvature is the same derivative of the normals.
    /// The end frames take the parabola through themselves and the next two.
    /// Both are of second order in the spacing, where a chord tilts the plane by half the angle the path turns over it, and a reversed band gives the same planes.
    /// Every atom carries the tangent: keeping only the atoms that hold some fraction of the summed squared steps replaces this plane by the one [`FramePath::truncated_planes`] builds, and the barrier of that plane depends on the fraction.
    /// [`ArcPath::geometry`] stays the spline through the same frames.
    fn frame_planes(&self) -> Result<FramePlanes, SaddleError> {
        self.planes_on(1.0)
    }

    /// Planes whose normals are zero off the fewest atoms, largest first, that carry `share` of the summed squared steps.
    ///
    /// This is not the plane of [`pafi_frames`].
    /// The constraint `(x - X) · ν = 0` with `ν` the renormalized masked tangent is a different foliation from `(x - X) · τ = 0`.
    /// On a harmonic transverse well the two barriers differ by [`harmonic_mask_shift`].
    /// `share` lies in `(0, 1]`; 1 is [`FramePath::frame_planes`].
    fn truncated_planes(&self, share: f64) -> Result<FramePlanes, SaddleError> {
        self.planes_on(share)
    }

    /// Planes on the fewest atoms that carry `share` of the summed squared steps.
    fn planes_on(&self, share: f64) -> Result<FramePlanes, SaddleError> {
        let frames = self.frames()?;
        let count = frames.len();
        if !(share > 0.0 && share <= 1.0) {
            return Err(SaddleError::Invalid(
                "PAFI active share must lie in (0, 1]".into(),
            ));
        }
        let n = frames[0].positions.len();
        let width = atom_width(n);
        let steps: Vec<Array1<f64>> = frames
            .windows(2)
            .map(|pair| &pair[1].positions - &pair[0].positions)
            .collect();
        let active = active_atoms(&steps, width, share);
        let mut mask = Array1::<f64>::zeros(n);
        for atom in &active {
            for c in 0..width {
                mask[atom * width + c] = 1.0;
            }
        }
        let local: Vec<Array1<f64>> = steps.iter().map(|step| step * &mask).collect();
        let lengths: Vec<f64> = local.iter().map(norm).collect();
        if !lengths
            .iter()
            .all(|length| length.is_finite() && *length > 0.0)
        {
            return Err(SaddleError::Invalid(
                "a PAFI frame step moves none of the constrained atoms".into(),
            ));
        }
        let mut arcs = Vec::with_capacity(count);
        arcs.push(0.0);
        for length in &lengths {
            arcs.push(arcs[arcs.len() - 1] + length);
        }
        let normals = arc_derivative(&local, &lengths)
            .into_iter()
            .map(|tangent| {
                let length = norm(&tangent);
                if length.is_finite() && length > 0.0 {
                    Ok(tangent / length)
                } else {
                    Err(SaddleError::Invalid(
                        "the path turns back on itself at a PAFI frame".into(),
                    ))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let turns: Vec<Array1<f64>> = normals.windows(2).map(|pair| &pair[1] - &pair[0]).collect();
        let curvatures = arc_derivative(&turns, &lengths);
        Ok(FramePlanes {
            normals,
            curvatures,
            arcs,
            active,
        })
    }
}

impl FramePath for ArcPath {
    fn frames(&self) -> Result<Vec<PathFrame>, SaddleError> {
        self.arcs()
            .into_iter()
            .map(|arc| {
                let geometry = self.geometry(arc)?;
                Ok(PathFrame {
                    positions: geometry.positions,
                    arc,
                })
            })
            .collect()
    }
}

/// The planes [`pafi_frames`] samples, one through every frame.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FramePlanes {
    /// Unit normal at each frame, zero off [`Self::active`].
    pub normals: Vec<Array1<f64>>,
    /// `dn/ds` at each frame, zero off [`Self::active`].
    pub curvatures: Vec<Array1<f64>>,
    /// Arc length of each frame from the first along the coordinates of [`Self::active`].
    pub arcs: Vec<f64>,
    /// Atoms the normals act on, ascending.
    /// An atom is a coordinate triple, or one coordinate when the length is not a multiple of three.
    pub active: Vec<usize>,
}

/// Flat-hyperplane derivative at one configuration.
///
/// `dF/dr = (∇E · ν) (τ · ν - (x - X) · dν/dr)` on the Euclidean surface measure of `(x - X) · ν = 0`.
/// `normal` is the unit constraint normal `ν`, `normal_rate` is `dν/dr`, `path_tangent` is `τ = dX/dr`, and `displacement` is `x - X`.
/// When `ν` is the unit path tangent and `r` its arc length, `τ · ν = 1` and this is `(∇E · ν) (1 - ψ)`.
pub fn flat_hyperplane_gradient(
    gradient: ArrayView1<f64>,
    displacement: ArrayView1<f64>,
    normal: ArrayView1<f64>,
    normal_rate: ArrayView1<f64>,
    path_tangent: ArrayView1<f64>,
) -> Result<f64, SaddleError> {
    let n = gradient.len();
    if displacement.len() != n
        || normal.len() != n
        || normal_rate.len() != n
        || path_tangent.len() != n
    {
        return Err(SaddleError::Shape(
            "PAFI flat gradient needs one length for every vector".into(),
        ));
    }
    if !gradient
        .iter()
        .chain(displacement.iter())
        .chain(normal.iter())
        .chain(normal_rate.iter())
        .chain(path_tangent.iter())
        .all(|v| v.is_finite())
    {
        return Err(SaddleError::NonFinite("PAFI flat gradient"));
    }
    let factor = path_tangent.dot(&normal) - displacement.dot(&normal_rate);
    Ok(gradient.dot(&normal) * factor)
}

/// Map a masked-plane barrier onto the barrier of another normal.
///
/// On a path whose transverse motion is harmonic, and whose planes pass through the same stationary points, the flat-hyperplane barrier with unit normal `n` and the one with unit normal `n*` differ by the entropy of the two curvatures.
/// With `c(n) = nᵀ H⁻¹ n` the compliance, `det(H restricted to n⊥) = det(H) c(n)` for invertible `H`, so the Gaussian integrals give
///
/// `ΔF(n*) = ΔF(n) + (kT/2) ln[ (c_s(n*)/c_s(n)) (c_m(n)/c_m(n*)) ]`.
///
/// `reactant_*` is `c` on the reactant plane and `dividing_*` is `c` on the dividing plane.
/// A negative curvature, as at a saddle, is carried by a negative compliance; the ratio of the two dividing compliances has to be positive, and likewise the reactant pair.
/// The shift does not include a slide of the plane's minimum off the path point: that energy is `E(path) - E(minimum)` and is added by the caller.
pub fn harmonic_mask_shift(
    barrier: f64,
    reactant_full: f64,
    reactant_mask: f64,
    dividing_full: f64,
    dividing_mask: f64,
    thermal: f64,
) -> Result<f64, SaddleError> {
    let values = [
        barrier,
        reactant_full,
        reactant_mask,
        dividing_full,
        dividing_mask,
        thermal,
    ];
    if !values.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("PAFI mask shift"));
    }
    if thermal <= 0.0 {
        return Err(SaddleError::Invalid(
            "PAFI mask shift needs a positive kT".into(),
        ));
    }
    let ratio = (dividing_full / dividing_mask) * (reactant_mask / reactant_full);
    if !(ratio.is_finite() && ratio > 0.0) {
        return Err(SaddleError::Invalid(
            "PAFI mask compliances need a positive ratio at each end".into(),
        ));
    }
    Ok(barrier + 0.5 * thermal * rgsafemath_core::ln_certified(ratio))
}

/// Shoot the maximum-free-energy plane of a sampled PAFI profile.
///
/// The starts are the constrained-equilibrium configurations retained by [`pafi_profile`] on the profile's dividing plane.
/// `dividing_plane` is that plane, as [`pafi_plane`] builds it from the path.
/// Shooting is unconstrained in both time directions and is delegated to [`transmission_coefficient`].
/// The PAFI plane normal points toward increasing path arc, the product side of a reactant-first band.
pub fn pafi_transmission<S: PointSurface>(
    surface: &S,
    profile: &FreeEnergyProfile,
    planes: &[HyperplaneAverage],
    dividing_plane: &Hyperplane,
    config: &TransmissionConfig,
) -> Result<TransmissionCoefficient, SaddleError> {
    if planes.len() != profile.free_energy.len() || profile.dividing >= planes.len() {
        return Err(SaddleError::Shape(
            "PAFI transmission needs one sampled plane per profile value".into(),
        ));
    }
    check_dividing_plane(profile.dividing, planes.len(), config)?;
    let dividing = &planes[profile.dividing];
    if dividing.retained.is_empty() {
        return Err(SaddleError::Invalid(
            "PAFI transmission needs retained constrained samples; raise PafiConfig::retain".into(),
        ));
    }
    let mut dynamics = AnalyticSurfaceDynamics::new(surface);
    transmission_coefficient(&mut dynamics, dividing_plane, &dividing.retained, config)
}

/// [`pafi_transmission`] of a profile from [`pafi_frames`], on the plane [`FrameAverage::plane`] of its dividing frame.
pub fn pafi_frame_transmission<S: PointSurface>(
    surface: &S,
    profile: &FreeEnergyProfile,
    planes: &[FrameAverage],
    config: &TransmissionConfig,
) -> Result<TransmissionCoefficient, SaddleError> {
    if planes.len() != profile.free_energy.len() || profile.dividing >= planes.len() {
        return Err(SaddleError::Shape(
            "PAFI transmission needs one sampled plane per profile value".into(),
        ));
    }
    let averages: Vec<HyperplaneAverage> =
        planes.iter().map(|plane| plane.average.clone()).collect();
    pafi_transmission(
        surface,
        profile,
        &averages,
        &planes[profile.dividing].plane,
        config,
    )
}

/// One frame plane's result from [`pafi_frames`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FrameAverage {
    /// The mean free-energy gradient and its statistics.
    pub average: HyperplaneAverage,
    /// The constrained plane, with its normal toward increasing path arc.
    pub plane: Hyperplane,
    /// Energy at the origin of the frame plane.
    pub energy: f64,
    /// `∇E · n` at the origin of the frame plane.
    pub zero: f64,
    /// Largest displacement of one atom from the origin over the recorded samples of the chain.
    pub widest: f64,
    /// Windows dropped by the windowed jump test.
    pub jumps: usize,
}

/// Refuse a dividing plane at either end of a band of `planes` planes when the ends of a shot are assigned by side of the plane.
///
/// Side assignment has no reactant behind the first plane and no product ahead of the last, so the shots there would not measure a crossing.
pub(crate) fn check_dividing_plane(
    dividing: usize,
    planes: usize,
    config: &TransmissionConfig,
) -> Result<(), SaddleError> {
    if (dividing == 0 || dividing + 1 == planes) && matches!(&config.end_state, EndState::Side) {
        return Err(SaddleError::Invalid(
            "an endpoint PAFI dividing plane needs basin end-state assignment".into(),
        ));
    }
    Ok(())
}

/// Sample one plane with the windowed chain.
pub(super) fn average_windowed<S: PointSurface>(
    surface: &S,
    geometry: &PathGeometry,
    config: &PafiConfig,
) -> Result<HyperplaneAverage, SaddleError> {
    let directions = plane_directions(surface, geometry.positions.view(), config)?;
    let plane = Plane::new(geometry, directions.view())?;
    let mut chain = Chain::new(&plane, config.seed, config);
    chain.run(surface, &plane, config, config.thermalize, config.samples)?;
    if chain.values.is_empty() {
        return Err(SaddleError::Stalled(
            "PAFI plane left the basin of the path in every window".into(),
        ));
    }
    chain.average(config, &plane).map(|frame| {
        let mut average = frame.average;
        average.rejected = frame.jumps;
        average
    })
}

/// One hyperplane on every frame of `path`, each sampled from its own minimum, integrated against the zero-temperature energy of those minima.
///
/// The planes are [`FramePath::frame_planes`]: the full tangent, not a truncation of it.
/// Each frame is relaxed in its plane to [`PafiConfig::relax_tol`], giving `x*_k` and `E*_k`; its chain starts there and `ψ` is measured from there.
/// With `g = (∇E · ν) (τ · ν - (x - X) · dν/ds)`,
///
/// `F_k = E*_k - E*_0 + Σ trapezoid(⟨g⟩ - g(x*))`
///
/// over the arc length of the path.
/// At zero temperature the sum vanishes and the barrier is the energy of the in-plane minima whatever the spacing of the frames, so the trapezoid acts only on the thermal part.
/// The dividing surface is the maximum of `F`, and passes go on as in [`pafi_profile`].
/// Each plane's [`HyperplaneAverage::evaluations`] includes its relaxation.
/// [`pafi_profile`] keeps the spline hyperplanes.
pub fn pafi_frames<S: PointSurface + Sync>(
    surface: &S,
    path: &ArcPath,
    config: &PafiConfig,
) -> Result<(FreeEnergyProfile, Vec<FrameAverage>), SaddleError> {
    let planes = path.frame_planes()?;
    sample_frame_planes(surface, path, &planes, config)
}

/// [`pafi_frames`] on the truncated planes of [`FramePath::truncated_planes`].
///
/// The barrier is the free energy of that truncated foliation.
/// It depends on `share`.
/// [`harmonic_mask_shift`] maps it onto the full-tangent barrier when the transverse motion is harmonic and both planes pass through the same points; a minimum that has slid off the path point adds `E(path) - E(minimum)` at the dividing frame and subtracts it at the reactant.
pub fn pafi_truncated<S: PointSurface + Sync>(
    surface: &S,
    path: &ArcPath,
    share: f64,
    config: &PafiConfig,
) -> Result<(FreeEnergyProfile, Vec<FrameAverage>), SaddleError> {
    let planes = path.truncated_planes(share)?;
    sample_frame_planes(surface, path, &planes, config)
}

fn sample_frame_planes<S: PointSurface + Sync>(
    surface: &S,
    path: &ArcPath,
    planes: &FramePlanes,
    config: &PafiConfig,
) -> Result<(FreeEnergyProfile, Vec<FrameAverage>), SaddleError> {
    config.check()?;
    let frames = path.frames()?;
    let n = frames[0].positions.len();
    let relaxed = try_map(frames.len(), |index| {
        let frame = &frames[index];
        let normal = &planes.normals[index];
        let geometry = PathGeometry {
            positions: frame.positions.clone(),
            tangent: normal.clone(),
            curvature: Array1::zeros(n),
            jerk: Array1::zeros(n),
            arc: 0.0,
        };
        let directions = plane_directions(surface, frame.positions.view(), config)?;
        let plane = Plane::new(&geometry, directions.view())?;
        match relax_in_plane(surface, &plane, frame.positions.clone(), config.relax_tol)? {
            (minimum, evaluations, true) => Ok((minimum, evaluations)),
            _ => Err(SaddleError::Stalled(format!(
                "PAFI in-plane relaxation did not reach {:e} in {RELAX_STEPS} steps",
                config.relax_tol
            ))),
        }
    })?;
    let geometries: Vec<PathGeometry> = relaxed
        .iter()
        .zip(planes.normals.iter().zip(&planes.curvatures))
        .zip(&planes.arcs)
        .map(
            |(((positions, _), (normal, curvature)), arc)| PathGeometry {
                positions: positions.clone(),
                tangent: normal.clone(),
                curvature: curvature.clone(),
                jerk: Array1::zeros(n),
                arc: *arc,
            },
        )
        .collect();
    let (profile, mut averages) = sample_rounds(surface, &geometries, config, |averages| {
        control_variate(&planes.arcs, averages)
    })?;
    for (average, (_, steps)) in averages.iter_mut().zip(&relaxed) {
        average.average.evaluations += steps;
    }
    Ok((profile, averages))
}

fn sample_rounds<S, F>(
    surface: &S,
    geometries: &[PathGeometry],
    config: &PafiConfig,
    integrate: F,
) -> Result<(FreeEnergyProfile, Vec<FrameAverage>), SaddleError>
where
    S: PointSurface + Sync,
    F: Fn(&[FrameAverage]) -> Result<FreeEnergyProfile, SaddleError>,
{
    let planes = geometries
        .iter()
        .map(|geometry| {
            let directions = plane_directions(surface, geometry.positions.view(), config)?;
            Plane::new(geometry, directions.view())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut chains: Vec<Chain> = planes
        .iter()
        .enumerate()
        .map(|(index, plane)| {
            let seed = config.seed.wrapping_add(index as u64).wrapping_add(1);
            Chain::new(plane, seed, config)
        })
        .collect();
    run_chains(
        &mut chains,
        &planes,
        surface,
        config,
        config.thermalize,
        |_, _| config.samples,
    )?;
    if let Some(index) = chains.iter().position(|chain| chain.values.is_empty()) {
        return Err(SaddleError::Stalled(format!(
            "PAFI plane {index} left the basin of the path in every window"
        )));
    }
    let mut averages: Vec<FrameAverage> = chains
        .iter()
        .zip(&planes)
        .map(|(chain, plane)| chain.average(config, plane))
        .collect::<Result<Vec<_>, _>>()?;
    let mut profile = integrate(&averages)?;
    let mut round = 1usize;
    while let Some(target) = config.target_error {
        if profile.barrier_error <= target
            || round >= config.max_rounds.max(1)
            || profile.barrier_error <= 0.0
        {
            break;
        }
        let short = (profile.barrier_error / target).powi(2) - 1.0;
        let prefix = profile.dividing + 1;
        let cap = config.samples.saturating_mul(8);
        run_chains(
            &mut chains[..prefix],
            &planes[..prefix],
            surface,
            config,
            0,
            |chain, _| {
                let more = ((chain.values.len() as f64) * short).ceil();
                let more = if more.is_finite() && more < cap as f64 {
                    more as usize
                } else {
                    cap
                };
                more.clamp(config.samples, cap)
            },
        )?;
        averages = chains
            .iter()
            .zip(&planes)
            .map(|(chain, plane)| chain.average(config, plane))
            .collect::<Result<Vec<_>, _>>()?;
        profile = integrate(&averages)?;
        round += 1;
    }
    profile.samples = averages.iter().map(|plane| plane.average.samples).sum();
    Ok((profile, averages))
}

/// Run every chain, each on its own thread of the pool.
fn run_chains<S: PointSurface + Sync>(
    chains: &mut [Chain],
    planes: &[Plane<'_>],
    surface: &S,
    config: &PafiConfig,
    thermalize: usize,
    samples: impl Fn(&Chain, usize) -> usize + Sync,
) -> Result<(), SaddleError> {
    use rayon::prelude::*;
    let results: Vec<Result<(), SaddleError>> = chains
        .par_iter_mut()
        .zip(planes.par_iter())
        .enumerate()
        .map(|(index, (chain, plane))| {
            let count = samples(chain, index);
            chain.run(surface, plane, config, thermalize, count)
        })
        .collect();
    results.into_iter().collect()
}

fn control_variate(
    arcs: &[f64],
    planes: &[FrameAverage],
) -> Result<FreeEnergyProfile, SaddleError> {
    let excess: Vec<f64> = planes
        .iter()
        .map(|plane| plane.average.gradient - plane.zero)
        .collect();
    let errors: Vec<f64> = planes.iter().map(|plane| plane.average.error).collect();
    let mut profile = integrate_profile(arcs, &excess, &errors)?;
    let base = planes[0].energy;
    for (free, plane) in profile.free_energy.iter_mut().zip(planes) {
        *free += plane.energy - base;
    }
    profile.dividing = dividing_index(&profile.free_energy);
    profile.barrier = profile.free_energy[profile.dividing];
    profile.barrier_error = profile.free_energy_error[profile.dividing];
    profile.gradient = planes.iter().map(|plane| plane.average.gradient).collect();
    Ok(profile)
}

/// The plane `(x - X) · ν = 0` and the vectors the estimator dots with.
struct Plane<'a> {
    geometry: &'a PathGeometry,
    /// Constraint.
    /// Its normal is `ν`, rigid directions removed.
    constraint: RigidPlane,
    /// `ν (τ · ν)`, so `∇E · tangent` is `(∇E · ν)(τ · ν)`.
    tangent: Array1<f64>,
    /// `(dν/ds) / (τ · ν)`, so `(1 - (x - X) · curvature)` supplies the rest of `τ · ν - (x - X) · dν/ds`.
    curvature: Array1<f64>,
}

impl<'a> Plane<'a> {
    fn new(geometry: &'a PathGeometry, directions: ArrayView2<f64>) -> Result<Self, SaddleError> {
        let n = geometry.positions.len();
        if geometry.tangent.len() != n || geometry.curvature.len() != n {
            return Err(SaddleError::Shape(
                "PAFI tangent and curvature must match the position".into(),
            ));
        }
        if !geometry
            .positions
            .iter()
            .chain(geometry.tangent.iter())
            .chain(geometry.curvature.iter())
            .all(|v| v.is_finite())
        {
            return Err(SaddleError::NonFinite("PAFI path geometry"));
        }
        // ν = Pτ / |Pτ|, P dropping the rigid directions (none, when there
        // are none). The estimator wants (∇E · ν) (τ · ν - (x - X) · dν/ds),
        // so the stored τ and dτ/ds, in whatever parameter the path has,
        // enter only through ν, τ · ν and dν/ds.
        let (normal, rate) = HyperplaneConstraint::orthogonal_rate(
            geometry.tangent.view(),
            geometry.curvature.view(),
            directions,
        )?;
        let alpha = geometry.tangent.dot(&normal);
        if !(alpha.is_finite() && alpha != 0.0) {
            return Err(SaddleError::Invalid(
                "PAFI tangent is orthogonal to its rigid-mode-free normal".into(),
            ));
        }
        let (tangent, curvature) = (&normal * alpha, &rate / alpha);
        let constraint =
            RigidPlane::through(geometry.positions.clone(), tangent.view(), directions)?;
        Ok(Self {
            geometry,
            constraint,
            tangent,
            curvature,
        })
    }

    fn project(&self, vector: &mut Array1<f64>) {
        self.constraint.project(vector);
    }

    fn restore(&self, x: &mut Array1<f64>) {
        self.constraint.restore(x);
    }

    fn noise(&self, rng: &mut Rng) -> Array1<f64> {
        let mut noise = Array1::from_shape_fn(self.tangent.len(), |_| rng.normal());
        self.project(&mut noise);
        noise
    }
}

fn plane_directions<S: PointSurface>(
    surface: &S,
    positions: ArrayView1<f64>,
    config: &PafiConfig,
) -> Result<Array2<f64>, SaddleError> {
    if !config.fix_com {
        return Ok(Array2::zeros((0, positions.len())));
    }
    let layout = surface_layout(surface, positions);
    let modes = surface.excluded_modes(positions)?;
    let atoms = checked_com_atoms(config, positions.len(), layout)?;
    if modes.nrows() > 0 {
        if modes.ncols() != positions.len() {
            return Err(SaddleError::Shape(
                "PAFI rigid modes must match the path".into(),
            ));
        }
        return Ok(modes);
    }
    if let Some(atoms) = atoms {
        return Ok(uniform_translations(atoms.get()));
    }
    Ok(Array2::zeros((0, positions.len())))
}

/// Windows a pass may run for each one it asks for, the dropped included.
const WINDOW_TRIES: usize = 4;

/// Times a chain that keeps no window halves [`PafiConfig::window`].
const WINDOW_HALVINGS: u32 = 4;

/// One overdamped chain on one plane, kept between passes.
struct Chain {
    x: Array1<f64>,
    previous: Option<Array1<f64>>,
    rng: Rng,
    values: Vec<f64>,
    psis: Vec<f64>,
    retained: Vec<Array1<f64>>,
    evaluations: usize,
    widest: f64,
    origin: (f64, f64),
    minimum: Option<Array1<f64>>,
    kept: Option<Array1<f64>>,
    jumps: usize,
    /// Steps between two jump tests.
    window: usize,
}

impl Chain {
    fn new(plane: &Plane, seed: u64, config: &PafiConfig) -> Self {
        let mut rng = Rng::new(seed);
        let previous = (config.integrator == PafiIntegrator::LeimkuhlerMatthews)
            .then(|| plane.noise(&mut rng));
        Self {
            x: plane.geometry.positions.clone(),
            previous,
            rng,
            values: Vec::new(),
            psis: Vec::new(),
            retained: Vec::new(),
            evaluations: 0,
            widest: 0.0,
            origin: (f64::NAN, f64::NAN),
            minimum: None,
            kept: None,
            jumps: 0,
            window: config.window,
        }
    }

    /// `thermalize` steps, then `samples` more recorded `config.stride` apart in windows of `config.window`, each put to [`PafiConfig::max_jump`].
    /// A dropped window is run again, from where the last kept window ended with fresh noise, or from the origin, thermalized again, when no window has been kept; the pass gives up after [`WINDOW_TRIES`] times the windows it asked for.
    /// A chain that has kept no window when its pass gives up leaves the basin of the path faster than one window.
    /// It halves its window and runs the pass again from the origin, thermalizing in windows as well, and goes on halving, the pass discarded and the chain thermalized again from the origin, while a pass drops more windows than it keeps, up to [`WINDOW_HALVINGS`] times: a long window that ends in the basin may still have spent time outside.
    /// A `window` of 0 records one pass and does not test jumps.
    fn run<S: PointSurface>(
        &mut self,
        surface: &S,
        plane: &Plane,
        config: &PafiConfig,
        thermalize: usize,
        samples: usize,
    ) -> Result<(), SaddleError> {
        if config.window == 0 && self.window == 0 {
            self.window = samples.max(1);
        }
        let goal = self.values.len() + samples;
        let shortest = (config.window >> WINDOW_HALVINGS).max(1);
        let mut thermalize = thermalize;
        loop {
            let mark = (
                self.values.len(),
                self.retained.len(),
                self.widest,
                self.jumps,
            );
            let kept = self.pass(surface, plane, config, thermalize, goal)?;
            if config.window == 0 || config.max_jump.is_none() || self.window <= shortest {
                return Ok(());
            }
            if self.window == config.window {
                if !self.values.is_empty() {
                    return Ok(());
                }
            } else if kept > self.jumps - mark.3 {
                return Ok(());
            } else {
                self.values.truncate(mark.0);
                self.psis.truncate(mark.0);
                self.retained.truncate(mark.1);
                self.widest = mark.2;
                self.kept = None;
                self.x.assign(&plane.geometry.positions);
                if let Some(previous) = self.previous.as_mut() {
                    *previous = plane.noise(&mut self.rng);
                }
                thermalize = config.thermalize;
            }
            self.window = self.window.div_ceil(2).max(shortest);
        }
    }

    /// One pass of [`Self::run`] in windows of the current length, giving the windows it kept.
    fn pass<S: PointSurface>(
        &mut self,
        surface: &S,
        plane: &Plane,
        config: &PafiConfig,
        thermalize: usize,
        goal: usize,
    ) -> Result<usize, SaddleError> {
        let window = self.window;
        let windowed = config.window > 0 && window < config.window;
        let mut warm = thermalize;
        let mut kept = 0;
        let mut tries = WINDOW_TRIES * (goal - self.values.len()).div_ceil(window);
        if windowed {
            tries += WINDOW_TRIES * thermalize.div_ceil(window);
        }
        while self.values.len() < goal && tries > 0 {
            tries -= 1;
            let (heat, take) = if windowed && warm > 0 {
                (warm.min(window), 0)
            } else {
                (warm, (goal - self.values.len()).min(window))
            };
            let mark = (self.values.len(), self.retained.len(), self.widest);
            self.advance(surface, plane, config, heat, take)?;
            warm -= heat;
            let Some(limit) = config.max_jump.filter(|_| config.window > 0) else {
                continue;
            };
            if !self.jumped(surface, plane, config, limit)? {
                self.kept = Some(self.x.clone());
                kept += 1;
                continue;
            }
            self.values.truncate(mark.0);
            self.psis.truncate(mark.0);
            self.retained.truncate(mark.1);
            self.widest = mark.2;
            self.jumps += 1;
            match &self.kept {
                Some(checkpoint) => {
                    self.x.assign(checkpoint);
                    warm += heat;
                }
                None => {
                    self.x.assign(&plane.geometry.positions);
                    warm = config.thermalize;
                }
            }
            if let Some(previous) = self.previous.as_mut() {
                *previous = plane.noise(&mut self.rng);
            }
        }
        Ok(kept)
    }

    fn jumped<S: PointSurface>(
        &mut self,
        surface: &S,
        plane: &Plane,
        config: &PafiConfig,
        limit: f64,
    ) -> Result<bool, SaddleError> {
        let minimum = match self.minimum.take() {
            Some(minimum) => minimum,
            None => {
                let (minimum, evaluations, _) = relax_in_plane(
                    surface,
                    plane,
                    plane.geometry.positions.clone(),
                    config.jump_tol,
                )?;
                self.evaluations += evaluations;
                minimum
            }
        };
        let (quenched, evaluations, settled) =
            relax_in_plane(surface, plane, self.x.clone(), config.jump_tol)?;
        self.evaluations += evaluations;
        let jumped = !settled || largest_atom(&(&quenched - &minimum)) > limit;
        self.minimum = Some(minimum);
        Ok(jumped)
    }

    fn advance<S: PointSurface>(
        &mut self,
        surface: &S,
        plane: &Plane,
        config: &PafiConfig,
        thermalize: usize,
        samples: usize,
    ) -> Result<(), SaddleError> {
        let geometry = plane.geometry;
        let n = self.x.len();
        let h = config.mobility * config.time_step;
        let retain_gap = config.samples.div_ceil(config.retain.max(1)).max(1);
        for step in 0..thermalize + config.stride * samples {
            let (energy, gradient) = surface.eval(self.x.view())?;
            if gradient.len() != n || !gradient.iter().all(|v| v.is_finite()) {
                return Err(SaddleError::Shape(
                    "PAFI gradient must match the path".into(),
                ));
            }
            if self.evaluations == 0 {
                self.origin = (energy, gradient.dot(&plane.tangent));
            }
            self.evaluations += 1;
            if step >= thermalize && (step - thermalize).is_multiple_of(config.stride) {
                let (value, psi) = chord_projected_gradient(
                    &gradient,
                    &self.x,
                    &geometry.positions,
                    &plane.tangent,
                    &plane.curvature,
                );
                if !value.is_finite() || !psi.is_finite() {
                    return Err(SaddleError::NonFinite("PAFI projected gradient"));
                }
                let recorded = self.values.len();
                self.values.push(value);
                self.psis.push(psi);
                self.widest = self
                    .widest
                    .max(largest_atom(&(&self.x - &geometry.positions)));
                if config.retain > 0
                    && recorded.is_multiple_of(retain_gap)
                    && self.retained.len() < config.retain
                {
                    self.retained.push(self.x.clone());
                }
            }
            let saved = config.region.is_some().then(|| self.x.clone());
            let mut drift = gradient;
            plane.project(&mut drift);
            let fresh = plane.noise(&mut self.rng);
            self.x.scaled_add(-h, &drift);
            match self.previous.as_mut() {
                Some(previous) => {
                    let scale = (0.5 * h * config.thermal).sqrt();
                    self.x.scaled_add(scale, previous);
                    self.x.scaled_add(scale, &fresh);
                    *previous = fresh;
                }
                None => self.x.scaled_add((2.0 * h * config.thermal).sqrt(), &fresh),
            }
            plane.restore(&mut self.x);
            if let (Some(region), Some(snapshot)) = (&config.region, saved.as_ref()) {
                hold_region(plane, region.as_ref(), &mut self.x, snapshot)?;
            }
        }
        Ok(())
    }

    fn average(&self, config: &PafiConfig, plane: &Plane) -> Result<FrameAverage, SaddleError> {
        let equilibration = equilibrate(
            &self.values,
            config.thermalize,
            config.stride,
            config.blocks,
        )?;
        let kept_values = &self.values[equilibration.discard..];
        let kept_psis = &self.psis[equilibration.discard..];
        let (gradient, error, tau, n_eff) = windowed_block_mean(kept_values, config.blocks);
        let psi = kept_psis.iter().sum::<f64>() / kept_psis.len() as f64;
        Ok(FrameAverage {
            average: HyperplaneAverage {
                gradient,
                error,
                psi,
                samples: self.values.len(),
                tau,
                n_eff,
                evaluations: self.evaluations,
                retained: self.retained.clone(),
                equilibration,
                rejected: 0,
                unconverged_quenches: 0,
            },
            plane: plane.constraint.plane().clone(),
            energy: self.origin.0,
            zero: self.origin.1,
            widest: self.widest,
            jumps: self.jumps,
        })
    }
}

fn hold_region(
    plane: &Plane,
    region: &dyn Region,
    x: &mut Array1<f64>,
    saved: &Array1<f64>,
) -> Result<(), SaddleError> {
    let Some(violation) = region.violation(x.view())? else {
        return Ok(());
    };
    if let Some(penetration) = violation.penetration {
        let mut normal = violation.normal;
        plane.project(&mut normal);
        let scale = normal.dot(&normal).sqrt();
        if !(scale.is_finite() && scale > 0.0) {
            return Err(SaddleError::Invalid(
                "region boundary has no PAFI in-plane normal".into(),
            ));
        }
        normal /= scale;
        x.scaled_add(-2.0 * penetration / scale, &normal);
        plane.restore(x);
        if !region.contains(x.view())? {
            x.assign(saved);
        }
    } else {
        x.assign(saved);
    }
    Ok(())
}

const RELAX_STEPS: usize = 10_000;

fn relax_in_plane<S: PointSurface>(
    surface: &S,
    plane: &Plane,
    mut x: Array1<f64>,
    tol: f64,
) -> Result<(Array1<f64>, usize, bool), SaddleError> {
    const MAX_MOVE: f64 = 0.1;
    let mut velocity = Array1::<f64>::zeros(x.len());
    let (mut dt, mut alpha, mut positive) = (0.05, 0.1, 0usize);
    for step in 0..RELAX_STEPS {
        let (_, gradient) = surface.eval(x.view())?;
        if gradient.len() != x.len() || !gradient.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::Shape(
                "PAFI gradient must match the path".into(),
            ));
        }
        let mut force = -gradient;
        plane.project(&mut force);
        if largest_atom(&force) <= tol {
            return Ok((x, step + 1, true));
        }
        if force.dot(&velocity) > 0.0 {
            let mix = alpha * norm(&velocity) / norm(&force);
            velocity *= 1.0 - alpha;
            velocity.scaled_add(mix, &force);
            if positive > 5 {
                dt = (dt * 1.1_f64).min(0.5);
                alpha *= 0.99;
            }
            positive += 1;
        } else {
            velocity.fill(0.0);
            dt *= 0.5;
            alpha = 0.1;
            positive = 0;
        }
        velocity.scaled_add(dt, &force);
        plane.project(&mut velocity);
        let mut move_by = &velocity * dt;
        let widest = largest_atom(&move_by);
        if widest > MAX_MOVE {
            move_by *= MAX_MOVE / widest;
        }
        x += &move_by;
        plane.restore(&mut x);
    }
    Ok((x, RELAX_STEPS, false))
}

fn chord_projected_gradient(
    gradient: &Array1<f64>,
    x: &Array1<f64>,
    origin: &Array1<f64>,
    tangent: &Array1<f64>,
    curvature: &Array1<f64>,
) -> (f64, f64) {
    let psi = (x - origin).dot(curvature);
    let parallel = gradient.dot(tangent);
    (parallel * (1.0 - psi), psi)
}

fn atom_width(len: usize) -> usize {
    if len.is_multiple_of(3) { 3 } else { 1 }
}

fn active_atoms(steps: &[Array1<f64>], width: usize, share: f64) -> Vec<usize> {
    let atoms = steps.first().map_or(0, |step| step.len() / width);
    if share >= 1.0 {
        return (0..atoms).collect();
    }
    let mut weight = vec![0.0; atoms];
    for step in steps {
        for (atom, slot) in weight.iter_mut().enumerate() {
            *slot += (0..width)
                .map(|c| step[atom * width + c].powi(2))
                .sum::<f64>();
        }
    }
    let total: f64 = weight.iter().sum();
    let mut order: Vec<usize> = (0..atoms).collect();
    order.sort_by(|a, b| weight[*b].total_cmp(&weight[*a]));
    let mut carried = 0.0;
    let mut active = Vec::new();
    for atom in order {
        if carried >= share * total {
            break;
        }
        carried += weight[atom];
        active.push(atom);
    }
    active.sort_unstable();
    active
}

fn largest_atom(vector: &Array1<f64>) -> f64 {
    let width = atom_width(vector.len());
    vector
        .exact_chunks(width)
        .into_iter()
        .map(|atom| atom.dot(&atom).sqrt())
        .fold(0.0, f64::max)
}

fn norm(vector: &Array1<f64>) -> f64 {
    vector.dot(vector).sqrt()
}

fn arc_derivative(differences: &[Array1<f64>], steps: &[f64]) -> Vec<Array1<f64>> {
    let last = differences.len();
    if last == 1 {
        return vec![&differences[0] / steps[0]; 2];
    }
    let end = |near: &Array1<f64>, far: &Array1<f64>, h1: f64, h2: f64| {
        (near * (h2 * (2.0 * h1 + h2)) - far * (h1 * h1)) / (h1 * h2 * (h1 + h2))
    };
    let mut derivatives = Vec::with_capacity(last + 1);
    derivatives.push(end(&differences[0], &differences[1], steps[0], steps[1]));
    for k in 1..last {
        let (before, after) = (steps[k - 1], steps[k]);
        derivatives.push(
            (&differences[k] * (before * before) + &differences[k - 1] * (after * after))
                / (before * after * (before + after)),
        );
    }
    derivatives.push(end(
        &differences[last - 1],
        &differences[last - 2],
        steps[last - 1],
        steps[last - 2],
    ));
    derivatives
}

/// [`block_mean`] with `τ` from Sokal's window, and a standard error no smaller than `sqrt(2 τ var / n)`, which a few blocks that agree by chance would otherwise undercut.
fn windowed_block_mean(values: &[f64], blocks: usize) -> (f64, f64, f64, f64) {
    let tau = windowed_autocorr_time(values);
    let correlated = (2.0 * tau).ceil() as usize;
    let width = (values.len() / blocks).max(correlated).max(1);
    let n_blocks = (values.len() / width).max(2).min(values.len());
    let width = (values.len() / n_blocks).max(1);
    let means: Vec<f64> = (0..n_blocks)
        .map(|block| {
            let slice = &values[block * width..((block + 1) * width).min(values.len())];
            slice.iter().sum::<f64>() / slice.len() as f64
        })
        .collect();
    let mean = means.iter().sum::<f64>() / n_blocks as f64;
    let variance = if n_blocks < 2 {
        0.0
    } else {
        means
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>()
            / (n_blocks - 1) as f64
    };
    let count = values.len() as f64;
    let spread = values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / count;
    let error = (variance / n_blocks as f64)
        .sqrt()
        .max((2.0 * tau * spread / count).sqrt());
    let n_eff = count / (2.0 * tau).max(1.0);
    (mean, error, tau, n_eff)
}

/// Integrated autocorrelation time in samples, `1/2 + Σ ρ(t)` over the lags up to the first `M ≥ 5 τ(M)` (Sokal's window), and below a quarter of the series.
fn windowed_autocorr_time(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 4 {
        return 0.5;
    }
    let base = values[0];
    let shifted_mean = base + values.iter().map(|value| value - base).sum::<f64>() / n as f64;
    let shifted_variance = values
        .iter()
        .map(|value| (value - shifted_mean) * (value - shifted_mean))
        .sum::<f64>()
        / n as f64;
    if shifted_variance < 1e-30 {
        return 0.5;
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    let variance = values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / n as f64;
    if variance < 1e-30 {
        return 0.5;
    }
    let mut tau = 0.5;
    for lag in 1..n / 4 {
        let mut cov = 0.0;
        for i in 0..(n - lag) {
            cov += (values[i] - mean) * (values[i + lag] - mean);
        }
        cov /= (n - lag) as f64;
        tau += cov / variance;
        if lag as f64 >= 5.0 * tau {
            break;
        }
    }
    tau.max(0.5)
}

#[cfg(test)]
mod plane_tests {
    use ndarray::{Array1, Array2, array};

    use super::{PathGeometry, Plane, uniform_translations};

    /// The same curve with its parameter scaled: the tangent by `k`, the curvature by `k²`.
    fn geometry(scale: f64) -> PathGeometry {
        PathGeometry {
            positions: array![0.1, -0.2, 0.3, 0.7, 0.4, -0.5],
            tangent: array![1.0, 0.5, -0.2, 0.3, 0.8, 0.1] * scale,
            curvature: array![0.2, -0.1, 0.4, 0.6, 0.0, -0.3] * (scale * scale),
            jerk: Array1::zeros(6),
            arc: 0.0,
        }
    }

    #[test]
    fn the_plane_does_not_depend_on_the_parameter_of_the_path() {
        let none = Array2::zeros((0, 6));
        let rigid = uniform_translations(2);
        for directions in [none.view(), rigid.view()] {
            let base_geometry = geometry(1.0);
            let base = Plane::new(&base_geometry, directions).expect("plane");
            for scale in [0.2, 5.0] {
                let scaled_geometry = geometry(scale);
                let scaled = Plane::new(&scaled_geometry, directions).expect("plane");
                let drift = (scaled.constraint.normal().to_owned() - base.constraint.normal())
                    .mapv(f64::abs)
                    .sum();
                assert!(drift < 1.0e-12, "normal moved by {drift}");
                let curvature = (&scaled.curvature - &base.curvature).mapv(f64::abs).sum();
                assert!(curvature < 1.0e-12, "curvature moved by {curvature}");
                let tangent = (&scaled.tangent - &(&base.tangent * scale))
                    .mapv(f64::abs)
                    .sum();
                assert!(tangent < 1.0e-12, "tangent moved by {tangent}");
            }
        }
    }
}
