//! Generalized Langevin colored-noise thermostat.
//!
//! The propagator is the one in Ceriotti, Bussi, and Parrinello, J. Chem.
//! Theory Comput. 6, 1170 (2010), as implemented by i-PI's `ThermoGLE`: the
//! physical momentum is stacked with auxiliary momenta, `T = exp(-Δt A)`
//! advances the stack. The reference takes a Hermitian square root of
//! `C - T C Tᵀ`. This crate takes the triangular square root of that
//! matrix, with the canonical covariance `C = kT I`, equal to `sqrt(kT)`
//! times the triangular square root of `I - T Tᵀ`.
//!
//! [`ColoredNoise::SmartSampling`] is the 7×7 drift published for the most
//! efficient sampling over a 2 ps window. It is copied from the GLE4MD
//! parameter set reproduced in the atomistic cookbook
//! (<https://atomistic-cookbook.org/examples/thermostats/thermostats.html>)
//! and is not refitted here. The matrix is stored in atomic units. Engine
//! time is converted with [`atomic_units_per_engine_time`], from the CODATA
//! atomic unit of time and [`rgsaddle::strain_rate::angular_scale_rad_s`].
//!
//! White-noise Langevin remains [`ColoredNoise::White`]. A smart-sampling
//! step ignores `gamma`: the published matrix is the friction. The velocity
//! step is [`eindir_sample::gle::VelocityGle`]. Its noise factor is the
//! triangular square root of the integrated covariance.

use rand::rngs::StdRng;

use crate::engine::PairedNormal;
use crate::error::FluxError;

/// Dimension of the published smart-sampling drift, physical momentum plus auxiliaries.
pub const GLE_DIM: usize = 7;

/// CODATA 2022 atomic unit of time, `ℏ / E_h`, in seconds.
pub const ATOMIC_UNIT_OF_TIME_S: f64 = 2.4188843265857e-17;

/// How the velocity Ornstein–Uhlenbeck step is colored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColoredNoise {
    /// Scalar Langevin friction `gamma`.
    #[default]
    White,
    /// Published 2 ps smart-sampling GLE. See [`SMART_SAMPLING_A_AU`].
    SmartSampling,
}

/// Drift `A` in atomic units for [`ColoredNoise::SmartSampling`].
///
/// Row-major, copied from the cookbook's `mode="gle"` thermostat. The
/// generator's target was the most efficient sampling on a 2 ps window
/// (GLE4MD, <https://gle4md.org>).
pub const SMART_SAMPLING_A_AU: [[f64; GLE_DIM]; GLE_DIM] = [
    [
        8.191023526179e-4,
        8.328506066524e-3,
        1.657771834013e-3,
        9.736989925341e-4,
        2.841803794895e-4,
        -3.176846864198e-5,
        -2.967010478210e-4,
    ],
    [
        -8.389856546341e-4,
        2.405526974742e-2,
        -1.507872374848e-2,
        2.589784240185e-3,
        1.516783633362e-3,
        -5.958833418565e-4,
        4.198422349789e-4,
    ],
    [
        7.798710586406e-4,
        1.507872374848e-2,
        8.569039501219e-3,
        6.001000899602e-3,
        1.062029383877e-3,
        1.093939147968e-3,
        -2.661575532976e-3,
    ],
    [
        -9.676783161546e-4,
        -2.589784240185e-3,
        -6.001000899602e-3,
        2.680459336535e-5,
        -5.214694469742e-5,
        4.231304910751e-4,
        -2.104894919743e-5,
    ],
    [
        -2.841997149166e-4,
        -1.516783633362e-3,
        -1.062029383877e-3,
        5.214694469742e-5,
        1.433903506353e-9,
        -4.241574212449e-5,
        7.910178912362e-5,
    ],
    [
        3.333208286893e-5,
        5.958833418565e-4,
        -1.093939147968e-3,
        -4.231304910751e-4,
        4.241574212449e-5,
        2.385554468441e-8,
        -3.139255482869e-5,
    ],
    [
        2.967533789056e-4,
        -4.198422349789e-4,
        2.661575532976e-3,
        2.104894919743e-5,
        -7.910178912362e-5,
        3.139255482869e-5,
        2.432567259684e-11,
    ],
];

/// Atomic units of time in one engine time unit.
///
/// One engine time is `1 / angular_scale` seconds. Dividing by the atomic
/// unit of time is the factor that converts a drift from atomic units into
/// engine units: `A_engine = A_au * atomic_units_per_engine_time()`.
#[must_use]
pub fn atomic_units_per_engine_time() -> f64 {
    1.0 / (ATOMIC_UNIT_OF_TIME_S * rgsaddle::strain_rate::angular_scale_rad_s())
}

/// Auxiliary state of a GLE thermostat, one stack per degree of freedom.
#[derive(Clone, Debug)]
pub struct GleThermostat {
    active: bool,
    /// Set when smart sampling was requested and the install refused.
    /// The next velocity update returns it. White noise clears it.
    refused: Option<FluxError>,
    core: eindir_sample::gle::VelocityGle,
}

impl GleThermostat {
    /// A thermostat that does not color the noise.
    #[must_use]
    pub fn inactive() -> Self {
        Self {
            active: false,
            refused: None,
            core: eindir_sample::gle::VelocityGle::inactive(),
        }
    }

    /// Install `noise` for `dof` coordinates, dropping any cached propagator.
    ///
    /// White noise clears the colored propagator. A smart-sampling refusal
    /// stays inactive, and the next velocity update returns that error
    /// instead of stepping without the thermostat.
    pub fn sync(&mut self, noise: ColoredNoise, dof: usize) {
        match noise {
            ColoredNoise::White => {
                self.active = false;
                self.refused = None;
                self.core = eindir_sample::gle::VelocityGle::inactive();
            }
            ColoredNoise::SmartSampling => {
                let factor = atomic_units_per_engine_time();
                self.core = eindir_sample::gle::VelocityGle::inactive();
                let installed = self.core.install_smart_sampling(factor, dof);
                self.note_install(installed);
            }
        }
    }

    fn note_install(&mut self, result: Result<(), eindir_sample::Error>) {
        match result {
            Ok(()) => {
                self.active = true;
                self.refused = None;
            }
            Err(err) => {
                self.active = false;
                self.refused = Some(gle_error(err));
            }
        }
    }

    fn take_refusal(&self) -> Result<(), FluxError> {
        if let Some(err) = self.refused.clone() {
            Err(err)
        } else {
            Ok(())
        }
    }

    /// Forget the auxiliary momenta so the next step redraws them.
    pub fn invalidate(&mut self) {
        self.core.invalidate();
    }

    /// Whether a colored-noise step is installed.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// One GLE velocity update. `velocities` are Cartesian; the stack is mass-weighted.
    ///
    /// Unconstrained coordinates only. A holonomic constraint has to use
    /// [`Self::apply_on_tangent`]: rattling the physical velocity after a full
    /// Cartesian step drops momentum the auxiliary stack still carries, and
    /// the next step puts that imbalance back into the free directions.
    /// The propagator is the sampler crate's, with this engine's Box-Muller stream.
    /// A refusal is returned before the inactive check, so a caller that saw
    /// [`Self::is_active`] report false still gets the error from this update.
    pub fn apply_in_place(
        &mut self,
        velocities: &mut [f64],
        masses: &[f64],
        rng: &mut StdRng,
        kbt: f64,
        dt: f64,
    ) -> Result<(), FluxError> {
        self.take_refusal()?;
        if !self.active {
            return Ok(());
        }
        let mut noise = PairedNormal { rng, spare: None };
        self.core
            .apply_in_place(velocities, masses, &mut noise, kbt, dt)
            .map_err(gle_error)
    }

    /// GLE on the mass-weighted tangent space of a unit Cartesian `normal`.
    ///
    /// The constrained momentum is identically zero and has no auxiliary
    /// stack. The free momenta are the Householder coordinates orthogonal to
    /// `M^{-1/2} n`, so each carries the canonical variance `kT` and the
    /// physical velocity satisfies `n · v = 0` when this returns.
    pub fn apply_on_tangent(
        &mut self,
        velocities: &mut [f64],
        masses: &[f64],
        normal: &[f64],
        rng: &mut StdRng,
        kbt: f64,
        dt: f64,
    ) -> Result<(), FluxError> {
        self.take_refusal()?;
        if !self.active {
            return Ok(());
        }
        let mut noise = PairedNormal { rng, spare: None };
        self.core
            .apply_on_tangent(velocities, masses, normal, &mut noise, kbt, dt)
            .map_err(gle_error)
    }
}

#[cfg(test)]
fn mass_weighted_axis(normal: &[f64], masses: &[f64]) -> Result<Vec<f64>, FluxError> {
    let mut axis = vec![0.0; normal.len()];
    let mut norm_sq = 0.0;
    for i in 0..normal.len() {
        let root = masses[i].sqrt();
        if !(root.is_finite() && root > 0.0 && normal[i].is_finite()) {
            return Err(FluxError::InvalidConfig(
                "GLE tangent axis needs a finite normal and positive masses",
            ));
        }
        axis[i] = normal[i] / root;
        norm_sq += axis[i] * axis[i];
    }
    let norm = norm_sq.sqrt();
    if !(norm.is_finite() && norm > 0.0) {
        return Err(FluxError::InvalidConfig("GLE constraint normal vanished"));
    }
    for component in &mut axis {
        *component /= norm;
    }
    Ok(axis)
}

/// Householder reflector whose first column is `-sign(axis_0) * axis`.
pub(crate) struct Householder {
    vector: Vec<f64>,
    scale: f64,
}

impl Householder {
    pub(crate) fn from_axis(axis: &[f64]) -> Self {
        let mut vector = axis.to_vec();
        let sign = if axis[0] >= 0.0 { 1.0 } else { -1.0 };
        vector[0] += sign;
        let mut norm_sq = 0.0;
        for component in &vector {
            norm_sq += component * component;
        }
        Self {
            vector,
            scale: 2.0 / norm_sq,
        }
    }

    pub(crate) fn apply(&self, input: &[f64], output: &mut [f64]) {
        let projection: f64 = self
            .vector
            .iter()
            .zip(input)
            .map(|(component, value)| component * value)
            .sum();
        let coeff = self.scale * projection;
        for ((slot, value), component) in output.iter_mut().zip(input).zip(&self.vector) {
            *slot = value - coeff * component;
        }
    }
}

fn gle_error(err: eindir_sample::Error) -> FluxError {
    FluxError::from(err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn a_refused_install_fails_the_velocity_update() {
        let mut gle = GleThermostat::inactive();
        gle.note_install(Err(eindir_sample::Error::Invalid(
            "smart-sampling scale must be finite and positive",
        )));
        assert!(!gle.is_active());
        let mut velocity = [0.4];
        let mass = [1.0];
        let mut rng = StdRng::seed_from_u64(3);
        let err = gle
            .apply_in_place(&mut velocity, &mass, &mut rng, 0.25, 0.05)
            .expect_err("refusal");
        assert_eq!(
            err,
            FluxError::InvalidConfig("smart-sampling scale must be finite and positive")
        );
        assert_eq!(velocity, [0.4]);
        let tangent_err = gle
            .apply_on_tangent(&mut velocity, &mass, &[1.0], &mut rng, 0.25, 0.05)
            .expect_err("tangent refusal");
        assert_eq!(tangent_err, err);
        gle.sync(ColoredNoise::White, 1);
        gle.apply_in_place(&mut velocity, &mass, &mut rng, 0.25, 0.05)
            .expect("white");
        assert_eq!(velocity, [0.4]);
    }

    #[test]
    fn the_published_matrix_is_the_cookbook_smart_set() {
        assert_eq!(SMART_SAMPLING_A_AU.len(), 7);
        assert_eq!(SMART_SAMPLING_A_AU[0].len(), 7);
        let sum: f64 = SMART_SAMPLING_A_AU.iter().flatten().copied().sum();
        assert!((sum - 4.340502209920356e-2).abs() < 1e-15, "{sum}");
        assert!((SMART_SAMPLING_A_AU[1][1] - 2.405526974742e-2).abs() < 1e-18);
        assert!(SMART_SAMPLING_A_AU[0][1] != SMART_SAMPLING_A_AU[1][0]);
    }

    #[test]
    fn one_engine_time_is_a_few_hundred_atomic_units() {
        let factor = atomic_units_per_engine_time();
        assert!(
            (400.0..450.0).contains(&factor),
            "atomic units per engine time {factor}"
        );
    }

    #[test]
    fn a_free_particle_keeps_the_canonical_momentum_variance() {
        let mut gle = GleThermostat::inactive();
        gle.sync(ColoredNoise::SmartSampling, 1);
        let mut velocity = [0.0];
        let mass = [1.7];
        let kbt = 0.8;
        let mut rng = StdRng::seed_from_u64(11);
        let mut moment = 0.0;
        let mut second = 0.0;
        let burn = 5_000;
        let samples = 40_000;
        for step in 0..(burn + samples) {
            gle.apply_in_place(&mut velocity, &mass, &mut rng, kbt, 0.05)
                .expect("gle");
            if step >= burn {
                let momentum = velocity[0] * mass[0].sqrt();
                moment += momentum;
                second += momentum * momentum;
            }
        }
        let mean = moment / f64::from(samples);
        let variance = second / f64::from(samples) - mean * mean;
        let relative = (variance - kbt).abs() / kbt;
        assert!(
            relative < 0.12,
            "mass-weighted momentum variance {variance} vs kT {kbt}"
        );
    }

    #[test]
    fn the_same_normal_with_different_masses_does_not_reuse_the_tangent_basis() {
        let normal = [0.6_f64, 0.8];
        let light = [1.0_f64, 1.0];
        let heavy = [1.0_f64, 16.0];
        let light_axis = mass_weighted_axis(&normal, &light).expect("light axis");
        let heavy_axis = mass_weighted_axis(&normal, &heavy).expect("heavy axis");
        assert!(
            (light_axis[0] - heavy_axis[0]).abs() > 0.2,
            "the masses have to move the mass-weighted axis"
        );
        let start = [0.3_f64, -0.2];
        let kbt = 0.25;
        let dt = 0.05;
        let mut warmed = GleThermostat::inactive();
        warmed.sync(ColoredNoise::SmartSampling, start.len());
        let mut rng = StdRng::seed_from_u64(9);
        let mut warm_velocity = start;
        warmed
            .apply_on_tangent(&mut warm_velocity, &light, &normal, &mut rng, kbt, dt)
            .expect("warm");
        let mut reused = start;
        let mut rng_second = StdRng::seed_from_u64(42);
        warmed
            .apply_on_tangent(&mut reused, &heavy, &normal, &mut rng_second, kbt, dt)
            .expect("second");
        let mut fresh = GleThermostat::inactive();
        fresh.sync(ColoredNoise::SmartSampling, start.len());
        let mut redrawn = start;
        let mut rng_fresh = StdRng::seed_from_u64(42);
        fresh
            .apply_on_tangent(&mut redrawn, &heavy, &normal, &mut rng_fresh, kbt, dt)
            .expect("fresh");
        assert!(
            reused
                .iter()
                .zip(redrawn)
                .all(|(left, right)| (left - right).abs() <= 1.0e-12),
            "cached basis survived a mass change: reused {reused:?} fresh {redrawn:?}"
        );
    }
}
