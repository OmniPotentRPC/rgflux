//! Exact constrained sampling of quadratic surfaces.

use std::collections::BTreeMap;

use ndarray::{Array1, Array2, ArrayView1};

use crate::engine::gle::Householder;
use rgsaddle::error::SaddleError;
use rgsaddle::minmode::PointSurface;
use rgsaddle::nichols::sym_eigh;
use rgsaddle::projector::{
    Hyperplane, HyperplaneEnsemble, HyperplaneObservation, HyperplaneSampleBudget,
    HyperplaneSampler, TangentProjector,
};
use rgsaddle::stats::Rng;

/// A quadratic potential
/// `V(q) = energy + gradient·(q-center) + ½(q-center)ᵀ H (q-center)`.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct QuadraticModel {
    /// Expansion point.
    pub center: Array1<f64>,
    /// Potential at [`Self::center`].
    pub energy: f64,
    /// Gradient at [`Self::center`].
    pub gradient: Array1<f64>,
    /// Symmetric Hessian.
    pub hessian: Array2<f64>,
}

impl QuadraticModel {
    /// Construct a zero-gradient quadratic model.
    pub fn new(center: Array1<f64>, hessian: Array2<f64>) -> Self {
        let gradient = Array1::zeros(center.len());
        Self {
            center,
            energy: 0.0,
            gradient,
            hessian,
        }
    }

    /// Set [`Self::center`].
    #[must_use]
    pub fn with_center(mut self, center: Array1<f64>) -> Self {
        self.center = center;
        self
    }

    /// Set [`Self::energy`].
    #[must_use]
    pub fn with_energy(mut self, energy: f64) -> Self {
        self.energy = energy;
        self
    }

    /// Set [`Self::gradient`].
    #[must_use]
    pub fn with_gradient(mut self, gradient: Array1<f64>) -> Self {
        self.gradient = gradient;
        self
    }

    /// Set [`Self::hessian`].
    #[must_use]
    pub fn with_hessian(mut self, hessian: Array2<f64>) -> Self {
        self.hessian = hessian;
        self
    }

    fn check(&self) -> Result<(), SaddleError> {
        let n = self.center.len();
        if n == 0 || self.gradient.len() != n || self.hessian.dim() != (n, n) {
            return Err(SaddleError::Shape(
                "a quadratic model needs a square Hessian and matching vectors".into(),
            ));
        }
        if !self.energy.is_finite()
            || self
                .center
                .iter()
                .chain(&self.gradient)
                .chain(&self.hessian)
                .any(|value| !value.is_finite())
        {
            return Err(SaddleError::NonFinite("quadratic model"));
        }
        for row in 0..n {
            for column in row + 1..n {
                let scale = self.hessian[(row, column)]
                    .abs()
                    .max(self.hessian[(column, row)].abs())
                    .max(1.0);
                if (self.hessian[(row, column)] - self.hessian[(column, row)]).abs()
                    > 1.0e-12 * scale
                {
                    return Err(SaddleError::Invalid(
                        "the quadratic Hessian must be symmetric".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

impl PointSurface for QuadraticModel {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.check()?;
        if q.len() != self.center.len() {
            return Err(SaddleError::Shape(
                "quadratic point differs in length from the model".into(),
            ));
        }
        let displacement = &q - &self.center;
        let image = self.hessian.dot(&displacement);
        let gradient = &self.gradient + &image;
        let energy =
            self.energy + self.gradient.dot(&displacement) + 0.5 * displacement.dot(&image);
        Ok((energy, gradient))
    }

    fn hessian_vector(
        &self,
        q: ArrayView1<f64>,
        vector: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        self.check()?;
        if q.len() != self.center.len() || vector.len() != self.center.len() {
            return Err(SaddleError::Shape(
                "quadratic Hessian action differs in length from the model".into(),
            ));
        }
        Ok(Some(self.hessian.dot(&vector)))
    }
}

/// A named scalar measured at an exact Gaussian sample.
pub trait HyperplaneObservable: Send + Sync {
    /// Evaluate the scalar at `position`.
    fn observe(&self, position: ArrayView1<f64>) -> Result<f64, SaddleError>;
}

impl<F> HyperplaneObservable for F
where
    F: Fn(ArrayView1<f64>) -> Result<f64, SaddleError> + Send + Sync,
{
    fn observe(&self, position: ArrayView1<f64>) -> Result<f64, SaddleError> {
        self(position)
    }
}

/// Independent exact samples of a quadratic potential restricted to a plane.
pub struct ExactGaussianPlaneSampler<'a> {
    model: QuadraticModel,
    observables: BTreeMap<String, &'a dyn HyperplaneObservable>,
}

impl ExactGaussianPlaneSampler<'_> {
    /// Build an exact sampler for `model`.
    pub fn new(model: QuadraticModel) -> Result<Self, SaddleError> {
        model.check()?;
        Ok(Self {
            model,
            observables: BTreeMap::new(),
        })
    }
}

impl<'a> ExactGaussianPlaneSampler<'a> {
    /// Add a named scalar observable.
    #[must_use]
    pub fn with_observable(
        mut self,
        name: impl Into<String>,
        observable: &'a dyn HyperplaneObservable,
    ) -> Self {
        self.observables.insert(name.into(), observable);
        self
    }
}

/// Eigenvectors of `hessian` within `plane`, one per column, and their
/// curvatures in ascending order.
///
/// The basis of the plane is the reflection that carries the first axis onto
/// the normal, without that column. It is orthogonal to the normal to
/// rounding, whatever the normal. The axes projected onto the plane are not:
/// for a normal along one of them that axis cancels, and what is left of it
/// points anywhere, also along the normal.
fn plane_modes(
    hessian: &Array2<f64>,
    plane: &Hyperplane,
) -> Result<(Array2<f64>, Array1<f64>), SaddleError> {
    let dim = plane.dim();
    if dim < 2 {
        return Ok((Array2::zeros((dim, 0)), Array1::zeros(0)));
    }
    let mirror = Householder::from_axis(&plane.normal().to_vec());
    let mut basis = Array2::zeros((dim, dim - 1));
    let mut axis = vec![0.0; dim];
    let mut image = vec![0.0; dim];
    for (index, mut column) in basis.columns_mut().into_iter().enumerate() {
        axis[index + 1] = 1.0;
        mirror.apply(&axis, &mut image);
        axis[index + 1] = 0.0;
        column.assign(&ArrayView1::from(&image));
    }
    let restricted = basis.t().dot(&hessian.dot(&basis));
    let (curvatures, vectors) = sym_eigh(restricted.view())?;
    Ok((basis.dot(&vectors), curvatures))
}

impl HyperplaneSampler for ExactGaussianPlaneSampler<'_> {
    fn sample_hyperplane(
        &mut self,
        plane: &Hyperplane,
        budget: &HyperplaneSampleBudget,
    ) -> Result<HyperplaneEnsemble, SaddleError> {
        self.model.check()?;
        if plane.dim() != self.model.center.len() {
            return Err(SaddleError::Shape(
                "the Gaussian model differs in length from the plane".into(),
            ));
        }
        if !(budget.thermal.is_finite() && budget.thermal > 0.0) {
            return Err(SaddleError::Invalid(
                "Gaussian sampling needs a finite positive temperature".into(),
            ));
        }
        let (modes, curvatures) = plane_modes(&self.model.hessian, plane)?;
        let actions = curvatures.len();
        // The eigenvalues carry an error of about `dim ε` times the largest,
        // so a smaller one is not told from a flat direction.
        let largest = curvatures.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let floor = plane.dim() as f64 * f64::EPSILON * largest;
        if let Some(value) = curvatures
            .iter()
            .copied()
            .find(|value| !value.is_finite() || *value <= floor)
        {
            return Err(SaddleError::Invalid(format!(
                "the Gaussian plane has non-positive free curvature {value:.3e}"
            )));
        }
        let (_, gradient_at_plane) = self.model.eval(plane.point())?;
        let linear = modes.t().dot(&gradient_at_plane);
        let mean: Array1<f64> = linear
            .iter()
            .zip(&curvatures)
            .map(|(&coefficient, &curvature)| -coefficient / curvature)
            .collect();
        let sigma: Array1<f64> = curvatures
            .iter()
            .map(|&curvature| (budget.thermal / curvature).sqrt())
            .collect();
        let mut rng = Rng::new(budget.seed);
        let mut observations = Vec::with_capacity(budget.samples);
        for _ in 0..budget.samples {
            let mut coordinates = mean.clone();
            for (value, width) in coordinates.iter_mut().zip(&sigma) {
                *value += width * rng.normal();
            }
            let position = plane.point().to_owned() + modes.dot(&coordinates);
            let (_, gradient) = self.model.eval(position.view())?;
            let force = -&gradient;
            let projected_force = TangentProjector::project(plane, force.view());
            let mut observables = BTreeMap::new();
            observables.insert(
                "potential.harmonic".into(),
                self.model.eval(position.view())?.0,
            );
            for (name, observable) in &self.observables {
                observables.insert(name.clone(), observable.observe(position.view())?);
            }
            let mut observation = HyperplaneObservation::default()
                .with_constraint_force(plane.normal().dot(&force))
                .with_projected_force(projected_force);
            observation.position = budget.positions.then_some(position);
            observation.observables = observables;
            observations.push(observation);
        }
        Ok(HyperplaneEnsemble::new(
            observations,
            budget.samples + actions,
            1.0,
        ))
    }

    fn energy(&mut self, position: ArrayView1<f64>) -> Result<Option<f64>, SaddleError> {
        Ok(Some(self.model.eval(position)?.0))
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn exact_samples_match_the_restricted_gaussian_moments() {
        let model = QuadraticModel::new(
            array![0.0, 0.0, 0.0],
            array![[2.0, 0.3, 0.0], [0.3, 1.0, 0.2], [0.0, 0.2, 0.5]],
        );
        let plane = Hyperplane::new(array![0.6, 0.0, 0.0], array![1.0, 0.0, 0.0]).unwrap();
        let mut sampler = ExactGaussianPlaneSampler::new(model).unwrap();
        let budget = HyperplaneSampleBudget::default()
            .with_thermal(0.4)
            .with_seed(7)
            .with_samples(20_000)
            .with_positions(true);
        let ensemble = sampler.sample_hyperplane(&plane, &budget).unwrap();
        let mean_y = ensemble
            .observations
            .iter()
            .map(|observation| observation.position.as_ref().unwrap()[1])
            .sum::<f64>()
            / budget.samples as f64;
        let expected_y = -0.3 * 0.6 * 0.5 / (0.5 - 0.2 * 0.2);
        assert!((mean_y - expected_y).abs() < 0.01, "{mean_y}");
        assert!(ensemble.observations.iter().all(|observation| {
            plane
                .distance(observation.position.as_ref().unwrap().view())
                .abs()
                < 1.0e-12
        }));
    }

    /// Planes whose normal lies along an axis or a small turn away from it.
    fn planes_near_the_axes() -> Vec<Hyperplane> {
        let mut planes = Vec::new();
        for axis in 0..3 {
            for turn in [
                0.0, 1.0e-16, 1.0e-14, 1.0e-12, 1.0e-10, 4.0e-8, 1.0e-6, 1.0e-3, 0.3,
            ] {
                let mut normal = array![0.6 * turn, -0.8 * turn, 0.5 * turn];
                normal[axis] = -1.0;
                planes.push(Hyperplane::new(Array1::zeros(3), normal).unwrap());
            }
        }
        planes
    }

    #[test]
    fn plane_modes_diagonalize_the_hessian_for_every_normal() {
        let hessian = array![[2.0, 0.3, 0.0], [0.3, 1.0, 0.2], [0.0, 0.2, 0.5]];
        for plane in planes_near_the_axes() {
            let (modes, curvatures) = plane_modes(&hessian, &plane).unwrap();
            assert_eq!(modes.dim(), (3, 2));
            let overlap = modes.t().dot(&modes);
            let restricted = modes.t().dot(&hessian.dot(&modes));
            for i in 0..2 {
                let along = modes.column(i).dot(&plane.normal());
                assert!(along.abs() < 1.0e-14, "{along:.1e} along the normal");
                for j in 0..2 {
                    let (unit, curvature) = if i == j {
                        (1.0, curvatures[i])
                    } else {
                        (0.0, 0.0)
                    };
                    assert!((overlap[(i, j)] - unit).abs() < 1.0e-14);
                    assert!((restricted[(i, j)] - curvature).abs() < 1.0e-14);
                }
            }
        }
    }

    /// No curvature in a plane is below the lowest one of the Hessian, so no
    /// width is above `(kT / λ_min)^(1/2)`. A normal deviate passes eight of
    /// its widths once in `1e15`.
    #[test]
    fn a_plane_along_an_axis_is_sampled_within_its_widths() {
        let thermal = 0.2;
        let hessian = array![[2.0, 0.3, 0.0], [0.3, 1.0, 0.2], [0.0, 0.2, 0.5]];
        let lowest = sym_eigh(hessian.view()).unwrap().0[0];
        let reach = 8.0 * (2.0 * thermal / lowest).sqrt();
        let budget = HyperplaneSampleBudget::default()
            .with_thermal(thermal)
            .with_seed(3)
            .with_samples(200)
            .with_positions(true);
        for plane in planes_near_the_axes() {
            let model = QuadraticModel::new(Array1::zeros(3), hessian.clone());
            let mut sampler = ExactGaussianPlaneSampler::new(model).unwrap();
            let ensemble = sampler.sample_hyperplane(&plane, &budget).unwrap();
            for observation in &ensemble.observations {
                let position = observation.position.as_ref().unwrap();
                assert!(position.dot(position).sqrt() < reach, "{position}");
                assert!(plane.distance(position.view()).abs() < 1.0e-14 * reach);
            }
        }
    }

    /// A flat direction leaves a curvature of rounding size and either sign.
    #[test]
    fn a_flat_plane_direction_is_rejected() {
        let budget = HyperplaneSampleBudget::default().with_samples(2);
        for step in 0..40 {
            let (sin, cos) = (0.1 + 0.07 * f64::from(step)).sin_cos();
            // Curvature 3 along (cos, sin) and none along (-sin, cos).
            let mut hessian = Array2::zeros((3, 3));
            hessian[(0, 0)] = -1.0;
            hessian[(1, 1)] = 3.0 * cos * cos;
            hessian[(2, 2)] = 3.0 * sin * sin;
            hessian[(1, 2)] = 3.0 * sin * cos;
            hessian[(2, 1)] = 3.0 * sin * cos;
            let plane = Hyperplane::new(Array1::zeros(3), array![1.0, 0.0, 0.0]).unwrap();
            let model = QuadraticModel::new(Array1::zeros(3), hessian);
            let mut sampler = ExactGaussianPlaneSampler::new(model).unwrap();
            let error = sampler.sample_hyperplane(&plane, &budget).unwrap_err();
            assert!(error.to_string().contains("non-positive"), "{error}");
        }
    }

    #[test]
    fn a_non_positive_plane_curvature_is_rejected() {
        let model = QuadraticModel::new(array![0.0, 0.0], array![[1.0, 0.0], [0.0, -1.0]]);
        let plane = Hyperplane::new(array![0.0, 0.0], array![1.0, 0.0]).unwrap();
        let mut sampler = ExactGaussianPlaneSampler::new(model).unwrap();
        let error = sampler
            .sample_hyperplane(&plane, &HyperplaneSampleBudget::default())
            .unwrap_err();
        assert!(error.to_string().contains("non-positive"), "{error}");
    }
}
