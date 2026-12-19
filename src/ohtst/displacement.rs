//! The displacement transmission coefficient of a dividing plane: the
//! dynamical correction of a hop rate for diffusion, without a commitment
//! window.
//!
//! The reactive flux of Bennett (1977) and Chandler, J. Chem. Phys. 68,
//! 2959 (1978), asks whether a trajectory launched through the plane ends
//! in the product. That has a value only when trajectories commit to a
//! state long before the next hop. When the barrier is a few `kT` and a
//! site has several exits, the time to commit and the time to the next
//! hop are of one order, and `κ` then depends on the window that decides
//! commitment.
//!
//! For diffusion the question can be put to the displacement instead.
//! Let `R(q)` be the coarse position of the configuration `q`, such as
//! the lattice site of a defect, which changes by the hop vector `d`
//! where the trajectory crosses the plane. The diffusion tensor is the
//! Green–Kubo integral of `Ṙ`, and `Ṙ` is a sum of flux terms, one per
//! plane, so that
//!
//! `D_αβ = ½ Σ_s k_s d_{s,α} ⟨R_β(τ) - R_β(-τ)⟩_s`,
//!
//! where `s` runs over the directed hops out of one site, `k_s` is the
//! transition state theory rate through the plane of `s`, and the average
//! is over trajectories launched from that plane with the flux-weighted
//! velocity distribution, run forward to `τ` and backward to `-τ`. The
//! factor one half is that of `⟨ΔR_α ΔR_β⟩ = 2 D_αβ t`. In transition state theory the displacement is the
//! hop, `R(τ) - R(-τ) = d`, and the sum is the usual
//! `D_αβ = ½ Σ_s k_s d_{s,α} d_{s,β}`. The ratio along the hop,
//!
//! `κ_D(τ) = d · ⟨R(τ) - R(-τ)⟩ / |d|²`,
//!
//! is the displacement transmission coefficient. It is the reactive flux
//! `⟨h_P(τ) - h_P(-τ)⟩` with the product indicator replaced by the
//! projection of the coarse position on the hop. It is the multistate
//! dynamical correction of Voter and Doll, J. Chem. Phys. 82, 80 (1985),
//! doi:10.1063/1.448739, summed over the final states with their
//! displacements as weights.
//!
//! Hops made after the direction of the launch is forgotten have no mean
//! projection on `d`, so they add noise to `κ_D(τ)` and no bias, and
//! `κ_D(τ)` is level once `τ` is longer than that memory. No state has to
//! be reached and no window chosen. The noise grows with `τ`, so the
//! estimate is read at the first checkpoint from which the later ones do
//! not differ ([`DisplacementConfig::plateau_z`]).
//!
//! The coarse position may be any function that differs from one that
//! jumps at the plane by a bounded amount, such as the site of a defect
//! found from the occupancy of lattice sites ([`OccupancySites`]): a
//! bounded difference is uncorrelated with the launch at `±τ` and drops
//! out of the average.
//!
//! # Examples
//!
//! A particle on `V = -cos x` at `kT = 0.25`, a barrier of `8 kT`, with
//! Langevin friction. The sites are the minima `x = 2πn` and the plane of
//! the hop to the right is `x = π`.
//!
//! ```
//! use ndarray::{Array1, ArrayView1, array};
//! use rgflux::ohtst::{
//!     DisplacementConfig, Hyperplane, SiteMap, TransmissionConfig, displacement_transmission,
//! };
//! use rgsaddle::{PointSurface, SaddleError};
//!
//! struct Cosine;
//!
//! impl PointSurface for Cosine {
//!     fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
//!         Ok((-x[0].cos(), array![x[0].sin()]))
//!     }
//! }
//!
//! struct Wells;
//!
//! impl SiteMap for Wells {
//!     fn site(&self, x: ArrayView1<f64>) -> Result<[f64; 3], SaddleError> {
//!         let a = std::f64::consts::TAU;
//!         Ok([(x[0] / a).round() * a, 0.0, 0.0])
//!     }
//! }
//!
//! let a = std::f64::consts::TAU;
//! let plane = Hyperplane::new(array![0.5 * a], array![1.0])?;
//! let dynamics = TransmissionConfig::default()
//!     .with_thermal(0.25)
//!     .with_friction(1.0)
//!     .with_time_step(0.05)
//!     .with_steps(400)
//!     .with_check_every(40)
//!     .with_shots(512)
//!     .with_blocks(16);
//! let config = DisplacementConfig::new([a, 0.0, 0.0]).with_dynamics(dynamics);
//! let moved = displacement_transmission(&Cosine, &plane, &[array![0.5 * a]], &Wells, &config)?;
//! assert!(moved.kappa > 0.2 && moved.kappa < 1.0);
//! assert_eq!(moved.time.len(), moved.kappa_of_t.len());
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::{Array1, ArrayView1};
use rayon::prelude::*;
use rgsaddle::error::SaddleError;
use rgsaddle::mic::{Cell, wrap_difference};
use rgsaddle::minmode::PointSurface;
use rgsaddle::projector::Hyperplane;
use rgsaddle::stats::{Rng, block_mean};

use super::transmission::{Shooter, TransmissionConfig, checkpoint_steps};

/// The coarse position of a configuration: the quantity whose diffusion
/// is asked for, such as the lattice site of a defect.
pub trait SiteMap: Sync {
    /// The coarse position of the configuration `x`.
    fn site(&self, x: ArrayView1<f64>) -> Result<[f64; 3], SaddleError>;

    /// The displacement from the coarse position `from` to `to`. The
    /// default is the difference; a periodic map returns its minimum
    /// image.
    fn separation(&self, from: [f64; 3], to: [f64; 3]) -> [f64; 3] {
        [to[0] - from[0], to[1] - from[1], to[2] - from[2]]
    }
}

/// The position of a point defect from the occupancy of lattice sites.
///
/// Every atom is assigned to its nearest site. With `n_s` atoms on site
/// `s`, a baseline of `b_s` atoms on it in the perfect crystal, one by
/// default, and an excess `e = Σ_s (n_s - b_s)`,
///
/// `R = a + (1/e) Σ_s (n_s - b_s) (r_s - a)`,
///
/// with `a` the anchor and `r_s - a` the minimum image. For one
/// interstitial, `e = 1`, this is the doubly occupied site; for one
/// vacancy, `e = -1`, the empty one. It keeps a value in the frames where
/// the occupancy has another pattern, such as two doubly occupied sites
/// around an empty one. A cluster cut from a crystal lists sites beyond
/// its atoms; their baseline is zero ([`Self::with_baseline`]).
///
/// The nearest site of an atom is found by a walk over neighbouring sites
/// from the site the atom has in the reference configuration, so a call
/// costs a few distances per atom.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct OccupancySites {
    sites: Vec<[f64; 3]>,
    /// `neighbors` of every site, row-major.
    table: Vec<u32>,
    neighbors: usize,
    /// The site of every atom in the reference configuration.
    home: Vec<u32>,
    cell: Option<Cell>,
    /// `√m` of every coordinate when the configurations are mass-weighted.
    root: Option<Vec<f64>>,
    /// The atoms on every site in the perfect crystal.
    baseline: Vec<u32>,
    /// The atoms on every site in the reference.
    reference: Vec<u32>,
    excess: f64,
    anchor: [f64; 3],
    /// Whether [`Self::with_anchor`] set the anchor.
    anchor_set: bool,
}

fn minimum_image(cell: Option<&Cell>, d: [f64; 3]) -> [f64; 3] {
    match cell {
        None => d,
        Some(cell) => {
            let mut wrapped = Array1::from(d.to_vec());
            wrap_difference(cell, &mut wrapped);
            [wrapped[0], wrapped[1], wrapped[2]]
        }
    }
}

/// The squared minimum-image distances from `p` to the sites `candidates`.
fn distances(
    cell: Option<&Cell>,
    sites: &[[f64; 3]],
    candidates: impl ExactSizeIterator<Item = usize>,
    p: [f64; 3],
    scratch: &mut Array1<f64>,
    out: &mut Vec<f64>,
) {
    let count = candidates.len();
    if scratch.len() != 3 * count {
        *scratch = Array1::zeros(3 * count);
    }
    for (slot, site) in candidates.enumerate() {
        for axis in 0..3 {
            scratch[3 * slot + axis] = sites[site][axis] - p[axis];
        }
    }
    if let Some(cell) = cell {
        wrap_difference(cell, scratch);
    }
    out.clear();
    out.extend((0..count).map(|slot| {
        (0..3)
            .map(|axis| scratch[3 * slot + axis] * scratch[3 * slot + axis])
            .sum::<f64>()
    }));
}

impl OccupancySites {
    /// The lattice `sites` and a `reference` configuration of the atoms,
    /// Cartesian and flat, three coordinates per atom. `cell` is the
    /// periodic cell,
    /// `None` for open boundaries. The anchor is a site whose occupancy in
    /// the reference is not its baseline, the first site when there is
    /// none, and every site keeps its 18 nearest sites as neighbours, the
    /// first two shells of a face-centred cubic lattice.
    ///
    /// [`SiteMap::site`] fails while the excess is zero, as it is for a
    /// perfect crystal.
    pub fn new(
        sites: Vec<[f64; 3]>,
        reference: ArrayView1<f64>,
        cell: impl Into<Option<Cell>>,
    ) -> Result<Self, SaddleError> {
        let cell = cell.into();
        if sites.is_empty() || reference.is_empty() || !reference.len().is_multiple_of(3) {
            return Err(SaddleError::Shape(
                "occupancy needs sites and three coordinates per atom".into(),
            ));
        }
        if !sites.iter().flatten().all(|v| v.is_finite())
            || !reference.iter().all(|v| v.is_finite())
        {
            return Err(SaddleError::Invalid(
                "sites and reference coordinates must be finite".into(),
            ));
        }
        let atoms = reference.len() / 3;
        if sites.len() < 2 {
            return Err(SaddleError::Invalid(
                "occupancy needs at least two sites".into(),
            ));
        }
        let neighbors = 18.min(sites.len() - 1);
        let mut map = Self {
            table: Vec::new(),
            neighbors,
            home: Vec::new(),
            excess: atoms as f64 - sites.len() as f64,
            baseline: vec![1; sites.len()],
            reference: Vec::new(),
            anchor: sites[0],
            anchor_set: false,
            sites,
            cell,
            root: None,
        };
        map.build_table(neighbors);
        let mut scratch = Array1::zeros(0);
        let mut d2 = Vec::new();
        let all = map.sites.len();
        map.home = (0..atoms)
            .map(|atom| {
                let p = [
                    reference[3 * atom],
                    reference[3 * atom + 1],
                    reference[3 * atom + 2],
                ];
                distances(
                    map.cell.as_ref(),
                    &map.sites,
                    0..all,
                    p,
                    &mut scratch,
                    &mut d2,
                );
                let mut best = 0;
                for (site, &value) in d2.iter().enumerate() {
                    if value < d2[best] {
                        best = site;
                    }
                }
                best as u32
            })
            .collect();
        let mut occupancy = vec![0u32; all];
        for &site in &map.home {
            occupancy[site as usize] += 1;
        }
        map.reference = occupancy;
        map.place_anchor();
        Ok(map)
    }

    fn place_anchor(&mut self) {
        let defect = self
            .reference
            .iter()
            .zip(&self.baseline)
            .position(|(n, b)| n != b)
            .unwrap_or(0);
        self.anchor = self.sites[defect];
    }

    /// The atoms every site holds in the perfect crystal: one by default,
    /// and zero for the sites a cluster lists beyond its atoms. One count
    /// per site. The excess becomes the atoms less the sum of the
    /// baseline, and the anchor a site whose occupancy in the reference
    /// is not its baseline, unless [`Self::with_anchor`] has set one.
    pub fn with_baseline(mut self, baseline: Vec<u32>) -> Result<Self, SaddleError> {
        if baseline.len() != self.sites.len() {
            return Err(SaddleError::Shape(
                "the baseline needs one count per site".into(),
            ));
        }
        let held: f64 = baseline.iter().map(|&b| f64::from(b)).sum();
        self.excess = self.home.len() as f64 - held;
        self.baseline = baseline;
        if !self.anchor_set {
            self.place_anchor();
        }
        Ok(self)
    }

    /// The baseline of [`Self::with_baseline`].
    pub fn baseline(&self) -> &[u32] {
        &self.baseline
    }

    /// The atoms on every site in the reference configuration.
    pub fn reference_occupancy(&self) -> &[u32] {
        &self.reference
    }

    fn build_table(&mut self, neighbors: usize) {
        let all = self.sites.len();
        let mut scratch = Array1::zeros(0);
        let mut d2 = Vec::new();
        let mut order: Vec<usize> = Vec::with_capacity(all);
        let mut table = Vec::with_capacity(all * neighbors);
        for site in 0..all {
            distances(
                self.cell.as_ref(),
                &self.sites,
                0..all,
                self.sites[site],
                &mut scratch,
                &mut d2,
            );
            order.clear();
            order.extend((0..all).filter(|&other| other != site));
            order.sort_by(|&a, &b| d2[a].total_cmp(&d2[b]).then(a.cmp(&b)));
            table.extend(order[..neighbors].iter().map(|&other| other as u32));
        }
        self.table = table;
        self.neighbors = neighbors;
    }

    /// The masses of the coordinates when the configurations are
    /// mass-weighted, `q = √m x`, so that sites are compared with
    /// Cartesian positions. `None`, the default, takes the configurations
    /// as Cartesian. One positive mass per coordinate.
    pub fn with_masses(mut self, masses: impl Into<Option<Vec<f64>>>) -> Result<Self, SaddleError> {
        let masses = masses.into();
        if let Some(masses) = &masses
            && (masses.len() != 3 * self.home.len()
                || !masses.iter().all(|m| m.is_finite() && *m > 0.0))
        {
            return Err(SaddleError::Invalid(
                "occupancy needs one positive mass per coordinate".into(),
            ));
        }
        self.root = masses.map(|m| m.iter().map(|m| m.sqrt()).collect());
        Ok(self)
    }

    /// The point the defect position is measured from. The default is a
    /// site whose occupancy in the reference is not its baseline. With
    /// more than one defect the position is a weighted sum of images
    /// about the anchor, and the defects must stay within half a cell of
    /// it.
    #[must_use]
    pub fn with_anchor(mut self, anchor: [f64; 3]) -> Self {
        self.anchor_set = true;
        self.anchor = anchor;
        self
    }

    /// The number of nearest sites every site keeps as neighbours for the
    /// walk to the nearest site of an atom. It must cover the sites whose
    /// cells share a face with the cell of the site: 18 on a face-centred
    /// cubic lattice, the default, and 14 on a body-centred one. At least
    /// one and fewer than the number of sites.
    pub fn with_neighbors(mut self, neighbors: usize) -> Result<Self, SaddleError> {
        if neighbors == 0 || neighbors >= self.sites.len() {
            return Err(SaddleError::Invalid(
                "the neighbours of a site are at least one and fewer than the sites".into(),
            ));
        }
        self.build_table(neighbors);
        Ok(self)
    }

    /// The lattice sites.
    pub fn sites(&self) -> &[[f64; 3]] {
        &self.sites
    }

    /// The anchor of [`Self::with_anchor`].
    pub fn anchor(&self) -> [f64; 3] {
        self.anchor
    }

    /// Atoms less the sum of the baseline: one for an interstitial, minus
    /// one for a vacancy.
    pub fn excess(&self) -> f64 {
        self.excess
    }

    /// The number of atoms on every site in the configuration `x`.
    pub fn occupancy(&self, x: ArrayView1<f64>) -> Result<Vec<u32>, SaddleError> {
        if x.len() != 3 * self.home.len() {
            return Err(SaddleError::Shape(
                "the configuration differs in length from the reference".into(),
            ));
        }
        let mut occupancy = vec![0u32; self.sites.len()];
        let mut scratch = Array1::zeros(0);
        let mut d2 = Vec::new();
        for (atom, &home) in self.home.iter().enumerate() {
            let mut p = [x[3 * atom], x[3 * atom + 1], x[3 * atom + 2]];
            if let Some(root) = &self.root {
                for axis in 0..3 {
                    p[axis] /= root[3 * atom + axis];
                }
            }
            let mut current = home as usize;
            loop {
                let row = &self.table[current * self.neighbors..(current + 1) * self.neighbors];
                let candidates = std::iter::once(current).chain(row.iter().map(|&s| s as usize));
                let listed: Vec<usize> = candidates.collect();
                distances(
                    self.cell.as_ref(),
                    &self.sites,
                    listed.iter().copied(),
                    p,
                    &mut scratch,
                    &mut d2,
                );
                let mut best = 0;
                for (slot, &value) in d2.iter().enumerate() {
                    if value < d2[best] {
                        best = slot;
                    }
                }
                if best == 0 {
                    break;
                }
                current = listed[best];
            }
            occupancy[current] += 1;
        }
        Ok(occupancy)
    }
}

impl SiteMap for OccupancySites {
    fn site(&self, x: ArrayView1<f64>) -> Result<[f64; 3], SaddleError> {
        if self.excess == 0.0 {
            return Err(SaddleError::Invalid(
                "as many atoms as the baseline holds: there is no defect to place".into(),
            ));
        }
        let occupancy = self.occupancy(x)?;
        let mut position = self.anchor;
        for (site, (&count, &expected)) in occupancy.iter().zip(&self.baseline).enumerate() {
            if count == expected {
                continue;
            }
            let weight = (f64::from(count) - f64::from(expected)) / self.excess;
            let offset = minimum_image(
                self.cell.as_ref(),
                std::array::from_fn(|axis| self.sites[site][axis] - self.anchor[axis]),
            );
            for axis in 0..3 {
                position[axis] += weight * offset[axis];
            }
        }
        Ok(position)
    }

    /// The minimum image of `to - from`. A net displacement of half a
    /// cell or more is folded back, so the cell must be wider than twice
    /// the distance a shot travels in its two halves.
    fn separation(&self, from: [f64; 3], to: [f64; 3]) -> [f64; 3] {
        minimum_image(
            self.cell.as_ref(),
            [to[0] - from[0], to[1] - from[1], to[2] - from[2]],
        )
    }
}

#[cfg(feature = "readcon-db")]
impl OccupancySites {
    /// [`Self::from_con_frame`] on the frame `key` of a readcon-db
    /// corpus, so the lattice of a campaign is read from the store its
    /// configurations are kept in.
    pub fn from_corpus(
        corpus: &readcon_db::ConCorpus,
        key: readcon_db::FrameKey,
        reference: ArrayView1<f64>,
    ) -> Result<Self, SaddleError> {
        let text = corpus
            .get_frame_text(key)
            .map_err(|error| SaddleError::Invalid(format!("reading the corpus frame: {error}")))?;
        let frames = readcon_core::iterators::frames_from_text(&text, None)
            .map_err(|error| SaddleError::Invalid(format!("parsing the corpus frame: {error}")))?;
        let frame = frames
            .first()
            .ok_or_else(|| SaddleError::Invalid("the corpus frame is empty".into()))?;
        Self::from_con_frame(frame, reference)
    }
}

#[cfg(feature = "readcon")]
impl OccupancySites {
    /// The sites of a CON frame, such as the perfect crystal the defect
    /// was made in, with the cell of that frame, and a `reference`
    /// configuration as in [`Self::new`].
    pub fn from_con_frame(
        lattice: &readcon_core::types::ConFrame,
        reference: ArrayView1<f64>,
    ) -> Result<Self, SaddleError> {
        let sites: Vec<[f64; 3]> = (0..lattice.atom_data.len())
            .map(|index| lattice.xyz_at(index))
            .collect();
        let rows = lattice.header.cell_matrix();
        let cell = Cell::from_vectors(rows[0], rows[1], rows[2], [0.0; 3])
            .map_err(|_| SaddleError::Invalid("the cell of the CON frame is singular".into()))?;
        Self::new(sites, reference, cell)
    }

    /// [`Self::from_con_frame`] on the first frame of the CON file at
    /// `path`.
    pub fn from_con(
        path: &std::path::Path,
        reference: ArrayView1<f64>,
    ) -> Result<Self, SaddleError> {
        let frame = readcon_core::iterators::read_first_frame(path).map_err(|error| {
            SaddleError::Invalid(format!("reading {}: {error}", path.display()))
        })?;
        Self::from_con_frame(&frame, reference)
    }
}

/// Shooting for the displacement transmission coefficient.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct DisplacementConfig {
    /// The dynamics of the shots: temperature, friction, time step, steps
    /// of each half, checkpoint interval, shots, blocks, seed, masses and
    /// held modes. The commitment window, the counting and the end state
    /// of a [`TransmissionConfig`] are checked as they are for
    /// [`super::transmission_coefficient`] and are not used. With
    /// [`TransmissionConfig::masses`] the surface is Cartesian and the
    /// site map takes Cartesian configurations; on a mass-weighted
    /// surface leave them unset and give the masses to the site map
    /// ([`OccupancySites::with_masses`]). Never both.
    pub dynamics: TransmissionConfig,
    /// The hop `d` the plane divides: the coarse position of the product
    /// less that of the reactant. Finite and not zero.
    pub hop: [f64; 3],
    /// The estimate is read at the first checkpoint from which no later
    /// one differs by more than this many standard errors of the paired
    /// difference. Positive; two by default.
    pub plateau_z: f64,
    /// Later checkpoints a checkpoint needs before it can be the plateau.
    /// At least one; three by default.
    pub plateau_tail: usize,
}

impl DisplacementConfig {
    /// Default dynamics for the hop `hop`.
    pub fn new(hop: [f64; 3]) -> Self {
        Self {
            dynamics: TransmissionConfig::default(),
            hop,
            plateau_z: 2.0,
            plateau_tail: 3,
        }
    }

    /// Set [`Self::dynamics`].
    #[must_use]
    pub fn with_dynamics(mut self, dynamics: TransmissionConfig) -> Self {
        self.dynamics = dynamics;
        self
    }

    /// Set [`Self::hop`].
    #[must_use]
    pub fn with_hop(mut self, hop: [f64; 3]) -> Self {
        self.hop = hop;
        self
    }

    /// Set [`Self::plateau_z`].
    #[must_use]
    pub fn with_plateau_z(mut self, plateau_z: f64) -> Self {
        self.plateau_z = plateau_z;
        self
    }

    /// Set [`Self::plateau_tail`].
    #[must_use]
    pub fn with_plateau_tail(mut self, plateau_tail: usize) -> Self {
        self.plateau_tail = plateau_tail;
        self
    }

    fn check(&self, n: usize) -> Result<f64, SaddleError> {
        self.dynamics.check(n)?;
        let length2: f64 = self.hop.iter().map(|c| c * c).sum();
        if !(length2.is_finite() && length2 > 0.0) {
            return Err(SaddleError::Invalid(
                "the hop must be finite and not zero".into(),
            ));
        }
        if !(self.plateau_z.is_finite() && self.plateau_z > 0.0) || self.plateau_tail == 0 {
            return Err(SaddleError::Invalid(
                "the plateau needs a positive threshold and at least one later checkpoint".into(),
            ));
        }
        Ok(length2)
    }
}

/// `κ_D` from shooting, with `κ_D(τ)` and the mean displacement.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct DisplacementTransmission {
    /// `κ_D` at [`Self::plateau`], or at the last checkpoint when no
    /// plateau was found.
    pub kappa: f64,
    /// Block standard error of [`Self::kappa`]: the largest over the
    /// checkpoint and the [`DisplacementConfig::plateau_tail`] after it.
    pub error: f64,
    /// The mean displacement `⟨R(τ) - R(-τ)⟩` at the same checkpoint.
    pub displacement: [f64; 3],
    /// Block standard error of every component of [`Self::displacement`].
    pub displacement_error: [f64; 3],
    /// The index of the first checkpoint from which no later one differs
    /// by more than [`DisplacementConfig::plateau_z`] standard errors of
    /// the paired difference. The test accepts what it cannot tell apart:
    /// with few shots an early checkpoint, where nearly every shot still
    /// scores one, passes because the later ones are noisy.
    /// [`Self::error`] is therefore the largest error over the
    /// [`DisplacementConfig::plateau_tail`] checkpoints after the
    /// plateau, and a plateau at the first checkpoints with an error
    /// near that of the last calls for more shots. Also `None` when there
    /// are no more checkpoints than the tail.
    /// `None` when every checkpoint with enough later ones fails, so the
    /// halves are too short.
    pub plateau: Option<usize>,
    /// Times `τ` of the checkpoints.
    pub time: Vec<f64>,
    /// `κ_D(τ)` at those times.
    pub kappa_of_t: Vec<f64>,
    /// Block standard error of `κ_D(τ)` at those times.
    pub error_of_t: Vec<f64>,
    /// Shots.
    pub shots: usize,
    /// Surface evaluations.
    pub evaluations: usize,
}

impl super::transmission::TransmissionEstimate for DisplacementTransmission {
    fn kappa(&self) -> (f64, f64) {
        (self.kappa, self.error)
    }
}

/// The mean of `values`, summed with a compensated sum so that it does
/// not drift with the number of shots.
fn mean(values: &[f64]) -> f64 {
    rgsafemath_core::sum2(values) / values.len() as f64
}

/// Shoot from `starts`, configurations of `plane`'s ensemble, and return
/// the displacement transmission coefficient of the plane for the coarse
/// position `sites`. The starts are projected onto the plane; its normal
/// points to the product.
///
/// Every shot draws a velocity from the flux-weighted Maxwell–Boltzmann
/// distribution and runs forward with it and backward with its reverse.
/// At checkpoint `τ` it scores `d · (R(τ) - R(-τ)) / |d|²`.
pub fn displacement_transmission<S: PointSurface + Sync, M: SiteMap>(
    surface: &S,
    plane: &Hyperplane,
    starts: &[Array1<f64>],
    sites: &M,
    config: &DisplacementConfig,
) -> Result<DisplacementTransmission, SaddleError> {
    let n = plane.dim();
    let length2 = config.check(n)?;
    if starts.is_empty() {
        return Err(SaddleError::Invalid(
            "shooting needs at least one start on the plane".into(),
        ));
    }
    if starts.iter().any(|s| s.len() != n) {
        return Err(SaddleError::Shape(
            "a start differs in length from the plane".into(),
        ));
    }
    let dynamics = &config.dynamics;
    let checkpoints = checkpoint_steps(dynamics);
    let shooter = Shooter::new(surface, plane, dynamics, &checkpoints)?;
    let shots: Vec<(Vec<[f64; 3]>, usize)> = (0..dynamics.shots)
        .into_par_iter()
        .map(|shot| {
            let start = plane.project(starts[shot * starts.len() / dynamics.shots].view());
            let mut rng = Rng::new(dynamics.seed.wrapping_add(shot as u64));
            let (velocity, held) = shooter.launch(&start, &mut rng)?;
            let (past, cost_past) = track(&shooter, sites, &start, -&velocity, &held, &mut rng)?;
            let (future, cost_future) = track(&shooter, sites, &start, velocity, &held, &mut rng)?;
            let moved = past
                .iter()
                .zip(&future)
                .map(|(&from, &to)| sites.separation(from, to))
                .collect();
            Ok::<_, SaddleError>((moved, cost_past + cost_future))
        })
        .collect::<Result<_, _>>()?;

    let count = checkpoints.len();
    let score = |k: usize| -> Vec<f64> {
        shots
            .iter()
            .map(|(moved, _)| {
                (0..3)
                    .map(|axis| config.hop[axis] * moved[k][axis])
                    .sum::<f64>()
                    / length2
            })
            .collect()
    };
    let scores: Vec<Vec<f64>> = (0..count).map(score).collect();
    let mut kappa_of_t = Vec::with_capacity(count);
    let mut error_of_t = Vec::with_capacity(count);
    for values in &scores {
        kappa_of_t.push(mean(values));
        error_of_t.push(block_mean(values, dynamics.blocks).1);
    }
    let plateau = (0..count.saturating_sub(config.plateau_tail)).find(|&k| {
        (k + 1..count).all(|later| {
            let difference: Vec<f64> = scores[later]
                .iter()
                .zip(&scores[k])
                .map(|(a, b)| a - b)
                .collect();
            let error = block_mean(&difference, dynamics.blocks).1;
            mean(&difference).abs() <= config.plateau_z * error
        })
    });
    let at = plateau.unwrap_or(count - 1);
    let mut displacement = [0.0; 3];
    let mut displacement_error = [0.0; 3];
    for axis in 0..3 {
        let values: Vec<f64> = shots.iter().map(|(moved, _)| moved[at][axis]).collect();
        displacement[axis] = mean(&values);
        displacement_error[axis] = block_mean(&values, dynamics.blocks).1;
    }
    // The error over the checkpoints the plateau was tested against first,
    // so that a plateau accepted for want of power does not carry the
    // small error of a checkpoint where the shots have not left the plane.
    let last = (at + config.plateau_tail).min(count - 1);
    let error = error_of_t[at..=last]
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    Ok(DisplacementTransmission {
        kappa: kappa_of_t[at],
        error,
        displacement,
        displacement_error,
        plateau,
        time: checkpoints
            .iter()
            .map(|&s| s as f64 * dynamics.time_step)
            .collect(),
        kappa_of_t,
        error_of_t,
        shots: shots.len(),
        evaluations: shots.iter().map(|(_, cost)| cost).sum(),
    })
}

/// Integrate one half from `start` with `velocity` and return the coarse
/// position at every checkpoint, with the surface evaluations.
fn track<S: PointSurface, M: SiteMap>(
    shooter: &Shooter<'_, S>,
    sites: &M,
    start: &Array1<f64>,
    mut velocity: Array1<f64>,
    held: &[Array1<f64>],
    rng: &mut Rng,
) -> Result<(Vec<[f64; 3]>, usize), SaddleError> {
    let mut x = start.clone();
    let mut scratch = Array1::zeros(x.len());
    let (_, mut gradient) = shooter.surface.eval(x.view())?;
    let mut positions = Vec::with_capacity(shooter.checkpoints.len());
    for step in 1..=shooter.config.steps {
        shooter.advance(
            &mut x,
            &mut velocity,
            &mut gradient,
            &mut scratch,
            held,
            rng,
        )?;
        if step == shooter.checkpoints[positions.len()] {
            let position = sites.site(x.view())?;
            if !position.iter().all(|c| c.is_finite()) {
                return Err(SaddleError::NonFinite("coarse position"));
            }
            positions.push(position);
        }
    }
    Ok((positions, shooter.config.steps + 1))
}

/// One directed hop out of a site, for [`displacement_diffusion`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct HopChannel {
    /// The transition state theory rate through the plane of the hop,
    /// per unit time and per system in the site.
    pub rate: f64,
    /// The hop `d`.
    pub hop: [f64; 3],
    /// The mean displacement `⟨R(τ) - R(-τ)⟩` of the plane,
    /// [`DisplacementTransmission::displacement`]. Transition state
    /// theory has the hop here.
    pub displacement: [f64; 3],
}

impl HopChannel {
    /// A hop with its rate and mean displacement.
    pub fn new(rate: f64, hop: [f64; 3], displacement: [f64; 3]) -> Self {
        Self {
            rate,
            hop,
            displacement,
        }
    }

    /// The hop as transition state theory has it: the displacement is the
    /// hop.
    pub fn transition_state(rate: f64, hop: [f64; 3]) -> Self {
        Self::new(rate, hop, hop)
    }

    /// The channel turned by the rotation or reflection `operation`, a
    /// row-major orthogonal matrix: a symmetry-equivalent hop.
    #[must_use]
    pub fn transformed(&self, operation: [[f64; 3]; 3]) -> Self {
        let apply = |v: [f64; 3]| -> [f64; 3] {
            std::array::from_fn(|row| (0..3).map(|col| operation[row][col] * v[col]).sum())
        };
        Self::new(self.rate, apply(self.hop), apply(self.displacement))
    }
}

/// The diffusion tensor of a walker whose directed hops out of one site
/// are `channels`,
///
/// `D_αβ = ¼ Σ_s k_s (d_{s,α} ΔR_{s,β} + d_{s,β} ΔR_{s,α})`,
///
/// the symmetric part of `½ Σ_s k_s d_s ⊗ ΔR_s`. Every hop out of the
/// site is listed, a hop and its reverse both. A third of the trace is
/// the isotropic diffusivity.
pub fn displacement_diffusion(channels: &[HopChannel]) -> Result<[[f64; 3]; 3], SaddleError> {
    if channels.is_empty() {
        return Err(SaddleError::Invalid(
            "diffusion needs at least one hop".into(),
        ));
    }
    if !channels.iter().all(|c| {
        c.rate.is_finite()
            && c.rate >= 0.0
            && c.hop.iter().chain(&c.displacement).all(|v| v.is_finite())
    }) {
        return Err(SaddleError::Invalid(
            "hop rates must be finite and non-negative, hops and displacements finite".into(),
        ));
    }
    let mut tensor = [[0.0; 3]; 3];
    for (a, row) in tensor.iter_mut().enumerate() {
        for (b, entry) in row.iter_mut().enumerate() {
            let terms: Vec<f64> = channels
                .iter()
                .map(|c| {
                    0.25 * c.rate * (c.hop[a] * c.displacement[b] + c.hop[b] * c.displacement[a])
                })
                .collect();
            *entry = rgsafemath_core::sum2(&terms);
        }
    }
    Ok(tensor)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(n: usize, a: f64) -> Vec<[f64; 3]> {
        let mut sites = Vec::new();
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    sites.push([i as f64 * a, j as f64 * a, k as f64 * a]);
                }
            }
        }
        sites
    }

    fn flat(points: &[[f64; 3]]) -> Array1<f64> {
        points.iter().flatten().copied().collect()
    }

    /// A simple cubic lattice of 64 sites with one atom added beside site
    /// 21: the defect is that site, and it follows the pair when both
    /// atoms are moved to another site, across the periodic boundary too.
    #[test]
    fn interstitial_is_the_doubly_occupied_site() {
        let a = 2.0;
        let sites = square(4, a);
        let cell = Cell::ortho(4.0 * a, 4.0 * a, 4.0 * a).unwrap();
        let mut atoms = sites.clone();
        atoms[21][0] -= 0.3;
        atoms.push([sites[21][0] + 0.3, sites[21][1], sites[21][2]]);
        let map = OccupancySites::new(sites.clone(), flat(&atoms).view(), cell).unwrap();
        assert_eq!(map.excess(), 1.0);
        let at = map.site(flat(&atoms).view()).unwrap();
        for axis in 0..3 {
            assert!((at[axis] - sites[21][axis]).abs() < 1e-12);
        }
        // Move the extra atom three sites along x, through the boundary.
        let mut moved = atoms.clone();
        moved[21][0] += 0.3;
        let last = moved.len() - 1;
        moved[last][0] += 3.0 * a;
        let to = map.site(flat(&moved).view()).unwrap();
        let hop = map.separation(at, to);
        assert!((hop[0] + a).abs() < 1e-12, "{hop:?}");
        assert!(hop[1].abs() < 1e-12 && hop[2].abs() < 1e-12);
    }

    /// One atom removed: the defect is the empty site.
    #[test]
    fn vacancy_is_the_empty_site() {
        let a = 1.5;
        let sites = square(3, a);
        let mut atoms = sites.clone();
        atoms.remove(13);
        let map = OccupancySites::new(sites.clone(), flat(&atoms).view(), None).unwrap();
        assert_eq!(map.excess(), -1.0);
        let at = map.site(flat(&atoms).view()).unwrap();
        for axis in 0..3 {
            assert!((at[axis] - sites[13][axis]).abs() < 1e-12);
        }
        // A neighbour hops into the vacancy: the vacancy moves the other way.
        let mut hopped = atoms.clone();
        let neighbour = atoms.iter().position(|p| *p == sites[14]).unwrap();
        hopped[neighbour] = sites[13];
        let to = map.site(flat(&hopped).view()).unwrap();
        for axis in 0..3 {
            assert!((to[axis] - sites[14][axis]).abs() < 1e-12);
        }
    }

    /// Mass-weighted configurations give the same site.
    #[test]
    fn mass_weighted_coordinates_are_unweighted() {
        let a = 2.0;
        let sites = square(3, a);
        let mut atoms = sites.clone();
        atoms.push([sites[4][0] + 0.4, sites[4][1], sites[4][2]]);
        let masses = vec![63.546; 3 * atoms.len()];
        let map = OccupancySites::new(sites.clone(), flat(&atoms).view(), None)
            .unwrap()
            .with_masses(masses.clone())
            .unwrap();
        let weighted = flat(&atoms) * 63.546_f64.sqrt();
        let at = map.site(weighted.view()).unwrap();
        for axis in 0..3 {
            assert!((at[axis] - sites[4][axis]).abs() < 1e-12);
        }
    }

    /// A cluster lists two sites beyond its atoms. With a baseline of zero
    /// there the interstitial is found, and without it the excess is off.
    #[test]
    fn cluster_sites_beyond_the_atoms_take_a_zero_baseline() {
        let a = 2.0;
        let sites = square(3, a);
        let mut atoms: Vec<[f64; 3]> = sites[..25].to_vec();
        atoms.push([sites[13][0], sites[13][1] + 0.5, sites[13][2]]);
        let map = OccupancySites::new(sites.clone(), flat(&atoms).view(), None).unwrap();
        assert_eq!(map.excess(), -1.0);
        let baseline: Vec<u32> = map
            .reference_occupancy()
            .iter()
            .map(|&n| n.min(1))
            .collect();
        let map = map.with_baseline(baseline).unwrap();
        assert_eq!(map.excess(), 1.0);
        assert_eq!(map.baseline()[26], 0);
        let at = map.site(flat(&atoms).view()).unwrap();
        for axis in 0..3 {
            assert!((at[axis] - sites[13][axis]).abs() < 1e-12);
        }
        // An anchor set by hand outlives a later baseline.
        let kept = OccupancySites::new(sites.clone(), flat(&atoms).view(), None)
            .unwrap()
            .with_anchor([1.0, 2.0, 3.0])
            .with_baseline(map.baseline().to_vec())
            .unwrap();
        assert_eq!(kept.anchor(), [1.0, 2.0, 3.0]);
        let moved = kept.site(flat(&atoms).view()).unwrap();
        for axis in 0..3 {
            assert!((moved[axis] - sites[13][axis]).abs() < 1e-12);
        }
        assert!(map.with_baseline(vec![1; 3]).is_err());
    }

    /// The sites and the cell of a CON frame: a cubic lattice of eight
    /// sites in a periodic cell of edge 4, with an interstitial beside the
    /// site at the far corner.
    #[cfg(feature = "readcon")]
    #[test]
    fn sites_and_cell_come_from_a_con_frame() {
        let mut text = String::from(
            "lattice\n{\"con_spec_version\":2}\n4.0 4.0 4.0\n90.0 90.0 90.0\n0 0\n8 0 1\n1\n8\n63.546\nCu\nCoordinates of Component 1\n",
        );
        let mut lattice = Vec::new();
        for site in 0..8 {
            let at = [
                2.0 * (site & 1) as f64,
                2.0 * ((site >> 1) & 1) as f64,
                2.0 * ((site >> 2) & 1) as f64,
            ];
            text.push_str(&format!("{} {} {} 0 {site}\n", at[0], at[1], at[2]));
            lattice.push(at);
        }
        let frames = readcon_core::iterators::frames_from_text(&text, None).unwrap();
        let mut atoms = lattice.clone();
        atoms.push([2.4, 2.0, 2.0]);
        let map = OccupancySites::from_con_frame(&frames[0], flat(&atoms).view()).unwrap();
        assert_eq!(map.sites().len(), 8);
        assert_eq!(map.excess(), 1.0);
        let at = map.site(flat(&atoms).view()).unwrap();
        assert_eq!(at, [2.0, 2.0, 2.0]);
        // Through the periodic face the interstitial is still beside it.
        atoms[8] = [-1.6, 2.0, 2.0];
        let wrapped = map.site(flat(&atoms).view()).unwrap();
        assert_eq!(wrapped, [2.0, 2.0, 2.0]);
    }

    #[test]
    fn perfect_crystal_and_bad_shapes_are_refused() {
        let sites = square(2, 1.0);
        let perfect = OccupancySites::new(sites.clone(), flat(&sites).view(), None).unwrap();
        assert!(perfect.site(flat(&sites).view()).is_err());
        let short = Array1::from(vec![0.0, 0.0]);
        assert!(OccupancySites::new(sites.clone(), short.view(), None).is_err());
        let mut atoms = sites.clone();
        atoms.push([0.2, 0.0, 0.0]);
        let map = OccupancySites::new(sites, flat(&atoms).view(), None).unwrap();
        assert!(map.clone().with_neighbors(0).is_err());
        assert!(map.clone().with_masses(vec![1.0; 3]).is_err());
        assert!(map.site(Array1::zeros(6).view()).is_err());
    }

    /// The eight hops of a [100] dumbbell on a face-centred cubic lattice
    /// with rate `k`: transition state theory gives `D = (2/3) a² k`
    /// times the identity on average over the three axes, and a
    /// displacement of `κ d` scales it by `κ`.
    #[test]
    fn dumbbell_hops_give_two_thirds_a_squared_k() {
        let (a, k) = (3.6, 2.0);
        let h = 0.5 * a;
        let mut channels = Vec::new();
        for axis in 0..3 {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            for other in [u, v] {
                for s1 in [-1.0, 1.0] {
                    for s2 in [-1.0, 1.0] {
                        let mut hop = [0.0; 3];
                        hop[axis] = s1 * h;
                        hop[other] = s2 * h;
                        channels.push(HopChannel::transition_state(k / 3.0, hop));
                    }
                }
            }
        }
        let tensor = displacement_diffusion(&channels).unwrap();
        let expected = 2.0 / 3.0 * a * a * k;
        for (row, values) in tensor.iter().enumerate() {
            for (col, value) in values.iter().enumerate() {
                let want = if row == col { expected } else { 0.0 };
                assert!((value - want).abs() < 1e-12, "{row} {col} {value}");
            }
        }
        let scaled: Vec<HopChannel> = channels
            .iter()
            .map(|c| HopChannel::new(c.rate, c.hop, c.hop.map(|x| 0.8 * x)))
            .collect();
        let tensor = displacement_diffusion(&scaled).unwrap();
        assert!((tensor[0][0] - 0.8 * expected).abs() < 1e-12);
        assert!(displacement_diffusion(&[]).is_err());
        let turned = channels[0].transformed([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        assert_eq!(
            turned.hop,
            [channels[0].hop[1], channels[0].hop[0], channels[0].hop[2]]
        );
    }
}
