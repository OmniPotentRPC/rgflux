//! Certified reversible network capacity via complementary Dirichlet / Thomson
//! variational brackets, goal-driven adaptive PCG, and subtraction-free
//! star-mesh elimination with an output-relative Rayleigh rounding ledger.
//!
//! For an undirected reversible network with positive edge conductances
//! `c_e > 0` and vertex boundary labels `boundary[i]` in:
//! - `-1`: interior vertex
//! - `0`: low boundary (`h = 0`)
//! - `1`: high boundary (`h = 1`)
//!
//! any trial potential `h` matching the boundary values and any boundary-rooted
//! spanning forest yields a rigorous enclosure `[lo, hi]` of the exact
//! effective capacity `C = h_*^T L h_*`, without trusting solver convergence
//! heuristics.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::FluxError;

/// Verify IEEE 754 gradual underflow is active (not FTZ/DAZ).
fn check_gradual_underflow() -> Result<(), FluxError> {
    let half_min = std::hint::black_box(f64::MIN_POSITIVE) * 0.5;
    if half_min == 0.0 {
        return Err(FluxError::InvalidConfig(
            "IEEE gradual underflow is disabled (FTZ/DAZ active)",
        ));
    }
    Ok(())
}

/// Outward binary64 interval helper for [`capacity_bracket_f64`].
#[derive(Clone, Copy)]
struct Iv64 {
    lo: f64,
    hi: f64,
}

impl Iv64 {
    const ZERO: Self = Self { lo: 0.0, hi: 0.0 };

    #[inline]
    fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        if self.lo == 0.0 && self.hi == 0.0 {
            return rhs;
        }
        if rhs.lo == 0.0 && rhs.hi == 0.0 {
            return self;
        }
        Self {
            lo: (self.lo + rhs.lo).next_down(),
            hi: (self.hi + rhs.hi).next_up(),
        }
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        if self.lo == self.hi && rhs.lo == rhs.hi && self.lo == rhs.lo {
            return Self::ZERO;
        }
        self.add(rhs.neg())
    }

    #[inline]
    fn mul_pos(self, s: f64) -> Self {
        if self.lo == 0.0 && self.hi == 0.0 {
            return Self::ZERO;
        }
        Self {
            lo: (self.lo * s).next_down(),
            hi: (self.hi * s).next_up(),
        }
    }

    #[inline]
    fn square(self) -> Self {
        let mut al = 0.0_f64;
        if self.lo > 0.0 {
            al = self.lo;
        }
        if self.hi < 0.0 {
            al = -self.hi;
        }
        let ah = self.lo.abs().max(self.hi.abs());
        if ah == 0.0 {
            return Self::ZERO;
        }
        Self {
            lo: (al * al).next_down().max(0.0),
            hi: (ah * ah).next_up(),
        }
    }

    #[inline]
    fn div_pos(self, s: f64) -> Self {
        Self {
            lo: (self.lo / s).next_down().max(0.0),
            hi: (self.hi / s).next_up(),
        }
    }

    #[inline]
    fn good(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo <= self.hi
    }
}

/// Software 113-bit significand floating-point number with unbounded `i32`
/// exponent and exact directed rounding.
///
/// Represents `0` when `sig == 0`, otherwise `(-1)^neg * sig * 2^exp` with
/// `2^112 <= sig < 2^113`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct WideFloat {
    neg: bool,
    sig: u128,
    exp: i32,
}

impl WideFloat {
    const ZERO: Self = Self {
        neg: false,
        sig: 0,
        exp: 0,
    };
    const MIN_NORM: u128 = 1_u128 << 112;
    const MAX_NORM: u128 = 1_u128 << 113;

    /// Exact conversion from any finite `f64`.
    fn from_f64(x: f64) -> Self {
        if x == 0.0 {
            return Self::ZERO;
        }
        let neg = x.is_sign_negative();
        let bits = x.abs().to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & 0x000f_ffff_ffff_ffff;
        if exp_bits == 0 {
            let raw = u128::from(frac);
            let msb = 127 - raw.leading_zeros() as i32;
            let shift = 112 - msb;
            Self {
                neg,
                sig: raw << shift,
                exp: -1074 - shift,
            }
        } else {
            let raw = (1_u128 << 52) | u128::from(frac);
            Self {
                neg,
                sig: raw << 60,
                exp: exp_bits - 1135,
            }
        }
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.sig == 0
    }

    #[inline]
    fn is_positive(self) -> bool {
        self.sig != 0 && !self.neg
    }

    #[inline]
    fn is_negative(self) -> bool {
        self.sig != 0 && self.neg
    }

    #[inline]
    fn neg(self) -> Self {
        if self.sig == 0 {
            Self::ZERO
        } else {
            Self {
                neg: !self.neg,
                sig: self.sig,
                exp: self.exp,
            }
        }
    }

    #[inline]
    fn abs(self) -> Self {
        Self {
            neg: false,
            sig: self.sig,
            exp: self.exp,
        }
    }

    fn cmp_mag(self, other: Self) -> std::cmp::Ordering {
        match (self.sig == 0, other.sig == 0) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (false, false) => self.exp.cmp(&other.exp).then(self.sig.cmp(&other.sig)),
        }
    }

    fn cmp_val(self, other: Self) -> std::cmp::Ordering {
        if self.sig == 0 && other.sig == 0 {
            return std::cmp::Ordering::Equal;
        }
        if self.sig == 0 {
            return if other.neg {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Less
            };
        }
        if other.sig == 0 {
            return if self.neg {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            };
        }
        match (self.neg, other.neg) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (false, false) => self.cmp_mag(other),
            (true, true) => other.cmp_mag(self),
        }
    }

    fn max_val(self, other: Self) -> Self {
        if self.cmp_val(other) == std::cmp::Ordering::Less {
            other
        } else {
            self
        }
    }

    fn normalize_round(
        neg: bool,
        mut sig: u128,
        mut exp: i32,
        mut sticky: bool,
        round_up: bool,
    ) -> Self {
        if sig == 0 && !sticky {
            return Self::ZERO;
        }
        if sig == 0 {
            // Pure sticky bit below zero; not reachable in our normalized paths.
            return Self::ZERO;
        }
        while sig >= Self::MAX_NORM {
            sticky |= (sig & 1) != 0;
            sig >>= 1;
            exp += 1;
        }
        while sig < Self::MIN_NORM {
            sig <<= 1;
            exp -= 1;
        }
        let away = (!neg && round_up) || (neg && !round_up);
        if sticky && away {
            sig += 1;
            if sig == Self::MAX_NORM {
                sig >>= 1;
                exp += 1;
            }
        }
        Self { neg, sig, exp }
    }

    /// Exact directed addition: returns `>= self + rhs` when `round_up`, else `<= self + rhs`.
    fn add_directed(self, rhs: Self, round_up: bool) -> Self {
        if self.sig == 0 {
            return rhs;
        }
        if rhs.sig == 0 {
            return self;
        }
        let (a, b) = if self.cmp_mag(rhs) == std::cmp::Ordering::Less {
            (rhs, self)
        } else {
            (self, rhs)
        };
        let diff = (a.exp - b.exp) as u32;
        if a.neg == b.neg {
            let (shifted, sticky) = if diff == 0 {
                (b.sig, false)
            } else if diff < 128 {
                let mask = (1_u128 << diff) - 1;
                (b.sig >> diff, (b.sig & mask) != 0)
            } else {
                (0_u128, true)
            };
            let sum = a.sig + shifted;
            Self::normalize_round(a.neg, sum, a.exp, sticky, round_up)
        } else if diff == 0 {
            let d = a.sig - b.sig;
            if d == 0 {
                Self::ZERO
            } else {
                Self::normalize_round(a.neg, d, a.exp, false, round_up)
            }
        } else if diff == 1 {
            let d = (a.sig << 1) - b.sig;
            Self::normalize_round(a.neg, d, a.exp - 1, false, round_up)
        } else {
            let shift = diff - 2;
            let (shifted, sticky) = if shift == 0 {
                (b.sig, false)
            } else if shift < 128 {
                let mask = (1_u128 << shift) - 1;
                (b.sig >> shift, (b.sig & mask) != 0)
            } else {
                (0_u128, true)
            };
            // Exact magnitude is (a.sig << 2) - shifted - (sticky_frac in (0, 1)).
            // Subtracting 1 when sticky holds yields a strict lower integer with
            // positive residual eps in (0, 1), matching standard sticky semantics.
            let raw = (a.sig << 2) - shifted - u128::from(sticky);
            Self::normalize_round(a.neg, raw, a.exp - 2, sticky, round_up)
        }
    }

    /// Exact directed multiplication for finite operands.
    fn mul_directed(self, rhs: Self, round_up: bool) -> Self {
        if self.sig == 0 || rhs.sig == 0 {
            return Self::ZERO;
        }
        let neg = self.neg ^ rhs.neg;
        let (hi, lo) = mul_u128_wide(self.sig, rhs.sig);
        // 2^224 <= prod < 2^226, so top bit is at index 224 or 225 (hi bits 96 or 97).
        let bit_pos = if (hi >> 97) != 0 { 225_u32 } else { 224_u32 };
        let shift = bit_pos - 112; // 112 or 113
        let sig = (hi << (128 - shift)) | (lo >> shift);
        let sticky = (lo & ((1_u128 << shift) - 1)) != 0;
        let exp = self.exp + rhs.exp + (shift as i32);
        Self::normalize_round(neg, sig, exp, sticky, round_up)
    }

    /// Exact directed division for nonnegative `self` and strictly positive `rhs`.
    fn div_pos_directed(self, rhs: Self, round_up: bool) -> Self {
        debug_assert!(!self.neg && rhs.is_positive());
        if self.sig == 0 {
            return Self::ZERO;
        }
        // Compute q = floor((self.sig << 113) / rhs.sig) and exact remainder.
        // Since 2^112 <= self.sig, rhs.sig < 2^113, q is in [2^112, 2^114).
        let mut q = 0_u128;
        let mut rem = self.sig;
        let mut exp = self.exp - rhs.exp - 113;
        if rem >= rhs.sig {
            rem -= rhs.sig;
            q = 1;
        }
        for _ in 0..113 {
            rem <<= 1;
            q <<= 1;
            if rem >= rhs.sig {
                rem -= rhs.sig;
                q |= 1;
            }
        }
        let mut sticky = rem != 0;
        if q >= Self::MAX_NORM {
            sticky |= (q & 1) != 0;
            q >>= 1;
            exp += 1;
        }
        Self::normalize_round(false, q, exp, sticky, round_up)
    }

    /// Exact directed conversion to IEEE 754 `f64`.
    fn to_f64_directed(self, round_up: bool) -> f64 {
        if self.sig == 0 {
            return 0.0;
        }
        let away = (!self.neg && round_up) || (self.neg && !round_up);
        let e_msb = self.exp + 112;
        if e_msb > 1023 {
            return if away {
                if self.neg {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            } else if self.neg {
                -f64::MAX
            } else {
                f64::MAX
            };
        }
        let sign_bit = u64::from(self.neg) << 63;
        if e_msb >= -1022 {
            let mut mant = (self.sig >> 60) as u64;
            let rem = self.sig & ((1_u128 << 60) - 1);
            let mut biased = (e_msb + 1023) as u64;
            if rem != 0 && away {
                mant += 1;
                if mant == (1_u64 << 53) {
                    mant >>= 1;
                    biased += 1;
                    if biased >= 0x7ff {
                        return if self.neg {
                            f64::NEG_INFINITY
                        } else {
                            f64::INFINITY
                        };
                    }
                }
            }
            f64::from_bits(sign_bit | (biased << 52) | (mant & 0x000f_ffff_ffff_ffff))
        } else {
            // Subnormal / underflow range: LSB is 2^-1074.
            let shift = (-962 - e_msb) as u32;
            let (mut mant, rem_nonzero) = if shift < 128 {
                let mask = (1_u128 << shift) - 1;
                ((self.sig >> shift) as u64, (self.sig & mask) != 0)
            } else {
                (0_u64, true)
            };
            if rem_nonzero && away {
                mant += 1;
            }
            // Note: mant == (1 << 52) naturally encodes biased exponent 1, fraction 0 (MIN_POSITIVE).
            f64::from_bits(sign_bit | mant)
        }
    }
}

/// Exact 128x128 -> 256-bit unsigned product `(hi, lo)`.
fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let a0 = a & 0xffff_ffff_ffff_ffff;
    let a1 = a >> 64;
    let b0 = b & 0xffff_ffff_ffff_ffff;
    let b1 = b >> 64;

    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;

    let mid = (p00 >> 64) + (p01 & 0xffff_ffff_ffff_ffff) + (p10 & 0xffff_ffff_ffff_ffff);
    let lo = (p00 & 0xffff_ffff_ffff_ffff) | (mid << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    (hi, lo)
}

/// Outward 113-bit interval helper for [`capacity_bracket_wide`].
#[derive(Clone, Copy)]
struct WideIv {
    lo: WideFloat,
    hi: WideFloat,
}

impl WideIv {
    const ZERO: Self = Self {
        lo: WideFloat::ZERO,
        hi: WideFloat::ZERO,
    };

    #[inline]
    fn point(x: WideFloat) -> Self {
        Self { lo: x, hi: x }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        if self.lo.is_zero() && self.hi.is_zero() {
            return rhs;
        }
        if rhs.lo.is_zero() && rhs.hi.is_zero() {
            return self;
        }
        Self {
            lo: self.lo.add_directed(rhs.lo, false),
            hi: self.hi.add_directed(rhs.hi, true),
        }
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            lo: self.hi.neg(),
            hi: self.lo.neg(),
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        if self.lo == self.hi && rhs.lo == rhs.hi && self.lo == rhs.lo {
            return Self::ZERO;
        }
        self.add(rhs.neg())
    }

    #[inline]
    fn mul_pos(self, s: WideFloat) -> Self {
        if self.lo.is_zero() && self.hi.is_zero() {
            return Self::ZERO;
        }
        Self {
            lo: self.lo.mul_directed(s, false),
            hi: self.hi.mul_directed(s, true),
        }
    }

    #[inline]
    fn square(self) -> Self {
        let mut al = WideFloat::ZERO;
        if self.lo.is_positive() {
            al = self.lo;
        }
        if self.hi.is_negative() {
            al = self.hi.neg();
        }
        let ah = self.lo.abs().max_val(self.hi.abs());
        if ah.is_zero() {
            return Self::ZERO;
        }
        Self {
            lo: al.mul_directed(al, false).max_val(WideFloat::ZERO),
            hi: ah.mul_directed(ah, true),
        }
    }

    #[inline]
    fn div_pos(self, s: WideFloat) -> Self {
        Self {
            lo: self.lo.div_pos_directed(s, false).max_val(WideFloat::ZERO),
            hi: self.hi.div_pos_directed(s, true),
        }
    }
}

/// Boundary-rooted spanning forest on the interior vertices of a reversible
/// conductance network.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpanningForest {
    /// For each vertex `v`, `Some(edge_idx)` pointing toward the boundary root
    /// for interior vertices (`boundary[v] == -1`) and `None` for boundary vertices.
    pub parent_edge: Vec<Option<usize>>,
    /// Interior vertices in leaf-to-root order.
    pub postorder: Vec<usize>,
}

/// Rigorous complementary Dirichlet / Thomson capacity enclosure.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct CapacityBracket {
    /// Outward lower bound on the exact effective capacity (`0 <= lo <= C`).
    pub lo: f64,
    /// Outward upper bound on the exact effective capacity (`C <= hi`).
    pub hi: f64,
    /// Thomson dual lower bound `T^2 / F` (`0.0` when the dual pass was skipped or `F == 0`).
    pub thomson_lo: f64,
    /// Outward upper bound on the tree residual energy `D = sum_e delta_e^2 / c_e`.
    pub dual_defect_hi: f64,
}

impl CapacityBracket {
    /// Return `true` when `lo > 0`, `hi >= lo` is finite, and the outward
    /// relative width satisfies `(hi - lo)_up <= (rel_tol * lo)_down`.
    #[must_use]
    pub fn relative_ok(&self, rel_tol: f64) -> bool {
        self.lo > 0.0
            && self.hi.is_finite()
            && self.hi >= self.lo
            && rel_tol > 0.0
            && rel_tol.is_finite()
            && (self.hi - self.lo).next_up() <= (rel_tol * self.lo).next_down()
    }

    /// Outward upper bound on the relative width `(hi - lo) / lo`.
    #[must_use]
    pub fn relative_width(&self) -> f64 {
        if !(self.lo > 0.0 && self.hi.is_finite() && self.hi >= self.lo) {
            return f64::INFINITY;
        }
        if self.hi == self.lo {
            0.0
        } else {
            ((self.hi - self.lo).next_up() / self.lo).next_up()
        }
    }
}

/// Preconditioner for [`solve_capacity_pcg`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CapacityPreconditioner {
    /// Exact spanning-forest inverse (`M = L_T`).
    SpanningTree,
    /// Diagonal (Jacobi) preconditioner (`M = diag(L)`).
    Jacobi,
}

/// Configuration for [`solve_capacity_pcg`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct CapacityPcgConfig {
    /// Target certified relative capacity width `(hi - lo) / lo <= rel_tol`.
    ///
    /// Default: `1e-10`.
    pub rel_tol: f64,
    /// Maximum PCG iterations.
    ///
    /// Default: `10_000`.
    pub max_iters: usize,
    /// Fixed rigorous-check period (`0` uses the adaptive tree-energy proxy trigger).
    ///
    /// Default: `0`.
    pub check_period: usize,
    /// Preconditioner choice.
    ///
    /// Default: [`CapacityPreconditioner::Jacobi`].
    pub preconditioner: CapacityPreconditioner,
}

impl Default for CapacityPcgConfig {
    fn default() -> Self {
        Self {
            rel_tol: 1.0e-10,
            max_iters: 10_000,
            check_period: 0,
            preconditioner: CapacityPreconditioner::Jacobi,
        }
    }
}

with_setters!(CapacityPcgConfig {
    with_rel_tol => rel_tol: val f64,
    with_max_iters => max_iters: val usize,
    with_check_period => check_period: val usize,
    with_preconditioner => preconditioner: val CapacityPreconditioner,
});

/// Outcome of [`solve_capacity_pcg`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct CapacitySolveResult {
    /// Final rigorous capacity enclosure (valid even when `certified == false`).
    pub bracket: CapacityBracket,
    /// Number of PCG iterations performed.
    pub iterations: usize,
    /// Number of rigorous bracket evaluations executed (binary64 + wide).
    pub checks: usize,
    /// Whether `bracket.relative_ok(config.rel_tol)` was achieved.
    pub certified: bool,
}

/// Certified output of minimum-degree star-mesh elimination with an
/// output-relative Rayleigh rounding ledger ([`star_mesh_capacity_ledger`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct StarMeshCapacity {
    /// Outward lower bound on the exact effective capacity.
    pub lo: f64,
    /// Outward upper bound on the exact effective capacity.
    pub hi: f64,
    /// Number of fill-pair edge updates performed during elimination.
    pub fill_updates: u64,
    /// Binary64 rounding-factor budget accumulated across merges and eliminations.
    pub narrow_work: u64,
    /// Wide (113-bit) pivot summation rounding-factor budget (`0` for pure binary64 ledger).
    pub wide_work: u64,
}

fn validate_graph(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
) -> Result<usize, FluxError> {
    let m = u.len();
    if n < 2 || m == 0 {
        return Err(FluxError::InvalidConfig(
            "reversible capacity graph requires at least 2 vertices and 1 edge",
        ));
    }
    if v.len() != m || c.len() != m {
        return Err(FluxError::Shape {
            expected: m,
            got: if v.len() != m { v.len() } else { c.len() },
            context: "edge endpoint and conductance arrays",
        });
    }
    if boundary.len() != n {
        return Err(FluxError::Shape {
            expected: n,
            got: boundary.len(),
            context: "boundary label array",
        });
    }
    let mut n_low = 0_usize;
    let mut n_high = 0_usize;
    let mut n_int = 0_usize;
    for &b in boundary {
        match b {
            -1 => n_int += 1,
            0 => n_low += 1,
            1 => n_high += 1,
            _ => {
                return Err(FluxError::InvalidConfig(
                    "boundary labels must be -1 (interior), 0 (low), or 1 (high)",
                ));
            }
        }
    }
    if n_low == 0 || n_high == 0 {
        return Err(FluxError::InvalidConfig(
            "network must have at least one low (0) and one high (1) boundary vertex",
        ));
    }
    for i in 0..m {
        if u[i] >= n || v[i] >= n || u[i] == v[i] {
            return Err(FluxError::InvalidEdge {
                index: i,
                from: u[i],
                to: v[i],
                reason: "endpoint out of range or self-loop",
            });
        }
        if !c[i].is_finite() || c[i] <= 0.0 {
            return Err(FluxError::InvalidEdge {
                index: i,
                from: u[i],
                to: v[i],
                reason: "conductance must be finite and strictly positive",
            });
        }
    }
    Ok(n_int)
}

/// Build a shortest-resistance spanning forest rooted at all boundary vertices
/// (`boundary[i] >= 0`) via multi-source Dijkstra on edge resistances `1 / c_e`
/// with deterministic vertex-index tie-breaking.
pub fn shortest_resistance_forest(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
) -> Result<SpanningForest, FluxError> {
    let n_int = validate_graph(n, u, v, c, boundary)?;
    let m = u.len();

    let mut deg = vec![0_usize; n];
    for i in 0..m {
        deg[u[i]] += 1;
        deg[v[i]] += 1;
    }
    let mut ptr = vec![0_usize; n + 1];
    for i in 0..n {
        ptr[i + 1] = ptr[i] + deg[i];
    }
    let mut at = ptr[..n].to_vec();
    let mut adj = vec![0_usize; 2 * m];
    let mut eid = vec![0_usize; 2 * m];
    for i in 0..m {
        let a = u[i];
        let b = v[i];
        adj[at[a]] = b;
        eid[at[a]] = i;
        at[a] += 1;
        adj[at[b]] = a;
        eid[at[b]] = i;
        at[b] += 1;
    }

    let mut dist = vec![f64::INFINITY; n];
    let mut seen = vec![false; n];
    let mut parent_edge: Vec<Option<usize>> = vec![None; n];
    let mut heap: Vec<usize> = Vec::with_capacity(n);
    let mut pos: Vec<usize> = vec![usize::MAX; n];

    let less = |dist: &[f64], a: usize, b: usize| -> bool {
        dist[a] < dist[b] || (dist[a] == dist[b] && a < b)
    };
    let swap = |heap: &mut [usize], pos: &mut [usize], p: usize, q: usize| {
        heap.swap(p, q);
        pos[heap[p]] = p;
        pos[heap[q]] = q;
    };
    let sift_up = |dist: &[f64], heap: &mut [usize], pos: &mut [usize], mut idx: usize| {
        while idx > 0 {
            let p = (idx - 1) / 2;
            if !less(dist, heap[idx], heap[p]) {
                break;
            }
            swap(heap, pos, idx, p);
            idx = p;
        }
    };
    let sift_down = |dist: &[f64], heap: &mut [usize], pos: &mut [usize], mut idx: usize| {
        let len = heap.len();
        loop {
            let left = 2 * idx + 1;
            if left >= len {
                break;
            }
            let mut best = left;
            if left + 1 < len && less(dist, heap[left + 1], heap[left]) {
                best = left + 1;
            }
            if !less(dist, heap[best], heap[idx]) {
                break;
            }
            swap(heap, pos, best, idx);
            idx = best;
        }
    };

    for i in 0..n {
        if boundary[i] >= 0 {
            dist[i] = 0.0;
            let idx = heap.len();
            heap.push(i);
            pos[i] = idx;
            sift_up(&dist, &mut heap, &mut pos, idx);
        }
    }

    let mut settled_interior = Vec::with_capacity(n_int);
    while !heap.is_empty() {
        let curr = heap[0];
        seen[curr] = true;
        pos[curr] = usize::MAX;
        let last = heap.pop().unwrap();
        if !heap.is_empty() {
            heap[0] = last;
            pos[last] = 0;
            sift_down(&dist, &mut heap, &mut pos, 0);
        }
        if boundary[curr] < 0 {
            settled_interior.push(curr);
        }
        for idx in ptr[curr]..ptr[curr + 1] {
            let nxt = adj[idx];
            let e = eid[idx];
            if seen[nxt] || boundary[nxt] >= 0 {
                continue;
            }
            let cand = dist[curr] + 1.0 / c[e];
            if cand < dist[nxt] {
                dist[nxt] = cand;
                parent_edge[nxt] = Some(e);
                if pos[nxt] == usize::MAX {
                    let hidx = heap.len();
                    heap.push(nxt);
                    pos[nxt] = hidx;
                    sift_up(&dist, &mut heap, &mut pos, hidx);
                } else {
                    let hidx = pos[nxt];
                    sift_up(&dist, &mut heap, &mut pos, hidx);
                }
            }
        }
    }

    if settled_interior.len() != n_int {
        return Err(FluxError::NotConnected {
            context: "interior vertices to boundary in shortest_resistance_forest",
            parts: n_int - settled_interior.len() + 1,
        });
    }
    settled_interior.reverse();
    Ok(SpanningForest {
        parent_edge,
        postorder: settled_interior,
    })
}

/// Outward binary64 complementary Dirichlet / Thomson capacity enclosure.
///
/// Validates graph, boundary potentials, and spanning forest integrity before
/// certifying. When `compute_dual` is `false`, returns `[max(0, E_lo - D_hi), E_hi]`
/// in one pass; when `compute_dual` is `true`, additionally evaluates the
/// conserved flow `f = j - delta` and incorporates the Thomson lower bound
/// `T^2 / F_hi`.
#[allow(clippy::too_many_arguments)]
pub fn capacity_bracket_f64(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    h: &[f64],
    boundary: &[i8],
    forest: &SpanningForest,
    compute_dual: bool,
) -> Result<CapacityBracket, FluxError> {
    check_gradual_underflow()?;
    let n_int = validate_graph(n, u, v, c, boundary)?;
    let m = u.len();
    if h.len() != n {
        return Err(FluxError::Shape {
            expected: n,
            got: h.len(),
            context: "trial potential vector h",
        });
    }
    if forest.parent_edge.len() != n || forest.postorder.len() != n_int {
        return Err(FluxError::InvalidConfig(
            "spanning forest dimensions do not match graph",
        ));
    }
    for i in 0..n {
        if !h[i].is_finite() {
            return Err(FluxError::NonFinite("trial potential h"));
        }
        if boundary[i] >= 0 && h[i] != f64::from(boundary[i]) {
            return Err(FluxError::InvalidConfig(
                "trial potential h does not match boundary labels",
            ));
        }
    }

    let mut j_arr = if compute_dual {
        vec![Iv64::ZERO; m]
    } else {
        Vec::new()
    };
    let mut corr = if compute_dual {
        vec![Iv64::ZERO; m]
    } else {
        Vec::new()
    };
    let mut r = vec![Iv64::ZERO; n];
    let mut e = Iv64::ZERO;

    for i in 0..m {
        let a = u[i];
        let b = v[i];
        let delta = Iv64::point(h[a]).sub(Iv64::point(h[b]));
        e = e.add(delta.square().mul_pos(c[i]));
        let ji = delta.mul_pos(c[i]);
        if compute_dual {
            j_arr[i] = ji;
        }
        if boundary[a] == -1 {
            r[a] = r[a].add(ji);
        }
        if boundary[b] == -1 {
            r[b] = r[b].sub(ji);
        }
    }

    let mut done = vec![false; n];
    let mut used = vec![false; m];
    let mut d = Iv64::ZERO;
    for &node in &forest.postorder {
        if node >= n || done[node] || boundary[node] != -1 {
            return Err(FluxError::InvalidConfig(
                "invalid vertex or duplicate entry in spanning forest postorder",
            ));
        }
        let Some(ed) = forest.parent_edge[node] else {
            return Err(FluxError::InvalidConfig(
                "interior vertex has no parent edge in spanning forest",
            ));
        };
        if ed >= m || used[ed] {
            return Err(FluxError::InvalidConfig(
                "spanning forest parent edge out of range or reused",
            ));
        }
        let parent = if u[ed] == node {
            if compute_dual {
                corr[ed] = r[node];
            }
            v[ed]
        } else if v[ed] == node {
            if compute_dual {
                corr[ed] = r[node].neg();
            }
            u[ed]
        } else {
            return Err(FluxError::InvalidConfig(
                "spanning forest parent edge is not incident to vertex",
            ));
        };
        if done[parent] {
            return Err(FluxError::InvalidConfig(
                "spanning forest postorder visits parent before child",
            ));
        }
        used[ed] = true;
        done[node] = true;
        if boundary[parent] == -1 {
            r[parent] = r[parent].add(r[node]);
        }
        d = d.add(r[node].square().div_pos(c[ed]));
    }
    for i in 0..n {
        if boundary[i] == -1 && !done[i] {
            return Err(FluxError::InvalidConfig(
                "spanning forest omitted an interior vertex",
            ));
        }
    }

    let mut t = Iv64::ZERO;
    let mut f = Iv64::ZERO;
    if compute_dual {
        for i in 0..m {
            let flow = j_arr[i].sub(corr[i]);
            f = f.add(flow.square().div_pos(c[i]));
            if boundary[u[i]] == 1 {
                t = t.add(flow);
            }
            if boundary[v[i]] == 1 {
                t = t.sub(flow);
            }
        }
    }

    if !(e.good() && d.good() && t.good() && f.good()) {
        return Err(FluxError::NonFinite("capacity_bracket_f64 intermediate"));
    }
    let mut lo = (e.lo - d.hi).next_down().max(0.0);
    let mut thomson_lo = 0.0_f64;
    if f.hi > 0.0 {
        let t2 = t.square();
        if !t2.good() {
            return Err(FluxError::NonFinite("Thomson flux squared"));
        }
        let lower = t2.div_pos(f.hi);
        if !lower.good() {
            return Err(FluxError::NonFinite("Thomson lower bound"));
        }
        thomson_lo = lower.lo.max(0.0);
        lo = lo.max(thomson_lo);
    }
    let hi = e.hi;
    if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
        return Err(FluxError::NonFinite("capacity_bracket_f64 output"));
    }
    Ok(CapacityBracket {
        lo: lo.max(0.0),
        hi,
        thomson_lo,
        dual_defect_hi: d.hi,
    })
}

/// High-precision 113-bit outward complementary Dirichlet / Thomson capacity
/// enclosure, preventing binary64 rounding width dominance and intermediate
/// underflow/overflow on deep ladders or stiff networks.
#[allow(clippy::too_many_arguments)]
pub fn capacity_bracket_wide(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    h: &[f64],
    boundary: &[i8],
    forest: &SpanningForest,
    compute_dual: bool,
) -> Result<CapacityBracket, FluxError> {
    let n_int = validate_graph(n, u, v, c, boundary)?;
    let m = u.len();
    if h.len() != n {
        return Err(FluxError::Shape {
            expected: n,
            got: h.len(),
            context: "trial potential vector h",
        });
    }
    if forest.parent_edge.len() != n || forest.postorder.len() != n_int {
        return Err(FluxError::InvalidConfig(
            "spanning forest dimensions do not match graph",
        ));
    }
    for i in 0..n {
        if !h[i].is_finite() {
            return Err(FluxError::NonFinite("trial potential h"));
        }
        if boundary[i] >= 0 && h[i] != f64::from(boundary[i]) {
            return Err(FluxError::InvalidConfig(
                "trial potential h does not match boundary labels",
            ));
        }
    }

    let cw: Vec<WideFloat> = c.iter().map(|&x| WideFloat::from_f64(x)).collect();
    let hw: Vec<WideFloat> = h.iter().map(|&x| WideFloat::from_f64(x)).collect();

    let mut j_arr = if compute_dual {
        vec![WideIv::ZERO; m]
    } else {
        Vec::new()
    };
    let mut corr = if compute_dual {
        vec![WideIv::ZERO; m]
    } else {
        Vec::new()
    };
    let mut r = vec![WideIv::ZERO; n];
    let mut e = WideIv::ZERO;

    for i in 0..m {
        let a = u[i];
        let b = v[i];
        let delta = WideIv::point(hw[a]).sub(WideIv::point(hw[b]));
        e = e.add(delta.square().mul_pos(cw[i]));
        let ji = delta.mul_pos(cw[i]);
        if compute_dual {
            j_arr[i] = ji;
        }
        if boundary[a] == -1 {
            r[a] = r[a].add(ji);
        }
        if boundary[b] == -1 {
            r[b] = r[b].sub(ji);
        }
    }

    let mut done = vec![false; n];
    let mut used = vec![false; m];
    let mut d = WideIv::ZERO;
    for &node in &forest.postorder {
        if node >= n || done[node] || boundary[node] != -1 {
            return Err(FluxError::InvalidConfig(
                "invalid vertex or duplicate entry in spanning forest postorder",
            ));
        }
        let Some(ed) = forest.parent_edge[node] else {
            return Err(FluxError::InvalidConfig(
                "interior vertex has no parent edge in spanning forest",
            ));
        };
        if ed >= m || used[ed] {
            return Err(FluxError::InvalidConfig(
                "spanning forest parent edge out of range or reused",
            ));
        }
        let parent = if u[ed] == node {
            if compute_dual {
                corr[ed] = r[node];
            }
            v[ed]
        } else if v[ed] == node {
            if compute_dual {
                corr[ed] = r[node].neg();
            }
            u[ed]
        } else {
            return Err(FluxError::InvalidConfig(
                "spanning forest parent edge is not incident to vertex",
            ));
        };
        if done[parent] {
            return Err(FluxError::InvalidConfig(
                "spanning forest postorder visits parent before child",
            ));
        }
        used[ed] = true;
        done[node] = true;
        if boundary[parent] == -1 {
            r[parent] = r[parent].add(r[node]);
        }
        d = d.add(r[node].square().div_pos(cw[ed]));
    }
    for i in 0..n {
        if boundary[i] == -1 && !done[i] {
            return Err(FluxError::InvalidConfig(
                "spanning forest omitted an interior vertex",
            ));
        }
    }

    let mut t = WideIv::ZERO;
    let mut f = WideIv::ZERO;
    if compute_dual {
        for i in 0..m {
            let flow = j_arr[i].sub(corr[i]);
            f = f.add(flow.square().div_pos(cw[i]));
            if boundary[u[i]] == 1 {
                t = t.add(flow);
            }
            if boundary[v[i]] == 1 {
                t = t.sub(flow);
            }
        }
    }

    let mut lower =
        e.lo.add_directed(d.hi.neg(), false)
            .max_val(WideFloat::ZERO);
    let mut thomson_lo = 0.0_f64;
    if f.hi.is_positive() {
        let t2 = t.square();
        let th = t2.div_pos(f.hi);
        thomson_lo = th.lo.to_f64_directed(false).max(0.0);
        lower = lower.max_val(th.lo);
    }
    let lo = lower.to_f64_directed(false).max(0.0);
    let hi = e.hi.to_f64_directed(true);
    let dual_defect_hi = d.hi.to_f64_directed(true);
    if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
        return Err(FluxError::NonFinite("capacity_bracket_wide output"));
    }
    Ok(CapacityBracket {
        lo,
        hi,
        thomson_lo,
        dual_defect_hi,
    })
}

fn laplacian_matvec(
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
    x: &[f64],
    y: &mut [f64],
) {
    y.fill(0.0);
    for i in 0..u.len() {
        let a = u[i];
        let b = v[i];
        let flux = c[i] * (x[a] - x[b]);
        if boundary[a] == -1 {
            y[a] += flux;
        }
        if boundary[b] == -1 {
            y[b] -= flux;
        }
    }
}

fn apply_tree_precond(
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
    forest: &SpanningForest,
    r: &[f64],
    z: &mut [f64],
) {
    z.copy_from_slice(r);
    for &node in &forest.postorder {
        let ed = forest.parent_edge[node].unwrap();
        let parent = u[ed] + v[ed] - node;
        if boundary[parent] == -1 {
            z[parent] += z[node];
        }
    }
    for &node in forest.postorder.iter().rev() {
        let ed = forest.parent_edge[node].unwrap();
        let parent = u[ed] + v[ed] - node;
        z[node] /= c[ed];
        if boundary[parent] == -1 {
            z[node] += z[parent];
        }
    }
}

fn tree_energy_proxy(
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
    forest: &SpanningForest,
    r: &[f64],
    tz: &mut [f64],
) -> f64 {
    tz.copy_from_slice(r);
    let mut d = 0.0_f64;
    for &node in &forest.postorder {
        let ed = forest.parent_edge[node].unwrap();
        let parent = u[ed] + v[ed] - node;
        d += (tz[node] / c[ed]) * tz[node];
        if boundary[parent] == -1 {
            tz[parent] += tz[node];
        }
    }
    d
}

/// Goal-driven preconditioned conjugate gradient solver with certified
/// complementary Dirichlet / Thomson stopping.
///
/// Updates the trial potential `h` in place (boundary entries remain exact)
/// and stops only when an outward bracket ([`capacity_bracket_f64`] or
/// [`capacity_bracket_wide`] fallback) rigorously achieves
/// `(hi - lo)_up <= (rel_tol * lo)_down`, or when `config.max_iters` is reached.
#[allow(clippy::too_many_arguments)]
pub fn solve_capacity_pcg(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
    forest: &SpanningForest,
    h: &mut [f64],
    config: &CapacityPcgConfig,
) -> Result<CapacitySolveResult, FluxError> {
    if !(config.rel_tol > 0.0 && config.rel_tol.is_finite()) {
        return Err(FluxError::InvalidConfig(
            "rel_tol must be finite and strictly positive",
        ));
    }

    // Initial check validates graph, forest, and boundary entries of h before any array access.
    let mut bracket = capacity_bracket_f64(n, u, v, c, h, boundary, forest, false)?;
    let mut checks = 1_usize;
    if bracket.relative_ok(config.rel_tol) {
        return Ok(CapacitySolveResult {
            bracket,
            iterations: 0,
            checks,
            certified: true,
        });
    }

    let mut scale = if bracket.lo > 0.0 {
        bracket.lo
    } else {
        bracket.hi
    };
    let mut trigger = config.rel_tol * scale;

    let mut diag = vec![0.0_f64; n];
    for i in 0..u.len() {
        diag[u[i]] += c[i];
        diag[v[i]] += c[i];
    }
    for i in 0..n {
        if boundary[i] >= 0 || diag[i] == 0.0 {
            diag[i] = 1.0;
        }
    }

    let mut r = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];
    let mut p = vec![0.0_f64; n];
    let mut ap = vec![0.0_f64; n];
    let mut tz = vec![0.0_f64; n];

    laplacian_matvec(u, v, c, boundary, h, &mut r);
    for entry in &mut r {
        *entry = -*entry;
    }
    match config.preconditioner {
        CapacityPreconditioner::SpanningTree => {
            apply_tree_precond(u, v, c, boundary, forest, &r, &mut z);
        }
        CapacityPreconditioner::Jacobi => {
            for i in 0..n {
                z[i] = r[i] / diag[i];
            }
        }
    }
    p.copy_from_slice(&z);
    let mut rho: f64 = r.iter().zip(&z).map(|(&a, &b)| a * b).sum();
    let mut iterations = 0_usize;

    for it in 0..=config.max_iters {
        iterations = it;
        let stop_due_to_state = it == config.max_iters || !rho.is_finite() || rho <= 0.0;
        let mut check_now = it > 0 && stop_due_to_state;
        let mut proxy = 0.0_f64;
        if config.check_period > 0 {
            if it > 0 && it % config.check_period == 0 {
                check_now = true;
            }
        } else if it > 0 {
            proxy = match config.preconditioner {
                CapacityPreconditioner::SpanningTree => rho,
                CapacityPreconditioner::Jacobi => {
                    tree_energy_proxy(u, v, c, boundary, forest, &r, &mut tz)
                }
            };
            if proxy <= trigger {
                check_now = true;
            }
        }

        if check_now {
            if let Ok(br) = capacity_bracket_f64(n, u, v, c, h, boundary, forest, false) {
                bracket = br;
                checks += 1;
                if bracket.relative_ok(config.rel_tol) {
                    return Ok(CapacitySolveResult {
                        bracket,
                        iterations,
                        checks,
                        certified: true,
                    });
                }
                if config.check_period == 0 {
                    if bracket.lo > 0.0
                        && bracket.dual_defect_hi <= config.rel_tol * bracket.lo
                        && let Ok(wide_br) =
                            capacity_bracket_wide(n, u, v, c, h, boundary, forest, true)
                    {
                        bracket = wide_br;
                        checks += 1;
                        if bracket.relative_ok(config.rel_tol) {
                            return Ok(CapacitySolveResult {
                                bracket,
                                iterations,
                                checks,
                                certified: true,
                            });
                        }
                    }
                    scale = if bracket.lo > 0.0 {
                        bracket.lo
                    } else {
                        bracket.hi
                    };
                    trigger = (config.rel_tol * scale).min(0.5 * proxy.max(0.0));
                }
            } else {
                checks += 1;
            }
            if stop_due_to_state {
                break;
            }
        }
        if stop_due_to_state {
            break;
        }

        laplacian_matvec(u, v, c, boundary, &p, &mut ap);
        let den: f64 = p.iter().zip(&ap).map(|(&a, &b)| a * b).sum();
        if !(den > 0.0 && den.is_finite()) {
            break;
        }
        let alpha = rho / den;
        for i in 0..n {
            if boundary[i] == -1 {
                h[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
        }
        match config.preconditioner {
            CapacityPreconditioner::SpanningTree => {
                apply_tree_precond(u, v, c, boundary, forest, &r, &mut z);
            }
            CapacityPreconditioner::Jacobi => {
                for i in 0..n {
                    z[i] = r[i] / diag[i];
                }
            }
        }
        let old = rho;
        rho = r.iter().zip(&z).map(|(&a, &b)| a * b).sum();
        if old == 0.0 {
            break;
        }
        let beta = rho / old;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }

    // Final high-precision dual bracket.
    if let Ok(wide_br) = capacity_bracket_wide(n, u, v, c, h, boundary, forest, true) {
        bracket = wide_br;
        checks += 1;
    }
    let certified = bracket.relative_ok(config.rel_tol);
    Ok(CapacitySolveResult {
        bracket,
        iterations,
        checks,
        certified,
    })
}

/// Subtraction-free minimum-degree star-mesh elimination with an output-relative
/// Rayleigh monotonicity rounding ledger.
///
/// Stores all edge conductances in binary64 while tracking a single scalar
/// multiplicative rounding budget instead of propagating correlated intervals
/// across fill-in denominators. When `mixed_pivot` is `true`, each vertex
/// pivot sum `s_k = sum_j c_{kj}` is accumulated in 113-bit [`WideFloat`] and
/// charged against the narrow/wide joint budget
/// `(m + 4 * n_elim) * u_64 + sum(d_k - 1) * u_128`.
///
/// Refuses with [`FluxError::NonFinite`] if any intermediate leaves the strict
/// positive normal range (`val > f64::MIN_POSITIVE && val.is_normal()`) or if
/// the accumulated budget approaches unity.
pub fn star_mesh_capacity_ledger(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
    mixed_pivot: bool,
) -> Result<StarMeshCapacity, FluxError> {
    check_gradual_underflow()?;
    validate_graph(n, u, v, c, boundary)?;

    let strictly_normal = |x: f64| x.is_normal() && x > f64::MIN_POSITIVE;
    let vertex = |i: usize| {
        if boundary[i] < 0 {
            i
        } else {
            n + (boundary[i] as usize)
        }
    };

    let mut g: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n + 2];
    let mut narrow_work = 0_u64;
    let mut wide_work = 0_u64;
    let mut fill_updates = 0_u64;

    for i in 0..u.len() {
        let a = vertex(u[i]);
        let b = vertex(v[i]);
        if a == b {
            continue;
        }
        let prev = g[a].get(&b).copied().unwrap_or(0.0);
        let val = prev + c[i];
        if !strictly_normal(val) {
            return Err(FluxError::NonFinite(
                "star-mesh initial parallel-edge conductance left strict normal range",
            ));
        }
        g[a].insert(b, val);
        g[b].insert(a, val);
        narrow_work = narrow_work.saturating_add(1);
    }

    let mut queue: BTreeSet<(usize, usize)> = BTreeSet::new();
    for i in 0..n {
        if boundary[i] < 0 {
            queue.insert((g[i].len(), i));
        }
    }

    while let Some((_, k)) = queue.pop_first() {
        if g[k].is_empty() {
            return Err(FluxError::NotConnected {
                context: "interior vertex in star_mesh_capacity_ledger",
                parts: 2,
            });
        }
        let nbrs: Vec<(usize, f64)> = g[k].iter().map(|(&j, &w)| (j, w)).collect();
        let deg = nbrs.len();

        let pivot = if mixed_pivot {
            let mut wp = WideFloat::ZERO;
            for &(_, w) in &nbrs {
                wp = wp.add_directed(WideFloat::from_f64(w), false);
            }
            let p_lo = wp.to_f64_directed(false);
            let p_hi = wp.to_f64_directed(true);
            // Nearest conversion lies between p_lo and p_hi; pick p_hi if finite and normal.
            let p = 0.5 * (p_lo + p_hi);
            if !strictly_normal(p) {
                return Err(FluxError::NonFinite(
                    "star-mesh mixed pivot left strict normal range",
                ));
            }
            narrow_work = narrow_work.saturating_add(4);
            wide_work = wide_work.saturating_add((deg.saturating_sub(1)) as u64);
            p
        } else {
            let mut p = 0.0_f64;
            for &(_, w) in &nbrs {
                p += w;
            }
            if !strictly_normal(p) {
                return Err(FluxError::NonFinite(
                    "star-mesh pivot left strict normal range",
                ));
            }
            narrow_work = narrow_work.saturating_add((deg + 2) as u64);
            p
        };

        for &(i, _) in &nbrs {
            if i < n {
                queue.remove(&(g[i].len(), i));
            }
            g[i].remove(&k);
        }

        for i in 0..deg {
            let (ui, wi) = nbrs[i];
            let ratio = wi / pivot;
            if !strictly_normal(ratio) {
                return Err(FluxError::NonFinite(
                    "star-mesh ratio left strict normal range",
                ));
            }
            for &(vj, wj) in &nbrs[(i + 1)..] {
                let prod = ratio * wj;
                if !strictly_normal(prod) {
                    return Err(FluxError::NonFinite(
                        "star-mesh fill product left strict normal range",
                    ));
                }
                let prev = g[ui].get(&vj).copied().unwrap_or(0.0);
                let val = prev + prod;
                if !strictly_normal(val) {
                    return Err(FluxError::NonFinite(
                        "star-mesh fill sum left strict normal range",
                    ));
                }
                g[ui].insert(vj, val);
                g[vj].insert(ui, val);
                fill_updates = fill_updates.saturating_add(1);
            }
        }

        for &(i, _) in &nbrs {
            if i < n {
                queue.insert((g[i].len(), i));
            }
        }
        g[k].clear();
    }

    let x = g[n].get(&(n + 1)).copied().unwrap_or(0.0);
    if !strictly_normal(x) {
        return Err(FluxError::NonFinite(
            "star-mesh reduced terminal conductance left strict normal range",
        ));
    }
    if narrow_work > (1_u64 << 52) || wide_work > (1_u64 << 52) {
        return Err(FluxError::NonFinite(
            "star-mesh rounding budget exceeded exact integer representation",
        ));
    }

    let u64_half = 0.5 * f64::EPSILON; // 2^-53
    let r = if mixed_pivot {
        // u128 = 2^-113 = 2^-60 * u64. Charge wide_work * 2^-113 + narrow_work * 2^-53 outwardly.
        let narrow_term = WideFloat::from_f64((narrow_work as f64) * u64_half);
        // wide_work * 2^-113 exactly represented by shifting exponent of wide_work by -113.
        let wide_term = if wide_work == 0 {
            WideFloat::ZERO
        } else {
            let wf = WideFloat::from_f64(wide_work as f64);
            WideFloat {
                neg: false,
                sig: wf.sig,
                exp: wf.exp - 113,
            }
        };
        let r_wide = narrow_term.add_directed(wide_term, true);
        r_wide.to_f64_directed(true)
    } else {
        ((narrow_work as f64) * u64_half).next_up()
    };

    if !(r < 1.0 && r.is_finite()) {
        return Err(FluxError::NonFinite(
            "star-mesh relative rounding budget is not below 1",
        ));
    }
    let fac = (1.0 - r).next_down();
    if fac.is_nan() || fac <= 0.0 {
        return Err(FluxError::NonFinite("star-mesh safety factor underflowed"));
    }
    let lo = (x * fac).next_down().max(0.0);
    let hi = (x / fac).next_up();
    if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
        return Err(FluxError::NonFinite("star-mesh output interval"));
    }
    Ok(StarMeshCapacity {
        lo,
        hi,
        fill_updates,
        narrow_work,
        wide_work,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_and_parallel_network_exact_capacity() {
        // 0 (high) --(2)-- 1 (int) --(3)-- 2 (low), plus parallel (0, 2) of conductance 0.5.
        // Exact capacity = (2*3)/(2+3) + 0.5 = 1.2 + 0.5 = 1.7.
        let u = [0, 1, 0];
        let v = [1, 2, 2];
        let c = [2.0, 3.0, 0.5];
        let b = [1_i8, -1, 0];
        let forest = shortest_resistance_forest(3, &u, &v, &c, &b).expect("forest");
        let mut h = [1.0, 0.0, 0.0];
        let res = solve_capacity_pcg(
            3,
            &u,
            &v,
            &c,
            &b,
            &forest,
            &mut h,
            &CapacityPcgConfig::default(),
        )
        .expect("pcg");
        assert!(res.certified);
        assert!(res.bracket.lo <= 1.7 && 1.7 <= res.bracket.hi);

        for mixed in [false, true] {
            let sm = star_mesh_capacity_ledger(3, &u, &v, &c, &b, mixed).expect("star-mesh");
            assert!(sm.lo <= 1.7 && 1.7 <= sm.hi);
        }
    }

    #[test]
    fn cyclic_wheatstone_network_matches_pcg_and_ledgers() {
        // 0 (high), 1 (int), 2 (int), 3 (low) with bridge edge (1, 2).
        // Conductances: (0,1)=2, (0,2)=3, (1,2)=5, (1,3)=7, (2,3)=11.
        // Interior system: 14*v1 - 5*v2 = 2, -5*v1 + 19*v2 = 3 => det = 241,
        // v1 = 53/241, v2 = 52/241 => exact effective conductance = 943 / 241.
        let exact = 943.0 / 241.0;
        let u = [0, 0, 1, 1, 2];
        let v = [1, 2, 2, 3, 3];
        let c = [2.0, 3.0, 5.0, 7.0, 11.0];
        let b = [1_i8, -1, -1, 0];
        let forest = shortest_resistance_forest(4, &u, &v, &c, &b).expect("forest");

        for precond in [
            CapacityPreconditioner::Jacobi,
            CapacityPreconditioner::SpanningTree,
        ] {
            let mut h = [1.0, 0.5, 0.5, 0.0];
            let cfg = CapacityPcgConfig::default().with_preconditioner(precond);
            let res = solve_capacity_pcg(4, &u, &v, &c, &b, &forest, &mut h, &cfg).expect("pcg");
            assert!(res.certified);
            assert!(res.bracket.lo <= exact && exact <= res.bracket.hi);
        }

        let wide = capacity_bracket_wide(4, &u, &v, &c, &[1.0, 0.25, 0.75, 0.0], &b, &forest, true)
            .expect("wide");
        assert!(wide.lo <= exact && exact <= wide.hi);

        for mixed in [false, true] {
            let sm = star_mesh_capacity_ledger(4, &u, &v, &c, &b, mixed).expect("ledger");
            assert!(sm.lo <= exact && exact <= sm.hi);
        }
    }

    #[test]
    fn thomson_dual_recovers_positive_lower_bound_on_bad_trial() {
        // 0 (high) --(1)-- 1 (int) --(1)-- 2 (low), exact C = 0.5.
        // Bad trial h = [1, 10, 0] makes basic E - D negative, while Thomson T^2 / F > 0!
        let u = [0, 1];
        let v = [1, 2];
        let c = [1.0, 1.0];
        let b = [1_i8, -1, 0];
        let forest = shortest_resistance_forest(3, &u, &v, &c, &b).expect("forest");
        let h = [1.0, 10.0, 0.0];
        let basic = capacity_bracket_f64(3, &u, &v, &c, &h, &b, &forest, false).expect("basic");
        let dual = capacity_bracket_f64(3, &u, &v, &c, &h, &b, &forest, true).expect("dual");
        assert_eq!(basic.lo, 0.0);
        assert!(dual.thomson_lo > 0.0);
        assert!(dual.lo > 0.0 && dual.lo <= 0.5 && 0.5 <= dual.hi);
    }

    #[test]
    fn wide_bracket_certifies_deep_25_link_ladder_where_f64_flux_vanishes() {
        // Deep 25-link series chain with conductance 1e-3 per link? Even simpler:
        // geometric conductances 1, 1e-3, 1e-6, ..., 1e-72 (25 edges, 26 vertices).
        // Exact capacity = 1 / sum_{k=0..24} 10^{3k} = (1 - 10^-3) / (10^72 - 10^-3) ~ 9.99e-73.
        let links = 25_usize;
        let n = links + 1;
        let mut u = Vec::with_capacity(links);
        let mut v = Vec::with_capacity(links);
        let mut c = Vec::with_capacity(links);
        let mut b = vec![-1_i8; n];
        b[0] = 1;
        b[n - 1] = 0;
        let mut r_total = 0.0_f64;
        for k in 0..links {
            u.push(k);
            v.push(k + 1);
            let ck = 10.0_f64.powi(-3 * (k as i32));
            c.push(ck);
            r_total += 1.0 / ck;
        }
        let exact_approx = 1.0 / r_total;
        let forest = shortest_resistance_forest(n, &u, &v, &c, &b).expect("forest");
        // Exact harmonic potential along a series chain.
        let mut h = vec![0.0_f64; n];
        h[0] = 1.0;
        let mut r_rem = r_total;
        for k in 0..links {
            r_rem -= 1.0 / c[k];
            h[k + 1] = if k + 1 == links { 0.0 } else { r_rem / r_total };
        }
        let wide = capacity_bracket_wide(n, &u, &v, &c, &h, &b, &forest, true).expect("wide");
        assert!(wide.lo > 0.0 && wide.hi.is_finite());
        assert!(
            wide.relative_width() < 1.0e-12,
            "wide width too large: {}",
            wide.relative_width()
        );
        let rel_err = (0.5 * (wide.lo + wide.hi) - exact_approx).abs() / exact_approx;
        assert!(rel_err < 1.0e-12);
    }

    #[test]
    fn invalid_inputs_and_disconnected_forest_are_refused() {
        // Disconnected interior vertex 2.
        let u = [0];
        let v = [1];
        let c = [1.0];
        let b = [1_i8, 0, -1];
        assert!(shortest_resistance_forest(3, &u, &v, &c, &b).is_err());

        // Boundary potential mismatch refused.
        let forest = shortest_resistance_forest(2, &[0], &[1], &[1.0], &[1, 0]).unwrap();
        assert!(
            capacity_bracket_f64(2, &[0], &[1], &[1.0], &[0.9, 0.0], &[1, 0], &forest, false)
                .is_err()
        );
    }
}
