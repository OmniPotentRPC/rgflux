//! Typed errors shared across rare-event kinetics estimators and dynamics engines.

use thiserror::Error;

/// Error returned by kinetics estimators, statistical diagnostics, and dynamics engines.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum FluxError {
    /// An input slice, trajectory collection, or coordinate vector was empty.
    #[error("empty input: {0}")]
    EmptyInput(&'static str),

    /// No reactive-flux trajectory had a strictly positive initial normal velocity.
    #[error("reactive-flux ensemble contains no positive-flux trajectories")]
    NoPositiveFlux,

    /// The candidate plateau window failed the stationarity diagnostic.
    #[error(
        "non-stationary plateau: |z| = {z_score:.4} exceeds limit {max_z_score:.4} (drift slope {drift_slope:.4e})"
    )]
    NonStationaryPlateau {
        /// Observed two-window stationarity z-score on the plateau window.
        z_score: f64,
        /// Configured maximum allowed stationarity z-score.
        max_z_score: f64,
        /// Ordinary-least-squares per-step linear drift slope across the window.
        drift_slope: f64,
    },

    /// Sample series was too short to resolve its slow autocorrelation mode.
    #[error(
        "unresolved correlation time: tau_int = {tau_int:.2} gives n_eff = {n_eff:.2} over {n_samples} samples (need at least {min_effective_samples:.1} effective samples; {reason}); record more samples until the blocking curve plateaus, raising HyperplaneConfig::sample_steps or PafiConfig::sample_steps, or set StatsConfig::batch_size"
    )]
    UnresolvedCorrelation {
        /// Estimated integrated autocorrelation time `tau_int` (`g = 2 * tau_int`).
        tau_int: f64,
        /// Estimated effective sample size `n_eff = n_samples / (2 * tau_int)`.
        n_eff: f64,
        /// Total number of observations in the series.
        n_samples: usize,
        /// Minimum effective sample count required to report a standard error.
        min_effective_samples: f64,
        /// Why the correlation-time test refused to report a standard error.
        reason: &'static str,
    },

    /// Array or trajectory dimensions did not agree.
    #[error("shape mismatch in {context}: expected {expected}, got {got}")]
    Shape {
        /// Expected length.
        expected: usize,
        /// Observed length.
        got: usize,
        /// Context naming the mismatched quantity.
        context: &'static str,
    },

    /// A floating-point input or intermediate quantity was NaN or infinite.
    #[error("non-finite value in {0}")]
    NonFinite(&'static str),

    /// A configuration field or physical parameter violated its domain invariant.
    #[error("invalid configuration: {0}")]
    InvalidConfig(&'static str),

    /// A numerically probed Cartesian translation could not be classified.
    #[error(
        "PAFI reactant translation probe is ambiguous on the {axis} axis by {ambiguity:.4e}: response {response:.4e}, finite-difference uncertainty {uncertainty:.4e}, roundoff floor {roundoff_floor:.4e}; set PafiConfig::translation_invariance explicitly"
    )]
    AmbiguousTranslationMode {
        /// Cartesian axis (`"x"`, `"y"`, or `"z"`).
        axis: &'static str,
        /// Norm of the estimated mass-weighted Hessian response.
        response: f64,
        /// Estimated truncation uncertainty of that response.
        uncertainty: f64,
        /// Estimated floating-point roundoff floor.
        roundoff_floor: f64,
        /// Width by which the response uncertainty interval overlaps the floor.
        ambiguity: f64,
    },

    /// A holonomic hyperplane constraint residual exceeded its numerical tolerance.
    #[error(
        "holonomic hyperplane constraint residual {residual:.4e} exceeds tolerance {tolerance:.4e}"
    )]
    ConstraintViolation {
        /// Observed relative residual `|n · x - c| / (1 + |c| + ||x||_2)`.
        residual: f64,
        /// Configured or machine-derived relative tolerance.
        tolerance: f64,
    },

    /// A reactant minimum did not meet its physical force tolerance.
    #[error(
        "reactant minimum is not relaxed: max force component {fmax:.4e} exceeds tolerance {tolerance:.4e}"
    )]
    ReactantNotRelaxed {
        /// Measured or declared largest absolute force component `max_i |F_i|`.
        fmax: f64,
        /// Configured force tolerance.
        tolerance: f64,
    },

    /// A PAFI reaction path failed the locality guard before or during sampling.
    #[error("PAFI path is not local ({kind}): {detail}")]
    NonLocalPath {
        /// Which locality check refused the path (`"path_length"`, `"label_permutation"`, or `"in_plane_drift"`).
        kind: &'static str,
        /// Diagnostic reporting the offending atom, plane, or excursion ratio.
        detail: String,
    },

    /// Dividing-surface velocity rejection sampling exhausted its redraw budget.
    #[error("dividing-surface velocity rejection exceeded {max_attempts} attempts")]
    SurfaceRejection {
        /// Maximum redraw attempts configured for the dividing surface.
        max_attempts: usize,
    },

    /// Evaluating a potential energy surface or force callback failed.
    #[error("surface evaluation failed: {0}")]
    Surface(String),

    /// The engine has no mode for the requested dynamics, for example
    /// unconstrained Langevin or constrained NVE steps of `LammpcEngine`.
    #[error("dynamics backend unavailable: {0}")]
    BackendUnavailable(&'static str),

    /// Error returned by the optional lammpc C ABI backend.
    #[error("lammpc backend error: {0}")]
    Lammpc(String),

    /// A lammpc configuration field could inject another command or hide text.
    #[error("unsafe LAMMPS command text in {field}")]
    InvalidLammpcCommand {
        /// Configuration field containing a NUL, newline, carriage return,
        /// semicolon, non-ASCII text, or other rejected command syntax.
        field: &'static str,
    },

    /// A lammpc setup line mentions a forbidden LAMMPS directive.
    #[error("forbidden LAMMPS directive `{directive}` in {field}")]
    ForbiddenLammpcDirective {
        /// Configuration field containing the directive.
        field: &'static str,
        /// Forbidden word found in the line.
        directive: &'static str,
    },

    /// A transition edge of a rate network is not usable.
    #[error("rate edge {index} ({from} -> {to}): {reason}")]
    InvalidEdge {
        /// Position of the edge in the input.
        index: usize,
        /// Source state of the edge.
        from: usize,
        /// Target state of the edge.
        to: usize,
        /// Which requirement it violates.
        reason: &'static str,
    },

    /// A network quantity needs one connected part and found another number.
    #[error("{context}: the network splits into {parts} parts and needs exactly one")]
    NotConnected {
        /// Quantity or data that needs the connection.
        context: &'static str,
        /// Number of parts found.
        parts: usize,
    },

    /// An iteration stopped before it reached its tolerance.
    #[error("no convergence: {0}")]
    NotConverged(&'static str),

    /// A public entry point that is not yet implemented was called.
    ///
    /// No entry point of this version returns it. The variant stays so that
    /// code which matches it keeps compiling.
    #[error("not yet implemented: {0}")]
    Unimplemented(&'static str),
}

impl From<rgsaddle::SaddleError> for FluxError {
    fn from(err: rgsaddle::SaddleError) -> Self {
        Self::Surface(err.to_string())
    }
}
