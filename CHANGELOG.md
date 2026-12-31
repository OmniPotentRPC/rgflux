# Changelog

All notable changes to `rgflux` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- towncrier release notes start -->

## [4.1.0] - 2026-12-31

### Changed

- The crate now pins `rgsafemath-core` 0.25 and routes certified elementary math and `ReproAcc` prefactor reductions through its 0.25 kernels.
- `rgflux::solid_prefactor` is the module `rgsaddle::solid_prefactor`. Callers keep the same paths. The types are the types defined by `rgsaddle`.

### Developer

- The `policy` check names the two old versions of `bench/pafi/results.json` over 1 MiB in `.github/large-blobs.txt`. A new large file is still refused.


## [4.0.0] - 2026-12-31

### Breaking

- The default =preconditioner= of =CapacityPcgConfig= is =SpanningTree= instead of =Jacobi=. The defaults now also reach =rel_tol= on networks whose conductances span many orders of magnitude, where =Jacobi= could end with =certified= set to =false=. The bounds hold with either, and certified results agree within the same =rel_tol=, but their last digits, =iterations= and =checks= differ. To keep the old default, call =.with_preconditioner(CapacityPreconditioner::Jacobi)=. It can be faster on dense graphs and on large networks with conductances of similar size.
- rgflux now uses rgsaddle 4, rgmin 2.3.4, eindir-core 0.8, minimage 0.4, rgpot-core 4.1 and rgconf 0.10, and needs Rust 1.91.1. Its functions take and return types of these crates, among them =PointSurface=, =Hyperplane= and =Cell=, so a program that names any of them needs these versions too. A program that uses rgflux with its feature =rgpot= together with rgmin 2.3 or later links again, and =EindirSurface= takes the objectives of that rgmin. An objective built with eindir-core 0.6 no longer fits =EindirSurface=, and a potential of rgpot-core 3 no longer fits =RgpotSurface=.

### Developer

- =bench/pafi/analyze.py= writes =results.json= with an indent of 1, which keeps the file below 1 MiB with the same data.
- CI runs =tests/ring_pafi.rs= in a release build. Its test =bead_study_tracks_the_partition_function= is compiled only without debug assertions, so no job ran it before.
- The =public-api-docs= job fetches the rgpot sources with =ci/fetch_rgpot_cpp.sh= before it builds the inventory.
- The =rustdoc= docs task fetches the rgpot sources with =ci/fetch_rgpot_cpp.sh= before it runs =cargo doc=.
- The PAFI benchmark has a =Cargo.toml= beside its =Cargo.lock=, so the weekly dependency check covers both and =cargo build= replaces =build_native.py=. =serde_json= moves to 1.0.157, which closes three advisories.
- The PAFI zero-width reactant-partition test runs only with =pafi-python=, the feature that builds =pafi-dimer-coverage=.
  The EAM table test names the element type of its zero force array, so the library tests compile with every feature.
  The documentation build copies rustdoc from =CARGO_TARGET_DIR= when that variable is set.
- The dependency pin check accepts only one copy of =rgsafemath-core= and =eindir-core=, which rgsaddle 4 and rgmin 2.4 share. It lets linkcell 0.9 and minimage 0.3, which rgpot-core 4.1 uses inside, stand beside the current releases, and refuses any other second copy of the two.
- The dependency pin check now has unit tests for a rejected =[patch]= table.
- The docs environment uses Python 3.12 through 3.15, which PyO3 0.29 can build against.
  The retained reactant-partition error text in the PAFI coverage gates is compiled only with =pafi-python=.
- The public API list in =docs/orgmode/reference.org= has the network capacity items of 3.2.0.
- The reference, the how-to guide and the explanation cover the network capacity functions, with two examples that run in the tests.
- The rgpot howto includes the copper table surface and its gradient from =examples/cu_vacancy_adaptive.rs= again.
- The rustdoc of =md_session= and =rate= names items of rgpot-core and rgsaddle without a link.
  Those links pointed at crates that the rgflux documentation does not build.

### Fixed

- =solve_capacity_pcg= no longer stops short of =rel_tol= because its updated residual has drifted from the residual of =h=. It compares the two when the bounds miss the tolerance, and starts again from the residual of =h= if they differ. Those iterations count towards =max_iters=. Before, it could end with =certified= set to =false= on groups of states with weak links between them, although a second call from the returned =h= met the tolerance.


## [3.2.0] - 2026-12-30

### Security

- The =pafi-python= feature builds against PyO3 0.29, which fixes RUSTSEC-2026-0176 and RUSTSEC-2026-0177.

### Added

- =HyperplaneConstraint= gains =orthogonal_to=, =orthogonal_rate=, =orthonormal_basis= and =project_out=, and =RigidPlane= keeps a plane together with the rigid directions it drops.
  =uniform_translations= builds the three uniform translations of a Cartesian cell.
- =pafi_frames= samples one Projected Average Force Integrator (PAFI) plane on every frame of a band, with planes from =FramePath::frame_planes= (and =FramePath::truncated_planes= for truncated planes).
  A frame's normal is the unit tangent of the parabola through it and its two neighbours in chord arc length, and its =dn/ds= the same derivative of the normals (=FramePlanes=).
  Both are second order in the spacing, and a reversed band gives the same planes.
  Each frame is relaxed in its plane to =relax_tol=, its chain starts at that minimum =x*_k=, and with =g = (∇E · n)(1 - ψ)= the profile is =F_k = E*_k - E*_0= plus the trapezoid of =⟨g⟩ - g(x*_k)=, so the zero-temperature part stays exact at any spacing.
  =PafiConfig::max_jump=, =jump_tol= and =window= are the =MaxJumpThresh= test of Swinburne's PAFI: every =window= samples the chain is relaxed in its plane, and when an atom ends further than =max_jump= from the minimum of the plane, in the basin of another state that the plane also cuts, those samples are dropped and the chain goes back to where the last kept window ended.
  A plane that keeps no window in its first pass halves its window and starts again, thermalizing in windows too, and goes on halving, up to four times, while it drops more windows than it keeps.
  =FrameAverage= stores the =HyperplaneAverage= of each frame with its plane, the energy and =∇E · n= where its chain starts, the widest atom excursion, and the dropped windows.
  =flat_hyperplane_gradient= and =harmonic_mask_shift= compute the flat-plane derivative and the shift between a masked and a full-tangent barrier.
  =PafiConfig::window= above zero runs the same windowed chain in =average_hyperplane=, which counts the dropped windows in =HyperplaneAverage::rejected=.
- =rgflux::network= adds complementary Dirichlet and Thomson capacity enclosures (=capacity_bracket_f64=, =capacity_bracket_wide=), adaptive preconditioned conjugate gradient stopping (=solve_capacity_pcg=), and subtraction-free star-mesh capacity ledgers (=star_mesh_capacity_ledger=) over =CapacityNetwork=.
- =rgflux::ring= wraps any =PointSurface= as a ring polymer (=RingPolymer=), which is itself a =PointSurface=.
  =pafi_profile= samples its centroid-hyperplane potential of mean force, the static centroid quantum transition state theory free energy, not a ring-polymer molecular dynamics rate.
  =centroid_hyperplane= builds the centroid constraint as a =Hyperplane=.
  The spring uses the caller's =beta=, =hbar= and real masses.
  =bead_study= repeats the profile at each requested bead count, rejects time steps above the image-local Gershgorin stiffness bound, and reports the caller's effective step.
  =centroid_path= repeats a physical path onto every bead.
  With the =readcon= feature, =orbit_from_con= and =ring_path_from_con= read a =.con= of one frame per bead as an instanton orbit.
  =PafiConfig::com_atoms= names the atom count for centre-of-geometry removal.
  A ring of more than one bead refuses that removal.
- Add =RgpotSurface::from_eam_table_file= and =RgpotSurface::from_eam_table_memory=, which construct an in-process =rgpot::EAMTablePot= from an Embedded Atom Method (EAM) DYNAMO table or from one-element tabulated arrays. Set =RGPOT_DIR= to the rgpot repository root or its =CppCore= directory, or run =ci/fetch_rgpot_cpp.sh=, which fetches the pin. When =RGPOT_DIR= is unset, the build uses that fetched tree when it is already at the pin, and otherwise reuses an existing cargo git checkout of the pin. =dr=, =drho= and =cutoff= must be finite and positive, knot values must be finite, and the bridge refuses an index =x*(1/step)+1= outside =int= range before =EAMTablePot= is constructed. Each density cubic is bounded by its Bernstein control points. A critical-point sample may raise that bound while leaving the control-point bound intact. Evaluation refuses a summed density whose place index exceeds =int= range, instead of returning a wrong finite energy.
- PAFI rates now have a system-agnostic Bennett-Chandler correction: =pafi_transmission= shoots constrained-equilibrium samples retained on the maximum-free-energy plane, given as =dividing_plane=, in both time directions and reports =κ=, its block error, =TransmissionCoefficient::scores= for each shot and shot counts.
  =pafi_plane= rebuilds the spline plane of =pafi_profile=, and =pafi_frame_transmission= takes the plane of =pafi_frames=.
  =transmitted_pafi_rate= applies =κ= to a rate and its logarithmic error.
  =DefectPairConfig::transmission= opts the defect-pair rates into this shooting; without it they keep =DefectPairConfig::shooting=.
  =defect_pair_rates= and the V_iv near-shell ledger apply the same class =κ= to both directions and propagate =(σ_κ/κ)²= in the logarithmic rate draws.
  The C ABI exposes the same operation as =rgflux_pafi_transmission= and =rgflux_pafi_transmission_config_default= (ABI minor 3), extending =rgflux_caps_t= and =rgflux_ops_t= at their end, and the Fortran module binds both.
  It reads the config version first and answers =RGFLUX_ABI_MISMATCH= for another major or a minor outside 3 up to the library's, and it refuses a maximum at the first or last plane, as =pafi_transmission= does.

  A 32-shot 300 K smoke calculation is recorded in =benchmarks/defect_pair_kappa_smoke.csv= for the isolated translation and the three highest-sensitivity near-shell classes.
  These short estimates are diagnostics for BenchBot's full campaign, not converged rate data.

### Changed

- Depend on =rgsafemath-core= 0.20 and =rgsaddle= 3.7, and delegate 113-bit outward interval arithmetic in =network::capacity= to =rgsafemath_core::{Binary128, Binary128Interval}=.

### Fixed

- =balanced_barriers= weights its two barriers by inverse variances scaled by the smaller error, so small positive errors no longer overflow, and =balanced_barriers= and =anchored_barriers= refuse a result that is not finite.
  =SurrogateCalibration::try_shift=, =try_shift_error= and =try_spread= check the feature row and the result; =shift=, =shift_error= and =spread= keep their signatures.
- =pafi_frames= constrains the full path tangent.

  Replacing that full path tangent with a masked normal defines a different plane, and that made the barrier depend on the share.
  The chain samples the Euclidean measure on =(x - X) · ν = 0=.
  With =τ = dX/dr= and =ν= the unit constraint normal, that free energy has

  : dF/dr = ⟨ (∇E · ν) (τ · ν - (x - X) · dν/dr) ⟩.

  When =ν= is the unit tangent and =r= its arc length, =τ · ν = 1= and this is the multiply form LAMMPS =fix pafi= averages, =⟨(∇E · n)(1 - ψ)⟩= (Swinburne and Marinica, Phys. Rev. Lett. 120, 135503 (2018), doi:10.1103/PhysRevLett.120.135503).
  Truncating =τ= and renormalizing gives a different =ν=.
  On a harmonic transverse well the two barriers differ by =(kT/2) ln[(c_s(τ)/c_s(ν))(c_m(ν)/c_m(τ))]=, with =c(n) = nᵀ H⁻¹ n= from =det(H restricted to n⊥) = det(H) c(n)=.
  =harmonic_mask_shift= is that map.
  This map requires both planes to pass through the same points.
  A masked normal that is off the force direction lets the minimum slide off the path, and the energy of that slide is =E(path) - E(minimum)=.

  A component of the normal along a rigid translation couples the plane to a uniform drift, so =HyperplaneConstraint::orthogonal_to= removes those directions by modified Gram-Schmidt and drops a row only inside Higham's =γ_d= roundoff bound.
  The estimator uses the same unit normal.
  The integrated autocorrelation time widens the error bar when more atoms are constrained and leaves the mean unchanged.

  =pafi_truncated= builds the old truncated planes.
  The rows already in =benchmarks/defect_pair_pafi_frames.csv= are that coordinate, including 84.2±4.8 meV on 65 atoms, 80.2±4.6 meV on 340, and 73.4±4.7 meV on 2678.

  The full tangent gives 0.089813±0.011244 eV on a 257-atom Mishin cell with seven images and 400 samples at a step of 0.05.
  Shares 0.90, 0.95 and 0.99 (on 20, 36 and 111 atoms) correct to 0.091104, 0.083510 and 0.087024 eV, inside three combined standard errors of that barrier.
  Share 1 reproduces it, and every window was kept.
- A PAFI plane sampled with the windowed chain scales the correction term =ψ= with the parameter of the path.
  Without rigid directions to drop, a non-unit tangent kept its stored tangent and curvature as given, so rescaling the parameter by =k= changed =ψ= by =k²=.
  The plane now takes its unit normal, =τ · ν= and =dν/ds= from the stored tangent whatever the directions, keeping the mean =ψ= invariant under parameter rescaling.
- The PAFI barrier of the isolated translation no longer depends on the frame its band is built in or the way the band is traversed.
  At 300 K the earlier estimator gave 86.2±5.0 meV in the frame of the campaign and 95.6 and 95.5 meV in two others, and the causes were in the method.
  The plane of a frame was normal to the chord into it, so a band traversed the other way had other planes, and each plane was tilted by half the angle the path turned over that chord, which moves the thermal part of the barrier at first order.
  The trapezoid of the full gradient over thirteen frames missed the zero-temperature barrier of 90.37 meV by 2 to 6 meV, by an amount that depended on the normal (84.3, 88.6 and 87.6 meV with the incoming chord, the outgoing chord and their bisector).
  Near the saddle the planes also cut the basin of an interstitial 0.9 Å away and up to 85 meV below the minimum of the plane; a chain reached it within tens of time units and then averaged over it.
  Normals on every atom let the elastic far field take up the projection while the defect slid back.
  Chains also started cold, the Euler-Maruyama step widened the wells at first order in the step, and block means of short correlated series gave errors that were too small.
  =pafi_frames= with the jump test removes each of these.
  =benchmarks/defect_pair_pafi_frames.csv= rates the isolated translation at 300 K in the 13³ cell on the as-built band, on the same band traversed the other way, and on the bands to (3,-1,0) and (3,0,1), at overdamped steps of 0.1 and 0.2 with a mobility of 0.2, on the 340 atoms that carry 95 % of the summed squared steps.
  The forward barriers are 77.1 to 85.3 meV at 0.1, a mean of 82.0±2.3 meV with χ² 1.4 on 3 degrees of freedom, and 78.2 to 95.5 meV at 0.2, a mean of 84.8±2.3 meV with χ² 9.9 on 3.
  A second seed gives 83.1±5.6 meV, and all nine agree with χ² 12.1 on 8 about 83.4±1.6 meV.
  The minima of the planes put the zero-temperature barrier at 92.1 meV.
  =pafi_frames_agree_across_frames= checks the file, and =defect_pair_pafi_frames_planes.csv= stores every plane.
  The campaign uses its own frame, like every class: 80.2±4.6 meV at 300 K. Planes give 84.2±4.8 meV on the 65 atoms carrying 90 % of the steps and 73.4±4.7 meV on the 2678 carrying 99 %, with the same noise as the campaign frame, so the barrier falls as a plane takes in more of the far field.
- OH-TST pilots use the relative tolerance =SERIES_FLAT_TOL= (replacing the fixed 1e-30 variance floor) to detect constant records when computing correlation times and block widths.
- The EAM table density bound no longer depends on the compiler when deciding whether a place index fits in an int.
  Fused multiply-add lowered that bound by one ulp on Ubuntu 26.04's default =g++= for x86-64-v3. Those builds then accepted tables other builds refuse.
  =eam_table_bound.cc= defines the bound and compiles with =-ffp-contract=off=.
- Near-shell hop classes that dominate the copper V_iv now have PAFI free-energy rates beside those of the barrier-shift model.
  =benchmarks/defect_pair_network_sensitivity.csv= ranks every hop class inside the census radius by =dV/d ln k= of the 30 Å cell-decay volume, by central differences of 0.1 in =ln k= on both directions of the class.
  Classes are taken in that order until the first-order shift estimate =spread * sum |dV/d ln k|= over the rest is below the smaller Table 1 error (21, 15 and 10 Ω at 300, 500 and 700 K).
  With the spread of 0.576 in =ln k= from the eight recorded PAFI rows that selects 18, 27 and 35 of 162, 166 and 166 classes.
  Later passes rated 19 more classes at 300 K and 13 more at 700 K.
  The largest sensitivities, 8.8, 10.3 and 10.4 Ω per unit =ln k=, are translations into the spontaneous (3,3,0) state.
  =benchmarks/defect_pair_network_pafi.csv= records the rates: 37, 27 and 48 hop classes and the isolated translation and rotation at each temperature, all rated, in the 13³ cell on the Table 1 lattices.
  Each class's saddle is searched again as in the network campaign.
  A climbing band of thirteen images with energy-weighted springs joins the bound state, the verified dimer saddle (the band top for one class at 300 and one at 500 K) and the relaxed target basin; a band into recombination ends 0.3 Å past the saddle.
  Bands are kept at a force of at most 0.01 eV/Å.
  =pafi_frames= samples a plane on every frame of the band with the jump test, as for the isolated translation in =benchmarks/defect_pair_pafi_frames.csv= at the step of 0.2, until the barrier error is at most 0.2 kT, or four passes.
  One path gives both directions: the forward barrier above the reactant and =FreeEnergyProfile::reverse_barrier= above the last plane, each with the attempt frequency from the curvature at its end.
  A direction runs at =k_kind (nu/nu_iso) exp(-(F - F_iso)/kT)= against the isolated hop of the same kind.
  The two barriers of a path should differ by the gap of its ends.
  The isolated hop ends in a state equivalent to its start, and its forward barrier exceeds the back one by -0.0048, +0.0119 and -0.0011 eV translating and by -0.0236, -0.0394 and -0.0373 eV rotating; on the 31, 19 and 37 classes rated both ways the forward less the reverse barrier drifts from the zero-temperature gap of the ends by +0.018, +0.154 and -0.244 kT on average and 0.675, 0.617 and 0.605 kT in root mean square, a χ² of 36, 33 and 68 against their errors, where the earlier estimator gave 168, 79 and 135.
  With that estimator four 300 K classes integrated again from the other end placed the drift past the dividing surface: the barriers read from the start of each integration agreed, and those read from its end did not.
  =anchored_barriers= therefore keeps the forward barrier of each path and its error and puts the reverse barrier the zero-temperature gap below it, and the isolated hops take their forward barriers, so that a class and its reference are read alike.
  The 6, 8 and 11 recombinations are rated one way only and keep their forward error.
  Against the 37, 27 and 48 rated classes, one residual each from the mean over its directions, the barrier-shift model's =ln k= is off by 0.518, 0.372 and 0.440 in root mean square and by -0.1155, -0.0243 and -0.1370 on average, computed less model.
  =calibrate_surrogate= fits that bias by weighted least squares with a Paule-Mandel scatter, -0.1902±0.0449, -0.0730±0.0458 and -0.1420±0.0602 with a scatter of 0.1994, 0.1303 and 0.3688.
  Every class was rated again for =pafi_frames=: a first pass on 8 threads wrote 16 rows in 109.4 min, two of them 700 K classes with a plane that left the basin of the path in every window, and kept its 14 rated rows; with the window halving the other 104 jobs took 569.2 min.
  The job time summed over the rows is 22.1, 18.7 and 44.2 h.
- When a PAFI plane has not resolved its correlation time, =pafi_profile= still reports a reactant partition with no width if the sampled profile never rises above its first plane.

## [3.1.0] - 2026-12-25

### Changed

- Seeded trajectories change. The thermal noise of a shot and the velocities of the next shot no longer share a random stream: each pair of shot, purpose and sign has its own seed.
- The normal quantile, the incomplete beta, Student's t, the equal-spacing Simpson sum, the complementary error function, the normal distribution and the positive-definite factor come from rgsafemath-core 0.12. The Fisher quantile stays a root of the incomplete beta on [0, 1].
- rgflux requires =rgsaddle= 3.2, =rgmin= 2.2.1 and =rgsafemath-core= 0.12, so a program that uses these crates together builds one copy of =rgsafemath-core=. The functions of rgflux keep their signatures. The result of =thermodynamic_integration= can change in its last digit, because =rgmin= rounds the Gauss-Legendre nodes and weights to the nearest double. With 4 to 16 nodes on a quartic line the free energy moved by at most 1.4e-17. A Lanczos search of =rgsaddle= can change in its last digits too: 4 of 48 recorded values moved, by at most 6.9e-18. The recorded PAFI trajectories keep their bits.

### Fixed

- =sample_plane= divides its records across chains from separate starts. When the block means of a column do not agree, the error of that column is the standard deviation of the chain means, and =PlaneSample::chain_samples= is the number of means behind it. The effective-sample floor is the sum over the chains; a chain whose halves moved is still refused. The torque halves are one comparison of the joined records. A run that has not resolved its correlation time is still refused. The warm-up is the extra surface cost, and the window that maximized the effective sample size of the force is not dropped from the torque. The force and the torque take the zero lugsail, which does not shrink the plain block error. The centroid position takes half of that excess. =LangevinConfig::starts= supplies the starts; without it they are derived from the plane, and a second well is a start whose energy plus kT lies below the energy at the plane's point. A run that entered two wells and returned from one of them is refused. A single trajectory passed to =sample_plane_with_sampler= is still one chain.
- Automatic batch standard errors follow the largest coarser blocking level that still has at least 16 blocks, when that level's error exceeds the automatic error by one standard error of the level. An oscillatory spectrum no longer leaves the reported error short of the slow mode.
- The module lists name =defect_pair=, =pair_network= and =solid_prefactor=.


## [3.0.0] - 2026-12-24

### Breaking

- `HyperplaneConfig::sample_steps` defaults to 40_000. At the default step, 30 seeds of the documented coupled harmonic are refused at 4_000 steps and one is still refused at 20_000; 40_000 accepts all 30. `FluxError::UnresolvedCorrelation` names `HyperplaneConfig::sample_steps`, `PafiConfig::sample_steps` and `StatsConfig::batch_size` as what to change.
- `sample_plane` refuses runs that have not equilibrated where it returned an estimate before. It compares the two halves of a run in the centroid and in the torque as well as in the mean force, which need not depend on the direction that is slow, and it compares the virial with `free_dimensions * kT`. Both return `SaddleError::NotEquilibrated`. Of 20_000 runs at equilibrium the new tests refused at most 21. The samples of `sample_plane_with_sampler` and `hyperplane::plane_gradient` are tested in the mean force alone, as before, and in the centroid and the torque where those are used: `PlaneSample::directional` for a direction that turns the plane, the work along a path that turns, a `PlaneOptimizer` that turns the plane, and `adaptive_ohtst_string_rate` return the same error. `basin_density` and `rgflux_ohtst_run` use the mean force and test nothing else. A refused plane needs more records or a longer `burn_in`. A surface that has no force along a direction has to name it in `PointSurface::excluded_modes`, and a plane along which something diffuses, such as a periodic coordinate, goes through `sample_plane_with_sampler` with an `AnalyticSurfaceSampler`. The virial is not compared with a `region`, with excluded modes that are not held, or without any force in the plane.
- The feature `rgpot-session` gives `engine::md_session::MdSessionEngine`, which runs the dynamics of an external MD code. The module `engine::rgpot_session` with `RgpotSessionEngine`, `RgpotSessionConfig` and `SessionEngineKind` is removed: it had no session behind it and answered every force and every step with `FluxError::BackendUnavailable`. Pass an opened session of `rgpot_core::md_session` to `MdSessionEngine::new` in its place. `rgpot-md-session` stays as the former name of the feature. `rgpot-session` now needs the `capnp` command at build time, as `lammpc` does.
- rgflux requires `rgsaddle` 3, `rgmin` 2, `readcon-core` 0.27 and `readcon-db` 0.4, and takes `rgconf` 0.6 to 0.8. Its functions take and return types of these crates, among them `PointSurface`, `Hyperplane` and `SaddleError` of `rgsaddle`, `Method` of `rgmin`, `ConFrame` of `readcon-core` and `ConCorpus` of `readcon-db`. A crate that names one of them itself moves to the same version together with rgflux. `rgsaddle` 3 has no feature `ohtst`; a manifest that asks for it drops it. The recorded trajectories and averages of the test suite stay the same.

### Removed

- `librgflux` no longer exports the 34 `minimage_*` functions of the `minimage` crate, which `include/rgflux.h` does not declare. A program that calls them links `libminimage`. The 31 functions of the header and ABI 1.2 stay.

### Added

- `PlaneSample::centroid_error` is the block standard error of each component of the centroid, and `PlaneSample::check_torque` tests whether the centroid and the torque of a run have equilibrated. The blocks are now also at least twice as long as the autocorrelation time of the position, so `PlaneSample::tau` can be larger and the blocks fewer on a plane with a small mean force.

### Fixed

- `MdSessionEngine::check_rigid_translation` gives an error for a group with an atom that the session does not have. It stopped the program with an index out of bounds.
- `MdSessionEngine` gives every state noise of its own. A session starts its SplitMix64 sequence at the seed it gets, and the engine moved that seed by the increment of the generator at each new state, so the noise after a new state was the last stream, shifted by one number. The shots of `kappa` are numbered by the same increment and were shifted copies of the first one. Seeds are now hashed before they reach the session, and `reseed` with the seed in use starts its stream again instead of going on with it. Runs with the same seed draw other noise than before.
- `MdSessionEngine` projects new positions, new velocities and the state under a new plane onto the active hyperplane at once, as `DynamicsEngine` asks of every engine. They stayed off the plane until the next step, where the session projects them, so a caller that read positions, energy or forces before that step got a point off the plane. The samplers of this crate step first and give the same results as before. Positions, velocities and normals of another length give `FluxError::Shape`, and a session whose state is not finite or has another length than its masses is refused.
- `PlaneOptimizer` samples a plane again, with the next seed, when its sample is refused as not equilibrated, up to `PlaneOptimizerConfig::retries` times, three by default. The test of the two halves refuses up to two in a thousand samples at equilibrium by chance, and one such refusal ended the whole search. `PlaneOptimum::refused` counts the refused samples, and `PlaneOptimum::samples` includes them. The documentation of `PlaneOptimizerConfig::tolerance` says what it is measured in: a mass-weighted length for the move of the plane and radians for the turn of its normal.
- `pafi_profile`, `transmission_coefficient`, `displacement_transmission` and `GradientRegression` return the error of the first plane, shot or fold that fails. They run in parallel and returned the error that came first in time, so a call with several failures could give another error from run to run.
- The note on the generalized Langevin noise states the Hermitian square root of `C - T C T^T` with `C = kT I`. The discrete update already uses that root, and one step of it leaves the canonical covariance `kT I`.

## [2.0.0] - 2026-12-23

### Breaking

- `cu_reference::run_npt_lattice` takes a surface and an `NptConfig` beside the temperature, and `cu_reference::cu_vacancy_comparison` takes the record of such a run in place of a temperature. Both functions refused every call before, with the text of the constant `CAMPAIGN_UNAVAILABLE`, which is gone.
- `network::build_rate_table` returns a `RateTable`. Its signature named a `Vec<f64>`, and every call returned `FluxError::Unimplemented`. `RateTable::cumulative` holds the running sums of all channels in one slice, and `RateTable::offsets` marks where each state begins.
- rgflux requires `rgsaddle` 2.1 and `rgmin` 1.6. Its functions take and return the types of `rgsaddle`, among them `PointSurface`, `Hyperplane` and `SaddleError`, so a crate that names `rgsaddle` itself moves to version 2 together with rgflux. `rgsaddle::ArcPath::geometry` refuses a point where the tangent of the path vanishes, and the PAFI functions return that error. The climbing bands and minimum-mode searches of `rgsaddle` change in their last bits; plane sampling and PAFI averages do not.

### Added

- `cu_reference::run_npt_lattice` measures the lattice constant of fcc copper at constant temperature and pressure on any `ForceSurface`. Such a surface returns no stress, so the pressure comes from the energies of the cell scaled by \(1 \pm 10^{-5}\), and the mean pressure of a run is within \(1.3 \times 10^{-10}\,\text{eV/Å}^3\) of the one with the virial. From 300 to 700 K the lattice constants of the copper functions of Mishin et al. agree with those of LAMMPS within \(4.3 \times 10^{-5}\,\text{Å}\). With the feature `rgpot` a table read by `rgpot-core` is such a surface: `examples/cu_vacancy_adaptive.rs` goes from the file `Cu_u3.eam` to the mobility of a vacancy, which is 1.07 ± 0.07 times that of Table II of Daw and Chandross at 600 K.
- `hyperplane::plane_gradient` gives the derivatives of the free energy of a plane with respect to its offset and its tilt about a pivot, and the in-plane virial, from configurations and gradients on the plane. It uses the control variates of `ohtst::GradientRegression` and reports block errors. `HyperplaneConfig::retain_gradients` keeps the gradients next to the configurations of `sample_hyperplane`. On an anharmonic plane with 12 coordinates, 400 independent records give 5.9 times less variance for \(\partial A/\partial c\) and 10.4 times less for the tilt than the plain averages, with no bias against quadrature. A harmonic plane leaves no error.
- `kappa::estimate_first_crossing` and `kappa::shoot_first_crossing` compute the transmission coefficient from the effective positive flux, which counts a reactive trajectory once, at its first crossing of the dividing surface. A pair of antithetic halves is one term of the block average. On a parabolic barrier with \(\kappa = 0.10\) the variance is 0.21 of that of the signed flux from the same shots, with 0.14 of the steps; at \(\kappa = 0.62\) the two are 0.80 and 0.61. The shooter ends a half as soon as its pair cannot count, and returns the numbers that the estimator finds from complete shots.
- `kappa::shoot_end_states` and `kappa::estimate_end_states` compute the transmission coefficient from the minimum that a quench finds at the end of each half of a shot, where the other estimators ask for the side of the dividing surface. They count the signed flux or first crossings (`kappa::Counting`), and report the crossings without a state with the share of the flux that these carry. `KappaConfig::quench_force_tol` and `KappaConfig::quench_max_steps` had no effect before: `KappaConfig::basins` now builds the quench from them. `kappa::shoot_quenched_trajectories` fills the new field `ReactiveTrajectory::end_state`, and `Basins::assign_engine` quenches one configuration on the forces of a dynamics engine. For a plane turned by 0.24 from the unstable mode of a parabolic barrier, the quenched flux after 10 steps is 0.8227 ± 0.0030 against 0.8231 for the basins in closed form, while the sides of the plane give 0.9236.
- `network::RateTable` is a rejection-free kinetic Monte Carlo table. One uniform number selects an event by binary search in ascending compensated sums, so a channel \(10^{30}\) times slower than its neighbour keeps its probability. `RateTable::walk` draws seeded trajectories. `mean_first_passage_times`, `committors`, and `stationary_distribution` solve the network by elimination without subtraction. The climb of a ladder of ten steps with rate \(10^{-3}\) up and 1 down takes \(1.002 \times 10^{30}\), accurate to the last digits, where a solve with the assembled generator returns a negative time. `RateTable::generator` and `RateTable::off_diagonal` export sparse rows.
- `network::build_rate_table` imposes detailed balance when `NetworkConfig::with_free_energies` gives the free energies of the states. The logarithms of a pair of rates move in proportion to their variances, which `RateEdge::with_log_error` takes. `network::fit_reversible_rates` and `network::fit_reversible_counts` estimate the free energies together with the rates, from sampled rates or from jump counts and residence times. Each reports a \(\chi^2\) test of whether the data agree with detailed balance.
- `ohtst::GradientRegression` fits the zero-variance control variates of `sample_plane` to the sampled gradients (`LangevinConfig::with_regression`). It needs no Hessian, so `sample_plane_with_sampler` takes it for any engine. The coefficients of a block come from records that are independent of it, cross-validation picks the ridge with the plain average among the candidates, and the fits are averaged over the folds, so a run with fewer records than coordinates stays close to the plain average. On the LEPS planes of `tests/ohtst_estimators.rs` the error of the force falls to a quarter of the plain one and that of the torque to 0.40 and 0.13, where the Hessian of the saddle gains 15% at best.
- The C ABI of the `capi` feature covers every rate and free-energy method and can be loaded at run time (ABI minor 2). `rgflux_hyperplane_thermodynamic_integration` integrates over lambda on a fixed plane with a sampler of the host, and `rgflux_bennett_chandler_*` shoots from configurations of the host. A host resolves `rgflux_abi_compatible` and `rgflux_ops_get` by name and takes every other operation from `rgflux_ops_t`; `rgflux_capabilities`, `rgflux_last_error` and `rgflux_version` describe the library. The crate builds `librgflux` as a `cdylib`. The PAFI and OH-TST entry points keep their layouts and statuses.

### Changed

- `ohtst::thermodynamic_integration` and its config, node and estimate types are defined in `rgflux`. They were re-exports of `rgsaddle::hyperplane_ti`, which leaves `rgsaddle`. The paths under `rgflux::ohtst`, the defaults and the results do not change.

### Fixed

- `LangevinConfig`, `PafiConfig` and `BasinConfig` refuse settings that leave the range of their arithmetic: a block count past half the largest integer, a PAFI step whose `mobility * time_step` overflows or whose noise variance `2 * mobility * time_step * thermal` is zero or overflows, and a `BasinConfig::width` of more than 1 048 576 times `BasinConfig::spacing`.
- `PlaneOptimizer::run` ends at the first plane that `max_evaluations` does not admit. `PlaneOptimum::iterations` counts the iterations that sampled a trial plane, where every iteration left to the trust region was counted. A plane whose larger sample the cap refused is in the trace. A cap that does not admit the Hessian actions of `PlaneMetric::Harmonic` and the first sample is `SaddleError::Invalid`. A step below the rounding of the plane is a step of length zero, where the run ended with an error.
- `PlaneOptimizer::run` reports `Converged` only at planes whose gradient is within the confidence band. The test read the accepted step alone. A step cut at the trust radius is short whatever the gradient, so `patience` of them in a row ended a run whose torque or normal force was still many standard errors from zero. Each block now needs its gradient within `confidence` standard errors, or within `tolerance` times the model curvature, as well as its step. With `PlaneMetric::Harmonic` the rotational step is compared with the smallest eigenvalue of the model, `kT`, in place of one; the harmonic run of `tests/ohtst_coupled_modes.rs` takes 12 iterations where it took 19. A gradient that vanishes exactly is `Converged` and no longer `MaxIterations`.
- `defect_pair::kinetic_recombination_volume` and `defect_pair::mean_absorption_time` keep the slow exits of a pair that crosses between two shells many times before it leaves them. The dense solve they used called such a chain singular, and any chain whose rates were small in absolute terms. With rates spread over 16 decades its probabilities were wrong by up to \(2 \times 10^{-4}\). A repeated site id is now an error in both functions, and a shell that can neither recombine nor escape is named.
- `kappa::surface::bennett_chandler` stores the end of the trajectory when `steps` is not a multiple of `record_every`. The last record held zero for every shot before, so \(\kappa(t)\) dropped to zero there, and a `plateau_record` on it returned zero.
- `pafi_profile` and `pafi_profile_adaptive` take the free translations of the whole system out of the path, as `pafi::cartesian` does. They left them in the plane normals and in the arc length. On a path that moves the centre of mass, such as the hop of one atom in a crystal, a plane then did not hold the hop: the crystal drifted within the plane while the atom slid off the barrier, and the mean force decayed with the length of the run. The hop of a vacancy in copper at 600 K was refused with a correlation time of 856 steps; it now has a free energy of 0.550 ± 0.019 eV. `FreeEnergyProfile::arc_lengths` is the length of the path without these translations. Profiles along a path whose centre of mass rests do not change. A translation that a probe finds free at the first image, but that changes the energy of another image by more than \(10^{-3} k_{\mathrm{B}}T\), stays in the path.
- `reactant_density` leaves out a wall whose normal lies in the directions that the dynamics holds. The walk cannot reach such a wall, and the rounding that the projection left of its normal was taken as a direction, which could throw the walk out of the range of a double. A drift that the reflections do not bring back behind the walls is `SaddleError::Solver`; the walk went on past the wall before.
- `sample_plane` refuses `LangevinConfig::control` together with `LangevinConfig::region`, and `basin_density` runs without its default control variates when the sampler has a region. The zero mean of a control variate is an integration by parts, which has a surface term on a hard wall, so the controlled averages were those of the plane without the wall and carried no error: on a tilted Gaussian well cut at \(y \ge -\tfrac{1}{2}\) the reactant density came out at 0.5451 in place of 0.6515.
- `sample_plane_with_sampler` sizes its blocks by the autocorrelation of the torque as well as of the force. The position in the plane can decorrelate more slowly than the force along the normal: on the chain of `tests/hyperplane_gradient.rs` the squared error of the torque was 6.0 times its reported variance and is now 1.9 times, which is the value for blocks of twice the correlation time.
- `stats::batch_means` takes every record into its error. It dropped the records behind the last full batch, 20 of 2000 in batches of 44. When the only trajectory that recrossed late stood among them, `kappa::estimate_bennett_chandler` saw a shift without an error and refused the plateau with an infinite \(z\). The last batch now holds the remainder and counts with its width. Standard errors of `kappa`, `pafi`, `hyperplane`, `opes`, and `ffs` change slightly where the batch width does not divide the length of the series.
- A `HyperplaneSampler` record with a constraint force, a position or a projected force that is not finite is `SaddleError::NonFinite` in `PlaneOptimizer`, `reversible_work` and `sample_plane_with_sampler`, and so is an ensemble whose acceptance is not finite. The plane force and torque were returned as NaN before.
- A surface gradient that is not finite is `SaddleError::NonFinite` in the PAFI walk. It was reported as `SaddleError::Shape`.
- The C ABI calls the point surface of the host at finite positions only, and an energy or a gradient of the host that is not finite returns `RGFLUX_NON_FINITE`. PAFI did not look at the energy.
- The package on crates.io holds every file that its tests read: the pages `explanation.org`, `howto/c-abi.org` and `howto/defect-pair-rates.org`, and the recorded defect-pair tables. In the package of 1.4.0 two test programs did not compile without them, and two tests of a third one failed.
- The quench of `Basins::assign`, `QuenchedTransitionRegion` and `EndState::Quench` returns the first error of the surface, a gradient of the wrong length or a value that is not finite, as the basin test of PAFI does. Such a configuration used to count as one in neither state: a region let it pass, and a shot was left out of \(\kappa\) without a word. The two quenches are now one function, and each takes one evaluation less to reach the same minimum.
- The standard error of `kappa::surface::bennett_chandler`, and with it that of `ohtst::plane_transmission` and `defect_pair`, carries the spread between the dividing-surface configurations. Shots cycled through the starts, so every block held the same ones and the error saw the velocities alone: on starts with \(\kappa\) of 0 or 1 the reported variance was 0.0025 where that of the estimate is 0.0180. Shots from one start are now consecutive. Values of \(\kappa\) at a fixed seed change within their error.
- The trajectories of a PAFI profile share no noise. With `PafiConfig::trajectories` above one, trajectory `i` took `seed + i`, which is also the seed of the plane `i` places on. Neighbouring planes then moved together, and the barrier error, which adds the plane errors in quadrature, was too small: over 400 seeds of a two-dimensional model with 11 planes the barriers scattered 2.3 times as far as reported with four trajectories and 2.7 times with eight. Trajectory `i` now takes `seed + 1000003 i`, and the ratios are 1.1 and 1.0. Profiles with one trajectory keep their numbers.

## [1.4.0] - 2026-12-23

### Developer

- The minimum-version job of the `ci` workflow compiles and tests with Rust 1.89. It installed that version, but `rust-toolchain.toml` put it back on the current stable one. The `publish` workflow stops when the tag and the version in `Cargo.toml` differ. `SECURITY.md`, `deny.toml` and `.editorconfig` are new.

### Changed

- rgflux depends on `rgsafemath-core` 0.10.1, up from 0.7, and uses its compensated sums and dot products in the plane sampler of `ohtst` and in the reweighting of `opes`. Results for a given seed change in their last digits. On planes with 3, 30 and 549 coordinates the mean force and its error from `ohtst::sample_plane` moved by at most 5.4e-16 of their value, with the same number of evaluations and the same acceptance. On 200,000 frames the free-energy differences of `opes::MultithermalReweighting` moved by at most 5.5e-15 of their value and its effective sample size by 4.4e-14.
- The plane sampler's own arithmetic takes about 1.5 times as long, because its dot products are compensated: 0.68 µs per evaluation instead of 0.43 µs with 3 coordinates, 2.5 µs instead of 1.5 µs with 30, and 33 µs instead of 23 µs with 549. The time of the surface comes on top and did not change.

### Fixed

- `ohtst::ExactGaussianPlaneSampler` samples planes whose normal is close to a coordinate axis. For a normal 1e-12 to 1e-4 rad away from an axis it refused the plane with "non-positive free curvature" or drew positions up to 1e15 away from it, and `ohtst::optimize_plane` could then report convergence on a wrong plane. At 1e-10 to 1e-6 rad this happened for about two of three random planes in three dimensions and for eight to nine of ten in twelve. The sampler now takes its modes from an orthonormal basis of the plane. The draws for a given seed can differ from 1.3.0 by the sign of a mode. A plane with a flat direction is refused also when rounding leaves its curvature slightly above zero.
- `ohtst::PlanePath::tangent` gives the full turning rate of a leg between nearly parallel planes. For a turn of 1e-9 rad or less the rate was zero, at 1e-8 rad it was 49 % too large, and at 1e-7 rad it was off by 4e-4 of its value. It is now right to 1e-7 of its value from 1e-10 rad up. `ohtst::reversible_work` integrates along these legs.
- `adaptive_ohtst::adaptive_ohtst_string_rate` sees turns between neighbouring planes below 1e-8 rad, where the arc cosine it used is zero. It takes no curvature from two planes whose offset or turn is below the rounding error, and it returns an error for opposite normals instead of continuing with an arbitrary one.

## [1.3.0] - 2026-12-19

### Added

- `ohtst::displacement_transmission` gives the displacement transmission coefficient \(\kappa_D(\tau) = d \cdot \langle R(\tau) - R(-\tau) \rangle / \lvert d \rvert^2\) of a dividing plane: the dynamical correction of a hop rate for diffusion, from the same forward and backward shots as the Bennett-Chandler coefficient, with the product indicator replaced by the coarse position \(R\) of a `SiteMap`. It needs no commitment window, so it has a value when hops are not separated in time, and it is the multistate correction of Voter and Doll (1985) summed over final states. `DisplacementConfig` sets the hop and the plateau test, `DisplacementTransmission` holds \(\kappa_D(\tau)\) with block errors, the plateau and the mean displacement, `OccupancySites` places a point defect from the occupancy of lattice sites, and `HopChannel` with `displacement_diffusion` assemble the diffusion tensor \(D_{\alpha\beta} = \tfrac{1}{2} \sum_s k_s d_{s,\alpha} \langle \Delta R_\beta \rangle_s\). The `readcon` feature reads the sites from a CON frame or file and `readcon-db` from a corpus frame. `tests/ohtst_displacement.rs` checks \(k a^2 \kappa_D\) against Langevin trajectories on a periodic potential with a barrier of \(2 k_{\mathrm{B}}T\): 1.01406 ± 0.00796 against 1.01024 ± 0.02230, where transition state theory alone gives 0.72835.

### Changed

- rgflux requires Rust 1.89 and depends on `rgsafemath-core` 0.7, whose compensated sum averages the shots of `displacement_transmission` and sums the diffusion tensor.

## [1.2.0] - 2026-12-17

### Added

- Add the feature-gated `conf` module (`rgconf` 0.4.0 Cap'n Proto overlay bridge) mapping `rgconf` dynamics, PAFI, and OH-TST schema overlays onto `rgflux` configuration structs while preserving crate defaults for empty messages.

## [1.1.0] - 2026-12-17

### Added

- `PafiLocalityGuard` refuses a reaction path that is not local.
- `rgflux::ohtst::SamplingMetric` and `LangevinConfig::with_metric` give the plane sampler a mass matrix, held as scales on orthonormal modes (`from_modes`) or built from a Hessian so that every mode takes the period of the stiffest, up to a largest stretch (`harmonic`). The sampled density is unchanged; the plane, the held modes, walls and the hard region are kept by both `PlaneIntegrator::Baoab` and `PlaneIntegrator::Ghmc`. On a copper cluster of 549 coordinates at 600 K, `harmonic` with a stretch of 6 about doubled the effective samples of the mean force per force call and lowered the acceptance from 0.97 to about 0.8; the gain is bounded by the spread of the mode periods.
- `rgflux::pafi` and `rgflux::hyperplane` weight constrained averages by `Z^(-1/2)` and add the metric term to the profile.

### Developer

- The workflows pin their actions by commit SHA, and the documentation site publishes a `robots.txt` with a `Content-Signal`.

### Fixed

- `rgflux::stats` refuses a correlation time that a slow mode leaves unresolved and widens the batches to the blocking plateau.
- `sample_plane` under `LangevinConfig::with_region` no longer refuses a start that the projection onto the plane carried out of the hard region. A chain of planes (`basin_density`, `reversible_work`, `PlaneOptimizer`) starts each sample from the last configuration of the plane before, and one that ended next to the boundary could project to a point outside it. Such a start is now drawn back along the plane toward the plane's own point, with the held directions unchanged, to the first admitted configuration. A start the region admits, and sampling with no region, are unchanged.
- The Fortran `pafi_run` and `ohtst_run` wrappers store the point callback in `callback_box%point`. They no longer assign the removed `surface` component, so the binding compiles with `-Werror`.
- The PAFI reactant partition function `Z_R` includes the volume Jacobian of the curved path.

## [1.0.0] - 2026-12-04

### Added

- `rgflux::npt` (`NptConfig`, `NptBarostat`, `NptReport`, `npt_lattice`) samples the zero-pressure lattice of a cubic crystal, and `rgflux::solid_prefactor` (`JointHessianConfig`, `JointHessian`, `joint_hessian`, `JointVineyardConfig`, `JointVineyard`, `joint_vineyard_prefactor`) gives the Vineyard prefactor on the atom-strain coordinate of the solid-state searches. Both come unchanged from `rgsaddle`, which keeps saddle and path searches, together with `tests/npt_lattice.rs`, `examples/npt_lattice.rs` and the NPT how-to. `tests/mishin_cu.rs` calls `rgflux::npt::npt_lattice`.

### Changed

- rgflux requires rgsaddle 1.0 and rgmin 1.0. The energy-weighted spring of the defect-pair band keeps the higher endpoint as its reference energy, so its results do not change.

## [0.3.0] - 2026-11-29

### Removed

- `ohtst::optimize_hyperplane`, `ohtst::optimize_hyperplane_from_minimum`, `ohtst::relax_reactant`, `OhtstConfig`, `OhtstEstimate` and `ReactantMinimum` are removed. They held the seed normal fixed and returned \(\sqrt{\kappa/\mu}/(2\pi)\,\exp(-\Delta V/k_{\mathrm{B}}T)\) from the potential rise along that line and one sampled reactant curvature. That is a one-dimensional harmonic estimate and not the optimal hyperplanar rate of Jóhannesson and Jónsson, which maximizes the free energy of the plane. The `ohtst` module now holds that method.

### Added

- `StepReport` carries the plane metric of engines with rigid constraints, and
  PAFI refuses a plane on which it varies, because the mean multiplier alone is
  then not the free-energy gradient.
- `ohtst` is optimal hyperplanar transition state theory, moved here from `rgsaddle`: `PlaneOptimizer` and `optimize_plane` climb the free energy of the dividing hyperplane in offset and orientation, `basin_density` and `reversible_work` give the two factors of the rate, `ohtst_rate` combines them, `transmission_coefficient` and `plane_transmission` give the recrossing factor, and `anharmonic_correction` and the thermodynamic integration samplers give the anharmonic terms. `adaptive_ohtst` places the sampling along a string of planes. Surfaces are `rgsaddle::PointSurface` values, and the functions return `rgsaddle::SaddleError`.
- Add `CITATION.cff`, `codemeta.json`, and `.zenodo.json` with the author, version, licence, repository, and abstract of `rgflux`, and the Daw and Chandross (2021) mobility reference.
- Add `ffs::forward_flux_rate_from_counts`, which returns the forward flux rate from a measured flux and the trials and successes of each stage, without running dynamics. It evaluates the same product and quadrature sum as `ffs::forward_flux_rate`, with the binomial error of the counts and log-normal 95% bounds, and returns `ffs::FfsCountsEstimate`. `ffs::FfsEstimate` gains `interface_counts`, the `ffs::InterfaceCounts` of each stage of a dynamics run.
- Add Fortran 2008 bindings for the C ABI: the module `rgflux` in `fortran/rgflux.f90` with `pafi_handle` and `ohtst_handle`, built by meson with `-Dfortran=enabled`. The handles, the callback trampolines and their tests are the PAFI and OH-TST parts of the Fortran layer of `rgsaddle`, with the `rgflux_` prefix.
- Add PafiConfig::translation_invariance and FluxError::AmbiguousTranslationMode so a rigid-translation probe that cannot be resolved from its finite-difference uncertainty is reported, or declared per axis, instead of being guessed.
- Add a fixed-cell PAFI scan of the signed displacement between the mass-weighted centres of mass of two atom groups.
- Add a smart-sampling generalized Langevin thermostat to the native engine through ThermostatConfig::noise, applied to the momenta tangent to a holonomic constraint.
- Add adaptive PAFI plane placement with monitor equidistribution, spectral-tail refinement, and replicate pooling that removes the Jensen bias of averaged per-replicate rates.
- Add the `cu_reference` module packaging the Daw and Chandross Table II copper vacancy mobility parameters (190 Angstrom^2/ps and 0.67 eV), `published_copper_mobility`, `published_mobility_a2_per_ps`, `mobility_a2_per_ps`, `run_npt_lattice`, and `cu_vacancy_comparison`, while refusing until `rgpot-core` exports EAM table constructors.
- Add the `cu_vacancy_adaptive` example exercising `cu_reference::cu_vacancy_comparison` as an explicit diagnostic until `rgpot-core` exports `eam_table_from_file` and `eam_table_from_data`.
- Add the `opes` module with multithermal OPES following PLUMED `OPES_EXPANDED` over `ECV_MULTITHERMAL`: `OpesMultithermal` with fixed, automatic, and listed temperature ladders and PLUMED-compatible state files that record \(T_0\), \(k_{\mathrm{B}}\), the temperature range, and the MD step and refuse a restart that changes them, `from_plumed_state` reading a PLUMED state only with the \(T_0\) and \(k_{\mathrm{B}}\) it was written at, `OpesMultithermalSurface` scaling any `ForceSurface` force by \(1 + dV/dU\), `run_opes_multithermal` on a `DynamicsEngine`, and `MultithermalReweighting` returning per-frame weights, averages, and \(\Delta F(T)\) for any temperature in the ladder.
- Add the optional `capi` feature with a Cartesian PAFI C ABI (`include/rgflux.h`, `rgflux_pafi_*`) whose config, result, callback and status layouts match `rgsaddle`.
- Added `engine::md_session::MdSessionEngine` (feature `rgpot-md-session`), a live
  engine over `rgpot_core::md_session`. It scales masses so kinetic and thermal
  energies are both in eV, starts a new random stream with every new state,
  returns the hyperplane multiplier of every step, and refuses a hyperplane normal
  that does not translate rigid groups as a whole. The `session_pafi` example
  samples one plane of a straight solvent-translation path.
- Ignored live nblib session tests check the shifted LJ multiplier, a harmonic-confined quadrature, and plane residual, temperature, and metric.
- Publish the documentation site at https://rgflux.rgoswami.me/ from `main`, with the rustdoc pages of every feature under `rustdoc/`, a sitemap, canonical page links, `llms.txt` at the site root, a landing page that maps each quantity to its how-to and equations, and a page on citing the crate.
- The C ABI of the `capi` feature gains OH-TST transmission at ABI minor 1: `rgflux_ohtst_create`, `rgflux_ohtst_set_config`, `rgflux_ohtst_run`, `rgflux_ohtst_result`, `rgflux_ohtst_curve`, `rgflux_ohtst_free` and `rgflux_ohtst_abi_stamp`, with `rgflux_ohtst_config_t` and `rgflux_ohtst_result_t` in `include/rgflux.h`. A run samples the plane and returns the Bennett-Chandler transmission coefficient. The layouts and the six session functions are those `rgsaddle.h` exported as `rgsaddle_ohtst_*`.
- The path-based kinetics of `rgsaddle` live here now. `pafi::cartesian` is projected average force integration in the Cartesian metric over a `rgsaddle::PointSurface`, with the overdamped walk or a `HyperplaneSampler`, the projected-gradient estimator and trapezoid integration. `kappa::surface` is Bennett-Chandler shooting with uniform-mass BAOAB on a `PointSurface`. `defect_pair` is the defect-pair rate catalogue and `pair_network` the network built from it. The `pafi-repro` feature enables the reference replay test.

### Developer

- `cog bump` cuts a release: `cog.toml` hooks set the version in `Cargo.toml`, copy it with cogapp and `ci/version/sync_json_versions.py`, build the changelog with towncrier and render `CHANGELOG.md` from it, and CI checks every copy.
- Development instructions now separate feature sets that work without
  `liblammpc` from lammpc-enabled checks, and CI constructs the runtime library
  path without adding the working directory.

### Changed

- `cu_reference::BOLTZMANN_EV_PER_K` is public and is the one Boltzmann constant of the crate, 8.617333262145177e-5 eV/K, the nearest double to \(k/e\) from the exact SI values. The module held 8.617333262145e-5 privately (2.1 parts in 10^{14} lower), and the nblib test and the `session_pafi` example wrote 8.617333262e-5 (1.7 parts in 10^{11} lower); they now read the constant. The copper test wrote the thirteen-digit literal twice and now reads `rgsaddle::BOLTZMANN_EV_PER_K` as the rest of that file does.
- `defect_pair` and `pafi::group_displacement_scan` take their periodic wrap from `minimage::Cell::displacement` instead of two private fractional roundings. The method is the same fractional wrap, and two results change. `group_displacement_scan` read only the lower triangle of the cell (entries 0, 3, 4, 6, 7, 8) and took entries 1, 2 and 5 as zero; that was a bug for a cell whose lattice vectors are not in lower-triangular form, where group members were unwrapped and the centre displacement was wrapped along the wrong vectors. All nine entries are read now, a lower-triangular or orthorhombic cell gives the same images as before, and a singular cell is refused. At an exact half cell an orthorhombic cell now maps both \(+L/2\) and \(-L/2\) to \(-L/2\), where rounding half away from zero mapped \(-L/2\) to \(+L/2\).
- `rgflux` now depends on `rgsaddle` 0.7.0, `rgmin` 0.9.0 and (for tests) `rgpot-pair` 3.8.0 from crates.io, with no git dependencies, so it can be published.
- Depend on `rgpot-core` 3.8.0, the first release with `md_session` and the plane metric that `MdSessionEngine` reads.
- Take `rgsaddle` 0.6.0 at the revision that moved `minimage`, `linkcell`, and `rgmin` onto crates.io, and `rgmin` 0.8.0 from crates.io instead of a git revision. A crate that depends on both `rgflux` and that `rgsaddle` revision now builds one copy of `rgsaddle`, `rgmin`, and `minimage`.

### Fixed

- `LammpcEngine` now rejects unsupported colored-noise thermostats instead of classifying them as canonical while running white-noise or NVE dynamics.
- `OpesMultithermalSurface` returns `FluxError::NonFinite` instead of returning and recording an infinite biased energy when a finite \(U\) and \(V(U)\) sum past `f64::MAX`, and `MultithermalReweighting::average` returns `FluxError::NonFinite` when the weighted mean, a linearized deviation, or the standard error of finite observables overflows instead of reporting an infinite standard error. `OpesMultithermal::new` checks the thermostat temperature only when `OpesMultithermalConfig::temperature` does not replace it.
- `pafi::FreeEnergyProfile::reactant_log_partition` is the log of the doubled-trapezoid reactant partition `2 * integral of exp(-(F(s) - F(s_0)) / kT) ds` up to the dividing segment, formed in log space, and `normalized_log_rate` is `0.5 * ln(kT / (2 pi)) - Delta F / kT - reactant_log_partition`. The normalized rate follows the sampled reactant well and no longer takes the Gaussian partition `sqrt(2 pi kT) / omega_0`; `reactant_frequency` stays on the profile as a diagnostic. `pafi::pafi_profile` accepts a reactant image that is not stationary when the mass-weighted Hessian off the zero modes is positive definite, and certifies it with a dense eigensolver for up to 128 coordinates.
- A non-finite PAFI profile `standard_error` now returns `FluxError::NonFinite` instead of a profile with an infinite entry. The partial trapezoid sum behind the truncation term of `barrier_error` and `standard_error` rejects a NaN arc, no longer overflows for large gradients of opposite sign, and returns `FluxError::NonFinite` when its result is not finite. Results for ordinary input are unchanged to 1e-12.
- Allow PAFI sampling above 128 coordinates by skipping dense reactant-Hessian certification while retaining finite-force and positive projected-curvature checks.
- Give the git install line in `README.md` and on the getting-started page. `cargo add rgflux` without `--git` fails, because the crate has no crates.io release.
- Lammpc configuration updates and failed steps preserve the last accepted
  Rust-side state. A failed step restores that state. The session is
  recreated only when the step error is a lammpc backend error. Another
  step error, including an unavailable backend, does not recreate the
  session. Timesteps are compared relatively. `pair_style`, `pair_coeffs`,
  `boundary` and `suffix` reject non-ASCII text, NULs, newlines, carriage
  returns, and semicolons. `extra_setup` omits empty lines and lines made
  only of spaces and tabs. A line of only a newline, carriage return,
  vertical tab, or form feed is rejected. Every other line must be ASCII.
  Leading spaces and tabs are kept, and the first word must be `neighbor`,
  `neigh_modify`, `comm_modify` or `pair_modify`. Non-ASCII text, a NUL,
  a newline, a carriage return, and a semicolon are rejected before the
  forbidden-word scan. The words `if`, `partition`, `shell`, `jump`,
  `python`, `label` and `next` are rejected when the command-text
  check has passed, as is `include` except as the `neigh_modify`
  keyword followed by a group id. When the scan finds no forbidden
  word, quotes, `$`, `&`, `#`, and ASCII controls other than tab are
  rejected. An engine whose session cannot be recreated after a lammpc
  error is poisoned. Later fallible methods and force evaluation return
  an error. Infallible getters return the last accepted state.
- Project RgpotSessionEngine positions and velocities onto an active hyperplane in the constructor, in set_positions, set_velocities, set_constraint, and shoot_velocities.
- Quote the output that `examples/ohtst_tutorial.rs`, `examples/ohtst_tutorial.py`, and `examples/howto_convergence.rs` print. The plane turn, the BAR and MBAR work, and the two rates of the OH-TST tutorial and the effective sample count of the refused PAFI run had drifted from the programs.
- Reject a missing or non-finite hyperplane constraint multiplier during burn-in, as production sampling already does.
- Report RgpotSessionEngine kinetic energy in eV and draw Maxwell-Boltzmann velocities with the metal-unit mass factor.
- The PAFI dividing-plane search finds the roots of each segment's cubic force by bracketing them between the critical points of the cubic, so a leading coefficient of any magnitude, including values between `1e-15` and `1e-8` of the others, no longer loses the interior maximum to cancellation.
- The PAFI dividing-plane search scales each derivative weight by the segment width before multiplying it by a plane mean, so the interpolant slopes no longer underflow to zero for a plane spacing near `1e155` or overflow for a spacing near `1e-150`, which had moved the dividing plane and the barrier or ended in an unrelated reactant-partition error. The segment endpoints use the integrated plane values, so the barrier is never below the highest sampled plane, and a slope or interior value that is not finite returns `FluxError::NonFinite` instead of dropping that segment from the search.
- The PAFI quadrature no longer overflows `h * h` for a plane spacing above the square root of the `f64` range, and the sensitivity of the reactant log partition to each plane free energy divides the bounded node fraction by `kbt` last, so a tiny `kbt` times a tiny partition no longer underflows to an infinite sensitivity.
- The PAFI reactant Hessian is symmetrized in mass-weighted coordinates before the eigensolver, so the central-difference truncation of each column no longer leaves an asymmetric matrix on an anharmonic surface with unequal masses.
- The lammpc CI job checks out a lammpc commit that is on main. The previous pin is absent from every lammpc branch, so a normal clone stopped with "reference is not a tree" and the job could not build liblammpc. The job now reads the LAMMPS release tag with scripts/build_lammps.sh --print-tag, which is the tag that script builds.
- The session_pafi example now refuses fewer than seven arguments with a usage line before opening the engine.

## [0.2.1] - 2026-11-22

### Developer

- The end-plane standard-error cap sweep now draws its two trial profiles from
  independent random streams. The cap sums the two profile variances, so profiles
  that share a seed can agree on every common plane and understate the
  disagreement budget. Tests now verify that the two streams share no plane seed
  and that the trial differences have the variance the cap assumes.
- The native-engine integration tests now check constrained forces, kinetic temperature, PAFI barriers, and normalized rates across friction values and both RATTLE and SHAKE, including negative controls at an incorrect temperature.

### Changed

- `KappaConfig::default().commit_checkpoints` is `0`.
  `kappa::bennett_chandler::shoot_reactive_trajectories` and
  `shoot_bennett_chandler` integrate each half-trajectory for
  `ShootingConfig::steps`. Early commitment stays opt-in through
  `ShootingConfig::kappa` and requires a positive checkpoint count together
  with a strictly positive `commitment_distance`. Invalid criteria return a
  typed configuration error.

### Fixed

- `hyperplane::sample_hyperplane`, `ohtst::optimize_hyperplane`, and `pafi::pafi_profile` now return `FluxError::InvalidConfig` when the engine thermostat does not provide canonical sampling. White noise with `gamma = 0` is NVE dynamics, which samples an energy shell started at the anchor and not the canonical ensemble, so the constrained mean force, OH-TST curvature probe, and PAFI barrier it gave were biased with no error reported. A supported colored-noise thermostat remains canonical at `gamma = 0`. The OH-TST reactant curvature is that same canonical average, and `optimize_hyperplane` refuses NVE with the same error before it snapshots the engine or starts the reactant search. In a canonical regime the sampled mean force and the profile do not depend on the friction, the constraint scheme, or the thermostat temperature beyond the `k_B T` in the reference; the documentation now says so.
- `ohtst::optimize_hyperplane` and `ohtst::optimize_hyperplane_from_minimum` now compare the normal slope \(\lvert -\mathbf{n} \cdot \mathbf{F} \rvert\) at the seed plane against the physical force tolerance `OhtstConfig::reactant_fmax` instead of `stats::SERIES_FLAT_TOL`, so a seed plane placed on a relaxed saddle with force round-off keeps its offset directly.

## [0.2.0] - 2026-11-21

### Breaking

- `FreeEnergyProfile::reactant_partition`, `normalized_rate` and
  `normalized_rate_error` are `Option<f64>` instead of `f64`.
  `reactant_log_partition` and `normalized_log_rate` stay authoritative for every
  finite value, and a finite log stays on the profile.
  `reactant_partition` and `normalized_rate` are `None` when the exponential of
  that finite log overflows or underflows.
  `normalized_rate_error` holds `exp(normalized_log_rate + ln(sigma))`, where
  sigma is `barrier_error` divided by k_B T; it is `Some(0.0)` when sigma is zero
  and `None` only when that exponential overflows, underflows, or is not finite.
- `PafiConfig::zero_temperature_tol` is `Option<f64>` instead of `f64`.
  `None`, the default, scales the tolerance with `planes`.
  An explicit value is used at every plane count, including a value equal to the
  tolerance at the default plane count.

### Added

- `kappa::bennett_chandler::shoot_reactive_trajectories` and `shoot_bennett_chandler` support opt-in early commitment through `ShootingConfig::kappa`. Fixed-length shooting remains the default. Enabling the optimization requires an explicit positive checkpoint count and signed-distance threshold; invalid criteria return a typed configuration error.
- `OhtstConfig::reactant_fmax` sets the largest force component accepted at the OH-TST reactant minimum, default `1e-6`, so a reactant relaxed to the rounding floor of its forces gives a rate instead of stalling. The reactant is relaxed with the `rgmin` L-BFGS solver, and a relaxation that ends above the tolerance returns `FluxError::ReactantNotRelaxed`. `ohtst::relax_reactant` relaxes a reactant once, and `ohtst::optimize_hyperplane_from_minimum` evaluates an exit from a supplied `ReactantMinimum` after checking its force against the tolerance.

### Developer

- The PAFI rate standard-error cap now bounds only the lower tail of the
  Hermite barrier estimate, with a one sided normal quantile in place of the
  two sided one, so the cap meets its stated failure budget. The standard-error
  caps have opt-in fixed-seed sweeps that require the observed failure rate to
  stay within the per-assertion budget. Run
  `cargo test --features rgpot -- --ignored sweep` to execute all six: five
  native sweep tests and one rgpot sweep test.

### Fixed

- Hermite mean-force integration now rejects non-finite gradients with `FluxError::NonFinite`, matching `SimpsonIntegral` and preventing NaN or infinity values from producing a successful cumulative profile.
- PAFI integrates the plane means with the cubic Hermite rule and takes the barrier from the global maximum of that interpolant, including a maximum that is not next to the highest sample. Two planes reduce the rule to the trapezoid rule, three planes are exact for a quadratic gradient, and four or more planes are exact for a cubic gradient. `reactant_log_partition` and `normalized_log_rate` stay the log of the reactant partition and of the normalized rate, now `ln(sqrt(2 π kT) / ω_0)` and `ln(ω_0) - ln(2π) - ΔF / kT` from the reactant Hessian at the first image. `FreeEnergyProfile` also reports `dividing_arc`, `reactant_frequency`, and `quadrature_residual`. The zero-temperature check remains the trapezoid comparison and keeps its default tolerance.
- Report the PAFI truncation instead of a silent zero. `standard_error` and `barrier_error` combine the batch-means plane-force error with the absolute difference between the cubic Hermite integral and the trapezoid rule on the same nodes. `MeanForceIntegral` is the seam for another deterministic rule; `SimpsonIntegral` is composite Simpson and rejects an even plane count rather than falling back. There is no in-crate Gaussian process.
- The free-energy `standard_error` and `barrier_error` are a scaled
  Euclidean norm of the weighted plane uncertainties. A finite uncertainty
  whose square overflows stays finite.

## [0.1.0] - 2026-11-19

### Added

- `ffs::forward_flux_rate` computes direct Forward Flux Sampling transition rates across ordered reaction-coordinate interfaces over any `DynamicsEngine`, with batch-means initial escape flux uncertainty, cluster-variance conditional stage probabilities, and engine state restoration.
- `hyperplane::sample_hyperplane` samples the mean holonomic constraint force and retained configurations of a plane, and `ohtst::optimize_hyperplane` places the offset of a fixed-normal plane on its stationary surface and returns the harmonic hyperplanar TST rate with a delta-method standard error.
- `pafi::pafi_profile` and `pafi::pafi_profile_dyn` turn the images of a converged reaction path into a free-energy profile, barrier, dividing plane, and normalized rate with propagated standard errors. They sample hyperplanes orthogonal to a mass-metric spline through the images, check the path force against the zero-temperature energy change, add rounds of sampling until an optional target error is reached, and restore the engine on return.
- Added an optional `lammpc` feature with `engine::lammpc::LammpcEngine`, a direct `DynamicsEngine` backend over `lammpc_session_*` for LAMMPS-driven trajectories.
- Initial `rgflux` crate scaffold: the `DynamicsEngine` trait and native BAOAB/RATTLE reference backend, feature-gated `rgpot` static PES and `rgpot-session` MD session (`openmm`, `nblib`, `lammps`) adapters, batch-means and stationarity diagnostics in `stats`, the Bennett-Chandler reactive-flux estimator in `kappa::bennett_chandler`, and the `network` module layout.

### Developer

- The curved PAFI integration test now compares the last free-energy increment with the one from a path that continues past it, so natural spline endpoints fail the test. It runs 9 planes with the default time step and the default zero-temperature tolerance. `cargo test` builds with `opt-level = 2` through `[profile.test]`, and the curved test takes 0.7 s instead of 44 s.

### Changed

- Depend on the crates.io releases of `rgsaddle` 0.5.0, `rgmin` 0.6.0, and `rgpot-core` 3.7.0 with caret requirements, so downstream builds can unify patch releases. Only the `lammpc` feature enables the `rgpot-core` `profile` and `schema` features, so `rgpot` and `rgpot-session` build without the `capnp` CLI.
- The value stored by default in `PafiConfig::zero_temperature_tol` is now about 2.6% instead of 1%. The zero-temperature check compares the path-force integral discrepancy with this dimensionless tolerance after dividing by the larger of one engine energy unit and the endpoint energy change magnitude. While the field retains its default value, the effective tolerance scales as `2 (pi^2 / 12) / (planes - 1)^2`; an explicitly different value is used unchanged.

### Fixed

- `ffs::forward_flux_rate` restores positions, velocities, the periodic cell, the thermostat, and the holonomic constraint on return, and leaves the stochastic stream where the flux and trial reseeds put it. `ohtst::optimize_hyperplane` takes the flux mass from `rgsaddle::flux_mass`, keeps a length mismatch on `FluxError::Shape`, and keeps a non-positive mass on `FluxError::InvalidConfig`.
- `stats::batch_means` returns the first sample as the mean of a series that is constant up to rounding, so identical non-dyadic samples are no longer averaged to a neighbouring float.
- Compute the PAFI reactant partition in log space with shifted log-sum-exp trapezoid quadrature so deep free-energy wells no longer overflow the partition integral. Propagate `ln Z_R` through normalized rate evaluation and uncertainty propagation while retaining legacy linear-rate and partition fields for compatibility.
- Correct PAFI mass-metric projection, spline geometry, adaptive sampling, profile integration, uncertainty propagation, and engine-state restoration.
