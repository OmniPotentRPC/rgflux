# Projected average force integration (PAFI) benchmark

This benchmark compares the native projected-average-force integrator with the LAMMPS `fix pafi` implementation driven by the upstream PAFI package.

## Preregistered protocol

- Potential: finite Morse dimer, with `D=1`, `rho=6`, `r_e=1`, and cutoff 4. The native side calls the pinned `rgpot-pair` kernel. The comparator uses LAMMPS `morse/omp` with the same constants.
- Straight path: symmetric dimer stretch from `r=1.0` to `r=1.4`, with 9 and 17 planes.
- Curved path: symmetric rotation of the equilibrium dimer through a quarter circle, with 17 and 33 planes.
- Temperatures: 0.05, 0.1, and 0.2 in reduced units.
- Production counts: 64, 128, and 256 samples per plane after 128 burn-in steps.
- Matched setting: time step 0.002, friction 1.0, masses 1, identical seeds and path nodes, and zero-temperature tolerance 0.01.
- Thread cells: one thread on one fixed core and four threads on four fixed cores. The native scalar pair surface has one effective evaluation thread; the four-core placement is retained and reported.
- Replication: 12 independent runs per engine and cell. Engine order is reversed on alternating rounds. Failures and zero-temperature rejections remain in the data; there are no rescue runs.
- Statistics: medians and interquartile ranges, standard errors across independent runs, Mann-Whitney p-values, Fisher exact p-values for completion rates, and an A/A profile-noise band from adjacent independent native runs.

No sampled dimer configuration approaches a periodic image or the cutoff, so no neighbour-list ambiguity enters this coverage case. The native dimer is otherwise unconfined, while the comparator uses a box wider than twice the cutoff. Potential evaluation is delegated to the canonical rgpot kernel. The native integrator continues to use the pinned rgmin and rgsaddle stack. No local potential, neighbour-list, or minimum-image implementation is present in the benchmark runner.

## Exact constrained dimer reference

Write the relative coordinate as `q = x_2 - x_1` and preserve the centre of mass with `x_1 = -q/2` and `x_2 = q/2`. For unit Cartesian masses, the straight path has mass-weighted arc `ds = dr/sqrt(2)` and unit hyperplane normal

```text
n = (-e_x, +e_x)/sqrt(2).
```

The constraint `n dot x = r/sqrt(2)` therefore fixes `q_x = r`. The Morse energy is

```text
U(R) = D [exp(-2 rho (R/r_e - 1)) - 2 exp(-rho (R/r_e - 1))].
```

An unrestricted Morse dimer has infinite transverse configurational volume because `U(R)` tends to zero. The unconfined native system therefore has no normalized global constrained free energy, and the finite comparator box defines a different dissociated-state measure. A common finite exact reference therefore requires an explicit metastable basin. The exact reference uses the interacting basin `R <= R_c`, with `R_c=4`, matching the declared pair cutoff. Integrating the transverse polar coordinate gives the one-dimensional partition integral

```text
Z_straight(r,T) = 2 pi integral_r^R_c R exp[-U(R)/T] dR,
F(r,T) - F(r_0,T) = -T log[Z_straight(r,T)/Z_straight(r_0,T)].
```

The constant delta-function and centre-of-mass factors cancel in the ratio. Equivalently,

```text
dF/dr = T r exp[-U(r)/T] / integral_r^R_c R exp[-U(R)/T] dR.
```

The PAFI projected sample is written from path anchor `a(s)`, unit plane normal `n(s)`, and constrained multiplier `lambda` as

```text
lambda [dc/ds - (x-a) dot dn/ds],  c(s) = n(s) dot a(s).
```

The second term is the moving-hyperplane Jacobian, or entropic curvature correction. It vanishes on the straight path because `dn/ds=0`. The conversion between `dF/dr` and the projected mean force is exactly cancelled by `ds=dr/sqrt(2)` when the profile is integrated. Thus no energy-unit, Boltzmann-constant, path-tangent, or plane-spacing convention enters this reference.

The LAMMPS comparator uses a periodic cubic box of side `L=20` for that same reference. Its transverse minimum-image square gives a different, also exact, one-dimensional partition because the noninteracting region must be retained:

```text
Z_periodic(r,T) =
  L^2 + 2 pi integral_r^R_c R [exp(-U(R)/T) - 1] dR.
```

Its exact straight barriers are approximately 0.62821, 0.30913, and 0.04230 at `T=0.05`, `0.1`, and `0.2`. These are the proper equilibrium references for LAMMPS. No corresponding finite global native reference exists: after removing centre-of-mass volume, the native transverse integral still diverges.

For the curved path, `q = r e_r(theta)` and `ds = r dtheta/sqrt(2)`. Its normal is proportional to `(-e_theta,+e_theta)`, so the hyperplane fixes `q dot e_theta = 0`. In the circular basin the remaining `(q dot e_r,q_z)` integral is

```text
Z_curved(theta,T) = 2 pi integral_0^R_c R exp[-U(R)/T] dR,
```

which is independent of `theta`. The exact curved free-energy profile is therefore zero. The changing-normal Jacobian in PAFI is precisely the term required to recover this rotational invariance.

For the periodic cube, the principal-cell plane section rotates with the path. Its exact curved partition is

```text
Z_periodic(theta,T) =
  L^2 / max(|cos(theta)|, |sin(theta)|)
  + 2 pi integral_0^R_c R [exp(-U(R)/T) - 1] dR.
```

The finite-box curved profile is therefore not globally zero, although the interacting-basin profile is. This boundary effect is negligible only while sampling remains local to the bound dimer.

The exact comparison shows that the preregistered 128-step burn-in leaves the transverse coordinate unequilibrated. The restricted-basin barriers are 0.722869, 0.516477, and 0.227950, while the finite-periodic LAMMPS barriers are approximately 0.62821, 0.30913, and 0.04230. Sampled barriers remain near the zero-temperature rise. The cause is insufficient transverse equilibration and different or undefined global ensembles, rather than `k_B`, units, quadrature spacing, the PAFI Jacobian formula, or tangent normalization. No setting is changed after this observation.

## Periodic vacancy coverage

The many-atom case is a nearest-neighbour vacancy hop in a periodic 3 by 4 by 4 conventional face-centered cubic (FCC) cell. Removing one site leaves 191 atoms. The cell uses a 3.92 Ångström lattice constant, 195.084 atomic mass units, and a shifted platinum-parameter Morse potential with `D_e=0.7102 eV`, `a=1.6047 1/Å`, `r_e=2.897` Ångström, and a 5.5 Ångström cutoff. The cutoff is less than half the shortest cell length.

The native surface is `rgpot.MorsePot`; its canonical neighbour machinery supplies the link-cell or vesin walk and minimum-image displacement. The comparator uses LAMMPS `morse/omp`, `pair_modify shift yes`, and exactly the same constants. The benchmark suite contains no local potential, neighbour-list, or minimum-image implementation.

For this vacancy benchmark, the endpoints move one nearest-neighbour atom into the vacant site. A pinned rgsaddle nudged elastic band (NEB) calculation generates the shared nine-image pathway from those endpoints using `BandConfig::default()`, a periodic `Cell`, and the documented default convergence criterion. The rgsaddle revision, iteration count, and terminal maximum force are stored with the path and copied into the result data.

The vacancy grid was declared before collection: 17 and 33 PAFI planes; `k_B T=0.025`, `0.05`, and `0.075 eV`; 256 production samples after 128 burn-in steps; 12 seeds per engine and cell; one and four requested threads on fixed core sets. The 191-atom rgpot surface uses one effective evaluation thread in both requested-thread cells; the benchmark driver now requires that effective count explicitly. The matched setting remains time step 0.002, friction 1.0, and zero-temperature tolerance 0.01. Engine order is reversed on alternating rounds. Rejections are results and are not rerun.

## Build

Build both native executables in release mode. `bench/pafi/Cargo.toml` names commits of `main` with the `rgflux`, `rgpot`, and `rgsaddle` sources that `metadata.json` records, and pins `ndarray` to 0.17.2, `pyo3` to 0.29.3, `serde` to 1.0.230, and `serde_json` to 1.0.157. `bench/pafi/Cargo.lock` locks every other version. Cargo fetches the sources itself, so the build needs no checkout of them.

```sh
cargo build --release --locked \
  --manifest-path bench/pafi/Cargo.toml \
  --target-dir <native-build-dir>
```

`<native-build-dir>/release` then contains `rgflux-pafi-bench` for the dimer and `rgflux-pafi-vacancy` for the vacancy. The retained campaign built the same sources from a generated manifest, with the crate versions recorded in `metadata.json`. `bench/pafi/deny.toml` is the dependency policy of this build: it allows the pinned repositories, which the policy of rgflux forbids.

Alongside that native build, compile the pinned rgpot Python package with release optimization, Python bindings, and the canonical fast neighbour stack enabled, leaving runtime instruction-set architecture (ISA) dispatch off.

Configure LAMMPS in release mode with shared libraries, Message Passing Interface (MPI), OpenMP, `EXTRA-FIX`, `OPENMP`, `MANYBODY`, `MOLECULE`, and `REPLICA`. Install its Python bindings and the PAFI driver from the recorded source revisions. Place the installed shared LAMMPS library beside the Python binding before running.

## Run

Choose CPU sets from the process affinity reported by the operating system. Run the complete preregistered grid:

```sh
python3 bench/pafi/run_campaign.py \
  --native-bin <native-build-dir>/release/rgflux-pafi-bench \
  --python <python-executable> \
  --reference-script bench/pafi/run_reference.py \
  --rgflux-source <rgflux-source> \
  --rgpot-source <rgpot-source> \
  --rgsaddle-source <rgsaddle-source> \
  --lammps-source <lammps-source> \
  --pafi-source <pafi-source> \
  --raw-dir bench/pafi/raw/dimer \
  --metadata bench/pafi/raw/metadata.json \
  --straight-planes 9,17 \
  --curved-planes 17,33 \
  --temperatures 0.05,0.1,0.2 \
  --sample-counts 64,128,256 \
  --burn-in 128 \
  --replicates 12 \
  --time-step 0.002 \
  --friction 1.0 \
  --zero-temperature-tolerance 0.01 \
  --high-threads 4 \
  --native-effective-threads 1 \
  --one-core-set <one-core> \
  --high-core-set <four-cores>
```

Raw logs and per-run work directories are scratch. Each raw record, `manifest.json`, and `metadata.json` are written under `bench/pafi/raw`, which is the directory `analyze.py` reads by default. The committed tree keeps each campaign's manifest and records as one archive, `bench/pafi/raw/dimer.tar.xz` and `bench/pafi/raw/vacancy.tar.xz`, made by `python3 bench/pafi/pack_raw.py --raw-dir bench/pafi/raw/<campaign> --output bench/pafi/raw/<campaign>.tar.xz`. The archive is deterministic and omits logs and work files. `analyze.py` reads `bench/pafi/raw/<campaign>` when that directory exists and the archive otherwise. Aggregate the completed campaign:

```sh
python3 bench/pafi/analyze.py \
  --output-json bench/pafi/results.json \
  --output-markdown bench/pafi/results.md
```

`analyze.py` reads `bench/pafi/raw/dimer`, `bench/pafi/raw/vacancy`, `bench/pafi/raw/vacancy-path.json`, `bench/pafi/raw/vacancy-static.json`, and `bench/pafi/raw/metadata.json` unless those paths are overridden. If `metadata.json` or a raw record named by `manifest.json` is absent, it exits with `metadata.json is missing` or `raw record is missing` without writing a traceback.

The cargo checks in `tests/pafi_coverage_gates.rs` run these scripts with the interpreter named by `PAFI_PYTHON`, or else the first of `python3` and `python` on `PATH`. `analyze.py` needs Python 3.10 or newer, and a check that finds an older or missing interpreter stops with that requirement stated. The analyzer test passes when `unittest` prints `Ran N tests` followed by `OK`; warnings printed after that line leave the pass status intact. By default, `cargo test` runs the standard-library checks without compiling `pafi-vacancy-coverage` or importing NumPy and SciPy. Enabling `--features pafi-python` compiles the `pafi-vacancy-coverage` `pyo3` example (requiring `python3-dev` and `LIBRARY_PATH` containing `sysconfig.get_config_var("LIBPL")`) and runs `RegenerationTests` in `bench/pafi/test_analyze.py`, which requires the pinned packages in `bench/pafi/requirements.txt` (`numpy==2.5.5` and `scipy==1.18.1`, matching `bench/pafi/raw/python-lock.txt`):

```sh
python3 -m pip install -r bench/pafi/requirements.txt
LIBRARY_PATH="$(python3 -c 'import sysconfig; print(":".join(dict.fromkeys(filter(None, (sysconfig.get_config_var("LIBPL"), sysconfig.get_config_var("LIBDIR"))))))')" \
  cargo test --locked --features pafi-python
```

The retained campaign rejected the curved, 17 plane, `k_B T=0.05`, 64 sample run with seed 1036330 and the error `PAFI reactant partition must be finite and positive`. The cargo test below and the wrapper after it guard that existing behaviour. They exercise unchanged rgflux library code, pass on the sources from before this benchmark existed, and check only the rejection status and error string as a fixed-behaviour guard. The quadrature has no reactant interval when the dividing plane sits at index zero, which gives a zero partition; the guards verify the rejection outcome and message rather than the dividing index. The release benchmark crate includes the cargo test:

```sh
cargo test --release --locked \
  --manifest-path bench/pafi/Cargo.toml \
  --target-dir <native-build-dir> \
  reproduces_zero_width_reactant_partition
```

The command-line wrapper guards the same retained seed:

```sh
python3 bench/pafi/repro_zero_width_reactant_partition.py \
  --native-bin <native-build-dir>/release/rgflux-pafi-bench
```

`analyze.py` labels a reactant partition rejection `reproduced_reactant_partition` only when the run has exactly the configuration in `REPRODUCED_REJECTION`, the configuration the wrapper builds its command from and checks in the printed record. Every other run with that error is `unclassified_reactant_partition`, because no record shows its cause.

Generate the vacancy path once from the pinned rgsaddle revision:

```sh
<native-build-dir>/release/rgflux-pafi-vacancy generate \
  --site-packages <rgpot-site-packages> \
  --output bench/pafi/raw/vacancy-path.json \
  --rgsaddle-sha <rgsaddle-sha>
```

`bench/pafi/raw/vacancy-path.json` is the nine image pathway from that command. Its iteration count and maximum force match the published vacancy summary. The command regenerates the file.

Run the complete vacancy campaign:

```sh
python3 bench/pafi/run_vacancy_campaign.py \
  --native-bin <native-build-dir>/release/rgflux-pafi-vacancy \
  --site-packages <rgpot-site-packages> \
  --path bench/pafi/raw/vacancy-path.json \
  --python <python-executable> \
  --reference-script bench/pafi/run_vacancy_reference.py \
  --rgflux-source <rgflux-source> \
  --rgpot-source <rgpot-source> \
  --rgsaddle-source <rgsaddle-source> \
  --lammps-source <lammps-source> \
  --pafi-source <pafi-source> \
  --raw-dir bench/pafi/raw/vacancy \
  --metadata bench/pafi/raw/metadata.json \
  --planes 17,33 \
  --temperatures 0.025,0.05,0.075 \
  --samples 256 \
  --burn-in 128 \
  --replicates 12 \
  --time-step 0.002 \
  --friction 1.0 \
  --zero-temperature-tolerance 0.01 \
  --high-threads 4 \
  --native-effective-threads 1 \
  --one-core-set <one-core> \
  --high-core-set <four-cores>
```

Evaluate the shared NEB images independently with the release comparator:

```sh
python3 bench/pafi/compare_vacancy_static.py \
  --lammps <lammps-executable> \
  --path bench/pafi/raw/vacancy-path.json \
  --work-dir <static-work-dir> \
  --output bench/pafi/raw/vacancy-static.json
```

`bench/pafi/raw/vacancy-static.json` in this tree is the retained comparator output. Its image energies are the `fcc_vacancy.static_energies` already stored in `bench/pafi/results.json`. A fresh `rgpot.MorsePot` evaluation of `bench/pafi/raw/vacancy-path.json` reproduced the rgflux image energies exactly. The command above regenerates the file from the vacancy path with LAMMPS.

## Regeneration

The campaign scripts write `bench/pafi/raw/metadata.json`. It records the `rgflux`, `rgpot`, `rgsaddle`, `rgmin`, LAMMPS, and PAFI commits when those checkouts are passed, the pinned native crate versions, importable package versions, the host, the seeds, and the command lines. Each reference run also writes `metadata.json` in its work directory before the engine starts. Dimer records land in `bench/pafi/raw/dimer/records` and vacancy records land in `bench/pafi/raw/vacancy/records`, with `manifest.json` beside each set.

`bench/pafi/raw/dimer.tar.xz` (509024 bytes, 1728 records and the manifest), `bench/pafi/raw/vacancy.tar.xz` (132088 bytes, 288 records and the manifest), `bench/pafi/raw/metadata.json` (19765 bytes), `bench/pafi/raw/python-lock.txt` and `bench/pafi/raw/toolchain.txt` are the inputs of the committed `results.json` and `results.md`. `analyze.py` with its default paths rewrites both files byte for byte, and `test_analyze.py` checks that. `metadata.json` keeps the two campaign command lines with local directories replaced by the placeholders used in this file; the per run commands follow from the campaign options, the manifest and the seed rule, and are not repeated.

The campaigns were rerun in full from the recorded sources and toolchain. They gave the same 2016 executions, the same 1655 accepted runs and the same 361 retained rgflux rejections as the earlier results, and every value in `results.json` outside the metadata, wall time, potential time, overhead and wall time p-value fields is unchanged. Those fields differ from the earlier run. Rerunning the static comparator and the pathway generator reproduced `bench/pafi/raw/vacancy-static.json` and `bench/pafi/raw/vacancy-path.json` byte for byte.

Summing each cell's median wall time multiplied by its successful-run count gives 632.3040078509895 seconds over 1655 successful runs. Rejected runs have no wall time in that aggregate. The figure covers execution alone and excludes building rgflux, rgpot, LAMMPS, and the PAFI driver.
