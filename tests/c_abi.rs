//! C programs against the shared library: one links it, one loads it by path,
//! and the parity programs compare it with an `rgsaddle` library.
//!
//! The parity tests need a `librgsaddle.so`: `RGSADDLE_CDYLIB` names it, and
//! `../rgsaddle/target/debug` is the default. Without one they skip, printing
//! the reason; with `RGFLUX_REQUIRE_RGSADDLE=1` they fail instead.
#![cfg(feature = "capi")]
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;
fn cdylib_dir() -> PathBuf {
    static D: OnceLock<PathBuf> = OnceLock::new();
    D.get_or_init(|| {
        let exe = std::env::current_exe().unwrap();
        let profile = exe
            .ancestors()
            .skip(1)
            .find_map(|d| {
                let n = d.file_name()?.to_str()?;
                if n == "deps" {
                    return d.parent().map(Path::to_path_buf);
                }
                if n == "out" {
                    let b = d.parent()?.parent()?.parent()?;
                    if b.file_name()?.to_str()? == "build" {
                        return b.parent().map(Path::to_path_buf);
                    }
                }
                None
            })
            .expect("profile");
        let name = profile.file_name().unwrap().to_str().unwrap().to_owned();
        let parent = profile.parent().unwrap();
        let root =
            |p: &Path| p.join(".rustc_info.json").is_file() || p.join("CACHEDIR.TAG").is_file();
        let (target, triple) = if root(parent) {
            (parent.to_path_buf(), None)
        } else if let Some(g) = parent.parent().filter(|p| root(p)) {
            (
                g.to_path_buf(),
                parent
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(str::to_owned),
            )
        } else {
            (parent.to_path_buf(), None)
        };
        let mut nested = target.clone();
        if let Some(t) = &triple {
            nested.push(t);
        }
        nested.push(&name);
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| env!("CARGO").into());
        let mut cmd = Command::new(cargo);
        cmd.args([
            "rustc",
            "--manifest-path",
            concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"),
            "--lib",
            "--locked",
            "--features",
            "capi",
        ])
        .arg("--target-dir")
        .arg(&target);
        if let Some(t) = &triple {
            cmd.arg("--target").arg(t);
        }
        match name.as_str() {
            "debug" => {}
            "release" => {
                cmd.arg("--release");
            }
            o => {
                cmd.arg("--profile").arg(o);
            }
        }
        cmd.args(["--crate-type", "cdylib"]);
        let o = cmd.output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        assert!(nested.join("librgflux.so").is_file());
        nested
    })
    .clone()
}
fn cc() -> Option<String> {
    [
        std::env::var("CC").ok(),
        Some("cc".into()),
        Some("gcc".into()),
    ]
    .into_iter()
    .flatten()
    .find(|c| Command::new(c).arg("--version").output().is_ok())
}
/// A compiled program, removed when dropped.
struct Program(PathBuf);
impl Drop for Program {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
/// Compile `tests/c/<name>.c` with `link` as its libraries.
fn compile(name: &str, link: &[&OsStr]) -> Option<Program> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/c")
        .join(name)
        .with_extension("c");
    compile_file(name, &source, link)
}
fn compile_file(name: &str, source: &Path, link: &[&OsStr]) -> Option<Program> {
    let Some(cc) = cc() else {
        eprintln!("no C compiler; skipping");
        return None;
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = std::env::temp_dir().join(format!("rgflux_{name}_{}", std::process::id()));
    let built = Command::new(cc)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
        .arg(source)
        .arg("-I")
        .arg(root.join("include"))
        .arg("-I")
        .arg(root.join("tests/c"))
        .args(link)
        .arg("-o")
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{name}: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    Some(Program(out))
}
fn text(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}
/// Run a program that links the library, and check that it reports each of
/// `marks`.
fn run_linked(name: &str, marks: &[&str]) {
    let library = cdylib_dir();
    let link = [
        OsStr::new("-L"),
        library.as_os_str(),
        OsStr::new("-lrgflux"),
        OsStr::new("-lm"),
    ];
    let Some(program) = compile(name, &link) else {
        return;
    };
    let output = Command::new(&program.0)
        .env("LD_LIBRARY_PATH", &library)
        .output()
        .unwrap();
    let said = text(&output);
    assert!(output.status.success(), "{name}: {said}");
    for mark in marks {
        assert!(said.contains(mark), "{name} did not report {mark}: {said}");
    }
}
#[test]
fn pafi_c_smoke() {
    run_linked("pafi_smoke", &["RGFLUX_PAFI_SMOKE_OK"]);
}
#[test]
fn pafi_transmission_c_abi() {
    run_linked(
        "pafi_transmission_abi",
        &["RGFLUX_PAFI_TRANSMISSION_ABI_OK"],
    );
}
#[test]
fn ohtst_c_smoke_and_layout() {
    run_linked(
        "ohtst_smoke",
        &["RGFLUX_OHTST_LAYOUT_OK", "RGFLUX_OHTST_SMOKE_OK"],
    );
}
/// The comparison is made of static assertions: the program compiles only
/// when every member agrees.
#[test]
fn the_wire_layouts_are_those_of_rgsaddle() {
    if let Some(program) = compile("rgsaddle_layout", &[]) {
        let output = Command::new(&program.0).output().unwrap();
        assert!(text(&output).contains("RGFLUX_RGSADDLE_LAYOUT_OK"));
    }
}
#[test]
fn a_host_that_links_nothing_runs_every_method_from_the_table() {
    let Some(program) = compile("abi_host", &[OsStr::new("-ldl"), OsStr::new("-lm")]) else {
        return;
    };
    let library = cdylib_dir().join("librgflux.so");
    let by_argument = Command::new(&program.0)
        .arg(&library)
        .env_remove("RGFLUX_LIBRARY")
        .output()
        .unwrap();
    let said = text(&by_argument);
    assert!(
        by_argument.status.success() && said.contains("RGFLUX_ABI_HOST_OK"),
        "{said}"
    );
    eprintln!("{said}");
    let by_environment = Command::new(&program.0)
        .env("RGFLUX_LIBRARY", &library)
        .output()
        .unwrap();
    assert_eq!(by_environment.stdout, by_argument.stdout);
}
/// The program of the C guide prints what the guide says it prints.
#[test]
fn the_program_of_the_guide_runs() {
    let guide = include_str!("../docs/orgmode/howto/c-abi.org");
    let block = |begin: &str, after: &str| {
        let text = after.split_once(begin).expect("block of the guide").1;
        text.split_once("#+end_src")
            .expect("end of the block")
            .0
            .to_owned()
    };
    let program = block("#+begin_src C\n", guide);
    let session = block(
        "#+begin_src console\n",
        guide.split_once(program.as_str()).unwrap().1,
    );
    let printed = session.lines().last().unwrap();
    let source =
        Program(std::env::temp_dir().join(format!("rgflux_guide_{}.c", std::process::id())));
    std::fs::write(&source.0, &program).unwrap();
    let Some(built) = compile_file("guide", &source.0, &[OsStr::new("-ldl")]) else {
        return;
    };
    let output = Command::new(&built.0)
        .arg(cdylib_dir().join("librgflux.so"))
        .output()
        .unwrap();
    let barrier = |line: &str| line.split_once(": ").unwrap().1.trim().to_owned();
    let said = text(&output);
    assert!(output.status.success(), "{said}");
    assert_eq!(barrier(&said), barrier(printed));
}
fn saddle_so() -> Option<PathBuf> {
    std::env::var_os("RGSADDLE_CDYLIB")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../rgsaddle/target/debug/librgsaddle.so")
                .canonicalize()
                .ok()
                .filter(|p| p.is_file())
        })
}
/// Print the reason a parity test has nothing to compare, or fail when the
/// comparison is required.
fn skip(reason: &str) {
    let required =
        std::env::var("RGFLUX_REQUIRE_RGSADDLE").is_ok_and(|v| !v.is_empty() && v != "0");
    assert!(
        !required,
        "RGFLUX_REQUIRE_RGSADDLE is set, so the parity tests may not skip: {reason}"
    );
    eprintln!("skipping the parity test: {reason}");
}
/// The lines agree word for word, a number within the relative `tolerance`.
fn same_line(theirs: &str, ours: &str, tolerance: f64) -> bool {
    let words =
        |line: &str| -> Vec<String> { line.split([' ', '=', ',']).map(str::to_owned).collect() };
    let (theirs, ours) = (words(theirs), words(ours));
    theirs.len() == ours.len()
        && theirs.iter().zip(&ours).all(|(a, b)| {
            a == b
                || matches!((a.parse::<f64>(), b.parse::<f64>()), (Ok(a), Ok(b))
                    if (a - b).abs() <= tolerance * a.abs())
        })
}
/// `name` prints one text for this library and for `rgsaddle`, every double
/// within the relative `tolerance`, where zero asks for the same bits. An
/// `rgsaddle` that forwards these calls loads this build of the library.
fn same_as_rgsaddle(name: &str, tolerance: f64) {
    let Some(saddle) = saddle_so() else {
        return skip("no librgsaddle.so; set RGSADDLE_CDYLIB");
    };
    let Some(program) = compile(name, &[OsStr::new("-ldl"), OsStr::new("-lm")]) else {
        return;
    };
    let flux = cdylib_dir().join("librgflux.so");
    let dump = |library: &Path, prefix: &str| {
        Command::new(&program.0)
            .arg(library)
            .arg(prefix)
            .env("RGFLUX_LIBRARY", &flux)
            .output()
            .unwrap()
    };
    let theirs = dump(&saddle, "rgsaddle");
    if text(&theirs).contains("dlsym rgsaddle_") {
        return skip(&format!("{} lacks the method", saddle.display()));
    }
    let ours = dump(&flux, "rgflux");
    for output in [&theirs, &ours] {
        assert!(
            output.status.success() && text(output).contains("RGFLUX_PARITY_DUMP_OK"),
            "{name}: {}",
            text(output)
        );
    }
    let [theirs, ours] = [theirs, ours].map(|o| String::from_utf8(o.stdout).unwrap());
    for (theirs, ours) in theirs.lines().zip(ours.lines()) {
        assert!(
            same_line(theirs, ours, tolerance),
            "{name}:\nrgsaddle {theirs}\nrgflux   {ours}"
        );
    }
    assert_eq!(theirs.lines().count(), ours.lines().count());
    eprintln!("{name}: as {}\n{ours}", saddle.display());
}
#[test]
fn pafi_is_identical_to_rgsaddle() {
    same_as_rgsaddle("pafi_parity", 0.0);
}
#[test]
fn ohtst_is_identical_to_rgsaddle() {
    same_as_rgsaddle("ohtst_parity", 0.0);
}
/// An `rgsaddle` with its own quadrature rule rounds the nodes `x` on
/// `[-1, 1]` differently. Newton's method leaves each within one unit of
/// roundoff of the root, so the two rules differ by at most 2.2e-16 in `x`.
/// That is 1.1e-16 in `lambda`, or 5.6e-15 of the smallest one here, 0.0199.
/// A weight moves by the fraction `2 |x| / (1 - x^2)` of the shift of its
/// node, at most 24.7 for eight nodes, which is 5.5e-15. The records do not
/// depend on the rule and are not negative, so neither sum cancels, and
/// 2e-14 covers all of it.
#[test]
fn lambda_integration_agrees_with_rgsaddle() {
    same_as_rgsaddle("hyperplane_parity", 2.0e-14);
}

mod pafi_transmission {
    use std::ffi::c_void;
    use std::mem::MaybeUninit;
    use std::ptr;

    use rgflux::capi::pafi_transmission::{
        RgfluxPafiTransmissionConfig, RgfluxPafiTransmissionReport, rgflux_pafi_transmission,
        rgflux_pafi_transmission_config_default,
    };
    use rgflux::capi::{
        RGFLUX_ABI_MAJOR, RGFLUX_ABI_MINOR, RGFLUX_ABI_MISMATCH, RGFLUX_INVALID_PARAMETER,
        RGFLUX_OK,
    };

    extern "C" fn quartic(
        _: *mut c_void,
        n: i64,
        x: *const f64,
        energy: *mut f64,
        gradient: *mut f64,
    ) -> i32 {
        assert_eq!(n, 1);
        unsafe {
            let q = *x;
            *energy = (q * q - 1.0).powi(2);
            *gradient = 4.0 * q * (q * q - 1.0);
        }
        0
    }

    struct Band {
        free: Vec<f64>,
        points: Vec<f64>,
        normals: Vec<f64>,
        offsets: Vec<i64>,
        starts: Vec<f64>,
    }

    fn band() -> Band {
        Band {
            free: vec![0.0, 1.0, 0.0],
            points: vec![-1.0, 0.0, 1.0],
            normals: vec![1.0; 3],
            offsets: vec![0, 1, 3, 4],
            starts: vec![-1.0, 0.0, 0.0, 1.0],
        }
    }

    fn config() -> RgfluxPafiTransmissionConfig {
        let mut cfg = MaybeUninit::uninit();
        unsafe {
            assert_eq!(
                rgflux_pafi_transmission_config_default(cfg.as_mut_ptr()),
                RGFLUX_OK
            );
            let mut cfg = cfg.assume_init();
            cfg.thermal = 0.05;
            cfg.friction = 0.0;
            cfg.time_step = 0.002;
            cfg.steps = 100;
            cfg.check_every = 25;
            cfg.shots = 32;
            cfg.blocks = 4;
            cfg.seed = 7;
            cfg
        }
    }

    fn shoot(
        cfg: &RgfluxPafiTransmissionConfig,
        band: &Band,
    ) -> (i32, RgfluxPafiTransmissionReport) {
        let mut report = MaybeUninit::<RgfluxPafiTransmissionReport>::zeroed();
        let status = unsafe {
            rgflux_pafi_transmission(
                cfg,
                1,
                band.free.len() as i64,
                band.free.as_ptr(),
                band.points.as_ptr(),
                band.normals.as_ptr(),
                band.offsets.as_ptr(),
                band.starts.as_ptr(),
                ptr::null(),
                Some(quartic),
                ptr::null_mut(),
                report.as_mut_ptr(),
            )
        };
        (status, unsafe { report.assume_init() })
    }

    #[test]
    fn c_pafi_transmission_selects_the_free_energy_maximum() {
        let (status, report) = shoot(&config(), &band());
        assert_eq!(status, RGFLUX_OK);
        assert_eq!(report.dividing, 1);
        assert_eq!(report.shots, 32);
        assert_eq!(report.version.major, RGFLUX_ABI_MAJOR);
        assert_eq!(report.version.minor, RGFLUX_ABI_MINOR);
        assert!((report.kappa - 1.0).abs() < 1.0e-12, "{:?}", report.kappa);
    }

    #[test]
    fn c_pafi_transmission_refuses_a_minor_newer_than_the_library() {
        let mut cfg = config();
        cfg.version.minor = RGFLUX_ABI_MINOR + 1;
        assert_eq!(shoot(&cfg, &band()).0, RGFLUX_ABI_MISMATCH);
    }

    #[test]
    fn c_pafi_transmission_refuses_a_minor_older_than_its_structs() {
        let mut cfg = config();
        cfg.version.minor = 2;
        assert_eq!(shoot(&cfg, &band()).0, RGFLUX_ABI_MISMATCH);
    }

    #[test]
    fn c_pafi_transmission_reports_a_major_mismatch_before_other_checks() {
        let mut cfg = config();
        cfg.version.major = RGFLUX_ABI_MAJOR + 1;
        assert_eq!(shoot(&cfg, &band()).0, RGFLUX_ABI_MISMATCH);
        cfg.steps = 0;
        assert_eq!(shoot(&cfg, &band()).0, RGFLUX_ABI_MISMATCH);
        cfg.version.major = RGFLUX_ABI_MAJOR;
        assert_eq!(shoot(&cfg, &band()).0, RGFLUX_INVALID_PARAMETER);
    }

    #[test]
    fn c_pafi_transmission_refuses_a_maximum_at_either_end() {
        let cfg = config();
        for free in [[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]] {
            let mut band = band();
            band.free = free.to_vec();
            let (status, report) = shoot(&cfg, &band);
            assert_eq!(status, RGFLUX_INVALID_PARAMETER, "{free:?}");
            assert_eq!(report.shots, 0, "{free:?}");
        }
    }
}
