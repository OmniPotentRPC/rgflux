#![cfg(feature = "capi")]
use std::path::{Path, PathBuf};
use std::process::Command;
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
fn run_linked(src: &str, name: &str) -> String {
    let Some(cc) = cc() else {
        eprintln!("no C compiler; skipping");
        return String::new();
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out = std::env::temp_dir().join(format!("{name}_{}", std::process::id()));
    let lib = cdylib_dir();
    let b = Command::new(&cc)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
        .arg(root.join(src))
        .args(["-I", root.join("include").to_str().unwrap()])
        .args(["-I", root.join("tests/c").to_str().unwrap()])
        .arg("-L")
        .arg(&lib)
        .args(["-lrgflux", "-lm", "-o"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
    let o = Command::new(&out)
        .env("LD_LIBRARY_PATH", &lib)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(
        o.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let _ = std::fs::remove_file(&out);
    stdout
}
#[test]
fn pafi_c_smoke_and_layout() {
    let s = run_linked("tests/c/pafi_smoke.c", "rgflux_pafi_smoke");
    if s.is_empty() {
        return;
    }
    assert!(
        s.contains("RGFLUX_PAFI_LAYOUT_OK") && s.contains("RGFLUX_PAFI_SMOKE_OK"),
        "{s}"
    );
}
#[test]
fn ohtst_c_smoke_and_layout() {
    let s = run_linked("tests/c/ohtst_smoke.c", "rgflux_ohtst_smoke");
    if s.is_empty() {
        return;
    }
    assert!(
        s.contains("RGFLUX_OHTST_LAYOUT_OK") && s.contains("RGFLUX_OHTST_SMOKE_OK"),
        "{s}"
    );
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
#[test]
fn pafi_bit_identical_to_rgsaddle() {
    let Some(saddle) = saddle_so() else {
        eprintln!("librgsaddle.so missing; set RGSADDLE_CDYLIB");
        return;
    };
    let Some(cc) = cc() else {
        return;
    };
    let flux = cdylib_dir().join("librgflux.so");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out = std::env::temp_dir().join(format!("rgflux_parity_{}", std::process::id()));
    let b = Command::new(cc)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
        .arg(root.join("tests/c/pafi_parity.c"))
        .args(["-ldl", "-lm", "-o"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
    let dump = |lib: &Path, pre: &str| {
        let o = Command::new(&out)
            .args(["dump", lib.to_str().unwrap(), pre, "1"])
            .output()
            .unwrap();
        let s = String::from_utf8_lossy(&o.stdout).into_owned();
        assert!(
            o.status.success() && s.contains("RGFLUX_PAFI_DUMP_OK"),
            "{s}"
        );
        s.lines()
            .filter(|l| !l.contains("DUMP_OK"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    // rgsaddle removed its PAFI sessions after 0.8.0, so a newer build
    // has nothing to compare.
    let probe = Command::new(&out)
        .args(["dump", saddle.to_str().unwrap(), "rgsaddle", "1"])
        .output()
        .unwrap();
    if String::from_utf8_lossy(&probe.stderr).contains("dlsym rgsaddle_") {
        eprintln!(
            "{} does not export rgsaddle_pafi_*; the parity check needs rgsaddle 0.8.0 or older",
            saddle.display()
        );
        let _ = std::fs::remove_file(&out);
        return;
    }
    let a = dump(&saddle, "rgsaddle");
    let b = dump(&flux, "rgflux");
    assert_eq!(a, b, "{a}\n---\n{b}");
    eprintln!("RGFLUX_PAFI_PARITY_OK\n{a}");
    let _ = std::fs::remove_file(&out);
}
#[test]
fn ohtst_bit_identical_to_rgsaddle() {
    let Some(saddle) = saddle_so() else {
        eprintln!("librgsaddle.so missing; set RGSADDLE_CDYLIB");
        return;
    };
    let Some(cc) = cc() else {
        return;
    };
    let flux = cdylib_dir().join("librgflux.so");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out = std::env::temp_dir().join(format!("rgflux_ohtst_parity_{}", std::process::id()));
    let b = Command::new(cc)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
        .arg(root.join("tests/c/ohtst_parity.c"))
        .args(["-ldl", "-lm", "-o"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
    let dump = |lib: &Path, pre: &str| {
        let o = Command::new(&out)
            .args(["dump", lib.to_str().unwrap(), pre, "1"])
            .output()
            .unwrap();
        let s = String::from_utf8_lossy(&o.stdout).into_owned();
        assert!(
            o.status.success() && s.contains("RGFLUX_OHTST_DUMP_OK"),
            "{s}\n{}",
            String::from_utf8_lossy(&o.stderr)
        );
        s.lines()
            .filter(|l| !l.contains("DUMP_OK"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    // rgsaddle removed its OH-TST sessions after 0.8.0, so a newer build
    // has nothing to compare.
    let probe = Command::new(&out)
        .args(["dump", saddle.to_str().unwrap(), "rgsaddle", "1"])
        .output()
        .unwrap();
    if String::from_utf8_lossy(&probe.stderr).contains("dlsym rgsaddle_") {
        eprintln!(
            "{} does not export rgsaddle_ohtst_*; the parity check needs rgsaddle 0.8.0 or older",
            saddle.display()
        );
        let _ = std::fs::remove_file(&out);
        return;
    }
    let a = dump(&saddle, "rgsaddle");
    let b = dump(&flux, "rgflux");
    assert_eq!(a, b, "{a}\n---\n{b}");
    eprintln!("RGFLUX_OHTST_PARITY_OK\n{a}");
    let _ = std::fs::remove_file(&out);
}
