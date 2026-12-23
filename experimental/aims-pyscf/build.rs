//! Records where the interpreter PyO3 links against lives, so that a binary
//! finds the same libpython and the same venv at run time (README, "Build
//! and run").

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=PYO3_PYTHON");
    let config = pyo3_build_config::get();
    // The shared libpython's directory, as the binaries' rpath: without it the
    // loader takes whichever libpython3.13.so.1.0 ldconfig knows.
    if let Some(dir) = config.lib_dir() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
    // The venv of the build's interpreter (`sys.prefix` when it differs from
    // `sys.base_prefix`), empty when it is no venv.
    let venv = config
        .executable()
        .and_then(|python| {
            Command::new(python)
                .args([
                    "-c",
                    "import sys; print(sys.prefix if sys.prefix != sys.base_prefix else '')",
                ])
                .output()
                .ok()
        })
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned())
        .unwrap_or_default();
    println!("cargo:rustc-env=FB_AIMS_PYSCF_BUILD_VENV={venv}");
}
