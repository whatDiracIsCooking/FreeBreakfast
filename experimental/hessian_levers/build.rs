//! Carry an rpath to WarpWraps' C ABI directory and to each
//! `<build>/<module>/kernels`, since a dependency's rpath reaches its own
//! targets alone (`experimental/zvector_solves/build.rs`, copied: no kernels
//! of its own). `<build>` is FB_RUST_BUILD_DIR if set, else the
//! repository's build-cuda.

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=FB_RUST_BUILD_DIR");
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.join("../..").canonicalize().unwrap();
    let build = std::env::var_os("FB_RUST_BUILD_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("build-cuda"));
    let build = build.canonicalize().unwrap_or_else(|_| {
        panic!(
            "{}: no CMake build; from the repository root, `cmake --preset cuda && \
             cmake --build --preset cuda`, or point FB_RUST_BUILD_DIR at one",
            build.display()
        )
    });
    let capi = build.join("deps/WarpWraps/src/capi");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", capi.display());
    let mut kernels: Vec<PathBuf> = std::fs::read_dir(&build)
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok().map(|e| e.path().join("kernels")))
        .filter(|d| d.is_dir())
        .collect();
    kernels.sort();
    for dir in kernels {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }
}
