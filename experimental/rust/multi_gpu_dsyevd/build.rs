//! Point the link at WarpWraps' C ABI libraries, which `rust/`'s CMake project
//! builds (`rust/build-cuda` or `rust/build-hip`, or `FB_RUST_BUILD_DIR`);
//! wwr-sys's own build.rs names which ones to link. Its rpath reaches only
//! its own targets, so this crate's binaries and tests carry theirs.

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=FB_RUST_BUILD_DIR");
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let build = match std::env::var_os("FB_RUST_BUILD_DIR") {
        Some(d) => PathBuf::from(d),
        None => ["build-cuda", "build-hip"]
            .iter()
            .map(|b| manifest.join("../../../rust").join(b))
            .find(|d| d.join("CMakeCache.txt").exists())
            .expect(
                "rust/build-cuda or rust/build-hip: build the C ABI libraries first, \
                 `cd rust && cmake --preset cuda && ninja -C build-cuda \
                 libwwr_capi_runtime_api.so libwwr_capi_blas.so libwwr_capi_solver.so`",
            ),
    };
    let dir = build.join("deps/WarpWraps/src/capi");
    for unit in ["runtime_api", "blas", "solver"] {
        let lib = dir.join(format!("libwwr_capi_{unit}.so"));
        assert!(lib.exists(), "{} is missing: build it first", lib.display());
        println!("cargo:rerun-if-changed={}", lib.display());
    }
    let dir = dir.canonicalize().unwrap_or(dir);
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
}
