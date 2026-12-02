//! Point the link at WarpWraps' C ABI libraries, which CMake builds in-tree
//! (`<build>/deps/WarpWraps/src/capi`), and give the binary an rpath to them.
//! `<build>` is FB_RUST_BUILD_DIR if set, else the repository's build-cuda.

fn main() {
    println!("cargo:rerun-if-env-changed=FB_RUST_BUILD_DIR");
    let build = std::env::var_os("FB_RUST_BUILD_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let manifest =
                std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
            manifest.join("../../build-cuda")
        });
    let dir = build.join("deps/WarpWraps/src/capi");
    for unit in ["runtime_api", "blas", "fp16"] {
        let lib = dir.join(format!("libwwr_capi_{unit}.so"));
        if !lib.exists() {
            panic!(
                "{} is missing: build it first, from the repository root, \
                 `cmake --preset cuda && cmake --build build-cuda --target \
                 wwr.capi.runtime_api wwr.capi.blas wwr.capi.fp16`, or point \
                 FB_RUST_BUILD_DIR at the CMake build directory holding it",
                lib.display()
            );
        }
        println!("cargo:rerun-if-changed={}", lib.display());
    }
    let dir = dir.canonicalize().unwrap_or(dir);
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    // The `cublas` feature's emulated-dgemm links libcublas itself.
    if std::env::var_os("CARGO_FEATURE_CUBLAS").is_some() {
        println!("cargo:rerun-if-env-changed=CUDA_PATH");
        let cuda = std::env::var_os("CUDA_PATH").unwrap_or_else(|| "/usr/local/cuda".into());
        let lib = std::path::PathBuf::from(cuda).join("lib64");
        println!("cargo:rustc-link-search=native={}", lib.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    }
}
