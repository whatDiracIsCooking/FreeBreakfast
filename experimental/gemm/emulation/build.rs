//! Point the link at WarpWraps' runtime_api C ABI library, which CMake builds
//! in-tree (`<build>/deps/WarpWraps/src/capi`), and at cuBLAS, with rpaths.
//! `<build>` is FB_RUST_BUILD_DIR if set, else the repository's build-cuda.

fn main() {
    println!("cargo:rerun-if-env-changed=FB_RUST_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    let build = std::env::var_os("FB_RUST_BUILD_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let manifest =
                std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
            manifest.join("../../../build-cuda")
        });
    let dir = build.join("deps/WarpWraps/src/capi");
    let lib = dir.join("libwwr_capi_runtime_api.so");
    if !lib.exists() {
        panic!(
            "{} is missing: build it first, from the repository root, \
             `cmake --preset cuda && cmake --build build-cuda --target \
             wwr.capi.runtime_api`, or point FB_RUST_BUILD_DIR at the CMake \
             build directory holding it",
            lib.display()
        );
    }
    println!("cargo:rerun-if-changed={}", lib.display());
    let dir = dir.canonicalize().unwrap_or(dir);
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    let cuda = std::env::var_os("CUDA_PATH").unwrap_or_else(|| "/usr/local/cuda".into());
    let lib = std::path::PathBuf::from(cuda).join("lib64");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
}
