//! Link `libfb_rhf_gradient_kernels.so`, built by `kernels/`'s CMake project
//! into `build-cuda/` (or `build-hip/`, or `FB_RHF_GRADIENT_KERNELS_DIR`).

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=FB_RHF_GRADIENT_KERNELS_DIR");
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let lib = "libfb_rhf_gradient_kernels.so";
    let dir = match std::env::var_os("FB_RHF_GRADIENT_KERNELS_DIR") {
        Some(d) => PathBuf::from(d),
        None => ["build-cuda", "build-hip"]
            .iter()
            .map(|b| manifest.join(b))
            .find(|d| d.join(lib).exists())
            .unwrap_or_else(|| {
                panic!(
                    "{lib} is built in neither build-cuda/ nor build-hip/: build it first, \
                     `cmake -S kernels -B build-cuda -G Ninja -DFREE_BREAKFAST_GPU_BACKEND=CUDA \
                     && cmake --build build-cuda`"
                )
            }),
    };
    println!("cargo:rerun-if-changed={}", dir.join(lib).display());
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    println!("cargo:rustc-link-lib=dylib=fb_rhf_gradient_kernels");

    // rust/'s libraries, which the rebuild's crates link: a dependency's
    // `-rpath` link-arg reaches only its own targets, so this crate's
    // binaries carry the directories themselves.
    println!("cargo:rerun-if-env-changed=FB_RUST_BUILD_DIR");
    let rust_build = match std::env::var_os("FB_RUST_BUILD_DIR") {
        Some(d) => PathBuf::from(d),
        None => ["build-cuda", "build-hip"]
            .iter()
            .map(|b| manifest.join("../../../rust").join(b))
            .find(|d| d.join("CMakeCache.txt").exists())
            .expect("rust/build-cuda or rust/build-hip: build rust/'s libraries first"),
    };
    for sub in [
        "recipes/kernels",
        "integrals/kernels",
        "localization/kernels",
        "deps/WarpWraps/src/capi",
    ] {
        println!(
            "cargo:rustc-link-arg=-Wl,-rpath,{}",
            rust_build.join(sub).display()
        );
    }
}
