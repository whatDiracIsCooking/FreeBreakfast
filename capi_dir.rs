// Where CMake put WarpWraps' runtime_api C ABI library
// (libwwr_capi_runtime_api.so): shared by the build.rs of each crate here
// whose tests load it, by `include!`. <build> is FB_RUST_BUILD_DIR if set,
// else whichever of the CMake project's build-cuda and build-hip
// holds the library; with both built, the backend has no default here either,
// and FB_RUST_BUILD_DIR must name one. Only the library chosen is watched: a
// second backend built later is not noticed until FB_RUST_BUILD_DIR changes or
// the target directory is cleaned.
//
// FB_RUST_DOC_ONLY=1 is the one way round it, for a host with no CMake
// build: every build.rs here asks `doc_only()` first and links nothing. It
// is set by CI's `cargo-lint` (clippy over every member, the `lint` job) and
// `link-free` (`cargo doc` over every member), by the Pages workflow
// (`.github/workflows/docs.yml`), and by the weekly run's Miri leg for the
// host-only cases of the crates that link (`devtools/test.py`'s
// MIRI_LINKED). Clippy, rustdoc and Miri never link, so they pass; a test or
// binary built so fails at the link, with no search path for
// `-lwwr_capi_runtime_api`, and tier 4 refuses to run under it (exit 2).
// The crates' env!() backends are set to CUDA then (`kernel_lib.rs`),
// which no rendered page shows.

/// Whether `FB_RUST_DOC_ONLY` is `1`: document, and link nothing.
fn doc_only() -> bool {
    println!("cargo:rerun-if-env-changed=FB_RUST_DOC_ONLY");
    std::env::var_os("FB_RUST_DOC_ONLY").is_some_and(|v| v == "1")
}

/// `<build>/deps/WarpWraps/src/capi`, checked to hold the library.
fn capi_dir() -> std::path::PathBuf {
    const LIB: &str = "deps/WarpWraps/src/capi/libwwr_capi_runtime_api.so";
    println!("cargo:rerun-if-env-changed=FB_RUST_BUILD_DIR");
    let build = if let Some(dir) = std::env::var_os("FB_RUST_BUILD_DIR") {
        std::path::PathBuf::from(dir)
    } else {
        // The workspace root is the nearest ancestor holding this file:
        // a crate sits one level below it (steps) or two (core/gpu).
        let manifest = std::path::PathBuf::from(
            std::env::var_os("CARGO_MANIFEST_DIR")
                .expect("cargo sets CARGO_MANIFEST_DIR for a build script"),
        );
        let root = manifest
            .ancestors()
            .find(|d| d.join("capi_dir.rs").exists())
            .expect("a crate of the workspace")
            .to_owned();
        let built: Vec<_> = ["build-cuda", "build-hip"]
            .iter()
            .map(|b| root.join(b))
            .filter(|b| b.join(LIB).exists())
            .collect();
        match built.as_slice() {
            [one] => one.clone(),
            [] => panic!(
                "libwwr_capi_runtime_api.so is built in neither build-cuda \
                 nor build-hip: build it first, from the repository root, `cmake --preset \
                 cuda && cmake --build --preset cuda` (or hip), or point \
                 FB_RUST_BUILD_DIR at the CMake build directory holding it"
            ),
            _ => panic!(
                "libwwr_capi_runtime_api.so is built in both build-cuda and \
                 build-hip: set FB_RUST_BUILD_DIR to the one to link, with a \
                 CARGO_TARGET_DIR of its own"
            ),
        }
    };
    let lib = build.join(LIB);
    assert!(
        lib.exists(),
        "{} is missing: build it first, from the repository root, `cmake --preset cuda && \
         cmake --build --preset cuda` (or hip), or point FB_RUST_BUILD_DIR at \
         the CMake build directory holding it",
        lib.display()
    );
    println!("cargo:rerun-if-changed={}", lib.display());
    let dir = lib
        .parent()
        .expect("the library's path ends in its file name")
        .to_owned();
    dir.canonicalize().unwrap_or(dir)
}
