// Link one of the workspace's kernel shared objects, libfb_<module>_kernels.so: the
// helper every kernel library's -sys crate shares (docs/gpu_layer.md,
// "Build"), included by its build.rs after capi_dir.rs, whose choice of
// <build> it reuses so the kernel library and libwwr_capi_runtime_api.so
// always come from the same CMake build. The library is at
// <build>/<module>/kernels, where CMakeLists.txt's add_subdirectory puts
// it. The test binaries get an rpath to both directories: the kernel library
// NEEDs the C ABI's, and wwr-sys's own rpath reaches its own targets only.
// They also get one to every other kernel library of the same build: a
// crate's link args reach its own targets alone, so a test binary of one
// -sys crate that NEEDs another's library (fb-integrals-sys's take
// libfb_recipes_kernels.so through fb-core-gpu) would otherwise find it only
// on LD_LIBRARY_PATH, as on a GH200 VM it did not.
//
// It also hands the crate the backend expected of the library, for its load
// check (`check_library()`, compared by fb-kernel-abi): the one <build> was
// configured for, read from its CMakeCache.txt, since wwr's C ABI has no
// query that names its backend. The crate reads it as
// `env!("FB_KERNELS_BACKEND")`, `CUDA` or `HIP`.

/// Links `libfb_<module>_kernels.so` and the C ABI library beside it, and
/// sets `FB_KERNELS_BACKEND` to the backend of their build.
/// Under `doc_only()` it links nothing and names CUDA.
fn link_kernel_lib(module: &str) {
    if doc_only() {
        println!("cargo:rustc-env=FB_KERNELS_BACKEND=CUDA");
        return;
    }
    let capi = capi_dir();
    // capi_dir() is <build>/deps/WarpWraps/src/capi.
    let build = capi
        .ancestors()
        .nth(4)
        .expect("capi_dir() is four directories below the build directory");
    let dir = build.join(module).join("kernels");
    let lib = dir.join(format!("libfb_{module}_kernels.so"));
    assert!(
        lib.exists(),
        "{} is missing: build it first, from the repository root, `cmake --preset cuda && \
         cmake --build --preset cuda` (or hip), into the CMake build \
         directory that holds libwwr_capi_runtime_api.so",
        lib.display()
    );
    println!("cargo:rerun-if-changed={}", lib.display());
    for d in [&dir, &capi] {
        println!("cargo:rustc-link-search=native={}", d.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", d.display());
    }
    // Every other module's built kernel library, for the binaries that NEED
    // it through a dependency.
    let mut others: Vec<std::path::PathBuf> = std::fs::read_dir(build)
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok().map(|e| e.path().join("kernels")))
        .filter(|d| *d != dir && d.is_dir())
        .collect();
    others.sort();
    for d in others {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", d.display());
    }
    println!("cargo:rustc-link-lib=dylib=fb_{module}_kernels");
    let cache = build.join("CMakeCache.txt");
    println!("cargo:rerun-if-changed={}", cache.display());
    let text = std::fs::read_to_string(&cache)
        .unwrap_or_else(|e| panic!("{} is unreadable: {e}", cache.display()));
    let backend = text
        .lines()
        .find_map(|l| l.strip_prefix("FREE_BREAKFAST_GPU_BACKEND:STRING="))
        .unwrap_or_else(|| panic!("{} sets no FREE_BREAKFAST_GPU_BACKEND", cache.display()));
    assert!(
        matches!(backend, "CUDA" | "HIP"),
        "{}: FREE_BREAKFAST_GPU_BACKEND is '{backend}', not CUDA or HIP",
        cache.display()
    );
    println!("cargo:rustc-env=FB_KERNELS_BACKEND={backend}");
}
