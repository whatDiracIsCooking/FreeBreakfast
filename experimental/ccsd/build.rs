//! Compile ccsd.cu into libfb_ccsd_kernels.so with the compiler and flags
//! the CMake project gives its kernel libraries, for the backend that build
//! was configured for, and link it and WarpWraps' runtime_api and blas C ABI
//! libraries with an rpath to each. `<build>` is FB_RUST_BUILD_DIR if set, else the repository's
//! build-cuda.

use std::path::{Path, PathBuf};
use std::process::Command;

/// `KEY:TYPE=value` from CMakeCache.txt.
fn cache(text: &str, key: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let (k, v) = line.split_once('=')?;
        (k.split(':').next()? == key).then(|| v.to_owned())
    })
}

fn main() {
    println!("cargo:rerun-if-env-changed=FB_RUST_BUILD_DIR");
    println!("cargo:rerun-if-changed=ccsd.cu");
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.join("../..").canonicalize().unwrap();
    let build = std::env::var_os("FB_RUST_BUILD_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("build-cuda"));
    let build = build.canonicalize().unwrap_or(build);

    let cache_path = build.join("CMakeCache.txt");
    println!("cargo:rerun-if-changed={}", cache_path.display());
    let text = std::fs::read_to_string(&cache_path).unwrap_or_else(|e| {
        panic!(
            "{}: {e}: configure first, from the repository root, `cmake --preset cuda` \
             (or hip), or point FB_RUST_BUILD_DIR at the CMake build directory",
            cache_path.display()
        )
    });
    let backend = cache(&text, "FREE_BREAKFAST_GPU_BACKEND").expect("no backend in the cache");
    let warp = cache(&text, "WWR_WARP_SIZE").unwrap_or_else(|| "32".into());

    let capi = build.join("deps/WarpWraps/src/capi");
    for unit in ["runtime_api", "blas"] {
        let lib = capi.join(format!("libwwr_capi_{unit}.so"));
        if !lib.exists() {
            panic!(
                "{} is missing: build it first, `cmake --build {} --target wwr.capi.{unit}`",
                lib.display(),
                build.display()
            );
        }
        println!("cargo:rerun-if-changed={}", lib.display());
    }

    let wwr = root.join("deps/WarpWraps/src");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let lib = out.join("libfb_ccsd_kernels.so");
    let common = [
        format!("-DWWR_WARP_SIZE={warp}"),
        format!("-I{}", wwr.display()),
        format!("-I{}", wwr.join("capi/gen").display()),
        "-O3".into(),
        "-DNDEBUG".into(),
        "-shared".into(),
    ];
    let mut cmd = match backend.as_str() {
        "CUDA" => {
            let nvcc = cache(&text, "CMAKE_CUDA_COMPILER").expect("no nvcc in the cache");
            let arch = cache(&text, "CMAKE_CUDA_ARCHITECTURES").unwrap_or_else(|| "native".into());
            let arch = if arch == "native" {
                "-arch=native".to_owned()
            } else {
                // `86` or `86-real`: the first, as sm_86.
                let first = arch.split(';').next().unwrap();
                format!(
                    "-arch=sm_{}",
                    first.trim_end_matches("-real").trim_end_matches("-virtual")
                )
            };
            let mut cmd = Command::new(nvcc);
            cmd.args(&common).args([
                "-std=c++20",
                &arch,
                "-Xcompiler=-fPIC",
                "-cudart",
                "shared",
                "-x",
                "cu",
            ]);
            cmd
        }
        "HIP" => {
            let cxx = cache(&text, "CMAKE_CXX_COMPILER").expect("no clang++ in the cache");
            let targets = cache(&text, "GPU_TARGETS").expect("no GPU_TARGETS in the cache");
            let rocm = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
            let mut cmd = Command::new(cxx);
            cmd.args(&common).args([
                "-D__HIP_PLATFORM_AMD__=1",
                "-isystem",
                &format!("{rocm}/include"),
                "-stdlib=libc++",
                "-std=gnu++20",
                "-fPIC",
                "-x",
                "hip",
            ]);
            for t in targets.split(';') {
                cmd.arg(format!("--offload-arch={t}"));
            }
            cmd.args(["--hip-link", &format!("-L{rocm}/lib"), "-lamdhip64"])
                .arg(format!("-Wl,-rpath,{rocm}/lib"));
            cmd
        }
        other => panic!("unknown FREE_BREAKFAST_GPU_BACKEND {other}"),
    };
    cmd.arg(manifest.join("ccsd.cu")).arg("-o").arg(&lib);
    let status = cmd.status().expect("could not run the device compiler");
    assert!(status.success(), "compiling ccsd.cu failed: {cmd:?}");

    for dir in [
        out.as_path(),
        capi.canonicalize().as_deref().unwrap_or(Path::new(&capi)),
    ] {
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }
    println!("cargo:rustc-link-lib=dylib=fb_ccsd_kernels");
    // The workspace's kernel libraries, which fb-integrals and fb-core-gpu
    // link: a crate's rpaths reach its own targets alone, so the binary
    // carries its own to each `<build>/<module>/kernels`.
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
