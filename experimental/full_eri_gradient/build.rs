//! The kernels and their launcher, and the rpaths to the CMake build's
//! libraries. `<build>` is FB_RUST_BUILD_DIR if set, else the repository's
//! build-cuda; it must be a CUDA build.
//!
//! - `kernels/xsxeri_*.cu` and `xsxeri_launch.cu` are compiled with the
//!   flags the CMake project gives the integrals kernel library, cargo's
//!   NUM_JOBS compilers at once, and linked into `libfb_xsxeri.so` with
//!   WarpWraps' runtime_api C ABI library, which this crate links.
//! - A dependency's rpath link-arg reaches its own targets alone, so the
//!   tests carry one to WarpWraps' C ABI directory, to each
//!   `<build>/<module>/kernels` and to `libfb_xsxeri.so`'s directory.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};

/// `KEY:TYPE=value` from CMakeCache.txt.
fn cache(text: &str, key: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let (k, v) = line.split_once('=')?;
        (k.split(':').next()? == key).then(|| v.to_owned())
    })
}

/// Waits for one compiler, which must succeed.
fn finish((mut child, source): (Child, &Path)) {
    let status = child.wait().expect("could not wait for nvcc");
    assert!(status.success(), "compiling {} failed", source.display());
}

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
             cmake --build build-cuda`, or point FB_RUST_BUILD_DIR at one",
            build.display()
        )
    });
    let cache_path = build.join("CMakeCache.txt");
    println!("cargo:rerun-if-changed={}", cache_path.display());
    let text = std::fs::read_to_string(&cache_path)
        .unwrap_or_else(|e| panic!("{}: {e}", cache_path.display()));
    let backend = cache(&text, "FREE_BREAKFAST_GPU_BACKEND").expect("no backend in the cache");
    assert!(
        backend == "CUDA",
        "{}: a {backend} build; the prototype is CUDA alone",
        build.display()
    );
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

    let capi = build.join("deps/WarpWraps/src/capi");
    let runtime_api = capi.join("libwwr_capi_runtime_api.so");
    assert!(
        runtime_api.exists(),
        "{} is missing: build it first, `cmake --build {}`",
        runtime_api.display(),
        build.display()
    );

    let kernels = manifest.join("kernels");
    println!("cargo:rerun-if-changed={}", kernels.display());
    println!("cargo:rerun-if-changed=xsxeri_launch.cu");
    println!("cargo:rerun-if-changed=xsxeri_launch.h");
    let mut sources: Vec<PathBuf> = std::fs::read_dir(&kernels)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cu"))
        .collect();
    sources.sort();
    sources.push(manifest.join("xsxeri_launch.cu"));

    let wwr = root.join("deps/WarpWraps/src");
    let flags: Vec<String> = vec![
        "-DFJ_WAVEFRONT=32".into(),
        "-DWWR_WARP_SIZE=32".into(),
        format!("-I{}", manifest.display()),
        format!("-I{}", kernels.display()),
        format!("-I{}", root.join("integrals/kernels").display()),
        format!("-I{}", root.join("integrals/kernels/shared").display()),
        format!("-I{}", root.join("device_headers").display()),
        format!("-I{}", root.join("deps/FelizJueves/include").display()),
        format!("-I{}", wwr.join("capi/gen").display()),
        format!("-I{}", wwr.display()),
        "-O3".into(),
        "-DNDEBUG".into(),
        "-std=c++20".into(),
        arch,
        "-Xcompiler=-fPIC".into(),
        "-static-global-template-stub=false".into(),
    ];

    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let objects: Vec<PathBuf> = sources
        .iter()
        .map(|s| out.join(s.file_name().unwrap()).with_extension("o"))
        .collect();
    let jobs: usize = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|j| j.parse().ok())
        .unwrap_or(1);
    // At most `jobs` compilers at once, each waited for in turn.
    let mut running: VecDeque<(Child, &Path)> = VecDeque::new();
    for (source, object) in sources.iter().zip(&objects) {
        if running.len() >= jobs.max(1) {
            finish(running.pop_front().unwrap());
        }
        let child = Command::new(&nvcc)
            .args(&flags)
            .args(["-x", "cu", "-c"])
            .arg(source)
            .arg("-o")
            .arg(object)
            .spawn()
            .expect("could not run nvcc");
        running.push_back((child, source));
    }
    running.into_iter().for_each(finish);

    let lib = out.join("libfb_xsxeri.so");
    let capi = capi.canonicalize().unwrap();
    let mut cmd = Command::new(&nvcc);
    cmd.args(["-shared", "-cudart", "shared"])
        .args(&objects)
        .arg(format!("-L{}", capi.display()))
        .arg("-lwwr_capi_runtime_api")
        .arg(format!("-Xlinker=-rpath,{}", capi.display()))
        .arg("-o")
        .arg(&lib);
    let status = cmd.status().expect("could not run nvcc");
    assert!(status.success(), "linking libfb_xsxeri.so failed: {cmd:?}");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=dylib=fb_xsxeri");
    let mut rpaths: Vec<PathBuf> = std::fs::read_dir(&build)
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok().map(|e| e.path().join("kernels")))
        .filter(|d| d.is_dir())
        .collect();
    rpaths.sort();
    for dir in [out.as_path(), capi.as_path()]
        .into_iter()
        .chain(rpaths.iter().map(Path::new))
    {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }
}
