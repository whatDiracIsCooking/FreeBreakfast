//! Compile every `kernels/*.cu` into one `libfb_derivative_pass_share.so`
//! with the compiler and flags the CMake project gives its kernel
//! libraries, for the backend that build was configured for, each unit on
//! its own thread, and link it; and carry an rpath to
//! WarpWraps' C ABI directory and to each `<build>/<module>/kernels`, since
//! a dependency's rpath reaches its own targets alone. With no `.cu` in
//! `kernels/`, no library is built. `<build>` is FB_RUST_BUILD_DIR if set,
//! else the repository's build-cuda.
//!
//! A unit sees what the integrals kernel library's emitted units see:
//! FelizJueves's `include/` (`felizjueves/runtime.h`, at `FJ_WAVEFRONT`
//! from the build's `WWR_WARP_SIZE`), the emitted
//! `integrals/kernels/shared/` (`eval_boys.h`) of the generation cache
//! entry `devtools/emit-kernels.py` prints, `device_headers/`, WarpWraps'
//! sources and its generated C ABI headers.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// `KEY:TYPE=value` from CMakeCache.txt.
fn cache(text: &str, key: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let (k, v) = line.split_once('=')?;
        (k.split(':').next()? == key).then(|| v.to_owned())
    })
}

/// The generation cache entry `devtools/emit-kernels.py` prints
/// (docs/build.md, "Build and test"), which holds the emitted headers: a
/// hit in seconds, a miss in minutes of FelizJueves.
fn emitted_entry(root: &Path) -> PathBuf {
    let driver = root.join("devtools/emit-kernels.py");
    println!("cargo:rerun-if-changed={}", driver.display());
    for keyed in ["tools/emit", "deps/FelizJueves/src"] {
        println!("cargo:rerun-if-changed={}", root.join(keyed).display());
    }
    let run = Command::new("python3")
        .arg(&driver)
        .stderr(Stdio::inherit())
        .output()
        .unwrap_or_else(|e| panic!("could not run python3 {}: {e}", driver.display()));
    assert!(run.status.success(), "{} failed", driver.display());
    let entry = PathBuf::from(String::from_utf8(run.stdout).unwrap().trim());
    assert!(
        entry.join("integrals/kernels/shared/eval_boys.h").exists(),
        "{}: no eval_boys.h in the entry",
        entry.display()
    );
    entry
}

fn main() {
    println!("cargo:rerun-if-env-changed=FB_RUST_BUILD_DIR");
    println!("cargo:rerun-if-changed=kernels");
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

    let mut sources: Vec<PathBuf> = std::fs::read_dir(manifest.join("kernels"))
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cu"))
        .collect();
    if sources.is_empty() {
        return;
    }
    sources.sort();
    for s in &sources {
        println!("cargo:rerun-if-changed={}", s.display());
    }

    let cache_path = build.join("CMakeCache.txt");
    println!("cargo:rerun-if-changed={}", cache_path.display());
    let text = std::fs::read_to_string(&cache_path)
        .unwrap_or_else(|e| panic!("{}: {e}: configure first", cache_path.display()));
    let backend = cache(&text, "FREE_BREAKFAST_GPU_BACKEND").expect("no backend in the cache");
    let warp = cache(&text, "WWR_WARP_SIZE").unwrap_or_else(|| "32".into());

    let wwr = root.join("deps/WarpWraps/src");
    let emitted = emitted_entry(&root);
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let lib = out.join("libfb_derivative_pass_share.so");
    let common = [
        format!("-DWWR_WARP_SIZE={warp}"),
        format!("-I{}", root.join("device_headers").display()),
        format!("-DFJ_WAVEFRONT={warp}"),
        format!("-I{}", root.join("deps/FelizJueves/include").display()),
        format!("-I{}", emitted.join("integrals/kernels/shared").display()),
        format!("-I{}", wwr.display()),
        format!("-I{}", wwr.join("capi/gen").display()),
        "-O3".into(),
        "-DNDEBUG".into(),
    ];
    let cmd = match backend.as_str() {
        "CUDA" => {
            let nvcc = cache(&text, "CMAKE_CUDA_COMPILER").expect("no nvcc in the cache");
            let arch = cache(&text, "CMAKE_CUDA_ARCHITECTURES").unwrap_or_else(|| "native".into());
            let arch = if arch == "native" {
                "-arch=native".to_owned()
            } else {
                // `90` or `90-real`: the first, as sm_90.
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
    // Each unit to an object on its own thread (one unit holds a class's
    // four kernels), then one link.
    let objects: Vec<PathBuf> = std::thread::scope(|scope| {
        let jobs: Vec<_> = (sources.iter())
            .map(|src| {
                let obj = out.join(src.file_name().unwrap()).with_extension("o");
                let mut c = Command::new(cmd.get_program());
                c.args(cmd.get_args())
                    .arg("-c")
                    .arg(src)
                    .arg("-o")
                    .arg(&obj);
                scope.spawn(move || {
                    let status = c.status().expect("could not run the device compiler");
                    assert!(
                        status.success(),
                        "compiling {} failed: {c:?}",
                        src.display()
                    );
                    obj
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap()).collect()
    });
    let mut link = Command::new(cmd.get_program());
    link.args(
        cmd.get_args()
            .filter(|a| *a != "-x" && *a != "cu" && *a != "hip"),
    )
    .arg("-shared")
    .args(&objects)
    .arg(format!("-L{}", capi.display()))
    .arg("-lwwr_capi_runtime_api")
    .arg("-o")
    .arg(&lib);
    let status = link.status().expect("could not run the device linker");
    assert!(status.success(), "linking kernels/*.o failed: {link:?}");
    let out: &Path = &out;
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out.display());
    println!("cargo:rustc-link-lib=dylib=fb_derivative_pass_share");
}
