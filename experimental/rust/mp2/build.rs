//! rust/'s libraries, which the rebuild's crates link: a dependency's
//! `-rpath` link-arg reaches only its own targets, so this crate's binaries
//! carry the directories themselves.

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=FB_RUST_BUILD_DIR");
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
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
