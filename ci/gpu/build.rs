//! Link `libfb_ci_kernels.so`, built by the CMake project, and record the
//! backend of that build for the load check (`src/lib.rs`): both
//! `kernel_lib.rs`, which also gives the test binaries an rpath to every
//! other kernel library of the build, `fb-core-gpu`'s among them. Under
//! `FB_RUST_DOC_ONLY=1` it links nothing.

include!("../../capi_dir.rs");
include!("../../kernel_lib.rs");

fn main() {
    link_kernel_lib("ci");
}
