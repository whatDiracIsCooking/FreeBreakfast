//! Link `libfb_localization_kernels.so`, built by the CMake project, and
//! record the backend of that build for the load check (`src/lib.rs`): both
//! `kernel_lib.rs`.

include!("../../capi_dir.rs");
include!("../../kernel_lib.rs");

fn main() {
    link_kernel_lib("localization");
}
