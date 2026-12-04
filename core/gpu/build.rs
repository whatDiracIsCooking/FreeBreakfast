//! Link `libfb_core_kernels.so`, the runtime's own kernel library, built
//! by the CMake project, and record the backend of that build for the load
//! check (`src/lib.rs`): both `kernel_lib.rs`, which also points this
//! crate's tests at WarpWraps' C ABI libraries and at every other kernel
//! library of the build, `libfb_recipes_kernels.so` among them, since
//! fb-recipes-sys's and wwr-sys's rpaths reach their own targets only.
//! Under `FB_RUST_DOC_ONLY=1` it links nothing.

include!("../../capi_dir.rs");
include!("../../kernel_lib.rs");

fn main() {
    link_kernel_lib("core");
}
