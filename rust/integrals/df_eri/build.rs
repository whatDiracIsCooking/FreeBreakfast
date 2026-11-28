//! Point the link at `libfb_recipes_kernels.so` and the integrals', and
//! WarpWraps' C ABI libraries beside `libwwr_capi_runtime_api.so`
//! (`rust/kernel_lib.rs`): fb-recipes-sys's and wwr-sys's rpaths reach
//! their own targets only, so this crate's tests carry their own. It also
//! hands the crate `FB_KERNELS_BACKEND`, the backend those libraries were
//! built for, which picks K's update in a J/K pass. Under
//! `FB_RUST_DOC_ONLY=1` it links nothing.

include!("../../capi_dir.rs");
include!("../../kernel_lib.rs");

fn main() {
    link_kernel_lib("recipes");
    link_kernel_lib("integrals");
}
