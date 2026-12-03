//! Point the link at `libfb_recipes_kernels.so`, the integrals', the
//! localization's and DIIS's, and WarpWraps' C ABI
//! libraries beside `libwwr_capi_runtime_api.so` (`kernel_lib.rs`):
//! fb-recipes-sys's and wwr-sys's rpaths reach their own targets only, so
//! this crate's tests and binary carry their own. Under
//! `FB_RUST_DOC_ONLY=1` it links nothing.

include!("../capi_dir.rs");
include!("../kernel_lib.rs");

fn main() {
    link_kernel_lib("recipes");
    link_kernel_lib("integrals");
    link_kernel_lib("localization");
    link_kernel_lib("diis");
}
