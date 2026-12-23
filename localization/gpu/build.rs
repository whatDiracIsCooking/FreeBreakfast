//! Point the link at the kernel libraries the crate reaches through
//! `fb-core-gpu` and `fb-localization-sys`, `libfb_core_kernels.so` and
//! the localization's, and WarpWraps' C ABI libraries beside
//! `libwwr_capi_runtime_api.so` (`kernel_lib.rs`): their crates' rpaths
//! reach their own targets only, so this crate's tests carry their own.
//! Under `FB_RUST_DOC_ONLY=1` it links nothing.

include!("../../capi_dir.rs");
include!("../../kernel_lib.rs");

fn main() {
    link_kernel_lib("core");
    link_kernel_lib("localization");
}
