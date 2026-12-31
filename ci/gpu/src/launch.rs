//! The CI library's safe calls, each on a GPU's guard and its one stream
//! (`docs/gpu_layer.md`, "The safe wrapper"): one submodule a kernel
//! family, as `ci/kernels/` has one header a family, so a family added is a
//! file added.

pub(crate) mod rdm;
pub(crate) mod sigma;
pub(crate) mod singlets;
pub(crate) mod solver;
pub(crate) mod srsi;
