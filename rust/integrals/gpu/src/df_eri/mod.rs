//! The density-fitted ERI's method code. The
//! [`EriManager`] holds the fitted tensor B, the metric's Cholesky factor
//! and each GPU's ERI buffer and resident rows of B, builds B ([`EriManager::build`]) and builds J
//! and K from it ([`EriManager::build_jk`]); `fb-steps` holds the step, the
//! `eri` step whose `Output` it is, with the `[eri]` config table and the
//! lock declarations (`docs/design.md`, "A step's design").
//!
//! The spec is on the items' pages, each with its figures
//! (`figures/eri_*.svg`): what the manager holds and how it is sized on
//! [`EriManager`], B's build on [`EriManager::build`], a J/K pass on
//! [`EriManager::build_jk`]. The model's contract is
//! `docs/programming_model.md`, "The EriManager"; the streams' and events'
//! rules are `docs/gpu_layer.md`, "The v0.0.4 runtime". Ported from the
//! prototype's `src/steps/eri.rs`.
//!
//! - [`EriDims`]: the dimensions the manager is sized from, counted by
//!   [`EriDims::count`] over [`for_each_pair`], a walk that builds no
//!   array; its shell-pair classes are [`ClassDim`]s.
//! - [`EriManager::new`] allocates all of the manager through a `Budget`,
//!   within [`EriManager::least_mem_per_gpu`] and the limit it is given
//!   (with `[eri] mem_per_gpu` unset, [`DEFAULT_MEM_PER_GPU`] for the ERI
//!   buffer, and the remainder of each GPU's device cap for its resident
//!   rows).
//! - [`Density`]: what a pass contracts, D or a factor of it.
//! - [`PassTimes`]: a timed pass's stages, a measurement.
//!
//! It runs inside a step's `run`, so the crate carries `fb-steps`' lint
//! list (its `clippy.toml`): no host sync but a ring's and the screen's,
//! each an `allow` naming it, and nothing large on the plain heap
//! (`docs/memory.md`, "The budget").
//!
//! Counting the dimensions touches no device:
//!
//! ```
//! use fb_integrals::df_eri::{EriDims, for_each_pair};
//!
//! let molecule = fb_io_xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
//! let basis = fb_io_basis::resolve_basis("cc-pvdz")
//!     .unwrap()
//!     .primitive_normalized()
//!     .place(&molecule)
//!     .unwrap();
//! let aux = fb_io_basis::resolve_aux_basis("cc-pvdz-jkfit")
//!     .unwrap()
//!     .primitive_normalized()
//!     .place(&molecule)
//!     .unwrap();
//! let dims = EriDims::count(&basis, Some(&aux));
//! let mut pairs = 0;
//! for_each_pair(&basis, |la, lb, _, _| {
//!     assert!(la <= lb);
//!     pairs += 1;
//! });
//! assert_eq!(pairs, dims.n_shell_pair);
//! assert_eq!(dims.n_col, dims.classes.iter().map(|c| c.n_pair * c.sph()).sum::<usize>());
//! ```

use fb_core_gpu::device::Part;
use fb_integrals_sys::{FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_PACKED_CELL_FIELDS};

/// The reason the screen's one host wait carries.
macro_rules! screen_wait {
    ($e:expr) => {{
        #[allow(
            clippy::disallowed_methods,
            reason = "the eri build's screen reads its record bounds through their downloads' joined `Pending`, on the first ring stream, before its first batch (docs/gpu_layer.md, \"The v0.0.4 runtime\")"
        )]
        let host = $e.sync();
        host
    }};
}

/// The reason every host wait in the rings carries.
macro_rules! ring_wait {
    ($e:expr) => {{
        #[allow(
            clippy::disallowed_methods,
            reason = "a manager's ring waits on one ring buffer's copy before it reads or rewrites that ring buffer's host end (docs/gpu_layer.md, \"The v0.0.4 runtime\")"
        )]
        let host = $e.sync();
        host
    }};
}

/// The reason a timed pass's stage-end syncs carry.
macro_rules! stage_wait {
    ($gpu:expr) => {{
        #[allow(
            clippy::disallowed_methods,
            reason = "[scf] stage_sync, a measurement off by default, syncs a GPU's stream where a stage of the turn ends, so the stage's time is the device's (docs/gpu_layer.md, \"The v0.0.4 runtime\")"
        )]
        let status = $gpu.stream().sync();
        status
    }};
}

mod builder;
mod dims;
mod layout;
mod manager;
mod pass;

pub use dims::{ClassDim, EriDims, for_each_pair};
pub use manager::{EriManager, PassTimes};

/// The privileged GPU.
pub(crate) const GPU0: usize = 0;

/// The negative control of the event before the fit, for a dependent's
/// tests alone (feature `test-support`): set, the build's fit no longer
/// waits for its batch's kernels on the ring buffer's stream, so under the
/// NaN fill B is wrong, which is what shows the event is load-bearing
/// (`docs/testing.md`, "The steps' tests"). Without the feature it does
/// not exist and the fit always waits.
#[cfg(feature = "test-support")]
pub static DROP_THE_FIT_EVENT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The limit of each GPU's ERI buffer with `[eri] mem_per_gpu` unset,
/// bytes: what its batch widths are picked within. A fixed constant, not
/// a fraction of the cap, so the plan is accepted or refused the same
/// with no device. The resident rows of B are not inside it: unset, they
/// are what the device cap leaves ("Sizing", on [`EriManager`]). A
/// placeholder for a measured value.
pub const DEFAULT_MEM_PER_GPU: u64 = 2 << 30;

/// The most one pinned buffer of a J/K pass's ring holds: an aux batch of
/// B's rows on its way up. Page-locking costs about 0.9 s per GiB, and the
/// ring page-locks one for each buffer of its depth.
pub(crate) const PASS_STAGING_BYTES: usize = 128 << 20;

/// The most one pinned buffer of the build's ring holds: a fitted pair
/// batch on its way down.
pub(crate) const BUILD_STAGING_BYTES: usize = 64 << 20;

/// Whether a J/K pass from C makes `K += 2 M Mᵀ` a syrk into K's lower
/// triangle, mirrored once the pass is done, or a gemm: whichever measured
/// faster on each backend, read from the backend the kernel libraries were
/// built for (`rust/kernel_lib.rs`). gly10 cc-pVDZ, release, one run each
/// on one card in one session (#1858): on the RTX 3080 the syrk takes the
/// SCF loop from 3.180 s to 2.775 s an iteration (−13%, at half the
/// flops); on the gfx1200 rocBLAS's dsyrk takes it from 4.634 s to 5.342 s
/// (+15%), so HIP keeps the gemm.
pub(crate) const K_BY_SYRK: bool = matches!(env!("FB_KERNELS_BACKEND").as_bytes(), b"CUDA");

/// The fields of one aux record and of one cell, as the kernel reads them.
pub(crate) const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;
pub(crate) const CELL_FIELDS: usize = FB_THREE_CENTER_PACKED_CELL_FIELDS as usize;

/// A density a J/K pass contracts, on one GPU: gpu0's, or one of a
/// replicated caller's, the same matrix on every GPU.
#[derive(Clone, Copy)]
pub enum Density<'a> {
    /// D itself, `n_ao × n_ao`, symmetric.
    Dense(Part<'a, f64>),
    /// The occupied orbitals C of `D = 2 C Cᵀ`, `n_ao × n_occ`
    /// column-major, and `n_occ`. K then costs `n_occ / n_ao` of what it
    /// does from D.
    Occupied(Part<'a, f64>, usize),
}

impl<'a> Density<'a> {
    pub(crate) fn matrix(self) -> Part<'a, f64> {
        match self {
            Density::Dense(m) | Density::Occupied(m, _) => m,
        }
    }

    pub(crate) fn n_occ(self) -> Option<usize> {
        match self {
            Density::Dense(_) => None,
            Density::Occupied(_, n_occ) => Some(n_occ),
        }
    }
}
