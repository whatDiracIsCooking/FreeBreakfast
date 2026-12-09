//! The conventional ERI's method code (`docs/conventional_eri.md`): the
//! full four-index ERI of a small molecule as symmetric slabs over packed
//! spherical AO pairs, built once per geometry, and every product a pass
//! over them.
//!
//! - [`ConventionalManager`]: its [`Slab`]s, `G` and, for an open shell,
//!   `X`, each on the host heap with each GPU's resident rows of it, and
//!   each GPU's ERI buffer the slabs share, allocated through a `Budget`
//!   within [`ConventionalManager::least_mem_per_gpu`] and `[eri]
//!   mem_per_gpu` ([`ConventionalManager::new`]), and the slabs' build by
//!   their scatter passes ([`ConventionalManager::build`]), and its
//!   products through the density-fitted manager's J/K call
//!   ([`ConventionalManager::build_jk`]): a closed shell's Fock matrix
//!   `G Dp(D)`, an open shell's `G Dp(Dt) ∓ ½ X Dp(Ds)`, J and K apart.
//! - A slab's rows (`rows.rs`): each shell's row block, each GPU's run cut
//!   by the triangle's area, a run's row batches.
//! - One GPU's build (`build.rs`): its records and their bounds carried to
//!   the spherical functions, its pair tables and each slab's batches
//!   through the ring.
//! - The packing (`pack.rs`): a product's densities combined into one
//!   symmetric `n_ao × n_ao` matrix, that matrix packed into its vector
//!   `Dp` over pairs `m >= n` (`fb_integrals_sys::pack_lower`), and a
//!   packed product back to its symmetric matrix
//!   (`fb_integrals_sys::unpack_lower`), one launch each, on gpu0, outside
//!   the pass ("The packing").
//! - The triangle pass (`pass.rs`): `y = S x` for a slab `S` held as its
//!   lower triangle, or `y = G x_G + X x_X` through both, one packed
//!   vector or several, a row batch at a time, each GPU over its own rows,
//!   resident ones where the build left them and the rest streamed through
//!   its ring from the host's packed rows, the vectors broadcast from gpu0
//!   and the fragments summed onto it by `df_eri`'s broadcast and reduce
//!   ("The pass").
//! - The disk path (`files.rs`): with `[eri] write` or `load` each slab
//!   whole on the host, the resident rows downloaded into it after the
//!   build, and a load's slabs read into it and the resident rows uploaded
//!   from it ([`ConventionalManager::load`], [`ConventionalManager::host`]).
//!
//! Each slab's home holds its host rows and each GPU's resident rows of
//! it; each GPU's ERI buffer, pinned staging and pass ring are the
//! manager's beside them, shared by the slabs (`df_eri`'s `GpuState`, its
//! own resident rows left empty). The manager runs inside a step's body, under the crate's lint
//! list, as the density-fitted one does.

/// The reason every host wait in the rings carries, as `df_eri`'s.
macro_rules! ring_wait {
    ($e:expr) => {{
        #[allow(
            clippy::disallowed_methods,
            reason = "a manager's ring waits on one ring buffer's copy before it reads or rewrites that ring buffer's host end (docs/gpu_layer.md, \"The runtime\")"
        )]
        let host = $e.sync();
        host
    }};
}

mod build;
#[cfg(test)]
mod build_tests;
mod files;
#[cfg(test)]
mod files_tests;
mod manager;
mod pack;
mod pass;
#[cfg(test)]
mod pass_tests;
mod rows;
#[cfg(test)]
mod screen_tests;

pub use manager::{ConventionalManager, Slab};
// The explicit orbital Hessian's triangle is held and passed as a slab is
// (`crate::df_eri`'s `orbital_hessian.rs`).
pub(crate) use pass::{pass, pass_layout};
pub(crate) use rows::{GpuRows, cut_batches, largest_block, rectangle, runs_by_area};

/// The packed index of the AO pair `(m, n)`, `n <= m`:
/// `m (m + 1) / 2 + n`, and the first element of packed row `m` of a
/// lower triangle.
pub(crate) const fn pidx(m: usize, n: usize) -> usize {
    m * (m + 1) / 2 + n
}
