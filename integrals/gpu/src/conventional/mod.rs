//! The conventional ERI's method code (`docs/conventional_eri.md`): the
//! full four-index ERI of a small molecule as symmetric slabs over packed
//! spherical AO pairs, built once per geometry, and every product a pass
//! over them.
//!
//! - [`ConventionalManager`]: the slab on the host heap, each GPU's ERI
//!   buffer and resident rows, allocated through a `Budget` within
//!   [`ConventionalManager::least_mem_per_gpu`] and `[eri] mem_per_gpu`
//!   ([`ConventionalManager::new`]), and the slab's build by the `A` pass
//!   ([`ConventionalManager::build`]).
//! - A slab's rows (`rows.rs`): each shell's row block, each GPU's run cut
//!   by the triangle's area, a run's row batches.
//! - One GPU's build (`build.rs`): its records, its pair tables and its
//!   batches through the ring.
//! - The packing (`pack.rs`): a symmetric `n_ao × n_ao` density to its
//!   packed vector `Dp` over pairs `m >= n` and a packed product back to
//!   its symmetric matrix, on gpu0, outside the pass ("The packing").
//! - The triangle pass (`pass.rs`): `y = S x` for a slab `S` held as its
//!   lower triangle, one packed vector or several, a row batch at a time,
//!   each GPU over its own rows, resident ones where the build left them
//!   and the rest streamed through its ring from the host's packed rows,
//!   the vectors broadcast from gpu0 and the fragments summed onto it by
//!   `df_eri`'s broadcast and reduce ("The pass"). Its callers are the
//!   products (#2329); until they land, its tests are its one caller.
//!
//! Each GPU's state is the density-fitted manager's own (`df_eri`'s
//! `GpuState`): its ERI buffer and pinned staging, its resident rows and
//! its ring's streams. The manager runs inside a step's `run`, under the
//! crate's lint list, as the density-fitted one does.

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
mod manager;
mod pack;
mod pass;
#[cfg(test)]
mod pass_tests;
mod rows;

pub use manager::ConventionalManager;

/// The packed index of the AO pair `(m, n)`, `n <= m`:
/// `m (m + 1) / 2 + n`, and the first element of packed row `m` of a
/// lower triangle.
pub(crate) const fn pidx(m: usize, n: usize) -> usize {
    m * (m + 1) / 2 + n
}
