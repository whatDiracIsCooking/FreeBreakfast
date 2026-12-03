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
mod rows;

pub use manager::ConventionalManager;

/// The packed index of the AO pair `(m, n)`, `n <= m`:
/// `m (m + 1) / 2 + n`, and the first element of packed row `m` of a
/// lower triangle.
pub(crate) const fn pidx(m: usize, n: usize) -> usize {
    m * (m + 1) / 2 + n
}
