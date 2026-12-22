//! The conventional ERI's method code (`docs/conventional_eri.md`): the
//! full four-index ERI of a small molecule as symmetric slabs over packed
//! spherical AO pairs, built once per geometry, and every product a pass
//! over them.
//!
//! The spec is [`ConventionalManager`]'s; each private file's header says
//! its part.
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
