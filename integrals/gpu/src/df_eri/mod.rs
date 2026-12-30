//! Holds the method code of the density-fitted ERI.
//!
//! The [`EriManager`] holds the fitted tensor B, the metric's Cholesky
//! factor and each GPU's ERI buffer and resident rows of B, builds B
//! ([`EriManager::build`]) or loads it ([`EriManager::load`]) and builds J
//! and K from it ([`EriManager::build_jk`]); `fb-steps` holds the step, the
//! `eri` step whose `Output` it is, with the `[eri]` config table and the
//! lock declarations (`docs/design.md`, "A step's design").
//!
//! The spec is on the items' pages, each with its figures
//! (`figures/eri_*.svg`): what the manager holds and how it is sized on
//! [`EriManager`], B's build on [`EriManager::build`], a J/K call on
//! [`EriManager::build_jk`]. The model's contract is
//! `docs/programming_model.md`, "The EriManager"; the streams' and events'
//! rules are `docs/gpu_layer.md`, "The runtime".
//!
//! - The rows-by-pair-columns slab the manager holds B in, with its fp32
//!   copy, each GPU's share and resident rows, and their fill
//!   (`slab.rs`), apart from what is DF's: the metric's factor, the fit
//!   and the J/K contraction.
//! - [`EriDims`]: the dimensions the manager is sized from, counted by
//!   [`EriDims::count`] over [`for_each_pair`], a walk that builds no
//!   array; its shell-pair classes are [`ClassDim`]s; [`pair_columns`]
//!   names the AO pair each column of B holds.
//! - [`EriManager::new`] allocates all of the manager through a `Budget`,
//!   within [`EriManager::least_mem_per_gpu`] and the limit it is given
//!   (with `[eri] mem_per_gpu` unset, [`DEFAULT_MEM_PER_GPU`] for the ERI
//!   buffer, and the remainder of each GPU's device cap for its resident
//!   rows).
//! - [`Density`]: what a pass contracts, D or a factor of it; [`JkSum`]:
//!   what it leaves, a weighted sum of J and K.
//! - [`EriManager::gradient`]: the gradient pass at a Coulomb density and
//!   exchange factors ([`GradientAt`]), its terms left in a
//!   [`GradientInto`] (`docs/gradient.md`, "The manager's call").
//! - [`EriManager::hessian`]: the Hessian's explicit pass, the gradient
//!   pass's second pass at the second-derivative kernel over a caller's
//!   store and Coulomb pairs, as [`EriManager::three_center`]'s, and its
//!   cross terms over the fit, its terms left
//!   in a [`HessianInto`] (`docs/hessian.md`, "The manager's calls").
//! - [`EriManager::cubic`]: E3's three-centre part, the same second pass
//!   at the third-derivative kernel over the same store and pairs, its
//!   terms left in a [`CubicInto`], with [`EriManager::cubic_scratch`]
//!   and [`EriManager::cubic_reach`], the cubic kernels' reach
//!   (`docs/cubic.md`, "The manager's calls").
//! - [`EriManager::transform`]: B's rows carried into a left and a right
//!   block of orbital columns, `(C_leftᵀ B_Q C_right)_pq`, left in the
//!   caller's host slab, with [`EriManager::transform_least`] and
//!   [`EriManager::transform_fits`] the plan's questions.
//! - [`EriManager::lambda`]: a three-index density against AO B, a
//!   caller's host slab over two blocks of orbitals contracted with B's
//!   rows through the factor of one block, `Λ_ml = Σ_Q Σ_n B_Q,mn
//!   (Σ_r G_Q,rl F_nr)`, left on the host, with
//!   [`EriManager::lambda_least`] and [`EriManager::lambda_fits`] the
//!   plan's questions (`docs/mp2_gradient.md`, "The Lagrangian").
//! - [`EriManager::lambda_stack`]: the same density against B
//!   half-transformed by each factor of a stack, `Λ^x_ml = Σ_Q Σ_r (B_Q
//!   F_x)_mr G_Q,rl`, one pass over B for every factor, left on the host,
//!   with [`EriManager::lambda_stack_least`] its least (`docs/cubic.md`,
//!   "The manager's calls").
//! - [`EriManager::lambda_derivative`]: a store of `n_occ` by k orbitals,
//!   its two factors and its Coulomb pairs against the derivative
//!   three-index integrals with one orbital index open, `Z^x_mm' =
//!   Σ_P,n ∂(mn|P)/∂x Γ_P,m'n`, a run of atoms at a time into the caller's
//!   slab and carried out, with [`EriManager::lambda_derivative_least`] and
//!   [`EriManager::lambda_derivative_fits`] the plan's questions
//!   (`docs/mp2_hessian.md`, "The Hessian").
//! - [`EriManager::fit`]: the fit over a caller's store with its metric
//!   weight, `L⁻ᵀ A` left in the store and `W[A, B]` on the host, its
//!   resident scratch [`EriManager::fit_scratch`]'s
//!   (`docs/mp2_gradient.md`, "The store").
//! - [`EriManager::three_center`]: the gradient pass's second pass alone
//!   over a caller's store of `n_occ` by k orbitals, its two factors and
//!   its Coulomb pairs ([`CoulombPair`]), the three-center term left on
//!   the host, with [`EriManager::three_center_scratch`],
//!   [`EriManager::three_center_least`] and
//!   [`EriManager::three_center_fits`] the plan's questions
//!   (`docs/mp2_gradient.md`, "The store"). Its scratch starts past the
//!   bytes its caller names, so one step declares the fit's scratch and,
//!   past it, the pass's, and calls both.
//! - [`EriManager::coulomb_vector`]: the fitted Coulomb vector of a
//!   caller's density, `d = L⁻ᵀ B vec D`, left on the host, the vector a
//!   Coulomb pair takes, with [`EriManager::coulomb_vector_least`] and
//!   [`EriManager::coulomb_vector_fits`] the plan's questions
//!   (`docs/mp2_gradient.md`, "The store").
//! - [`EriManager::mo_store`]: the MO store, B carried to the SCF's
//!   orbitals by blocks, `(ij|Q)`, `(ai|Q)` and `(ab|Q)`, left in a
//!   caller's host slabs beside AO B, with [`EriManager::mo_store_lens`],
//!   [`EriManager::mo_store_least`] and [`EriManager::mo_store_fits`] the
//!   plan's questions (`docs/memory.md`, "The MO store").
//! - [`EriManager::mo_rotation_product`] and
//!   [`EriManager::mo_occupied_product`]: the DF-RHF Hessian's CPHF
//!   product `M U` and G(D_S^x)'s occ-occ and vir-occ blocks from the MO
//!   store's blocks, each GPU a run of the aux rows streamed from the host,
//!   with [`EriManager::mo_product_least`] the plan's question
//!   (`docs/hessian.md`, "The CPHF's product from the MO store").
//! - [`EriManager::kept_exchange_blocks`] and
//!   [`EriManager::kept_exchange_product`]: the inner CPHF's operator,
//!   the exchange kept for the localized occupied pairs past τ, its blocks
//!   built from the MO store into a caller's buffer a GPU and applied in
//!   `f32` ([`KeptExchange`]), with [`EriManager::kept_exchange_len`] and
//!   [`EriManager::kept_exchange_least`] the plan's questions
//!   (`docs/hessian.md`, "The kept exchange").
//! - [`EriManager::active_space`]: the active-space integrals of a set of
//!   orbitals, E_core, h_eff, (tu|vw), ppaa and papa
//!   ([`ActiveSpaceInto`]), from a J/K call of the core, one of the
//!   active pairs' densities and the transform, with
//!   [`EriManager::active_space_least`], [`EriManager::active_space_fits`]
//!   and [`EriManager::active_space_scratch`] the plan's questions.
//!
//! It runs inside a step's body, so the crate carries `fb-steps`' lint
//! list (its `clippy.toml`): no host sync but a ring's and the screen's,
//! each an `allow` naming it, and nothing large on the plain heap
//! (`docs/memory.md`, "The budget").
//!
//! Counting the dimensions touches no device:
//!
//! ```
//! use fb_integrals::df_eri::{EriDims, for_each_pair};
//!
//! let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
//! let basis = fb_io::basis::resolve_basis("cc-pvdz")
//!     .unwrap()
//!     .primitive_normalized()
//!     .place(&molecule)
//!     .unwrap();
//! let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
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

use fb_core_gpu::device::{Part, PartMut};
use fb_integrals_sys::{FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_PACKED_CELL_FIELDS};

/// The reason every host wait in the rings carries.
macro_rules! ring_wait {
    ($e:expr) => {{
        #[expect(
            clippy::disallowed_methods,
            reason = "a manager's ring waits on one ring buffer's copy before it reads or rewrites that ring buffer's host end (docs/gpu_layer.md, \"The runtime\")"
        )]
        let host = $e.sync();
        host
    }};
}

mod active_space;
mod builder;
mod coulomb_vector;
mod cubic;
mod dims;
mod fragments;
mod gradient;
mod hessian;
mod jk_derivative;
mod kept_exchange;
#[cfg(test)]
mod kept_exchange_tests;
mod lambda;
mod lambda_derivative;
mod lambda_stack;
mod layout;
mod manager;
mod mo_product;
#[cfg(test)]
mod mo_product_tests;
mod mo_store;
mod orbital_hessian;
#[cfg(test)]
mod orbital_hessian_tests;
mod pass;
mod rhf_cubic;
mod rhf_cubic_e1;
mod rhf_cubic_response;
mod rotation;
mod slab;
mod split;
mod transform;
mod transform_derivative;

pub use active_space::{ActiveSpaceInto, ActiveSpaceScratch};
pub use cubic::CubicInto;
pub use dims::{ClassDim, EriDims, for_each_pair};
// The conventional ERI's pass crosses its vectors and sums its fragments as
// a J/K call does (`crate::conventional`).
pub(crate) use fragments::{Fragment, broadcast, reduce};
pub use gradient::{
    Bases, Columns, CoulombPair, ExchangeFactor, FitOf, GradientAt, GradientInto, ResidentScratch,
    RunDensity, SplitSlab, Store, StoresAt, ThreeCenterInto,
};
pub use hessian::{CrossSide, HessianInto, Localized};
pub use kept_exchange::KeptExchange;
pub(crate) use layout::Regions;
pub use layout::{PassSize, Past};
pub use manager::EriManager;
pub(crate) use manager::GpuState;
pub use pass::pair_columns;
pub use rhf_cubic::{CubicFitSpans, sum_splits};
pub use rhf_cubic_e1::{CubicE1Buffers, FirstDerivatives};
pub use rhf_cubic_response::{CubicResponseSpans, z_block};
pub(crate) use rotation::rotate;

/// The privileged GPU.
pub(crate) const GPU0: usize = 0;

/// Makes the build drop the event before each fit when set: the negative
/// control of that event, for the tests of a dependent alone (feature
/// `test-support`).
///
/// Set, the build drops the event before each batch's fit and enqueues the
/// fit ahead of the batch's kernels, which the fit's fork of the ring
/// buffer's stream then holds behind it. The fit reads its tensor before the
/// kernels write it, on every run, so B is wrong, which is what shows the
/// event is load-bearing (`docs/testing.md`, "The steps' tests"). Without
/// the feature it does not exist and the fit always waits.
#[cfg(feature = "test-support")]
pub static DROP_THE_FIT_EVENT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Limits each GPU's ERI buffer with `[eri] mem_per_gpu` unset, in bytes:
/// its batch widths are picked within it.
///
/// A fixed constant, not a fraction of the cap, so the plan is accepted or
/// refused the same with no device. The resident rows of B are not inside
/// it: unset, they are what the device cap leaves ("Sizing", on
/// [`EriManager`]). A placeholder for a measured value.
pub const DEFAULT_MEM_PER_GPU: u64 = 2 << 30;

/// The most one pinned buffer of a J/K call's ring holds: a batch of a
/// slab's rows on its way up. Page-locking costs about 0.9 s per GiB, and the
/// ring page-locks one for each buffer of its depth.
pub(crate) const PASS_STAGING_BYTES: usize = 128 << 20;

/// The most one pinned buffer of the build's ring holds: a fitted pair
/// batch on its way down.
pub(crate) const BUILD_STAGING_BYTES: usize = 64 << 20;

/// The fields of one aux record and of one cell, as the kernel reads them.
pub(crate) const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;
pub(crate) const CELL_FIELDS: usize = FB_THREE_CENTER_PACKED_CELL_FIELDS as usize;

/// A density a J/K call contracts, on gpu0.
#[derive(Clone, Copy)]
pub enum Density<'a> {
    /// D itself, `n_ao × n_ao`, symmetric.
    Dense(Part<'a, f64>),
    /// The occupied orbitals C of `D = 2 C Cᵀ`, `n_ao × n_occ`
    /// column-major, and `n_occ`. K then costs `n_occ / n_ao` of what it
    /// does from D.
    Occupied(Part<'a, f64>, usize),
    /// A left factor L against a right factor R of
    /// `D = L Rᵀ + R Lᵀ`, symmetric and indefinite, each `n_ao × k`
    /// column-major, and `k`. Every such density of a pass has the same R,
    /// which the pass half-transforms B by once for all of them, so each
    /// costs `k / n_ao` of what it does from D. The DF-RHF Hessian's
    /// response densities are this form with R the occupied orbitals
    /// (`docs/hessian.md`, "Both response densities are one factor
    /// against C_o").
    Shared(Part<'a, f64>, Part<'a, f64>, usize),
}

/// One matrix a J/K call leaves, a weighted sum of the J and K of its
/// densities,
///
/// ```text
/// into = Σ_i j[i] J_i + k[i] K_i
/// ```
///
/// `into` one matrix on gpu0. Each GPU contracts its share of B's rows
/// into the sum itself, never into a density's J or K apart, so a pass
/// holds one matrix a sum and reduces one: a closed shell's `J - K/2`
/// (`j = [1.0]`, `k = [-0.5]`) is one, where J and K were two.
pub struct JkSum<'a, 'w> {
    /// Each density's weight on its J.
    pub j: &'w [f64],
    /// Each density's weight on its K.
    pub k: &'w [f64],
    /// The matrix on gpu0 the sum goes into.
    pub into: PartMut<'a, f64>,
}

impl<'a> Density<'a> {
    /// The matrix given, D, C or the left factor L.
    pub(crate) fn matrix(self) -> Part<'a, f64> {
        match self {
            Density::Dense(m) | Density::Occupied(m, _) | Density::Shared(m, _, _) => m,
        }
    }

    /// The shared right factor R, with a factor of it.
    pub(crate) fn right(self) -> Option<Part<'a, f64>> {
        match self {
            Density::Shared(_, r, _) => Some(r),
            _ => None,
        }
    }

    /// The columns of a factor, `None` for D.
    pub(crate) fn cols(self) -> Option<usize> {
        match self {
            Density::Dense(_) => None,
            Density::Occupied(_, k) | Density::Shared(_, _, k) => Some(k),
        }
    }
}
