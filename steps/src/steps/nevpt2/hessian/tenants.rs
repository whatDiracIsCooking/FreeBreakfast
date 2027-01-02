//! `nevpt2_hessian_response`'s scratch on gpu0 ([`layout()`]), in a module
//! of its own beside the step, which would pass its length's cap with it:
//! `hessian_explicit`'s tenants at the region's start, which lay
//! themselves out from it (one root's alone), then the point's (the
//! strings, a sigma, the active-space integrals, γ and Γ, the Fock
//! matrices, h and B over every orbital), the derivative's walk, the
//! third-derivative operator, the connection (one root's alone),
//! `sa_terms`', with L_xy's at one root, the run's first derivatives, its
//! Cartesian tangents, Qᵀ, the coordinates' stacks, the columns and the
//! multipliers, PC's products, their pairing and the degenerate pairs'
//! readings, and one scratch the tangents, the product and the rotation
//! terms take in turn; pinned, the host ends of B over every orbital,
//! every first derivative, I^x Z and the reads.

use attribution::Measured;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSpans;
use fb_core_gpu::budget::{Layout, Span};
use fb_integrals::df_eri::ActiveSpaceScratch;
use fb_mcscf::{derivative, exy, hessian_explicit, sa_terms, third_derivative};
use fb_mrpt::class::Batch;

use super::product::Pc;
use super::qd::QdTenants;

mod attribution;
pub(super) mod calls;
mod copies;
mod layout;
pub(super) use copies::{copy_up, down, down_into, keep, up};
pub(super) use layout::layout;

/// The one root's weight.
pub(super) const WEIGHTS: [f64; 1] = [1.0];

/// The atoms a run of the derivative takes: one, the least the ERI
/// buffer is made at.
pub(super) const RUN: usize = 1;

/// The class walks' batch: the widest the product's scratch holds.
pub(super) const BATCH: Batch = Batch::Budget;

/// What L_AB's pass takes past the shared tenants ([`l_ab`]), one root's
/// alone: a QD state's L_AB is in `DfHessian<Casscf>`'s explicit pass.
///
/// [`l_ab`]: super::terms::l_ab
pub(super) struct LAbTenants {
    pub(super) connection: exy::Spans,
    /// The explicit pass's, at the region's start.
    pub(super) explicit: hessian_explicit::Spans,
}

/// The tenants only one root's or only a QD state's path reads.
#[expect(
    clippy::large_enum_variant,
    reason = "one is laid out a call and moved into its body; it is never stored"
)]
pub(super) enum Own {
    One(LAbTenants),
    Qd(QdTenants),
}

/// The product's tenants, under SC empty but the flag's and the pairing's.
pub(super) struct PcTenants {
    /// The products of every coordinate, `product_len` each, none where
    /// they are a batch's ([`Tenants::batch`]), and their pairing with the
    /// stacks, `k²`, a batch's width of columns past it there.
    pub(super) products: [Span<f64>; 2],
    /// The PC solver's flag, on gpu0 and its host end.
    pub(super) info: Span<i32>,
    pub(super) h_info: Span<i32>,
    /// A QD state's pairing on the host, `k²`.
    pub(super) h_hvp: Span<f64>,
    /// The degenerate pairs' readings ([`degenerate_scratch`]'s device
    /// doubles, one root's [`degenerate_readings_scratch`]'s at no pair).
    ///
    /// [`degenerate_scratch`]: fb_mrpt::nevpt2::hessian::degenerate_scratch
    /// [`degenerate_readings_scratch`]: fb_mrpt::nevpt2::hessian::degenerate_readings_scratch
    pub(super) degenerate: Span<f64>,
}

/// The step's tenants of its scratch on gpu0, and their host ends.
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    /// The directions a chunk of the product takes ([`directions`]).
    ///
    /// [`directions`]: super::product::directions
    pub(super) directions: usize,
    /// PC's floor and `syevd`'s work; none under SC.
    pub(super) pc: Option<Pc>,
    pub(super) strings: StringSpans,
    pub(super) sigma: SigmaSpans,
    /// h_eff, the active ERIs, ppaa and papa.
    pub(super) integrals: [Span<f64>; 4],
    pub(super) active_space: ActiveSpaceScratch<Span<f64>>,
    /// γ, Γ and the RDMs' scratch.
    pub(super) rdms: [Span<f64>; 3],
    /// F^I, F^A, F and the packed gradient, then the Fock's scratch.
    pub(super) matrices: [Span<f64>; 4],
    pub(super) fock: Span<f64>,
    /// h C, h_MO and B_MO.
    pub(super) point: [Span<f64>; 3],
    pub(super) walk: derivative::Spans,
    pub(super) op: third_derivative::Spans,
    pub(super) terms: sa_terms::Spans,
    /// A run's h^x, τ^x and W^x.
    pub(super) run: [Span<f64>; 3],
    /// Every coordinate's ḣ, Ḃ, κ, κ_nr and ċ, then λ_o, in the
    /// coordinates; then the Cartesian CP columns λ_c and λ_o. No Ḃ where
    /// the product forms it a batch at a time.
    pub(super) stacks: [Span<f64>; 8],
    /// A run's Cartesian ḣ, Ḃ and κ, and of a QD state every root's ċ,
    /// before [`accumulate`] takes them into the coordinates; no Ḃ where
    /// there is no stack of it, `run`'s W^x its place.
    ///
    /// [`accumulate`]: fb_mrpt::nevpt2::hessian::accumulate
    pub(super) chunk: [Span<f64>; 4],
    /// Where the product goes by [`batches`](super::batches::batches), a
    /// batch's Ḃ and products ([`slab_room`](super::batches::slab_room))
    /// and every coordinate's T = τ + κ; empty otherwise.
    pub(super) batch: [Span<f64>; 2],
    /// Q's rows on gpu0, Qᵀ column-major.
    pub(super) q_t: Span<f64>,
    /// The operator's columns Λ and their Y, every coordinate's.
    pub(super) columns: [Span<f64>; 2],
    /// Z in the operator's layout, z^c, h̄, Λ and the coordinates' X(t)
    /// at (h̄, Λ).
    pub(super) multipliers: [Span<f64>; 5],
    /// PC's product's own ([`PcTenants`]); a QD state's product's every
    /// direction and their pairing there too.
    pub(super) pc_tenants: PcTenants,
    /// One root's own, or a QD state's.
    pub(super) own: Own,
    /// The tangents', the product's and the rotation terms' device scratch.
    pub(super) work: Span<f64>,
    /// M¹ on gpu0.
    pub(super) m1: Span<f64>,
    /// M¹, S^x, h^x and V^x on the host, every coordinate's.
    pub(super) h_first: [Span<f64>; 4],
    /// I^x Z, a column a coordinate.
    pub(super) h_lxl: Span<f64>,
    /// The product's host work.
    pub(super) h_work: Span<f64>,
    /// The three calls' host end.
    pub(super) h_end: Span<f64>,
    /// The active-space integrals' slab, B over every orbital's (the
    /// transform's, `n_aux n_mo²` exactly) and every other copy's.
    pub(super) h_slab: Span<f64>,
    pub(super) h_b: Span<f64>,
    pub(super) h_io: Span<f64>,
    /// κ_nr's read, beside κ's in `h_io`, and the Fock's energies.
    pub(super) h_kappa: Span<f64>,
    pub(super) h_energy: Span<f64>,
    measured: Measured,
}
