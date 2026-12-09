//! The `casci` step's scratch, one layout for `mem_budget`'s declaration
//! and the body's carving ([`Tenants`]), in a module of its own beside the
//! step, which would pass its length's cap with it.

use fb_ci::sigma::Layout as CiLayout;
use fb_ci::solver::Solver;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};

use super::CasciOutput;

/// The step's scratch, one layout for `mem_budget`'s declaration and the
/// body's carving: on gpu0 the ordered C, the integrals, ppaa and papa,
/// the roots' vectors, γ and its eigenvalues, the eigensolve's copy, work
/// and flags, the 1-RDM's sigma scratch and the solver's; pinned, the
/// half-transform's slab, the integrals' host end and the sigma's
/// staging, the strings' staging, the results' host end and the solver's.
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    pub(super) c: Span<f64>,
    pub(super) integrals: Span<f64>,
    pub(super) ppaa: Span<f64>,
    pub(super) papa: Span<f64>,
    pub(super) vectors: Span<f64>,
    pub(super) results: Span<f64>,
    pub(super) eigen: Span<f64>,
    pub(super) work: Span<f64>,
    pub(super) info: Span<i32>,
    pub(super) rdm: Span<f64>,
    pub(super) solver: Solver,
    pub(super) slab: Span<f64>,
    pub(super) h_integrals: Span<f64>,
    pub(super) staging: Span<f64>,
    pub(super) h_strings: (Span<u64>, Span<u64>),
    pub(super) h_results: Span<f64>,
    pub(super) h_info: Span<i32>,
}

impl Tenants {
    /// The layout over `n` AOs, `n_aux` aux functions and `(n_mo, n_act,
    /// roots)`; `lwork` is syevd's work at an order on gpu0.
    ///
    /// # Errors
    /// The solver's refusal of the roots ([`Solver::new`]); `lwork`'s.
    pub(super) fn new(
        (n, n_aux): (usize, usize),
        (m, a, r): (usize, usize, usize),
        out: &CasciOutput,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Tenants> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let dim = out.sigma.dim(CiLayout::Full);
        let (alpha, beta) = (&out.sets.0, &out.sets.1);
        let ints = a * a + a.pow(4);
        Ok(Tenants {
            c: device.span(n * m),
            integrals: device.span(ints),
            ppaa: device.span(m * m * a * a),
            papa: device.span(m * m * a * a),
            vectors: device.span(r * dim),
            results: device.span(r * a * a + r * a),
            eigen: device.span(r * a * a),
            work: device.span(lwork(a)?),
            info: device.span(r),
            rdm: device.span(out.sigma.scratch_len(CiLayout::Full)),
            solver: Solver::new(
                &mut device,
                &mut pinned,
                &out.sigma,
                (alpha, beta),
                r,
                lwork,
            )?,
            slab: pinned.span(n_aux * a * m),
            h_integrals: pinned.span(ints),
            staging: pinned.span(out.sigma.staging_len()),
            h_strings: (
                pinned.span(DeviceStringSet::staging_len(alpha)),
                pinned.span(DeviceStringSet::staging_len(beta)),
            ),
            h_results: pinned.span(r * a * a + r * a),
            h_info: pinned.span(r),
            device,
            pinned,
        })
    }
}
