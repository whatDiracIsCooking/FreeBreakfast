//! Lays the loop's tenants out in the caller's step scratch and carves them.

use contracts::debug_requires;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::solver::Solver;
use fb_ci::strings::{Space, StringSet};
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_integrals::df_eri::{ActiveSpaceScratch, EriDims, EriManager};
use fb_orbital_opt::trah::TrahSpans;

use super::{Canonical, Shape, Tenants};
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::Response;
use crate::solve::{GPU0, MICRO_TAIL};
use crate::{canonical, casci, fock, hessian, ras, rotation};

/// The loop's tenants of the caller's scratch, for `n_roots` roots over
/// one sector: the one layout `mem_budget` declares and the body carves.
pub struct Spans {
    shape: Shape,
    solver: Solver,
    response: Response,
    trah: TrahSpans,
    c_accepted: Span<f64>,
    start: Span<f64>,
    integrals: Span<f64>,
    ppaa: Span<f64>,
    papa: Span<f64>,
    gammas: Span<f64>,
    fock_matrices: [Span<f64>; 4],
    fock: Span<f64>,
    store: Span<f64>,
    kappa: Span<f64>,
    exp: Span<f64>,
    rotation: Span<f64>,
    info: Span<i32>,
    rdm: Span<f64>,
    rdm1: Span<f64>,
    root_gammas: Span<f64>,
    active_space: ActiveSpaceScratch<Span<f64>>,
    h_slab: Span<f64>,
    h_integrals: Span<f64>,
    h_staging: Span<f64>,
    h_hessian: Span<f64>,
    h_fock: Span<f64>,
    h_gradient: Span<f64>,
    h_rotation: Span<f64>,
    h_info: Span<i32>,
    h_out: Span<f64>,
    h_roots: Span<f64>,
    canonical: Canonical<Span<f64>, Span<i32>, Span<f64>, Span<i32>>,
}

/// The CI a layout is over: the sigma's spans, the two spins' sets and, over
/// a restricted space, the space and its extended space (`None` for a CAS).
#[derive(Clone, Copy)]
struct Determinants<'a> {
    sigma: &'a SigmaSpans,
    alpha: &'a StringSet,
    beta: &'a StringSet,
    spaces: Option<(&'a Space, &'a Space)>,
}

impl Spans {
    /// The loop's tenants after what `device` and `pinned` already hold,
    /// for the `n_roots` lowest roots over `alpha` and `beta` through
    /// `sigma`, at `n_mo` orbitals of which `n_core` core and `n_act`
    /// active, over the manager of `dims`; `lwork` is `syevd`'s work at an
    /// order. On gpu0, with L the full layout's length and P the pairs:
    /// the accepted C (`n_ao n_mo`), the CI's start (`L n_roots`), the
    /// active-space integrals (`n_act² + n_act⁴ + 2 n_mo² n_act²`), γ and
    /// Γ, the Fock matrices and g (`3 n_mo² + P`) and [`fock::build`]'s
    /// scratch, H's store ([`hessian::store_len`]), the preconditioner
    /// (P), κ, exp(κ) and [`rotation::exp`]'s scratch and flag,
    /// `rdm12`'s and the sigma's 1-RDM's scratch, each root's γ and the
    /// manager call's scratch ([`EriManager::active_space_scratch`]), then
    /// [`Solver::new`]'s, [`Response::new`]'s for one column, deflating
    /// ([`Response::deflating`]), and
    /// [`TrahSpans::new`]'s over P, and [`Tenants::canonicalize`]'s:
    /// [`canonical::scratch_len`]'s and two flags. Pinned: the manager call's slab
    /// (`n_aux n_act n_mo`), the integrals' host end, the sigma's staging,
    /// H's host ([`hessian::host_len`]), the energy's two sums, g, the
    /// rotation's diagonals and flag, the solution's read, and the
    /// energies and the flags of the canonicalization.
    ///
    /// # Errors
    /// `InvalidConfig` for no orbital pair to rotate, and
    /// [`Pairs::new`]'s, [`Solver::new`]'s, [`TrahSpans::new`]'s and
    /// `lwork`'s.
    #[debug_requires(
        le!(1, n_act) && eq!(alpha.n_orbitals(), n_act) && eq!(beta.n_orbitals(), n_act),
        "an active orbital, which the strings span"
    )]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        dims: &EriDims,
        (sigma, alpha, beta): (&SigmaSpans, &StringSet, &StringSet),
        (n_mo, n_core, n_act): (usize, usize, usize),
        n_roots: usize,
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let ci = Determinants {
            sigma,
            alpha,
            beta,
            spaces: None,
        };
        let pairs = Pairs::new(n_mo, n_core, n_act)?;
        Self::over(device, pinned, dims, &ci, pairs, n_roots, lwork)
    }

    /// [`Spans::new`]'s tenants over the restricted space of `spec`
    /// (`docs/rasscf.md`, "The loop"): `alpha` and `beta` its sets, at one
    /// more hole and one more electron than its limits
    /// ([`casci::determinants`]'), and `sigma`
    /// a [`SigmaSpans::restricted`] over them, the `n_act` active orbitals
    /// split in order into the spec's RAS1, RAS2 and RAS3. The pairs are
    /// [`Pairs::with_subspaces`]' over those subspaces, the active–active
    /// ones across two of them among them: g, H's host end
    /// ([`hessian::host_len_with_subspaces`]), the preconditioner and TRAH
    /// are over their count. The CI solver and the response are over the
    /// space in the full layout ([`Response::restricted`]), and `rdm12`'s
    /// scratch takes D over the extended space's rows. With `hold_ras1`
    /// every pair of RAS1's orbitals is left out ([`Pairs::holding_ras1`]),
    /// so the loop, its ‖g‖ and its convergence are over the pairs left and
    /// RAS1's columns of C stay the start's. Everything else is as for
    /// [`Spans::new`].
    ///
    /// # Errors
    /// [`Spans::new`]'s, and [`Space::new`]'s refusal of the spec's
    /// limits over `alpha` and `beta`.
    #[debug_requires(
        eq!(alpha.n_orbitals(), spec.ras().iter().sum::<usize>())
            && eq!(beta.n_orbitals(), spec.ras().iter().sum::<usize>())
            && spec.nelec() == (alpha.n_electrons(), beta.n_electrons()),
        "the strings span the spec's active orbitals and hold its electrons"
    )]
    pub fn restricted(
        device: &mut Layout,
        pinned: &mut Layout,
        dims: &EriDims,
        (sigma, alpha, beta): (&SigmaSpans, &StringSet, &StringSet),
        (n_mo, n_core, spec, hold_ras1): (usize, usize, &ras::Spec, bool),
        n_roots: usize,
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let (space, extended) = casci::spaces(alpha, beta, spec)?;
        let mut pairs = Pairs::with_subspaces(n_mo, n_core, &spec.ras())?;
        if hold_ras1 {
            pairs = pairs.holding_ras1();
        }
        let ci = Determinants {
            sigma,
            alpha,
            beta,
            spaces: Some((&space, &extended)),
        };
        Self::over(device, pinned, dims, &ci, pairs, n_roots, lwork)
    }

    /// The tenants of [`Spans::new`] and [`Spans::restricted`], over the
    /// CI of `ci` and the orbital pairs `pairs`.
    fn over(
        device: &mut Layout,
        pinned: &mut Layout,
        dims: &EriDims,
        ci: &Determinants<'_>,
        pairs: Pairs,
        n_roots: usize,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let Determinants {
            sigma,
            alpha,
            beta,
            spaces,
        } = *ci;
        let (n_mo, n_core, n_act) = (pairs.nmo(), pairs.ncore(), pairs.nact());
        let count = pairs.count();
        if count == 0 {
            return Err(Error::config(format!(
                "mcscf: {n_core} core and {n_act} active orbitals of {n_mo} leave no orbital \
                 pair to rotate"
            )));
        }
        let (n, m, a, r) = (dims.n_ao, n_mo, n_act, n_roots);
        let dim = sigma.dim(CiLayout::Full);
        let (a2, a4) = (a * a, a.pow(4));
        let shape = Shape {
            n_ao: n,
            n_mo: m,
            n_core,
            n_act: a,
            pairs,
            roots: r,
            dim,
            count,
        };
        let solver = Solver::new(device, pinned, sigma, (alpha, beta), r, &mut lwork)?;
        let response = match spaces {
            None => Response::new(device, pinned, sigma, (alpha, beta), (m, n_core, a), (r, 1)),
            Some(spaces) => {
                Response::restricted(device, pinned, sigma, (alpha, beta), spaces, &pairs, (r, 1))
            }
        }
        .deflating(device, pinned);
        // D's rows: a vector's, or over a space its extended space's.
        let rows = spaces.map_or(dim, |(_, extended)| extended.dimension());
        let rotation = rotation::scratch_len(m, &mut lwork)?;
        let trah = TrahSpans::new(device, pinned, count, &mut lwork)?.shifted(device, pinned);
        let canonical = canonical::scratch_len(n, (m, n_core, a), &mut lwork)?;
        Ok(Self {
            shape,
            solver,
            response,
            trah,
            c_accepted: device.span(n * m),
            start: device.span(dim * r),
            integrals: device.span(a2 + a4),
            ppaa: device.span(m * m * a2),
            papa: device.span(m * m * a2),
            gammas: device.span(a2 + a4),
            fock_matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            fock: device.span(fock::scratch_len(n, m, a)),
            store: device.span(hessian::store_len(n, m, n_core, a)),
            kappa: device.span(m * m),
            exp: device.span(m * m),
            rotation: device.span(rotation),
            info: device.span(1),
            rdm: device.span(rdm::scratch_len(a, rows)),
            rdm1: device.span(sigma.scratch_len(CiLayout::Full)),
            root_gammas: device.span(r * a2),
            active_space: EriManager::active_space_scratch(device, dims, (m, a)),
            h_slab: pinned.span(dims.n_aux * a * m),
            h_integrals: pinned.span(a2 + a4),
            h_staging: pinned.span(sigma.staging_len()),
            h_hessian: pinned.span(hessian::host_len_with_subspaces(&pairs)),
            h_fock: pinned.span(2),
            h_gradient: pinned.span(count),
            h_rotation: pinned.span(2 * m),
            h_info: pinned.span(1),
            h_out: pinned.span(a2 + a4),
            h_roots: pinned.span(r * a2),
            canonical: Canonical {
                scratch: device.span(canonical),
                info: device.span(2),
                h_w: pinned.span(m),
                h_info: pinned.span(2),
            },
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| Some(scratch.pinned(GPU0, span));
        Tenants {
            shape: self.shape,
            response_share: 0.0,
            curvature_cut: false,
            micro_tail: MICRO_TAIL,
            solving: self.solver.carve(scratch),
            responding: self.response.carve(scratch),
            trah: self.trah.carve(scratch),
            c_accepted: dev(self.c_accepted),
            start: dev(self.start),
            integrals: dev(self.integrals),
            ppaa: dev(self.ppaa),
            papa: dev(self.papa),
            gammas: dev(self.gammas),
            fock_matrices: self.fock_matrices.map(dev),
            fock: dev(self.fock),
            store: dev(self.store),
            kappa: dev(self.kappa),
            exp: dev(self.exp),
            rotation: dev(self.rotation),
            info: scratch.device(GPU0, self.info),
            rdm: dev(self.rdm),
            rdm1: dev(self.rdm1),
            root_gammas: dev(self.root_gammas),
            active_space: self.active_space.carve(scratch),
            h_slab: scratch.pinned(GPU0, self.h_slab),
            h_integrals: pin(self.h_integrals),
            h_staging: pin(self.h_staging),
            h_hessian: pin(self.h_hessian),
            h_fock: pin(self.h_fock),
            h_gradient: pin(self.h_gradient),
            h_rotation: pin(self.h_rotation),
            h_info: Some(scratch.pinned(GPU0, self.h_info)),
            h_out: pin(self.h_out),
            h_roots: pin(self.h_roots),
            canonical: Canonical {
                scratch: dev(self.canonical.scratch),
                info: scratch.device(GPU0, self.canonical.info),
                h_w: pin(self.canonical.h_w),
                h_info: Some(scratch.pinned(GPU0, self.canonical.h_info)),
            },
        }
    }
}
