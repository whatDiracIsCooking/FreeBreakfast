//! A (state-averaged) CASSCF's orbital Hessian with the CI relaxed, on
//! gpu0: the energy side of `cpp-final:src/response/relaxed_hessian`
//! (`docs/casscf.md`, "The CI-relaxed Hessian"). With the CI re-solved at
//! every orbital point, the energy `Σ_r w_r E_r` is a function of the
//! packed rotation x alone, and its Hessian in that coordinate is the
//! Schur complement of the coupled one over (x, δ), δ_r ⊥ c_r root r's
//! change:
//!
//! ```text
//! H̃ = H − H_oc H_cc⁻¹ H_co      (H_co x)_r = 2 w_r (1 − c_r c_rᵀ) H′(x) c_r
//! (H_cc)_r = 2 w_r (H₀ − E_r)    H_oc δ = Σ_r 2 w_r ⟨δ_r| H′(·) |c_r⟩
//! ```
//!
//! H is [`Hessian`], the orbital Hessian at fixed CI, H₀ the CI's
//! Hamiltonian at the point (the caller's [`Sigma`]), and H′(x) its
//! derivative along κ(x). [`RelaxedHessian`] is H̃'s product, a
//! [`LinearOperator`] over the packed pairs: H's, then per column, on its
//! direction `x̂ = x / ‖x‖` and scaled back by `‖x‖`:
//!
//! 1. **H′(x̂) on the host**, from F^I, ppaa and papa, read back once by
//!    [`RelaxedHessian::new`]. With C ← C(1 + κ) and T = n_core + t,
//!    `(tu|vw)′ = X_tuvw + X_utvw + X_vwtu + X_wvtu`,
//!    `X_tuvw = Σ_p κ_pT (pU|vw)`, and `h_eff′_tu = Σ_p (κ_pT F^I_pU +
//!    κ_pU F^I_Tp) + Σ_p,i κ_pi (4 (pi|tu) − (pt|iu) − (pu|it))`, i core.
//!    No J or K: every integral it takes has two active indices. E_core′
//!    is left out: it multiplies c_r, which the projector removes. p runs
//!    over every orbital, the active ones among them, so a RASSCF's
//!    active–active pairs across two subspaces ([`Response::restricted`],
//!    `docs/rasscf.md`, "The pairs") are the one-index transform's terms a
//!    CASSCF's κ leaves zero, and the same map.
//! 2. **b_r = H′ c_r**, the second sigma (the caller's `response`) with
//!    its integrals set to (0, h_eff′, (tu|vw)′), applied to the roots.
//! 3. **δ_r = −(H₀ − E_r)⁻¹ (1 − c_r c_rᵀ) b_r.** Off every root, by
//!    one `fb_recipes::pcg` over the block's vectors of every root of
//!    weight ([`Solver::solve_grouped`], each vector's diagonal its
//!    root's and E_r the operator's shift for it, so a sweep's two host
//!    reads are the block's and not one root's after another's), on
//!    `P (H₀ − E_r) P`, `P = 1 − Σ_s c_s c_sᵀ`, the
//!    roots taken as exact (their residuals off them, `P H₀ c_s`, one
//!    sigma at [`RelaxedHessian::new`], subtracted along the input's part
//!    on them), preconditioned by `1 / max(|diag(H₀)_i − E_r|, 1e-3)`
//!    (the C++ tree's loops were unpreconditioned and took ~95
//!    sweeps a solve at CAS(12,12)), x projected off the roots after,
//!    where the preconditioner moves it and the operator is null;
//!    deflated for a Z-vector's products from its first on, and for
//!    the CASSCF step's from each macro iteration's first, in
//!    [`Response::deflating`]'s tenants (`RelaxedHessian::deflate`,
//!    `crate::zvector`, "Deflation"); each
//!    right-hand side
//!    `P b_r` scaled to `1 / max(‖P b_r‖, 1e-4 ‖b_r‖)` so that one
//!    tolerance of 1e-8 is the C++ tree's stop, 1e-8 of `‖P b_r‖` or
//!    1e-12 of `‖b_r‖`, whichever is larger; a `P b_r` at or under 1e-12
//!    of `‖b_r‖` is the rounding of b's part along the roots, and its
//!    response is zero. While the block solve solves its columns
//!    (`crate::zvector`, "The block solve") the stop is also at most its
//!    room for the CI rows over `√R₊ ‖x‖`, R₊ the roots of weight: the
//!    rows `P (H′(x) c_r + (H₀ − E_r) ‖x‖ δ_r)` are then off by at most
//!    that room over every root, whatever the column's size, and a
//!    `P b_r` already within the stop takes no solve. The other roots' part is exact,
//!    `−(c_s · b_r) / (E_s − E_r) c_s`, left out for a gap under 1e-8
//!    hartree: it is what makes H̃ the Hessian of `Σ_r w_r E_r` at unequal
//!    weights, and it cancels at equal ones. A root of weight 0 takes no
//!    solve.
//! 4. **H_oc δ** is the gradient in x of `h_eff′·γ_T + ½ (tu|vw)′·Γ_T`,
//!    `γ_T = Σ_r w_r (⟨c_r|E|δ_r⟩ + ⟨δ_r|E|c_r⟩)`: half the difference of
//!    the RDMs of `c + δ` and of `c − δ` at the weights, two
//!    `fb_ci::rdm::rdm12` calls, then the adjoint of step 1's map on the
//!    host, packed: the transition RDMs `⟨c_r|E|δ_r⟩ + ⟨δ_r|E|c_r⟩`, whose
//!    active rows give the active–active pairs' rows over a restricted
//!    space as they give the others.
//!
//! The CI runs on the layout the solver's roots are sought in: the
//! symmetric one when `N_α = N_β` over a CAS, so a solve over a singlet
//! sector never meets a triplet below an excited root, the full one
//! otherwise, and always over a restricted space of more than one block
//! (`docs/rasscf.md`, "The decisions"), whose sigma, solve and RDMs run
//! over the space's determinants alone ([`Response::restricted`]).
//! There H₀, in step 3's solve, the roots' residuals and the coupled product's CI
//! rows carries the CI solver's spin penalty λ (S² − S(S+1))
//! ([`fb_ci::solver::penalize`]), which the symmetric layout's sector made
//! needless: the full layout holds the triplets of a singlet's sector, and
//! with one below an averaged root and a preconditioner that is not
//! spin-free, `P (H₀ − E_r) P` is indefinite off the roots. The
//! roots are of spin S and H′ keeps spin, so the response is unchanged.
//! Every product is fp64: [`Sigma`]'s `apply` takes no precision, so an
//! operator over it has its fp64 product alone, and asked for fp32 this
//! one gives that.
//!
//! **The last product's δ** is the Z-vector's z_c
//! ([`RelaxedHessian::delta`]): a column's δ scaled back by its norm, every
//! root projected out, in the full layout, and its part along the roots
//! before the projection, which at unequal weights carries the rotations
//! among them (`docs/casscf_gradient.md`, "The state-averaged
//! Lagrangian"). The response's stop is 1e-8 unless the caller asks for
//! another ([`RelaxedHessian::response_tolerance`]), as the Z-vector does
//! for its true residual (`crate::zvector::response_tolerance_for`); while
//! a Z-vector's `pcg` runs it is relaxed, column by column, to
//! `½ √(ν / ‖x‖)` of that, ν the column's first norm in the solve
//! (`crate::zvector`, "Inexact products"), still under the block solve's
//! bound.
//!
//! **The coupled product** ([`RelaxedHessian::apply_coupled`]) is the
//! operator before the elimination, on k columns of (x_o, x_c, Θ), in the
//! Z-vector's conventions (`crate::zvector`): the orbital rows `H x_o +
//! H_oc x_c`, the CI rows `P (H′(x_o) c_r + (H₀ − E_r) x_c,r)` unweighted
//! (root r's row of the averaged Hessian over `2 w_r`; zero for a root of
//! weight 0, whose row is), and for each pair r < s whose weights differ
//! past [`crate::zvector::ROTATION_WEIGHT_TOLERANCE`] of the larger
//! ([`rotating_pairs`]) the rotation row `c_s · H′(x_o) c_r + (E_s − E_r)
//! Θ_sr`, unscaled (the averaged Hessian's over `2 (w_r − w_s)`), Θ_sr the
//! coefficient of c_s in root r's part, which joins x_c along the roots
//! before H_oc. Its image under `H₀ − E_r` is taken as `(E_s − E_r) c_s`,
//! its value at exact roots, so the CI rows see x_c alone and not the
//! roots' own residual times Θ (`docs/casscf_hessian.md`, "The bound on
//! the response tolerance"). It solves nothing: x_c = δ and Θ_sr = −c_s · H′ c_r /
//! (E_s − E_r) make the CI and rotation rows vanish and the orbital rows
//! H̃ x_o, the elimination H̃ is. H′(x_o) is step 1's on x_o itself, H_oc
//! step 4's on `x_c / ‖x_c‖` scaled back, `H₀ − E_r` one sigma of the
//! block. A block whose x_o is zero throughout makes no J/K call: H x_o is
//! zero, and H′ is the host's (the block solve's w and its gaps). [`RelaxedHessian::at_weights`] moves the products to other
//! weights, the rotating pairs staying the built ones': at one-hot e_I it
//! is root I's own parameter Hessian, the state average's sum's.
//!
//! **The CI rows' solve** ([`RelaxedHessian::respond`]) is the coupled
//! product's CI rows at x_o and Θ zero solved for a given right-hand side
//! g, `P (H₀ − E_r) x_c,r = P g_r` a root of weight: step 3's solve, one
//! preconditioned `pcg` over the block's vectors of the roots of weight
//! on `P (H₀ − E_r) P` in the
//! roots' layout, with no H, no H′ and no H_oc, so no J/K call. The block
//! solve's w is it (`crate::zvector`, "The block solve").
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Response::new`] in `mem_budget` and carved once a body
//! ([`Response::carve`]), with [`fb_recipes::pcg::Pcg`]'s among it.

use contracts::debug_requires;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans, pack, unpack};
use fb_ci::solver::penalize;
use fb_ci::strings::{DeviceStringSet, Space, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::LinearOperator;
use fb_recipes::pcg::{Deflation, Pcg, Solver};

use crate::hessian::Hessian;
use crate::orbital_pairs::Pairs;
use crate::third_derivative::Rotations;
use crate::zvector::rotating_pairs;
use crate::{OP_N, OP_T};

/// The GPU the response runs on: the privileged one.
const GPU0: usize = 0;

/// The CI response's stop, relative to its right-hand side off the roots,
/// unless the caller asks for another.
const TOLERANCE: f64 = 1e-8;
/// Its stop at rounding, relative to the whole right-hand side.
const ROUNDOFF: f64 = 1e-12;
/// The vectors a root a deflated response harvests and deflates by
/// ([`Response::deflating`]): a round bound, the few lowest of `M A`'s
/// graded low spectrum (L-RSB's root 1, 0.0595 0.0991 0.127 0.149
/// 0.166 under a largest 2.56), at most a third of the space off the
/// roots, which the harvest's window of 3m needs.
const DEFLATION: usize = 4;
/// The most sweeps of one root's solve: the C++ tree's cap.
const MAX_SWEEPS: usize = 200;
/// The least gap, in hartree, between two roots whose mixing is carried.
const GAP_FLOOR: f64 = 1e-8;
/// The least denominator `|diag(H₀)_i − E_r|`, in hartree, of the
/// response's preconditioner: the CI solver's Davidson's floor
/// (`fb_ci::solver`), which keeps a determinant whose diagonal meets the
/// root's energy from dominating the step. Any positive floor keeps the
/// preconditioner positive definite, which is all the conjugate gradient's
/// convergence and its stop rest on.
const DENOMINATOR_FLOOR: f64 = 1e-3;

/// What a product is over: the orbitals, the CI's layout and lengths, the
/// roots and the widest block.
#[derive(Clone, Copy)]
struct Shape {
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    /// The active subspaces' sizes in order, trailing ones 0: a CAS's
    /// `[n_act, 0, 0]`, a RAS's `[n1, n2, n3]` ([`Pairs::with_subspaces`]).
    active: [usize; 3],
    layout: CiLayout,
    /// Whether the CI's operator carries the solver's spin penalty: over a
    /// restricted space of more than one block, whose full layout does not
    /// keep a singlet's response out of the triplets.
    penalized: bool,
    /// A CI vector's length in the layout.
    length: usize,
    /// The α set's strings, the symmetric layout's m.
    strings: usize,
    roots: usize,
    /// The most columns a product takes.
    k: usize,
}

impl Shape {
    /// A CI vector's length in the full layout.
    fn full(&self) -> usize {
        match self.layout {
            CiLayout::Full => self.length,
            CiLayout::Symmetric => self.strings * self.strings,
        }
    }

    /// The pairs over the core and the active subspaces, [`Pairs::count`]'s
    /// sum over the spaces `[s, t)` of `(t − s)(n_mo − t)`.
    fn count(&self) -> usize {
        let (mut start, mut count) = (0, 0);
        for size in std::iter::once(&self.n_core).chain(&self.active) {
            start += size;
            count += size * self.n_mo.saturating_sub(start);
        }
        count
    }
}

/// The response's tenants of the caller's scratch, for products of at
/// most `k` columns: the one layout `mem_budget` declares and the body
/// carves.
pub struct Response {
    shape: Shape,
    c: Span<f64>,
    b: Span<f64>,
    delta: Span<f64>,
    rhs: Span<f64>,
    x: Span<f64>,
    plus_minus: Span<f64>,
    rdms: Span<f64>,
    projection: Span<f64>,
    dots: Span<f64>,
    added: Span<f64>,
    ones: Span<f64>,
    precondition: Span<f64>,
    drift: Span<f64>,
    sigma_scratch: Span<f64>,
    rdm_scratch: Span<f64>,
    pcg: Pcg,
    /// A deflated response's m, W and AW ([`Response::deflating`]).
    deflation: Option<(usize, Span<f64>, Span<f64>)>,
    h_integrals: [Span<f64>; 3],
    h_io: Span<f64>,
    h_columns: Span<f64>,
    h_work: Span<f64>,
    h_diagonal: Span<f64>,
}

/// The response's tenants carved from a lease for one body
/// ([`Response::carve`]).
pub struct Responding<'a> {
    shape: Shape,
    c: DeviceScratch<'a, f64>,
    b: DeviceScratch<'a, f64>,
    delta: DeviceScratch<'a, f64>,
    rhs: DeviceScratch<'a, f64>,
    x: DeviceScratch<'a, f64>,
    plus_minus: DeviceScratch<'a, f64>,
    rdms: DeviceScratch<'a, f64>,
    projection: DeviceScratch<'a, f64>,
    dots: DeviceScratch<'a, f64>,
    added: DeviceScratch<'a, f64>,
    ones: DeviceScratch<'a, f64>,
    /// The solves' preconditioners, `1 / max(|diag(H₀) − E_r|, 1e-3)` a
    /// root, L each ([`RelaxedHessian::new`]).
    precondition: DeviceScratch<'a, f64>,
    /// The roots' residuals off them, `P H₀ c_r` (`L R`), which the
    /// solves' operator takes as zero ([`RelaxedHessian::new`]).
    drift: DeviceScratch<'a, f64>,
    sigma_scratch: DeviceScratch<'a, f64>,
    rdm_scratch: DeviceScratch<'a, f64>,
    solver: Solver<'a>,
    /// A deflated response's m, W and AW, L m a root each, and the
    /// harvest's counts, a root each.
    deflation: Option<Deflated<'a>>,
    /// F^I, ppaa and papa's host ends, which [`RelaxedHessian::new`]
    /// reads them into and keeps.
    h_integrals: Option<[PinnedScratch<'a, f64>; 3]>,
    /// Every other read's and upload's host end, home between them.
    h_io: Option<PinnedScratch<'a, f64>>,
    /// The block's columns, then their responses.
    h_columns: Option<PinnedScratch<'a, f64>>,
    /// The host's own work: κ, H′, X, the symmetrized Γ_T, the adjoint,
    /// the norms, the residuals and the dots.
    h_work: PinnedScratch<'a, f64>,
    /// diag(H₀)'s host end, in the full layout, then the roots' layout.
    h_diagonal: Option<PinnedScratch<'a, f64>>,
}

/// The host work's pieces: κ and the adjoint (`n_mo²` each), h_eff′
/// (`n_act²`), (tu|vw)′, X and the symmetrized Γ_T (`n_act⁴` each), then
/// the columns' norms (`k`), the solve's residuals (`R k`) and the dots
/// (`R² k + 2 R k`).
fn work_len(s: &Shape) -> usize {
    let (m, a, r, k) = (s.n_mo, s.n_act, s.roots, s.k);
    2 * m * m + a * a + 3 * a.pow(4) + k + r * k + dots_len(r, k) + k
}

/// The dots of a block: `c_s · b_(j, r)`, then `‖b‖²` and `‖P b‖²` for
/// each of its `R k` vectors.
fn dots_len(roots: usize, k: usize) -> usize {
    roots * roots * k + 2 * roots * k
}

impl Response {
    /// The response's tenants for the roots `n_roots` of the sector over
    /// `alpha` and `beta` that `sigma` is over, at `n_mo` orbitals of which
    /// `n_core` core and `n_act` active, for products of at most `k`
    /// columns, after what `device` and `pinned` already hold. On gpu0,
    /// with L a CI vector's length in the layout and R the roots: the roots,
    /// b and δ (`L R` and `L R k` each), the solve's right-hand sides and
    /// solutions (`L R k` each), `c ± δ` (`L R`), two γ and Γ, the
    /// projections and dots, the packed responses, a vector of ones, the
    /// solves' preconditioners (`L R`, at least the full layout's length,
    /// which diag(H₀) passes through), the roots' residuals (`L R`), the
    /// sigma's scratch and `rdm12`'s,
    /// then [`Pcg::new`]'s at order L and `R k` columns. Pinned: F^I, ppaa
    /// and papa (`n_mo² (1 + 2 n_act²)`), the reads' host end, the block's
    /// columns, the host's work and diag(H₀) (the full layout's length).
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(1, n_roots) && le!(1, k),
        "an active orbital, the spaces within n_mo, a root and a column"
    )]
    #[debug_requires(
        eq!(alpha.n_orbitals(), n_act) && eq!(beta.n_orbitals(), n_act),
        "the strings span the active orbitals"
    )]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        sigma: &SigmaSpans,
        (alpha, beta): (&StringSet, &StringSet),
        (n_mo, n_core, n_act): (usize, usize, usize),
        (n_roots, k): (usize, usize),
    ) -> Response {
        Response::over(
            (device, pinned),
            sigma,
            (alpha, beta),
            None,
            (n_mo, n_core, [n_act, 0, 0]),
            (n_roots, k),
        )
    }

    /// [`Response::new`]'s tenants over a restricted space
    /// (`docs/rasscf.md`, "The space"): the roots of `sigma`, a
    /// [`SigmaSpans::restricted`] over `alpha` and `beta` at `space` and
    /// its `extended` space, and the products over the pairs of the active
    /// orbitals split in order into the subspaces of `active`'s sizes,
    /// RAS1, RAS2 and RAS3 ([`Pairs::with_subspaces`]), the active–active
    /// pairs across two of them among them. The CI runs in the full layout
    /// whenever the space is more than one block, and `rdm12`'s scratch
    /// takes D over the extended space's rows. A space of one block over
    /// two one-class sets and `active` of one subspace is `new`'s, its
    /// layout and its sizes.
    #[debug_requires(
        le!(1, active.len()) && le!(active.len(), 3),
        "one to three active subspaces"
    )]
    #[debug_requires(
        le!(1, active.iter().sum::<usize>())
            && le!(n_core + active.iter().sum::<usize>(), n_mo)
            && le!(1, n_roots)
            && le!(1, k),
        "an active orbital, the spaces within n_mo, a root and a column"
    )]
    #[debug_requires(
        eq!(alpha.n_orbitals(), active.iter().sum::<usize>())
            && eq!(beta.n_orbitals(), active.iter().sum::<usize>()),
        "the strings span the active orbitals"
    )]
    #[debug_requires(
        le!(space.dimension(), extended.dimension()),
        "the extended space holds the space"
    )]
    pub fn restricted(
        device: &mut Layout,
        pinned: &mut Layout,
        sigma: &SigmaSpans,
        (alpha, beta): (&StringSet, &StringSet),
        (space, extended): (&Space, &Space),
        (n_mo, n_core, active): (usize, usize, &[usize]),
        (n_roots, k): (usize, usize),
    ) -> Response {
        let mut sizes = [0; 3];
        sizes[..active.len()].copy_from_slice(active);
        // SigmaSpans::restricted's test: a sigma over a space unless the
        // space is a CAS's one block.
        let cas = alpha.classes().len() == 1 && beta.classes().len() == 1;
        let rows = (!(cas && space.blocks().len() == 1)).then(|| extended.dimension());
        Response::over(
            (device, pinned),
            sigma,
            (alpha, beta),
            rows,
            (n_mo, n_core, sizes),
            (n_roots, k),
        )
    }

    /// The tenants of [`Response::new`] and [`Response::restricted`]:
    /// `extended`, D's rows over a restricted space, `None` for a CAS's
    /// plain sigma.
    fn over(
        (device, pinned): (&mut Layout, &mut Layout),
        sigma: &SigmaSpans,
        (alpha, beta): (&StringSet, &StringSet),
        extended: Option<usize>,
        (n_mo, n_core, active): (usize, usize, [usize; 3]),
        (n_roots, k): (usize, usize),
    ) -> Response {
        let n_act = active.iter().sum();
        let layout = match extended.is_none() && alpha.n_electrons() == beta.n_electrons() {
            true => CiLayout::Symmetric,
            false => CiLayout::Full,
        };
        let length = sigma.dim(layout);
        let shape = Shape {
            n_mo,
            n_core,
            n_act,
            active,
            layout,
            penalized: extended.is_some(),
            length,
            strings: alpha.count(),
            roots: n_roots,
            k,
        };
        let (m, a, r) = (n_mo, n_act, n_roots);
        let (a2, a4) = (a * a, a.pow(4));
        let count = shape.count();
        let io = [
            count * k,
            dots_len(r, k),
            2 * (a2 + a4),
            sigma.staging_len(),
            length,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        Response {
            shape,
            c: device.span(length * r),
            b: device.span(length * r * k),
            delta: device.span(length * r * k),
            rhs: device.span(length * r * k),
            x: device.span(length * r * k),
            plus_minus: device.span(length * r),
            rdms: device.span(2 * (a2 + a4)),
            projection: device.span(r * r * k),
            dots: device.span(dots_len(r, k)),
            added: device.span(count * k),
            ones: device.span(length),
            precondition: device.span((length * r).max(shape.full())),
            drift: device.span(length * r),
            sigma_scratch: device.span(sigma.scratch_len(layout)),
            rdm_scratch: device.span(rdm::scratch_len(a, extended.unwrap_or(length))),
            pcg: Pcg::new(device, pinned, length, r * k),
            deflation: None,
            h_integrals: [m * m, m * m * a2, m * m * a2].map(|len| pinned.span(len)),
            h_io: pinned.span(io),
            h_columns: pinned.span(count * k),
            h_work: pinned.span(work_len(&shape)),
            h_diagonal: pinned.span(shape.full()),
        }
    }

    /// These tenants and a deflated response's, after what `device` and
    /// `pinned` already hold, for a Z-vector's products (`crate::zvector`,
    /// "Deflation"): m = 4 vectors a root, at most a third of `L − R`
    /// (none when that is zero, and then the response as it was), W and
    /// AW (`L m R` each) and [`Pcg::deflating`]'s at m and R groups.
    #[must_use]
    pub fn deflating(mut self, device: &mut Layout, pinned: &mut Layout) -> Response {
        let s = self.shape;
        let m = DEFLATION.min(s.length.saturating_sub(s.roots) / 3);
        if m == 0 {
            return self;
        }
        self.pcg = self.pcg.deflating(device, pinned, m, s.roots);
        let w = device.span(s.length * m * s.roots);
        let aw = device.span(s.length * m * s.roots);
        self.deflation = Some((m, w, aw));
        self
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Responding<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let roots = self.shape.roots;
        Responding {
            shape: self.shape,
            c: dev(self.c),
            b: dev(self.b),
            delta: dev(self.delta),
            rhs: dev(self.rhs),
            x: dev(self.x),
            plus_minus: dev(self.plus_minus),
            rdms: dev(self.rdms),
            projection: dev(self.projection),
            dots: dev(self.dots),
            added: dev(self.added),
            ones: dev(self.ones),
            precondition: dev(self.precondition),
            drift: dev(self.drift),
            sigma_scratch: dev(self.sigma_scratch),
            rdm_scratch: dev(self.rdm_scratch),
            solver: self.pcg.carve(scratch),
            #[allow(
                clippy::disallowed_macros,
                reason = "the harvest's counts, a root each"
            )]
            deflation: self
                .deflation
                .map(|(m, w, aw)| (m, dev(w), dev(aw), vec![0; roots])),
            h_integrals: Some(self.h_integrals.map(|span| scratch.pinned(GPU0, span))),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            h_columns: Some(scratch.pinned(GPU0, self.h_columns)),
            h_work: scratch.pinned(GPU0, self.h_work),
            h_diagonal: Some(scratch.pinned(GPU0, self.h_diagonal)),
        }
    }
}

/// What a [`RelaxedHessian`]'s products and its CI rows' solves
/// ([`RelaxedHessian::respond`]) have cost its CI response since it was
/// built ([`RelaxedHessian::counts`]): the work of the module's steps 2
/// and 3, which H's J/K calls are not part of. Each column takes one
/// product's H′; each product one solve over its columns' vectors of the
/// roots of weight, those whose right-hand side is not already within its
/// stop, unless none is, and each `respond` one over its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResponseCounts {
    /// The columns of H̃ applied.
    pub columns: usize,
    /// The block solves the response took: at most one a product or a
    /// `respond`.
    pub solves: usize,
    /// Their sweeps, summed over the solves.
    pub sweeps: usize,
    /// The most sweeps of one solve.
    pub most_sweeps: usize,
    /// The CI vectors H₀'s sigma was applied to inside the solves: a
    /// solve's sweeps over the columns still unconverged at each.
    pub solve_sigmas: usize,
    /// The CI vectors the H′ sigma was applied to, b = H′ c: a root a
    /// nonzero column.
    pub derivative_sigmas: usize,
}

/// The CI-relaxed Hessian at one point (the module's doc), its product a
/// [`LinearOperator`] of order [`Pairs::count`]: [`Hessian`]'s, its J/K
/// calls over every GPU, and the CI's response on gpu0's stream.
pub struct RelaxedHessian<'a, 't> {
    hessian: Hessian<'a>,
    pairs: Pairs,
    sigma: &'a Sigma<'a>,
    response: &'a mut Sigma<'t>,
    sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    energies: &'a [f64],
    /// The weights H̃ was built at, which name its rotating pairs.
    pub(crate) weights: &'a [f64],
    /// The weights its products are at ([`RelaxedHessian::at_weights`]),
    /// `weights` unless the caller asks for others.
    at: &'a [f64],
    /// The CI response's stop ([`RelaxedHessian::response_tolerance`]);
    /// the probe column's products take a looser one of their own
    /// (`crate::zvector`, "The block solve", 2.).
    pub(crate) tolerance: f64,
    /// The most a column's CI rows may be left off by its response,
    /// absolute and over every root of weight, at the column's own size:
    /// the block solve's room while it solves its columns
    /// (`crate::zvector`, "The block solve"), unbounded otherwise.
    pub(crate) bound: f64,
    /// Whether its products take the relaxed stop
    /// ([`RelaxedHessian::relax`]), each column's first norm since then
    /// at the end of the host's work.
    relaxed: bool,
    /// What its products have cost the response ([`Self::counts`]).
    counts: ResponseCounts,
    /// Where its response's deflation is ([`RelaxedHessian::deflate`]).
    deflation: Deflating,
    /// The probe column's Rayleigh quotient once a probe on it has
    /// passed, which every later probe on it reuses
    /// (`crate::zvector`, "The block solve", 2.).
    pub(crate) rho: Option<f64>,
    /// The tenants, borrowed for the point and kept by the caller across
    /// points (a loop's macro iterations): F^I, ppaa and papa on their
    /// host ends, which [`RelaxedHessian::new`] reads them into.
    t: &'a mut Responding<'t>,
}

impl<'a, 't> RelaxedHessian<'a, 't> {
    /// H̃ over `hessian`, H at the same orbitals and weighted RDMs, and the
    /// roots `roots`, unit vectors in the full layout side by side, of the
    /// H₀ `sigma` holds over `alpha` and `beta`, with their `energies` and
    /// `weights`; `response` is a second sigma over the same sets, which
    /// each product sets to its H′. `inactive`, `ppaa` and `papa` are F^I
    /// and the active-space integrals at the point
    /// (`fb_mcscf::fock::build`'s and `EriManager::active_space`'s), read
    /// back here once, into `t`'s host; the roots are copied into `t` in
    /// its layout, the vector of ones uploaded, each root's solve's
    /// preconditioner formed from diag(H₀) and the roots' residuals off
    /// them taken, one sigma (the module's step 3). `t` is [`Response::carve`]'s, laid out for these sets,
    /// orbitals and roots, and borrowed: a loop builds H̃ at each point
    /// over the one carve.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through `t` failed, which took a host end with
    /// it.
    #[debug_requires(
        eq!(energies.len(), t.shape.roots) && eq!(weights.len(), t.shape.roots),
        "an energy and a weight a root"
    )]
    #[debug_requires(
        weights.iter().all(|w| *w >= 0.0) && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the weights are an average: non-negative, summing to 1"
    )]
    #[debug_requires(
        eq!(inactive.len(), t.shape.n_mo * t.shape.n_mo)
            && eq!(ppaa.len(), t.shape.n_mo.pow(2) * t.shape.n_act.pow(2))
            && eq!(papa.len(), t.shape.n_mo.pow(2) * t.shape.n_act.pow(2)),
        "F^I is n_mo² and ppaa and papa n_mo² n_act²"
    )]
    #[debug_requires(
        eq!(roots.len(), t.shape.roots * t.shape.full()),
        "the roots are R vectors in the full layout"
    )]
    #[debug_requires(
        fits_i32!(t.shape.length.checked_mul(t.shape.roots * t.shape.k)),
        "a block's CI vectors fit a 32-bit index"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "H, the two sigmas and their sets, the roots and the integrals"
    )]
    pub fn new(
        hessian: Hessian<'a>,
        held: &mut Held<'_>,
        (sigma, response): (&'a Sigma<'a>, &'a mut Sigma<'t>),
        (alpha, beta): (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
        (energies, weights, roots): (&'a [f64], &'a [f64], Part<'_, f64>),
        (inactive, ppaa, papa): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        t: &'a mut Responding<'t>,
    ) -> Result<Self> {
        let s = t.shape;
        let pairs = Pairs::with_subspaces(s.n_mo, s.n_core, &s.active)?;
        let gpu = held.gpu(GPU0);
        match s.layout {
            CiLayout::Symmetric => pack(gpu, s.strings, s.roots, &roots, &mut t.c)?,
            CiLayout::Full => gpu.stream().copy_device(&mut t.c, &roots)?,
        }
        let mut io = t.h_io.take().expect("the host end is home");
        io[..s.length].fill(1.0);
        io = turn_read!(gpu.stream().upload(&mut t.ones, io)?)?;
        t.h_io = Some(io);
        precondition(gpu, sigma, (alpha, beta), energies, t)?;
        sigma.apply_shifted(
            gpu,
            alpha,
            beta,
            s.layout,
            &t.c,
            &mut t.drift,
            &mut t.sigma_scratch,
            energies,
        )?;
        if s.penalized {
            penalize(gpu, sigma, (alpha, beta), s.layout, &t.c, &mut t.drift)?;
        }
        off_roots(
            gpu,
            (&t.c, &mut t.projection),
            (s.length, s.roots, s.roots),
            &mut part_mut(&mut t.drift, 0, s.length * s.roots),
        )?;
        let [fi, pp, pa] = t.h_integrals.take().expect("the host ends are home");
        let fi = turn_read!(gpu.stream().download(fi, &inactive)?)?;
        let pp = turn_read!(gpu.stream().download(pp, &ppaa)?)?;
        let pa = turn_read!(gpu.stream().download(pa, &papa)?)?;
        t.h_integrals = Some([fi, pp, pa]);
        Ok(RelaxedHessian {
            hessian,
            pairs,
            sigma,
            response,
            sets: (alpha, beta),
            energies,
            weights,
            at: weights,
            tolerance: TOLERANCE,
            bound: f64::INFINITY,
            relaxed: false,
            counts: ResponseCounts::default(),
            deflation: Deflating::Off,
            rho: None,
            t,
        })
    }

    /// The same H̃ with its CI response solved to `tolerance` of its
    /// right-hand side off the roots in place of 1e-8, still at least
    /// 1e-12 of the whole: tighter makes each product nearer H̃'s, at more
    /// sweeps of the response.
    #[debug_requires(
        tolerance > 0.0 && tolerance < 1.0,
        "a relative tolerance in (0, 1)"
    )]
    #[must_use]
    pub fn response_tolerance(self, tolerance: f64) -> Self {
        RelaxedHessian { tolerance, ..self }
    }

    /// The same H̃ as if probed, its probe column's Rayleigh quotient
    /// `rho` handed in: the last MD step's, on the H̃ one step away, so
    /// that no probe on it runs a product (`crate::zvector`, "The block
    /// solve", 2.).
    #[debug_requires(rho > 0.0, "a positive ρ")]
    #[must_use]
    pub fn probed(self, rho: f64) -> Self {
        RelaxedHessian {
            rho: Some(rho),
            ..self
        }
    }

    /// The probe column's Rayleigh quotient it holds, which [`Self::probed`]
    /// takes: `None` until a probe on it has passed, and after
    /// [`Self::at_weights`].
    #[must_use]
    pub fn rho(&self) -> Option<f64> {
        self.rho
    }

    /// diag(H₀) over the full layout into `into`, by the sigma it holds:
    /// the coupled solve's CI preconditioner ([`crate::coupled`]).
    ///
    /// # Errors
    /// The launch's failure.
    pub(crate) fn ci_diagonal(
        &self,
        gpu: &GpuResources,
        into: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        self.sigma.diagonal(gpu, self.sets.0, self.sets.1, into)
    }

    /// Its products from here at the relaxed stop when `on`
    /// (`crate::zvector`, "Inexact products"), each column's relative
    /// stop `½ √(ν / ‖x‖)` of [`Self::response_tolerance`]'s, ν the
    /// column's norm at its first product from here on (a `pcg` from
    /// zero: its first direction's), still at most the bound's; the fixed
    /// stop again when not.
    pub(crate) fn relax(&mut self, on: bool) {
        let k = self.t.shape.k;
        let at = work_len(&self.t.shape) - k;
        self.t.h_work[at..at + k].fill(0.0);
        self.relaxed = on;
    }

    /// Its response deflated from here (`crate::zvector`, "Deflation"),
    /// when its tenants are [`Response::deflating`]'s and it has not
    /// tried yet: the next product's solve harvests W, AW follows by m
    /// sigmas a root of weight, and every later solve, a product's or
    /// [`Self::respond`]'s, is deflated by them. A harvest short of m
    /// for a root of weight leaves the response as it was.
    pub(crate) fn deflate(&mut self) {
        if self.t.deflation.is_some() && self.deflation == Deflating::Off {
            self.deflation = Deflating::Armed;
        }
    }

    /// What the products of its [`LinearOperator::apply`] and the solves of
    /// [`Self::respond`] have cost the CI response since it was built: the
    /// coupled product ([`Self::apply_coupled`]) solves nothing and is not
    /// counted.
    #[must_use]
    pub fn counts(&self) -> ResponseCounts {
        self.counts
    }

    /// z_c of column `column` of the last product, x its input: `‖x‖ δ`,
    /// δ the response along `x / ‖x‖` the product kept, every root
    /// projected out, into `into` in the full layout (`L R`, L the full
    /// layout's length, root r's from `r L`), PySCF's `gen_g_hop` CI
    /// coordinates, unweighted. Its part along the roots before the
    /// projection, `c_s · ‖x‖ δ_r` at `s + R r`, goes into `along`: at
    /// unequal weights the other roots' part the response carries, the
    /// rotations among them, and rounding at equal ones. Enqueued on
    /// gpu0's stream, with one read, of `along`.
    ///
    /// # Errors
    /// An enqueue's, a launch's or the read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(lt!(column, self.t.shape.k), "a column of the layout's block")]
    #[debug_requires(
        le!(self.t.shape.full() * self.t.shape.roots, into.len())
            && eq!(along.len(), self.t.shape.roots * self.t.shape.roots),
        "into holds the roots' L R and along R²"
    )]
    pub fn delta(
        &mut self,
        held: &mut Held<'_>,
        column: usize,
        into: &mut impl DeviceSliceMut<f64>,
        along: &mut [f64],
    ) -> Status {
        let s = self.t.shape;
        let (m, a, l, r) = (s.n_mo, s.n_act, s.length, s.roots);
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (li, ri) = (l as i32, r as i32);
        let Responding {
            c,
            delta,
            plus_minus,
            projection,
            h_io,
            h_work,
            ..
        } = &mut *self.t;
        let norm = h_work[2 * m * m + a * a + 3 * a.pow(4) + column];
        let gpu = held.gpu(GPU0);
        let from = part(delta, column * r * l, r * l);
        gpu.geam(
            OP_N, OP_N, li, ri, norm, &from, li, 0.0, &from, li, plus_minus, li,
        )?;
        let mut overlaps = part_mut(projection, 0, r * r);
        gpu.gemm(
            OP_T,
            OP_N,
            ri,
            ri,
            li,
            1.0,
            &*c,
            li,
            &*plus_minus,
            li,
            0.0,
            &mut overlaps,
            ri,
        )?;
        let io = h_io.take().expect("the host end is home");
        let io = turn_read!(gpu.stream().download(io, &part(&overlaps, 0, r * r))?)?;
        along.copy_from_slice(&io[..r * r]);
        *h_io = Some(io);
        gpu.gemm(
            OP_N, OP_N, li, ri, ri, -1.0, &*c, li, &overlaps, ri, 1.0, plus_minus, li,
        )?;
        let full = s.full() * r;
        match s.layout {
            CiLayout::Symmetric => unpack(gpu, s.strings, r, &*plus_minus, into),
            CiLayout::Full => gpu
                .stream()
                .copy_device(&mut part_mut(into, 0, full), &part(plus_minus, 0, full)),
        }
    }

    /// The same H̃ with its products at `weights` in place of the weights
    /// it was built at, which still name its rotating pairs (the Θ block of
    /// [`RelaxedHessian::apply_coupled`], [`rotating_pairs`]). One-hot e_I
    /// is root I's own parameter Hessian at a state average's solution: H
    /// is then built at root I's RDMs and Fock ([`Hessian::new`]), the
    /// exact Hessian of `E_I(C exp κ)` at orbitals not stationary for it,
    /// and the response and H_oc take root I alone.
    #[debug_requires(eq!(weights.len(), self.weights.len()), "a weight a root")]
    #[debug_requires(
        weights.iter().all(|w| *w >= 0.0) && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
        "the weights are an average: non-negative, summing to 1"
    )]
    #[must_use]
    pub fn at_weights(self, weights: &'a [f64]) -> Self {
        RelaxedHessian {
            at: weights,
            rho: None,
            ..self
        }
    }

    /// x_c whose CI rows in [`RelaxedHessian::apply_coupled`] at x_o and Θ
    /// zero are `g`'s off the roots, on k columns (the module's "The CI
    /// rows' solve"): `P (H₀ − E_r) x_c,r = P g_r` for each root of weight
    /// of the products' weights, x_c,r zero for a root of weight 0. `g` and
    /// `into` are in the coupled product's CI coordinates, the full layout,
    /// root r's at `r L` of a column's `L R`, and `into` comes off every
    /// root. One `pcg` solve over the k columns' vectors of the roots of
    /// weight, step 3's, from zero, each vector to `tolerance / √R₊` on its true residual,
    /// R₊ the roots of weight, so that a column's CI rows are within
    /// `tolerance` over every root. No J/K call: H, H′ and H_oc are not
    /// taken. It overwrites the response [`RelaxedHessian::delta`] reads,
    /// and [`Self::counts`] counts its solves, sweeps and sigmas.
    ///
    /// # Errors
    /// `pcg`'s `Divergence` for a direction `P (H₀ − E_r)` is not positive
    /// along, `MaxIterationsExceeded` past 200 sweeps, an enqueue's or a
    /// launch's failure.
    #[debug_requires(le!(1, k) && le!(k, self.t.shape.k), "a column, at most the layout's block")]
    #[debug_requires(
        le!(k * self.t.shape.roots * self.t.shape.full(), g.len())
            && le!(k * self.t.shape.roots * self.t.shape.full(), into.len()),
        "g and into hold k columns of the roots' full layout"
    )]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    pub fn respond(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        g: &Part<'_, f64>,
        into: &mut PartMut<'_, f64>,
        tolerance: f64,
    ) -> Status {
        let s = self.t.shape;
        let (m, a, l, r) = (s.n_mo, s.n_act, s.length, s.roots);
        let vectors = r * k;
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (li, ri, vi) = (l as i32, r as i32, vectors as i32);
        let (alpha, beta) = self.sets;
        let (sigma, layout) = (self.sigma, s.layout);
        let (at, energies) = (self.at, self.energies);
        let stop = tolerance / (at.iter().filter(|w| **w > 0.0).count() as f64).sqrt();
        let Responding {
            c,
            b,
            delta,
            rhs,
            x,
            projection,
            precondition,
            drift,
            sigma_scratch,
            solver,
            h_work,
            deflation: deflated,
            ..
        } = &mut *self.t;
        // The residuals' place past the norms', as the product's.
        let residuals = &mut h_work[2 * m * m + a * a + 3 * a.pow(4) + s.k..][..vectors];

        // P g in the layout, through b's place; x_c through δ's.
        let gpu = held.gpu(GPU0);
        {
            let mut packed = part_mut(b, 0, l * vectors);
            match layout {
                CiLayout::Symmetric => pack(gpu, s.strings, vectors, g, &mut packed)?,
                CiLayout::Full => gpu
                    .stream()
                    .copy_device(&mut packed, &part(g, 0, l * vectors))?,
            }
            let mut overlaps = part_mut(projection, 0, r * vectors);
            gpu.gemm(
                OP_T,
                OP_N,
                ri,
                vi,
                li,
                1.0,
                &*c,
                li,
                &packed,
                li,
                0.0,
                &mut overlaps,
                ri,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                li,
                vi,
                ri,
                -1.0,
                &*c,
                li,
                &overlaps,
                ri,
                1.0,
                &mut packed,
                li,
            )?;
        }
        gpu.stream().zero(&mut part_mut(delta, 0, l * vectors))?;
        #[allow(
            clippy::disallowed_methods,
            reason = "the block's vectors of the roots of weight, at most R k"
        )]
        let mut solved = Vec::with_capacity(vectors);
        for root in (0..r).filter(|&root| at[root] > 0.0) {
            solved.extend((0..k).map(|j| (j, root, 1.0)));
        }
        if !solved.is_empty() {
            let solve = Solve {
                step: "the CI-relaxed Hessian's CI rows",
                sigma: (sigma, alpha, beta, layout, s.penalized),
                energies,
                tolerance: stop,
            };
            let tenants = (
                &*b,
                &mut *rhs,
                &mut *x,
                (&*c, &*drift, &*precondition),
                (&mut *projection, &mut *sigma_scratch),
                &mut *solver,
            );
            let spaces = deflated
                .as_ref()
                .filter(|_| self.deflation == Deflating::Ready)
                .map(|(m, w, aw, _)| (part(w, 0, l * m * r), part(aw, 0, l * m * r)));
            solve.run(
                held,
                &solved,
                (l, r),
                tenants,
                (
                    &mut residuals[..solved.len()],
                    spaces.as_ref().map(|(w, aw)| Deflation::By(w, aw)),
                ),
                &mut self.counts,
            )?;
        }
        let gpu = held.gpu(GPU0);
        for (at, &(j, root, _)) in solved.iter().enumerate() {
            gpu.stream().copy_device(
                &mut part_mut(delta, (j * r + root) * l, l),
                &part(x, at * l, l),
            )?;
        }
        let gpu = held.gpu(GPU0);
        let full = s.full() * vectors;
        match layout {
            CiLayout::Symmetric => {
                unpack(gpu, s.strings, vectors, &part(delta, 0, l * vectors), into)
            }
            CiLayout::Full => gpu
                .stream()
                .copy_device(&mut part_mut(into, 0, full), &part(delta, 0, full)),
        }
    }

    /// The unreduced operator on k columns of (x_o, x_c, Θ), solving
    /// nothing (the module's "The coupled product"): x_o over the packed
    /// pairs, `count` a column, in `x_o`; x_c the CI part off the roots in
    /// the full layout, root r's at `r L` of a column's `L R`, in `x_c`,
    /// z_c's coordinates ([`RelaxedHessian::delta`]); Θ_sr, the
    /// coefficient of c_s in root r's part, for each rotating pair r < s
    /// of the weights H̃ was built at in [`rotating_pairs`]' order, in
    /// `theta`, none when no pair rotates. Into `y_o` the orbital rows
    /// `H x_o + H_oc x_c`, x_c with Θ's part along the roots, into `y_c`
    /// the CI rows `P (H′(x_o) c_r + (H₀ − E_r) x_c,r)`, unweighted, zero
    /// for a root of weight 0, and into `y_theta` the rotation rows
    /// `c_s · H′(x_o) c_r + (E_s − E_r) Θ_sr`, unscaled. H's products are
    /// its block's ([`Hessian::block`]), and a block whose x_o is zero
    /// throughout takes none, its orbital rows `H_oc x_c` with no J/K
    /// call. It overwrites the response
    /// [`RelaxedHessian::delta`] reads, which is the last
    /// [`LinearOperator::apply`]'s.
    ///
    /// # Errors
    /// H's product's, an enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(le!(1, k) && le!(k, self.t.shape.k), "a column, at most the layout's block")]
    #[debug_requires(
        le!(k * self.pairs.count(), x_o.len())
            && le!(k * self.pairs.count(), y_o.len())
            && le!(k * self.t.shape.roots * self.t.shape.full(), x_c.len())
            && le!(k * self.t.shape.roots * self.t.shape.full(), y_c.len()),
        "x_o and y_o hold k columns of pairs, x_c and y_c k of the roots' full layout"
    )]
    #[debug_requires(
        eq!(theta.len(), k * rotating_pairs(self.weights).filter(|&p| p).count())
            && eq!(y_theta.len(), theta.len()),
        "theta and y_theta hold a rotation a rotating pair a column"
    )]
    pub fn apply_coupled(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        (x_o, x_c, theta): (&Part<'_, f64>, &Part<'_, f64>, &[f64]),
        (y_o, y_c, y_theta): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>, &mut [f64]),
    ) -> Status {
        self.apply_coupled_with(
            held,
            k,
            Rotations::Unequal,
            (x_o, x_c, theta),
            (y_o, y_c, y_theta),
        )
    }

    /// [`RelaxedHessian::apply_coupled`] with Θ at the pairs `slots` names
    /// at the weights H̃ was built at, in pair order: at
    /// [`Rotations::Unequal`] the rotating pairs, `apply_coupled` itself;
    /// at [`Rotations::Every`] every pair r < s, an equal pair's rotation
    /// row `c_s · H′(x_o) c_r + (E_s − E_r) Θ_sr` as a rotating one's, for
    /// a functional E_SA does not hold stationary along it (the QD
    /// Hessian's E_ρ, `docs/nevpt2_hessian.md`, "The QD Hessian").
    ///
    /// # Errors
    /// H's product's, an enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(le!(1, k) && le!(k, self.t.shape.k), "a column, at most the layout's block")]
    #[debug_requires(
        le!(k * self.pairs.count(), x_o.len())
            && le!(k * self.pairs.count(), y_o.len())
            && le!(k * self.t.shape.roots * self.t.shape.full(), x_c.len())
            && le!(k * self.t.shape.roots * self.t.shape.full(), y_c.len()),
        "x_o and y_o hold k columns of pairs, x_c and y_c k of the roots' full layout"
    )]
    #[debug_requires(
        eq!(theta.len(), k * slots.slots(self.weights))
            && eq!(y_theta.len(), theta.len()),
        "theta and y_theta hold a rotation a pair of slots a column"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "the three blocks of rows, step by step"
    )]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    pub fn apply_coupled_with(
        &mut self,
        held: &mut Held<'_>,
        k: usize,
        slots: Rotations,
        (x_o, x_c, theta): (&Part<'_, f64>, &Part<'_, f64>, &[f64]),
        (y_o, y_c, y_theta): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>, &mut [f64]),
    ) -> Status {
        let s = self.t.shape;
        let (m, a, l, r) = (s.n_mo, s.n_act, s.length, s.roots);
        let (a2, a4) = (a * a, a.pow(4));
        let count = self.pairs.count();
        let (vectors, rk) = (r * k, r * r * k);
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (li, ri, vi) = (l as i32, r as i32, vectors as i32);
        let (weights, at, energies) = (self.weights, self.at, self.energies);
        let rotations = || {
            (0..r)
                .flat_map(move |low| (low + 1..r).map(move |high| (low, high)))
                .zip(slots.pairs(weights))
                .filter_map(|(pair, rotates)| rotates.then_some(pair))
        };
        #[allow(
            clippy::disallowed_methods,
            reason = "the block's column indices, as LinearOperator::apply takes them"
        )]
        let columns: Vec<usize> = (0..k).collect();
        // x_o on the host, for H′ below; a block whose orbital rows are all
        // zero takes no J/K call, H x_o being zero (the block solve's w and
        // its gaps).
        let mut host = self.t.h_columns.take().expect("the host end is home");
        host = turn_read!(
            held.gpu(GPU0)
                .stream()
                .download(host, &part(x_o, 0, count * k))?
        )?;
        let orbital = host[..count * k].iter().any(|v| *v != 0.0);
        self.t.h_columns = Some(host);
        if orbital {
            self.hessian
                .apply(held, &columns, &part(x_o, 0, count * k), y_o, false)?;
        } else {
            held.gpu(GPU0)
                .stream()
                .zero(&mut part_mut(y_o, 0, count * k))?;
        }
        let (alpha, beta) = self.sets;
        let (sigma, layout) = (self.sigma, s.layout);
        let Responding {
            c,
            b,
            delta,
            plus_minus,
            rdms,
            projection,
            dots,
            added,
            ones,
            sigma_scratch,
            rdm_scratch,
            h_integrals,
            h_io,
            h_columns,
            h_work,
            ..
        } = &mut *self.t;
        let [fi, ppaa, papa] = h_integrals.as_ref().expect("the host ends are home");
        let ints = Integrals {
            orbitals: (s.n_mo, s.n_core, s.n_act),
            fi,
            ppaa,
            papa,
        };
        let (kappa, rest) = h_work.split_at_mut(m * m);
        let (adjoint, rest) = rest.split_at_mut(m * m);
        let (h1, rest) = rest.split_at_mut(a2);
        let (eri1, rest) = rest.split_at_mut(a4);
        let (xs, rest) = rest.split_at_mut(a4);
        let (sym, rest) = rest.split_at_mut(a4);
        let (norms, rest) = rest.split_at_mut(k);
        let (_, read) = rest.split_at_mut(k);

        // X = x_c in the layout, through δ's place, and Y = (H₀ − E_r) X
        // through b's.
        let gpu = held.gpu(GPU0);
        let mut xc = part_mut(delta, 0, l * vectors);
        match layout {
            CiLayout::Symmetric => pack(gpu, s.strings, vectors, x_c, &mut xc)?,
            CiLayout::Full => gpu
                .stream()
                .copy_device(&mut xc, &part(x_c, 0, l * vectors))?,
        }
        let mut y = part_mut(b, 0, l * vectors);
        // E_r inside the sigma's constant, a vector at a time (#4286).
        for v in 0..vectors {
            sigma.apply_shifted(
                gpu,
                alpha,
                beta,
                layout,
                &part(&xc, v * l, l),
                &mut part_mut(&mut y, v * l, l),
                sigma_scratch,
                &[energies[v % r]],
            )?;
        }
        if s.penalized {
            penalize(gpu, sigma, (alpha, beta), layout, &xc, &mut y)?;
        }
        // Θ's part along the roots, X_r += Σ_s Θ_sr c_s, and its exact
        // image Y_r += Σ_s (E_s − E_r) Θ_sr c_s: one gemm of C by the k
        // rotations each. Taking (H₀ − E_r) c_s as (E_s − E_r) c_s leaves
        // the roots' own residual out of the CI rows, which at the solution
        // it is not (`docs/casscf_hessian.md`, "The bound on the response
        // tolerance").
        if !theta.is_empty() {
            let per = theta.len() / k;
            for scaled in [false, true] {
                let mut io = h_io.take().expect("the host end is home");
                io[..rk].fill(0.0);
                for j in 0..k {
                    for ((low, high), value) in rotations().zip(&theta[j * per..][..per]) {
                        // Root `low`'s part along c_high and root `high`'s
                        // along c_low, each times E_s − E_r in Y.
                        let (along_high, along_low) = match scaled {
                            false => (*value, -*value),
                            true => {
                                let gap = energies[high] - energies[low];
                                (*value * gap, *value * gap)
                            }
                        };
                        io[high + r * (low + r * j)] = along_high;
                        io[low + r * (high + r * j)] = along_low;
                    }
                }
                let mut rotation = part_mut(projection, 0, rk);
                *h_io = Some(turn_read!(gpu.stream().upload(&mut rotation, io)?)?);
                let to = if scaled { &mut y } else { &mut xc };
                gpu.gemm(
                    OP_N, OP_N, li, vi, ri, 1.0, &*c, li, &rotation, ri, 1.0, to, li,
                )?;
            }
        }
        // Each column's ‖X‖², past the overlaps' place.
        gpu.gemm_strided_batched(
            OP_T,
            OP_N,
            1,
            1,
            li * ri,
            1.0,
            &xc,
            li * ri,
            (l * r) as i64,
            &xc,
            li * ri,
            (l * r) as i64,
            0.0,
            &mut part_mut(dots, rk, k),
            1,
            1,
            k as i32,
        )?;

        // Then H′(x_o) c a column onto Y, x_o read back above.
        let mut host = h_columns.take().expect("the host end is home");
        for j in 0..k {
            let column = &host[j * count..][..count];
            if column.iter().all(|v| *v == 0.0) {
                continue;
            }
            kappa.fill(0.0);
            for q in 0..m {
                for p in q + 1..m {
                    if let Some(at) = self.pairs.position(p, q) {
                        kappa[p + m * q] = column[at];
                        kappa[q + m * p] = -column[at];
                    }
                }
            }
            ints.derivative(kappa, h1, eri1, xs);
            let gpu = held.gpu(GPU0);
            let io = h_io.take().expect("the host end is home");
            let pending = self
                .response
                .set_integrals(gpu.stream(), 0.0, h1, eri1, io)?;
            *h_io = Some(turn_read!(pending)?);
            self.response
                .apply(gpu, alpha, beta, layout, &*c, plus_minus, sigma_scratch)?;
            let lr = (l * r) as i32;
            gpu.gemm(
                OP_N,
                OP_N,
                lr,
                1,
                1,
                1.0,
                &*plus_minus,
                lr,
                &*ones,
                1,
                1.0,
                &mut part_mut(&mut y, j * l * r, l * r),
                lr,
            )?;
        }

        // The overlaps C^T Y and the norms: one read. Then Y off the roots,
        // a root of weight 0's rows zero, and y_c in the full layout.
        let gpu = held.gpu(GPU0);
        gpu.gemm(
            OP_T,
            OP_N,
            ri,
            vi,
            li,
            1.0,
            &*c,
            li,
            &y,
            li,
            0.0,
            &mut part_mut(dots, 0, rk),
            ri,
        )?;
        let io = h_io.take().expect("the host end is home");
        let io = turn_read!(gpu.stream().download(io, &part(dots, 0, rk + k))?)?;
        read[..rk + k].copy_from_slice(&io[..rk + k]);
        *h_io = Some(io);
        let (overlap, squares) = read.split_at(rk);
        for (norm, square) in norms.iter_mut().zip(&squares[..k]) {
            *norm = square.sqrt();
        }
        gpu.gemm(
            OP_N,
            OP_N,
            li,
            vi,
            ri,
            -1.0,
            &*c,
            li,
            &part(dots, 0, rk),
            ri,
            1.0,
            &mut y,
            li,
        )?;
        for v in (0..vectors).filter(|v| at[v % r] == 0.0) {
            gpu.stream().zero(&mut part_mut(&mut y, v * l, l))?;
        }
        let full = s.full() * vectors;
        match layout {
            CiLayout::Symmetric => unpack(gpu, s.strings, vectors, &y, y_c)?,
            CiLayout::Full => gpu
                .stream()
                .copy_device(&mut part_mut(y_c, 0, full), &part(&y, 0, full))?,
        }
        let per = theta.len() / k.max(1);
        for j in 0..k {
            let o = |s: usize, of: usize| overlap[s + r * (of + r * j)];
            for ((low, high), to) in rotations().zip(&mut y_theta[j * per..][..per]) {
                *to = 0.5 * (o(high, low) + o(low, high));
            }
        }

        // H_oc X a column: γ_T and Γ_T from c ± X / ‖X‖, then the adjoint,
        // scaled back by ‖X‖.
        for j in 0..k {
            let packed = &mut host[j * count..][..count];
            if norms[j] == 0.0 {
                packed.fill(0.0);
                continue;
            }
            let gpu = held.gpu(GPU0);
            let xj = part(&xc, j * r * l, r * l);
            for (sign, place) in [(1.0, 0), (-1.0, a2 + a4)] {
                gpu.geam(
                    OP_N,
                    OP_N,
                    li,
                    ri,
                    1.0,
                    &*c,
                    li,
                    sign / norms[j],
                    &xj,
                    li,
                    plus_minus,
                    li,
                )?;
                let mut region = part_mut(rdms, place, a2 + a4);
                let (mut gamma, mut gamma2) = split_at_mut(&mut region, a2);
                rdm::rdm12(
                    gpu,
                    (alpha, beta),
                    layout,
                    at,
                    &*plus_minus,
                    &mut gamma,
                    &mut gamma2,
                    rdm_scratch,
                )?;
            }
            let io = h_io.take().expect("the host end is home");
            let io = turn_read!(gpu.stream().download(io, &part(rdms, 0, 2 * (a2 + a4)))?)?;
            let (plus, minus) = io[..2 * (a2 + a4)].split_at(a2 + a4);
            for (i, v) in h1.iter_mut().enumerate() {
                *v = 0.5 * (plus[i] - minus[i]);
            }
            for (i, v) in eri1.iter_mut().enumerate() {
                *v = 0.5 * (plus[a2 + i] - minus[a2 + i]);
            }
            *h_io = Some(io);
            ints.adjoint(h1, eri1, sym, adjoint);
            for q in 0..m {
                for p in q + 1..m {
                    if let Some(at) = self.pairs.position(p, q) {
                        packed[at] = norms[j] * (adjoint[p + m * q] - adjoint[q + m * p]);
                    }
                }
            }
        }

        // H_oc X up, and onto H's products.
        let gpu = held.gpu(GPU0);
        let mut to = part_mut(added, 0, count * k);
        *h_columns = Some(turn_read!(gpu.stream().upload(&mut to, host)?)?);
        let ck = (count * k) as i32;
        gpu.gemm(OP_N, OP_N, ck, 1, 1, 1.0, &to, ck, &*ones, 1, 1.0, y_o, ck)
    }
}

impl LinearOperator for RelaxedHessian<'_, '_> {
    /// `output = H̃ input`: H's product, then each column's CI response
    /// (the module's four steps), one solve over the block's roots; there
    /// is no fp32 product.
    #[allow(clippy::too_many_lines, reason = "the product, step by step")]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        columns: &[usize],
        input: &Part<'_, f64>,
        output: &mut PartMut<'_, f64>,
        _: bool,
    ) -> Status {
        self.hessian.apply(held, columns, input, output, false)?;
        let s = self.t.shape;
        let (m, a, l, r, k) = (s.n_mo, s.n_act, s.length, s.roots, columns.len());
        let (a2, a4) = (a * a, a.pow(4));
        let count = self.pairs.count();
        let vectors = r * k;
        // The extents the BLAS takes, each within `new`'s contracts' i32.
        let (li, ri) = (l as i32, r as i32);
        let (alpha, beta) = self.sets;
        let (sigma, layout) = (self.sigma, s.layout);
        let (tolerance, bound, relaxed) = (self.tolerance, self.bound, self.relaxed);
        // The roots that take a solve, whose CI rows share the bound.
        let solving = self.at.iter().filter(|w| **w > 0.0).count() as f64;
        let Responding {
            c,
            b,
            delta,
            rhs,
            x,
            plus_minus,
            rdms,
            projection,
            dots,
            added,
            ones,
            precondition,
            drift,
            sigma_scratch,
            rdm_scratch,
            solver,
            h_integrals,
            h_io,
            h_columns,
            h_work,
            deflation: deflated,
            ..
        } = &mut *self.t;
        let [fi, ppaa, papa] = h_integrals.as_ref().expect("the host ends are home");
        let ints = Integrals {
            orbitals: (s.n_mo, s.n_core, s.n_act),
            fi,
            ppaa,
            papa,
        };
        let (h_work, first) = h_work.split_at_mut(work_len(&s) - s.k);
        let (kappa, rest) = h_work.split_at_mut(m * m);
        let (adjoint, rest) = rest.split_at_mut(m * m);
        let (h1, rest) = rest.split_at_mut(a2);
        let (eri1, rest) = rest.split_at_mut(a4);
        let (xs, rest) = rest.split_at_mut(a4);
        let (sym, rest) = rest.split_at_mut(a4);
        let (norms, rest) = rest.split_at_mut(k);
        let (residuals, read) = rest.split_at_mut(r * k);

        // The columns on the host, each's norm, and b = H′(x̂) c a column.
        let mut host = h_columns.take().expect("the host end is home");
        host = turn_read!(
            held.gpu(GPU0)
                .stream()
                .download(host, &part(input, 0, count * k))?
        )?;
        for (j, norm) in norms.iter_mut().enumerate() {
            let column = &host[j * count..][..count];
            *norm = column.iter().map(|v| v * v).sum::<f64>().sqrt();
        }
        for j in 0..k {
            let mut bj = part_mut(b, j * r * l, r * l);
            if norms[j] == 0.0 {
                held.gpu(GPU0).stream().zero(&mut bj)?;
                continue;
            }
            kappa.fill(0.0);
            for q in 0..m {
                for p in q + 1..m {
                    if let Some(at) = self.pairs.position(p, q) {
                        let v = host[j * count + at] / norms[j];
                        kappa[p + m * q] = v;
                        kappa[q + m * p] = -v;
                    }
                }
            }
            ints.derivative(kappa, h1, eri1, xs);
            let gpu = held.gpu(GPU0);
            let io = h_io.take().expect("the host end is home");
            let pending = self
                .response
                .set_integrals(gpu.stream(), 0.0, h1, eri1, io)?;
            *h_io = Some(turn_read!(pending)?);
            self.response
                .apply(gpu, alpha, beta, layout, &*c, &mut bj, sigma_scratch)?;
            self.counts.derivative_sigmas += r;
        }
        self.counts.columns += k;

        // Each b's overlaps with the roots and its norm, then b off the
        // roots and that norm: one read.
        {
            let gpu = held.gpu(GPU0);
            let nb = vectors as i32;
            let o = r * vectors;
            let mut overlaps = part_mut(dots, 0, o);
            gpu.gemm(
                OP_T,
                OP_N,
                ri,
                nb,
                li,
                1.0,
                &*c,
                li,
                &part(b, 0, l * vectors),
                li,
                0.0,
                &mut overlaps,
                ri,
            )?;
            for (at, projected) in [(o, false), (o + vectors, true)] {
                if projected {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        li,
                        nb,
                        ri,
                        -1.0,
                        &*c,
                        li,
                        &part(dots, 0, o),
                        ri,
                        1.0,
                        &mut part_mut(b, 0, l * vectors),
                        li,
                    )?;
                }
                let every = part(b, 0, l * vectors);
                gpu.gemm_strided_batched(
                    OP_T,
                    OP_N,
                    1,
                    1,
                    li,
                    1.0,
                    &every,
                    li,
                    l as i64,
                    &every,
                    li,
                    l as i64,
                    0.0,
                    &mut part_mut(dots, at, vectors),
                    1,
                    1,
                    nb,
                )?;
            }
            let io = h_io.take().expect("the host end is home");
            let io = turn_read!(gpu.stream().download(io, &part(dots, 0, o + 2 * vectors))?)?;
            read[..o + 2 * vectors].copy_from_slice(&io[..o + 2 * vectors]);
            *h_io = Some(io);
        }
        let (overlap, rest) = read.split_at(r * vectors);
        let (whole, off) = rest.split_at(vectors);

        // δ: one solve over the block's vectors of the roots of weight
        // that need one, then the other roots' part.
        held.gpu(GPU0)
            .stream()
            .zero(&mut part_mut(delta, 0, l * vectors))?;
        // The stop on P b̂'s rows, b̂ the column's unit direction's:
        // `tolerance` of them, no tighter than rounding, and at most the
        // root's share of the bound over the column's norm. The right-hand
        // side is scaled so `tolerance` on it is that stop; one already
        // within it takes no solve.
        // Relaxed, the relative stop is `½ √(ν / ‖x‖)` of `tolerance`, ν
        // the column's first norm since `relax`.
        let loosen: &[f64] = match relaxed {
            true => {
                for (j, &column) in columns.iter().enumerate() {
                    if first[column] == 0.0 {
                        first[column] = norms[j];
                    }
                }
                first
            }
            false => &[],
        };
        let scale = |j: usize, root: usize| {
            let (whole, off) = (whole[j * r + root].sqrt(), off[j * r + root].sqrt());
            let relative = match loosen.is_empty() || norms[j] == 0.0 {
                true => tolerance,
                false => 0.5 * (loosen[columns[j]] / norms[j]).sqrt() * tolerance,
            };
            let stop = (relative * off)
                .max(ROUNDOFF * whole)
                .min(bound / (solving.sqrt() * norms[j]));
            match off <= stop {
                true => 0.0,
                false => tolerance / stop,
            }
        };
        #[allow(
            clippy::disallowed_methods,
            reason = "the block's vectors that take a solve, at most R k"
        )]
        let mut solved = Vec::with_capacity(vectors);
        for root in (0..r).filter(|&root| self.at[root] > 0.0) {
            solved.extend(
                (0..k)
                    .map(|j| (j, root, scale(j, root)))
                    .filter(|v| v.2 > 0.0),
            );
        }
        if !solved.is_empty() {
            let solve = Solve {
                step: "the CI-relaxed Hessian's response",
                sigma: (sigma, alpha, beta, layout, s.penalized),
                energies: self.energies,
                tolerance,
            };
            let tenants = (
                &*b,
                &mut *rhs,
                &mut *x,
                (&*c, &*drift, &*precondition),
                (&mut *projection, &mut *sigma_scratch),
                &mut *solver,
            );
            let state = self.deflation;
            let (mut w_out, w_in, aw_in);
            let deflation = match (state, deflated.as_mut()) {
                (Deflating::Armed, Some((m, w, _, harvested))) => {
                    w_out = part_mut(w, 0, l * *m * r);
                    Some(Deflation::Harvest(&mut w_out, &mut harvested[..]))
                }
                (Deflating::Ready, Some((m, w, aw, _))) => {
                    (w_in, aw_in) = (part(w, 0, l * *m * r), part(aw, 0, l * *m * r));
                    Some(Deflation::By(&w_in, &aw_in))
                }
                _ => None,
            };
            solve.run(
                held,
                &solved,
                (l, r),
                tenants,
                (&mut residuals[..solved.len()], deflation),
                &mut self.counts,
            )?;
            if state == Deflating::Armed
                && let Some((m, w, aw, harvested)) = deflated.as_mut()
            {
                // AW by the operator on each harvested vector off the
                // roots, or no deflation when a root of weight harvested
                // short.
                let at = self.at;
                let every = (0..r).all(|root| at[root] <= 0.0 || harvested[root] == *m);
                self.deflation = if every {
                    let gpu = held.gpu(GPU0);
                    for root in (0..r).filter(|&root| at[root] > 0.0) {
                        for i in 0..*m {
                            let place = (root * *m + i) * l;
                            off_roots(
                                gpu,
                                (&*c, &mut *projection),
                                (l, r, 1),
                                &mut part_mut(w, place, l),
                            )?;
                            shifted(
                                gpu,
                                (sigma, alpha, beta, layout, s.penalized),
                                (&*c, &*drift),
                                (&mut *projection, &mut *sigma_scratch),
                                (self.energies, &|_| root),
                                (l, r, 1),
                                &part(w, place, l),
                                &mut part_mut(aw, place, l),
                            )?;
                            self.counts.solve_sigmas += 1;
                        }
                    }
                    log::debug!(
                        "the CI-relaxed Hessian's response: deflated from here by {m} harvested \
                         vectors a root of weight"
                    );
                    Deflating::Ready
                } else {
                    log::debug!(
                        "the CI-relaxed Hessian's response: a root of weight harvested fewer \
                         than {m} ({harvested:?}); not deflated"
                    );
                    Deflating::Spent
                };
            }
        }
        let gpu = held.gpu(GPU0);
        for (at, &(j, root, scale)) in solved.iter().enumerate() {
            let from = part(x, at * l, l);
            gpu.geam(
                OP_N,
                OP_N,
                li,
                1,
                -1.0 / scale,
                &from,
                li,
                0.0,
                &from,
                li,
                &mut part_mut(delta, (j * r + root) * l, l),
                li,
            )?;
        }
        for root in (0..r).filter(|&root| self.at[root] > 0.0) {
            let e_r = self.energies[root];
            for j in 0..k {
                let mut to = part_mut(delta, (j * r + root) * l, l);
                for other in (0..r).filter(|&other| other != root) {
                    let gap = self.energies[other] - e_r;
                    if gap.abs() < GAP_FLOOR {
                        continue;
                    }
                    let coefficient = -overlap[other + r * (j * r + root)] / gap;
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        li,
                        1,
                        1,
                        coefficient,
                        &part(c, other * l, l),
                        li,
                        &*ones,
                        1,
                        1.0,
                        &mut to,
                        li,
                    )?;
                }
            }
        }

        // H_oc δ a column: γ_T and Γ_T from c ± δ, then the adjoint.
        for j in 0..k {
            let packed = &mut host[j * count..][..count];
            if norms[j] == 0.0 {
                packed.fill(0.0);
                continue;
            }
            let gpu = held.gpu(GPU0);
            let dj = part(delta, j * r * l, r * l);
            for (sign, at) in [(1.0, 0), (-1.0, a2 + a4)] {
                gpu.geam(
                    OP_N, OP_N, li, ri, 1.0, &*c, li, sign, &dj, li, plus_minus, li,
                )?;
                let mut region = part_mut(rdms, at, a2 + a4);
                let (mut gamma, mut gamma2) = split_at_mut(&mut region, a2);
                rdm::rdm12(
                    gpu,
                    (alpha, beta),
                    layout,
                    self.at,
                    &*plus_minus,
                    &mut gamma,
                    &mut gamma2,
                    rdm_scratch,
                )?;
            }
            let io = h_io.take().expect("the host end is home");
            let io = turn_read!(gpu.stream().download(io, &part(rdms, 0, 2 * (a2 + a4)))?)?;
            let (plus, minus) = io[..2 * (a2 + a4)].split_at(a2 + a4);
            for (i, v) in h1.iter_mut().enumerate() {
                *v = 0.5 * (plus[i] - minus[i]);
            }
            for (i, v) in eri1.iter_mut().enumerate() {
                *v = 0.5 * (plus[a2 + i] - minus[a2 + i]);
            }
            *h_io = Some(io);
            ints.adjoint(h1, eri1, sym, adjoint);
            for q in 0..m {
                for p in q + 1..m {
                    if let Some(at) = self.pairs.position(p, q) {
                        packed[at] = norms[j] * (adjoint[p + m * q] - adjoint[q + m * p]);
                    }
                }
            }
        }

        // The responses up, and onto H's products.
        let gpu = held.gpu(GPU0);
        let mut to = part_mut(added, 0, count * k);
        *h_columns = Some(turn_read!(gpu.stream().upload(&mut to, host)?)?);
        let ck = (count * k) as i32;
        gpu.gemm(
            OP_N, OP_N, ck, 1, 1, 1.0, &to, ck, &*ones, 1, 1.0, output, ck,
        )
    }
}

/// A deflated response's carved tenants: m, W and AW, and the harvest's
/// counts.
type Deflated<'a> = (
    usize,
    DeviceScratch<'a, f64>,
    DeviceScratch<'a, f64>,
    Vec<usize>,
);

/// Where a [`RelaxedHessian`]'s response deflation is
/// ([`RelaxedHessian::deflate`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Deflating {
    /// Not asked, or its tenants have none.
    Off,
    /// The next product's solve harvests.
    Armed,
    /// W and AW are built; every solve is deflated by them.
    Ready,
    /// A harvest came short; never deflated.
    Spent,
}

/// The response's one solve over a block's vectors (the module's step
/// 3): each listed `(j, r, scale)`, column j's root-r vector of `b` (at
/// `(j R + r) L`) scaled by `scale`, is the right-hand side of `P (H₀ −
/// E_r) P x = P b`, preconditioned by root r's diagonal, and every
/// vector's recurrence runs in one `pcg` ([`Solver::solve_grouped`]), so
/// a sweep's two reads and each H₀ product are the block's, not a root's.
struct Solve<'s> {
    step: &'s str,
    /// H₀, its sets and layout, and whether the penalty is added.
    sigma: (
        &'s Sigma<'s>,
        &'s DeviceStringSet<'s>,
        &'s DeviceStringSet<'s>,
        CiLayout,
        bool,
    ),
    energies: &'s [f64],
    /// The stop on each vector's true residual.
    tolerance: f64,
}

/// The tenants [`Solve::run`] takes: b, the right-hand sides and
/// solutions, the roots with their residuals off them, the
/// preconditioners, the projections and the sigma's scratch, and the
/// solver.
type SolveTenants<'t, 'a> = (
    &'t DeviceScratch<'a, f64>,
    &'t mut DeviceScratch<'a, f64>,
    &'t mut DeviceScratch<'a, f64>,
    (
        &'t DeviceScratch<'a, f64>,
        &'t DeviceScratch<'a, f64>,
        &'t DeviceScratch<'a, f64>,
    ),
    (
        &'t mut DeviceScratch<'a, f64>,
        &'t mut DeviceScratch<'a, f64>,
    ),
    &'t mut Solver<'a>,
);

impl Solve<'_> {
    /// The solve of the `vectors` listed, `(j, r, scale)` each, of CI
    /// vectors `l` long over `r` roots, into the head of `x`, vector i's
    /// at `i l`, off every root; their true residuals into `residuals`,
    /// and its solve, sweeps and sigmas onto `counts`.
    ///
    /// # Errors
    /// `pcg`'s `Divergence` or `MaxIterationsExceeded`, an enqueue's or a
    /// launch's failure.
    fn run(
        &self,
        held: &mut Held<'_>,
        vectors: &[(usize, usize, f64)],
        (l, r): (usize, usize),
        (b, rhs, x, (c, drift, precondition), (projection, sigma_scratch), solver): SolveTenants<
            '_,
            '_,
        >,
        (residuals, deflation): (&mut [f64], Option<Deflation<'_, '_>>),
        counts: &mut ResponseCounts,
    ) -> Status {
        let n = vectors.len();
        // The extents the BLAS takes, each within `RelaxedHessian::new`'s
        // contracts' i32.
        let li = l as i32;
        let gpu = held.gpu(GPU0);
        for (at, &(j, root, scale)) in vectors.iter().enumerate() {
            let from = part(b, (j * r + root) * l, l);
            gpu.geam(
                OP_N,
                OP_N,
                li,
                1,
                scale,
                &from,
                li,
                0.0,
                &from,
                li,
                &mut part_mut(rhs, at * l, l),
                li,
            )?;
        }
        let root_of = |at: usize| vectors[at].1;
        let mut solve_sigmas = 0;
        let energies = self.energies;
        let mut op = |held: &mut Held<'_>,
                      block: &[usize],
                      input: &Part<'_, f64>,
                      output: &mut PartMut<'_, f64>,
                      _: bool|
         -> Status {
            solve_sigmas += block.len();
            let shift = (&mut *projection, &mut *sigma_scratch);
            shifted(
                held.gpu(GPU0),
                self.sigma,
                (c, drift),
                shift,
                (energies, &|i| root_of(block[i])),
                (l, r, block.len()),
                input,
                output,
            )
        };
        let sweeps = solver.solve_grouped(
            held,
            self.step,
            (
                &part(rhs, 0, l * n),
                &part(precondition, 0, l * r),
                &root_of,
            ),
            &mut part_mut(x, 0, l * n),
            (self.tolerance, MAX_SWEEPS),
            (residuals, deflation),
            &mut op,
        )?;
        counts.solves += 1;
        counts.sweeps += sweeps;
        counts.most_sweeps = counts.most_sweeps.max(sweeps);
        counts.solve_sigmas += solve_sigmas;
        // The preconditioner moves x along the roots, where `P (H₀ − E_r)`
        // is null; off them it is the solution.
        off_roots(
            held.gpu(GPU0),
            (c, projection),
            (l, r, n),
            &mut part_mut(x, 0, l * n),
        )
    }
}

/// `P (H₀ − E_r) P` on the `n` CI vectors `input` (`l` each, in `layout`)
/// into `output`, P off the `r` roots `c`, E_r for input i
/// `energies[root(i)]`: the response's operator (the module's step 3),
/// over `sigma`'s H₀ on `alpha` and `beta`. The roots
/// are taken as exact, their residuals off them, `drift`, subtracted
/// along the input's part on them, so that the preconditioner's steps
/// along the roots leave the product as it is. E_r joins the sigma's
/// constant ([`Sigma::apply_shifted`]), so the product rounds at the
/// shifted operator's size, not the total energy's. With `penalized`
/// the solver's spin penalty λ (S² − S(S+1)) joins H₀ after the sigma
/// ([`penalize`]), as it joins the roots' residuals. `projection` is the
/// roots' overlaps' place.
#[allow(
    clippy::too_many_arguments,
    reason = "H₀, its tenants, E_r and the extents"
)]
fn shifted(
    gpu: &GpuResources,
    (sigma, alpha, beta, layout, penalized): (
        &Sigma<'_>,
        &DeviceStringSet<'_>,
        &DeviceStringSet<'_>,
        CiLayout,
        bool,
    ),
    (c, drift): (&DeviceScratch<'_, f64>, &DeviceScratch<'_, f64>),
    (projection, scratch): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    (energies, root): (&[f64], &dyn Fn(usize) -> usize),
    (l, r, n): (usize, usize, usize),
    input: &Part<'_, f64>,
    output: &mut PartMut<'_, f64>,
) -> Status {
    // The extents the BLAS takes, each within `RelaxedHessian::new`'s
    // contracts' i32.
    let (li, ri, ni) = (l as i32, r as i32, n as i32);
    // E_r inside the sigma's constant, a vector at a time (#4286).
    for i in 0..n {
        sigma.apply_shifted(
            gpu,
            alpha,
            beta,
            layout,
            &part(input, i * l, l),
            &mut part_mut(output, i * l, l),
            scratch,
            &[energies[root(i)]],
        )?;
    }
    // The solver's spin penalty, which the full layout over a restricted
    // space needs to stay positive off the roots (#4556).
    if penalized {
        penalize(gpu, sigma, (alpha, beta), layout, input, output)?;
    }
    // The input's part along the roots, whose image is taken as zero.
    gpu.gemm(
        OP_T, OP_N, ri, ni, li, 1.0, c, li, input, li, 0.0, projection, ri,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        li,
        ni,
        ri,
        -1.0,
        drift,
        li,
        &*projection,
        ri,
        1.0,
        output,
        li,
    )?;
    off_roots(gpu, (c, projection), (l, r, n), output)
}

/// The `n` CI vectors `v` (`l` each) off the `r` roots `c`, `v − c cᵀ v`,
/// the overlaps through `projection` (`r n`), on gpu0's stream.
fn off_roots(
    gpu: &GpuResources,
    (c, projection): (&DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    (l, r, n): (usize, usize, usize),
    v: &mut PartMut<'_, f64>,
) -> Status {
    // The extents the BLAS takes, each within `RelaxedHessian::new`'s
    // contracts' i32.
    let (li, ri, ni) = (l as i32, r as i32, n as i32);
    gpu.gemm(
        OP_T, OP_N, ri, ni, li, 1.0, c, li, &*v, li, 0.0, projection, ri,
    )?;
    gpu.gemm(
        OP_N,
        OP_N,
        li,
        ni,
        ri,
        -1.0,
        c,
        li,
        &*projection,
        ri,
        1.0,
        v,
        li,
    )
}

/// Each root's solve's preconditioner `1 / max(|diag(H₀)_i − E_r|, 1e-3)`
/// into `t`'s, root r's at `r L` (the module's step 3): diag(H₀) by
/// `sigma` over `alpha` and `beta` in the full layout, down once, taken to
/// the symmetric layout's triangle `I_α ≥ I_β` on the host when the roots
/// are in it (the two determinants of a packed element share their
/// diagonal), then up a root at a time through the reads' host end.
///
/// # Errors
/// The launch's, an enqueue's or a read's failure.
///
/// # Panics
/// If an earlier read through `t` failed, which took a host end with it.
fn precondition(
    gpu: &GpuResources,
    sigma: &Sigma<'_>,
    (alpha, beta): (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    energies: &[f64],
    t: &mut Responding<'_>,
) -> Status {
    let s = t.shape;
    let (l, full) = (s.length, s.full());
    sigma.diagonal(
        gpu,
        alpha,
        beta,
        &mut part_mut(&mut t.precondition, 0, full),
    )?;
    let d = t.h_diagonal.take().expect("the host end is home");
    let mut d = turn_read!(gpu.stream().download(d, &part(&t.precondition, 0, full))?)?;
    if matches!(s.layout, CiLayout::Symmetric) {
        // The full layout's `I_α n + I_β` to the triangle's `I_α (I_α + 1)
        // / 2 + I_β`, in place: each element is read at or after where it
        // goes, and after every place written before it.
        let m = s.strings;
        for ia in 0..m {
            for ib in 0..=ia {
                d[ia * (ia + 1) / 2 + ib] = d[ia * m + ib];
            }
        }
    }
    for (root, e) in energies.iter().enumerate() {
        let mut io = t.h_io.take().expect("the host end is home");
        for (to, v) in io[..l].iter_mut().zip(&d[..l]) {
            *to = 1.0 / (v - e).abs().max(DENOMINATOR_FLOOR);
        }
        let mut to = part_mut(&mut t.precondition, root * l, l);
        io = turn_read!(gpu.stream().upload(&mut to, io)?)?;
        t.h_io = Some(io);
    }
    t.h_diagonal = Some(d);
    Ok(())
}

/// F^I, ppaa and papa on the host, column-major as on the device, at
/// `(n_mo, n_core, n_act)` orbitals, and the two maps of the module's steps
/// 1 and 4; [`crate::root_rotation`] takes the adjoint too.
pub(crate) struct Integrals<'h> {
    pub(crate) orbitals: (usize, usize, usize),
    pub(crate) fi: &'h [f64],
    pub(crate) ppaa: &'h [f64],
    pub(crate) papa: &'h [f64],
}

impl Integrals<'_> {
    /// `(pq|uv)` over p, every orbital, at q over every orbital and u and v
    /// active: ppaa's contiguous column.
    fn pq_uv(&self, q: usize, u: usize, v: usize) -> &[f64] {
        let (m, _, a) = self.orbitals;
        &self.ppaa[m * (q + m * (u + a * v))..][..m]
    }

    /// `(pu|qv)` over p, every orbital, at q over every orbital and u and v
    /// active: papa's contiguous column.
    fn pu_qv(&self, q: usize, u: usize, v: usize) -> &[f64] {
        let (m, _, a) = self.orbitals;
        &self.papa[m * (q + m * (u + a * v))..][..m]
    }

    /// H′ along `kappa` (`n_mo²`, column-major): h_eff′ into `h1`, row-major
    /// `n_act²`, and (tu|vw)′ into `eri1`, row-major `n_act⁴`, X in
    /// `xs` (the module's step 1). Each integral's column is read once, p
    /// innermost.
    fn derivative(&self, kappa: &[f64], h1: &mut [f64], eri1: &mut [f64], xs: &mut [f64]) {
        let (m, nc, n) = self.orbitals;
        let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
        let column = |q: usize| &kappa[m * q..][..m];
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
        for v in 0..n {
            for w in 0..n {
                for u in 0..n {
                    let integrals = self.pq_uv(nc + u, v, w);
                    for t in 0..n {
                        xs[at(t, u, v, w)] = dot(column(nc + t), integrals);
                    }
                }
            }
        }
        for t in 0..n {
            for u in 0..n {
                for v in 0..n {
                    for w in 0..n {
                        eri1[at(t, u, v, w)] = xs[at(t, u, v, w)]
                            + xs[at(u, t, v, w)]
                            + xs[at(v, w, t, u)]
                            + xs[at(w, v, t, u)];
                    }
                }
                let (kt, ku) = (column(nc + t), column(nc + u));
                let mut sum = dot(kt, &self.fi[m * (nc + u)..][..m]);
                for (p, k) in ku.iter().enumerate() {
                    sum += k * self.fi[nc + t + m * p];
                }
                for i in 0..nc {
                    let (j, k, l) = (
                        self.pq_uv(i, t, u),
                        self.pu_qv(i, t, u),
                        self.pu_qv(i, u, t),
                    );
                    sum += column(i)
                        .iter()
                        .zip(j.iter().zip(k.iter().zip(l)))
                        .map(|(c, (j, (k, l)))| c * (4.0 * j - k - l))
                        .sum::<f64>();
                }
                h1[t * n + u] = sum;
            }
        }
    }

    /// The gradient in κ of `h_eff′·gamma + ½ (tu|vw)′·gamma2`, κ's
    /// elements taken apart, into `into` (`n_mo²`, column-major), the
    /// symmetrized Γ in `sym` (the module's step 4): the adjoint of
    /// [`Integrals::derivative`]. Each integral's column is read once, p
    /// innermost.
    pub(crate) fn adjoint(&self, gamma: &[f64], gamma2: &[f64], sym: &mut [f64], into: &mut [f64]) {
        let (m, nc, n) = self.orbitals;
        let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
        for t in 0..n {
            for u in 0..n {
                for v in 0..n {
                    for w in 0..n {
                        sym[at(t, u, v, w)] = 0.5
                            * (gamma2[at(t, u, v, w)]
                                + gamma2[at(u, t, v, w)]
                                + gamma2[at(v, w, t, u)]
                                + gamma2[at(v, w, u, t)]);
                    }
                }
            }
        }
        into.fill(0.0);
        for t in 0..n {
            let to = &mut into[m * (nc + t)..][..m];
            for u in 0..n {
                let (g, h) = (gamma[t * n + u], gamma[u * n + t]);
                for (p, (to, f)) in to.iter_mut().zip(&self.fi[m * (nc + u)..][..m]).enumerate() {
                    *to += g * f + h * self.fi[nc + u + m * p];
                }
            }
        }
        for v in 0..n {
            for w in 0..n {
                for u in 0..n {
                    let integrals = self.pq_uv(nc + u, v, w);
                    for t in 0..n {
                        let s = sym[at(t, u, v, w)];
                        for (to, j) in into[m * (nc + t)..][..m].iter_mut().zip(integrals) {
                            *to += s * j;
                        }
                    }
                }
            }
        }
        for t in 0..n {
            for u in 0..n {
                let g = gamma[t * n + u];
                for i in 0..nc {
                    let (j, k, l) = (
                        self.pq_uv(i, t, u),
                        self.pu_qv(i, t, u),
                        self.pu_qv(i, u, t),
                    );
                    for (to, (j, (k, l))) in into[m * i..][..m]
                        .iter_mut()
                        .zip(j.iter().zip(k.iter().zip(l)))
                    {
                        *to += g * (4.0 * j - k - l);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_macros,
    reason = "a test's host arrays, a few thousand doubles at its shapes"
)]
mod tests {
    use super::Integrals;

    /// `n` draws from `seed`, uniform in [-1, 1) (splitmix64).
    fn draws(seed: u64, n: usize) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                2.0 * (z >> 11) as f64 / (1_u64 << 53) as f64 - 1.0
            })
            .collect()
    }

    /// The maps' first loops, p outermost and the integrals read m and m²
    /// doubles apart, each product term through `f`: the identity for
    /// the map, `f64::abs` for the sum of its absolute terms.
    struct Loops<'i, 'h> {
        ints: &'i Integrals<'h>,
        f: fn(f64) -> f64,
    }

    impl Loops<'_, '_> {
        fn pq_uv(&self, p: usize, q: usize, u: usize, v: usize) -> f64 {
            let (m, _, a) = self.ints.orbitals;
            self.ints.ppaa[p + m * (q + m * (u + a * v))]
        }

        fn pu_qv(&self, p: usize, q: usize, u: usize, v: usize) -> f64 {
            let (m, _, a) = self.ints.orbitals;
            self.ints.papa[p + m * (q + m * (u + a * v))]
        }

        fn derivative(&self, kappa: &[f64], h1: &mut [f64], eri1: &mut [f64], xs: &mut [f64]) {
            let (m, nc, n) = self.ints.orbitals;
            let (f, fi) = (self.f, self.ints.fi);
            let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
            for t in 0..n {
                for u in 0..n {
                    for v in 0..n {
                        for w in 0..n {
                            xs[at(t, u, v, w)] = (0..m)
                                .map(|p| f(kappa[p + m * (nc + t)] * self.pq_uv(p, nc + u, v, w)))
                                .sum();
                        }
                    }
                }
            }
            for t in 0..n {
                for u in 0..n {
                    for v in 0..n {
                        for w in 0..n {
                            eri1[at(t, u, v, w)] = xs[at(t, u, v, w)]
                                + xs[at(u, t, v, w)]
                                + xs[at(v, w, t, u)]
                                + xs[at(w, v, t, u)];
                        }
                    }
                    let mut sum = 0.0;
                    for p in 0..m {
                        sum += f(kappa[p + m * (nc + t)] * fi[p + m * (nc + u)])
                            + f(kappa[p + m * (nc + u)] * fi[nc + t + m * p]);
                        for i in 0..nc {
                            let k = kappa[p + m * i];
                            sum += f(4.0 * k * self.pq_uv(p, i, t, u))
                                + f(-k * self.pu_qv(p, i, t, u))
                                + f(-k * self.pu_qv(p, i, u, t));
                        }
                    }
                    h1[t * n + u] = sum;
                }
            }
        }

        fn adjoint(&self, gamma: &[f64], gamma2: &[f64], sym: &mut [f64], into: &mut [f64]) {
            let (m, nc, n) = self.ints.orbitals;
            let (f, fi) = (self.f, self.ints.fi);
            let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
            for t in 0..n {
                for u in 0..n {
                    for v in 0..n {
                        for w in 0..n {
                            sym[at(t, u, v, w)] = 0.5
                                * (f(gamma2[at(t, u, v, w)])
                                    + f(gamma2[at(u, t, v, w)])
                                    + f(gamma2[at(v, w, t, u)])
                                    + f(gamma2[at(v, w, u, t)]));
                        }
                    }
                }
            }
            into.fill(0.0);
            for p in 0..m {
                for t in 0..n {
                    let mut sum = 0.0;
                    for u in 0..n {
                        sum += f(gamma[t * n + u] * fi[p + m * (nc + u)])
                            + f(gamma[u * n + t] * fi[nc + u + m * p]);
                        for v in 0..n {
                            for w in 0..n {
                                sum += f(sym[at(t, u, v, w)] * self.pq_uv(p, nc + u, v, w));
                            }
                        }
                    }
                    into[p + m * (nc + t)] += sum;
                }
                for i in 0..nc {
                    let mut sum = 0.0;
                    for t in 0..n {
                        for u in 0..n {
                            let g = gamma[t * n + u];
                            sum += f(4.0 * g * self.pq_uv(p, i, t, u))
                                + f(-g * self.pu_qv(p, i, t, u))
                                + f(-g * self.pu_qv(p, i, u, t));
                        }
                    }
                    into[p + m * i] += sum;
                }
            }
        }
    }

    /// The bar for an element of `n` terms whose absolute values sum to
    /// `s`, two summation orders apart: each within γ_(n+2) s of the exact
    /// sum (a term two roundings, its product and its coefficient's),
    /// γ_k ≈ k u, u = ε / 2.
    fn bar(n: usize, s: f64) -> f64 {
        (n + 2) as f64 * f64::EPSILON * s
    }

    /// Every `got` within [`bar`] of `want`, `abs` the sums of absolute
    /// terms, `n` the terms an element sums.
    fn within(name: &str, got: &[f64], want: &[f64], abs: &[f64], n: usize) {
        for (i, ((g, w), s)) in got.iter().zip(want).zip(abs).enumerate() {
            assert!(
                (g - w).abs() <= bar(n, *s),
                "{name}[{i}]: {g:e} against {w:e}, bar {:e}",
                bar(n, *s)
            );
        }
    }

    /// The shapes the maps are checked at, `(n_mo, n_core, n_act)`: a core
    /// and none, each with active orbitals among p.
    const SHAPES: [(usize, usize, usize); 2] = [(11, 3, 4), (7, 0, 3)];

    /// Each map in memory order against its first loops at seeded random
    /// inputs, within the rounding of two summation orders; and the
    /// adjoint identity ⟨Jᵀ(γ, Γ), κ⟩ = ⟨h_eff′, γ⟩ + ½ ⟨(tu|vw)′, Γ⟩
    /// between the new maps, to the same bound over the dot's terms too.
    #[test]
    fn maps_in_memory_order_match_the_first_loops_and_are_adjoint() {
        for (seed, &(m, nc, n)) in (1_u64..).zip(&SHAPES) {
            let (n2, n4) = (n * n, n * n * n * n);
            let fi = draws(seed, m * m);
            let ppaa = draws(seed << 8 | 1, m * m * n2);
            let papa = draws(seed << 8 | 2, m * m * n2);
            let ints = Integrals {
                orbitals: (m, nc, n),
                fi: &fi,
                ppaa: &ppaa,
                papa: &papa,
            };
            let first = Loops {
                ints: &ints,
                f: |x| x,
            };
            let magnitudes = Loops {
                ints: &ints,
                f: f64::abs,
            };
            let kappa = draws(seed << 8 | 3, m * m);
            let gamma = draws(seed << 8 | 4, n2);
            let gamma2 = draws(seed << 8 | 5, n4);

            let (mut h1, mut eri1, mut xs) = (vec![0.0; n2], vec![0.0; n4], vec![0.0; n4]);
            ints.derivative(&kappa, &mut h1, &mut eri1, &mut xs);
            let (mut h1_w, mut eri1_w, mut xs_w) = (vec![0.0; n2], vec![0.0; n4], vec![0.0; n4]);
            first.derivative(&kappa, &mut h1_w, &mut eri1_w, &mut xs_w);
            let (mut h1_s, mut eri1_s, mut xs_s) = (vec![0.0; n2], vec![0.0; n4], vec![0.0; n4]);
            magnitudes.derivative(&kappa, &mut h1_s, &mut eri1_s, &mut xs_s);
            within("X", &xs, &xs_w, &xs_s, m);
            within("(tu|vw)′", &eri1, &eri1_w, &eri1_s, 4 * m);
            within("h_eff′", &h1, &h1_w, &h1_s, m * (2 + 3 * nc));

            let (mut sym, mut into) = (vec![0.0; n4], vec![0.0; m * m]);
            ints.adjoint(&gamma, &gamma2, &mut sym, &mut into);
            let (mut sym_w, mut into_w) = (vec![0.0; n4], vec![0.0; m * m]);
            first.adjoint(&gamma, &gamma2, &mut sym_w, &mut into_w);
            let (mut sym_s, mut into_s) = (vec![0.0; n4], vec![0.0; m * m]);
            magnitudes.adjoint(&gamma, &gamma2, &mut sym_s, &mut into_s);
            let terms = (2 * n + n * n2).max(3 * n2);
            within("Γ symmetrized", &sym, &sym_w, &sym_s, 4);
            within("the adjoint", &into, &into_w, &into_s, terms);

            let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
            let dot_abs =
                |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b.abs()).sum::<f64>();
            let lhs = dot(&into, &kappa);
            let rhs = dot(&h1, &gamma) + 0.5 * dot(&eri1, &gamma2);
            let s =
                dot_abs(&into_s, &kappa) + dot_abs(&h1_s, &gamma) + 0.5 * dot_abs(&eri1_s, &gamma2);
            let n_dot = terms.max(4 * m).max(m * (2 + 3 * nc)) + m * m;
            assert!(
                (lhs - rhs).abs() <= bar(n_dot, s),
                "⟨Jᵀw, κ⟩ {lhs:e} against ⟨w, Jκ⟩ {rhs:e}, bar {:e}",
                bar(n_dot, s)
            );
        }
    }
}
