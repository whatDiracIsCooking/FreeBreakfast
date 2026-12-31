//! Applies a (state-averaged) CASSCF's orbital Hessian with the CI relaxed,
//! on gpu0.
//!
//! It is the energy side of `cpp-final:src/response/relaxed_hessian`
//! (`docs/casscf.md`, "The CI-relaxed Hessian"). With the CI re-solved at
//! every orbital point, the energy `Σ_r w_r E_r` is a function of the packed
//! rotation x alone, and its Hessian in that coordinate is the Schur
//! complement of the coupled one over (x, δ), δ_r ⊥ c_r root r's change:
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
//!    on them), preconditioned by `1 / max(|diag(H₀)_i − E_r|, 1e-3)`,
//!    a singlet's solve kept in the singlets ([`fb_ci::singlets`]) at roots in them, its
//!    diag(H₀) the mean over each spatial configuration, x projected off
//!    the roots after, where the preconditioner moves it and the operator
//!    is null; deflated for a Z-vector's products from its first on, and for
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

use contracts::debug_requires;
use fb_ci::sigma::{Layout as CiLayout, Sigma, pack, unpack};
use fb_ci::singlets::{DeviceSinglets, SingletSpans};
use fb_ci::solver::penalize;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
#[cfg(doc)]
use fb_recipes::LinearOperator;
use fb_recipes::pcg::{Pcg, Solver};

use self::solve::{Extents, Moved, Operator, moved, off_roots, precondition};
use self::tenants::work_len;
use crate::hessian::Hessian;
use crate::orbital_pairs::Pairs;
#[cfg(doc)]
use crate::zvector::rotating_pairs;
use crate::{OP_N, OP_T, as_i32};

mod coupled;
mod integrals;
mod product;
mod respond;
mod solve;
mod tenants;

pub(crate) use self::integrals::Integrals;

/// The GPU the response runs on: the privileged one.
const GPU0: usize = 0;

/// The CI response's stop, relative to its right-hand side off the roots,
/// unless the caller asks for another.
const TOLERANCE: f64 = 1e-8;
/// Its stop at rounding, relative to the whole right-hand side.
const ROUNDOFF: f64 = 1e-12;
/// The most a put-back may move a root, a unit vector, for the solves to
/// be kept in the singlets: a tenth of the tightest relative stop,
/// [`ROUNDOFF`]. A solve's residual stops falling at a few times what it
/// moves a root by.
const ROOTS_MOVED: f64 = 0.1 * ROUNDOFF;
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
    /// Whether the pairs leave RAS1's out ([`Pairs::holding_ras1`]).
    holds_ras1: bool,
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
    /// sum over the spaces `[s, t)` of `(t − s)(n_mo − t)`, less a held
    /// RAS1's: its own term and its rows of the core's.
    fn count(&self) -> usize {
        let held = if self.holds_ras1 { self.active[0] } else { 0 };
        let (mut start, mut count) = (self.n_core + held, 0);
        count += self.n_core * self.n_mo.saturating_sub(start);
        for (k, size) in self.active.iter().enumerate() {
            if k == 0 && self.holds_ras1 {
                continue;
            }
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
    /// The singlets the solves are kept in: the symmetric layout's, where
    /// the set has them.
    singlets: Option<SingletSpans>,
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
    /// [`Response`]'s.
    singlets: Option<DeviceSinglets<'a>>,
    /// Whether the roots at the point are singlets, to [`ROOTS_MOVED`]:
    /// only then are its solves kept in them.
    singlet_roots: bool,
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

/// Counts what the products of a [`RelaxedHessian`] and the solves of its CI
/// rows ([`RelaxedHessian::respond`]) have cost its CI response since it was
/// built ([`RelaxedHessian::counts`]).
///
/// That is the work of the module's steps 2 and 3, which H's J/K calls are
/// not part of. Each column takes one product's H′; each product one solve
/// over its columns' vectors of the roots of weight, those whose right-hand
/// side is not already within its stop, unless none is, and each `respond`
/// one over its own.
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
    pub weights: &'a [f64],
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
        let mut pairs = Pairs::with_subspaces(s.n_mo, s.n_core, &s.active)?;
        if s.holds_ras1 {
            pairs = pairs.holding_ras1();
        }
        let gpu = held.gpu(GPU0);
        let operator = Operator {
            sigma,
            alpha,
            beta,
            layout: s.layout,
            penalized: s.penalized,
            energies,
        };
        settle(gpu, &operator, &roots, t)?;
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
    pub fn ci_diagonal(&self, gpu: &GpuResources, into: &mut impl DeviceSliceMut<f64>) -> Status {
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
        let (li, ri) = (as_i32(l)?, as_i32(r)?);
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
}

/// What `op`'s solves rest on: the roots `roots`, in the full layout, into `t` in its own, the vector
/// of ones and a singlet's tables up, whether the roots are singlets, each root's solve's preconditioner,
/// and the roots' residuals off them, one sigma (the module's step 3).
///
/// # Errors
/// An enqueue's, a launch's or a read's failure.
///
/// # Panics
/// If an earlier read through `t` failed, which took a host end with it.
fn settle(
    gpu: &GpuResources,
    op: &Operator<'_>,
    roots: &Part<'_, f64>,
    t: &mut Responding<'_>,
) -> Status {
    let s = t.shape;
    let Operator {
        sigma,
        alpha,
        beta,
        energies,
        ..
    } = *op;
    match s.layout {
        CiLayout::Symmetric => pack(gpu, s.strings, s.roots, roots, &mut t.c)?,
        CiLayout::Full => gpu.stream().copy_device(&mut t.c, roots)?,
    }
    let mut io = t.h_io.take().expect("the host end is home");
    io[..s.length].fill(1.0);
    io = turn_read!(gpu.stream().upload(&mut t.ones, io)?)?;
    t.h_io = Some(io);
    if let Some(singlets) = &mut t.singlets {
        singlets.upload(gpu)?;
    }
    t.singlet_roots = match &t.singlets {
        Some(singlets) => {
            let (l, r) = (s.length, s.roots);
            let mut at = Moved {
                x: &mut t.x,
                squares: &mut t.projection,
                h_io: &mut t.h_io,
            };
            let most = moved(gpu, singlets, &part(&t.c, 0, l * r), l, &mut at)?;
            if most > ROOTS_MOVED {
                log::debug!(
                    "the CI-relaxed Hessian's response: a root {most:.1e} outside the singlets: \
                     nothing put back"
                );
            }
            most <= ROOTS_MOVED
        }
        None => false,
    };
    precondition(gpu, sigma, alpha, beta, energies, t)?;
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
    let extents = Extents {
        length: s.length,
        roots: s.roots,
        vectors: s.roots,
    };
    off_roots(
        gpu,
        &t.c,
        &mut t.projection,
        extents,
        &mut part_mut(&mut t.drift, 0, s.length * s.roots),
    )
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
