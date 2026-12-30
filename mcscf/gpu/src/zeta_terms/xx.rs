//! Computes ζ's xx share Λᵀ (∂²T/∂λ∂λ) Λ over a caller's k columns, its
//! three blocks and their sum, on gpu0.
//!
//! It is the port of `cpp-final:src/hessian/df_qd_zeta.cpp`'s `lxx` (its
//! README, "The zeta term", 2; `docs/nevpt2_hessian.md`, "The Z terms"). The
//! columns are in the operator's layout at
//! [`Rotations::Every`](crate::third_derivative::Rotations::Every): column u
//! is κ_u over the packed pairs, d_r over each root's determinants, and Θ_sr
//! for every r < s. With K_u the root set's generator (Eq. qd-K),
//!
//! ```text
//! X_u = K_u C = D_u + C A_u     D_u the d_r off every root, (A_u)_sr = Θ_sr = −(A_u)_rs
//! P_u = K_u H C = D_u (Cᵀ H C) − C (D_uᵀ H C) + C A_u (Cᵀ H C)
//! ```
//!
//! each `dim × n_roots`, the three blocks of T_uv and their sum, each `k ×
//! k` on the host at `u + k v`, as the z terms' Λᵀ Y:
//!
//! | Block | T_uv | From |
//! |---|---|---|
//! | orbital | κ_uᵀ (H(γ^ζ, Γ^ζ) − H(0)) κ_v | [`fock::build`] and [`Hessian::new`](hessian::Hessian::new) at ζ's folded RDMs, then at zero ones, each [`Hessian`](hessian::Hessian)'s product over the κ, two gemms, subtracted on the host |
//! | CI | ⟨X_u, H X_v 𝒵⟩ − ½ ⟨X_v, P_u 𝒵⟩ − ½ ⟨X_u, P_v 𝒵⟩ | the sigmas H C and H X, two Gram matrices Xᵀ (H X) and Xᵀ P, summed over 𝒵 on the host |
//! | orbital–CI | g(R_u) · κ_v + g(R_v) · κ_u | R_u = Σ_q T(X_u,q, (C 𝒵)_q) by `fb_ci::rdm::trans_rdm12` a root, summed on the host; [`fock::build`] there and [`nac::transition_gradient`](crate::nac::transition_gradient), g(R_u) − g(0), a column; one gemm, summed both ways round on the host |
//!
//! **The orbital block.** [`Hessian`](hessian::Hessian) is the exact second derivative of
//! the energy along C e^κ at fixed RDMs, off stationarity too: its
//! −½ (F + Fᵀ) κ term carries the exponential's ½ κ² against the
//! gradient, so nothing is added for T not being stationary. It is affine
//! in the RDMs at a fixed core, so the operator at zero RDMs, less, leaves
//! the core out, which [`fock::build`] has no weight to drop. (γ^ζ, Γ^ζ)
//! are the folded transition RDMs Σ_{r<s} ζ_sr T^(sr), the caller's:
//! [`gradient::Tenants::pair_rdms`](crate::gradient::Tenants::pair_rdms)
//! at ½ 𝒵, or [`Tenants::polarized`](super::Tenants::polarized)'s γ^ζ and
//! Γ^ζ uploaded.
//!
//! **The orbital–CI block.** R_u is the first-order change of the folded
//! RDMs ½ Σ_pq 𝒵_pq T(c_p, c_q) along column u, T the symmetrized
//! transition RDMs, 𝒵 symmetric: Σ_q T((X_u)_q, (C 𝒵)_q). The orbital
//! gradient is affine in the RDMs at a fixed core, so its change along u
//! is g(R_u) − g(0), the transition orbital gradient, and the block is
//! that against κ, both ways round.
//!
//! **The CI block** is the second derivative of ½ Σ 𝒵_pq ⟨e^K c_q|H|e^K
//! c_p⟩ with the curvature ½ {K_u, K_v} included (Eq. qd-curv): (K_u K_v
//! c_q) · H c_p = −(X_v)_q · (K_u H C)_p, so it takes the sigmas H X, one a
//! root of every column, and P. The sigma is the active Hamiltonian
//! without its core energy, which multiplies ⟨c_s|c_r⟩ and drops from
//! every share.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` and carved once a body
//! ([`Spans::carve`]): on gpu0 κ, the two products, X, H X and P (`dim
//! n_roots k` each), H C (then C 𝒵), Cᵀ H C (then 𝒵), the overlaps, A and
//! B = A (Cᵀ H C) − Dᵀ H C, the Gram matrices (then the orbital and
//! orbital–CI blocks), the Fock matrices and [`fock::scratch_len`], the
//! operator's store ([`hessian::store_len`]), used by the two operators
//! one after another, the zero RDMs, one transition RDM and R_u, the
//! RDM's scratch ([`rdm::scratch_len`]), the gradients g(R_u) (`pairs ×
//! k`) and the sigma's scratch; pinned the reads' end, the sigma's
//! integrals, the Θ, Cᵀ H C, the overlaps, the two Gram matrices and R_u's
//! sum. The parts run one after another: the CI block, the orbital–CI
//! block, then the orbital block. [`least`] and [`fits`] are the ERI
//! buffer's question for the manager calls the operators make.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager, PassSize};

use crate::orbital_pairs::Pairs;
use crate::{as_i32, fock, hessian};

mod stages;

/// The GPU the share runs on past the manager's passes.
const GPU0: usize = 0;
/// The ring a J/K call is sized at for [`least`]: the deeper of the two a
/// manager takes, so the least holds either.
const RING: usize = 2;

/// Returns the `(device, pinned)` bytes of the ERI buffer that the manager
/// calls of [`Tenants::blocks`] need at the least, at `(n_core, n_act)`
/// orbitals.
///
/// It is the larger of [`Hessian`](hessian::Hessian)'s product, a pass of two shared densities
/// at `n_occ = n_core + n_act` ([`EriManager::jk_least`]), and
/// [`fock::build`]'s core pass of one density at `n_core`, each at a ring of
/// two.
///
/// ```
/// use fb_integrals::df_eri::{EriDims, EriManager, PassSize};
/// use fb_mcscf::zeta_terms::xx::least;
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// let product = EriManager::jk_least(&dims, (Some(5), 1), PassSize::new(2, 2));
/// assert!(least(&dims, (1, 4)).0 >= product.0);
/// ```
#[must_use]
pub fn least(dims: &EriDims, (n_core, n_act): (usize, usize)) -> (usize, usize) {
    let product = EriManager::jk_least(dims, (Some(n_core + n_act), 1), PassSize::new(2, RING));
    let core = EriManager::jk_least(dims, (Some(n_core), 1), PassSize::new(1, RING));
    (product.0.max(core.0), product.1.max(core.1))
}

/// Refuse a plan [`Tenants::blocks`] cannot run: a set `[eri]
/// mem_per_gpu` under [`least`]'s calls, the step's `mem_budget` question
/// before any device work.
///
/// # Errors
/// `Unsupported` naming `[eri] mem_per_gpu`.
pub fn fits(dims: &EriDims, orbitals: (usize, usize), mem_per_gpu: Option<u64>) -> Status {
    let need = least(dims, orbitals).0;
    match mem_per_gpu {
        Some(limit) if limit < need as u64 => Err(Error::unsupported(format!(
            "[eri] mem_per_gpu = {limit}: ζ's xx share's orbital Hessian takes {need} bytes \
             of the ERI buffer; raise it"
        ))),
        _ => Ok(()),
    }
}

/// What a layout is for: `(n_ao, n_mo, n_core, n_act)`, the packed pairs,
/// a CI vector's length in the full layout, the roots and the columns.
#[derive(Clone, Copy)]
struct Shape {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    count: usize,
    dim: usize,
    roots: usize,
    k: usize,
}

impl Shape {
    /// A column's doubles: the packed pairs, `dim n_roots` CI rows and a
    /// Θ a pair.
    fn size(self) -> usize {
        self.count + self.dim * self.roots + self.roots * (self.roots - 1) / 2
    }
}

/// The share's tenants of the caller's step scratch on gpu0: the one
/// layout `mem_budget` declares and the body carves.
pub struct Spans {
    shape: Shape,
    kappa: Span<f64>,
    products: [Span<f64>; 2],
    xs: Span<f64>,
    hx: Span<f64>,
    ps: Span<f64>,
    hc: Span<f64>,
    m_roots: Span<f64>,
    overlaps: Span<f64>,
    ab: Span<f64>,
    gram: Span<f64>,
    matrices: [Span<f64>; 4],
    fock_scratch: Span<f64>,
    store: Span<f64>,
    zero: Span<f64>,
    transition: Span<f64>,
    rdm_scratch: Span<f64>,
    gradients: Span<f64>,
    sigma_scratch: Span<f64>,
    h_io: Span<f64>,
    h_ham: Span<f64>,
    h_theta: Span<f64>,
    h_m: Span<f64>,
    h_overlaps: Span<f64>,
    h_grams: Span<f64>,
    h_transition: Span<f64>,
}

/// [`Spans`]' tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    kappa: DeviceScratch<'a, f64>,
    products: [DeviceScratch<'a, f64>; 2],
    xs: DeviceScratch<'a, f64>,
    hx: DeviceScratch<'a, f64>,
    ps: DeviceScratch<'a, f64>,
    hc: DeviceScratch<'a, f64>,
    m_roots: DeviceScratch<'a, f64>,
    overlaps: DeviceScratch<'a, f64>,
    ab: DeviceScratch<'a, f64>,
    gram: DeviceScratch<'a, f64>,
    matrices: [DeviceScratch<'a, f64>; 4],
    fock_scratch: DeviceScratch<'a, f64>,
    store: DeviceScratch<'a, f64>,
    zero: DeviceScratch<'a, f64>,
    transition: DeviceScratch<'a, f64>,
    rdm_scratch: DeviceScratch<'a, f64>,
    gradients: DeviceScratch<'a, f64>,
    sigma_scratch: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    h_ham: PinnedScratch<'a, f64>,
    h_theta: PinnedScratch<'a, f64>,
    h_m: PinnedScratch<'a, f64>,
    h_overlaps: PinnedScratch<'a, f64>,
    h_grams: PinnedScratch<'a, f64>,
    h_transition: PinnedScratch<'a, f64>,
}

/// Where [`Tenants::blocks`] leaves the share's three blocks and their
/// sum on the host, each `k × k`, `(u, v)` at `u + k v`, hartree.
pub struct Blocks<'a> {
    /// κ_uᵀ (H(γ^ζ, Γ^ζ) − H(0)) κ_v.
    pub orbital: &'a mut [f64],
    /// ⟨X_u, H X_v 𝒵⟩ − ½ ⟨X_v, P_u 𝒵⟩ − ½ ⟨X_u, P_v 𝒵⟩.
    pub ci: &'a mut [f64],
    /// g(R_u) · κ_v + g(R_v) · κ_u.
    pub orbital_ci: &'a mut [f64],
    /// The share Λᵀ (∂²T/∂λ∂λ) Λ, the three blocks summed.
    pub total: &'a mut [f64],
}

/// What [`Tenants::blocks`]' stages read of its caller, as it names them.
#[derive(Clone, Copy)]
struct Operands<'a> {
    manager: &'a EriManager,
    dims: &'a EriDims,
    basis: &'a BasisSet,
    /// The CI's two string sets, as the sigma and the RDMs take them.
    sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    h: Part<'a, f64>,
    c: Part<'a, f64>,
    roots: Part<'a, f64>,
    /// `(e_core, integrals)` at C.
    active: (f64, &'a ActiveSpaceInto<'a>),
    zeta: &'a [f64],
    /// (γ^ζ, Γ^ζ).
    folded: (Part<'a, f64>, Part<'a, f64>),
    columns: &'a Part<'a, f64>,
}

/// The extents the BLAS takes: a CI vector's length, the roots, the roots
/// times the columns, the columns and the packed pairs.
#[derive(Clone, Copy)]
struct Blas {
    di: i32,
    ri: i32,
    nki: i32,
    ki: i32,
    ci: i32,
}

impl Spans {
    /// The layout at `(n_mo, n_core, n_act)` orbitals of the manager of
    /// `dims`, for `n_roots` roots of `sigma`'s strings in the full layout
    /// and `k` columns, the next tenants of `device` and `pinned` (the
    /// module's "Its scratch").
    ///
    /// # Errors
    /// [`Pairs::new`]'s, for spaces past `n_mo` or pairs past a 32-bit
    /// index.
    #[debug_requires(le!(2, n_roots) && le!(1, k), "two roots and a column")]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        sigma: &SigmaSpans,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (n_roots, k): (usize, usize),
    ) -> Result<Self> {
        let count = Pairs::new(n_mo, n_core, n_act)?.count();
        let (n, m, a) = (dims.n_ao, n_mo, n_act);
        let dim = sigma.dim(CiLayout::Full);
        let (lr, nk, a2, a4) = (dim * n_roots, n_roots * k, a * a, a.pow(4));
        let theta = n_roots * (n_roots - 1) / 2;
        let io = [
            sigma.staging_len(),
            a4,
            hessian::host_len(m, n_core, a),
            2 * n_roots * nk,
            n_roots * n_roots,
            nk * nk,
            a2 + a4,
            theta,
            2,
        ];
        Ok(Self {
            shape: Shape {
                n,
                m,
                nc: n_core,
                a,
                count,
                dim,
                roots: n_roots,
                k,
            },
            kappa: device.span(count * k),
            products: [count * k, count * k].map(|len| device.span(len)),
            xs: device.span(lr * k),
            hx: device.span(lr * k),
            ps: device.span(lr * k),
            hc: device.span(lr),
            m_roots: device.span(n_roots * n_roots),
            overlaps: device.span(n_roots * nk),
            ab: device.span(2 * n_roots * nk),
            gram: device.span(nk * nk),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            fock_scratch: device.span(fock::scratch_len(n, m, a)),
            store: device.span(hessian::store_len(n, m, n_core, a)),
            zero: device.span(a2 + a4),
            transition: device.span(a2 + a4),
            rdm_scratch: device.span(rdm::scratch_len(a, dim)),
            gradients: device.span(count * k),
            sigma_scratch: device.span(sigma.scratch_len(CiLayout::Full)),
            h_io: pinned.span(io.into_iter().max().unwrap_or(2)),
            h_ham: pinned.span(a2 + a4),
            h_theta: pinned.span(theta * k),
            h_m: pinned.span(n_roots * n_roots),
            h_overlaps: pinned.span(n_roots * nk),
            h_grams: pinned.span(2 * nk * nk),
            h_transition: pinned.span(a2 + a4),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let device = |span| scratch.device(GPU0, span);
        let pinned = |span| scratch.pinned(GPU0, span);
        Tenants {
            shape: self.shape,
            kappa: device(self.kappa),
            products: self.products.map(device),
            xs: device(self.xs),
            hx: device(self.hx),
            ps: device(self.ps),
            hc: device(self.hc),
            m_roots: device(self.m_roots),
            overlaps: device(self.overlaps),
            ab: device(self.ab),
            gram: device(self.gram),
            matrices: self.matrices.map(device),
            fock_scratch: device(self.fock_scratch),
            store: device(self.store),
            zero: device(self.zero),
            transition: device(self.transition),
            rdm_scratch: device(self.rdm_scratch),
            gradients: device(self.gradients),
            sigma_scratch: device(self.sigma_scratch),
            h_io: Some(pinned(self.h_io)),
            h_ham: pinned(self.h_ham),
            h_theta: pinned(self.h_theta),
            h_m: pinned(self.h_m),
            h_overlaps: pinned(self.h_overlaps),
            h_grams: pinned(self.h_grams),
            h_transition: pinned(self.h_transition),
        }
    }
}

impl Tenants<'_> {
    /// The share's three blocks and their sum (the module's table) into `into`
    /// over the [`Spans`]' k `columns`, each a column of the operator's
    /// layout at `Every` on gpu0, side by side, their d_r taken off every
    /// root first. `(h, c, roots)` are the AO core Hamiltonian, the
    /// orbitals and the roots on gpu0, `active` the `(e_core, integrals)`
    /// [`EriManager::active_space`] gave at C, `zeta` a value a pair r < s
    /// (the parent module's "ζ's layout") and `folded` ζ's folded
    /// transition RDMs (γ^ζ, Γ^ζ) on gpu0. `sigma` and `sets` are the CI's
    /// for the roots' strings; the sigma's integrals are set here, the
    /// active Hamiltonian at C without its core energy, and left so.
    ///
    /// Hands back the largest |element| of the four products the orbital
    /// and orbital–CI blocks subtract before they do, κ_uᵀ H(γ^ζ, Γ^ζ)
    /// κ_v, κ_uᵀ H(0) κ_v, κ_uᵀ g(R_v) and κ_uᵀ g(0): the scale of the
    /// blocks' round-off, which a block that cancels is far under.
    ///
    /// # Errors
    /// The parts' ([`Pairs::new`]'s for the operator), an enqueue's, a
    /// pass's and a read's.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(c.len(), self.shape.n * self.shape.m)
            && eq!(h.len(), self.shape.n * self.shape.n),
        "the spans were laid out for this manager, C n_ao × n_mo and h n_ao × n_ao"
    )]
    #[debug_requires(
        eq!(roots.len(), self.shape.dim * self.shape.roots)
            && eq!(zeta.len(), self.shape.roots * (self.shape.roots - 1) / 2)
            && eq!(columns.len(), self.shape.k * self.shape.size()),
        "a root a vector, ζ a value a pair and the spans' k columns"
    )]
    #[debug_requires(
        eq!(folded.0.len(), self.shape.a * self.shape.a)
            && eq!(folded.1.len(), self.shape.a.pow(4)),
        "γ^ζ is n_act² and Γ^ζ n_act⁴"
    )]
    #[debug_requires(
        eq!(into.orbital.len(), self.shape.k * self.shape.k)
            && eq!(into.ci.len(), self.shape.k * self.shape.k)
            && eq!(into.orbital_ci.len(), self.shape.k * self.shape.k)
            && eq!(into.total.len(), self.shape.k * self.shape.k),
        "each block and the sum are k × k"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the CI, the point, the active space, ζ and its RDMs, the columns and where the blocks go"
    )]
    #[track_caller]
    pub fn blocks(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet<'_>, &DeviceStringSet<'_>)),
        (h, c, roots): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        active: (f64, &ActiveSpaceInto<'_>),
        (zeta, folded): (&[f64], (Part<'_, f64>, Part<'_, f64>)),
        columns: &Part<'_, f64>,
        into: &mut Blocks<'_>,
    ) -> Result<f64> {
        let Shape {
            count,
            dim,
            roots: nr,
            k,
            ..
        } = self.shape;
        // The extents the BLAS takes, each within a 32-bit index: the
        // sigma's and the operator's own contracts hold dim and n_mo.
        let ex = Blas {
            di: as_i32(dim)?,
            ri: as_i32(nr)?,
            nki: as_i32(nr * k)?,
            ki: as_i32(k)?,
            ci: as_i32(count)?,
        };
        let from = Operands {
            manager,
            dims,
            basis,
            sets,
            h,
            c,
            roots,
            active,
            zeta,
            folded,
            columns,
        };
        let io = self.projected(&from, held, sigma, ex)?;
        let io = self.columns_apart(&from, held, ex, io)?;
        let io = self.rotated(&from, held, ex, io)?;
        self.h_io = Some(self.grams(&from, held, sigma, ex, io)?);
        self.ci_block(zeta, into);
        self.folded_roots(&from, held, ex)?;
        self.transition_gradients(&from, held)?;
        self.orbital_products(&from, held)?;
        let scale = self.contracted(held, ex, into)?;
        for (at, total) in into.total.iter_mut().enumerate() {
            *total = into.orbital[at] + into.ci[at] + into.orbital_ci[at];
        }
        Ok(scale)
    }
}
