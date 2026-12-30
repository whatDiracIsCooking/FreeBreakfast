//! Computes the DF second derivative at an MO adjoint, over the SCF's
//! `EriManager` and no kernel of its own.
//!
//! It is the port of `cpp-final:src/hessian/df_adjoint_xy.cpp` (its README's
//! "The DF second derivative at an MO adjoint"). For a fixed symmetric MO
//! adjoint (h̄, Λ), the shapes of [`MoAdjoint`], it is the skeleton of
//! `docs/nevpt2_hessian.md` ("The skeleton and its gauge"),
//!
//! ```text
//! Φ_xy = Σ_pq h̄_pq h^xy_pq + Σ_Q,pq Λ_Q,pq B^xy_Q,pq
//! ```
//!
//! h^xy and B^xy the second derivatives of h_MO and B_MO along the one
//! parametrization: the orbitals on the Löwdin connection C(R) = C (Cᵀ S(R)
//! C)^−½ to second order, τ^x = −½ S^x and τ^xy = −½ S^xy + ⅜ {S^x, S^y}
//! in the MO basis, and B's fitted index in the symmetric-square-root gauge
//! B(R) = (L⁻¹ M(R) L⁻ᵀ)^−½ L⁻¹ (P|pq)(R), μ^x = −½ m^x and
//! μ^xy = −½ m^xy + ⅜ {m^x, m^y}, m^x = L⁻¹ M^x L⁻ᵀ, M = L Lᵀ the metric at the reference.
//! The gauge's first order is [`EriManager::transform_derivative`]'s half
//! gauge, so B^x here is its W^x and the two halves of a Hessian, the
//! product's W^x and this B^xy, are derivatives of one curve.
//!
//! **The pieces.** With X = 2 h_MO h̄ + 2 Σ_Q B_Q Λ_Q ([`MoAdjoint::x`]),
//! G_QP = Σ_pq Λ_Q,pq B_P,pq, and the first derivatives at fixed orbitals
//! h1^y = Cᵀ h^y C, W^y (holding μ^y B) and τ^y of a coordinate, the
//! connection's own not folded in, and `sym(A) = ½ (A + Aᵀ)`:
//!
//! | Term | How | Where |
//! |---|---|---|
//! | ⟨C h̄ Cᵀ, h^xy⟩ | the host's kinetic and potential Hessians at D^AO | [`Skeleton::density`] |
//! | ⟨Λ, t^xy⟩ | [`EriManager::hessian`]'s explicit pass at Γ = L⁻ᵀ C Λ Cᵀ: the store `L⁻ᵀ Λ` over (C, C) at scale ½ | [`Skeleton::phi`] |
//! | −½ ⟨sym G, m^xy⟩ | the host's metric Hessian at −½ L⁻ᵀ sym(G) L⁻¹ | [`Skeleton::w`] |
//! | −½ ⟨sym X, S^xy⟩ | the host's overlap Hessian at −½ C sym(X) Cᵀ | [`Skeleton::weight`] |
//! | ⅜ ⟨sym X, {S^x, S^y}⟩ | 3 ⟨sym(X) τ^x, τ^y⟩, a Gram matrix | [`Skeleton::phi`] |
//! | ⅜ ⟨sym G, {m^x, m^y}⟩ | ⟨sym(G) μ^x, μ^y⟩, a Gram matrix, and the rest in the next row, W^y holding μ^y B | [`Skeleton::phi`] |
//! | ⟨Λ, μ^x W^y⟩ + (x ↔ y) | ⟨μ^x, H^y⟩, H^y = Λ W^yᵀ over the pairs | [`Skeleton::phi`] |
//! | ⟨Λ, τ^x W^y + W^y τ^x⟩ + ⟨h̄, τ^x h1^y + h1^y τ^x⟩ + (x ↔ y) | 2 ⟨τ^x, N^y⟩, N^y = Σ_Q Λ_Q W^y_Q + h̄ h1^y | [`Skeleton::phi`] |
//! | ⟨Λ, τ^x B τ^y + τ^y B τ^x⟩ + ⟨h̄, τ^x h_MO τ^y + τ^y h_MO τ^x⟩ | 2 ⟨τ^x, V^y⟩, V^y = Σ_Q Λ_Q τ^y B_Q + h̄ τ^y h_MO | [`Skeleton::phi`] |
//!
//! The C++ took the first derivatives with the connection folded in
//! (h1^y + τ^y h_MO + h_MO τ^y, and W^y + τ^y B + B τ^y), and so wrote
//! ⅛ for ⅜, −2 ⟨τ^x, V^y⟩ for 2, and H^y less 2 Λ (B τ^y)ᵀ: the same sum,
//! grouped about the folded derivatives.
//!
//! So Φ is [`Skeleton::phi`] plus the host's four second-derivative
//! integrals at the three AO forms: `kinetic_hessian` and
//! `potential_en_hessian` at [`Skeleton::density`], `overlap_hessian` at
//! [`Skeleton::weight`] and `metric_hessian` at [`Skeleton::w`]
//! (`fb_integrals_host`'s), each added as it comes. Each Hessian is
//! `3 n_atom × 3 n_atom`, element `(x, y)` at `x · 3 n_atom + y`,
//! `x = 3 A + k`, hartree/bohr², symmetric to rounding.
//!
//! **The products by atom blocks.** μ^x is dense in both indices however
//! local M^x is, so the triangular solves go on the other side:
//! `⟨μ^x, H⟩ = ⟨M^x, Z⟩ = ⟨Ŝ_x, Z + Zᵀ⟩` with `Z = −½ L⁻ᵀ H L⁻¹` and
//! `M^x = Ŝ_x + Ŝ_xᵀ`, Ŝ_x M¹'s slab k at the rows of atom A's functions:
//! two solves, a geam and one gemv an atom (its three k at once) give the
//! column of every x. H^y's column is taken as each run's W^y arrives
//! from [`EriManager::transform_derivative`], and for ⟨sym(G) μ^x, μ^y⟩ μ^x
//! is formed one coordinate at a time; nothing per coordinate is
//! `n_aux²`. V^y is one strided-batched gemm and one gemm a coordinate,
//! after the walk; each τ Gram matrix is one gemm over the stacks.
//!
//! **What it holds**, on gpu0: B over every MO pair, Λ and one more
//! `n_aux n_mo²`, a run's W^x, the τ^x stack and one more `3 n_atom n_mo²`
//! stack, M¹ transposed, the metric's factor, G and two `n_aux²`
//! scratches, four `n_mo²` matrices, an `n_ao n_mo` product, three `n_ao²`
//! and the five Gram matrices; pinned, one end for every copy.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, LEFT, LOWER, NON_UNIT, Part, PartMut, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{Columns, EriDims, EriManager, Past, ResidentScratch};
use fb_recipes::Parity;

use crate::gradient::MoAdjoint;
use crate::hessian_explicit::atom_functions;
use crate::{OP_N, OP_T, RIGHT, as_i32, home};

mod stages;

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;
/// The Gram matrices: ⟨τ^x, N^y⟩, ⟨μ^x, H^y⟩, ⟨τ^x, V^y⟩, ⟨sym(X) τ^x,
/// τ^y⟩ and ⟨sym(G) μ^x, μ^y⟩, in that order.
const GRAMS: usize = 5;

/// Returns the `(device, pinned)` bytes of the ERI buffer that the manager
/// calls of [`Tenants::build`] need at the least, at `n_mo` orbitals over
/// `n_gpus` GPUs.
///
/// It is the largest of [`EriManager::transform`]'s of C by C, the walk's
/// [`EriManager::transform_derivative`] over `(n_mo, n_mo)` and the explicit
/// pass's over a store of `n_mo × n_mo` and no Coulomb pair
/// ([`EriManager::three_center_least`]; none for a basis past the derivative
/// kernels). What the `eri` step makes the buffer at for a plan that calls
/// it.
///
/// ```
/// use fb_integrals::df_eri::{EriDims, EriManager};
/// use fb_mcscf::adjoint_xy::least;
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// let walk = EriManager::transform_derivative_least(&dims, &aux, (14, 14));
/// assert!(least(&dims, &aux, 14, 1).0 >= walk.0);
/// ```
#[must_use]
pub fn least(dims: &EriDims, aux: &BasisSet, n_mo: usize, n_gpus: usize) -> (usize, usize) {
    let pass = if EriManager::derivatives_reach(dims).is_ok() {
        EriManager::three_center_least(dims, aux, Columns::new(n_mo, n_mo), 0, n_gpus)
    } else {
        (0, 0)
    };
    [
        EriManager::transform_least(dims, (n_mo, n_mo)),
        EriManager::transform_derivative_least(dims, aux, (n_mo, n_mo)),
        pass,
    ]
    .into_iter()
    .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// Refuse a plan [`Tenants::build`] cannot run: a basis past the derivative
/// kernels, or a set `[eri] mem_per_gpu` under any of [`least`]'s calls,
/// the step's `mem_budget` question before any device work.
///
/// # Errors
/// `Unsupported`: [`EriManager::derivatives_reach`]'s, and
/// [`EriManager::transform_fits`]', [`EriManager::transform_derivative_fits`]'
/// and [`EriManager::three_center_fits`]', each naming `[eri] mem_per_gpu`.
pub fn fits(
    dims: &EriDims,
    aux: &BasisSet,
    n_mo: usize,
    n_gpus: usize,
    mem_per_gpu: Option<u64>,
) -> Status {
    EriManager::derivatives_reach(dims)?;
    EriManager::transform_fits(dims, (n_mo, n_mo), mem_per_gpu)?;
    EriManager::transform_derivative_fits(dims, aux, (n_mo, n_mo), mem_per_gpu)?;
    EriManager::three_center_fits(dims, aux, Columns::new(n_mo, n_mo), 0, n_gpus, mem_per_gpu)
}

/// The dimensions a layout is for: `n_ao`, `n_mo`, `n_aux`, the atoms and
/// a run's atoms at most.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    q: usize,
    atoms: usize,
    most: usize,
}

/// Holds the layout of the tenants [`Tenants::build`] lays in the caller's
/// step scratch.
///
/// On every GPU first the explicit pass's resident scratch
/// ([`EriManager::hessian_scratch`] at no Coulomb pair); on gpu0 then the
/// walk's records ([`EriManager::transform_derivative_scratch`]) and past
/// them its own (the module's "What it holds").
pub struct Spans {
    shape: Shape,
    /// The `(device, pinned)` bytes before the records.
    records_past: Past,
    gpu0: (usize, usize),
    others: (usize, usize),
    b: Span<f64>,
    lambda: Span<f64>,
    y: Span<f64>,
    slab: Span<f64>,
    tau: Span<f64>,
    stack: Span<f64>,
    m1t: Span<f64>,
    factor: Span<f64>,
    tile: Span<f64>,
    flag: Span<i32>,
    g: Span<f64>,
    sq_a: Span<f64>,
    sq_b: Span<f64>,
    h_mo: Span<f64>,
    x_sym: Span<f64>,
    h_bar: Span<f64>,
    work: Span<f64>,
    half: Span<f64>,
    ao: Span<f64>,
    d_ao: Span<f64>,
    w_ao: Span<f64>,
    products: Span<f64>,
    h_io: Span<f64>,
}

impl Spans {
    /// The layout for `n_atom` atoms at `n_mo` orbitals of the manager of
    /// `dims`, the walk taking runs of at most `most` atoms.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom),
        "a run is at least one atom and at most every atom"
    )]
    #[must_use]
    pub fn new(dims: &EriDims, n_atom: usize, n_mo: usize, most: usize) -> Self {
        let (n, q, m) = (dims.n_ao, dims.n_aux, n_mo);
        let (mm, x) = (m * m, 3 * n_atom);
        let pass = EriManager::hessian_scratch(dims, n_atom, 0, Past::NONE);
        let records = EriManager::transform_derivative_scratch(dims, pass);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(records.device);
        let _: Span<u8> = pinned.span(records.pinned);
        let io = [q * mm, n * n, q * q, GRAMS * x * x]
            .into_iter()
            .max()
            .unwrap_or(0);
        let mut spans = Self {
            shape: Shape {
                n,
                m,
                q,
                atoms: n_atom,
                most,
            },
            records_past: pass,
            gpu0: (0, 0),
            others: (pass.device, pass.pinned),
            b: device.span(q * mm),
            lambda: device.span(q * mm),
            y: device.span(q * mm),
            slab: device.span(3 * most * q * mm),
            tau: device.span(x * mm),
            stack: device.span(x * mm),
            m1t: device.span(3 * q * q),
            factor: device.span(q * q),
            tile: device.span(fb_recipes::CHOLESKY_TILE * fb_recipes::CHOLESKY_TILE),
            flag: device.span(1),
            g: device.span(q * q),
            sq_a: device.span(q * q),
            sq_b: device.span(q * q),
            h_mo: device.span(mm),
            x_sym: device.span(mm),
            h_bar: device.span(mm),
            work: device.span(mm),
            half: device.span(n * m),
            ao: device.span(n * n),
            d_ao: device.span(n * n),
            w_ao: device.span(n * n),
            products: device.span(GRAMS * x * x),
            h_io: pinned.span(io),
        };
        spans.gpu0 = (device.bytes(), pinned.bytes());
        spans
    }

    /// The `(device, pinned)` bytes the step declares on gpu0, the
    /// manager's tenants included.
    #[must_use]
    pub fn gpu0(&self) -> (usize, usize) {
        self.gpu0
    }

    /// The `(device, pinned)` bytes on every other GPU: the explicit pass's
    /// resident scratch.
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        self.others
    }

    /// The tenants carved from `scratch`, once for the body:
    /// [`Tenants::build`] runs in them as often as it is called.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            shape: self.shape,
            b: dev(self.b),
            lambda: dev(self.lambda),
            y: dev(self.y),
            slab: dev(self.slab),
            tau: dev(self.tau),
            stack: dev(self.stack),
            m1t: dev(self.m1t),
            factor: dev(self.factor),
            tile: dev(self.tile),
            flag: scratch.device(GPU0, self.flag),
            g: dev(self.g),
            sq_a: dev(self.sq_a),
            sq_b: dev(self.sq_b),
            h_mo: dev(self.h_mo),
            x_sym: dev(self.x_sym),
            h_bar: dev(self.h_bar),
            work: dev(self.work),
            half: dev(self.half),
            ao: dev(self.ao),
            d_ao: dev(self.d_ao),
            w_ao: dev(self.w_ao),
            products: dev(self.products),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            pass: ResidentScratch::new(scratch, Past::NONE),
            records: ResidentScratch::new(scratch, self.records_past),
        }
    }
}

/// [`Spans::new`]'s tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    b: DeviceScratch<'a, f64>,
    lambda: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    slab: DeviceScratch<'a, f64>,
    tau: DeviceScratch<'a, f64>,
    stack: DeviceScratch<'a, f64>,
    m1t: DeviceScratch<'a, f64>,
    factor: DeviceScratch<'a, f64>,
    tile: DeviceScratch<'a, f64>,
    flag: DeviceScratch<'a, i32>,
    g: DeviceScratch<'a, f64>,
    sq_a: DeviceScratch<'a, f64>,
    sq_b: DeviceScratch<'a, f64>,
    h_mo: DeviceScratch<'a, f64>,
    x_sym: DeviceScratch<'a, f64>,
    h_bar: DeviceScratch<'a, f64>,
    work: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    ao: DeviceScratch<'a, f64>,
    d_ao: DeviceScratch<'a, f64>,
    w_ao: DeviceScratch<'a, f64>,
    products: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    /// The explicit pass's tenants at the regions' start, and the walk's
    /// records past them, each carved by its first call.
    pass: ResidentScratch<'a>,
    records: ResidentScratch<'a>,
}

/// Where [`Tenants::build`] leaves Φ's pieces, on the host (the module's
/// table).
pub struct Skeleton<'a> {
    /// The device's part of Φ, `3 n_atom × 3 n_atom` at `x · 3 n_atom + y`:
    /// the explicit pass's ⟨Λ, t^xy⟩ and the Gram matrices.
    pub phi: &'a mut [f64],
    /// D^AO = C h̄ Cᵀ, `n_ao × n_ao`, which the host's kinetic and potential
    /// Hessians contract.
    pub density: &'a mut [f64],
    /// −½ C sym(X) Cᵀ, `n_ao × n_ao`, which the host's overlap Hessian
    /// contracts.
    pub weight: &'a mut [f64],
    /// −½ L⁻ᵀ sym(G) L⁻¹, `n_aux × n_aux`, which the host's metric Hessian
    /// contracts.
    pub w: &'a mut [f64],
}

/// The metric's factor L and M¹ transposed, `n_aux²` and `3 n_aux²` on
/// gpu0, and each atom's aux functions: what ⟨μ^x, H⟩ reads.
struct Metric<'m> {
    factor: Part<'m, f64>,
    m1t: Part<'m, f64>,
    functions: &'m [Range<usize>],
    q: usize,
}

impl Metric<'_> {
    /// `⟨μ^x, H⟩` for every coordinate x into `column` (`3 n_atom`), H
    /// `n_aux × n_aux` in `h`, which it overwrites with `Z = −½ L⁻ᵀ H L⁻¹`;
    /// `sym` takes `Z + Zᵀ`. A coordinate of an atom with no aux function
    /// is left as it was: its μ^x is zero.
    fn against_mu(
        &self,
        gpu: &GpuResources,
        h: &mut PartMut<'_, f64>,
        sym: &mut PartMut<'_, f64>,
        column: &mut PartMut<'_, f64>,
    ) -> Status {
        let q = self.q;
        let qi = as_i32(q)?;
        fb_recipes::trsm(
            gpu,
            LEFT,
            LOWER,
            OP_T,
            NON_UNIT,
            qi,
            qi,
            -0.5,
            &self.factor,
            qi,
            h,
            qi,
        )?;
        fb_recipes::trsm(
            gpu,
            RIGHT,
            LOWER,
            OP_N,
            NON_UNIT,
            qi,
            qi,
            1.0,
            &self.factor,
            qi,
            h,
            qi,
        )?;
        fb_recipes::symmetrize(gpu, q, (1.0, Parity::Symmetric), h, sym)?;
        for (atom, f) in self.functions.iter().enumerate() {
            if f.is_empty() {
                continue;
            }
            // M¹ᵀ's columns on the atom in each of its three slabs, against
            // the same columns of Z + Zᵀ.
            let rows = q * f.len();
            gpu.gemv(
                OP_T,
                as_i32(rows)?,
                3,
                1.0,
                &part(&self.m1t, q * f.start, 2 * q * q + rows),
                as_i32(q * q)?,
                &part(sym, q * f.start, rows),
                0.0,
                &mut part_mut(column, 3 * atom, 3),
            )?;
        }
        Ok(())
    }
}

/// Holds the extents one `build` works at: `n_ao`, `n_mo`, `n_aux`, the atoms, a run's atoms at
/// most, their products and the ones BLAS takes.
#[derive(Clone, Copy)]
struct Extents {
    n: usize,
    m: usize,
    q: usize,
    atoms: usize,
    most: usize,
    n2: usize,
    mm: usize,
    qmm: usize,
    nx: usize,
    ni: i32,
    mi: i32,
    qi: i32,
    nxi: i32,
    mmi: i32,
    qmi: i32,
}

/// Holds what every stage of one `build` reads: the manager and its bases, the orbitals, the
/// integrals, the fit, the caller's adjoint and the extents.
#[derive(Clone, Copy)]
struct Call<'c> {
    manager: &'c EriManager,
    dims: &'c EriDims,
    bases: (&'c BasisSet, &'c BasisSet),
    c: Part<'c, f64>,
    h: Part<'c, f64>,
    metric: Part<'c, f64>,
    m1: Part<'c, f64>,
    ao: (&'c [f64], &'c [f64]),
    adjoint: &'c MoAdjoint<'c>,
    at: Extents,
}

impl Tenants<'_> {
    /// Φ's pieces into `into` (the module's table) at the orbitals `c`,
    /// `n_ao × n_mo` on gpu0, and the caller's `adjoint`, on the host:
    /// h̄, Λ in [`EriManager::transform`]'s layout over (C, C) and X.
    /// `h` is the core Hamiltonian, `n_ao²` on gpu0; `metric` is the fit's
    /// metric `(P|Q)`, `n_aux²` on gpu0, factored here, and `m1` M¹ on
    /// gpu0, `3 n_aux²`, `∂(P|Q)/∂A_k` with A the centre of P at
    /// `k n_aux² + P + n_aux Q` (`fb_integrals_host`'s
    /// `metric_derivative_into`); `ao` are S^x and h^x over every
    /// coordinate, `3 n_atom n_ao²` each, coordinate x the block at x
    /// (`hessian_shell`'s first derivatives).
    ///
    /// The manager is the SCF's, made at a least holding [`least`]'s; its
    /// passes are over every GPU with the GPU guards and the manager's in
    /// `held`, everything else on gpu0's stream; `bases` are the orbital
    /// and aux sets it was built for.
    ///
    /// # Errors
    /// `Unsupported` for a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]), before anything is enqueued; an
    /// enqueue's, a launch's or a read's failure, and the manager calls'.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier call failed partway, which took
    /// the copies' host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao)
            && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.atoms, bases.0.natoms() as usize)
            && eq!(bases.1.natoms(), bases.0.natoms()),
        "the tenants were laid out for this manager and its two bases on the same atoms"
    )]
    #[debug_requires(
        le!(1, self.shape.m) && le!(self.shape.m, dims.n_ao),
        "n_mo at least 1 and at most n_ao"
    )]
    #[debug_requires(
        fits_i32!((dims.n_aux * self.shape.m).checked_mul(self.shape.m))
            && fits_i32!((3 * self.shape.atoms * self.shape.m).checked_mul(self.shape.m))
            && fits_i32!(dims.n_aux.checked_mul(dims.n_aux))
            && fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_aux n_mo², 3 n_atom n_mo², n_aux² and n_ao² are 32-bit extents"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.shape.m)
            && eq!(h.len(), dims.n_ao * dims.n_ao)
            && eq!(metric.len(), dims.n_aux * dims.n_aux)
            && eq!(m1.len(), 3 * dims.n_aux * dims.n_aux),
        "C is n_ao × n_mo, h n_ao², the metric n_aux² and M¹ 3 n_aux²"
    )]
    #[debug_requires(
        eq!(ao.0.len(), 3 * self.shape.atoms * dims.n_ao * dims.n_ao) && eq!(ao.1.len(), ao.0.len()),
        "S^x and h^x are every coordinate's AO blocks"
    )]
    #[debug_requires(
        eq!(adjoint.h_bar.len(), self.shape.m * self.shape.m)
            && eq!(adjoint.x.len(), self.shape.m * self.shape.m)
            && eq!(adjoint.lambda.1.len(), dims.n_aux * self.shape.m * self.shape.m),
        "h̄ and X are n_mo², Λ n_aux × n_mo × n_mo"
    )]
    #[debug_requires(
        adjoint.lambda.0.iter().all(Option::is_none),
        "Λ is on the host, no row of it on a device"
    )]
    #[debug_requires(
        eq!(into.phi.len(), 9 * self.shape.atoms * self.shape.atoms)
            && eq!(into.density.len(), dims.n_ao * dims.n_ao)
            && eq!(into.weight.len(), dims.n_ao * dims.n_ao)
            && eq!(into.w.len(), dims.n_aux * dims.n_aux),
        "Φ is 3 n_atom × 3 n_atom, D^AO and the weight n_ao², W n_aux²"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn build(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        c: Part<'_, f64>,
        h: Part<'_, f64>,
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        ao: (&[f64], &[f64]),
        adjoint: &MoAdjoint<'_>,
        mut into: Skeleton<'_>,
    ) -> Status {
        EriManager::derivatives_reach(dims)?;
        let Shape {
            n,
            m,
            q,
            atoms,
            most,
            ..
        } = self.shape;
        let (n2, mm, qmm, nx) = (n * n, m * m, q * m * m, 3 * atoms);
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi, qi, nxi) = (as_i32(n)?, as_i32(m)?, as_i32(q)?, as_i32(nx)?);
        let (mmi, qmi) = (as_i32(mm)?, as_i32(q * m)?);
        let functions = atom_functions(bases.1);
        let mut io = home(&mut self.h_io, "copies'");
        let at = Extents {
            n,
            m,
            q,
            atoms,
            most,
            n2,
            mm,
            qmm,
            nx,
            ni,
            mi,
            qi,
            nxi,
            mmi,
            qmi,
        };
        let call = &Call {
            manager,
            dims,
            bases,
            c,
            h,
            metric,
            m1,
            ao,
            adjoint,
            at,
        };

        // 1. On gpu0: h̄, Λ and sym(X) up; h_MO; the metric's factor and M¹
        //    transposed; then every coordinate's τ^x = −½ Cᵀ S^x C and
        //    h̄ h1^x, h1^x = Cᵀ h^x C, into the two stacks.
        {
            let gpu = held.gpu(GPU0);
            io = self.adjoint_up(gpu, call, io)?;
        }

        // 2. B over every MO pair, `(Q, p, r)` at `Q + n_aux (p + n_mo r)`,
        //    up to gpu0; then sym(G), G = Λ Bᵀ over the pairs.
        manager.transform(dims, bases.0, held, (c, m), (c, m), (None, &mut io[..qmm]))?;
        {
            let gpu = held.gpu(GPU0);
            io = self.symmetric_g(gpu, call, io)?;

            // 3. ⟨sym(G) μ^x, μ^y⟩: μ^x = −½ L⁻¹ M^x L⁻ᵀ a coordinate at a
            //    time, M^x = Ŝ + Ŝᵀ from M¹ᵀ's columns on the atom.
            self.metric_gram(gpu, call, &functions)?;
        }

        // 4. The walk: each run's W^y, then N^y += Σ_Q Λ_Q W^y_Q and the
        //    column y of ⟨μ^x, H^y⟩, H^y = Λ W^yᵀ.
        self.walk_runs(call, held, &functions)?;

        // 5. ⟨τ^x, N^y⟩; then V^y = Σ_Q Λ_Q τ^y B_Q + h̄ τ^y h_MO into the
        //    stack (`τ^y B_Q` at `Q + n_aux (r + n_mo q)`, a strided-batched
        //    gemm over each q's `n_aux × n_mo` slab) and ⟨τ^x, V^y⟩; then
        //    ⟨τ^x, sym(X) τ^y⟩.
        {
            let gpu = held.gpu(GPU0);
            self.tau_grams(gpu, call)?;

            // 6. The AO forms: C h̄ Cᵀ, −½ C sym(X) Cᵀ and
            //    −½ L⁻ᵀ sym(G) L⁻¹, down.
            io = self.ao_forms(gpu, call, &mut into, io)?;

            // 7. The explicit pass's store, L⁻ᵀ Λ, down.
            io = self.store_down(gpu, call, io)?;
        }

        // 8. ⟨Λ, t^xy⟩: Γ = 2 s Σ_ip S_P,ip C_mi C_np at s = ½.
        self.explicit_pass(call, held, &mut into, &io)?;

        // 9. The Gram matrices down, each at `x + 3 n_atom y`, onto Φ.
        let gpu = held.gpu(GPU0);
        self.grams_down(gpu, call, &mut into, io)?;
        Ok(())
    }
}
