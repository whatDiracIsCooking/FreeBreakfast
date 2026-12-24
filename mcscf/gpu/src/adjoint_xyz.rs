//! The DF third derivative at an MO adjoint, k = 3 of the NEVPT2 cubic
//! (`docs/nevpt2_cubic.md`, "The correlation energy's third derivative"),
//! over the SCF's `EriManager` and no kernel of its own. For a fixed
//! symmetric MO adjoint (h̄, Λ), [`MoAdjoint`]'s shapes,
//!
//! ```text
//! Φ_xyz = Σ_pq h̄_pq h^xyz_pq + Σ_Q,pq Λ_Q,pq B^xyz_Q,pq
//! ```
//!
//! along [`crate::adjoint_xy`]'s one parametrization taken to third order:
//! the orbitals on the Löwdin connection, `N = (Cᵀ S(R) C)^−½ = 1 + τ`
//! with eq. tau3's τ^xyz (`docs/casscf_cubic.md`, "The energy and the
//! master formula"), and B's fitted index in the symmetric-square-root
//! gauge, `B(R) = (1 + μ) U(R)`, `U = L⁻¹ (P|pq)` at fixed orbitals and μ
//! the same series in `m^x = L⁻¹ M^x L⁻ᵀ` (eq. mu3). So
//! `h_MO = Nᵀ ĥ N` and `B = (1 + μ) Nᵀ U N`, and Φ is the sum over every
//! way to give x, y and z to the four factors μ, N, the integrals and N:
//! twenty kinds of term, none past the first-order fit (the fit's own
//! 2n + 1, `docs/casscf_cubic.md`, "The fit").
//!
//! **The pieces.** With B, h_MO and h1^x = Cᵀ h^x C, the walk's W^x = U^x +
//! μ^x B ([`EriManager::transform_derivative`]'s half gauge), U^x = W^x −
//! μ^x B, Xs = sym X ([`MoAdjoint::x`]), G = Λ Bᵀ over the pairs and Gs its
//! symmetric part, every coordinate z's
//!
//! ```text
//! Λ^z = μ^z Λ                                   the first-order adjoint of the aux index
//! N^z = Σ_Q Λ_Q W^z_Q + h̄ h1^z,   V^z = Σ_Q Λ_Q τ^z B_Q + h̄ τ^z h_MO
//! Ŵ^z = N^z + V^z + (N^z + V^z)ᵀ
//! H̃^z = Λ (U^z + 2 τ^z B)ᵀ                       over the pairs, n_aux²
//! ```
//!
//! and τ^xy = −½ S^xy + (3/2) {τ^x, τ^y}, μ^xy = −½ m^xy + (3/2) {μ^x, μ^y},
//! the terms are, each a pair (x, y) against a single z summed over the
//! three splits ([`sum_splits`]), or summed over the six orderings, or
//! whole:
//!
//! | Term | Form | Through |
//! |---|---|---|
//! | ⟨Λ, U^xyz⟩ + ⟨h̄, h^xyz⟩ | whole | [`EriManager::cubic`] at the store L⁻ᵀ Λ over (C, C) at ½; the host's kinetic and potential cubics at C h̄ Cᵀ |
//! | −½ ⟨Xs, S^xyz⟩, −½ ⟨Gs, m^xyz⟩ | whole | the host's overlap cubic at −½ C Xs Cᵀ, metric cubic at −½ L⁻ᵀ Gs L⁻¹ |
//! | ⟨Λ^z + τ^z Λ + Λ τ^z, U^xy⟩ + ⟨τ^z h̄ + h̄ τ^z, h^xy⟩ | splits | [`EriManager::hessian_run`], one store L⁻ᵀ (Λ^z + 2 τ^z Λ) a z; the host's kinetic and potential Hessians at C (τ^z h̄ + h̄ τ^z) Cᵀ |
//! | ⟨τ^xy, Ŵ^z⟩ − ¾ ⟨{S^xy, τ^z}, Xs⟩ | splits | the host's overlap Hessian at −½ C Ŵ^z Cᵀ − (3/2) C sym(Xs τ^z) Cᵀ, and 3 ⟨τ^x, Ŵ^z τ^y⟩ a Gram matrix |
//! | ⟨μ^xy, H̃^z⟩ − ¾ ⟨{m^xy, μ^z}, G⟩ | splits | the host's metric Hessian over the run of L⁻ᵀ (−½ sym H̃^z − (3/2) sym(Gs μ^z)) L⁻¹, and 3 ⟨μ^x, sym(H̃^z) μ^y⟩ against the μ stack |
//! | 2 ⟨τ^x, Σ_Q Λ_Q τ^y U^z_Q + h̄ τ^y h1^z⟩ | splits | a Gram matrix a z |
//! | 2 ⟨τ^x, Σ_Q Λ^z_Q U^y_Q⟩ + (x ↔ y) + 2 ⟨τ^x, Σ_Q Λ^z_Q τ^y B_Q⟩ | splits | Gram matrices a z |
//! | (5/2) ⟨τ^z, Xs τ^x τ^y⟩, (5/2) ⟨μ^z, Gs μ^x μ^y⟩ | orderings | a Gram matrix an x; against the μ stack an (x, y) |
//!
//! The tensor is `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`,
//! `x = 3 A + k`, hartree/bohr³, symmetric in (x, y, z) to rounding.
//!
//! **What it holds**, on gpu0: B, Λ and two more `n_aux n_mo²` blocks,
//! every coordinate's W^x (the walk's one run of every atom), the μ stack
//! `3 n_atom n_aux²`, five `3 n_atom n_mo²` stacks (τ, h1, N, V and three
//! of work, eight in all), two `3 n_atom n_ao²` stacks of AO forms and one
//! `3 n_atom n_aux²` of metric weights, the metric's factor, G, Gs and
//! three `n_aux²` scratches, six `n_mo²` matrices, an `n_ao × n_mo`
//! product, an `n_ao²` and two `(3 n_atom)³` accumulators; pinned, one
//! end for every copy. On the host the run of stores, `3 n_atom n_aux
//! n_mo²`, and the host terms' work.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, Part, PartMut, part, part_mut, wwr_blas_diag_type,
    wwr_blas_fill_mode, wwr_blas_side_mode,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{CubicInto, EriDims, EriManager, ResidentScratch, Store, sum_splits};
use fb_integrals_host::df_metric_cubic::metric_cubic_into;
use fb_integrals_host::df_metric_hessian::metric_second_into;
use fb_integrals_host::s_overlap_cubic::overlap_cubic_into;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_cubic::kinetic_cubic_into;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_cubic::potential_en_cubic_into;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

use crate::gradient::{MoAdjoint, whole};
use crate::hessian_explicit::atom_functions;
use crate::{OP_N, OP_T, RIGHT, home};

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;
/// The triangular solves' side, triangle and diagonal against the metric's
/// lower factor.
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
const LOWER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
const NON_UNIT: wwr_blas_diag_type = wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT;

/// The dimensions a layout is for: `n_ao`, `n_mo`, `n_aux` and the atoms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    q: usize,
    atoms: usize,
}

/// [`Tenants::build`]'s tenants of the caller's step scratch: on every GPU
/// first the Hessian pass's resident scratch ([`EriManager::hessian_scratch`]
/// at no Coulomb pair), then the cubic pass's ([`EriManager::cubic_scratch`]
/// at one); on gpu0 then the walk's records
/// ([`EriManager::transform_derivative_scratch`]) and past them its own
/// (the module's "What it holds").
pub struct Spans {
    shape: Shape,
    /// The `(device, pinned)` bytes before the cubic pass's tenants and
    /// before the records.
    cubic_past: (usize, usize),
    records_past: (usize, usize),
    gpu0: (usize, usize),
    others: (usize, usize),
    b: Span<f64>,
    lambda: Span<f64>,
    lz: Span<f64>,
    yb: Span<f64>,
    w: Span<f64>,
    mu: Span<f64>,
    tau: Span<f64>,
    h1: Span<f64>,
    n_st: Span<f64>,
    v_st: Span<f64>,
    sa: Span<f64>,
    sb: Span<f64>,
    sc: Span<f64>,
    ao_d: Span<f64>,
    ao_w: Span<f64>,
    q_w: Span<f64>,
    factor: Span<f64>,
    tile: Span<f64>,
    flag: Span<i32>,
    g: Span<f64>,
    gs: Span<f64>,
    sq_a: Span<f64>,
    sq_b: Span<f64>,
    sq_c: Span<f64>,
    h_mo: Span<f64>,
    h_bar: Span<f64>,
    xs: Span<f64>,
    wk: Span<f64>,
    wk2: Span<f64>,
    wk3: Span<f64>,
    half: Span<f64>,
    ao: Span<f64>,
    split: Span<f64>,
    perm: Span<f64>,
    h_io: Span<f64>,
}

impl Spans {
    /// The `(device, pinned)` bytes of the ERI buffer [`Tenants::build`]'s
    /// manager calls take at their least at `n_mo` orbitals over `n_gpus`
    /// GPUs: the largest of [`EriManager::transform`]'s of C by C, the walk's
    /// over `(n_mo, n_mo)` and the three-centre passes' over a store of
    /// `n_mo × n_mo`, the Hessian's at no Coulomb pair and the cubic's at one
    /// ([`EriManager::three_center_least`]; none for a basis past the cubic
    /// kernels).
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    /// use fb_mcscf::adjoint_xyz::Spans;
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// let walk = EriManager::transform_derivative_least(&dims, &aux, (14, 14));
    /// assert!(Spans::least(&dims, &aux, 14, 1).0 >= walk.0);
    /// ```
    #[must_use]
    pub fn least(dims: &EriDims, aux: &BasisSet, n_mo: usize, n_gpus: usize) -> (usize, usize) {
        let blocks = (n_mo, n_mo);
        let passes = if EriManager::cubic_reach(dims).is_ok() {
            [0, 1].map(|pairs| EriManager::three_center_least(dims, aux, blocks, pairs, n_gpus))
        } else {
            [(0, 0); 2]
        };
        [
            EriManager::transform_least(dims, blocks),
            EriManager::transform_derivative_least(dims, aux, blocks),
        ]
        .into_iter()
        .chain(passes)
        .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
    }

    /// Refuse a plan [`Tenants::build`] cannot run: a basis past the cubic
    /// kernels, or a set `[eri] mem_per_gpu` under any of [`Self::least`]'s calls,
    /// the step's `mem_budget` question before any device work.
    ///
    /// # Errors
    /// `Unsupported`: [`EriManager::cubic_reach`]'s, and
    /// [`EriManager::transform_fits`]', [`EriManager::transform_derivative_fits`]'
    /// and [`EriManager::three_center_fits`]', each naming `[eri] mem_per_gpu`.
    pub fn fits(
        dims: &EriDims,
        aux: &BasisSet,
        n_mo: usize,
        n_gpus: usize,
        mem_per_gpu: Option<u64>,
    ) -> Status {
        let blocks = (n_mo, n_mo);
        EriManager::cubic_reach(dims)?;
        EriManager::derivatives_reach(dims)?;
        EriManager::transform_fits(dims, blocks, mem_per_gpu)?;
        EriManager::transform_derivative_fits(dims, aux, blocks, mem_per_gpu)?;
        EriManager::three_center_fits(dims, aux, blocks, 0, n_gpus, mem_per_gpu)?;
        EriManager::three_center_fits(dims, aux, blocks, 1, n_gpus, mem_per_gpu)
    }

    /// The layout for `n_atom` atoms at `n_mo` orbitals of the manager of
    /// `dims`.
    #[must_use]
    pub fn new(dims: &EriDims, n_atom: usize, n_mo: usize) -> Spans {
        let (n, q, m) = (dims.n_ao, dims.n_aux, n_mo);
        let (mm, x) = (m * m, 3 * n_atom);
        let hessian = EriManager::hessian_scratch(dims, n_atom, 0, (0, 0));
        let cubic = EriManager::cubic_scratch(dims, n_atom, 1, hessian);
        let records = EriManager::transform_derivative_scratch(dims, cubic);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(records.0);
        let _: Span<u8> = pinned.span(records.1);
        let io = [q * mm, x * n * n, x * q * q, x * x * x]
            .into_iter()
            .max()
            .unwrap_or(0);
        let mut spans = Spans {
            shape: Shape {
                n,
                m,
                q,
                atoms: n_atom,
            },
            cubic_past: hessian,
            records_past: cubic,
            gpu0: (0, 0),
            others: cubic,
            b: device.span(q * mm),
            lambda: device.span(q * mm),
            lz: device.span(q * mm),
            yb: device.span(q * mm),
            w: device.span(x * q * mm),
            mu: device.span(x * q * q),
            tau: device.span(x * mm),
            h1: device.span(x * mm),
            n_st: device.span(x * mm),
            v_st: device.span(x * mm),
            sa: device.span(x * mm),
            sb: device.span(x * mm),
            sc: device.span(x * mm),
            ao_d: device.span(x * n * n),
            ao_w: device.span(x * n * n),
            q_w: device.span(x * q * q),
            factor: device.span(q * q),
            tile: device.span(fb_recipes::CHOLESKY_TILE * fb_recipes::CHOLESKY_TILE),
            flag: device.span(1),
            g: device.span(q * q),
            gs: device.span(q * q),
            sq_a: device.span(q * q),
            sq_b: device.span(q * q),
            sq_c: device.span(q * q),
            h_mo: device.span(mm),
            h_bar: device.span(mm),
            xs: device.span(mm),
            wk: device.span(mm),
            wk2: device.span(mm),
            wk3: device.span(mm),
            half: device.span(n * m),
            ao: device.span(n * n),
            split: device.span(x * x * x),
            perm: device.span(x * x * x),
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

    /// The doubles of host work [`Tenants::build`] takes, a buffer of the
    /// step's `mem_budget`: the run of stores, `3 n_atom n_aux n_mo²`, six
    /// `(3 n_atom)³` tensors, the AO forms and metric weights of every
    /// coordinate and of the single tensor, and the cubic's store.
    #[must_use]
    pub fn host(&self) -> usize {
        self.shape.host().iter().sum()
    }

    /// The `(device, pinned)` bytes on every other GPU: the two passes'
    /// resident scratch.
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        self.others
    }

    /// The tenants carved from `scratch`, once for the body.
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
            lz: dev(self.lz),
            yb: dev(self.yb),
            w: dev(self.w),
            mu: dev(self.mu),
            tau: dev(self.tau),
            h1: dev(self.h1),
            n_st: dev(self.n_st),
            v_st: dev(self.v_st),
            sa: dev(self.sa),
            sb: dev(self.sb),
            sc: dev(self.sc),
            ao_d: dev(self.ao_d),
            ao_w: dev(self.ao_w),
            q_w: dev(self.q_w),
            factor: dev(self.factor),
            tile: dev(self.tile),
            flag: scratch.device(GPU0, self.flag),
            g: dev(self.g),
            gs: dev(self.gs),
            sq_a: dev(self.sq_a),
            sq_b: dev(self.sq_b),
            sq_c: dev(self.sq_c),
            h_mo: dev(self.h_mo),
            h_bar: dev(self.h_bar),
            xs: dev(self.xs),
            wk: dev(self.wk),
            wk2: dev(self.wk2),
            wk3: dev(self.wk3),
            half: dev(self.half),
            ao: dev(self.ao),
            split: dev(self.split),
            perm: dev(self.perm),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            hessian: ResidentScratch::new(scratch, (0, 0)),
            cubic: ResidentScratch::new(scratch, self.cubic_past),
            records: ResidentScratch::new(scratch, self.records_past),
        }
    }
}

/// [`Spans::new`]'s tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    b: DeviceScratch<'a, f64>,
    lambda: DeviceScratch<'a, f64>,
    lz: DeviceScratch<'a, f64>,
    yb: DeviceScratch<'a, f64>,
    w: DeviceScratch<'a, f64>,
    mu: DeviceScratch<'a, f64>,
    tau: DeviceScratch<'a, f64>,
    h1: DeviceScratch<'a, f64>,
    n_st: DeviceScratch<'a, f64>,
    v_st: DeviceScratch<'a, f64>,
    sa: DeviceScratch<'a, f64>,
    sb: DeviceScratch<'a, f64>,
    sc: DeviceScratch<'a, f64>,
    ao_d: DeviceScratch<'a, f64>,
    ao_w: DeviceScratch<'a, f64>,
    q_w: DeviceScratch<'a, f64>,
    factor: DeviceScratch<'a, f64>,
    tile: DeviceScratch<'a, f64>,
    flag: DeviceScratch<'a, i32>,
    g: DeviceScratch<'a, f64>,
    gs: DeviceScratch<'a, f64>,
    sq_a: DeviceScratch<'a, f64>,
    sq_b: DeviceScratch<'a, f64>,
    sq_c: DeviceScratch<'a, f64>,
    h_mo: DeviceScratch<'a, f64>,
    h_bar: DeviceScratch<'a, f64>,
    xs: DeviceScratch<'a, f64>,
    wk: DeviceScratch<'a, f64>,
    wk2: DeviceScratch<'a, f64>,
    wk3: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    ao: DeviceScratch<'a, f64>,
    split: DeviceScratch<'a, f64>,
    perm: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    /// The two passes' tenants and the walk's records, each carved by its
    /// first call.
    hessian: ResidentScratch<'a>,
    cubic: ResidentScratch<'a>,
    records: ResidentScratch<'a>,
}

/// `out = C A Cᵀ` for the `m × m` A at C, `n × m`, through `half`.
fn to_ao(
    gpu: &GpuResources,
    (n, m): (usize, usize),
    (c, a): (&Part<'_, f64>, &impl DeviceSlice<f64>),
    half: &mut PartMut<'_, f64>,
    out: &mut PartMut<'_, f64>,
) -> Status {
    let (ni, mi) = (n as i32, m as i32);
    gpu.gemm(OP_N, OP_N, ni, mi, mi, 1.0, c, ni, a, mi, 0.0, half, ni)?;
    gpu.gemm(OP_N, OP_T, ni, ni, mi, 1.0, half, ni, c, ni, 0.0, out, ni)
}

/// `out = α (t X_Q)_Q + β out` over every aux index, X in
/// [`EriManager::transform`]'s layout (`n_aux × n_mo × n_mo`) and t
/// `n_mo × n_mo` symmetric: one strided-batched gemm over the second
/// orbital index.
fn left_times(
    gpu: &GpuResources,
    (q, m): (usize, usize),
    (t, x): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (alpha, beta): (f64, f64),
    out: &mut PartMut<'_, f64>,
) -> Status {
    let (qi, mi, qm) = (q as i32, m as i32, (q * m) as i64);
    gpu.gemm_strided_batched(
        OP_N, OP_T, qi, mi, mi, alpha, x, qi, qm, t, mi, 0, beta, out, qi, qm, mi,
    )
}

/// `out = α Σ_Q A_Q X_Q + β out`, `n_mo × n_mo`, for A and X in
/// [`EriManager::transform`]'s layout, each A_Q symmetric.
fn pair_sum(
    gpu: &GpuResources,
    (q, m): (usize, usize),
    (a, x): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (alpha, beta): (f64, f64),
    out: &mut PartMut<'_, f64>,
) -> Status {
    let (mi, qmi) = (m as i32, (q * m) as i32);
    gpu.gemm(
        OP_T, OP_N, mi, mi, qmi, alpha, a, qmi, x, qmi, beta, out, mi,
    )
}

/// The metric's lower factor L, for `L⁻ᵀ A L⁻¹` in place, scaled by α.
fn between_factor(
    gpu: &GpuResources,
    q: usize,
    factor: &impl DeviceSlice<f64>,
    alpha: f64,
    a: &mut PartMut<'_, f64>,
) -> Status {
    let qi = q as i32;
    fb_recipes::trsm(
        gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, qi, alpha, factor, qi, a, qi,
    )?;
    fb_recipes::trsm(
        gpu, RIGHT, LOWER, OP_N, NON_UNIT, qi, qi, 1.0, factor, qi, a, qi,
    )
}

/// The host's terms of the single tensor, each written into `work` then
/// added onto `into`: the kinetic and potential cubics at `density`, the
/// overlap cubic at `weight` and the metric cubic at `w`.
fn host_cubics(
    (basis, aux, molecule): (&BasisSet, &BasisSet, &Molecule),
    (density, weight, w): (&[f64], &[f64], &[f64]),
    work: &mut [f64],
    into: &mut [f64],
) {
    let charges = point_charges(molecule);
    let mut add = |work: &[f64]| into.iter_mut().zip(work).for_each(|(t, v)| *t += v);
    kinetic_cubic_into(basis, density, work);
    add(work);
    potential_en_cubic_into(basis, &charges, density, work);
    add(work);
    overlap_cubic_into(basis, weight, work);
    add(work);
    metric_cubic_into(aux, w, work);
    add(work);
}

/// The head of `from`, `to`'s length of it, down into `to` through `io`,
/// and `io` back.
fn down<'a>(
    gpu: &GpuResources,
    io: PinnedScratch<'a, f64>,
    from: &impl DeviceSlice<f64>,
    to: &mut [f64],
) -> Result<PinnedScratch<'a, f64>> {
    let io = turn_read!(gpu.stream().download(io, from)?)?;
    to.copy_from_slice(&io[..to.len()]);
    Ok(io)
}

/// The host work's pieces, cut from the caller's slice in order (the
/// lengths [`Spans::host`] sums).
struct HostWork<'w> {
    stores: &'w mut [f64],
    pairs: &'w mut [f64],
    metric_pairs: &'w mut [f64],
    split: &'w mut [f64],
    perm: &'w mut [f64],
    work: &'w mut [f64],
    densities: &'w mut [f64],
    weights: &'w mut [f64],
    metric_weights: &'w mut [f64],
    density: &'w mut [f64],
    weight: &'w mut [f64],
    w0: &'w mut [f64],
    store: &'w mut [f64],
    zero: &'w mut [f64],
}

impl Shape {
    /// The host work's pieces' lengths, in [`HostWork`]'s order.
    fn host(&self) -> [usize; 14] {
        let (n2, q2, qmm, nx) = (
            self.n * self.n,
            self.q * self.q,
            self.q * self.m * self.m,
            3 * self.atoms,
        );
        let n3 = nx * nx * nx;
        [
            nx * qmm,
            n3,
            n3,
            n3,
            n3,
            n3,
            nx * n2,
            nx * n2,
            nx * q2,
            n2,
            n2,
            q2,
            qmm,
            self.q,
        ]
    }

    /// `work` cut into [`HostWork`]'s pieces.
    fn cut<'w>(&self, mut work: &'w mut [f64]) -> HostWork<'w> {
        let pieces = self.host().map(|len| {
            let (head, rest) = std::mem::take(&mut work).split_at_mut(len);
            work = rest;
            head
        });
        let [
            stores,
            pairs,
            metric_pairs,
            split,
            perm,
            w3,
            densities,
            weights,
            metric_weights,
            density,
            weight,
            w0,
            store,
            zero,
        ] = pieces;
        HostWork {
            stores,
            pairs,
            metric_pairs,
            split,
            perm,
            work: w3,
            densities,
            weights,
            metric_weights,
            density,
            weight,
            w0,
            store,
            zero,
        }
    }
}

impl Tenants<'_> {
    /// Φ into `into` (the module's table), through the host `work`
    /// ([`Spans::host`]), at the orbitals `c`, `n_ao ×
    /// n_mo` on gpu0, and the caller's `adjoint`, on the host: h̄, Λ in
    /// [`EriManager::transform`]'s layout over (C, C) and X. `h` is the
    /// core Hamiltonian, `n_ao²` on gpu0; `metric` is the fit's metric
    /// `(P|Q)`, `n_aux²` on gpu0, factored here, and `m1` M¹ on gpu0, `3
    /// n_aux²` (`fb_integrals_host`'s `metric_derivative_into`); `ao` are
    /// S^x and h^x over every coordinate, `3 n_atom n_ao²` each, coordinate
    /// x the block at x (`hessian_shell`'s first derivatives).
    ///
    /// The manager is the SCF's, made at a least holding [`Spans::least`]'s; its
    /// passes are over every GPU with the GPU guards and the manager's in
    /// `held`, everything else on gpu0's stream; `bases` are the orbital
    /// and aux sets it was built for, on `molecule`'s atoms.
    ///
    /// # Errors
    /// `Unsupported` for a basis past the cubic kernels
    /// ([`EriManager::cubic_reach`]), before anything is enqueued; an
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
            && eq!(bases.1.natoms(), bases.0.natoms())
            && eq!(molecule.natoms(), bases.0.natoms()),
        "the tenants were laid out for this manager and its two bases on the molecule's atoms"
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
        eq!(into.len(), (3 * self.shape.atoms).pow(3))
            && eq!(work.len(), self.shape.host().iter().sum::<usize>()),
        "Φ is (3 n_atom)³ and the host work Spans::host's"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's passes, the orbitals, the integrals, the fit, the adjoint and where Φ goes"
    )]
    #[allow(clippy::too_many_lines, reason = "the call, term by term")]
    #[track_caller]
    pub fn build(
        &mut self,
        manager: &EriManager,
        (dims, bases, molecule): (&EriDims, (&BasisSet, &BasisSet), &Molecule),
        held: &mut Held<'_>,
        c: Part<'_, f64>,
        h: Part<'_, f64>,
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        ao: (&[f64], &[f64]),
        adjoint: &MoAdjoint<'_>,
        (into, work): (&mut [f64], &mut [f64]),
    ) -> Status {
        EriManager::cubic_reach(dims)?;
        let Shape { n, m, q, atoms } = self.shape;
        let (n2, mm, qmm, nx) = (n * n, m * m, q * m * m, 3 * atoms);
        let (q2, nxx) = (q * q, nx * nx);
        let Tenants {
            b,
            lambda,
            lz,
            yb,
            w,
            mu,
            tau,
            h1,
            n_st,
            v_st,
            sa,
            sb,
            sc,
            ao_d,
            ao_w,
            q_w,
            factor,
            tile,
            flag,
            g,
            gs,
            sq_a,
            sq_b,
            sq_c,
            h_mo,
            h_bar,
            xs,
            wk,
            wk2,
            wk3,
            half,
            ao: ao_dev,
            split,
            perm,
            h_io,
            hessian,
            cubic,
            records,
            ..
        } = self;
        let (mut b, mut lambda, mut lz, mut yb) = (whole(b), whole(lambda), whole(lz), whole(yb));
        let (mut w, mut mu, mut tau, mut h1) = (whole(w), whole(mu), whole(tau), whole(h1));
        let (mut n_st, mut v_st) = (whole(n_st), whole(v_st));
        let (mut sa, mut sb, mut sc) = (whole(sa), whole(sb), whole(sc));
        let (mut ao_d, mut ao_w, mut q_w) = (whole(ao_d), whole(ao_w), whole(q_w));
        let (mut factor, mut tile) = (whole(factor), whole(tile));
        let (mut g, mut gs) = (whole(g), whole(gs));
        let (mut sq_a, mut sq_b, mut sq_c) = (whole(sq_a), whole(sq_b), whole(sq_c));
        let (mut h_mo, mut h_bar, mut xs) = (whole(h_mo), whole(h_bar), whole(xs));
        let (mut wk, mut wk2, mut wk3) = (whole(wk), whole(wk2), whole(wk3));
        let (mut half, mut ao_dev) = (whole(half), whole(ao_dev));
        let (mut split, mut perm) = (whole(split), whole(perm));
        // The extents the BLAS takes, each within the contracts' i32.
        let (mi, qi, nxi) = (m as i32, q as i32, nx as i32);
        let (mmi, q2i) = (mm as i32, q2 as i32);
        let functions = atom_functions(bases.1);
        let HostWork {
            stores,
            pairs,
            metric_pairs,
            split: split_host,
            perm: perm_host,
            work: cubic_work,
            densities,
            weights,
            metric_weights,
            density,
            weight,
            w0,
            store,
            zero,
        } = self.shape.cut(work);
        let mut io = home(h_io, "copies'");
        let dims_qm = (q, m);

        // `out = α Cᵀ A C` for an `n × n` A, through `half`.
        let to_mo = |gpu: &GpuResources,
                     a: &Part<'_, f64>,
                     half: &mut PartMut<'_, f64>,
                     alpha: f64,
                     out: &mut PartMut<'_, f64>|
         -> Status {
            let ni = n as i32;
            gpu.gemm(OP_N, OP_N, ni, mi, ni, 1.0, a, ni, &c, ni, 0.0, half, ni)?;
            gpu.gemm(
                OP_T, OP_N, mi, mi, ni, alpha, &c, ni, half, ni, 0.0, out, mi,
            )
        };

        // 1. On gpu0: h̄, Λ and sym(X) up; h_MO; the metric's factor; every
        //    coordinate's τ^x = −½ Cᵀ S^x C, h1^x = Cᵀ h^x C and
        //    μ^x = −½ L⁻¹ M^x L⁻ᵀ into their stacks.
        {
            let gpu = held.gpu(GPU0);
            io[..mm].copy_from_slice(adjoint.h_bar);
            io = turn_read!(gpu.stream().upload(&mut h_bar, io)?)?;
            io[..qmm].copy_from_slice(adjoint.lambda.1);
            io = turn_read!(gpu.stream().upload(&mut lambda, io)?)?;
            io[..mm].copy_from_slice(adjoint.x);
            io = turn_read!(gpu.stream().upload(&mut wk, io)?)?;
            gpu.geam(OP_N, OP_T, mi, mi, 0.5, &wk, mi, 0.5, &wk, mi, &mut xs, mi)?;
            to_mo(gpu, &h, &mut half, 1.0, &mut h_mo)?;
            gpu.stream().copy_device(&mut factor, &metric)?;
            // The manager factored this metric at its build and refused one
            // not positive definite: the flag is not read.
            fb_recipes::cholesky(gpu, q, &mut factor, &mut tile, flag)?;
            for x in 0..nx {
                io[..n2].copy_from_slice(&ao.0[x * n2..(x + 1) * n2]);
                io = turn_read!(gpu.stream().upload(&mut ao_dev, io)?)?;
                to_mo(
                    gpu,
                    &part(&ao_dev, 0, n2),
                    &mut half,
                    -0.5,
                    &mut part_mut(&mut tau, x * mm, mm),
                )?;
                io[..n2].copy_from_slice(&ao.1[x * n2..(x + 1) * n2]);
                io = turn_read!(gpu.stream().upload(&mut ao_dev, io)?)?;
                to_mo(
                    gpu,
                    &part(&ao_dev, 0, n2),
                    &mut half,
                    1.0,
                    &mut part_mut(&mut h1, x * mm, mm),
                )?;
            }
            // M^x = Ŝ + Ŝᵀ, Ŝ M¹'s slab k at the rows of atom A's functions,
            // its transpose's columns copied from M¹_kᵀ.
            gpu.stream().zero(&mut mu)?;
            for (atom, f) in functions.iter().enumerate() {
                if f.is_empty() {
                    continue;
                }
                for k in 0..3 {
                    let x = 3 * atom + k;
                    let slab_k = part(&m1, k * q2, q2);
                    gpu.geam(
                        OP_T, OP_N, qi, qi, 1.0, &slab_k, qi, 0.0, &slab_k, qi, &mut sq_c, qi,
                    )?;
                    gpu.stream().zero(&mut sq_a)?;
                    gpu.stream().copy_device(
                        &mut part_mut(&mut sq_a, q * f.start, q * f.len()),
                        &part(&sq_c, q * f.start, q * f.len()),
                    )?;
                    let mut mu_x = part_mut(&mut mu, x * q2, q2);
                    gpu.geam(
                        OP_N, OP_T, qi, qi, 1.0, &sq_a, qi, 1.0, &sq_a, qi, &mut mu_x, qi,
                    )?;
                    fb_recipes::trsm(
                        gpu, LEFT, LOWER, OP_N, NON_UNIT, qi, qi, -0.5, &factor, qi, &mut mu_x, qi,
                    )?;
                    fb_recipes::trsm(
                        gpu, RIGHT, LOWER, OP_T, NON_UNIT, qi, qi, 1.0, &factor, qi, &mut mu_x, qi,
                    )?;
                }
            }
        }

        // 2. B over every MO pair up to gpu0; G = Λ Bᵀ over the pairs and
        //    its symmetric part.
        manager.transform(dims, bases.0, held, (c, m), (c, m), (None, &mut io[..qmm]))?;
        {
            let gpu = held.gpu(GPU0);
            io = turn_read!(gpu.stream().upload(&mut b, io)?)?;
            gpu.gemm(
                OP_N, OP_T, qi, qi, mmi, 1.0, &lambda, qi, &b, qi, 0.0, &mut g, qi,
            )?;
            gpu.geam(OP_N, OP_T, qi, qi, 0.5, &g, qi, 0.5, &g, qi, &mut gs, qi)?;
        }

        // 3. The walk, one run of every atom: every W^x into its stack.
        manager.transform_derivative(
            dims,
            bases,
            held,
            records,
            0..atoms,
            (c, m),
            (c, m),
            m1,
            (&mut w, atoms),
            |_, _, _| Ok(()),
        )?;

        let gpu = held.gpu(GPU0);
        // 4. N^z and V^z into their stacks, then U^z = W^z − μ^z B in place.
        for z in 0..nx {
            let (mut n_z, mut v_z) = (
                part_mut(&mut n_st, z * mm, mm),
                part_mut(&mut v_st, z * mm, mm),
            );
            let (tau_z, h1_z) = (part(&tau, z * mm, mm), part(&h1, z * mm, mm));
            pair_sum(
                gpu,
                dims_qm,
                (&lambda, &part(&w, z * qmm, qmm)),
                (1.0, 0.0),
                &mut n_z,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &h_bar, mi, &h1_z, mi, 1.0, &mut n_z, mi,
            )?;
            left_times(gpu, dims_qm, (&tau_z, &b), (1.0, 0.0), &mut yb)?;
            pair_sum(gpu, dims_qm, (&lambda, &yb), (1.0, 0.0), &mut v_z)?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &tau_z, mi, &h_mo, mi, 0.0, &mut wk, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &h_bar, mi, &wk, mi, 1.0, &mut v_z, mi,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                qi,
                mmi,
                qi,
                -1.0,
                &part(&mu, z * q2, q2),
                qi,
                &b,
                qi,
                1.0,
                &mut part_mut(&mut w, z * qmm, qmm),
                qi,
            )?;
        }

        // 5. Each single z: its store, its AO forms, its metric weight and
        //    its pairs' Gram matrices into block z of the split accumulator.
        gpu.stream().zero(&mut split)?;
        for z in 0..nx {
            let (tau_z, mu_z) = (part(&tau, z * mm, mm), part(&mu, z * q2, q2));
            let u_z = part(&w, z * qmm, qmm);
            // Λ^z, and the store L⁻ᵀ (Λ^z + 2 τ^z Λ), down.
            gpu.gemm(
                OP_N, OP_N, qi, mmi, qi, 1.0, &mu_z, qi, &lambda, qi, 0.0, &mut lz, qi,
            )?;
            gpu.stream().copy_device(&mut yb, &lz)?;
            left_times(gpu, dims_qm, (&tau_z, &lambda), (2.0, 1.0), &mut yb)?;
            fb_recipes::trsm(
                gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, mmi, 1.0, &factor, qi, &mut yb, qi,
            )?;
            io = turn_read!(gpu.stream().download(io, &yb)?)?;
            stores[z * qmm..(z + 1) * qmm].copy_from_slice(&io[..qmm]);

            // H̃^z = Λ (U^z + 2 τ^z B)ᵀ, its symmetric part kept in sq_c;
            // the weight L⁻ᵀ (−½ sym H̃^z − (3/2) sym(Gs μ^z)) L⁻¹.
            gpu.gemm(
                OP_N, OP_T, qi, qi, mmi, 1.0, &lambda, qi, &u_z, qi, 0.0, &mut sq_a, qi,
            )?;
            left_times(gpu, dims_qm, (&tau_z, &b), (1.0, 0.0), &mut yb)?;
            gpu.gemm(
                OP_N, OP_T, qi, qi, mmi, 2.0, &lambda, qi, &yb, qi, 1.0, &mut sq_a, qi,
            )?;
            gpu.geam(
                OP_N, OP_T, qi, qi, 0.5, &sq_a, qi, 0.5, &sq_a, qi, &mut sq_c, qi,
            )?;
            gpu.gemm(
                OP_N, OP_N, qi, qi, qi, 1.0, &gs, qi, &mu_z, qi, 0.0, &mut sq_a, qi,
            )?;
            gpu.geam(
                OP_N, OP_T, qi, qi, -0.75, &sq_a, qi, -0.75, &sq_a, qi, &mut sq_b, qi,
            )?;
            let mut weight = part_mut(&mut q_w, z * q2, q2);
            gpu.geam(
                OP_N,
                OP_N,
                qi,
                qi,
                1.0,
                &sq_b,
                qi,
                -0.5,
                &sq_c,
                qi,
                &mut weight,
                qi,
            )?;
            between_factor(gpu, q, &factor, 1.0, &mut weight)?;

            // Ŵ^z; the overlap weight −½ C Ŵ^z Cᵀ − (3/2) C sym(Xs τ^z) Cᵀ;
            // the density C (τ^z h̄ + h̄ τ^z) Cᵀ.
            gpu.geam(
                OP_N,
                OP_N,
                mi,
                mi,
                1.0,
                &part(&n_st, z * mm, mm),
                mi,
                1.0,
                &part(&v_st, z * mm, mm),
                mi,
                &mut wk,
                mi,
            )?;
            gpu.geam(OP_N, OP_T, mi, mi, 1.0, &wk, mi, 1.0, &wk, mi, &mut wk2, mi)?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &xs, mi, &tau_z, mi, 0.0, &mut wk, mi,
            )?;
            gpu.geam(
                OP_N, OP_T, mi, mi, -0.75, &wk, mi, -0.75, &wk, mi, &mut wk3, mi,
            )?;
            gpu.geam(
                OP_N, OP_N, mi, mi, 1.0, &wk3, mi, -0.5, &wk2, mi, &mut wk, mi,
            )?;
            to_ao(
                gpu,
                (n, m),
                (&c, &wk),
                &mut half,
                &mut part_mut(&mut ao_w, z * n2, n2),
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, mi, mi, 1.0, &tau_z, mi, &h_bar, mi, 0.0, &mut wk, mi,
            )?;
            gpu.geam(OP_N, OP_T, mi, mi, 1.0, &wk, mi, 1.0, &wk, mi, &mut wk3, mi)?;
            to_ao(
                gpu,
                (n, m),
                (&c, &wk3),
                &mut half,
                &mut part_mut(&mut ao_d, z * n2, n2),
            )?;

            // 3 ⟨τ^x, Ŵ^z τ^y⟩.
            let mut block = part_mut(&mut split, z * nxx, nxx);
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                mi * nxi,
                mi,
                1.0,
                &wk2,
                mi,
                &tau,
                mi,
                0.0,
                &mut sa,
                mi,
            )?;
            gpu.gemm(
                OP_T, OP_N, nxi, nxi, mmi, 3.0, &tau, mmi, &sa, mmi, 1.0, &mut block, nxi,
            )?;

            // Every y: Σ Λ τ^y U^z + h̄ τ^y h1^z, Σ Λ^z U^y and Σ Λ^z τ^y B
            // into the three stacks; 3 ⟨μ^x, sym(H̃^z) μ^y⟩ at once.
            for y in 0..nx {
                let tau_y = part(&tau, y * mm, mm);
                let (mut sa_y, mut sb_y, mut sc_y) = (
                    part_mut(&mut sa, y * mm, mm),
                    part_mut(&mut sb, y * mm, mm),
                    part_mut(&mut sc, y * mm, mm),
                );
                left_times(gpu, dims_qm, (&tau_y, &u_z), (1.0, 0.0), &mut yb)?;
                pair_sum(gpu, dims_qm, (&lambda, &yb), (1.0, 0.0), &mut sa_y)?;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    mi,
                    mi,
                    mi,
                    1.0,
                    &tau_y,
                    mi,
                    &part(&h1, z * mm, mm),
                    mi,
                    0.0,
                    &mut wk,
                    mi,
                )?;
                gpu.gemm(
                    OP_N, OP_N, mi, mi, mi, 1.0, &h_bar, mi, &wk, mi, 1.0, &mut sa_y, mi,
                )?;
                pair_sum(
                    gpu,
                    dims_qm,
                    (&lz, &part(&w, y * qmm, qmm)),
                    (1.0, 0.0),
                    &mut sb_y,
                )?;
                left_times(gpu, dims_qm, (&tau_y, &b), (1.0, 0.0), &mut yb)?;
                pair_sum(gpu, dims_qm, (&lz, &yb), (1.0, 0.0), &mut sc_y)?;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    qi,
                    qi,
                    qi,
                    1.0,
                    &sq_c,
                    qi,
                    &part(&mu, y * q2, q2),
                    qi,
                    0.0,
                    &mut sq_b,
                    qi,
                )?;
                gpu.gemv(
                    OP_T,
                    q2i,
                    nxi,
                    3.0,
                    &mu,
                    q2i,
                    &sq_b,
                    1.0,
                    &mut part_mut(&mut block, y * nx, nx),
                )?;
            }
            // 2 ⟨τ^x, ·⟩ over the first and third stacks, the second's at
            // both orders.
            for (stack, at_y) in [(&sa, false), (&sb, false), (&sb, true), (&sc, false)] {
                if at_y {
                    gpu.gemm(
                        OP_T, OP_N, nxi, nxi, mmi, 2.0, stack, mmi, &tau, mmi, 1.0, &mut block, nxi,
                    )?;
                } else {
                    gpu.gemm(
                        OP_T, OP_N, nxi, nxi, mmi, 2.0, &tau, mmi, stack, mmi, 1.0, &mut block, nxi,
                    )?;
                }
            }
        }

        // 6. The orderings: (5/2) ⟨μ^z, Gs μ^x μ^y⟩ and (5/2) ⟨τ^z, Xs τ^x
        //    τ^y⟩ at `(x 3 n_atom + y) 3 n_atom + z`.
        gpu.stream().zero(&mut perm)?;
        for x in 0..nx {
            let mut block = part_mut(&mut perm, x * nxx, nxx);
            gpu.gemm(
                OP_N,
                OP_N,
                qi,
                qi,
                qi,
                1.0,
                &gs,
                qi,
                &part(&mu, x * q2, q2),
                qi,
                0.0,
                &mut sq_a,
                qi,
            )?;
            for y in 0..nx {
                gpu.gemm(
                    OP_N,
                    OP_N,
                    qi,
                    qi,
                    qi,
                    1.0,
                    &sq_a,
                    qi,
                    &part(&mu, y * q2, q2),
                    qi,
                    0.0,
                    &mut sq_b,
                    qi,
                )?;
                gpu.gemv(
                    OP_T,
                    q2i,
                    nxi,
                    2.5,
                    &mu,
                    q2i,
                    &sq_b,
                    0.0,
                    &mut part_mut(&mut block, y * nx, nx),
                )?;
            }
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                mi,
                mi,
                1.0,
                &xs,
                mi,
                &part(&tau, x * mm, mm),
                mi,
                0.0,
                &mut wk,
                mi,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                mi * nxi,
                mi,
                1.0,
                &wk,
                mi,
                &tau,
                mi,
                0.0,
                &mut sa,
                mi,
            )?;
            gpu.gemm(
                OP_T, OP_N, nxi, nxi, mmi, 2.5, &tau, mmi, &sa, mmi, 1.0, &mut block, nxi,
            )?;
        }

        // 7. The single tensor's forms, C h̄ Cᵀ, −½ C Xs Cᵀ and
        //    −½ L⁻ᵀ Gs L⁻¹, and the cubic's store L⁻ᵀ Λ; everything down.
        let mut io = down(gpu, io, &split, split_host)?;
        io = down(gpu, io, &perm, perm_host)?;
        io = down(gpu, io, &ao_d, densities)?;
        io = down(gpu, io, &ao_w, weights)?;
        io = down(gpu, io, &q_w, metric_weights)?;
        to_ao(gpu, (n, m), (&c, &h_bar), &mut half, &mut ao_dev)?;
        io = down(gpu, io, &ao_dev, density)?;
        gpu.geam(OP_N, OP_N, mi, mi, -0.5, &xs, mi, 0.0, &xs, mi, &mut wk, mi)?;
        to_ao(gpu, (n, m), (&c, &wk), &mut half, &mut ao_dev)?;
        io = down(gpu, io, &ao_dev, weight)?;
        gpu.stream().copy_device(&mut sq_a, &gs)?;
        between_factor(gpu, q, &factor, -0.5, &mut sq_a)?;
        io = down(gpu, io, &sq_a, w0)?;
        gpu.stream().copy_device(&mut yb, &lambda)?;
        fb_recipes::trsm(
            gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, mmi, 1.0, &factor, qi, &mut yb, qi,
        )?;
        io = down(gpu, io, &yb, store)?;
        gpu.stream().zero(&mut ao_dev)?;
        *h_io = Some(io);

        // 8. ⟨Λ, U^xyz⟩ at one zero Coulomb pair; the pairs' Hessian pass
        //    over the run of stores.
        zero.fill(0.0);
        manager.cubic(
            dims,
            bases,
            held,
            cubic,
            &[(&*zero, part(&ao_dev, 0, n2))],
            Store::new(&*store, c, c, 0.5),
            CubicInto {
                three_center: &mut *into,
                exchange: None,
                hessian: None,
            },
        )?;
        let stores = &*stores;
        let run: Vec<_> = (0..nx)
            .map(|z| {
                (
                    Store::new(&stores[z * qmm..(z + 1) * qmm], c, c, 0.5),
                    &[][..],
                )
            })
            .collect();
        manager.hessian_run(dims, bases, held, hessian, &run, (&mut *pairs, None))?;

        // 9. On the host: the single tensor's integrals; every single z's
        //    pair integrals onto the split accumulator, symmetrized in the
        //    pair, summed over the splits; the orderings' six.
        host_cubics(
            (bases.0, bases.1, molecule),
            (&*density, &*weight, &*w0),
            cubic_work,
            into,
        );
        let charges = point_charges(molecule);
        metric_second_into(bases.1, metric_weights, metric_pairs);
        let t = split_host;
        for z in 0..nx {
            let d_z = &densities[z * n2..(z + 1) * n2];
            let terms = [
                kinetic_hessian(bases.0, d_z),
                potential_en_hessian(bases.0, &charges, d_z),
                overlap_hessian(bases.0, &weights[z * n2..(z + 1) * n2]),
            ];
            let block = &mut t[z * nxx..(z + 1) * nxx];
            for (at, v) in block.iter_mut().enumerate() {
                *v += pairs[z * nxx + at]
                    + metric_pairs[z * nxx + at]
                    + terms.iter().map(|t| t[at]).sum::<f64>();
            }
            for x in 0..nx {
                for y in 0..x {
                    let mean = 0.5 * (block[x * nx + y] + block[y * nx + x]);
                    block[x * nx + y] = mean;
                    block[y * nx + x] = mean;
                }
            }
        }
        sum_splits(nx, t);
        let at = |a: usize, b: usize, c: usize| (a * nx + b) * nx + c;
        for x in 0..nx {
            for y in 0..nx {
                for z in 0..nx {
                    let orderings = perm_host[at(x, y, z)]
                        + perm_host[at(x, z, y)]
                        + perm_host[at(y, x, z)]
                        + perm_host[at(y, z, x)]
                        + perm_host[at(z, x, y)]
                        + perm_host[at(z, y, x)];
                    into[at(x, y, z)] += t[at(x, y, z)] + orderings;
                }
            }
        }
        Ok(())
    }
}
