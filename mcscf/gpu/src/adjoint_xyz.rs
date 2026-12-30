//! Computes the DF third derivative at an MO adjoint, k = 3 of the NEVPT2
//! cubic (`docs/nevpt2_cubic.md`, "The correlation energy's third
//! derivative"), over the SCF's `EriManager`.
//!
//! It has no kernel of its own. For a fixed symmetric MO adjoint (h̄, Λ),
//! [`MoAdjoint`]'s shapes,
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
//! **What it holds**, on gpu0: B, Λ and two more `n_aux n_mo²` blocks,
//! every coordinate's W^x (the walk's one run of every atom), the μ stack
//! `3 n_atom n_aux²`, five `3 n_atom n_mo²` stacks (τ, h1, N, V and three
//! of work, eight in all), two `3 n_atom n_ao²` stacks of AO forms and one
//! `3 n_atom n_aux²` of metric weights, the metric's factor, G, Gs and
//! three `n_aux²` scratches, six `n_mo²` matrices, an `n_ao × n_mo`
//! product, an `n_ao²` and two `(3 n_atom)³` accumulators; pinned, one
//! end for every copy. On the host the run of stores, `3 n_atom n_aux
//! n_mo²`, and the host terms' work.

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
#[cfg(doc)]
use fb_integrals::df_eri::sum_splits;
use fb_integrals::df_eri::{Columns, EriDims, EriManager, Past, ResidentScratch};

#[cfg(doc)]
use crate::gradient::MoAdjoint;

mod build;

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;

/// The dimensions a layout is for: `n_ao`, `n_mo`, `n_aux` and the atoms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    q: usize,
    atoms: usize,
}

/// Holds the layout of the tenants [`Tenants::build`] lays in the caller's
/// step scratch.
///
/// On every GPU first the Hessian pass's resident scratch
/// ([`EriManager::hessian_scratch`] at no Coulomb pair), then the cubic
/// pass's ([`EriManager::cubic_scratch`] at one); on gpu0 then the walk's
/// records ([`EriManager::transform_derivative_scratch`]) and past them its
/// own (the module's "What it holds").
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
            [0, 1].map(|pairs| {
                EriManager::three_center_least(dims, aux, Columns::new(n_mo, n_mo), pairs, n_gpus)
            })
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
        EriManager::three_center_fits(dims, aux, Columns::new(n_mo, n_mo), 0, n_gpus, mem_per_gpu)?;
        EriManager::three_center_fits(dims, aux, Columns::new(n_mo, n_mo), 1, n_gpus, mem_per_gpu)
    }

    /// The layout for `n_atom` atoms at `n_mo` orbitals of the manager of
    /// `dims`.
    #[must_use]
    pub fn new(dims: &EriDims, n_atom: usize, n_mo: usize) -> Self {
        let (n, q, m) = (dims.n_ao, dims.n_aux, n_mo);
        let (mm, x) = (m * m, 3 * n_atom);
        let hessian = EriManager::hessian_scratch(dims, n_atom, 0, Past::NONE);
        let cubic = EriManager::cubic_scratch(dims, n_atom, 1, hessian.into());
        let records = EriManager::transform_derivative_scratch(dims, cubic.into());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(records.0);
        let _: Span<u8> = pinned.span(records.1);
        let io = [q * mm, x * n * n, x * q * q, x * x * x]
            .into_iter()
            .max()
            .unwrap_or(0);
        let mut spans = Self {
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
            hessian: ResidentScratch::new(scratch, Past::NONE),
            cubic: ResidentScratch::new(scratch, self.cubic_past.into()),
            records: ResidentScratch::new(scratch, self.records_past.into()),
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
