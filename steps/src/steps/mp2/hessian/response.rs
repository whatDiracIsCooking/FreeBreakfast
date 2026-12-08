//! The DF-MP2 Hessian's response part (`docs/mp2_hessian.md`, "The
//! Hessian"): `mp2_hessian_response`, the eight terms the orbitals'
//! first-order response gives, over every pair of nuclear coordinates and
//! against the field. This module is private, so rustdoc publishes no page
//! for this header; the spec is on [`Mp2HessianResponseStep`]'s page.
//!
//! `calculation = "mp2_hessian"` plans it ([`planned`]); it demands its
//! two calls' least of the `eri` step, which makes the ERI buffer at it.
//!
//! **Its files** (`docs/step_files.md`, "Files"): `mp2_response_hessian.npy`,
//! the terms, `8 × 3 n_atom × 3 n_atom` in C order, and
//! `mp2_response_field.npy`, the field's, `8 × (3 n_atom + 3) × 3`.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Budget, DeviceScratch, HeapSlab, Kind, Layout, Lease, PinnedScratch, Span,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriManager, ResidentScratch};
use fb_integrals_host::df_metric_hessian::metric_first_gather;

use super::amplitudes::Mp2HessianAmplitudesStep;
use super::{dim, dot, dot_rows, fock_block, orbital_response, planned, response_atoms};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::EriStep;
use crate::steps::hessian_response::{DIPOLE, HessianResponseStep};
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::mp2::gradient::{Mp2DensityStep, Mp2ResponseStep};
use crate::steps::mp2::orbitals;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, OP_N, OP_T, aux_basis, lock_eri_and_every_gpu};

/// The response part's terms' names, as [`Mp2HessianResponseOutput::terms`] orders them.
const RESPONSE_TERMS: [&str; 8] = [
    "first_order_y",
    "first_order_fock",
    "energies_and_w",
    "skeleton_fock",
    "derivative_jk_p",
    "store_of_gamma",
    "rotated_gamma",
    "response_densities",
];

/// The step's file, the terms `8 × 3 n_atom × 3 n_atom` in C order.
const RESPONSE_FILE: &str = "mp2_response_hessian.npy";
/// The field's file, its terms `8 × (3 n_atom + 3) × 3` in C order.
const RESPONSE_FIELD_FILE: &str = "mp2_response_field.npy";

/// The `mp2_hessian_response` step: all-GPU under the manager's lock,
/// reading the manager, the SCF, the overlap, `hessian_shell`'s
/// M¹, `hessian_response`'s U and whole stacks, Γ, the relaxed density, W
/// and `G(P_AO)` of `mp2_response`, and `mp2_hessian_amplitudes`'
/// first-order stacks. It solves no linear system.
///
/// With x and y nuclear coordinates `3 A + k`, U^x over every orbital pair
/// (as `mp2_hessian_amplitudes` forms it), `δ^x X = U^x X + X U^xᵀ`,
/// `δ^xy X = U^x X U^yᵀ + U^y X U^xᵀ`, D = 2·1_occ, P the relaxed
/// density's correction and D̄ = D + P in the MO basis, W the
/// energy-weighted density, E = diag ε, the part is
/// (`docs/mp2_hessian.md`, "The Hessian"):
///
/// ```text
/// first_order_y        4 Y^(x)·[U^y]_{:,act+vir}
/// first_order_fock     P^(x)_ij·F̃^y_ij + P^(x)_ab·F̃^y_ab
/// energies_and_w       δ^xy D̄·E − δ^x W·S^y − δ^y W·S^x − δ^xy W·1
/// skeleton_fock        δ^y D̄·F^[x] + δ^x D̄·F^[y]
/// derivative_jk_p      δ^y D·G^[x](P) + δ^x D·G^[y](P)
/// store_of_gamma       4 U^x·Zns^y + 4 U^y·Zns^x
/// rotated_gamma        4 (K^x·U^y_v + K^y·U^x_v)
/// response_densities   δ^x D̄·G(D^y) + δ^y P·G(D^x) + δ^xy D·G(P)
/// ```
///
/// with S^y, the skeleton `F^[y]` and G(D^y) `hessian_response`'s stacks,
/// `F̃^y = F^[y] + G(D^y) + U^yᵀ E + E U^y`, `G^[x](P)` the fixed-orbital
/// derivative of `J − ½ K` over the fit at P, `Zns^y_rp = Σ_Q,q (L⁻¹
/// T^[y])_Q,rq Λns_Q,pq` the store of Γ alone against the derivative
/// integrals with one orbital index open, `Λns` Γ on the `ia` and `ai`
/// blocks, and Y^(x), K^x and P^(x) `mp2_hessian_amplitudes`'. The part is
/// not symmetric alone; with the amplitudes' part it is.
///
/// The step makes three calls of the manager, then the products:
///
/// 1. `Zns`: [`EriManager::lambda_derivative`] over the store
///    `(L⁻ᵀ Γ, C_vir, C_act, 1)` with one Coulomb pair of zeros, L⁻ᵀ Γ by
///    [`EriManager::fit`] against a partner of zeros; each run's matrices carried to the MO basis on
///    gpu0, `Cᵀ Z (S C)`, the store's index a density's;
/// 2. `G^[x](P)`: one [`EriManager::jk_derivative`] at `P_AO = 2 L Rᵀ`,
///    `L = C` and `R = ½ C P`, every run's `Cᵀ (J − ½ K) C` on gpu0;
/// 3. for each coordinate, U^x up to gpu0 and `U^x D̄`, `U^x W`, `U^x P`
///    and `G(P) U^x` by gemms against the MO-basis densities, made there
///    once (`W_MO = (S C)ᵀ W (S C)`, `G(P)_MO = Cᵀ G(P_AO) C`);
/// 4. on the host, each element the sum of the terms' traces of two
///    `n_mo²` matrices, the factor 2 of `δ^x X·M = 2 (U^x X)·M` and
///    `δ^xy X·M = 2 (U^x X)·(M U^y)` (X and M symmetric) taken in.
///
/// **The field's column** (`docs/mp2_hessian.md`, "The dipole
/// derivative", "The polarizability"): the same eight terms at y a field
/// component F_c, the second perturbation, whose U^F, `F^[F] = μ_c` and
/// G(D^F) are `hessian_response`'s ([`HessianResponseOutput::field`]), K^F
/// `mp2_hessian_amplitudes`', and `S^[F]`, `Zns^F` and `G^[F](P)` zero;
/// x a nuclear coordinate, or a field component F_d with its own Y^(F),
/// P^(F)_ij and P^(F)_ab from `mp2_hessian_amplitudes`. Step 3 runs over
/// the field's three columns after the coordinates', and the terms'
/// `(3 n_atom + 3) × 3` are [`Mp2HessianResponseOutput::field`]'s.
///
/// [`HessianResponseOutput::field`]: crate::HessianResponseOutput::field
#[derive(Clone, Copy)]
pub struct Mp2HessianResponseStep;

/// The response part's terms and their sum on the host, each
/// `3 n_atom × 3 n_atom`, element `(x, y)` at `x 3 n_atom + y`; and the
/// per-coordinate stacks the products read.
pub struct Mp2HessianResponseOutput {
    terms: HeapSlab<f64>,
    total: HeapSlab<f64>,
    /// [`Mp2HessianResponseOutput::field`] by term, `8 × (3 n_atom + 3) ×
    /// 3`, and their sum.
    field_terms: HeapSlab<f64>,
    field: HeapSlab<f64>,
    /// U^x, `U^x D̄`, `U^x W`, `U^x P` and `G(P) U^x`, `n_mo² × (3 n_atom +
    /// 3)` each, the field's three columns last; Zns^x and `G^[x](P)`,
    /// `n_mo² × 3 n_atom` each, a field's being zero.
    stacks: [HeapSlab<f64>; 7],
    /// F̃^x's active and virtual blocks, `(n_act² + n_vir²) × (3 n_atom +
    /// 3)`.
    fock: HeapSlab<f64>,
    /// `L⁻ᵀ Γ`, `n_aux n_act n_vir`, and the fit's partner of zeros and its
    /// weight, unread.
    c_gamma: HeapSlab<f64>,
    zeros: HeapSlab<f64>,
    omega: HeapSlab<f64>,
    /// The run width of the two derivative calls.
    atoms: usize,
}

impl Mp2HessianResponseOutput {
    /// The response part, the terms' sum: not symmetric alone.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Each term by name: `first_order_y`, `first_order_fock`,
    /// `energies_and_w`, `skeleton_fock`, `derivative_jk_p`,
    /// `store_of_gamma`, `rotated_gamma` and `response_densities`.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len().max(1);
        RESPONSE_TERMS.into_iter().zip(self.terms.chunks_exact(len))
    }

    /// The part with a field component F_c the second perturbation,
    /// `H_response(x, F_c)`, `(3 n_atom + 3) × 3` at `3 x + c`: below
    /// `3 n_atom` rows, x a nuclear coordinate, in e (`docs/mp2_hessian.md`,
    /// "The dipole derivative"); the last three, x the field component F_d,
    /// in bohr³ ("The polarizability"). The amplitudes' part with the field
    /// second is zero. The terms' sum as [`Self::terms`] name them, at the
    /// field's U^F, `F^[F] = μ_c`, G(D^F), K^F and its own Y^(F), P^(F)_ij
    /// and P^(F)_ab, and a zero S, Zns and `G^[F](P)`.
    #[must_use]
    pub fn field(&self) -> &[f64] {
        &self.field
    }
}

/// One perturbation's matrices the terms read, `n_mo²` each but the
/// noted: a nuclear coordinate's, or a field component's, whose S^[F],
/// Zns^F and `G^[F](P)` are zero (`None`).
struct Column<'a> {
    u: &'a [f64],
    ud: &'a [f64],
    uw: &'a [f64],
    up: &'a [f64],
    gu: &'a [f64],
    f: &'a [f64],
    gd: &'a [f64],
    s: Option<&'a [f64]>,
    zns: Option<&'a [f64]>,
    gp: Option<&'a [f64]>,
    /// K, `n_mo n_vir`.
    k: &'a [f64],
    /// F̃'s active and virtual blocks, `n_act²` and `n_vir²`.
    ft: (&'a [f64], &'a [f64]),
}

/// The first perturbation's own first-order quantities, a nuclear
/// coordinate's or a field component's: Y^(x), P^(x)_ij and P^(x)_ab.
type Own<'a> = (&'a [f64], &'a [f64], &'a [f64]);

/// The eight terms of the response part at `(x, y)` (the step's doc), at
/// `(n_mo, n_occ, n_frozen)` and the orbital energies: x's matrices and
/// its own first-order Y, P^(x)_ij and P^(x)_ab, and y's. A `None` of
/// either is a zero matrix's trace.
fn element(
    (n, o, nf): (usize, usize, usize),
    eps: &[f64],
    (x, (y_x, pij_x, pab_x)): (&Column<'_>, Own<'_>),
    y: &Column<'_>,
) -> [f64; 8] {
    let opt = |a: &[f64], b: Option<&[f64]>| b.map_or(0.0, |b| dot(a, b));
    let no = n * o;
    [
        4.0 * dot(y_x, &y.u[n * nf..]),
        dot(pij_x, y.ft.0) + dot(pab_x, y.ft.1),
        2.0 * dot_rows(n, eps, x.ud, y.u)
            - 2.0 * opt(x.uw, y.s)
            - 2.0 * opt(y.uw, x.s)
            - 2.0 * dot(x.uw, y.u),
        2.0 * dot(y.ud, x.f) + 2.0 * dot(x.ud, y.f),
        4.0 * opt(&y.u[..no], x.gp.map(|g| &g[..no]))
            + 4.0 * opt(&x.u[..no], y.gp.map(|g| &g[..no])),
        4.0 * opt(x.u, y.zns) + 4.0 * opt(y.u, x.zns),
        4.0 * dot(x.k, &y.u[no..]) + 4.0 * dot(y.k, &x.u[no..]),
        2.0 * dot(x.ud, y.gd) + 2.0 * dot(y.up, x.gd) + 4.0 * dot(&x.u[..no], &y.gu[..no]),
    ]
}

/// The step's scratch on gpu0, one layout for `mem_budget`'s declaration
/// and `run`'s carving: `lambda_derivative`'s records at the start of
/// each kind ([`EriManager::gradient_scratch`]), then the fit's
/// ([`EriManager::fit_scratch`]) and the derivative J/K's
/// ([`EriManager::transform_derivative_scratch`]); then M¹, `R = ½ C P`, `S C`, four
/// MO-basis matrices (D̄, W, P, `G(P)`), U^x, a matrix of work and the
/// four products, a run's `3 s` slabs and their MO images; pinned, the
/// host ends of what goes up and comes down. On every other GPU the fit's
/// alone, at the same place.
struct ResponseTenants {
    device: Layout,
    pinned: Layout,
    /// The `past` of `lambda_derivative`'s records and of the fit's.
    records: (usize, usize),
    fit: (usize, usize),
    m1: Span<f64>,
    r: Span<f64>,
    sc: Span<f64>,
    mats: Span<f64>,
    u: Span<f64>,
    work: Span<f64>,
    products: Span<f64>,
    slab: Span<f64>,
    mo: Span<f64>,
    h_m1: Span<f64>,
    h_mats: Span<f64>,
    h_u: Span<f64>,
    h_products: Span<f64>,
    h_mo: Span<f64>,
}

/// The layout at `dims` and runs of `s` atoms.
fn response_tenants(dims: &Dims, s: usize) -> ResponseTenants {
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let n2 = n * n;
    let records = EriManager::gradient_scratch(&dims.eri, dims.n_atom);
    let fit = EriManager::fit_scratch(&dims.eri, records);
    let jk = EriManager::transform_derivative_scratch(&dims.eri, fit);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(jk.0);
    let _: Span<u8> = pinned.span(jk.1);
    ResponseTenants {
        records,
        fit,
        m1: device.span(3 * q * q),
        r: device.span(n2),
        sc: device.span(n2),
        mats: device.span(4 * n2),
        u: device.span(n2),
        work: device.span(n2),
        products: device.span(4 * n2),
        slab: device.span(3 * s * n2),
        mo: device.span(3 * s * n2),
        h_m1: pinned.span(3 * q * q),
        h_mats: pinned.span(4 * n2),
        h_u: pinned.span(n2),
        h_products: pinned.span(4 * n2),
        h_mo: pinned.span(3 * s * n2),
        device,
        pinned,
    }
}

/// `out += scale Aᵀ X B` on gpu0 for each of `count` `n × n` matrices of
/// `x`, `(A, B)` the factors `(c, right)`, through `work`: two gemms a
/// matrix.
fn to_mo(
    gpu: &GpuResources,
    n: usize,
    (c, right): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (x, count): (Part<'_, f64>, usize),
    work: &mut DeviceScratch<'_, f64>,
    out: &mut DeviceScratch<'_, f64>,
    scale: f64,
) -> Status {
    let dn = dim(n)?;
    let n2 = n * n;
    for k in 0..count {
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            dn,
            dn,
            1.0,
            &part(&x, k * n2, n2),
            dn,
            right,
            dn,
            0.0,
            work,
            dn,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            dn,
            dn,
            dn,
            scale,
            c,
            dn,
            &*work,
            dn,
            1.0,
            &mut part_mut(out, k * n2, n2),
            dn,
        )?;
    }
    Ok(())
}

impl Step<MainBus> for Mp2HessianResponseStep {
    const NAME: &'static str = "mp2_hessian_response";
    type Output = Mp2HessianResponseOutput;
    type Reads = (
        EriStep,
        ScfStep,
        OverlapStep,
        HessianShellStep,
        HessianResponseStep,
        Mp2DensityStep,
        Mp2ResponseStep,
        Mp2HessianAmplitudesStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Mp2HessianResponseOutput> {
        &bus.mp2_hessian_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least of the ERI buffer: the store of Γ against the
    /// derivative integrals, its fit, and the derivative J/K at P; and of
    /// `hessian_response` its whole stacks and a tighter tolerance.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let d = &shared.dims;
        let (Some((_, a, v)), Some(aux), Ok(())) = (
            orbitals(&shared.config, d),
            &shared.aux,
            EriManager::derivatives_reach(&d.eri),
        ) else {
            return;
        };
        let fit = 2 * d.eri.n_aux * size_of::<f64>();
        let (device, pinned) = [
            EriManager::lambda_derivative_least(&d.eri, aux, (a, v), 1),
            (fit, fit),
            EriManager::jk_derivative_least(&d.eri, aux, 2, 1),
        ]
        .into_iter()
        .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
        on.request(HessianResponseStep, super::REQUEST);
    }

    /// On the heap the terms and their sum, `8 (3 n_atom)²` doubles, the seven
    /// stacks, `7 n_mo² 3 n_atom` and the field's three columns of the first
    /// five, `15 n_mo²`, F̃'s two blocks, `(n_act² + n_vir²) (3 n_atom + 3)`,
    /// the field's terms and their sum, `9 · 3 (3 n_atom + 3)`, `L⁻ᵀ Γ` and the
    /// fit's partner, `n_aux n_act n_vir` each, and its weight, `n_aux²`; on
    /// gpu0 the tenants of `ResponseTenants`, the run `s` `hessian_response`'s
    /// atom batch. The manager's lock and every GPU's; the two derivative
    /// calls' batches are tenants of the ERI buffer, which the `eri` step makes
    /// at the least this step demands of it.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or `[eri]`, under a calculation other
    /// than `"mp2_hessian"`, or with `mp2_response` loaded, which keeps no
    /// `G(P_AO)`. `Unsupported`: a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]); a set `[eri] mem_per_gpu` under a
    /// call's least ([`EriManager::lambda_derivative_fits`],
    /// [`EriManager::jk_derivative_fits`]).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2HessianResponseOutput> {
        let config = &shared.config;
        let dims = &shared.dims;
        let (_, a, v) = orbitals(config, dims)
            .ok_or_else(|| Error::config(format!("the {} step runs with [mp2]", Self::NAME)))?;
        if !planned(config) {
            return Err(Error::config(format!(
                "the {} step runs under calculation = \"mp2_hessian\"",
                Self::NAME
            )));
        }
        if config.loads(Mp2ResponseStep::NAME) {
            return Err(Error::config(format!(
                "[mp2_response] load = true: the {} step reads G(P_AO), which a loaded \
                 mp2_response does not keep",
                Self::NAME
            )));
        }
        let aux = aux_basis::<Self>(shared)?;
        let eri = config.options::<EriStep>();
        let (n, x) = (dims.n_ao, 3 * dims.n_atom);
        EriManager::derivatives_reach(&dims.eri)?;
        EriManager::lambda_derivative_fits(&dims.eri, aux, (a, v), 1, eri.mem_per_gpu)?;
        if !EriManager::jk_derivative_fits(&dims.eri, aux, eri.mem_per_gpu, 2, budget.gpus()) {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: the {} step's derivative J/K at P's two factors of {n} \
                 columns holds no run of one atom at one column of each; raise it",
                eri.mem_per_gpu
                    .map_or_else(|| "unset".to_owned(), |m| m.to_string()),
                Self::NAME
            )));
        }
        let s = response_atoms(shared, budget.gpus());
        let t = response_tenants(dims, s);
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        // The fit runs on every GPU, in the same place past the records.
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, t.fit.0);
            budget.scratch(gpu, Kind::Pinned, t.fit.1);
        }
        lock_eri_and_every_gpu(budget);
        Ok(Mp2HessianResponseOutput {
            terms: budget.heap(RESPONSE_TERMS.len() * x * x),
            total: budget.heap(x * x),
            field_terms: budget.heap(RESPONSE_TERMS.len() * (x + DIPOLE) * DIPOLE),
            field: budget.heap((x + DIPOLE) * DIPOLE),
            stacks: std::array::from_fn(|k| {
                budget.heap(n * n * (x + if k < 5 { DIPOLE } else { 0 }))
            }),
            fock: budget.heap((a * a + v * v) * (x + DIPOLE)),
            c_gamma: budget.heap(dims.eri.n_aux * a * v),
            zeros: budget.heap(dims.eri.n_aux * a * v),
            omega: budget.heap(dims.eri.n_aux * dims.eri.n_aux),
            atoms: s,
        })
    }

    /// The calls and products of the struct's doc. Or, loading, the
    /// step's file in their place.
    ///
    /// # Errors
    /// The manager's, a gemm's, a trsm's or a copy's failure. A file's
    /// `Io`.
    #[allow(
        clippy::too_many_lines,
        reason = "the calls and products, in their order"
    )]
    fn compute(
        out: &mut Mp2HessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let Some((nf, a, v)) = orbitals(&shared.config, dims) else {
            return Err(Error::config(format!(
                "the {} step runs with [mp2]",
                Self::NAME
            )));
        };
        let x_all = 3 * dims.n_atom;
        if shared.loads(Self::NAME) {
            let input = shared.config.input.as_ref().ok_or_else(|| {
                Error::config(format!("[{}] load = true with no input", Self::NAME))
            })?;
            let shape = [RESPONSE_TERMS.len(), x_all, x_all];
            fb_io::npy::read_npy_c_into(&input.join(RESPONSE_FILE), &shape, &mut out.terms)?;
            let shape = [RESPONSE_TERMS.len(), x_all + DIPOLE, DIPOLE];
            fb_io::npy::read_npy_c_into(
                &input.join(RESPONSE_FIELD_FILE),
                &shape,
                &mut out.field_terms,
            )?;
            return sum_and_write_response(out, shared);
        }
        let aux = aux_basis::<Self>(shared)?;
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        let n2 = n * n;
        let dn = dim(n)?;
        let scf = view.read(ScfStep);
        let overlap = view.read(OverlapStep);
        let shell = view.read(HessianShellStep);
        let response = view.read(HessianResponseStep);
        let density = view.read(Mp2DensityStep);
        let relaxed = view.read(Mp2ResponseStep);
        let amplitudes = view.read(Mp2HessianAmplitudesStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let eps = scf.epsilon();
        let c_device = scf.c_device();
        let c = part(c_device, 0, n2);
        let c_act = part(c_device, n * nf, n * a);
        let c_vir = part(c_device, n * o, n * v);
        let [s_stack, f_stack, g_stack] = response.stacks();
        let s = out.atoms;
        let t = response_tenants(dims, s);
        let mut m1 = scratch.device(GPU0, t.m1);
        let mut r = scratch.device(GPU0, t.r);
        let mut sc = scratch.device(GPU0, t.sc);
        let mut mats = scratch.device(GPU0, t.mats);
        let mut u = scratch.device(GPU0, t.u);
        let mut work = scratch.device(GPU0, t.work);
        let mut products = scratch.device(GPU0, t.products);
        let mut slab = scratch.device(GPU0, t.slab);
        let mut mo = scratch.device(GPU0, t.mo);
        let mut h_u = Some(scratch.pinned(GPU0, t.h_u));
        let mut h_products = Some(scratch.pinned(GPU0, t.h_products));
        let mut h_mo = Some(scratch.pinned(GPU0, t.h_mo));
        let [
            u_stack,
            ud_stack,
            uw_stack,
            up_stack,
            gu_stack,
            zns_stack,
            gp_stack,
        ] = &mut out.stacks;

        // The constants on gpu0: L⁻ᵀ Γ, M¹, R = ½ C P, and D̄, W, P and
        // G(P) in the MO basis.
        let stage = scope!("constants");
        let p_mo = relaxed.p_mo();
        let mut h_m1 = scratch.pinned(GPU0, t.h_m1);
        shared
            .host_pool()
            .install(|| metric_first_gather(aux, shell.metric_first(), &mut h_m1));
        // D̄, P, W_AO and G(P_AO), then W and G(P) carried to the MO basis
        // in their slots.
        let mut h_mats = scratch.pinned(GPU0, t.h_mats);
        {
            let (d_bar, rest) = h_mats.split_at_mut(n2);
            d_bar.copy_from_slice(p_mo);
            for i in 0..o {
                d_bar[i + n * i] += 2.0;
            }
            rest[..n2].copy_from_slice(relaxed.w_ao());
            rest[n2..2 * n2].copy_from_slice(p_mo);
            rest[2 * n2..].copy_from_slice(relaxed.g_ao());
        }
        {
            let gpu = held.gpu(GPU0);
            drop(gpu.stream().upload(&mut m1, h_m1)?);
            let up_mats = gpu.stream().upload(&mut products, h_mats)?;
            // D̄ and P as they are; S C, then W_MO = (S C)ᵀ W (S C) and
            // G(P)_MO = Cᵀ G(P_AO) C.
            gpu.stream()
                .copy_device(&mut part_mut(&mut mats, 0, n2), &part(&products, 0, n2))?;
            gpu.stream().copy_device(
                &mut part_mut(&mut mats, 2 * n2, n2),
                &part(&products, 2 * n2, n2),
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                dn,
                dn,
                dn,
                1.0,
                overlap.s(),
                dn,
                &c,
                dn,
                0.0,
                &mut sc,
                dn,
            )?;
            gpu.stream().zero(&mut mo)?;
            to_mo(
                gpu,
                n,
                (&sc, &sc),
                (part(&products, n2, n2), 1),
                &mut work,
                &mut mo,
                1.0,
            )?;
            gpu.stream()
                .copy_device(&mut part_mut(&mut mats, n2, n2), &part(&mo, 0, n2))?;
            gpu.stream().zero(&mut mo)?;
            to_mo(
                gpu,
                n,
                (&c, &c),
                (part(&products, 3 * n2, n2), 1),
                &mut work,
                &mut mo,
                1.0,
            )?;
            gpu.stream()
                .copy_device(&mut part_mut(&mut mats, 3 * n2, n2), &part(&mo, 0, n2))?;
            // R = ½ C P.
            gpu.gemm(
                OP_N,
                OP_N,
                dn,
                dn,
                dn,
                0.5,
                &c,
                dn,
                &part(&products, 2 * n2, n2),
                dn,
                0.0,
                &mut r,
                dn,
            )?;
            let _: PinnedScratch<'_, f64> = turn_read!(up_mats)?;
        }
        drop(stage);

        // 1. Zns: the store of Γ alone against the derivative integrals.
        let stage = scope!(info, "store of Γ against the derivative integrals");
        // L⁻ᵀ Γ by the fit, against a partner of zeros.
        let gamma = density.gamma();
        for i in 0..a {
            for b in 0..v {
                out.c_gamma[q * (i + a * b)..][..q].copy_from_slice(&gamma[q * (b + v * i)..][..q]);
            }
        }
        out.zeros.fill(0.0);
        manager.fit(
            &dims.eri,
            held,
            &mut ResidentScratch::new(scratch, t.records),
            usize::MAX,
            &mut out.c_gamma[..],
            &out.zeros[..],
            &mut out.omega[..],
        )?;
        manager.lambda_derivative(
            &dims.eri,
            (&shared.basis, aux),
            held,
            scratch,
            &[(&out.zeros[..q], part(scf.d_device(), 0, n2))],
            fb_integrals::df_eri::Store::new(&out.c_gamma[..], c_act, c_vir, 1.0),
            (&mut slab, s),
            |gpu, run, z| {
                let len = 3 * run.len();
                gpu.stream().zero(&mut mo)?;
                // The store's index is a density's: `S C` carries it.
                to_mo(gpu, n, (&c, &sc), (z, len), &mut work, &mut mo, 1.0)?;
                let h = h_mo.take().expect("the MO stack's host end is home");
                let h = turn_read!(gpu.stream().download(h, &mo)?)?;
                zns_stack[3 * run.start * n2..][..len * n2].copy_from_slice(&h[..len * n2]);
                h_mo = Some(h);
                Ok(())
            },
        )?;
        drop(stage);

        // 2. G^[x](P): one derivative J/K at P_AO = 2 C (½ C P)ᵀ.
        let stage = scope!(info, "derivative J/K at P");
        manager.jk_derivative(
            &dims.eri,
            (&shared.basis, aux),
            held,
            &mut ResidentScratch::new(scratch, t.fit),
            0..dims.n_atom,
            (c, Some(part(&r, 0, n2)), n),
            part(&m1, 0, 3 * q * q),
            s,
            |gpu, run, j_x, k_x| {
                let len = 3 * run.len();
                gpu.stream().zero(&mut mo)?;
                to_mo(gpu, n, (&c, &c), (j_x, len), &mut work, &mut mo, 1.0)?;
                to_mo(gpu, n, (&c, &c), (k_x, len), &mut work, &mut mo, -0.5)?;
                let h = h_mo.take().expect("the MO stack's host end is home");
                let h = turn_read!(gpu.stream().download(h, &mo)?)?;
                gp_stack[3 * run.start * n2..][..len * n2].copy_from_slice(&h[..len * n2]);
                h_mo = Some(h);
                Ok(())
            },
        )?;
        drop(stage);

        // 3. Each coordinate's U^x and its four products on gpu0; F̃^x's
        // blocks on the host.
        let stage = scope!("products");
        let [u_field, mu_field, g_field] = response.field();
        for x in 0..x_all + DIPOLE {
            let mut staged = h_u.take().expect("U's host end is home");
            let (f_x, g_x) = if x < x_all {
                orbital_response(
                    (n, o, nf),
                    x,
                    response.u(),
                    s_stack,
                    response.frozen_active(),
                    &mut staged,
                );
                (&f_stack[n2 * x..][..n2], &g_stack[n2 * x..][..n2])
            } else {
                // A field component: `hessian_response`'s U^F, μ and G(D^F).
                let at = n2 * (x - x_all);
                staged.copy_from_slice(&u_field[at..][..n2]);
                (&mu_field[at..][..n2], &g_field[at..][..n2])
            };
            u_stack[n2 * x..][..n2].copy_from_slice(&staged);
            let (oo, vv) = out.fock.split_at_mut((x_all + DIPOLE) * a * a);
            fock_block(
                n,
                (f_x, g_x, &staged),
                eps,
                nf..o,
                &mut oo[a * a * x..][..a * a],
            );
            fock_block(
                n,
                (f_x, g_x, &staged),
                eps,
                o..n,
                &mut vv[v * v * x..][..v * v],
            );
            let gpu = held.gpu(GPU0);
            let up = gpu.stream().upload(&mut u, staged)?;
            // U D̄, U W, U P, then G(P) U.
            for k in 0..3 {
                gpu.gemm(
                    OP_N,
                    OP_N,
                    dn,
                    dn,
                    dn,
                    1.0,
                    &u,
                    dn,
                    &part(&mats, k * n2, n2),
                    dn,
                    0.0,
                    &mut part_mut(&mut products, k * n2, n2),
                    dn,
                )?;
            }
            gpu.gemm(
                OP_N,
                OP_N,
                dn,
                dn,
                dn,
                1.0,
                &part(&mats, 3 * n2, n2),
                dn,
                &u,
                dn,
                0.0,
                &mut part_mut(&mut products, 3 * n2, n2),
                dn,
            )?;
            h_u = Some(turn_read!(up)?);
            let h = h_products.take().expect("the products' host end is home");
            let h = turn_read!(gpu.stream().download(h, &products)?)?;
            for (k, stack) in [
                &mut *ud_stack,
                &mut *uw_stack,
                &mut *up_stack,
                &mut *gu_stack,
            ]
            .into_iter()
            .enumerate()
            {
                stack[n2 * x..][..n2].copy_from_slice(&h[k * n2..][..n2]);
            }
            h_products = Some(h);
        }
        drop(stage);

        // 4. The terms, each element the traces of the stacks' matrices.
        let stage = scope!("terms");
        let (p_ij, p_ab) = (amplitudes.p_ij(), amplitudes.p_ab());
        let (y_stack, k_stack) = (amplitudes.y(), amplitudes.rotated());
        let (ft_oo, ft_vv) = out.fock.split_at((x_all + DIPOLE) * a * a);
        // Perturbation x's matrices, a nuclear coordinate's below `x_all`,
        // then a field component's, whose S, Zns and G^[F](P) are zero.
        let column = |x: usize| {
            let m = n2 * x..n2 * (x + 1);
            let nuclear = (x < x_all).then(|| m.clone());
            let (f, gd) = match &nuclear {
                Some(m) => (&f_stack[m.clone()], &g_stack[m.clone()]),
                None => {
                    let at = n2 * (x - x_all)..n2 * (x - x_all + 1);
                    (&mu_field[at.clone()], &g_field[at])
                }
            };
            Column {
                u: &u_stack[m.clone()],
                ud: &ud_stack[m.clone()],
                uw: &uw_stack[m.clone()],
                up: &up_stack[m.clone()],
                gu: &gu_stack[m],
                f,
                gd,
                s: nuclear.clone().map(|m| &s_stack[m]),
                zns: nuclear.clone().map(|m| &zns_stack[m]),
                gp: nuclear.map(|m| &gp_stack[m]),
                k: &k_stack[n * v * x..][..n * v],
                ft: (&ft_oo[a * a * x..][..a * a], &ft_vv[v * v * x..][..v * v]),
            }
        };
        // Rows x of every perturbation; a field component's against the
        // field's columns alone, the polarizability's block.
        let (xx, xf) = (x_all * x_all, (x_all + DIPOLE) * DIPOLE);
        for x in 0..x_all + DIPOLE {
            let own = (
                &y_stack[n * (a + v) * x..][..n * (a + v)],
                &p_ij[a * a * x..][..a * a],
                &p_ab[v * v * x..][..v * v],
            );
            let cx = column(x);
            let first = if x < x_all { 0 } else { x_all };
            for y in first..x_all + DIPOLE {
                let values = element((n, o, nf), eps, (&cx, own), &column(y));
                for (term, value) in values.into_iter().enumerate() {
                    if y < x_all {
                        out.terms[term * xx + x * x_all + y] = value;
                    } else {
                        out.field_terms[term * xf + DIPOLE * x + y - x_all] = value;
                    }
                }
            }
        }
        drop(stage);
        sum_and_write_response(out, shared)
    }
}

/// The terms' sum, then the step's file when it writes.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn sum_and_write_response(out: &mut Mp2HessianResponseOutput, shared: &Shared) -> Status {
    for (sum, terms) in [
        (&mut out.total, &out.terms),
        (&mut out.field, &out.field_terms),
    ] {
        let len = sum.len().max(1);
        sum.fill(0.0);
        for term in terms.chunks_exact(len) {
            sum.iter_mut().zip(term).for_each(|(s, t)| *s += t);
        }
    }
    let config = &shared.config;
    match &config.output {
        Some(dir) if config.writes(Mp2HessianResponseStep::NAME) => {
            let x = 3 * shared.dims.n_atom;
            fb_io::npy::write_npy_c(
                &dir.join(RESPONSE_FILE),
                &[RESPONSE_TERMS.len(), x, x],
                &out.terms,
            )?;
            fb_io::npy::write_npy_c(
                &dir.join(RESPONSE_FIELD_FILE),
                &[RESPONSE_TERMS.len(), x + DIPOLE, DIPOLE],
                &out.field_terms,
            )
        }
        _ => Ok(()),
    }
}

/// `mp2_response_hessian.npy`, the terms, and `mp2_response_field.npy`,
/// the field's.
///
/// The run width and the part's largest element.
impl Entry for Mp2HessianResponseStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<crate::files::File<Self::Output>> {
        let x = 3 * dims.n_atom;
        crate::files::own(Vec::from([
            (RESPONSE_FILE, Vec::from([RESPONSE_TERMS.len(), x, x])),
            (
                RESPONSE_FIELD_FILE,
                Vec::from([RESPONSE_TERMS.len(), x + DIPOLE, DIPOLE]),
            ),
        ]))
    }

    fn lines(out: &Mp2HessianResponseOutput, shared: &Shared) -> Vec<String> {
        let largest = out.total().iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        Vec::from([format!(
            "mp2_hessian_response: derivative runs of {} of {} atoms; max |response part| = \
             {largest:.6e} hartree/bohr²",
            out.atoms, shared.dims.n_atom
        )])
    }
}
