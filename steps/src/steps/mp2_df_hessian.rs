//! The DF-MP2 Hessian's explicit part (`docs/mp2_hessian.md`, "The
//! Hessian"): `mp2_df_hessian`, every fixed-orbital second derivative at
//! the relaxed densities and the total Γ,
//!
//! ```text
//! H_explicit = Σ D̄ h^[xy] − Σ W S^[xy] + V_nn^xy
//!            + 2 Σ (L⁻ᵀ Λ) T^[xy] − Σ M^xy (L⁻ᵀ G_Λ L⁻¹)
//!            + 2 Σ Γ4ˢᵉᵖ r^x r^y
//! ```
//!
//! each term `3 n_atom × 3 n_atom` at `(3 A + k) 3 n_atom + 3 B + l`, in
//! hartree/bohr².
//!
//! No `calculation` plans it yet: `[mp2_df_hessian]` beside `calculation =
//! "mp2_gradient"` stands in for `calculation = "mp2_hessian"` (#2634)
//! ([`planned`]), for a caller that adds the step to its own `Dag`; with
//! it `mp2_df_gradient` keeps what the step reads, and the `eri` step makes
//! the ERI buffer at its least ([`least`]).
//!
//! **Its file** (`docs/step_files.md`, "Files"), off by default:
//! `mp2_explicit_hessian.npy`, the terms in [`Mp2DfHessianOutput::terms`]'
//! order, `8 × 3 n_atom × 3 n_atom` in C order as they are held, written at
//! the step's end when it writes, under a temporary name then renamed, and
//! read in place of the work by its load, which writes the bytes it read.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{CoulombPair, EriManager, HessianInto, ResidentScratch};
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::EriStep;
use crate::steps::mp2::orbitals;
use crate::steps::mp2_gradient::{self, Mp2DfGradientStep, Mp2ResponseStep};
use crate::steps::scf::ScfStep;
use crate::steps::{Files, GPU0, OP_N, Report, aux_basis, lock_eri_and_every_gpu, table};

/// Whether `config` plans `mp2_df_hessian`: `[mp2_df_hessian]` beside
/// `calculation = "mp2_gradient"`. A stand-in for `calculation =
/// "mp2_hessian"`, which plans the chain once its last steps are built.
pub(crate) fn planned(config: &Config) -> bool {
    mp2_gradient::planned(config) && config.mp2_df_hessian.is_some()
}

/// The cross terms' least batch: one column of the store and one of its
/// partner ([`EriManager::hessian_least`] at two).
const CROSS_COLUMNS: usize = 2;

/// The `(device, pinned)` bytes the ERI buffer and its staging hold at the
/// least, `least` raised to the cross terms' batch of one column a side
/// ([`EriManager::hessian_least`] at two) when the plan has the step
/// ([`planned`]) and the derivatives reach its basis; `least` as it is
/// otherwise. The explicit pass's least is pass two's, which
/// `mp2_gradient::least` folds in already.
pub(crate) fn least(shared: &Shared, least: (usize, usize)) -> (usize, usize) {
    let d = &shared.dims;
    match shared.aux.as_ref() {
        Some(aux) if planned(&shared.config) && EriManager::derivatives_reach(&d.eri).is_ok() => {
            let cross = EriManager::hessian_least(&d.eri, aux, d.n_beta, CROSS_COLUMNS);
            (least.0.max(cross.0), least.1.max(cross.1))
        }
        _ => least,
    }
}

/// The terms' names, in [`Mp2DfHessianOutput::terms`]' order.
const TERMS: [&str; 8] = [
    "kinetic",
    "potential",
    "overlap",
    "nuclear_repulsion",
    "three_center",
    "metric",
    "coulomb_cross",
    "exchange_cross",
];

/// The step's file, the terms `8 × 3 n_atom × 3 n_atom` in C order.
const FILE: &str = "mp2_explicit_hessian.npy";

/// The `mp2_df_hessian` step: all-GPU under the manager's lock, reading
/// the manager, the SCF, the response's densities and `mp2_df_gradient`'s
/// store, its fitted sides and Coulomb vectors.
#[derive(Clone, Copy)]
pub struct Mp2DfHessianStep;

/// The explicit part's terms on the host and their sum, each
/// `3 n_atom × 3 n_atom`. With D_rel = D + P_AO and W the response's, and
/// `mp2_df_gradient`'s store S, its pairs d and d_rel and its metric
/// weight W_PQ:
///
/// ```text
/// kinetic, potential     Σ D_rel d²T, Σ D_rel d²V
/// overlap                −Σ W d²S
/// three_center           Σ Γ d²(mn|P),  Γ = −2 Σ S C_occ C + d ⊗ D_rel + (d_rel − d) ⊗ D
/// metric                 Σ W_PQ d²(P|Q)
/// coulomb_cross          ½ (t_Dᵀ t_D′ + t_D′ᵀ t_D),  D′ = D + 2 P_AO
/// exchange_cross         −Σ_ip (r_ip · (r D̄)_ip + (r D̄)_ip · r_ip)
/// ```
///
/// the cross terms `2 Σ Γ4ˢᵉᵖ r^x r^y`, the separable density's, with D̄
/// the unit matrix on the occupied block plus P in the MO basis.
pub struct Mp2DfHessianOutput {
    terms: HeapSlab<f64>,
    total: HeapSlab<f64>,
}

impl Mp2DfHessianOutput {
    /// The explicit part, the terms' sum.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Each term by name: `kinetic`, `potential`, `overlap`,
    /// `nuclear_repulsion`, `three_center`, `metric`, `coulomb_cross` and
    /// `exchange_cross`.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len().max(1);
        TERMS.into_iter().zip(self.terms.chunks_exact(len))
    }
}

/// The step's scratch on GPU `gpu`: [`EriManager::hessian_scratch`]'s
/// bytes at two Coulomb pairs at the start of each kind, then on gpu0 D̄
/// in the MO basis, `C D̄`, D_rel and D′ = D + 2 P_AO, and M¹, `3 n_aux²`;
/// pinned, their host ends and d′, the fit of D′, `n_aux`. One layout for
/// `mem_budget`'s declaration and `run`'s carving.
struct Tenants {
    device: Layout,
    pinned: Layout,
    gpu0: Option<Gpu0>,
}

/// gpu0's tenants past the pass's.
struct Gpu0 {
    d_bar: Span<f64>,
    left: Span<f64>,
    d_rel: Span<f64>,
    d_prime: Span<f64>,
    m1: Span<f64>,
    h_d_bar: Span<f64>,
    h_d_rel: Span<f64>,
    h_d_prime: Span<f64>,
    h_m1: Span<f64>,
    h_fit: Span<f64>,
}

/// The layout at `dims` on GPU `gpu`.
fn tenants(dims: &Dims, gpu: usize) -> Tenants {
    let (n2, q) = (dims.n_ao * dims.n_ao, dims.eri.n_aux);
    let pass = EriManager::hessian_scratch(&dims.eri, dims.n_atom, 2, (0, 0));
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(pass.0);
    let _: Span<u8> = pinned.span(pass.1);
    let gpu0 = (gpu == GPU0).then(|| Gpu0 {
        d_bar: device.span(n2),
        left: device.span(n2),
        d_rel: device.span(n2),
        d_prime: device.span(n2),
        m1: device.span(3 * q * q),
        h_d_bar: pinned.span(n2),
        h_d_rel: pinned.span(n2),
        h_d_prime: pinned.span(n2),
        h_m1: pinned.span(3 * q * q),
        h_fit: pinned.span(q),
    });
    Tenants {
        device,
        pinned,
        gpu0,
    }
}

impl Step<MainBus> for Mp2DfHessianStep {
    const NAME: &'static str = "mp2_df_hessian";
    type Output = Mp2DfHessianOutput;
    type Reads = (EriStep, ScfStep, Mp2ResponseStep, Mp2DfGradientStep);

    fn slot(bus: &MainBus) -> &Slot<Mp2DfHessianOutput> {
        &bus.mp2_df_hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The terms and their sum on the heap. On every GPU
    /// [`EriManager::hessian_scratch`]'s bytes at two pairs, and on gpu0
    /// beside them D̄, `C D̄`, D_rel, D′ and M¹ with their host ends and d′
    /// (`Tenants`). The manager's lock and every GPU's; the pass's and the
    /// cross terms' batches are tenants of the ERI buffer, which the `eri`
    /// step makes at their least (`least`). What it reads of
    /// `mp2_df_gradient`'s is charged there.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]` or no `[eri]`; when the plan does
    /// not keep `mp2_df_gradient`'s sides (`planned`); for a load of
    /// `mp2_df_gradient` when this step does not load, its kept sides being
    /// in no file. `Unsupported`: a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]); a set `[eri] mem_per_gpu` under
    /// the cross terms' batch of one column a side
    /// ([`EriManager::hessian_least`]).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Mp2DfHessianOutput> {
        let config = &shared.config;
        let dims = &shared.dims;
        orbitals(config, dims)
            .ok_or_else(|| Error::config(format!("the {} step runs with [mp2]", Self::NAME)))?;
        if !planned(config) {
            return Err(Error::config(format!(
                "the {} step runs beside calculation = \"mp2_gradient\" with [{}] set, which \
                 keeps mp2_df_gradient's sides for it",
                Self::NAME,
                Self::NAME
            )));
        }
        if config.loads(Mp2DfGradientStep::NAME) && !config.loads(Self::NAME) {
            return Err(Error::config(format!(
                "[{}] load = true beside [{}]: the sides it keeps for the Hessian are in no file",
                Mp2DfGradientStep::NAME,
                Self::NAME
            )));
        }
        let aux = aux_basis::<Self>(shared)?;
        let eri = table::<EriStep, _>(config.eri.as_ref())?;
        EriManager::derivatives_reach(&dims.eri)?;
        let cross = EriManager::hessian_least(&dims.eri, aux, dims.n_beta, CROSS_COLUMNS).0;
        if let Some(limit) = eri.mem_per_gpu.filter(|&limit| limit < cross as u64) {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the {} cross terms' batch of one column of the \
                 store and of its partner takes {cross} bytes of the ERI buffer; raise it",
                Self::NAME
            )));
        }
        for gpu in 0..budget.gpus() {
            let t = tenants(dims, gpu);
            budget.scratch(gpu, Kind::Device, t.device.bytes());
            budget.scratch(gpu, Kind::Pinned, t.pinned.bytes());
        }
        lock_eri_and_every_gpu(budget);
        let x = 3 * dims.n_atom;
        Ok(Mp2DfHessianOutput {
            terms: budget.heap(TERMS.len() * x * x),
            total: budget.heap(x * x),
        })
    }

    /// On the host pool, the one-electron second derivatives at D_rel =
    /// D + P_AO and the response's W, and `Σ W_PQ d²(P|Q)` at the
    /// gradient's whole W_PQ; V_nn's. Then on gpu0 D̄ from the response's
    /// P, D_rel and D′ = D + 2 P_AO up, and `C D̄`; M¹ on the host pool, up
    /// to gpu0; d′ = d + 2 (d_rel − d), D′'s fit by linearity; and
    /// [`EriManager::hessian`] over `mp2_df_gradient`'s store against C_occ
    /// and C at s = −1 and its pairs `(d, D_rel)` and `(d_rel − d, D)`,
    /// with the cross terms between `(c, C_occ, C, (d, D))` and
    /// `(L⁻ᵀ T D̄, C_occ, C D̄, (d′, D′))`; then the sum. Or, loading, the
    /// step's file in its place.
    ///
    /// # Errors
    /// The manager's, a gemm's or a copy's failure; the wrapper names the
    /// step. A file's `Io`.
    fn run(
        out: &mut Mp2DfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let x = 3 * dims.n_atom;
        let shape = [TERMS.len(), x, x];
        if shared.loads(Self::NAME) {
            let input = shared.config.input.as_ref().ok_or_else(|| {
                Error::config(format!("[{}] load = true with no input", Self::NAME))
            })?;
            fb_io::npy::read_npy_c_into(&input.join(FILE), &shape, &mut out.terms)?;
            return sum_and_write(out, shared);
        }
        let aux = aux_basis::<Self>(shared)?;
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        let n2 = n * n;
        let scf = view.read(ScfStep);
        let response = view.read(Mp2ResponseStep);
        let pass = view.read(Mp2DfGradientStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        let [c_fit, separable] = pass.hessian_sides().ok_or_else(|| {
            Error::config("mp2_df_gradient kept no sides: the plan has no mp2_df_hessian")
        })?;
        let [d, d_diff] = pass.coulomb_vectors();
        let c_device = scf.c_device();
        let (c, c_occ) = (part(c_device, 0, n2), part(c_device, 0, n * o));
        let d_device = part(scf.d_device(), 0, n2);
        let t = tenants(dims, GPU0)
            .gpu0
            .ok_or_else(|| Error::config("mp2_df_hessian's densities are gpu0's"))?;

        // D̄, D_rel and D′ on the host, then up; C D̄; M¹; d′.
        let stage = scope!("densities");
        let mut h_d_bar = scratch.pinned(GPU0, t.h_d_bar);
        h_d_bar.copy_from_slice(response.p_mo());
        for i in 0..o {
            h_d_bar[i + n * i] += 1.0;
        }
        let mut h_d_rel = scratch.pinned(GPU0, t.h_d_rel);
        let mut h_d_prime = scratch.pinned(GPU0, t.h_d_prime);
        for (((r, p2), d), p) in (h_d_rel.iter_mut().zip(h_d_prime.iter_mut()))
            .zip(scf.d())
            .zip(response.p_ao())
        {
            (*r, *p2) = (d + p, d + 2.0 * p);
        }
        drop(stage);
        // The host's terms, at D_rel before it goes up.
        let stage = scope!(info, "one-electron and metric terms");
        let charges = point_charges(&shared.molecule);
        let basis = &shared.basis;
        let w_ao = response.w_ao();
        let ([kinetic, potential, overlap], metric) = shared.host_pool().install(|| {
            (
                [
                    kinetic_hessian(basis, &h_d_rel[..]),
                    potential_en_hessian(basis, &charges, &h_d_rel[..]),
                    overlap_hessian(basis, w_ao),
                ],
                [Some(pass.w()), pass.exchange().map(|(_, w)| w)]
                    .map(|w| w.map(|w| metric_hessian(aux, w))),
            )
        });
        drop(stage);
        let nuclear = fb_basis::molecule::nuclear_repulsion_hessian(&shared.molecule);
        let [
            t_kinetic,
            t_potential,
            t_overlap,
            t_nuclear,
            _,
            t_metric,
            _,
            _,
        ] = split(&mut out.terms, x * x);
        t_kinetic.copy_from_slice(&kinetic);
        t_potential.copy_from_slice(&potential);
        for (to, s) in t_overlap.iter_mut().zip(&overlap) {
            *to = -s;
        }
        t_nuclear.copy_from_slice(&nuclear);
        for (i, m) in t_metric.iter_mut().enumerate() {
            *m = metric.iter().flatten().map(|h| h[i]).sum();
        }
        let stage = scope!("densities");
        let mut h_m1 = scratch.pinned(GPU0, t.h_m1);
        shared
            .host_pool()
            .install(|| metric_derivative_into(aux, &mut h_m1));
        let mut h_fit = scratch.pinned(GPU0, t.h_fit);
        for ((f, d), e) in h_fit.iter_mut().zip(d).zip(d_diff) {
            *f = d + 2.0 * e;
        }
        let mut d_bar = scratch.device(GPU0, t.d_bar);
        let mut left = scratch.device(GPU0, t.left);
        let mut d_rel = scratch.device(GPU0, t.d_rel);
        let mut d_prime = scratch.device(GPU0, t.d_prime);
        let mut m1 = scratch.device(GPU0, t.m1);
        {
            let gpu = held.gpu(GPU0);
            let dn = i32::try_from(n).map_err(|_| {
                Error::unsupported(format!("{}: {n} is past a gemm's dimension", Self::NAME))
            })?;
            // Nothing rewrites these host ends: the `Pending`s are
            // dropped, the bytes carved to the step's end.
            drop(gpu.stream().upload(&mut d_bar, h_d_bar)?);
            drop(gpu.stream().upload(&mut d_rel, h_d_rel)?);
            drop(gpu.stream().upload(&mut d_prime, h_d_prime)?);
            drop(gpu.stream().upload(&mut m1, h_m1)?);
            gpu.gemm(
                OP_N, OP_N, dn, dn, dn, 1.0, c_device, dn, &d_bar, dn, 0.0, &mut left, dn,
            )?;
        }
        stage.end([held.gpu(GPU0).stream()])?;

        // The explicit pass and the cross terms, every GPU.
        let terms = scope!(info, "three-center and cross terms");
        let pairs: [CoulombPair<'_>; 2] = [(d, part(&d_rel, 0, n2)), (d_diff, d_device)];
        let plain = (c_fit, c_occ, c, (d, d_device));
        let barred = (
            separable,
            c_occ,
            part(&left, 0, n2),
            (&h_fit[..], part(&d_prime, 0, n2)),
        );
        let [_, _, _, _, three_center, _, cross_j, cross_k] = split(&mut out.terms, x * x);
        manager.hessian(
            &dims.eri,
            (&shared.basis, aux),
            held,
            &mut ResidentScratch::new(scratch, (0, 0)),
            &pairs,
            (pass.store(), c_occ, c, -1.0),
            HessianInto {
                three_center,
                exchange: None,
                gradient: None,
                cross: Some((part(&m1, 0, 3 * q * q), [plain, barred], [cross_j, cross_k])),
            },
        )?;
        drop(terms);
        sum_and_write(out, shared)
    }
}

/// The terms' slab cut into its eight terms of `len` each.
fn split(terms: &mut [f64], len: usize) -> [&mut [f64]; 8] {
    let mut parts = terms.chunks_exact_mut(len.max(1));
    std::array::from_fn(|_| parts.next().unwrap_or_default())
}

/// The total, the terms' sum, then the file into `output` when the step
/// writes, at its end (`docs/step_files.md`, "Writing").
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn sum_and_write(out: &mut Mp2DfHessianOutput, shared: &Shared) -> Status {
    let len = out.total.len().max(1);
    out.total.fill(0.0);
    for term in out.terms.chunks_exact(len) {
        out.total.iter_mut().zip(term).for_each(|(s, t)| *s += t);
    }
    let config = &shared.config;
    match &config.output {
        Some(dir) if config.writes(Mp2DfHessianStep::NAME) => {
            let x = 3 * shared.dims.n_atom;
            fb_io::npy::write_npy_c(&dir.join(FILE), &[TERMS.len(), x, x], &out.terms)
        }
        _ => Ok(()),
    }
}

/// `mp2_explicit_hessian.npy` (the module doc's "Its file").
impl Files for Mp2DfHessianStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        let x = 3 * dims.n_atom;
        Vec::from([(FILE, Vec::from([TERMS.len(), x, x]))])
    }
}

/// The explicit part's largest element.
impl Report for Mp2DfHessianStep {
    const STEP: Self = Mp2DfHessianStep;

    fn lines(out: &Mp2DfHessianOutput, _: &Shared) -> Vec<String> {
        let largest = out.total().iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        Vec::from([format!(
            "mp2_df_hessian: max |explicit part| = {largest:.6e} hartree/bohr²"
        )])
    }
}
