//! The closed-shell DF-RHF Hessian after the gradient (`docs/hessian.md`,
//! "Steps"): `df_hessian`, the [`EriManager`]'s explicit pass and cross
//! terms at the SCF's occupied C and the gradient pass's fitted pairs, and
//! `hessian` on gpu0, the metric's `Σ W d²(P|Q)` at the pass's W, the sum
//! of the five terms, its symmetrized form, the harmonic analysis and the
//! products. Every term and the sum are `3 n_atom × 3 n_atom`, element
//! `(x, y)` at `x 3 n_atom + y` with `x = 3 A + k`, in hartree/bohr², in
//! the atoms' order.
//!
//! [`EriManager`]: crate::EriManager

use std::path::Path;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Layout, Lease, LockId, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, EriManager, HessianInto};
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};
use serde_json::{Value, json};

use crate::bus::{MainBus, Shared};
use crate::steps::eri::EriStep;
use crate::steps::gradient::{DfGradientStep, GradientStep};
use crate::steps::harmonic::Harmonic;
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::one_electron_hessian::OneElectronHessianStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Files, GPU0, Report, aux_basis, lock_eri_and_every_gpu, table};
use crate::write::write_json;

/// The `df_hessian` step: the explicit pass and the cross terms of the
/// DF-RHF Hessian's two-electron explicit part (`docs/hessian.md`, "The
/// equations", "The passes", items 1 and 2), on every GPU under the
/// [`EriManager`]'s lock: [`EriManager::hessian`] at the SCF's occupied C
/// and the fitted occupied pairs `df_gradient` left, with M¹, the metric's
/// first derivative, built on the host pool into pinned scratch and
/// uploaded to gpu0 for the cross terms. Under `[hessian] terms` the pass
/// is split into its Coulomb and exchange parts. The ERI buffer holds the
/// cross terms' batch of occupied columns: the `eri` step makes the
/// manager at the most columns `[eri] mem_per_gpu` holds. The pass and the cross terms span
/// every GPU of the run (`docs/hessian.md`, "Every GPU").
///
/// [`EriManager`]: crate::EriManager
/// [`EriManager::hessian`]: crate::EriManager::hessian
#[derive(Clone, Copy)]
pub struct DfHessianStep;

/// The explicit pass's terms on the host, each `3 n_atom × 3 n_atom`: the
/// three-center term `Σ Γ d²(mn|P)` over `Γᴶ + Γᴷ`, or over `Γᴶ` with
/// exchange's apart under `[hessian] terms`; and the cross terms,
/// Coulomb's `g^xᵀ M⁻¹ g^y` and exchange's `−2 Σ_ij R^xᵀ_ij M⁻¹ R^y_ij`.
pub struct DfHessianOutput {
    three_center: HeapSlab<f64>,
    exchange: Option<HeapSlab<f64>>,
    cross: [HeapSlab<f64>; 2],
}

/// The occupied columns of the cross terms' batch the ERI buffer holds:
/// the most, from one to `n_occ`, whose [`EriManager::hessian_least`] is
/// within `[eri] mem_per_gpu` (unset, [`DEFAULT_MEM_PER_GPU`]); 0 when not
/// even one is, which `df_hessian` refuses. The `eri` step makes the
/// manager at this many, so the two agree.
///
/// [`EriManager::hessian_least`]: crate::EriManager::hessian_least
pub(crate) fn cross_columns(shared: &Shared) -> usize {
    let (Some(aux), Some(eri)) = (shared.aux.as_ref(), shared.config.eri.as_ref()) else {
        return 0;
    };
    let dims = &shared.dims;
    let limit = eri.mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU);
    (1..=dims.n_beta)
        .take_while(|&s| {
            EriManager::hessian_least(&dims.eri, aux, dims.n_beta, s).0 as u64 <= limit
        })
        .last()
        .unwrap_or(0)
}

/// `df_hessian`'s scratch on each GPU: [`EriManager::hessian_scratch`]'s
/// bytes at the start of each kind, then on gpu0 M¹, `3 n_aux²`, and its
/// pinned host end. One layout for `mem_budget`'s declaration and `run`'s
/// carving.
fn df_hessian_layout(shared: &Shared, gpu: usize) -> (Layout, Layout, Option<[Span<f64>; 2]>) {
    let dims = &shared.dims;
    let (device_bytes, pinned_bytes) = EriManager::hessian_scratch(&dims.eri, dims.n_atom);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(device_bytes);
    let _: Span<u8> = pinned.span(pinned_bytes);
    let q = dims.eri.n_aux;
    let m1 = (gpu == GPU0).then(|| [device.span(3 * q * q), pinned.span(3 * q * q)]);
    (device, pinned, m1)
}

impl Step<MainBus> for DfHessianStep {
    const NAME: &'static str = "df_hessian";
    type Output = DfHessianOutput;
    type Reads = (EriStep, ScfStep, DfGradientStep);

    fn slot(bus: &MainBus) -> &Slot<DfHessianOutput> {
        &bus.df_hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`EriManager::hessian_scratch`]'s bytes on every GPU, at the start
    /// of each kind's region, then M¹ and its host end on gpu0; the
    /// manager's lock and every GPU's; the terms on the heap.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[hessian]` or no `[eri]`. `Unsupported`,
    /// naming `[eri] mem_per_gpu` and its value, when it holds no batch of
    /// one occupied column of the cross terms, so `--budget-only` and the
    /// plan refuse what the pass would refuse after the gradient.
    ///
    /// [`EriManager::hessian_scratch`]: crate::EriManager::hessian_scratch
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfHessianOutput> {
        let options = table::<HessianStep, _>(shared.config.hessian.as_ref())?;
        aux_basis::<Self>(shared)?;
        let eri = table::<EriStep, _>(shared.config.eri.as_ref())?;
        if cross_columns(shared) == 0 {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: the ERI buffer it gives holds no batch of one occupied \
                 column of the {} cross terms; raise it",
                eri.mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU),
                Self::NAME
            )));
        }
        for gpu in 0..budget.gpus() {
            let (device, pinned, _) = df_hessian_layout(shared, gpu);
            budget.scratch(gpu, Kind::Device, device.bytes());
            budget.scratch(gpu, Kind::Pinned, pinned.bytes());
        }
        lock_eri_and_every_gpu(budget);
        let x = 3 * shared.dims.n_atom;
        Ok(DfHessianOutput {
            three_center: budget.heap(x * x),
            exchange: options.terms.then(|| budget.heap(x * x)),
            cross: [budget.heap(x * x), budget.heap(x * x)],
        })
    }

    /// M¹ on the host pool, uploaded to gpu0 (a tenant nothing rewrites, so
    /// its `Pending` is dropped: the bytes stay carved to the step-end
    /// sync), then the pass with the cross terms.
    ///
    /// # Errors
    /// The upload's and the pass's ([`EriManager::hessian`]), its
    /// `Unsupported`s refused already by `mem_budget`; the wrapper names the
    /// step.
    ///
    /// [`EriManager::hessian`]: crate::EriManager::hessian
    fn run(
        out: &mut DfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (n, o, q) = (dims.n_ao, dims.n_beta, dims.eri.n_aux);
        let aux = aux_basis::<Self>(shared)?;
        let scf = view.read(ScfStep);
        let pass = view.read(DfGradientStep);
        let manager = view.read(EriStep);
        let (_, _, m1) = df_hessian_layout(shared, GPU0);
        let [m1, h_m1] = m1.ok_or_else(|| Error::config("df_hessian's M¹ is gpu0's"))?;
        let mut m1 = scratch.device(GPU0, m1);
        let mut h_m1 = scratch.pinned(GPU0, h_m1);
        let metric = scope!("metric derivative");
        shared
            .host_pool()
            .install(|| metric_derivative_into(aux, &mut h_m1));
        drop(held.gpu(GPU0).stream().upload(&mut m1, h_m1)?);
        drop(metric);
        let _terms = scope!(info, "three-center and cross terms");
        let [cross_j, cross_k] = &mut out.cross;
        manager.hessian(
            &dims.eri,
            (&shared.basis, aux),
            held,
            scratch,
            (part(scf.c_device(), 0, n * o), o),
            pass.pairs(),
            HessianInto {
                three_center: &mut out.three_center[..],
                exchange: out.exchange.as_mut().map(|h| &mut h[..]),
                gradient: None,
                cross: Some((
                    part(&m1, 0, 3 * q * q),
                    [&mut cross_j[..], &mut cross_k[..]],
                )),
            },
        )
    }
}

/// No files yet (`docs/step_files.md`, "Where each part is built").
impl Files for DfHessianStep {}

/// The `hessian` step, on gpu0 (`docs/hessian.md`, "Steps", "Frequencies",
/// "What a run writes"): `Σ W d²(P|Q)` at each W of the gradient pass in
/// the host pool, the five terms and their sum H, H's asymmetry, its
/// symmetrized form `(H + Hᵀ) / 2`, exactly symmetric, and the
/// translational sum rule over the first index; then the harmonic analysis
/// of that form, its one `3 n_atom` eigensolve gpu0's. The run warns when
/// the gradient's largest component is above 1e-4 hartree/bohr, since the
/// frequencies are then not those of a stationary point; they are written
/// always.
#[derive(Clone, Copy)]
pub struct HessianStep;

/// The five terms by name, in the order [`HessianOutput::terms`] holds
/// them: `hessian.json`'s keys, and PySCF's `df.hessian.rhf`'s split.
const TERMS: [&str; 5] = [
    "one_electron",
    "nuclear_repulsion",
    "coulomb",
    "exchange",
    "response",
];

/// The gradient's largest component, hartree/bohr, above which the run
/// warns that the frequencies are not those of a stationary point.
const STATIONARY: f64 = 1e-4;

/// The Hessian on the host and what the run found of it: its terms under
/// `[hessian] terms`, its checks, the CPHF's record and the frequencies.
pub struct HessianOutput {
    total: HeapSlab<f64>,
    terms: Option<HeapSlab<f64>>,
    frequencies: HeapSlab<f64>,
    modes: usize,
    projected: f64,
    asymmetry: f64,
    sum_rule: f64,
    gradient_max_abs: f64,
    sweeps: usize,
    passes: usize,
    residual: f64,
}

impl HessianOutput {
    /// `d²E/dx dy`, `3 n_atom × 3 n_atom` hartree/bohr², element `(x, y)`
    /// at `x 3 n_atom + y`: the five terms' sum symmetrized, exactly
    /// symmetric.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Under `[hessian] terms`, each term by its name, as summed, before
    /// symmetrizing: `one_electron` (`Σ D d²(T + V) − Σ W d²S`),
    /// `nuclear_repulsion`, `coulomb` and `exchange` (each its three-center
    /// term, its cross term and its metric term, exchange's that of
    /// `−¼ tr(D K)`), `response`; none without.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len();
        self.terms
            .iter()
            .flat_map(move |t| TERMS.iter().zip(t.chunks_exact(len.max(1))))
            .map(|(name, term)| (*name, term))
    }

    /// The internal modes' wavenumbers, cm⁻¹, ascending, an imaginary one
    /// negative: `3 n_atom − 6`, `3 n_atom − 5` for a linear molecule.
    #[must_use]
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies[..self.modes]
    }

    /// The largest `|H − Hᵀ|` of the terms' sum, which symmetrizing
    /// discards.
    #[must_use]
    pub fn asymmetry(&self) -> f64 {
        self.asymmetry
    }

    /// The largest `|Σ_A H[3 A + k][y]|` of [`Self::total`].
    #[must_use]
    pub fn sum_rule(&self) -> f64 {
        self.sum_rule
    }
}

/// The largest `|Σ_A h[3 A + k][y]|` of `h`, `x × x`.
fn sum_rule(h: &[f64], x: usize) -> f64 {
    let mut largest = 0.0_f64;
    for k in 0..3 {
        for y in 0..x {
            let sum: f64 = (k..x).step_by(3).map(|r| h[r * x + y]).sum();
            largest = largest.max(sum.abs());
        }
    }
    largest
}

/// The harmonic analysis's tenants of gpu0's scratch at syevd's `lwork`.
fn harmonic_layout(n_atom: usize, lwork: usize) -> (Layout, Layout, Harmonic) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let harmonic = Harmonic::new(&mut device, &mut pinned, n_atom, lwork);
    (device, pinned, harmonic)
}

impl Step<MainBus> for HessianStep {
    const NAME: &'static str = "hessian";
    type Output = HessianOutput;
    type Reads = (
        GradientStep,
        DfGradientStep,
        OneElectronHessianStep,
        DfHessianStep,
        HessianResponseStep,
    );

    fn slot(bus: &MainBus) -> &Slot<HessianOutput> {
        &bus.hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// The harmonic analysis's scratch on gpu0 (syevd's work at order
    /// `3 n_atom`) and gpu0's lock; the Hessian, the frequencies and, under
    /// `[hessian] terms`, the five terms on the heap.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[hessian]`; syevd's size query's failure.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<HessianOutput> {
        let options = table::<Self, _>(shared.config.hessian.as_ref())?;
        let n_atom = shared.dims.n_atom;
        let x = 3 * n_atom;
        let (device, pinned, _) = harmonic_layout(n_atom, shared.syevd_lwork(budget, x)?);
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(HessianOutput {
            total: budget.heap(x * x),
            terms: options.terms.then(|| budget.heap(TERMS.len() * x * x)),
            frequencies: budget.heap(x),
            modes: 0,
            projected: 0.0,
            asymmetry: 0.0,
            sum_rule: 0.0,
            gradient_max_abs: 0.0,
            sweeps: 0,
            passes: 0,
            residual: 0.0,
        })
    }

    /// The metric's terms in the host pool, the sum and its checks on the
    /// host, then the harmonic analysis on gpu0.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`; the analysis's failures, its
    /// eigensolve's `Numerical`; the wrapper names the step.
    fn run(
        out: &mut HessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let one = view.read(OneElectronHessianStep);
        let pass = view.read(DfGradientStep);
        let explicit = view.read(DfHessianStep);
        let response = view.read(HessianResponseStep);
        let metric_scope = scope!("metric terms");
        let (metric, metric_k) = shared.host_pool().install(|| {
            (
                metric_hessian(aux, pass.w()),
                pass.exchange().map(|(_, w)| metric_hessian(aux, w)),
            )
        });
        drop(metric_scope);
        let sum = scope!("sum and symmetrize");
        let [cross_j, cross_k] = &explicit.cross;
        let coulomb = |i: usize| explicit.three_center[i] + cross_j[i] + metric[i];
        let exchange = |i: usize| {
            explicit.exchange.as_ref().map_or(0.0, |h| h[i])
                + cross_k[i]
                + metric_k.as_ref().map_or(0.0, |m| m[i])
        };
        let term = |t: usize, i: usize| match t {
            0 => one.kinetic()[i] + one.potential()[i] + one.overlap()[i],
            1 => one.nuclear_repulsion()[i],
            2 => coulomb(i),
            3 => exchange(i),
            _ => response.response()[i],
        };
        let len = out.total.len();
        let x = 3 * shared.dims.n_atom;
        for i in 0..len {
            out.total[i] = (0..TERMS.len()).map(|t| term(t, i)).sum();
        }
        if let Some(terms) = out.terms.as_mut() {
            for (t, row) in terms.chunks_exact_mut(len.max(1)).enumerate() {
                for (i, v) in row.iter_mut().enumerate() {
                    *v = term(t, i);
                }
            }
        }
        // The asymmetry, then the symmetrized form: each pair's mean, the
        // same sum on both sides.
        out.asymmetry = 0.0;
        for r in 0..x {
            for c in r + 1..x {
                let (a, b) = (out.total[r * x + c], out.total[c * x + r]);
                out.asymmetry = out.asymmetry.max((a - b).abs());
                let mean = 0.5 * (a + b);
                out.total[r * x + c] = mean;
                out.total[c * x + r] = mean;
            }
        }
        out.sum_rule = sum_rule(&out.total, x);
        out.gradient_max_abs = view
            .read(GradientStep)
            .total()
            .iter()
            .fold(0.0_f64, |m, g| m.max(g.abs()));
        if out.gradient_max_abs > STATIONARY {
            log::warn!(
                "step 'hessian': the gradient's largest component is {:.3e} hartree/bohr, above \
                 {STATIONARY:e}: the frequencies are not those of a stationary point",
                out.gradient_max_abs
            );
        }
        out.sweeps = response.sweeps();
        out.passes = response.passes();
        out.residual = response.residuals().iter().fold(0.0_f64, |m, r| m.max(*r));
        drop(sum);

        let _harmonic = scope!(info, "harmonic analysis");
        let gpu = held.gpu(GPU0);
        let (_, _, harmonic) = harmonic_layout(shared.dims.n_atom, gpu.syevd_lwork(x)?);
        let vibrations = harmonic.analyse(
            gpu,
            scratch,
            shared.molecule.atoms(),
            &out.total,
            &mut out.frequencies,
        )?;
        (out.modes, out.projected) = (vibrations.modes, vibrations.projected);
        Ok(())
    }
}

/// No files yet (`docs/step_files.md`, "Where each part is built").
impl Files for HessianStep {}

/// `h`, `x × x`, as rows.
fn rows(h: &[f64], x: usize) -> Value {
    Value::from(
        h.chunks_exact(x.max(1))
            .map(<[f64]>::to_vec)
            .collect::<Vec<_>>(),
    )
}

impl Report for HessianStep {
    const STEP: Self = HessianStep;

    fn lines(out: &HessianOutput, _: &Shared) -> Vec<String> {
        let largest = out.total.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
        let modes = out.frequencies();
        Vec::from([format!(
            "hessian: max |H| = {largest:.6e} hartree/bohr², asymmetry {:.2e}, sum rule {:.2e}; \
             {} frequencies, {:.2} to {:.2} cm⁻¹, the rigid motions' eigenvalues {:.1e} of the \
             largest",
            out.asymmetry,
            out.sum_rule,
            modes.len(),
            modes.first().copied().unwrap_or(0.0),
            modes.last().copied().unwrap_or(0.0),
            out.projected
        )])
    }

    /// `hessian.npy`, `3 n_atom × 3 n_atom` float64, symmetric, so its
    /// Fortran order is its rows'; and `hessian.json`: `asymmetry`,
    /// `sum_rule`, `cphf` (`sweeps`, the most a batch took; `passes`, the
    /// J/K passes; `residual`, the largest column's), `frequencies` in
    /// cm⁻¹, `gradient_max_abs`, and each term under `[hessian] terms`.
    fn write(out: &HessianOutput, shared: &Shared, dir: &Path) -> Status {
        let x = 3 * shared.dims.n_atom;
        fb_io::npy::write_npy(&dir.join("hessian.npy"), &[x, x], out.total())?;
        let mut record = json!({
            "asymmetry": out.asymmetry,
            "sum_rule": out.sum_rule,
            "cphf": {
                "sweeps": out.sweeps,
                "passes": out.passes,
                "residual": out.residual,
            },
            "frequencies": out.frequencies(),
            "gradient_max_abs": out.gradient_max_abs,
        });
        if out.terms.is_some() {
            record["terms"] = out
                .terms()
                .map(|(name, t)| (name.to_owned(), rows(t, x)))
                .collect::<serde_json::Map<_, _>>()
                .into();
        }
        write_json(&dir.join("hessian.json"), &record)
    }
}

#[cfg(test)]
mod tests {
    use super::sum_rule;

    /// The sum rule sums the first index over the atoms, per axis and
    /// column: a Hessian whose rows over the atoms cancel is 0, and one
    /// element off moves it by that element.
    #[test]
    fn the_sum_rule_sums_over_the_atoms() {
        let x = 6;
        let mut h: Vec<f64> = (0..x * x)
            .map(|i| {
                let (r, c) = (i / x, i % x);
                let sign = if r < 3 { 1.0 } else { -1.0 };
                sign * ((r % 3) * 10 + c) as f64
            })
            .collect();
        assert_eq!(sum_rule(&h, x), 0.0);
        h[4 * x + 2] += 0.5;
        assert_eq!(sum_rule(&h, x), 0.5);
    }
}
