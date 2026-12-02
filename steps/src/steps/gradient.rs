//! The closed-shell DF-RHF gradient after the SCF (`docs/gradient.md`,
//! "Steps"): `df_gradient`, the [`EriManager`]'s gradient pass at the
//! SCF's D and occupied C on gpu0, and `gradient`, a host step, the
//! metric's `Σ W d(P|Q)/dR` at the pass's W, the sum of every term with
//! `one_electron_gradient`'s, and the products. Every term and the sum are
//! `n_atom × 3` at `3 A + k` in hartree/bohr, in the atoms' order.
//!
//! [`EriManager`]: crate::EriManager

use std::path::Path;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, EriManager, GradientInto};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use serde_json::{Value, json};

use crate::bus::{MainBus, Shared};
use crate::steps::eri::{EriStep, densities};
use crate::steps::one_electron_gradient::OneElectronGradientStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Files, Report, aux_basis, lock_eri_and_every_gpu, table};
use crate::write::write_json;

/// The `df_gradient` step.
#[derive(Clone, Copy)]
pub struct DfGradientStep;

/// The pass's terms on the host: the three-center term `Σ Γ d(mn|P)/dR`,
/// `n_atom × 3`, and the metric's weight W, `n_aux × n_aux` column-major,
/// fused or, under `[gradient] terms`, Coulomb's with exchange's apart;
/// and the store of the fitted occupied pairs the pass writes and reads
/// back, `n_aux × n_occ²`.
pub struct DfGradientOutput {
    three_center: HeapSlab<f64>,
    w: HeapSlab<f64>,
    exchange: Option<(HeapSlab<f64>, HeapSlab<f64>)>,
    pairs: HeapSlab<f64>,
    width: usize,
}

impl DfGradientOutput {
    /// The three-center term over `Γᴶ + Γᴷ`, or over `Γᴶ` alone under
    /// `[gradient] terms`.
    pub(crate) fn three_center(&self) -> &[f64] {
        &self.three_center
    }

    /// W: `Wᴶ + Wᴷ`, or `Wᴶ` alone under `[gradient] terms`.
    pub(crate) fn w(&self) -> &[f64] {
        &self.w
    }

    /// Exchange's three-center term and `Wᴷ`, under `[gradient] terms`.
    pub(crate) fn exchange(&self) -> Option<(&[f64], &[f64])> {
        self.exchange.as_ref().map(|(g, w)| (&g[..], &w[..]))
    }

    /// The fitted occupied pairs, `n_aux × n_occ²`, pair `(i, j)` the
    /// column `i + n_occ j`: what the Hessian's explicit pass reads.
    pub(crate) fn pairs(&self) -> &[f64] {
        &self.pairs
    }
}

impl Step<MainBus> for DfGradientStep {
    const NAME: &'static str = "df_gradient";
    type Output = DfGradientOutput;
    type Reads = (EriStep, ScfStep);

    fn slot(bus: &MainBus) -> &Slot<DfGradientOutput> {
        &bus.df_gradient
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`EriManager::gradient_scratch`]'s bytes on every GPU, at the start
    /// of each kind's region; the manager's lock and every GPU's, as any
    /// reader of the manager; the terms, W and the fitted pairs' store on
    /// the heap.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[gradient]` or no `[eri]`. `Unsupported`
    /// when the ERI buffer `[eri] mem_per_gpu` gives holds no batch of one
    /// aux shell ([`EriManager::gradient_fits`]), so `--budget-only` and the
    /// plan refuse what the pass would refuse after the SCF.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfGradientOutput> {
        let options = table::<GradientStep, _>(shared.config.gradient.as_ref())?;
        let aux = aux_basis::<Self>(shared)?;
        let eri = table::<EriStep, _>(shared.config.eri.as_ref())?;
        let dims = &shared.dims;
        if !EriManager::gradient_fits(
            &dims.eri,
            aux,
            (densities(dims), eri.ring),
            eri.mem_per_gpu,
            &[dims.n_beta],
            budget.gpus(),
        ) {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {}: no gradient batch of one aux shell fits the ERI \
                 buffer it gives; raise it",
                eri.mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU)
            )));
        }
        let (device, pinned) = EriManager::gradient_scratch(&dims.eri, dims.n_atom);
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let (terms, q, n_occ) = (3 * dims.n_atom, dims.eri.n_aux, dims.n_beta);
        Ok(DfGradientOutput {
            three_center: budget.heap(terms),
            w: budget.heap(q * q),
            exchange: options
                .terms
                .then(|| (budget.heap(terms), budget.heap(q * q))),
            pairs: budget.heap(q * n_occ * n_occ),
            width: 0,
        })
    }

    /// The pass at the SCF's D and its occupied C, one exchange factor of
    /// scale −1, for `½ tr(D J) − ¼ tr(D K)`.
    ///
    /// # Errors
    /// The pass's ([`EriManager::gradient`]), its `Unsupported` for a
    /// buffer that holds no batch refused already by `mem_budget`; the
    /// wrapper names the step.
    fn run(
        out: &mut DfGradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (n, n_occ) = (dims.n_ao, dims.n_beta);
        let aux = aux_basis::<Self>(shared)?;
        let scf = view.read(ScfStep);
        let manager = view.read(EriStep);
        manager.gradient(
            &dims.eri,
            (&shared.basis, aux),
            held,
            scratch,
            part(scf.d_device(), 0, n * n),
            &[(part(scf.c_device(), 0, n * n_occ), n_occ, -1.0)],
            &mut out.pairs[..],
            GradientInto {
                three_center: &mut out.three_center[..],
                w: &mut out.w[..],
                exchange: out.exchange.as_mut().map(|(g, w)| (&mut g[..], &mut w[..])),
            },
        )?;
        out.width = manager.gradient_width();
        Ok(())
    }
}

/// No files yet (`docs/step_files.md`, "Where each part is built").
impl Files for DfGradientStep {}

impl Report for DfGradientStep {
    const STEP: Self = DfGradientStep;

    fn lines(out: &DfGradientOutput, shared: &Shared) -> Vec<String> {
        Vec::from([format!(
            "df_gradient: aux batches of at most {} of {} rows, {}",
            out.width,
            shared.dims.eri.n_aux,
            if out.exchange.is_some() {
                "Coulomb and exchange apart"
            } else {
                "fused"
            }
        )])
    }
}

/// The `gradient` step.
#[derive(Clone, Copy)]
pub struct GradientStep;

/// The six terms by name, in the order [`GradientOutput::terms`] holds
/// them: `gradient.json`'s keys, and PySCF's `df.grad.rhf`'s split.
const TERMS: [&str; 6] = [
    "kinetic",
    "potential",
    "overlap",
    "coulomb",
    "exchange",
    "nuclear_repulsion",
];

/// The gradient on the host, `n_atom × 3` at `3 A + k`, hartree/bohr; its
/// six terms under `[gradient] terms`; and the SCF's final commutator,
/// which `gradient.json` records beside it.
pub struct GradientOutput {
    total: HeapSlab<f64>,
    terms: Option<HeapSlab<f64>>,
    residual: f64,
}

impl GradientOutput {
    /// `dE/dR`, the sum of the six terms.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Under `[gradient] terms`, each term by its name: `kinetic`
    /// (`Σ D dT`), `potential` (`Σ D dV`), `overlap` (`−Σ W dS`),
    /// `coulomb` and `exchange` (each its three-center and its metric
    /// part, exchange's that of `−¼ tr(D K)`), `nuclear_repulsion`; none
    /// without.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len();
        self.terms
            .iter()
            .flat_map(move |t| TERMS.iter().zip(t.chunks_exact(len.max(1))))
            .map(|(name, term)| (*name, term))
    }
}

impl Step<MainBus> for GradientStep {
    const NAME: &'static str = "gradient";
    type Output = GradientOutput;
    type Reads = (ScfStep, OneElectronGradientStep, DfGradientStep);

    fn slot(bus: &MainBus) -> &Slot<GradientOutput> {
        &bus.gradient
    }

    /// The gradient on the heap, and the six terms under `[gradient]
    /// terms`. No scratch: the metric's gradient writes only its
    /// `n_atom × 3`.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[gradient]`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<GradientOutput> {
        let options = table::<Self, _>(shared.config.gradient.as_ref())?;
        let len = 3 * shared.dims.n_atom;
        Ok(GradientOutput {
            total: budget.heap(len),
            terms: options.terms.then(|| budget.heap(TERMS.len() * len)),
            residual: 0.0,
        })
    }

    /// `Σ W d(P|Q)/dR` at each W of the pass inside the host pool, then
    /// each term and their sum.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`.
    fn run(
        out: &mut GradientOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let one = view.read(OneElectronGradientStep);
        let pass = view.read(DfGradientStep);
        let (metric, metric_k) = shared.host_pool().install(|| {
            (
                metric_gradient(aux, pass.w()),
                pass.exchange().map(|(_, w)| metric_gradient(aux, w)),
            )
        });
        let len = out.total.len();
        let coulomb = |i: usize| pass.three_center()[i] + metric[i];
        let exchange = |i: usize| {
            pass.exchange()
                .zip(metric_k.as_deref())
                .map_or(0.0, |((g, _), m)| g[i] + m[i])
        };
        let term = |t: usize, i: usize| match t {
            0 => one.kinetic()[i],
            1 => one.potential()[i],
            2 => one.overlap()[i],
            3 => coulomb(i),
            4 => exchange(i),
            _ => one.nuclear_repulsion()[i],
        };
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
        out.residual = view.read(ScfStep).residual();
        Ok(())
    }
}

/// No files yet (`docs/step_files.md`, "Where each part is built").
impl Files for GradientStep {}

/// The largest `|g_i|` and the root mean square of `g`.
fn largest_and_rms(g: &[f64]) -> (f64, f64) {
    let largest = g.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let rms = (g.iter().map(|v| v * v).sum::<f64>() / g.len().max(1) as f64).sqrt();
    (largest, rms)
}

/// `g`, `n_atom × 3` at `3 A + k`, as rows of three.
fn rows(g: &[f64]) -> Value {
    Value::from(
        g.as_chunks::<3>()
            .0
            .iter()
            .map(|r| r.to_vec())
            .collect::<Vec<_>>(),
    )
}

impl Report for GradientStep {
    const STEP: Self = GradientStep;

    fn lines(out: &GradientOutput, _: &Shared) -> Vec<String> {
        let (largest, rms) = largest_and_rms(out.total());
        Vec::from([format!(
            "gradient: max |dE/dR| = {largest:.6e}, rms {rms:.6e} hartree/bohr"
        )])
    }

    /// `gradient.npy`, `n_atom × 3` float64, and `gradient.json`: the
    /// per-axis sum over the atoms, the largest and RMS components, the
    /// SCF's final commutator, and each term under `[gradient] terms`.
    fn write(out: &GradientOutput, shared: &Shared, dir: &Path) -> Status {
        let g = out.total();
        let n_atom = shared.dims.n_atom;
        // The `.npy` is Fortran order: `(A, k)` at `A + n_atom k`.
        let fortran: Vec<f64> = (0..3)
            .flat_map(|k| (0..n_atom).map(move |a| g[3 * a + k]))
            .collect();
        fb_io::npy::write_npy(&dir.join("gradient.npy"), &[n_atom, 3], &fortran)?;
        let (largest, rms) = largest_and_rms(g);
        let sum: Vec<f64> = (0..3)
            .map(|k| (0..n_atom).map(|a| g[3 * a + k]).sum())
            .collect();
        let mut record = json!({
            "sum_over_atoms": sum,
            "max_abs": largest,
            "rms": rms,
            "residual": out.residual,
        });
        if out.terms.is_some() {
            record["terms"] = out
                .terms()
                .map(|(name, t)| (name.to_owned(), rows(t)))
                .collect::<serde_json::Map<_, _>>()
                .into();
        }
        write_json(&dir.join("gradient.json"), &record)
    }
}
