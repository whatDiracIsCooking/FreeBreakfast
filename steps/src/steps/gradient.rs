//! The closed-shell DF-RHF gradient after the SCF (`docs/gradient.md`,
//! "Steps"): `df_gradient`, the [`EriManager`]'s gradient pass at the
//! SCF's D and occupied C on gpu0, A and u from the MO store's occupied
//! block where `mo_store` built it, and `gradient`, a host step, the
//! metric's `Σ W d(P|Q)/dR` at the pass's W, the sum of every term with
//! `one_electron_gradient`'s, and the products. Every term and the sum are
//! `n_atom × 3` at `3 A + k` in hartree/bohr, in the atoms' order.
//!
//! **Their files** (`docs/step_files.md`, "Files"), each written at the
//! step's end when it writes, under a temporary name then renamed, and
//! read in place of the work by its load, which writes the bytes it read:
//!
//! - `df_gradient` (off by default): `three_center_gradient.npy`,
//!   `n_atom × 3`; `metric_weight.npy`, W, `n_aux × n_aux`;
//!   `fitted_pairs.npy`, `n_aux × n_occ × n_occ`, the pairs' store as it
//!   is; and `df_gradient.json`, `aux_batch_width`, the pass's widest aux
//!   batch. A write beside `[gradient] terms` is refused at setup: the
//!   first two would hold Coulomb's alone, which a load would read as the
//!   fused ones.
//! - `gradient` (on by default): `gradient.npy`, the total, and
//!   `gradient.json`, whose `residual` a load reads and whose
//!   `sum_over_atoms`, `max_abs`, `rms` and `terms` are a report's, never
//!   read back.
//!
//! Each `n_atom × 3` is written in C order, `3 A + k` as it is held, so
//! NumPy reads it as atoms by axes. A load beside `[gradient] terms` is
//! refused at setup: exchange's terms are in no file.
//!
//! [`EriManager`]: crate::EriManager

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, EriManager, GradientInto};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::{EriStep, densities};
use crate::steps::mo_store::MoStoreStep;
use crate::steps::one_electron_gradient::OneElectronGradientStep;
use crate::steps::scf::ScfStep;
use crate::steps::{
    Files, Report, aux_basis, lock_eri_and_every_gpu, read_file, table, write_file,
};
use crate::write::write_json;

/// Step `S`'s file `file`, an `n_atom × 3` at `3 A + k`, written in C
/// order as it is held when the step writes, at its end, under a temporary
/// name then renamed ([`fb_io::npy::write_npy_c`]). Nothing with `output`
/// unset (a test's).
///
/// # Errors
/// `Io`, naming the file that cannot be written.
pub(crate) fn write_rows<S: Step<MainBus>>(shared: &Shared, file: &str, g: &[f64]) -> Status {
    let config = &shared.config;
    match &config.output {
        Some(dir) if config.writes(S::NAME) => {
            fb_io::npy::write_npy_c(&dir.join(file), &[shared.dims.n_atom, 3], g)
        }
        _ => Ok(()),
    }
}

/// Step `S`'s file `file` from `input`, an `n_atom × 3`, into `g` at
/// `3 A + k`, for its load; setup checked its shape.
///
/// # Errors
/// [`fb_io::npy::read_npy_c_into`]'s: `Io` for a file gone or cut short
/// since setup.
pub(crate) fn read_rows<S: Step<MainBus>>(shared: &Shared, file: &str, g: &mut [f64]) -> Status {
    let input = shared
        .config
        .input
        .as_ref()
        .ok_or_else(|| Error::config(format!("[{}] load = true with no input", S::NAME)))?;
    fb_io::npy::read_npy_c_into(&input.join(file), &[shared.dims.n_atom, 3], g)
}

/// Step `S`'s JSON `file` from `input`, read as the record `R`: the fields
/// its `Output` holds. The reader of `gradient.json` for both gradient
/// steps, and of the gradients' other records.
///
/// # Errors
/// `Io` for a file that cannot be read; `InvalidConfig`, naming the step's
/// table and the file, for one that does not parse as the record.
pub(crate) fn read_record<S: Step<MainBus>, R: DeserializeOwned>(
    shared: &Shared,
    file: &str,
) -> Result<R> {
    let refused = |why: String| Error::config(format!("[{}] load = true: {why}", S::NAME));
    let Some(input) = &shared.config.input else {
        return Err(refused("no input is set".to_owned()));
    };
    let path = input.join(file);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| refused(format!("'{}': {e}", path.display())))
}

/// Setup's checks of step `S`'s load beyond the files' sizes: none beside
/// `[gradient] terms`, whose exchange parts no file holds, and its record
/// `file` parsing.
///
/// # Errors
/// Each `InvalidConfig`, naming the step's table.
fn check_record<S: Step<MainBus>, R: DeserializeOwned>(
    shared: &Shared,
    terms: bool,
    file: &str,
) -> Result<()> {
    if !shared.config.loads(S::NAME) {
        return Ok(());
    }
    if terms {
        return Err(Error::config(format!(
            "[{}] load = true: [gradient] terms = true splits terms no file holds; \
             a load reads the fused gradient alone",
            S::NAME
        )));
    }
    read_record::<S, R>(shared, file).map(drop)
}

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
    #[must_use]
    pub fn three_center(&self) -> &[f64] {
        &self.three_center
    }

    /// W: `Wᴶ + Wᴷ`, or `Wᴶ` alone under `[gradient] terms`.
    #[must_use]
    pub fn w(&self) -> &[f64] {
        &self.w
    }

    /// Exchange's three-center term and `Wᴷ`, under `[gradient] terms`.
    pub(crate) fn exchange(&self) -> Option<(&[f64], &[f64])> {
        self.exchange.as_ref().map(|(g, w)| (&g[..], &w[..]))
    }

    /// The fitted occupied pairs, `n_aux × n_occ²`, pair `(i, j)` the
    /// column `i + n_occ j`: what the Hessian's explicit pass reads.
    #[must_use]
    pub fn pairs(&self) -> &[f64] {
        &self.pairs
    }
}

/// `df_gradient.json`'s name.
const DF_RECORD: &str = "df_gradient.json";
/// The three-center term's file, `n_atom × 3`.
const THREE_CENTER: &str = "three_center_gradient.npy";
/// W's file, `n_aux × n_aux`.
const METRIC_WEIGHT: &str = "metric_weight.npy";
/// The fitted pairs' file, `n_aux × n_occ × n_occ`.
const PAIRS: &str = "fitted_pairs.npy";

/// The field of `df_gradient.json` a load reads: the pass's widest aux
/// batch, in rows.
#[derive(Deserialize)]
struct DfRecord {
    aux_batch_width: usize,
}

/// `df_gradient`'s files into `output` when it writes, at its end
/// (`docs/step_files.md`, "Writing"). Nothing with `output` unset.
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_df_files(out: &DfGradientOutput, shared: &Shared) -> Status {
    let config = &shared.config;
    let Some(dir) = config
        .output
        .as_ref()
        .filter(|_| config.writes(DfGradientStep::NAME))
    else {
        return Ok(());
    };
    let (q, n_occ) = (shared.dims.eri.n_aux, shared.dims.n_beta);
    write_rows::<DfGradientStep>(shared, THREE_CENTER, &out.three_center)?;
    write_file::<DfGradientStep>(shared, METRIC_WEIGHT, &[q, q], &out.w)?;
    write_file::<DfGradientStep>(shared, PAIRS, &[q, n_occ, n_occ], &out.pairs)?;
    write_json(
        &dir.join(DF_RECORD),
        &json!({ "aux_batch_width": out.width }),
    )
}

impl Step<MainBus> for DfGradientStep {
    const NAME: &'static str = "df_gradient";
    type Output = DfGradientOutput;
    type Reads = (EriStep, ScfStep, MoStoreStep);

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
    /// for a basis past the derivative kernels' momenta
    /// ([`EriManager::derivatives_reach`]: g orbitals, l = 8 aux), and
    /// when the ERI buffer `[eri] mem_per_gpu` gives holds no batch of one
    /// aux shell ([`EriManager::gradient_fits`]), so `--budget-only` and the
    /// plan refuse what the pass would refuse after the SCF. A write or a
    /// load beside `[gradient] terms`, and a `df_gradient.json` that is not
    /// the record, `InvalidConfig` naming `[df_gradient]`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfGradientOutput> {
        let options = table::<GradientStep, _>(shared.config.gradient.as_ref())?;
        if options.terms && shared.config.writes(Self::NAME) {
            // Its files would hold Coulomb's parts alone, which a load
            // without the key would read as the fused ones.
            return Err(Error::config(format!(
                "[{}] write = true: [gradient] terms = true leaves Coulomb's parts alone \
                 in its files, which a load would read as the fused ones",
                Self::NAME
            )));
        }
        check_record::<Self, DfRecord>(shared, options.terms, DF_RECORD)?;
        let aux = aux_basis::<Self>(shared)?;
        let eri = table::<EriStep, _>(shared.config.eri.as_ref())?;
        let dims = &shared.dims;
        EriManager::derivatives_reach(&dims.eri)?;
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
    /// scale −1, for `½ tr(D J) − ¼ tr(D K)`, with A and u from the MO
    /// store's occupied block where `mo_store` built it and pass one
    /// where it did not (`docs/gradient.md`, "Steps"); or, loading, the
    /// step's files in its place.
    ///
    /// # Errors
    /// The pass's ([`EriManager::gradient`]), its `Unsupported` for a
    /// buffer that holds no batch refused already by `mem_budget`; the
    /// wrapper names the step. A file's `Io`.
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
        if shared.loads(Self::NAME) {
            let q = dims.eri.n_aux;
            read_rows::<Self>(shared, THREE_CENTER, &mut out.three_center)?;
            read_file::<Self>(shared, METRIC_WEIGHT, &[q, q], &mut out.w)?;
            read_file::<Self>(shared, PAIRS, &[q, n_occ, n_occ], &mut out.pairs)?;
            out.width = read_record::<Self, DfRecord>(shared, DF_RECORD)?.aux_batch_width;
            return write_df_files(out, shared);
        }
        let scf = view.read(ScfStep);
        let manager = view.read(EriStep);
        let manager = manager.fitted()?;
        // The store, where it was built, is the closed shell's at this C,
        // whose D is `2 C Cᵀ`: its occupied block is pass one's A.
        let store = view.read(MoStoreStep);
        let occupied = Some(store.oo()).filter(|oo| !oo.is_empty());
        manager.gradient(
            &dims.eri,
            (&shared.basis, aux),
            held,
            scratch,
            part(scf.d_device(), 0, n * n),
            &[(part(scf.c_device(), 0, n * n_occ), n_occ, -1.0)],
            occupied,
            &mut out.pairs[..],
            GradientInto {
                three_center: &mut out.three_center[..],
                w: &mut out.w[..],
                exchange: out.exchange.as_mut().map(|(g, w)| (&mut g[..], &mut w[..])),
            },
        )?;
        out.width = manager.gradient_width();
        write_df_files(out, shared)
    }
}

/// `df_gradient.json`, `three_center_gradient.npy`, `metric_weight.npy`
/// and `fitted_pairs.npy` (the module doc's "Their files").
impl Files for DfGradientStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        let (q, n_occ) = (dims.eri.n_aux, dims.n_beta);
        Vec::from([
            (DF_RECORD, Vec::new()),
            (THREE_CENTER, Vec::from([dims.n_atom, 3])),
            (METRIC_WEIGHT, Vec::from([q, q])),
            (PAIRS, Vec::from([q, n_occ, n_occ])),
        ])
    }
}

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
pub(crate) const TERMS: [&str; 6] = [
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
    /// without, and none for a loaded step, whose load refuses the key.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len();
        self.terms
            .iter()
            .flat_map(move |t| TERMS.iter().zip(t.chunks_exact(len.max(1))))
            .map(|(name, term)| (*name, term))
    }

    /// The SCF's final commutator, which `gradient.json` records beside
    /// the gradient.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.residual
    }
}

/// `gradient.json`'s name.
pub(crate) const RECORD: &str = "gradient.json";
/// The gradient's file, `n_atom × 3`.
pub(crate) const FILE: &str = "gradient.npy";

/// The field of `gradient.json` a load reads. Its `sum_over_atoms`,
/// `max_abs`, `rms` and `terms` are a report's, never read back.
#[derive(Deserialize)]
struct Record {
    residual: f64,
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
    /// `InvalidConfig` with no `[gradient]`, and for a load beside
    /// `[gradient] terms` or a `gradient.json` that is not the record.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<GradientOutput> {
        let options = table::<Self, _>(shared.config.gradient.as_ref())?;
        check_record::<Self, Record>(shared, options.terms, RECORD)?;
        let len = 3 * shared.dims.n_atom;
        Ok(GradientOutput {
            total: budget.heap(len),
            terms: options.terms.then(|| budget.heap(TERMS.len() * len)),
            residual: 0.0,
        })
    }

    /// `Σ W d(P|Q)/dR` at each W of the pass inside the host pool, then
    /// each term and their sum; or, loading, the step's files in their
    /// place.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`. A file's `Io`.
    fn run(
        out: &mut GradientOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        if shared.loads(Self::NAME) {
            read_rows::<Self>(shared, FILE, &mut out.total)?;
            out.residual = read_record::<Self, Record>(shared, RECORD)?.residual;
            return write_gradient_files(out, shared);
        }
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
        write_gradient_files(out, shared)
    }
}

/// `gradient.json` and `gradient.npy` (the module doc's "Their files").
impl Files for GradientStep {
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from([(RECORD, Vec::new()), (FILE, Vec::from([dims.n_atom, 3]))])
    }
}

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
}

/// `gradient`'s files into `output` when it writes, at its end
/// (`docs/step_files.md`, "Writing"), through [`write_record`].
///
/// # Errors
/// `Io`, naming the file that cannot be written.
fn write_gradient_files(out: &GradientOutput, shared: &Shared) -> Status {
    write_record::<GradientStep>(
        shared,
        out.total(),
        out.terms.as_deref(),
        &[("residual", out.residual)],
    )
}

/// A gradient step `S`'s files into `output` when it writes, at its end
/// (`docs/step_files.md`, "Writing"): [`FILE`], `total`, `n_atom × 3`
/// float64, and [`RECORD`], the per-axis sum over the atoms
/// (`sum_over_atoms`), the largest and RMS components (`max_abs`, `rms`),
/// each of `residuals` under its name, and with `terms`, the six terms
/// stacked in [`TERMS`]' order, each as `n_atom` rows of three under its
/// name. Nothing with `output` unset. The writer of both gradient steps,
/// whose load reads the record back through [`read_record`].
///
/// # Errors
/// `Io`, naming the file that cannot be written.
pub(crate) fn write_record<S: Step<MainBus>>(
    shared: &Shared,
    total: &[f64],
    terms: Option<&[f64]>,
    residuals: &[(&str, f64)],
) -> Status {
    let config = &shared.config;
    let Some(dir) = config.output.as_ref().filter(|_| config.writes(S::NAME)) else {
        return Ok(());
    };
    let n_atom = shared.dims.n_atom;
    write_rows::<S>(shared, FILE, total)?;
    let (largest, rms) = largest_and_rms(total);
    let sum: Vec<f64> = (0..3)
        .map(|k| (0..n_atom).map(|a| total[3 * a + k]).sum())
        .collect();
    let mut record = json!({
        "sum_over_atoms": sum,
        "max_abs": largest,
        "rms": rms,
    });
    for (name, value) in residuals {
        record[*name] = Value::from(*value);
    }
    if let Some(terms) = terms {
        record["terms"] = TERMS
            .iter()
            .zip(terms.chunks_exact(total.len().max(1)))
            .map(|(name, t)| ((*name).to_owned(), rows(t)))
            .collect::<serde_json::Map<_, _>>()
            .into();
    }
    write_json(&dir.join(RECORD), &record)
}
