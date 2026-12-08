//! `df_gradient` (`docs/gradient.md`, "Steps"), the [`EriManager`]'s
//! gradient pass at the SCF's D and occupied C on gpu0, A and u from the
//! MO store's occupied block where `mo_store` built it.
//!
//! **Its files** (the parent module's "Their files"), off by default:
//! `three_center_gradient.npy`, `n_atom × 3`; `metric_weight.npy`, W,
//! `n_aux × n_aux`; `fitted_pairs.npy`, `n_aux × n_occ × n_occ`, the
//! pairs' store as it is; and `df_gradient.json`, `aux_batch_width`, the
//! pass's widest aux batch. A write beside `[gradient] terms` is refused
//! at setup: the first two would hold Coulomb's alone, which a load would
//! read as the fused ones.
//!
//! [`EriManager`]: crate::EriManager

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, EriManager, GradientInto};
use serde::Deserialize;
use serde_json::json;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::eri::{EriStep, densities};
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{
    Entry, aux_basis, lock_eri_and_every_gpu, log_widths, read_file, read_record, write_file,
};
use crate::write::write_json;

use super::{check_record, read_rows, write_rows};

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
    type Reads = (EriStep, ScfStep, Option<MoStoreStep>);
    type Request = super::Terms;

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
    /// `Unsupported` beside `[eri] mode = "conventional"`, first.
    /// `InvalidConfig` with no `[gradient]` or no `[eri]`. `Unsupported`
    /// for a basis past the derivative kernels' momenta
    /// ([`EriManager::derivatives_reach`]: g orbitals, l = 8 aux), and
    /// when the ERI buffer `[eri] mem_per_gpu` gives holds no batch of one
    /// aux shell ([`EriManager::gradient_fits`]), so `--budget-only` and the
    /// plan refuse what the pass would refuse after the SCF. A write or a
    /// load beside `[gradient] terms`, and a `df_gradient.json` that is not
    /// the record, `InvalidConfig` naming `[df_gradient]`. The terms are
    /// apart where a reader requests them ([`Terms`](super::Terms)).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfGradientOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let terms = budget.request::<super::Terms>().0;
        if terms && shared.config.writes(Self::NAME) {
            // Its files would hold Coulomb's parts alone, which a load
            // without the key would read as the fused ones.
            return Err(Error::config(format!(
                "[{}] write = true: [gradient] or [hessian] terms = true leaves Coulomb's \
                 parts alone in its files, which a load would read as the fused ones",
                Self::NAME
            )));
        }
        check_record::<Self, DfRecord>(shared, terms, DF_RECORD)?;
        let aux = aux_basis::<Self>(shared)?;
        let eri = shared.options::<EriStep>();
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
        let (exchange, terms) = (terms, 3 * dims.n_atom);
        let (q, n_occ) = (dims.eri.n_aux, dims.n_beta);
        Ok(DfGradientOutput {
            three_center: budget.heap(terms),
            w: budget.heap(q * q),
            exchange: exchange.then(|| (budget.heap(terms), budget.heap(q * q))),
            pairs: budget.heap(q * n_occ * n_occ),
            width: 0,
        })
    }

    /// The pass at the SCF's D and its occupied C, one exchange factor of
    /// scale −1, for `½ tr(D J) − ¼ tr(D K)`, with A and u from the MO
    /// store's occupied block where the plan holds `mo_store`, an optional
    /// read, and pass one where it does not (`docs/gradient.md`, "Steps");
    /// or, loading, the step's files in its place.
    ///
    /// # Errors
    /// The pass's ([`EriManager::gradient`]), its `Unsupported` for a
    /// buffer that holds no batch refused already by `mem_budget`; the
    /// wrapper names the step. A file's `Io`.
    fn compute(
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
        // The store, where another step had it planned, is the closed
        // shell's at this C, whose D is `2 C Cᵀ`: its occupied block is
        // pass one's A. A plan made by hand may hold one that built
        // nothing, empty.
        let store = view.read_optional(MoStoreStep);
        let occupied = store.as_ref().map(|s| s.oo()).filter(|oo| !oo.is_empty());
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
        let (w, q) = (out.width, dims.eri.n_aux);
        log_widths::<Self>(
            format_args!("one pass, its aux batches of at most {w} of the {q} rows"),
            w == 1 && w < q,
        );
        write_df_files(out, shared)
    }
}

/// `df_gradient.json`, `three_center_gradient.npy`, `metric_weight.npy`
/// and `fitted_pairs.npy` (the module doc's "Its files").
impl Entry for DfGradientStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<crate::files::File<Self::Output>> {
        let (q, n_occ) = (dims.eri.n_aux, dims.n_beta);
        crate::files::own(Vec::from([
            (DF_RECORD, Vec::new()),
            (THREE_CENTER, Vec::from([dims.n_atom, 3])),
            (METRIC_WEIGHT, Vec::from([q, q])),
            (PAIRS, Vec::from([q, n_occ, n_occ])),
        ]))
    }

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
