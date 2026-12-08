//! `gradient` (`docs/gradient.md`, "Steps"), a host step: the metric's
//! `Σ W d(P|Q)/dR` at the pass's W, the sum of every term with
//! `one_electron_gradient`'s, and the products.
//!
//! **Its files** (the parent module's "Their files"), on by default:
//! `gradient.npy`, the total, and `gradient.json`, whose `residual` a
//! load reads and whose `sum_over_atoms`, `max_abs`, `rms` and `terms`
//! are a report's, never read back.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use serde::Deserialize;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::one_electron_gradient::OneElectronGradientStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, StepKind, aux_basis, read_record, table};

use super::df::DfGradientStep;
use super::{FILE, RECORD, TERMS, check_record, largest_and_rms, read_rows, write_record};

/// The `gradient` step.
#[derive(Clone, Copy)]
pub struct GradientStep;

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
    fn compute(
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

/// `gradient.json` and `gradient.npy` (the module doc's "Its files").
impl Entry for GradientStep {
    type Options = ();
    const KIND: StepKind = StepKind::Property;

    fn files(_: &Config, dims: &Dims) -> Vec<crate::files::File<Self::Output>> {
        crate::files::own(Vec::from([
            (RECORD, Vec::new()),
            (FILE, Vec::from([dims.n_atom, 3])),
        ]))
    }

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
