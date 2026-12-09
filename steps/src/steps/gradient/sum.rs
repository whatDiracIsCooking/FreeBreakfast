//! `gradient` (`docs/gradient.md`, "Steps"), a host step: the metric's
//! `Σ W d(P|Q)/dR` at the pass's W, the sum of every term with
//! `one_electron_gradient`'s, and the products. Where the plan holds
//! `hessian_shell`, an optional read, the metric's term is its `M¹`
//! contracted with W, and no integral is computed (`docs/hessian.md`,
//! "The one-electron store").
//!
//! **Its files** (the parent module's "Their files"), on by default:
//! `gradient.npy`, the total, and `gradient.json` ([`record`](super::record)),
//! whose `residual` a load reads and whose `sum_over_atoms`, `max_abs`,
//! `rms` and `terms` are a report's, never read back.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab, Lease};
use fb_core_gpu::flow::{Demands, Held, Slot, Step, StepStreams, View};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::df_metric_hessian::metric_first_contract;
use serde::Deserialize;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray, read_back};
use crate::registry::Table;
use crate::steps::casscf::CasscfStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::mp2::Mp2Step;
use crate::steps::one_electron_gradient::OneElectronGradientStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, StepKind, aux_basis};

use super::df::DfGradientStep;
use super::{FILE, RECORD, TERMS, Terms, check_record, largest_and_rms, record};

/// The `gradient` step.
#[derive(Clone, Copy)]
pub struct GradientStep;

/// `[gradient]`: the analytic nuclear gradient of the closed-shell
/// DF-RHF, every key at its default when absent (`docs/gradient.md`,
/// "Config"). Setup refuses an open shell, `Unsupported` at the line of
/// `[molecule]`'s spin: the gradient is the closed shell's. An unknown key
/// is refused as parsing refuses one, naming it and its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, GradientStep};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// assert!(!config.options::<GradientStep>().terms);
/// let text = format!("{base}[gradient]\nterms = true\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// assert!(config.options::<GradientStep>().terms);
/// let error = Config::parse(&format!("{base}[gradient]\nfused = true\n"), Path::new("."))
///     .unwrap_err();
/// assert!(error.message.starts_with("config:8: unknown field `fused`"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct GradientTable {
    /// The terms apart: the gradient pass split into its Coulomb and
    /// exchange parts, and `gradient.json` holding each of the six terms
    /// beside their sum. Default false: one fused pass, the sum alone.
    pub terms: bool,
    /// The CASSCF's root whose gradient `[gradient]` asks for under
    /// `[casscf]`, 0-based, below `[casscf] nroots`; of a state average, the
    /// root's at the averaged orbitals (`docs/casscf_gradient.md`,
    /// "Config"). Absent, root 0; refused, `InvalidConfig` at the table's
    /// line, under any other method.
    pub root: Option<usize>,
    /// Whether the `gradient` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `gradient` step writes its files at its end, `gradient.json` and `gradient.npy`;
    /// absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Table for GradientTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the config asks for the gradient: under `[mp2]` or
    /// `[casscf]`, whose gradients' files are `[mp2_gradient]`'s and
    /// `[casscf_gradient]`'s, a load or write refused, `[gradient]` giving
    /// them `terms` alone. Under `[casscf]`, a `root` past the last root
    /// refused, `InvalidConfig` naming the key, and a
    /// `dynamic_weights_beta`, `Unsupported` naming the key: the dynamically
    /// weighted gradient is not built. Otherwise a `root` refused,
    /// `InvalidConfig` naming the key, and an open shell, `Unsupported` at
    /// `[molecule]`'s spin line; the CASSCF's RDMs are spin-summed, so its
    /// ROHF start is taken.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<GradientStep>() {
            return Ok(());
        }
        let at = config.tables.at(GradientStep::TABLE).unwrap_or_default();
        for (written, method) in [
            (config.written::<Mp2Step>(), Mp2Step::NAME),
            (config.written::<CasscfStep>(), CasscfStep::NAME),
        ] {
            if written && (self.load || self.write.is_some()) {
                return Err(Error::config(format!(
                    "{at}: [gradient] load or write beside [{method}], whose gradient's files \
                     are [{method}_gradient]'s"
                )));
            }
        }
        if config.written::<CasscfStep>() {
            let casscf = config.options::<CasscfStep>();
            let at = config.tables.at(CasscfStep::TABLE).unwrap_or_default();
            if let Some(beta) = casscf.dynamic_weights_beta {
                return Err(Error::unsupported(format!(
                    "{at}: [casscf] dynamic_weights_beta = {beta}: [gradient] under [casscf] is \
                     a root's at fixed weights, and the dynamically weighted gradient is not \
                     built; remove the key"
                )));
            }
            let root = self.root.unwrap_or(0);
            if root >= casscf.nroots {
                let at = config.tables.at(GradientStep::TABLE).unwrap_or_default();
                return Err(Error::config(format!(
                    "{at}: [gradient] root = {root}: past the last of [casscf]'s {} roots, \
                     0-based",
                    casscf.nroots
                )));
            }
            return Ok(());
        }
        if let Some(root) = self.root {
            return Err(Error::config(format!(
                "{at}: [gradient] root = {root}: a root is the CASSCF's, and the run's method \
                 is not [casscf]; remove the key"
            )));
        }
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [gradient] is the closed-shell DF-RHF \
                 gradient",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        Ok(())
    }
}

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
    type Reads = (
        ScfStep,
        OneElectronGradientStep,
        DfGradientStep,
        Option<HessianShellStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<GradientOutput> {
        &bus.gradient
    }

    /// The pass's terms apart under `[gradient] terms`.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        on.request(DfGradientStep, Terms(shared.options::<Self>().terms));
    }

    /// The gradient on the heap, and the six terms under `[gradient]
    /// terms`. No scratch: the metric's gradient writes only its
    /// `n_atom × 3`.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside `[gradient] terms` or a
    /// `gradient.json` that is not the record.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<GradientOutput> {
        let options = shared.options::<Self>();
        check_record::<Self, Record>(shared, options.terms, RECORD)?;
        let len = 3 * shared.dims.n_atom;
        Ok(GradientOutput {
            total: budget.heap(len),
            terms: options.terms.then(|| budget.heap(TERMS.len() * len)),
            residual: 0.0,
        })
    }

    /// `Σ W d(P|Q)/dR` at each W of the pass inside the host pool, from
    /// `hessian_shell`'s `M¹` where the plan holds it, then each term and
    /// their sum.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`.
    fn compute(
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
        let store = view.read_optional(HessianShellStep);
        let contract = |w: &[f64]| match &store {
            Some(store) => metric_first_contract(aux, store.metric_first(), w),
            None => metric_gradient(aux, w),
        };
        let (metric, metric_k) = shared.host_pool().install(|| {
            (
                contract(pass.w()),
                pass.exchange().map(|(_, w)| contract(w)),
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

    fn load(
        out: &mut GradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &GradientOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `gradient.json` and `gradient.npy` (the module doc's "Its files").
impl Entry for GradientStep {
    type Options = GradientTable;
    const KIND: StepKind = StepKind::Property;

    fn files(_: &Config, dims: &Dims) -> Vec<File<GradientOutput>> {
        let total: HostArray<GradientOutput> = (|out| &out.total, |out| &mut out.total);
        Vec::from([
            File::<GradientOutput>::record(
                RECORD,
                |out, _| record(out.total(), &[("residual", out.residual)], out.terms()),
                |out, _, record| {
                    out.residual = read_back::<Self, Record>(RECORD, record)?.residual;
                    Ok(())
                },
            ),
            File::host(FILE, Vec::from([dims.n_atom, 3]), true, total),
        ])
    }

    fn lines(out: &GradientOutput, _: &Shared) -> Vec<String> {
        let (largest, rms) = largest_and_rms(out.total());
        Vec::from([format!(
            "gradient: max |dE/dR| = {largest:.6e}, rms {rms:.6e} hartree/bohr"
        )])
    }
}
