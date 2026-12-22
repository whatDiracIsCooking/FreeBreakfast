//! The SCF solution's spin-resolved IAO populations and charges, the
//! `population` step: a gpu0 step under gpu0's lock. It builds the
//! intrinsic atomic orbitals over MINAO of every occupied column of the
//! SCF's C ([`fb_localization::iao`]), reads `C_IAO = IAOᵀ S C` on the
//! host after its last enqueue, the solver-flag site
//! (`docs/gpu_layer.md`, "The runtime"), and sums each atom's α and β
//! populations, its charge and its spin population there
//! ([`fb_localization::population`]). No localization: the populations
//! are invariant under a rotation within either occupied block.
//!
//! **Its file** (`docs/step_files.md`, "Files"): `population.json`,
//! `alpha_populations`, `beta_populations`, `charges` and
//! `spin_populations`, one double per atom in atom order each, in its
//! shortest round-trip form, written at the step's end by default and
//! read in place of the work by its load. No `.npy`: nothing downstream
//! reads `C_IAO`. `mem_budget` refuses a `population.json` that is not
//! the record of the run's atoms, so a dry budget does too.
//!
//! | Step | Runs on | Locks | `Output` | Scratch |
//! |---|---|---|---|---|
//! | [`PopulationStep`] | gpu0 | gpu0 | the four per-atom arrays on the host; MINAO over the atoms | the IAOs' at `n_alpha` columns ([`fb_localization::iao`]), then `C_IAO`'s pinned end |

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Layout, Lease, LockId, Span};
use fb_core_gpu::device::{part, syevd_lwork};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_localization::iao::{Minimal, iao_layout, intrinsic_atomic_orbitals};
use fb_localization::population::{Populations, populations};
use serde::Deserialize;
use serde_json::json;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::registry::Table;
use crate::steps::orthogonalizer::OrthogonalizerStep;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::scf::localization::{inverse_sqrt, place_minimal};
use crate::steps::{Entry, GPU0, StepKind, read_record};

/// `[scf.population]`: the SCF solution's IAO populations
/// ([`PopulationStep`]), its presence planning the step under any run's
/// method and making `[scf]`.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, PopulationStep};
///
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf.population]\n";
/// let config = Config::parse(text, Path::new(".")).unwrap();
/// assert!(config.written::<PopulationStep>() && config.writes("population"));
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct PopulationTable {
    /// Whether the `population` step reads `population.json` from the
    /// run's input instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `population` step writes `population.json` at its
    /// end; absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Table for PopulationTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }
}

/// `population.json`'s name.
const RECORD: &str = "population.json";

/// The SCF solution's IAO populations (`[scf.population]`): `population`,
/// after the SCF, on gpu0 under gpu0's lock, its table's presence planning
/// it under any run's method. Each atom A's α and β populations over the
/// IAOs of MINAO, its charge `Z_A − α_A − β_A` and its spin population
/// `α_A − β_A` ([`fb_localization::population`]); at a closed shell α and
/// β are the same bits and every spin population is zero.
#[derive(Clone, Copy)]
pub struct PopulationStep;

/// Each atom's populations, charge and spin population, in atom order.
pub struct PopulationOutput {
    alpha: HeapBuf<f64>,
    beta: HeapBuf<f64>,
    charges: HeapBuf<f64>,
    spin: HeapBuf<f64>,
    minimal: Minimal,
}

impl PopulationOutput {
    /// Each atom's α population, electrons.
    #[must_use]
    pub fn alpha_populations(&self) -> &[f64] {
        &self.alpha
    }

    /// Each atom's β population, electrons.
    #[must_use]
    pub fn beta_populations(&self) -> &[f64] {
        &self.beta
    }

    /// Each atom's charge, `Z_A − α_A − β_A`, elementary charges.
    #[must_use]
    pub fn charges(&self) -> &[f64] {
        &self.charges
    }

    /// Each atom's spin population, `α_A − β_A`, electrons.
    #[must_use]
    pub fn spin_populations(&self) -> &[f64] {
        &self.spin
    }
}

/// The IAOs' tenants at the run's `n_ao`, MINAO's `m` and `n_alpha`, at
/// syevd's `lwork`, then `C_IAO`'s pinned end.
fn layout(
    dims: &Dims,
    m: usize,
    lwork: usize,
) -> (Layout, Layout, fb_localization::iao::IaoSpans, Span<f64>) {
    let (mut dev, mut pin) = (Layout::new(), Layout::new());
    let spans = iao_layout(&mut dev, &mut pin, (dims.n_ao, m, dims.n_alpha), lwork);
    let h_c_iao = pin.span(m * dims.n_alpha);
    (dev, pin, spans, h_c_iao)
}

impl Step<MainBus> for PopulationStep {
    const NAME: &'static str = "population";
    type Output = PopulationOutput;
    type Reads = (OverlapStep, OrthogonalizerStep, ScfStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<PopulationOutput> {
        &bus.population
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// MINAO over the atoms, the IAOs' scratch and `C_IAO`'s pinned end
    /// on gpu0, its lock, and the four arrays on the heap.
    ///
    /// # Errors
    /// `InvalidConfig`, loading, for a `population.json` that is not the
    /// record of the run's atoms; `Unsupported` with no occupied orbital,
    /// and [`Minimal::new`]'s refusals, naming `[scf.population]`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<PopulationOutput> {
        let dims = &shared.dims;
        if shared.options::<Self>().load {
            check(&read_record::<Self, Record>(shared, RECORD)?, dims)?;
        }
        if dims.n_alpha == 0 {
            return Err(Error::unsupported(
                "[scf.population]: no occupied orbital to take populations of",
            ));
        }
        let minimal = place_minimal(shared, "[scf.population]")?;
        let (m, k) = (minimal.n(), dims.n_alpha);
        let lwork = syevd_lwork([k, m, m - k], |r| shared.syevd_lwork(budget, r))?;
        let (dev, pin, _, _) = layout(dims, m, lwork);
        budget.scratch(GPU0, Kind::Device, dev.bytes());
        budget.scratch(GPU0, Kind::Pinned, pin.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(PopulationOutput {
            alpha: budget.heap(dims.n_atom),
            beta: budget.heap(dims.n_atom),
            charges: budget.heap(dims.n_atom),
            spin: budget.heap(dims.n_atom),
            minimal,
        })
    }

    /// The IAOs of the SCF's `n_alpha` occupied columns, `C_IAO` read on
    /// the host, and the sums.
    ///
    /// # Errors
    /// [`intrinsic_atomic_orbitals`]' failures, and the copy's.
    fn compute(
        out: &mut PopulationOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (n, k, m) = (dims.n_ao, dims.n_alpha, out.minimal.n());
        let (overlap, x, scf) = (
            view.read(OverlapStep),
            view.read(OrthogonalizerStep),
            view.read(ScfStep),
        );
        let gpu = held.gpu(GPU0);
        let lwork = syevd_lwork([k, m, m - k], |r| gpu.syevd_lwork(r))?;
        let (_, _, spans, h_c_iao) = layout(dims, m, lwork);
        let c = part(scf.c_device(), 0, n * k);
        let (_, c_iao) = intrinsic_atomic_orbitals(
            (gpu, &inverse_sqrt),
            shared.host_pool(),
            scratch,
            spans,
            &out.minimal,
            (overlap.s(), x.x()),
            &c,
            (n, k),
        )?;
        let read = gpu
            .stream()
            .download(scratch.pinned(GPU0, h_c_iao), &c_iao)?;
        #[allow(
            clippy::disallowed_methods,
            reason = "the population step reads C_IAO on the host after its last enqueue, the solver-flag site (docs/gpu_layer.md, \"The runtime\")"
        )]
        let c_iao = read.sync()?;
        let into = Populations {
            alpha: &mut out.alpha,
            beta: &mut out.beta,
            charges: &mut out.charges,
            spin: &mut out.spin,
        };
        let over = (&shared.molecule, &out.minimal.basis);
        populations(over, &c_iao, (dims.n_beta, k), into);
        Ok(())
    }

    fn load(
        out: &mut PopulationOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &PopulationOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `population.json`, the module doc's "Its file": every field a load
/// reads.
#[derive(Deserialize)]
struct Record {
    alpha_populations: Vec<f64>,
    beta_populations: Vec<f64>,
    charges: Vec<f64>,
    spin_populations: Vec<f64>,
}

impl Record {
    /// The four arrays, in the file's order.
    fn arrays(&self) -> [&[f64]; 4] {
        [
            &self.alpha_populations,
            &self.beta_populations,
            &self.charges,
            &self.spin_populations,
        ]
    }
}

/// Refuse a record whose arrays are not one double an atom.
///
/// # Errors
/// That refusal, `InvalidConfig` naming the table and the file.
fn check(record: &Record, dims: &Dims) -> Status {
    if let Some(a) = record.arrays().iter().find(|a| a.len() != dims.n_atom) {
        return Err(Error::config(format!(
            "[scf.population] load = true: '{RECORD}' holds {} values an array, not the run's {} \
             atoms",
            a.len(),
            dims.n_atom
        )));
    }
    Ok(())
}

/// `population.json` read back into `out`, refused as [`check`] refuses.
fn set_record(out: &mut PopulationOutput, shared: &Shared, record: serde_json::Value) -> Status {
    let record: Record = serde_json::from_value(record)
        .map_err(|e| Error::config(format!("[scf.population] load = true: '{RECORD}' {e}")))?;
    check(&record, &shared.dims)?;
    let into = [
        &mut out.alpha,
        &mut out.beta,
        &mut out.charges,
        &mut out.spin,
    ];
    for (to, from) in into.into_iter().zip(record.arrays()) {
        to.copy_from_slice(from);
    }
    Ok(())
}

/// `population.json` built from `out`.
fn record(out: &PopulationOutput, _: &Shared) -> serde_json::Value {
    json!({
        "alpha_populations": out.alpha_populations(),
        "beta_populations": out.beta_populations(),
        "charges": out.charges(),
        "spin_populations": out.spin_populations(),
    })
}

/// `population.json`; one line an atom, its charge and spin population.
impl Entry for PopulationStep {
    type Options = PopulationTable;
    const KIND: StepKind = StepKind::Bound;
    const TABLE: &'static str = "scf.population";

    fn files(_: &Config, _: &Dims) -> Vec<File<PopulationOutput>> {
        Vec::from([File::record(RECORD, record, set_record)])
    }

    fn lines(out: &PopulationOutput, shared: &Shared) -> Vec<String> {
        let atoms = shared.molecule.atoms();
        (atoms.iter().zip(out.charges()).zip(out.spin_populations()))
            .enumerate()
            .map(|(a, ((atom, q), s))| {
                format!(
                    "population: atom {a} {}: charge {q:+.6}, spin population {s:+.6}",
                    atom.element.symbol()
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;
    use fb_core_gpu::budget::Backing;
    use fb_core_gpu::flow::Executor;

    use crate::bus::{Config, MainBus};

    /// MINAO carries no potassium: `[scf.population]` over KH is refused
    /// at its budget, `Unsupported`, naming its own table and the
    /// element, before anything runs.
    #[test]
    fn an_element_minao_lacks_is_refused_naming_the_table() {
        let dir = std::env::temp_dir().join(format!("fb_population_k_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("kh.xyz"), "2\n\nK 0 0 0\nH 0 0 2.24\n").unwrap();
        let text = "[molecule]\nxyz = \"kh.xyz\"\n[basis]\nname = \"def2-svp\"\n\
                    [eri]\naux_basis = \"def2-universal-jkfit\"\n[scf]\n[scf.population]\n";
        let config = Config::parse(text, &dir).unwrap();
        let plan = crate::plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
        let Err(error) = plan.budget(&Executor::new(2)) else {
            panic!("potassium is refused");
        };
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{}", error.message);
        assert!(
            error
                .message
                .contains("[scf.population]: MINAO carries no K (Z = 19)"),
            "{}",
            error.message
        );
    }
}
