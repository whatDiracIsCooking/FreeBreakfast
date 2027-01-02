//! The SCF solution's spin-resolved IAO populations and charges, the
//! `population` step: a gpu0 step under gpu0's lock. It builds the
//! intrinsic atomic orbitals over MINAO of every occupied column of the
//! SCF's C ([`fb_localization::iao`]), reads `C_IAO = IAOᵀ S C` on the
//! host after its last enqueue, the solver-flag site
//! (`docs/gpu_layer.md`, "The runtime"), and sums each atom's α and β
//! populations, its charge and its spin population there
//! ([`fb_localization::population`]). No localization: the populations
//! are invariant under a rotation within either occupied block. Each atom
//! `d_block_atoms` names has its d block too, its two spins' 5 × 5
//! eigensolves enqueued before that read and read with it.
//!
//! **Its file** (`docs/step_files.md`, "Files"): `population.json`,
//! `alpha_populations`, `beta_populations`, `charges` and
//! `spin_populations`, one double per atom in atom order each, then
//! `d_threshold` and `d_blocks`, one object a requested atom in the
//! order given ([`DBlock`]'s fields), each double in its shortest
//! round-trip form, written at the step's end by default and read in
//! place of the work by its load. No `.npy`: nothing downstream reads
//! `C_IAO`. `mem_budget` refuses a `population.json` that is not the
//! record of the run's atoms, d block atoms and threshold, so a dry
//! budget does too.
//!
//! | Step | Runs on | Locks | `Output` | Scratch |
//! |---|---|---|---|---|
//! | [`PopulationStep`] | gpu0 | gpu0 | the four per-atom arrays and the d blocks on the host; MINAO over the atoms | the IAOs' at `n_alpha` columns ([`fb_localization::iao`]), the d blocks' ([`fb_localization::population::d_blocks`]), then the pinned ends of `C_IAO`, the eigenvalues and the flags |

use std::array::from_fn;

use fb_basis::molecule::nuclear_charge;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Layout, Lease, LockId, Span};
use fb_core_gpu::device::{part, syevd_lwork};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_localization::iao::{Minimal, iao_layout, intrinsic_atomic_orbitals};
use fb_localization::population::{
    DBlock, DBlockSpans, Populations, d_block_layout, d_blocks, d_shell, populations,
};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::orthogonalizer::OrthogonalizerStep;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::scf::localization::{inverse_sqrt, place_minimal};
use crate::steps::{Entry, GPU0, StepKind, read_record};

mod options;
mod record;

pub use options::PopulationTable;
use options::THREE_D;
use record::{RECORD, Record, check, record, set_record};

/// The `population` step forms the SCF solution's IAO populations
/// (`[scf.population]`) after the SCF, on gpu0 under gpu0's lock.
///
/// Its table's presence plans it under any run's method. Each atom A's α and
/// β populations over the IAOs of MINAO, its charge `Z_A − α_A − β_A` and its
/// spin population `α_A − β_A` ([`fb_localization::population`]); at a closed
/// shell α and β are the same bits and every spin population is zero. Each
/// atom of `d_block_atoms`' d block, its spins' eigenvalues, their counts
/// above `d_threshold` and its oxidation state.
#[derive(Clone, Copy)]
pub struct PopulationStep;

/// Each atom's populations, charge and spin population, in atom order.
pub struct PopulationOutput {
    alpha: HeapBuf<f64>,
    beta: HeapBuf<f64>,
    charges: HeapBuf<f64>,
    spin: HeapBuf<f64>,
    d_blocks: HeapBuf<DBlock>,
    /// Each d block's first MINAO row.
    d_rows: HeapBuf<usize>,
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

    /// The d blocks of `d_block_atoms`, in its order.
    #[must_use]
    pub fn d_blocks(&self) -> &[DBlock] {
        &self.d_blocks
    }
}

/// The scratch: the IAOs' tenants at the run's `n_ao`, MINAO's `m` and
/// `n_alpha`, at syevd's `lwork`, the d blocks' at `atoms` and syevd's
/// `lwork` at order 5, then the pinned ends of `C_IAO`, the eigenvalues
/// and the flags.
struct Scratch {
    dev: Layout,
    pin: Layout,
    iao: fb_localization::iao::IaoSpans,
    d: DBlockSpans,
    h_c_iao: Span<f64>,
    h_values: Span<f64>,
    h_info: Span<i32>,
}

/// [`Scratch`] at those sizes.
fn layout(dims: &Dims, m: usize, lwork: usize, (atoms, d_lwork): (usize, usize)) -> Scratch {
    let (mut dev, mut pin) = (Layout::new(), Layout::new());
    let iao = iao_layout(&mut dev, &mut pin, (dims.n_ao, m, dims.n_alpha), lwork);
    let d = d_block_layout(&mut dev, atoms, d_lwork);
    let h_c_iao = pin.span(m * dims.n_alpha);
    let (h_values, h_info) = (pin.span(10 * atoms), pin.span(2 * atoms));
    Scratch {
        dev,
        pin,
        iao,
        d,
        h_c_iao,
        h_values,
        h_info,
    }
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

    /// MINAO over the atoms, the IAOs' and the d blocks' scratch and
    /// their pinned ends on gpu0, its lock, and the four arrays and the d
    /// blocks on the heap.
    ///
    /// # Errors
    /// `InvalidConfig` for a `d_block_atoms` atom outside Sc–Zn, and,
    /// loading, for a `population.json` that is not the record of the
    /// run's atoms; `Unsupported` with no occupied orbital, and
    /// [`Minimal::new`]'s refusals, naming `[scf.population]`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<PopulationOutput> {
        let (dims, options) = (&shared.dims, shared.options::<Self>());
        let atoms = &options.d_block_atoms;
        let at = (shared.config.tables.at(Self::TABLE)).unwrap_or_default();
        for &a in atoms {
            let z = nuclear_charge(&shared.molecule.atoms()[a]);
            if !THREE_D.contains(&z) {
                return Err(Error::config(format!(
                    "{at}: [scf.population] d_block_atoms = {atoms:?}: atom {a} is {} (Z = \
                     {z}), not one of Sc–Zn (Z 21–30), whose MINAO d shell is the valence 3d",
                    shared.molecule.atoms()[a].element.symbol()
                )));
            }
        }
        if options.load {
            check(&read_record::<Self, Record>(shared, RECORD)?, shared)?;
        }
        if dims.n_alpha == 0 {
            return Err(Error::unsupported(
                "[scf.population]: no occupied orbital to take populations of",
            ));
        }
        let minimal = place_minimal(shared, "[scf.population]")?;
        let (m, k) = (minimal.n(), dims.n_alpha);
        let lwork = syevd_lwork([k, m, m - k], |r| shared.syevd_lwork(budget, r))?;
        let d_lwork = syevd_lwork(atoms.iter().map(|_| 5), |r| shared.syevd_lwork(budget, r))?;
        let scratch = layout(dims, m, lwork, (atoms.len(), d_lwork));
        budget.scratch(GPU0, Kind::Device, scratch.dev.bytes());
        budget.scratch(GPU0, Kind::Pinned, scratch.pin.bytes());
        budget.locks([LockId::Gpu(GPU0)]);
        let mut d_rows = budget.heap(atoms.len());
        for (row, &a) in d_rows.iter_mut().zip(atoms) {
            *row = d_shell(&minimal.basis, a).ok_or_else(|| {
                Error::unsupported(format!(
                    "[scf.population]: MINAO's {} has no one d shell",
                    shared.molecule.atoms()[a].element.symbol()
                ))
            })?;
        }
        Ok(PopulationOutput {
            alpha: budget.heap(dims.n_atom),
            beta: budget.heap(dims.n_atom),
            charges: budget.heap(dims.n_atom),
            spin: budget.heap(dims.n_atom),
            d_blocks: budget.heap(atoms.len()),
            d_rows,
            minimal,
        })
    }

    /// The IAOs of the SCF's `n_alpha` occupied columns, the d blocks'
    /// eigensolves, `C_IAO`, the eigenvalues and the flags read on the
    /// host in one wait, and the sums and the counts.
    ///
    /// # Errors
    /// [`intrinsic_atomic_orbitals`]' and [`d_blocks`]' failures, the
    /// copies', and `Numerical` for a d block's eigensolve that failed.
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
        let atoms = out.d_rows.len();
        let d_lwork = syevd_lwork((0..atoms).map(|_| 5), |r| gpu.syevd_lwork(r))?;
        let spans = layout(dims, m, lwork, (atoms, d_lwork));
        let c = part(scf.c_device(), 0, n * k);
        let (_, c_iao) = intrinsic_atomic_orbitals(
            (gpu, &inverse_sqrt),
            shared.host_pool(),
            scratch,
            spans.iao,
            &out.minimal,
            (overlap.s(), x.x()),
            &c,
            (n, k),
        )?;
        let (values, info) = d_blocks(
            gpu,
            scratch,
            spans.d,
            (&c_iao, m),
            &out.d_rows,
            (dims.n_beta, k),
        )?;
        let on = gpu.stream();
        let read = (on.download(scratch.pinned(GPU0, spans.h_c_iao), &c_iao)?)
            .join(on.download(scratch.pinned(GPU0, spans.h_values), &values)?)?
            .join(on.download(scratch.pinned(GPU0, spans.h_info), &info)?)?;
        #[expect(
            clippy::disallowed_methods,
            reason = "the population step reads C_IAO, the d blocks' eigenvalues and their solver flags on the host after its last enqueue, the solver-flag site (docs/gpu_layer.md, \"The runtime\")"
        )]
        let ((c_iao, h_values), flags) = read.sync()?;
        if let Some(flag) = flags.iter().find(|&&f| f != 0) {
            return Err(Error::numerical(format!(
                "[scf.population]: a d block's eigensolve's info = {flag}"
            )));
        }
        let into = Populations {
            alpha: &mut out.alpha,
            beta: &mut out.beta,
            charges: &mut out.charges,
            spin: &mut out.spin,
        };
        let over = (&shared.molecule, &out.minimal.basis);
        populations(over, &c_iao, (dims.n_beta, k), into);
        let threshold = shared.options::<Self>().d_threshold;
        let atoms = &shared.options::<Self>().d_block_atoms;
        for ((block, &a), w) in out.d_blocks.iter_mut().zip(atoms).zip(h_values.chunks(10)) {
            let z = nuclear_charge(&shared.molecule.atoms()[a]);
            let (alpha, beta) = (from_fn(|i| w[i]), from_fn(|i| w[5 + i]));
            *block = DBlock::new((a, z), (alpha, beta), threshold);
        }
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
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `population.json`; one line an atom, its charge and spin population,
/// then one a d block, its counts and oxidation state.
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
            .chain(out.d_blocks().iter().map(|b| {
                format!(
                    "population: atom {} {} d block: {} alpha + {} beta = {} d electrons, \
                     oxidation state {:+}",
                    b.atom,
                    atoms[b.atom].element.symbol(),
                    b.alpha_count,
                    b.beta_count,
                    b.d_count,
                    b.oxidation_state
                )
            }))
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
