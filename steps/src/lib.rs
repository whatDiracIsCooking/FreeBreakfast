//! `steps`: the step layer's MainBus and every step's `mem_budget` and
//! `run`, in one crate so the bus names every `Output` with no cycle
//! (`docs/programming_model.md`, "The MainBus and its steps"). Method code
//! stays in the per-module crates the steps call: the density-fitted ERI's
//! is `fb-integrals`, whose [`EriManager`] is `eri`'s `Output`.
//!
//! - [`Config`]: the config file, a table per step ([`StepTable`] for a
//!   step with no options of its own) and per step family.
//! - [`MainBus`]: setup ([`MainBus::setup`]), the unbudgeted host phase:
//!   the geometry and the bases read and placed, every length counted into
//!   [`Dims`] by a walk that builds no array ([`for_each_pair`]), each
//!   GPU's `GpuResources` made, the caps read and clamped. Then the slots.
//! - [`plan`]: the DAG a config asks for; [`run`]: setup, budget mode and
//!   execute mode over the run's one executor, and [`Run::replay`], execute
//!   mode again in the same buffers.
//! - A step's files: each step names them and writes them at its own
//!   end under its table's `write`, or loads them from [`Config::input`]
//!   under `load = true`, its load its `run` (`docs/step_files.md`; the
//!   files, `write.rs`'s table).
//! - [`Run::write`]: the run's record in [`Config::output`], `budget.txt`
//!   and the config's and the xyz file's copies before execute mode, and
//!   `timing.json` after it, each step marked `loaded` or not
//!   ([`Run::loaded`]); no step's files.
//! - The `free-breakfast` binary (`src/main.rs`): `free-breakfast
//!   <config.toml>`, a config through [`run`] and [`Run::write`].
//!
//! ```text
//! overlap ──> orthogonalizer ─┐
//! core_hamiltonian ───────────┤
//! metric ──> eri ─────────────┼──> scf    (eri with [eri], scf with [scf])
//! guess ──────────────────────┘
//! ```
//!
//! `scf` reads `overlap` too, `localization` (with `[scf.localization]`)
//! reads `overlap` and `scf`, and `stability` (with `[scf.stability]`) reads
//! `eri` and `scf`. With `[gradient]`, `one_electron_gradient`
//! reads `scf`, `df_gradient` reads `eri`, `scf` and, where it is
//! planned, `mo_store`, which reads `eri` and `scf`, and `gradient` reads `scf`,
//! `one_electron_gradient` and `df_gradient`. With `[hessian]`, `hessian_shell` reads nothing,
//! `one_electron_hessian` reads `scf` and `hessian_shell`, `one_electron_cubic` reads `scf`, `hessian_shell` and `hessian_response`, `cubic_response` reads `eri`, `scf`, `metric`, `hessian_shell` and `hessian_response`, `df_cubic` reads `eri`, `scf`, `df_gradient`, `hessian_shell` and `hessian_response`, `df_hessian` reads `eri`, `scf`, `df_gradient`, `hessian_shell` and `overlap` (S, for `[hessian] cross_pair_threshold`'s localization),
//! `hessian_response` reads `eri`,
//! `scf`, `hessian_shell` and `mo_store`, which its options plan
//! (`[scf.response] mo_store_product`, the default, or
//! `explicit_orbital_hessian`), and `hessian` reads the
//! three, `gradient` and `df_gradient`. With `[cubic]` (`calculation =
//! "cubic"`), `cubic` reads `hessian`, `one_electron_cubic`, `df_cubic`
//! and `cubic_response`. With `[mp2]`, `mp2_pairs` reads
//! `eri` and `scf`, and `mp2` reads `scf`, `mp2_pairs` and, where it is
//! planned, `mp2_density`, whose walk's energy it takes.
//! The DF-MP2 gradient's `mp2_density` reads `scf` and `mp2_pairs`, and
//! `mp2_lagrangian` reads `eri`, `scf` and `mp2_density`, and
//! `mp2_response` reads `eri`, `scf`, `mp2_density` and `mp2_lagrangian`,
//! `mp2_df_gradient` reads `eri`, `scf`, `mp2_density` and `mp2_response`,
//! and `mp2_gradient` reads `scf`, `mp2_response` and `mp2_df_gradient`;
//! `multipoles` (with `[multipoles]`) reads `scf`, and beside
//! `calculation = "mp2_gradient"` `scf` and `mp2_response`
//! ([`Mp2MultipolesStep`], the same step as another type);
//! `calculation = "mp2_gradient"` plans the five after `mp2_pairs` and
//! `mp2`, and not the DF-RHF gradient's steps (`docs/mp2_gradient.md`,
//! "Steps").
//! The DF-MP2 Hessian's `mp2_df_hessian` reads `eri`, `scf`,
//! `mp2_response` and `mp2_df_gradient`; `mp2_hessian_amplitudes` reads
//! `eri`, `metric`, `scf`, `hessian_shell`, `hessian_response`,
//! `mp2_pairs` and `mp2_density`; `mp2_hessian_response` reads `eri`,
//! `scf`, `overlap`, `hessian_shell`, `hessian_response`, `mp2_density`,
//! `mp2_response` and `mp2_hessian_amplitudes`; and `mp2_hessian` reads
//! `hessian_response`, `mp2_response`, `mp2_gradient` and the three.
//! `calculation = "mp2_hessian"` plans the gradient's chain,
//! `hessian_shell`, `hessian_response` with the `mo_store` its options ask
//! for, and the four, and not
//! the DF-RHF Hessian's other steps (`docs/mp2_hessian.md`, "Steps").
//!
//! | Step | Runs on | Locks | `Output` | Scratch |
//! |---|---|---|---|---|
//! | [`OverlapStep`] | host, then gpu0 | none | S on gpu0 | the pinned staging |
//! | [`CoreHamiltonianStep`] | host, then gpu0 | none | H = T + V on gpu0 | the pinned staging |
//! | [`MetricStep`] | host, then every GPU | none | (P\|Q) on every GPU; nothing with `[eri] mode = "conventional"` | the pinned staging, uploaded to every GPU under one `Pending` |
//! | [`GuessStep`] | host, then gpu0 | none | the SAD density, or with `[guess] load` the input's `guess.npy`, on gpu0 | the pinned staging |
//! | [`OrthogonalizerStep`] | gpu0 | gpu0 | X = S^(-1/2) on gpu0 | the eigenvectors, a scaled copy, syevd's work and flag |
//! | [`EriStep`] | every GPU, two ring streams each | the [`EriManager`]'s, every GPU's | [`Eri`]: the [`EriManager`], L on every GPU, B on the host heap, each GPU's ERI buffer and staging; or the [`ConventionalManager`], its slabs on the host heap, each GPU's resident rows, ERI buffer and staging | the shell and pair tables, the aux records, each class's records, the Cholesky tile and flag; the conventional build's ring |
//! | [`ScfStep`] | every GPU, its loop on gpu0 | the [`EriManager`]'s, every GPU's | C, the orbital energies, D and the energy, on gpu0 and the host | on gpu0: J, K, F, the DIIS ring, syevd's work; the turn's pinned reads |
//! | [`LocalizationStep`] | gpu0 | gpu0 | `C_local` on the host, `L` before and after, the sweeps | on gpu0, sized by the occupied block: its input, `S C`, the population tensor and U with their pongs, the angles, the tables, G and `C U`; their pinned ends |
//! | [`StabilityStep`] | gpu0, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | each `[scf.stability] kind`'s (singlet, triplet) lowest eigenvalues of the RHF orbital Hessian, their residuals and the Davidson's record, on the host | on gpu0: the gaps and the preconditioner, the product's left factors, `G C_o` blocks and sums at the pass's width, the Ritz vectors and the Davidson's subspace; their pinned ends |
//! | [`OneElectronGradientStep`] | host | none | `Σ D dT`, `Σ D dV`, `−Σ W dS` and the nuclear repulsion's derivative on the host, `n_atom × 3` each | W, `n_ao²`, pinned |
//! | [`DfGradientStep`] | every GPU, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | the pass's three-center term and the metric's weight W on the host, Coulomb's and exchange's apart under `[gradient] terms`; the fitted occupied pairs' store, `n_aux × n_occ²` | on every GPU, [`EriManager::gradient_scratch`]'s: the records, `Wᴷ`, d and the accumulators, each with its host end |
//! | [`GradientStep`] | host | none | the gradient, `n_atom × 3`, and under `[gradient] terms` its six terms | none |
//! | [`OneElectronHessianStep`] | host | none | `Σ D d²T`, `Σ D d²V`, `−Σ W d²S` and the nuclear repulsion's second derivative on the host, `3 n_atom × 3 n_atom` each | W, `n_ao²`, pinned |
//! | [`HessianShellStep`] | host | none | the one-electron second and first derivatives uncontracted, each shell pair's blocks of S's, T's and V's (V's at its kept pairs), M¹'s by aux shell pair, and their layout, on the host heap | none |
//! | [`DfHessianStep`] | every GPU, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | the explicit pass's three-center term, Coulomb's and exchange's apart under `[hessian] terms`, and the two cross terms, `3 n_atom × 3 n_atom` each, on the host | on every GPU, [`EriManager::hessian_scratch`]'s: the records, the Coulomb pair's fitted vector, the accumulators and the Gram blocks, each with its host end; on gpu0 M¹, `3 n_aux²`, its host end and d's |
//! | [`HessianResponseStep`] | gpu0, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | the Hessian's response part `H_resp`, `3 n_atom × 3 n_atom`, the CPHF's U and residuals, and the MO stacks over every coordinate, on the host | on gpu0: [`EriManager::gradient_scratch`]'s, then M¹, a batch of atoms' AO stacks, MO blocks, B and U, the CPHF's vectors and the closing products; their pinned staging |
//! | [`HessianStep`] | gpu0 | gpu0 | the Hessian, `3 n_atom × 3 n_atom`, symmetrized, and under `[hessian] terms` its five terms; its asymmetry and sum rule, the CPHF's record, the gradient's largest component and the frequencies, on the host | on gpu0, the harmonic analysis's: the mass-weighted Hessian, the rigid motions' basis and products, the eigenvalues and syevd's work and flag; their pinned ends |
//! | [`CubicStep`] | gpu0 | gpu0 | the cubic force constants, `(3 n_atom)³`, symmetrized, and under `[cubic] terms` its four groups; its asymmetry and sum rule, the Hessian's frequencies and modes, and the constants in the normal modes, on the host | on gpu0, the harmonic analysis's, then the transform's: the tensor, L, two half-transformed stacks and Φ, `4 (3 n_atom)³ + (3 n_atom)²`; their pinned ends and V's |
//! | [`Mp2PairsStep`] | every GPU, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | B_ia, B in the (active occupied, virtual) block, `n_aux × n_vir × n_occ`, on the host heap | none of its own: the transform's batches are tenants of the ERI buffer, made at [`EriManager::transform_least`] |
//! | [`Mp2Step`] | gpu0, one ring stream | gpu0 | the DF-MP2 pair energies, `n_occ × n_occ × 2`, E_os, E_ss and the total energy, on the host | on gpu0, within `[mp2] mem_per_gpu`: B_ia whole or two blocks of it, one block pair's `(ia\|jb)`, the active orbital energies and the pair energies; pinned, one block of B_ia and the energies' host ends |
//! | [`Mp2DensityStep`] | every GPU, one ring stream each | every GPU's | Γ_ia, laid out as B_ia, on the host heap, and the unrelaxed density's P_ij and P_ab; the pair energies and their sums, which [`Mp2Step`] takes | on every GPU, within `[mp2] mem_per_gpu`: the density phase's ([`fb_mp2::DensityPhase`]), the active orbital energies and the pair energies; pinned, its staging and landing and the energies' and the pair energies' host ends |
//! | [`Mp2LagrangianStep`] | every GPU, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | ℓ, the Z-vector's right-hand side, `n_vir × n_occ`; P⁰'s occupied block, P⁰_AO and `G(P⁰_AO)`; Y^oo, Y^ov and Y^vv, on the host | on gpu0: P⁰ in the MO basis, `C P⁰`, P⁰_AO, G and its virtual-occupied block, `4 n_ao² + n_vir n_occ`; pinned, their host ends; the two passes' batches are tenants of the ERI buffer, made at [`EriManager::lambda_least`] |
//! | [`Mp2ResponseStep`] | gpu0, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | z, the Z-vector's solution, `n_vir × n_occ`; the relaxed density in the MO basis and P_AO; W, the energy-weighted density; the true residual and the sweeps, on the host | on gpu0: the CPHF's system at one column, then ℓ, z, P_AO, `G(P⁰_AO)`, X, `C X`, W and three occupied blocks, `5 n_ao² + 2 n_vir n_occ + 2 n_ao n_occ + n_occ²`; pinned, the host ends of what goes up and comes down |
//! | [`Mp2DfGradientStep`] | every GPU, over the [`EriManager`] | the [`EriManager`]'s, every GPU's | the three-center term and W_PQ, Coulomb's and exchange's apart under `[gradient] terms`, and the fitted store, `n_aux × n_occ × n_mo`, on the host | on every GPU, [`EriManager::three_center_scratch`]'s past [`EriManager::fit_scratch`]'s; on gpu0 beside them D̄, `C D̄` and D_rel, and their pinned ends; the transforms', the fit's and pass two's batches are tenants of the ERI buffer |
//! | [`MoStoreStep`] | every GPU, over the [`EriManager`]; planned where `hessian_response` requests it | the [`EriManager`]'s, every GPU's | the MO store's blocks `(ij\|Q)`, `(ai\|Q)` and `(ab\|Q)` on the host heap, for `[scf.response] mo_store_product` or `explicit_orbital_hessian` | none of its own: the transforms' batches are tenants of the ERI buffer, made at [`EriManager::mo_store_least`] |
//! | [`Mp2GradientStep`] | host | none | the gradient, `n_atom × 3`, and under `[gradient] terms` its six terms | D_rel, `n_ao²`, pinned |
//! | [`Mp2DfHessianStep`] | every GPU, over the [`EriManager`], then the host pool | the [`EriManager`]'s, every GPU's | the DF-MP2 Hessian's explicit part and its eight terms, `3 n_atom × 3 n_atom` each, on the host | [`EriManager::hessian_scratch`]'s on every GPU; on gpu0 D̄, `C D̄`, D_rel, D′ and M¹, `4 n_ao² + 3 n_aux²`, and pinned their host ends and d′ |
//! | [`Mp2HessianAmplitudesStep`] | every GPU, over the [`EriManager`], the response phase on every GPU | the [`EriManager`]'s, every GPU's | the DF-MP2 Hessian's amplitudes' part, `3 n_atom × 3 n_atom`, and the first-order stacks P^(x)_ij, P^(x)_ab, Y^(x) and the rotated stack, on the host | pass two's scratch and the response phase's on every GPU; on gpu0 the transform's records, M¹, L, `c_Γ`, Z, U^x, `C U^x`, a batch's first-order `B_ia`, `3 s n_aux n_act n_vir`, which the fit's B, Γ and B̃^x take after it, and the fit's product, `n_aux²`, and pinned their host ends |
//! | [`Mp2HessianResponseStep`] | every GPU, over the [`EriManager`], the products on gpu0 and the host | the [`EriManager`]'s, every GPU's | the DF-MP2 Hessian's response part and its eight terms, `3 n_atom × 3 n_atom` each, and seven `n_mo² × 3 n_atom` stacks, on the host | the derivative calls' records and the fit's; on gpu0 M¹, `½ C P`, `S C`, the MO-basis D̄, W, P and `G(P)`, U^x and its four products, and a run's `3 s` slabs and their MO images, and pinned their host ends; the fit's on every other GPU |
//! | [`Mp2HessianStep`] | gpu0 | gpu0 | the DF-MP2 Hessian, `3 n_atom × 3 n_atom`, symmetrized, and under `[hessian] terms` its three parts; its asymmetry and sum rule, the CPHF's and the Z-vector's records, the gradient's largest component and the frequencies, on the host | on gpu0, the harmonic analysis's: the mass-weighted Hessian, the rigid motions' basis and products, the eigenvalues and syevd's work and flag; their pinned ends |
//! | [`MultipolesStep`] | host | none | the SCF density's multipole moments through `[multipoles] max_order`, electronic, nuclear and total, on the host | the largest order's moment matrices, `n_ao²` a component, pinned |
//! | [`Mp2MultipolesStep`] | host | none | [`MultipolesStep`]'s, and the MP2 relaxed density's moments beside them | [`MultipolesStep`]'s |
//!
//! The host steps build through `fb-integrals-host` inside
//! [`Shared::host_pool`], the one pool beside the executor, started in setup
//! with `[resources] host_compute_threads` threads (by default the host's
//! parallelism less `host_task_threads`, floored at one) and joined
//! when the bus drops; each writes its triangle into the step's pinned
//! staging, so no `run` allocates one of its own (`docs/programming_model.md`,
//! "CPU workers"; `docs/memory.md`, "The budget").
//!
//! A plan with no device behind it is budgeted exactly, every length a
//! count, syevd's work buffer as zero:
//!
//! ```
//! use fb_core_gpu::budget::Backing;
//! use fb_core_gpu::flow::{Bus, Executor};
//! use fb_steps::{Config, MainBus, plan};
//!
//! let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
//! let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
//! let config = Config::parse(text, dir).unwrap();
//! let plan = plan(MainBus::setup(config, Backing::Dry).unwrap()).unwrap();
//! plan.budget(&Executor::new(2)).unwrap();
//! let n = plan.bus().shared().dims.n_ao as u64;
//! assert_eq!(n, 24);
//! // S, H, the guess and X on gpu0, each n × n doubles, and their scratch.
//! assert!(plan.bus().ledger().device_total(0) > 4 * n * n * 8);
//! ```

#![forbid(unsafe_code)]

mod bus;
mod files;
mod registry;
mod steps;
mod write;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan, Step, StepTime};

use crate::registry::Entry;

pub use bus::{
    BasisTable, Calculation, Config, Dims, MainBus, MoleculeTable, ResourcesTable, Shared,
    StepTable,
};
/// The conventional ERI's manager, `eri`'s with `[eri] mode =
/// "conventional"` ([`Eri`]).
pub use fb_integrals::conventional::ConventionalManager;
/// The density-fitted ERI's method code, the manager of `eri`'s `Output`
/// by default ([`Eri`]) and what it is sized from, in its own crate
/// (`docs/design.md`, "A step's design").
pub use fb_integrals::df_eri::{
    ClassDim, DEFAULT_MEM_PER_GPU, Density, EriDims, EriManager, for_each_pair,
};
pub use steps::core_hamiltonian::{CoreHamiltonianOutput, CoreHamiltonianStep};
pub use steps::cubes::CubicTable;
pub use steps::cubic::{CubicOutput, CubicStep};
pub use steps::cubic_response::{CubicResponseOutput, CubicResponseStep};
pub use steps::df_cubic::{DfCubicOutput, DfCubicStep};
pub use steps::eri::options::{EriMode, EriTable};
pub use steps::eri::{Eri, EriStep};
pub use steps::gradient::Terms;
pub use steps::gradient::df::{DfGradientOutput, DfGradientStep};
pub use steps::gradient::sum::{GradientOutput, GradientStep, GradientTable};
pub use steps::guess::{GuessOutput, GuessStep, GuessTable, GuessType};
pub use steps::hessian::df::{DfHessianOutput, DfHessianStep};
pub use steps::hessian::sum::{HessianOutput, HessianStep};
pub use steps::hessian::{HessianTable, ResponseRequest};
pub use steps::hessian_response::options::HessianResponseTable;
pub use steps::hessian_response::{HessianResponseOutput, HessianResponseStep};
pub use steps::hessian_shell::options::HessianShellTable;
pub use steps::hessian_shell::{HessianShellOutput, HessianShellStep};
pub use steps::metric::{MetricOutput, MetricStep};
pub use steps::mo_store::{MoStoreOutput, MoStoreStep};
pub use steps::mp2::gradient::{
    Mp2DensityOutput, Mp2DensityStep, Mp2DfGradientOutput, Mp2DfGradientStep, Mp2GradientOutput,
    Mp2GradientStep, Mp2LagrangianOutput, Mp2LagrangianStep, Mp2ResponseOutput, Mp2ResponseStep,
};
pub use steps::mp2::hessian::amplitudes::{Mp2HessianAmplitudesOutput, Mp2HessianAmplitudesStep};
pub use steps::mp2::hessian::df::{Mp2DfHessianOutput, Mp2DfHessianStep};
pub use steps::mp2::hessian::response::{Mp2HessianResponseOutput, Mp2HessianResponseStep};
pub use steps::mp2::hessian::sum::{Mp2HessianOutput, Mp2HessianStep};
pub use steps::mp2::multipoles::Mp2MultipolesStep;
pub use steps::mp2::options::{Mp2ResponseTable, Mp2Table};
pub use steps::mp2::{Mp2Output, Mp2PairsOutput, Mp2PairsStep, Mp2Step};
pub use steps::multipoles::options::MultipolesTable;
pub use steps::multipoles::{Moments, MultipolesOutput, MultipolesStep};
pub use steps::one_electron_cubic::{OneElectronCubicOutput, OneElectronCubicStep};
pub use steps::one_electron_gradient::{OneElectronGradientOutput, OneElectronGradientStep};
pub use steps::one_electron_hessian::{OneElectronHessianOutput, OneElectronHessianStep};
pub use steps::orthogonalizer::{EIGENVALUE_FLOOR, OrthogonalizerOutput, OrthogonalizerStep};
pub use steps::overlap::{OverlapOutput, OverlapStep};
pub use steps::scf::localization::options::{LocalizationMode, LocalizationTable};
pub use steps::scf::localization::{LocalizationOutput, LocalizationStep};
pub use steps::scf::options::ScfTable;
pub use steps::scf::stability::options::{StabilityKind, StabilityTable};
pub use steps::scf::stability::{StabilityCheck, StabilityOutput, StabilityStep};
pub use steps::scf::{ScfOutput, ScfStep};

/// The DAG `bus`'s config asks for: the steps it requests
/// closed over `Reads` through the registry of steps
/// (`docs/step.tmp.md`, "Planning is one pass"): every required read of
/// a planned step, and each optional read a planned step's options
/// request (`hessian_response`'s MO store, `[scf.response]
/// mo_store_product`, the default, or `explicit_orbital_hessian`), in the
/// step list's order. Each step is added once its load passes setup's
/// refusals. A [`StepTable`] plans nothing: the plan is the same with or
/// without one.
///
/// Refused, `InvalidConfig`: a flat property table (`[gradient]`,
/// `[hessian]`, `[cubic]`, `[multipoles]`) with no method table, naming
/// the fix; a planned `eri` with no `[eri]`, whose `aux_basis` has no
/// default; and `[mo_store]` where no planned step requests the store.
/// The conventional mode's refusal of a step that needs the fitted
/// tensor's derivatives is that step's, in budget mode
/// (`docs/conventional_eri.md`, "What refuses the mode"):
///
/// ```
/// use fb_core::error_handling::ErrorKind;
/// use fb_core_gpu::budget::Backing;
/// use fb_core_gpu::flow::Executor;
/// use fb_steps::{Config, MainBus, plan};
///
/// let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
/// let text = "calculation = \"gradient\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\nmode = \"conventional\"\n";
/// let bus = MainBus::setup(Config::parse(text, dir).unwrap(), Backing::Dry).unwrap();
/// let error = plan(bus).unwrap().budget(&Executor::new(2)).err().unwrap();
/// assert_eq!(error.kind, ErrorKind::Unsupported);
/// assert!(error.message.contains("the df_gradient step"), "{}", error.message);
/// ```
///
/// A step that loads (`load = true` in its table) is refused here, before
/// budget mode and so under `--budget-only` too, `InvalidConfig` naming
/// its table: with no `input`, and for a file of its missing from `input`
/// or an array of the wrong shape, read from its header alone
/// (`docs/step_files.md`, "Config"). A load plans the same DAG, and is
/// budgeted as a step that runs.
///
/// # Errors
/// Those refusals; [`Dag::build`]'s.
pub fn plan(bus: Arc<MainBus>) -> Result<Plan<MainBus>> {
    let shared = bus.shared();
    let config = &shared.config;
    let planned = registry::closure(&requests(config)?, shared);
    if let Some(reader) = (planned.iter())
        .find(|r| (r.reads)().contains(&(EriStep::NAME, false)))
        .filter(|_| !config.written::<EriStep>())
    {
        return Err(Error::config(format!(
            "step '{}' reads step 'eri', which needs [eri]: its aux_basis has no default",
            reader.name
        )));
    }
    // `[mo_store]` where no planned step requests the store
    // (`docs/step.tmp.md`, "Reads and the optional read").
    if config.written::<MoStoreStep>() && planned.iter().all(|r| r.name != MoStoreStep::NAME) {
        return Err(Error::config(
            "[mo_store] is set, but no step requests the MO store: [scf.response] \
             mo_store_product and explicit_orbital_hessian are off",
        ));
    }
    let mut dag = Dag::new();
    for row in planned {
        (row.add)(&mut dag, shared)?;
    }
    dag.build(bus)
}

/// The steps `config` requests (`docs/step.tmp.md`, "The four rules"),
/// the `calculation` key's targets mapped onto requests until the key
/// goes: `"overlap"` the overlap and `"guess"` the guess; otherwise the
/// one-electron steps, the guess and the orthogonalizer, the ERI with
/// `[eri]`, the method's energies (`[scf]`, `[mp2]`, or those
/// `calculation` reads), the bound steps (`[scf.localization]`,
/// `[scf.stability]`), and each flat property table's target, the run's
/// method's: the method is the top of the chain of the energies
/// requested (`mp2` reads `scf`), and a property table maps to its target
/// by the method alone, `[gradient]` to `gradient` under the SCF and
/// `mp2_gradient` under MP2, `[hessian]` to `hessian` or `mp2_hessian`,
/// `[multipoles]` to [`MultipolesStep`] or [`Mp2MultipolesStep`], and
/// `[cubic]` to `cubic`, until the third milestone's property traits.
///
/// # Errors
/// `InvalidConfig`: a flat property table with no method table.
fn requests(config: &Config) -> Result<Vec<&'static registry::Row>> {
    use registry::of;
    match config.calculation {
        Some(Calculation::Overlap) => return Ok(Vec::from([of::<OverlapStep>()])),
        Some(Calculation::Guess) => return Ok(Vec::from([of::<GuessStep>()])),
        _ => {}
    }
    let mut out = Vec::from([
        of::<OverlapStep>(),
        of::<CoreHamiltonianStep>(),
        of::<GuessStep>(),
        of::<OrthogonalizerStep>(),
    ]);
    if config.written::<EriStep>() {
        out.push(of::<EriStep>());
    }
    let energies: Vec<_> = (registry::STEPS.iter())
        .filter(|r| r.kind == registry::StepKind::Energy && config.asks(r.table))
        .collect();
    let read_by = |m: &registry::Row, r: &registry::Row| (r.reads)().contains(&(m.name, false));
    let method = (energies.iter()).find(|m| !energies.iter().any(|r| read_by(m, r)));
    let mp2 = method.is_some_and(|m| m.name == Mp2Step::NAME);
    // MP2's moments read its relaxed density, which only its gradient's
    // chain plans today: beside the MP2 energy alone `[multipoles]` is the
    // SCF's, as before closure planning.
    let mp2_moments = mp2 && config.requests::<GradientStep>();
    out.extend(&energies);
    if config.requests::<LocalizationStep>() {
        out.push(of::<LocalizationStep>());
    }
    if config.written::<StabilityStep>() {
        out.push(of::<StabilityStep>());
    }
    let properties = [
        (
            config.written::<MultipolesStep>(),
            MultipolesStep::TABLE,
            [
                of::<MultipolesStep>(),
                (if mp2_moments {
                    of::<Mp2MultipolesStep>()
                } else {
                    of::<MultipolesStep>()
                }),
            ],
        ),
        (
            config.requests::<GradientStep>(),
            GradientStep::TABLE,
            [of::<GradientStep>(), of::<Mp2GradientStep>()],
        ),
        (
            config.requests::<HessianStep>(),
            HessianStep::TABLE,
            [of::<HessianStep>(), of::<Mp2HessianStep>()],
        ),
        (
            config.requests::<CubicStep>(),
            CubicStep::TABLE,
            [of::<CubicStep>(), of::<CubicStep>()],
        ),
    ];
    for (_, table, [scf, of_mp2]) in properties.into_iter().filter(|p| p.0) {
        if method.is_none() {
            return Err(Error::config(format!(
                "{}: [{table}] asks for the {table} of the run's method, and no method table is \
                 set: add [scf]",
                config.tables.at(table).unwrap_or("config")
            )));
        }
        out.push(if mp2 { of_mp2 } else { scf });
    }
    Ok(out)
}

/// What a whole run leaves: the plan (and through it the bus and every
/// step's `Output`), the executor, the budget table, and the times;
/// [`Run::write`] puts the times on disk, beside the record [`run`] began.
pub struct Run {
    /// The plan; `plan.output(ScfStep)` reads the energy.
    pub plan: Plan<MainBus>,
    /// The memory budget's table.
    pub table: String,
    /// Setup's wall time.
    pub setup: Duration,
    /// Budget mode's wall time.
    pub budget: Duration,
    /// Execute mode's wall time; zero for a dry budget.
    pub execute: Duration,
    /// Each step's time in the last execute mode; empty for a dry budget.
    pub steps: Vec<StepTime>,
    /// The steps that loaded their files in the last execute mode.
    loaded: Vec<&'static str>,
    executor: Executor,
}

impl Run {
    /// Execute mode again, at the same dimensions, in the same buffers:
    /// v0.0.2's reset mode, each step's `Output` carrying over what it
    /// keeps (the SCF's orbitals) and nothing in scratch.
    ///
    /// # Errors
    /// The first failing step's error; a dry budget's refusal.
    pub fn replay(&mut self) -> Result<()> {
        let shared = self.plan.bus().shared();
        self.loaded = self
            .plan
            .edges()
            .into_iter()
            .map(|(name, _)| name)
            .filter(|name| shared.loads(name))
            .collect();
        let start = Instant::now();
        let steps = self.plan.execute(&self.executor);
        // A step loads on the first execute alone, finished or failed.
        shared.executed.store(true, Ordering::Relaxed);
        self.steps = steps?;
        self.execute = start.elapsed();
        Ok(())
    }

    /// Whether the step named `step` loaded its files in the last execute
    /// mode, rather than ran: its table's `load` on the plan's first
    /// execute; a replay runs it (`docs/step_files.md`, "Loading"). The
    /// binary prints it beside each step's times, and `timing.json` marks
    /// each step `loaded` by it.
    #[must_use]
    pub fn loaded(&self, step: &str) -> bool {
        self.loaded.contains(&step)
    }

    /// What the steps of the last execute mode say about themselves, a
    /// line each, in the DAG's order, for the binary to print after the
    /// run's times: the ERI's batches, the SCF's energy and its loop's
    /// times, the localization's functional. Each step's lines are kept
    /// beside its `Output`. A dry budget has none:
    ///
    /// ```
    /// use fb_core_gpu::budget::Backing;
    /// use fb_steps::{Config, run};
    ///
    /// let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
    /// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
    /// let run = run(Config::parse(text, dir).unwrap(), Backing::Dry).unwrap();
    /// assert!(run.report().is_empty());
    /// ```
    #[must_use]
    pub fn report(&self) -> Vec<String> {
        if self.steps.is_empty() {
            return Vec::new();
        }
        registry::reporters(&self.plan)
            .flat_map(|step| (step.lines)(&self.plan, &self.steps))
            .collect()
    }
}

/// The run of `config`: setup on `backing`, budget mode, and, unless the
/// budget is dry ([`Backing::Dry`] or [`Backing::Cards`]), execute mode, over the run's one executor
/// of `[resources] host_task_threads` workers and one per GPU of the run, made here and nowhere
/// else in the layer (`docs/programming_model.md`, "CPU workers"). Before execute mode
/// it makes [`Config::output`], when set, and writes the record's first
/// part into it: `budget.txt` and the copies of the config and the xyz
/// file ([`Run::write`]). A dry budget writes nothing.
///
/// Setup, the plan and the budget are made once: a refusal of the budget
/// is returned, never planned again (`docs/step.tmp.md`, "Planning is one
/// pass"). Two of them say on their context what fits. The host cap's
/// refusal of a plan with the MO store for `[scf.response] mo_store_product`
/// names the key, the store's bytes and the cap (`docs/hessian.md`, "The
/// CPHF's product from the MO store"). A device cap's under `calculation
/// = "mp2_hessian"`, with `[mp2] mem_per_gpu` unset, names the key and
/// the most to set it to, the MP2 phases' grant lowered by the bytes the
/// plan is over, where that holds each phase's least; a plan at that
/// value may still be refused (`docs/mp2_hessian.md`, "Config").
///
/// A dry budget over [`Backing::Dry`] touches no device:
///
/// ```
/// use fb_core_gpu::budget::Backing;
/// use fb_steps::{Config, run};
///
/// let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
/// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
///             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n";
/// let run = run(Config::parse(text, dir).unwrap(), Backing::Dry).unwrap();
/// assert!(run.table.contains("scf"));
/// assert!(run.table.contains("cards: none read"));
/// assert!(run.steps.is_empty());
/// ```
///
/// # Errors
/// Setup's refusals, the plan's, the budget's refusal with its table,
/// `Io` naming the output directory or a file of the record that cannot
/// be written, or the first failing step's error.
pub fn run(config: Config, backing: Backing) -> Result<Run> {
    // A device sync blocks the worker it runs on, so each GPU's waiting
    // step has a worker beside the host tasks' (`docs/programming_model.md`,
    // "CPU workers").
    let gpus = config.resources.devices.len();
    let executor = Executor::new(config.resources.host_task_threads + gpus);
    let start = Instant::now();
    let plan = plan(MainBus::setup(config, backing)?)?;
    let setup = start.elapsed();
    let start = Instant::now();
    // The final node's refusal of a plan over a cap says what fits, for
    // the two keys whose default a cap can refuse (`docs/step.tmp.md`,
    // "Planning is one pass").
    plan.budget(&executor).map_err(|mut error| {
        let bus = plan.bus();
        let store = plan.edges().iter().any(|(n, _)| *n == MoStoreStep::NAME);
        if bus.ledger().over_host() && store && steps::mo_store::product(&bus.shared().config) {
            error = error.with_context(steps::mo_store::past_the_host_cap(bus.shared()));
        }
        let fits = steps::mp2::hessian::fitting_mem_per_gpu(bus.shared(), bus.ledger());
        if let Some(fits) = fits.filter(|_| error.kind == ErrorKind::Allocation) {
            error = error.with_context(format!(
                "[mp2] mem_per_gpu is unset under calculation = \"mp2_hessian\" and the device \
                 cap refused its default: set `[mp2] mem_per_gpu = {fits}` or less, the MP2 \
                 phases' grant at most, lowered by the bytes the plan is over"
            ));
        }
        error
    })?;
    let budget = start.elapsed();
    let table = plan.bus().ledger().table();
    let mut run = Run {
        plan,
        table,
        setup,
        budget,
        execute: Duration::ZERO,
        steps: Vec::new(),
        loaded: Vec::new(),
        executor,
    };
    if backing.allocates() {
        // Setup and budget mode succeeded: the output directory, and the
        // record a killed run keeps.
        run.open_output()?;
        run.replay()?;
    }
    Ok(run)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    /// `plan` as it was before closure planning, the hand-written `if`
    /// chain, kept for [`the_closure_plans_what_the_chain_planned`] alone
    /// until the issue that removes `calculation` deletes both.
    fn chain(bus: Arc<MainBus>) -> Result<Plan<MainBus>> {
        let mut dag = Dag::new();
        let shared = bus.shared();
        let config = &shared.config;
        let d = &mut dag;
        match config.calculation {
            Some(Calculation::Overlap) => add(d, shared, OverlapStep)?,
            Some(Calculation::Guess) => add(d, shared, GuessStep)?,
            _ => {
                add(d, shared, OverlapStep)?;
                add(d, shared, CoreHamiltonianStep)?;
                add(d, shared, GuessStep)?;
                add(d, shared, OrthogonalizerStep)?;
                if config.written::<EriStep>() {
                    add(d, shared, MetricStep)?;
                    add(d, shared, EriStep)?;
                }
                if config.requests::<ScfStep>() {
                    add(d, shared, ScfStep)?;
                }
                if config.requests::<LocalizationStep>() {
                    add(d, shared, LocalizationStep)?;
                }
                if config.written::<StabilityStep>() {
                    add(d, shared, StabilityStep)?;
                }
                if config.written::<MultipolesStep>() {
                    if config.calculation == Some(Calculation::Mp2Gradient) {
                        add(d, shared, Mp2MultipolesStep)?;
                    } else {
                        add(d, shared, MultipolesStep)?;
                    }
                }
                // The steps that need the fitted tensor's derivatives, which
                // the conventional mode has none of (`docs/conventional_eri.md`,
                // "What refuses the mode").
                // `"mp2_gradient"` reads `[gradient]` for its `terms` alone: the
                // DF-RHF gradient's steps are not its (`docs/mp2_gradient.md`,
                // "Steps").
                let mp2_hessian = config.calculation == Some(Calculation::Mp2Hessian);
                let mp2_gradient =
                    mp2_hessian || config.calculation == Some(Calculation::Mp2Gradient);
                let fitted = [
                    (
                        DfGradientStep::NAME,
                        config.requests::<GradientStep>() && !mp2_gradient,
                    ),
                    (
                        DfHessianStep::NAME,
                        config.requests::<HessianStep>() && !mp2_hessian,
                    ),
                    (HessianResponseStep::NAME, config.requests::<HessianStep>()),
                    (Mp2DfGradientStep::NAME, mp2_gradient),
                ];
                if config.conventional()
                    && let Some((step, _)) = fitted.iter().find(|(_, planned)| *planned)
                {
                    return Err(Error::unsupported(format!(
                        "the {step} step needs the fitted ERI's derivatives, which [eri] mode = \
                         \"conventional\" has none of"
                    )));
                }
                // `mo_store` exactly where `hessian_response`'s options request
                // it; `df_gradient` and `hessian_response` read it optionally,
                // so where it is not planned `df_gradient` runs pass one
                // (#2583). Its table requests nothing, and is refused where
                // nothing does (`docs/step.tmp.md`, "Reads and the optional
                // read").
                let gradient = config.requests::<GradientStep>() && !mp2_gradient;
                if steps::mo_store::wanted(config) {
                    add(d, shared, MoStoreStep)?;
                } else if config.written::<MoStoreStep>() {
                    return Err(Error::config(
                        "[mo_store] is set, but no step requests the MO store: [scf.response] \
                         mo_store_product and explicit_orbital_hessian are off",
                    ));
                }
                if gradient {
                    add(d, shared, OneElectronGradientStep)?;
                    add(d, shared, DfGradientStep)?;
                    add(d, shared, GradientStep)?;
                }
                // `"mp2_hessian"` takes the DF-RHF Hessian's response with its
                // whole stacks, and none of its other steps
                // (`docs/mp2_hessian.md`, "Steps").
                if config.requests::<HessianStep>() {
                    add(d, shared, HessianShellStep)?;
                    add(d, shared, HessianResponseStep)?;
                    if !mp2_hessian {
                        add(d, shared, OneElectronHessianStep)?;
                        add(d, shared, DfHessianStep)?;
                        add(d, shared, HessianStep)?;
                    }
                }
                // The cubic after the Hessian, over its first-order stacks
                // (`docs/cubic.md`, "Steps").
                if config.requests::<CubicStep>() {
                    add(d, shared, OneElectronCubicStep)?;
                    add(d, shared, DfCubicStep)?;
                    add(d, shared, CubicResponseStep)?;
                    add(d, shared, CubicStep)?;
                }
                // `mp2` wherever `[mp2]` is: in the gradient's chain it reads
                // `mp2_density` optionally and takes its walk's energy
                // (`docs/mp2_gradient.md`, "Steps").
                if config.requests::<Mp2Step>() {
                    add(d, shared, Mp2PairsStep)?;
                    add(d, shared, Mp2Step)?;
                }
                if mp2_gradient {
                    add(d, shared, Mp2DensityStep)?;
                    add(d, shared, Mp2LagrangianStep)?;
                    add(d, shared, Mp2ResponseStep)?;
                    add(d, shared, Mp2DfGradientStep)?;
                    add(d, shared, Mp2GradientStep)?;
                }
                if mp2_hessian {
                    add(d, shared, Mp2DfHessianStep)?;
                    add(d, shared, Mp2HessianAmplitudesStep)?;
                    add(d, shared, Mp2HessianResponseStep)?;
                    add(d, shared, Mp2HessianStep)?;
                }
            }
        }
        dag.build(bus)
    }

    /// `step` into `dag`, as the chain added it.
    #[expect(
        clippy::unnecessary_wraps,
        reason = "the chain's `?` on each call, kept verbatim"
    )]
    fn add<S: Entry>(dag: &mut Dag<MainBus>, _: &Shared, step: S) -> Result<()> {
        dag.add(step);
        Ok(())
    }

    /// The closure over `Reads` plans every example config and every
    /// calculation over water, and the runs of tables with no
    /// `calculation` the chain could plan, as the chain did: the same
    /// steps, each with the same edges, in the same order (`docs/rules.md`,
    /// "The step contract", the registry's row).
    #[test]
    fn the_closure_plans_what_the_chain_planned() {
        let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples");
        let mut configs = Vec::new();
        for entry in std::fs::read_dir(&examples).expect("examples/ reads") {
            let path = entry.expect("an entry reads").path();
            if path.extension().is_some_and(|e| e == "toml") {
                configs.push(std::fs::read_to_string(&path).expect("an example reads"));
            }
        }
        let water = "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
        let eri = "[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
        for calculation in ["overlap", "guess"] {
            configs.push(format!("calculation = \"{calculation}\"\n{water}"));
        }
        for calculation in [
            "rhf",
            "localization",
            "gradient",
            "hessian",
            "cubic",
            "mp2",
            "mp2_gradient",
            "mp2_hessian",
        ] {
            configs.push(format!("calculation = \"{calculation}\"\n{water}{eri}"));
        }
        configs.push(format!(
            "calculation = \"mp2_gradient\"\n{water}{eri}[multipoles]\n[scf.stability]\n"
        ));
        for tables in [
            "",
            "[scf]\n",
            "[scf]\n[scf.stability]\n[multipoles]\n",
            "[scf.localization]\n",
            "[scf]\n[gradient]\n",
            "[scf]\n[gradient]\n[hessian]\n",
            "[scf]\n[gradient]\n[hessian]\n[cubic]\n",
            "[scf]\n[mp2]\n",
        ] {
            configs.push(format!("{water}{eri}{tables}"));
        }
        configs.push(water.to_owned());
        assert_eq!(configs.len(), 18 + 11 + 9, "the configs");
        for text in &configs {
            let bus = || {
                let config = Config::parse(text, &examples).expect("the config parses");
                MainBus::setup(config, Backing::Dry).expect("setup")
            };
            let old = chain(bus()).expect("the chain's plan").edges();
            let new = plan(bus()).expect("the closure's plan").edges();
            assert_eq!(new, old, "{text}");
        }
    }
}
