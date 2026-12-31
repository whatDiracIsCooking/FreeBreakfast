//! The MainBus: the config, what setup derives from it, the ledger, the
//! locks (each GPU's `GpuResources` and each manager's lock), and one slot
//! per step. A deliberate god object; a step's body is handed a View of
//! it and the guards the wrapper took, never the bus.
//!
//! Setup is the unbudgeted host phase: it parses the config, the geometry
//! and the bases, and **counts** every length a step's arrays need into
//! [`Dims`] by a walk over the shells that builds no array
//! ([`fb_integrals::df_eri::for_each_pair`]). Each `mem_budget` is then a
//! function of the dimensions, the step's options and the caps.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use fb_basis::molecule::atom::{Element, core_orbital_count};
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_basis::{BasisSet, BasisStamp, ShellStamp};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Backing, Budget, Caps, Ledger};
use fb_core_gpu::flow::{Bus, Locks, Reading, Slot, Step};
use fb_integrals::df_eri::EriDims;
use fb_integrals_host::df_metric_hessian::metric_first_len;
use fb_integrals_host::hessian_store::{HessianLayout, POTENTIAL_PAIR_BOUND};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_stamps::accd::{CONTRACTION_THRESHOLD, PRIMITIVE_CANDIDATE_THRESHOLD, contracted_shells};

use crate::registry::{Entry, STEPS};
use crate::steps::casci::{CasciOutput, CasciStep};
use crate::steps::caspt2::Caspt2Output;
use crate::steps::caspt2::response::Caspt2ResponseOutput;
use crate::steps::casscf::cubic::response::CasscfCubicResponseOutput;
use crate::steps::casscf::cubic::roots::CasscfCubicRootsOutput;
use crate::steps::casscf::gradient::response::CasscfResponseOutput;
use crate::steps::casscf::hessian::response::CasscfHessianResponseOutput;
use crate::steps::casscf::{CasscfOutput, CasscfStep};
use crate::steps::ccsd::gradient::{CcsdDensityOutput, CcsdLambdaOutput, CcsdResponseOutput};
use crate::steps::ccsd::{CcsdOutput, CcsdStep};
use crate::steps::core_hamiltonian::CoreHamiltonianOutput;
use crate::steps::cubic::CubicOutput;
use crate::steps::cubic_response::CubicResponseOutput;
use crate::steps::densities::DensitiesOutput;
use crate::steps::df_cubic::DfCubicOutput;
use crate::steps::eom::left::EomLeftOutput;
use crate::steps::eom::transition::EomTransitionOutput;
use crate::steps::eom::{EomOutput, EomStep};
use crate::steps::eri::EriStep;
use crate::steps::eri::options::EriMode;
use crate::steps::gradient::df::DfGradientOutput;
use crate::steps::gradient::sum::GradientOutput;
use crate::steps::guess::GuessOutput;
use crate::steps::hessian::df::DfHessianOutput;
use crate::steps::hessian::response::ResponseHessianOutput;
use crate::steps::hessian::sum::HessianOutput;
use crate::steps::hessian_response::HessianResponseOutput;
use crate::steps::metric::MetricOutput;
use crate::steps::mp2::gradient::{Mp2DensityOutput, Mp2LagrangianOutput, Mp2ResponseOutput};
use crate::steps::mp2::{Mp2Output, Mp2PairsOutput, Mp2Step};
use crate::steps::multipoles::MultipolesOutput;
use crate::steps::nac::NacOutput;
use crate::steps::nevpt2::Nevpt2Output;
use crate::steps::nevpt2::cubic::response::Nevpt2CubicResponseOutput;
use crate::steps::nevpt2::cubic::skeleton::Nevpt2CubicSkeletonOutput;
use crate::steps::nevpt2::hessian::eigenvector::Nevpt2EigenvectorResponseOutput;
use crate::steps::nevpt2::hessian::files::{
    Nevpt2HessianResponseOutput, Nevpt2HessianSkeletonOutput,
};
use crate::steps::nevpt2::response::Nevpt2ResponseOutput;
use crate::steps::one_electron_cubic::OneElectronCubicOutput;
use crate::steps::one_electron_gradient::OneElectronGradientOutput;
use crate::steps::one_electron_hessian::OneElectronHessianOutput;
use crate::steps::orthogonalizer::OrthogonalizerOutput;
use crate::steps::overlap::OverlapOutput;
use crate::steps::scf::ScfOutput;
use crate::steps::scf::localization::{LocalizationOutput, LocalizationStep};
use crate::steps::scf::stability::StabilityOutput;

mod config;

pub use self::config::{BasisTable, Config, MoleculeTable, ResourcesTable, StepTable};

/// `[eri] aux_basis`'s one value that is neither a name nor a path: the
/// aux basis generated from the orbital one
/// ([`EriTable::aux_basis`](crate::EriTable::aux_basis)).
pub(crate) const ACCD: &str = "acCD";

/// The acCD aux basis of `molecule`'s elements from their `orbital` shells
/// ([`EriTable::aux_basis`](crate::EriTable::aux_basis)): each element
/// through [`fb_stamps::accd::contracted_shells`] at its defaults, its size logged
/// at `info`. Unnamed, as a path-read set is, since no compiled-in document
/// stands behind it. An element `orbital` lacks is left out, for `place` to
/// refuse.
fn accd(orbital: &BasisStamp, molecule: &Molecule) -> BasisStamp {
    let elements: BTreeMap<i32, Element> = molecule
        .atoms()
        .iter()
        .map(|atom| (nuclear_charge(atom), atom.element))
        .collect();
    let element_shells = elements
        .into_iter()
        .filter_map(|(z, element)| {
            let aux = contracted_shells(
                z,
                orbital.shells_for(z)?,
                PRIMITIVE_CANDIDATE_THRESHOLD,
                CONTRACTION_THRESHOLD,
                None,
                None,
            );
            let functions: u32 = aux.iter().map(ShellStamp::function_count_sphe).sum();
            log::info!(
                "[eri] aux_basis = \"{ACCD}\": {}, {} shells, {functions} functions",
                element.symbol(),
                aux.len()
            );
            Some((z, aux))
        })
        .collect();
    BasisStamp::new(element_shells, "")
}

/// The dimensions: every length a step's arrays need, counted by setup and
/// built by none of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dims {
    /// Atoms.
    pub n_atom: usize,
    /// Occupied alpha orbitals, `n_beta` plus the singly occupied ones.
    pub n_alpha: usize,
    /// Occupied beta orbitals, the doubly occupied ones.
    pub n_beta: usize,
    /// The chemical core's orbitals, counted from the elements
    /// ([`core_orbital_count`]): what `[mp2] frozen_core = true` freezes.
    pub n_core: usize,
    /// Spherical AOs: `eri.n_ao`, read from the one count.
    pub n_ao: usize,
    /// The counts only the density-fitted ERI reads, the `EriManager`'s
    /// sizing input: the orbital shells and primitives, the shell pairs,
    /// their classes and columns, and the aux basis's counts.
    pub eri: EriDims,
    /// The one-electron Hessian store's lengths, S's (and T's) and V's
    /// at its kept pairs ([`HessianLayout`]).
    pub hessian_shell: [usize; 2],
    /// The same store's first derivatives' lengths, S's (and T's), V's at
    /// its kept pairs, and `M¹`'s by aux shell pair, zero with no aux
    /// basis ([`metric_first_len`]).
    pub hessian_shell_first: [usize; 3],
}

impl Dims {
    /// Count the dimensions of `molecule`, `basis`, `aux` and the
    /// occupations `n_alpha` and `n_beta` ([`MoleculeTable::occupations`]),
    /// building no array ([`EriDims::count`]) but the one-electron Hessian
    /// store's offset tables, `n_shell²` each, which its lengths are read
    /// from and which are dropped here.
    #[must_use]
    pub fn count(
        molecule: &Molecule,
        basis: &BasisSet,
        aux: Option<&BasisSet>,
        n_alpha: usize,
        n_beta: usize,
    ) -> Self {
        let eri = EriDims::count(basis, aux);
        let layout = HessianLayout::new(basis, &point_charges(molecule), POTENTIAL_PAIR_BOUND);
        Self {
            n_atom: basis.natoms() as usize,
            n_alpha,
            n_beta,
            n_core: core_orbital_count(molecule.atoms()) as usize,
            n_ao: eri.n_ao,
            eri,
            hessian_shell: [layout.invariant_len(), layout.potential_len()],
            hessian_shell_first: [
                layout.first_len(),
                layout.potential_first_len(),
                aux.map_or(0, metric_first_len),
            ],
        }
    }
}

/// What setup fills, before budget mode. Every step may read it without
/// declaring anything: it is not another step's product.
pub struct Shared {
    /// The parsed config.
    pub config: Config,
    /// The geometry.
    pub molecule: Molecule,
    /// The orbital basis, primitive-normalized and placed.
    pub basis: BasisSet,
    /// The aux basis, likewise; `None` with no `[eri]`.
    pub aux: Option<BasisSet>,
    /// The dimensions.
    pub dims: Dims,
    /// The nuclear repulsion energy, hartree.
    pub e_nuc: f64,
    /// The host cap the ledger holds its heap and pinned bytes to, bytes:
    /// what a step that refuses a slab past it by name compares with
    /// (`mp2_pairs`).
    pub(crate) host_cap: u64,
    locks: Locks,
    host_pool: HostPool,
    /// Whether an execute mode has finished: a step loads on the first
    /// alone ([`Shared::loads`]).
    pub(crate) executed: AtomicBool,
}

impl Shared {
    /// Whether the step named `step` loads in this execute mode: its
    /// table's `load` ([`Config::loads`]), on the plan's first execute
    /// alone; a later one, a replay's, runs it (`docs/step_files.md`,
    /// "Loading"). Its body, `load`, then reads its files from `input` into the
    /// buffers its work fills.
    #[must_use]
    pub(crate) fn loads(&self, step: &str) -> bool {
        !self.executed.load(Ordering::Relaxed) && self.config.loads(step)
    }

    /// Step `S`'s options (`docs/step.md`, "Options"): its table as
    /// the config wrote it, or its defaults where it did not
    /// ([`Config::written`]).
    pub(crate) fn options<S: Entry>(&self) -> &S::Options {
        self.config.options::<S>()
    }

    /// The host integrals' pool, `[resources] host_compute_threads` threads: a host
    /// step calls a host integral inside its
    /// [`install`](HostPool::install), never outside it, so rayon's global
    /// pool is never built (`docs/programming_model.md`, "CPU workers").
    #[must_use]
    pub fn host_pool(&self) -> &HostPool {
        &self.host_pool
    }

    /// The GPUs of the run, whether or not a device is behind them.
    #[must_use]
    pub fn num_gpus(&self) -> usize {
        self.config.resources.devices.len()
    }

    /// syevd's work buffer at order `n` on gpu0, in doubles: a size query
    /// under gpu0's lock, which needs the live handle, so a plan with no
    /// device behind it reports 0 (`--budget-only` with no card).
    ///
    /// # Errors
    /// The query's failure.
    pub fn syevd_lwork(&self, budget: &Budget<'_>, n: usize) -> Result<usize> {
        if self.locks.physical().is_empty() {
            return Ok(0);
        }
        self.locks.query(budget, 0, |gpu0| gpu0.syevd_lwork(n))
    }
}

/// The run's one shared object.
pub struct MainBus {
    shared: Shared,
    ledger: Ledger,
    pub(crate) overlap: Slot<OverlapOutput>,
    pub(crate) core_hamiltonian: Slot<CoreHamiltonianOutput>,
    pub(crate) metric: Slot<MetricOutput>,
    pub(crate) eri: Slot<crate::steps::eri::Eri>,
    /// The ERI's tests' reader of the manager.
    #[cfg(test)]
    pub(crate) probe: Slot<crate::steps::eri::tests::ProbeOutput>,
    pub(crate) guess: Slot<GuessOutput>,
    pub(crate) orthogonalizer: Slot<OrthogonalizerOutput>,
    pub(crate) scf: Slot<ScfOutput>,
    pub(crate) localization: Slot<LocalizationOutput>,
    pub(crate) population: Slot<crate::steps::scf::population::PopulationOutput>,
    pub(crate) densities: Slot<DensitiesOutput>,
    pub(crate) one_electron_gradient: Slot<OneElectronGradientOutput>,
    pub(crate) df_gradient: Slot<DfGradientOutput>,
    pub(crate) gradient: Slot<GradientOutput>,
    pub(crate) one_electron_hessian: Slot<OneElectronHessianOutput>,
    pub(crate) one_electron_cubic: Slot<OneElectronCubicOutput>,
    pub(crate) cubic_response: Slot<CubicResponseOutput>,
    pub(crate) df_cubic: Slot<DfCubicOutput>,
    pub(crate) df_hessian: Slot<DfHessianOutput>,
    pub(crate) hessian_response: Slot<HessianResponseOutput>,
    pub(crate) response_hessian: Slot<ResponseHessianOutput>,
    pub(crate) stability: Slot<StabilityOutput>,
    pub(crate) casci: Slot<CasciOutput>,
    pub(crate) casscf: Slot<CasscfOutput>,
    pub(crate) ccsd: Slot<CcsdOutput>,
    pub(crate) nevpt2: Slot<Nevpt2Output>,
    pub(crate) caspt2: Slot<Caspt2Output>,
    pub(crate) nevpt2_response: Slot<Nevpt2ResponseOutput>,
    pub(crate) caspt2_response: Slot<Caspt2ResponseOutput>,
    pub(crate) ccsd_lambda: Slot<CcsdLambdaOutput>,
    pub(crate) ccsd_density: Slot<CcsdDensityOutput>,
    pub(crate) ccsd_response: Slot<CcsdResponseOutput>,
    pub(crate) ccsd_hessian_amplitudes:
        Slot<crate::steps::ccsd::hessian::amplitudes::CcsdHessianAmplitudesOutput>,
    pub(crate) ccsd_hessian_response:
        Slot<crate::steps::ccsd::hessian::response::CcsdHessianResponseOutput>,
    pub(crate) eom: Slot<EomOutput>,
    pub(crate) eom_left: Slot<EomLeftOutput>,
    pub(crate) eom_transition: Slot<EomTransitionOutput>,
    pub(crate) casscf_response: Slot<CasscfResponseOutput>,
    pub(crate) nac: Slot<NacOutput>,
    pub(crate) casscf_hessian_response: Slot<CasscfHessianResponseOutput>,
    pub(crate) casscf_cubic_response: Slot<CasscfCubicResponseOutput>,
    pub(crate) casscf_cubic_roots: Slot<CasscfCubicRootsOutput>,
    pub(crate) nevpt2_hessian_response: Slot<Nevpt2HessianResponseOutput>,
    pub(crate) nevpt2_hessian_skeleton: Slot<Nevpt2HessianSkeletonOutput>,
    pub(crate) nevpt2_eigenvector_response: Slot<Nevpt2EigenvectorResponseOutput>,
    pub(crate) nevpt2_cubic_skeleton: Slot<Nevpt2CubicSkeletonOutput>,
    pub(crate) nevpt2_cubic_response: Slot<Nevpt2CubicResponseOutput>,
    pub(crate) hessian: Slot<HessianOutput>,
    pub(crate) cubic: Slot<CubicOutput>,
    pub(crate) mp2_pairs: Slot<Mp2PairsOutput>,
    pub(crate) mp2: Slot<Mp2Output>,
    pub(crate) mp2_density: Slot<Mp2DensityOutput>,
    pub(crate) mp2_lagrangian: Slot<Mp2LagrangianOutput>,
    pub(crate) mp2_response: Slot<Mp2ResponseOutput>,
    pub(crate) mo_store: Slot<crate::steps::mo_store::MoStoreOutput>,
    pub(crate) hessian_shell: Slot<crate::steps::hessian_shell::HessianShellOutput>,
    pub(crate) multipoles: Slot<MultipolesOutput>,
    pub(crate) mp2_hessian_amplitudes:
        Slot<crate::steps::mp2::hessian::amplitudes::Mp2HessianAmplitudesOutput>,
    pub(crate) mp2_hessian_response:
        Slot<crate::steps::mp2::hessian::response::Mp2HessianResponseOutput>,
    pub(crate) rasci: Slot<CasciOutput>,
    pub(crate) rasscf: Slot<CasscfOutput>,
    /// The localization's tests' probe of its sweep body.
    #[cfg(test)]
    pub(crate) localization_probe: Slot<crate::steps::scf::localization::tests::ProbeOutput>,
    /// The NEVPT2 Hessian's kept tangents' probe.
    #[cfg(test)]
    pub(crate) kept_probe: Slot<crate::steps::nevpt2::hessian::kept_tests::ProbeOutput>,
}

impl MainBus {
    /// Setup: set a linked host BLAS to one thread
    /// ([`fb_core_gpu::device::single_thread_host_blas`]), parse the geometry
    /// and the bases on the host, count the dimensions, start the host
    /// integrals' pool, make each GPU's
    /// `GpuResources`, and read and clamp the caps (a GPU's after its
    /// handles exist). Not budgeted.
    ///
    /// [`Backing::Real`] runs on the devices `[resources] devices` names.
    /// [`Backing::DryOnCards`] makes their handles and reads their caps as a
    /// run does, and its plan, a dry one, can be budgeted to the run's
    /// table, not run. [`Backing::Host`] and [`Backing::Dry`] touch no
    /// device: a host-backed plan runs its host steps into heap "device"
    /// buffers, and a dry one can be budgeted, not run, each solver work
    /// buffer counted as zero and a defaulted device cap none.
    ///
    /// # Errors
    /// First, `InvalidConfig` naming the key: an `input` that is `output`,
    /// an `output` that exists, an `input` that is not a directory
    /// ([`Config::output`]). Then the readers' refusals;
    /// [`MoleculeTable::occupations`]'s; a step's table's,
    /// [`Mp2Table`](crate::Mp2Table)'s, [`GuessTable`](crate::GuessTable)'s and
    /// [`GradientTable`](crate::GradientTable)'s among them, and a
    /// value of `[eri]`, `[scf]` or `[scf.localization]` out of range, each at
    /// its table's line, before
    /// anything is allocated; a config
    /// with no GPU, no thread or no
    /// host thread, or a device the runtime does not see
    /// (`InvalidConfig`); the host integrals' threads not starting (`Io`);
    /// the runtime's own kernel library's mismatch, the recipes library's,
    /// and the integrals', the
    /// localization's and the MP2's with their tables; the BLAS library's refusal of
    /// `[resources] fp64_emulation_bits`; a cap's reading.
    #[expect(
        clippy::too_many_lines,
        reason = "the run's setup in the order its parts need one another: molecule, bases, counts, handles"
    )]
    pub fn setup(config: Config, backing: Backing) -> Result<Arc<Self>> {
        check_directories(&config)?;
        fb_core_gpu::device::single_thread_host_blas();
        let spin = &config.molecule;
        let molecule = fb_io::xyz::read_xyz(&spin.xyz, spin.charge, spin.multiplicity)?;
        let (n_alpha, n_beta) = spin.occupations(molecule.electron_count())?;
        let orbital = fb_io::basis::resolve_basis(&config.basis.name)?;
        let basis = orbital.primitive_normalized().place(&molecule)?;
        // The density-fitted mode's alone; `[eri]`'s check refuses an
        // aux basis beside the conventional mode, and none beside this one.
        let eri = config.options::<EriStep>();
        let aux = match (eri.mode, &eri.aux_basis) {
            (EriMode::Df, Some(aux)) => {
                let stamp = if aux == ACCD {
                    accd(&orbital, &molecule)
                } else {
                    fb_io::basis::resolve_aux_basis(aux)?
                };
                Some(stamp.primitive_normalized().place(&molecule)?)
            }
            _ => None,
        };
        let dims = Dims::count(&molecule, &basis, aux.as_ref(), n_alpha, n_beta);
        for row in STEPS.iter().rev() {
            (row.check)(&config, &dims)?;
        }
        let e_nuc = fb_basis::molecule::nuclear_repulsion_energy(&molecule);

        let res = &config.resources;
        if res.devices.is_empty()
            || res.host_task_threads == 0
            || res.host_compute_threads == Some(0)
        {
            return Err(Error::config(
                "[resources] devices names a GPU, and host_task_threads and host_compute_threads are at least 1",
            ));
        }
        let host_compute_threads = res.host_compute_threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .saturating_sub(res.host_task_threads)
                .max(1)
        });
        let host_pool = HostPool::new(host_compute_threads).map_err(|e| {
            Error::io(format!(
                "cannot start the host integrals' {host_compute_threads} threads: {e}"
            ))
        })?;
        let real = backing.reads_cards();
        if real {
            fb_core_gpu::check_library().map_err(Error::gpu)?;
            fb_recipes::check_library().map_err(Error::gpu)?;
            if config.written::<EriStep>() {
                fb_integrals_sys::check_library().map_err(Error::gpu)?;
            }
            if config.written::<LocalizationStep>() {
                fb_localization_sys::check_library().map_err(Error::gpu)?;
            }
            if config.written::<Mp2Step>() {
                fb_mp2::check_library().map_err(Error::gpu)?;
            }
            if config.written::<CcsdStep>() || config.written::<EomStep>() {
                fb_cc::check_library().map_err(Error::gpu)?;
            }
            if config.written::<CasciStep>()
                || config.written::<CasscfStep>()
                || config.written::<crate::steps::casci::RasciStep>()
                || config.written::<crate::steps::casscf::RasscfStep>()
            {
                fb_ci::check_library().map_err(Error::gpu)?;
            }
            let seen = fb_core_gpu::device::device_count()?;
            if let Some(d) = res.devices.iter().find(|&&d| d < 0 || d >= seen) {
                return Err(Error::config(format!(
                    "[resources] devices names device {d}, but {seen} are visible"
                )));
            }
        }
        // The handles first: a defaulted cap then already sees them.
        let locks = Locks::new(if real { &res.devices } else { &[] });
        if let Some(bits) = res.fp64_emulation_bits
            && !locks.emulate_fp64(bits.get())?
        {
            log::warn!(
                "[resources] fp64_emulation_bits = {bits}: this backend has no fp64 \
                 emulation, so K's products are native fp64"
            );
        }
        let written = res.device_cap_mib.map(|mib| mib << 20);
        #[expect(
            clippy::disallowed_macros,
            reason = "setup, the unbudgeted host phase: one written cap per GPU"
        )]
        let caps = Caps::read(
            &res.devices,
            &vec![written; res.devices.len()],
            res.host_cap_mib.map(|mib| mib << 20),
            backing,
        )?;
        let host_cap = caps.host.used;
        let ledger = Ledger::new(caps, backing, res.devices.clone(), res.nan_fill);
        let mut config = config;
        crate::steps::hessian_response::options::resolve_explicit(&mut config, &dims, host_cap);
        Ok(Arc::new(Self {
            shared: Shared {
                config,
                molecule,
                basis,
                aux,
                dims,
                e_nuc,
                host_cap,
                locks,
                host_pool,
                executed: AtomicBool::new(false),
            },
            ledger,
            overlap: Slot::new(),
            core_hamiltonian: Slot::new(),
            metric: Slot::new(),
            eri: Slot::new(),
            #[cfg(test)]
            probe: Slot::new(),
            guess: Slot::new(),
            orthogonalizer: Slot::new(),
            scf: Slot::new(),
            localization: Slot::new(),
            population: Slot::new(),
            densities: Slot::new(),
            one_electron_gradient: Slot::new(),
            df_gradient: Slot::new(),
            gradient: Slot::new(),
            one_electron_hessian: Slot::new(),
            one_electron_cubic: Slot::new(),
            cubic_response: Slot::new(),
            df_cubic: Slot::new(),
            df_hessian: Slot::new(),
            hessian_response: Slot::new(),
            response_hessian: Slot::new(),
            stability: Slot::new(),
            casci: Slot::new(),
            casscf: Slot::new(),
            ccsd: Slot::new(),
            nevpt2: Slot::new(),
            caspt2: Slot::new(),
            nevpt2_response: Slot::new(),
            caspt2_response: Slot::new(),
            ccsd_lambda: Slot::new(),
            ccsd_density: Slot::new(),
            ccsd_response: Slot::new(),
            ccsd_hessian_amplitudes: Slot::new(),
            ccsd_hessian_response: Slot::new(),
            eom: Slot::new(),
            eom_left: Slot::new(),
            eom_transition: Slot::new(),
            casscf_response: Slot::new(),
            nac: Slot::new(),
            casscf_hessian_response: Slot::new(),
            casscf_cubic_response: Slot::new(),
            casscf_cubic_roots: Slot::new(),
            nevpt2_hessian_response: Slot::new(),
            nevpt2_hessian_skeleton: Slot::new(),
            nevpt2_eigenvector_response: Slot::new(),
            nevpt2_cubic_skeleton: Slot::new(),
            nevpt2_cubic_response: Slot::new(),
            hessian: Slot::new(),
            cubic: Slot::new(),
            mp2_pairs: Slot::new(),
            mp2: Slot::new(),
            mp2_density: Slot::new(),
            mp2_lagrangian: Slot::new(),
            mp2_response: Slot::new(),
            mo_store: Slot::new(),
            hessian_shell: Slot::new(),
            multipoles: Slot::new(),
            mp2_hessian_amplitudes: Slot::new(),
            mp2_hessian_response: Slot::new(),
            rasci: Slot::new(),
            rasscf: Slot::new(),
            #[cfg(test)]
            localization_probe: Slot::new(),
            #[cfg(test)]
            kept_probe: Slot::new(),
        }))
    }
}

/// Setup's refusals of the run's directories (`docs/step_files.md`,
/// "Config"): an `input` that is `output`, an `output` that exists, and an
/// `input` that is no directory, each `InvalidConfig` naming the key and
/// the path. Nothing is made here: [`run`](crate::run) makes `output`.
fn check_directories(config: &Config) -> Result<()> {
    let (input, output) = (config.input.as_deref(), config.output.as_deref());
    if let (Some(input), Some(output)) = (input, output) {
        let same = input == output
            || matches!((input.canonicalize(), output.canonicalize()), (Ok(a), Ok(b)) if a == b);
        if same {
            return Err(Error::config(format!(
                "input = \"{}\" is output: a run never writes into the directory it reads",
                input.display()
            )));
        }
    }
    if let Some(output) = output.filter(|o| o.symlink_metadata().is_ok()) {
        return Err(Error::config(format!(
            "output = \"{}\" exists: a run writes into a fresh directory",
            output.display()
        )));
    }
    if let Some(input) = input.filter(|i| !i.is_dir()) {
        return Err(Error::config(format!(
            "input = \"{}\" is not a directory",
            input.display()
        )));
    }
    Ok(())
}

impl Bus for MainBus {
    type Shared = Shared;

    fn shared(&self) -> &Shared {
        &self.shared
    }

    fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    fn locks(&self) -> &Locks {
        &self.shared.locks
    }

    fn sync_stages(&self) -> bool {
        self.shared.config.sync_stages
    }

    /// `Shared::loads`: the step's table sets `load`, on the plan's
    /// first execute alone.
    fn loads(&self, step: &'static str) -> bool {
        self.shared.loads(step)
    }

    /// [`Config::writes`]: the step's table's `write`, else its default.
    fn writes(&self, step: &'static str) -> bool {
        self.shared.config.writes(step)
    }
}

/// `Option<S>` in a step's `Reads` is an optional read of `S`: an edge
/// where the plan holds `S`, nothing where it does not
/// (`docs/step.md`, "Reads and the optional read").
impl<S: Step<MainBus>> Reading<MainBus> for Option<S> {
    type Step = S;
    const OPTIONAL: bool = true;
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::Config;
    use super::config::CALCULATION;

    /// Each of the retired `calculation` key's ten values is refused by
    /// name at its line, the message naming the tables that request its
    /// run, each a step's table (`docs/rules/steps.md`, "The step contract", the
    /// request's row).
    #[test]
    fn each_calculation_value_is_refused_naming_its_tables() {
        let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
        for (value, tables) in CALCULATION {
            let text = format!("log_level = \"info\"\ncalculation = \"{value}\"\n{base}");
            let error = Config::parse(&text, Path::new(".")).expect_err("refused");
            assert_eq!(
                error.kind,
                fb_core::error_handling::ErrorKind::InvalidConfig
            );
            assert_eq!(
                error.message,
                format!("config:2: calculation is no key: the run is its tables, {tables} here"),
            );
            for table in tables.split(" and ") {
                let table = table.trim_matches(['[', ']']);
                assert!(crate::registry::parsed(table).is_some(), "[{table}]");
            }
        }
    }

    /// A value of the wrong type is refused naming its key, the file and
    /// the line: in a step's table and a dotted one, and in `Config`'s own
    /// tables and its top-level keys (`docs/rules/core.md`, the config
    /// refusal's row).
    #[test]
    fn a_wrong_type_is_refused_naming_its_key_the_file_and_the_line() {
        let molecule = "[molecule]\nxyz = \"h2o.xyz\"\n";
        let basis = "[basis]\nname = \"cc-pvdz\"\n";
        for (text, line, key) in [
            (
                format!("{molecule}{basis}[scf]\nwrite = \"yes\"\n"),
                6,
                "[scf] write",
            ),
            (
                format!("{molecule}{basis}[scf]\n[scf.stability]\nroots = 1.5\n"),
                7,
                "[scf.stability] roots",
            ),
            (
                format!("sync_stages = 1\n{molecule}{basis}"),
                1,
                "sync_stages",
            ),
            (
                format!("{molecule}charge = \"one\"\n{basis}"),
                3,
                "[molecule] charge",
            ),
        ] {
            let error = Config::parse(&text, Path::new(".")).expect_err("refused");
            assert_eq!(
                error.kind,
                fb_core::error_handling::ErrorKind::InvalidConfig
            );
            let at = format!("config:{line}: {key}: invalid type");
            assert!(error.message.starts_with(&at), "{error}");
        }
    }
}
