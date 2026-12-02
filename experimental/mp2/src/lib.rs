//! `mp2`: the closed-shell DF-MP2 correlation energy at a converged
//! `fb-steps` DF-RHF, over the SCF's own fit `B = L⁻¹ (P|mn)`, on one GPU
//! ([`device`]). [`config`] writes the run's config, [`df_mp2`] takes the
//! converged run and returns the energy.

pub mod device;

use std::path::Path;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::device::GpuResources;
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, EriStep, MainBus, Run, ScfStep};

pub use device::{Energy, PhaseTiming, Shape};
use device::{Inputs, Mem, pair_energies, transform};

/// The config's text: an SCF to 1e-12 Eh and a commutator of 1e-10, so the
/// orbitals' error is far below the MP2 energy's bar, and B unscreened.
fn text(name: &str, basis: &str, aux: &str, charge: i32, mem: Option<u64>) -> String {
    let mem = mem.map_or_else(String::new, |m| format!("mem_per_gpu = {m}\n"));
    format!(
        "calculation = \"rhf\"\n\
         [molecule]\nxyz = \"{name}\"\ncharge = {charge}\n\
         [basis]\nname = \"{basis}\"\n\
         [eri]\naux_basis = \"{aux}\"\nschwarz_threshold = 0.0\n{mem}\
         [scf]\nmax_iterations = 200\nenergy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n"
    )
}

/// A DF-RHF config over `basis` and the fitting set `aux` whose run keeps
/// B on the host, where [`df_mp2`] reads it.
///
/// `fb-steps` gives back the host copy's pages of every row of B resident
/// on the GPU, and the resident rows have no public reader. So
/// `[eri] mem_per_gpu` is set to `mem_per_gpu`, or by default to the
/// least that holds a batch (read from a dry setup of the same molecule),
/// which leaves room for no row beside the ERI buffer. [`df_mp2`] refuses
/// a run whose host copy went anyway.
///
/// `output` is unset, so a run writes nothing and can be repeated beside
/// the same xyz file.
///
/// # Errors
/// The config's refusals, or the dry setup's.
pub fn config(
    xyz: &Path,
    basis: &str,
    aux: &str,
    charge: i32,
    mem_per_gpu: Option<u64>,
) -> Result<Config> {
    let dir = xyz.parent().unwrap_or(Path::new("."));
    let name = xyz
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let parse = |mem| {
        let mut config = Config::parse(&text(&name, basis, aux, charge, mem), dir)?;
        config.output = None;
        Ok::<_, Error>(config)
    };
    let mem = match mem_per_gpu {
        Some(m) => m,
        None => {
            let dry = MainBus::setup(parse(None)?, Backing::Dry)?;
            EriStep::least_mem_per_gpu(&dry.shared().dims, 2)
        }
    };
    parse(Some(mem))
}

/// What [`df_mp2`] returns.
#[derive(Clone, Debug)]
pub struct Mp2 {
    /// The DF-RHF energy, hartree.
    pub scf: f64,
    /// The correlation energy.
    pub correlation: Energy,
    /// The occupied orbitals correlated, and the virtuals.
    pub active: (usize, usize),
    /// The aux functions.
    pub naux: usize,
    /// The transform's time and batches.
    pub transform: PhaseTiming,
    /// The pair energies' time, block pairs and width.
    pub energy: PhaseTiming,
}

/// The DF-MP2 energy at `run`, whose plan ran `[eri]` and a converged
/// closed-shell `[scf]`, with the lowest `frozen` occupied orbitals left
/// out. B's host copy is read once by the transform and the run dropped
/// after it, so the pair energies have the card.
///
/// # Errors
/// A run with no fit, an open shell, an SCF that did not converge, a B
/// given back to the GPUs, `frozen` past the occupied orbitals, or the
/// device half's failures.
pub fn df_mp2(run: Run, frozen: usize, shape: &Shape) -> Result<Mp2> {
    let (basis, dims, nocc, physical, c, epsilon, scf_energy) = {
        let shared = run.plan.bus().shared();
        if shared.aux.is_none() {
            return Err(Error::config("DF-MP2 reads the fit: give the run an [eri]"));
        }
        if shared.dims.n_alpha != shared.dims.n_beta {
            return Err(Error::unsupported("DF-MP2 here takes a closed shell"));
        }
        let scf = run.plan.output(ScfStep);
        if !scf.converged() {
            return Err(Error::numerical("the SCF did not converge"));
        }
        (
            shared.basis.clone(),
            shared.dims.eri.clone(),
            shared.dims.n_beta,
            shared
                .config
                .resources
                .devices
                .first()
                .copied()
                .unwrap_or(0),
            scf.c().to_vec(),
            scf.epsilon().to_vec(),
            scf.energy(),
        )
    };
    let n = dims.n_ao;
    if frozen > nocc {
        return Err(Error::config(format!(
            "{frozen} frozen orbitals of {nocc} occupied"
        )));
    }
    if c.len() != n * n || epsilon.len() != n {
        return Err(Error::unsupported(
            "the SCF kept fewer orbitals than AOs; DF-MP2 here takes nmo = nao",
        ));
    }
    let x = Inputs {
        basis: &basis,
        dims: &dims,
        c: &c,
        epsilon: &epsilon,
        nocc,
        frozen,
    };
    let mem = Mem { physical };
    let gpu = GpuResources::new(0, physical);
    let mut gpu = gpu.lock().expect("the GPU's lock");
    let (bia, t_transform) = {
        let eri = run.plan.output(EriStep);
        let b = eri.b().ok_or_else(|| {
            Error::unsupported(
                "the run gave back B's host copy of its resident rows: set [eri] mem_per_gpu \
                 to the least that holds a batch, which holds no row",
            )
        })?;
        transform(&mut gpu, &mem, &x, &b, shape)?
    };
    drop(run);
    let (correlation, t_energy) = pair_energies(&mut gpu, &mem, &x, &bia, shape)?;
    Ok(Mp2 {
        scf: scf_energy,
        correlation,
        active: (nocc - frozen, n - nocc),
        naux: dims.n_aux,
        transform: t_transform,
        energy: t_energy,
    })
}
