//! A converged reference, handed over on the host.

use std::path::{Path, PathBuf};
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::{triangle_len, unpack_lower};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Step};
use fb_integrals_host::{s_overlap, t_kinetic, v_potential_en};
use fb_steps::{CasscfStep, CcsdStep, MainBus, Mp2Step, Nevpt2Step, ScfStep};

/// The SCF's table every [`Spec`] here converges with: the commutator at
/// 1e-10, which a Hessian is first order in.
const SCF: &str = "[scf]\nmax_iterations = 200\nenergy_tolerance = 1e-12\n\
                   commutator_tolerance = 1e-10\n\n";

/// What a reference is converged from: a closed-shell molecule, its bases
/// and its method's tables.
#[derive(Clone, Debug)]
pub struct Spec {
    /// The run's name, and its output directory's under the scratch one.
    pub name: String,
    /// The xyz file.
    pub xyz: PathBuf,
    /// `[molecule]`'s charge.
    pub charge: i32,
    /// The orbital and the aux basis, by name or path.
    pub basis: String,
    pub aux: String,
    /// `[eri]`'s lines past `aux_basis`.
    pub eri: String,
    /// Every later table's text, the method's and, where the prototype
    /// wants today's numbers from the same run, `[hessian]` and its
    /// steps' with `write = true`.
    pub tables: String,
    /// The directory a `load` or a `start = "input"` in `tables` reads.
    pub input: Option<PathBuf>,
}

impl Spec {
    /// `xyz`, neutral, in cc-pVDZ / cc-pVDZ-JKFIT with no Schwarz screen,
    /// so that a B built afresh is the run's, the SCF at 1e-10, then
    /// `method`'s tables.
    #[must_use]
    pub fn new(name: &str, xyz: PathBuf, method: &str) -> Spec {
        Spec {
            name: name.into(),
            xyz,
            charge: 0,
            basis: "cc-pvdz".into(),
            aux: "cc-pvdz-jkfit".into(),
            eri: "schwarz_threshold = 0.0\n".into(),
            tables: format!("{SCF}{method}"),
            input: None,
        }
    }

    /// Water's DF-RHF (`examples/hessian.toml`'s molecule).
    #[must_use]
    pub fn rhf() -> Spec {
        Spec::new("rhf", example("water.xyz"), "")
    }

    /// Water's DF-MP2, the 1s frozen (`examples/mp2_hessian.toml`).
    #[must_use]
    pub fn mp2() -> Spec {
        Spec::new("mp2", example("water.xyz"), "[mp2]\nfrozen_core = true\n")
    }

    /// Water's DF-CCSD, the 1s frozen (`examples/ccsd_hessian.toml`).
    #[must_use]
    pub fn ccsd() -> Spec {
        Spec::new(
            "ccsd",
            example("water.xyz"),
            "[ccsd]\nfrozen_core = true\nenergy_tolerance = 1e-11\namplitude_tolerance = 1e-9\n",
        )
    }

    /// Water's one-root CAS(4,4) (`examples/casscf_hessian.toml`).
    #[must_use]
    pub fn casscf() -> Spec {
        Spec::new(
            "casscf",
            example("water.xyz"),
            "[casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\nconv_tol_grad = 1e-8\n",
        )
    }

    /// Skew H₂CO's PC-NEVPT2 over CAS(4,3), at one root or, past one, the
    /// QD state average at equal weights
    /// (`steps/tests/data/nevpt2_gradient/h2co_skew_ccpvdz_sa3.toml`).
    #[must_use]
    pub fn nevpt2(roots: usize) -> Spec {
        Spec::new(
            &format!("nevpt2_sa{roots}"),
            example("h2co_skew.xyz"),
            &format!(
                "[casscf]\nncas = 3\nnelecas = 4\nnroots = {roots}\nconv_tol_grad = 1e-10\n\n\
                 [nevpt2]\ncontraction = \"pc\"\nquasi_degenerate = {}\n",
                roots > 1
            ),
        )
    }

    fn config(&self, out: &Path) -> String {
        let input = (self.input.as_ref())
            .map(|i| format!("input = \"{}\"\n", i.display()))
            .unwrap_or_default();
        format!(
            "sync_stages = true\noutput = \"{}\"\n{input}\n[molecule]\nxyz = \"{}\"\n\
             charge = {}\nmultiplicity = 1\n\n[basis]\nname = \"{}\"\n\n[eri]\n\
             aux_basis = \"{}\"\n{}\n{}",
            out.display(),
            self.xyz.display(),
            self.charge,
            self.basis,
            self.aux,
            self.eri,
            self.tables
        )
    }
}

/// The repository's root.
///
/// # Panics
/// If the crate was built in a tree that is gone.
#[must_use]
pub fn repository() -> PathBuf {
    (Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .canonicalize()
        .expect("the repository")
}

fn example(file: &str) -> PathBuf {
    repository().join("examples").join(file)
}

/// `given`, or a directory of this process's under the system's temporary
/// one; made if it is not there.
///
/// # Errors
/// `Io` when it cannot be made.
pub fn scratch_directory(given: Option<PathBuf>) -> Result<PathBuf> {
    let dir = given.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("fb-hessian-levers-{}", std::process::id()))
    });
    std::fs::create_dir_all(&dir)
        .and_then(|()| dir.canonicalize())
        .map_err(|e| Error::io(format!("{}: {e}", dir.display())))
}

/// The DF-MP2's own state.
#[derive(Clone, Debug)]
pub struct Mp2 {
    /// The occupied orbitals left out of the correlation, the lowest.
    pub frozen: usize,
    pub correlation: f64,
}

/// The DF-CCSD's own state, over the `n_act = n_occ − frozen` active
/// occupied orbitals.
#[derive(Clone, Debug)]
pub struct Ccsd {
    /// The occupied orbitals left out of the correlation, the lowest.
    pub frozen: usize,
    pub correlation: f64,
    /// `t_i^a`, `n_act × n_vir` row-major.
    pub t1: Vec<f64>,
    /// `t_ij^ab` at `t2[i, j, a, b]`, row-major.
    pub t2: Vec<f64>,
}

/// The CASSCF's own state, the NEVPT2's reference too.
#[derive(Clone, Debug)]
pub struct Active {
    /// The canonical C, `n_ao × n_mo` column-major: core, active, virtual.
    pub c: Vec<f64>,
    /// The canonical orbital energies.
    pub epsilon: Vec<f64>,
    pub n_core: usize,
    pub n_act: usize,
    /// The active `(N_α, N_β)`.
    pub electrons: (usize, usize),
    /// Root r's CI vector at `[r dim, (r + 1) dim)`, the determinant of α
    /// string `i` and β string `j` at `i n_β + j`, the strings
    /// `fb_ci::strings::StringSet`'s.
    pub ci: Vec<f64>,
    /// Each root's total energy, and its weight.
    pub energies: Vec<f64>,
    pub weights: Vec<f64>,
    /// ‖g‖ at the solution.
    pub gradient_norm: f64,
}

/// The NEVPT2's energies.
#[derive(Clone, Debug)]
pub struct Nevpt2 {
    /// Each root's correlation energy.
    pub correlation: Vec<f64>,
    /// With `quasi_degenerate`, the QD energies and H_eff's eigenvectors,
    /// state k at `k n_roots`.
    pub states: Option<(Vec<f64>, Vec<f64>)>,
}

/// A converged run on the host: nothing in it holds the card.
#[derive(Clone, Debug)]
pub struct Reference {
    pub name: String,
    /// The run's output directory, with every file its tables wrote,
    /// `budget.txt` and `timing.json` among them.
    pub dir: PathBuf,
    pub molecule: Molecule,
    /// The two bases, normalized and placed.
    pub basis: BasisSet,
    pub aux: BasisSet,
    pub n_ao: usize,
    /// The doubly occupied orbitals of the SCF.
    pub n_occ: usize,
    /// The SCF's C, `n_ao × n_mo` column-major, and ε, ascending.
    pub c: Vec<f64>,
    pub epsilon: Vec<f64>,
    pub scf_energy: f64,
    /// Each method's state, where the run planned its energy step. A
    /// NEVPT2 derivative plans no `nevpt2` step.
    pub mp2: Option<Mp2>,
    pub ccsd: Option<Ccsd>,
    pub active: Option<Active>,
    pub nevpt2: Option<Nevpt2>,
    /// The whole run's seconds.
    pub seconds: f64,
}

impl Reference {
    /// The `.npy` file `file` of the run's directory, its first axis
    /// fastest whichever order it was written in.
    ///
    /// # Errors
    /// The read's.
    pub fn array(&self, file: &str) -> Result<Vec<f64>> {
        Ok(fb_io::npy::read_npy(&self.dir.join(file))?.data)
    }

    /// S, `n_ao × n_ao`.
    #[must_use]
    pub fn overlap(&self) -> Vec<f64> {
        full(self.n_ao, s_overlap::overlap(&self.basis))
    }

    /// h = T + V, `n_ao × n_ao`.
    #[must_use]
    pub fn core_hamiltonian(&self) -> Vec<f64> {
        let charges = v_potential_en::point_charges(&self.molecule);
        let mut h = t_kinetic::kinetic(&self.basis);
        for (t, v) in (h.iter_mut()).zip(v_potential_en::potential_en(&self.basis, &charges)) {
            *t += v;
        }
        full(self.n_ao, h)
    }

    /// The nuclear repulsion energy.
    #[must_use]
    pub fn nuclear_repulsion(&self) -> f64 {
        nuclear_repulsion_energy(&self.molecule)
    }
}

/// The symmetric matrix of a packed lower triangle.
pub(crate) fn full(n: usize, mut packed: Vec<f64>) -> Vec<f64> {
    debug_assert_eq!(packed.len(), triangle_len(n));
    packed.resize(n * n, 0.0);
    unpack_lower(n, &mut packed);
    packed
}

/// `spec` converged through `fb_steps::run` into `scratch/<name>`, which
/// must not hold an earlier run, and read back. The run is dropped before
/// this returns, its ledger and its card's memory with it.
///
/// # Errors
/// The config's, the run's and a file's read; `Numerical` for an array of
/// the wrong length.
pub fn converge(spec: &Spec, scratch: &Path) -> Result<Reference> {
    let dir = scratch.join(&spec.name);
    if dir.exists() {
        return Err(Error::config(format!(
            "{}: an earlier run's directory",
            dir.display()
        )));
    }
    let config = fb_steps::Config::parse(&spec.config(&dir), scratch)?;
    let start = Instant::now();
    let run = fb_steps::run(config, Backing::Real)?;
    let seconds = start.elapsed().as_secs_f64();
    run.write()?;

    let plan = &run.plan;
    let steps: Vec<&str> = plan.edges().iter().map(|(name, _)| *name).collect();
    let planned = |name: &str| steps.contains(&name);
    let mut reference = {
        let shared = plan.bus().shared();
        let aux = (shared.aux.clone()).ok_or_else(|| Error::config("no aux basis"))?;
        let scf = plan.output(ScfStep);
        Reference {
            name: spec.name.clone(),
            dir,
            molecule: shared.molecule.clone(),
            basis: shared.basis.clone(),
            aux,
            n_ao: shared.dims.n_ao,
            n_occ: shared.dims.n_alpha,
            c: scf.c().to_vec(),
            epsilon: scf.epsilon().to_vec(),
            scf_energy: scf.energy(),
            mp2: None,
            ccsd: None,
            active: None,
            nevpt2: None,
            seconds,
        }
    };
    if planned(<Mp2Step as Step<MainBus>>::NAME) {
        let o = plan.output(Mp2Step);
        reference.mp2 = Some(Mp2 {
            frozen: o.frozen(),
            correlation: o.correlation(),
        });
    }
    if planned(<CcsdStep as Step<MainBus>>::NAME) {
        let o = plan.output(CcsdStep);
        reference.ccsd = Some(Ccsd {
            frozen: o.frozen(),
            correlation: o.correlation(),
            t1: o.t1().to_vec(),
            t2: o.t2().to_vec(),
        });
    }
    if planned(<CasscfStep as Step<MainBus>>::NAME) {
        let o = plan.output(CasscfStep);
        let (alpha, beta) = o.sets();
        let (n_core, n_act) = o.split();
        // C and the CI vectors are on the card alone: read back from the
        // files the step writes.
        let active = Active {
            c: reference.array("casscf_orbitals.npy")?,
            epsilon: o.orbital_energies().to_vec(),
            n_core,
            n_act,
            electrons: (alpha.n_electrons(), beta.n_electrons()),
            ci: reference.array("casscf_ci.npy")?,
            energies: o.energies().to_vec(),
            weights: o.weights().to_vec(),
            gradient_norm: o.gradient_norm(),
        };
        let (n, dim) = (reference.n_ao, alpha.count() * beta.count());
        if active.c.len() != n * n || active.ci.len() != dim * active.weights.len() {
            return Err(Error::numerical(format!(
                "{}: C holds {} of {n}², the CI {} of {dim} by {} roots",
                spec.name,
                active.c.len(),
                active.ci.len(),
                active.weights.len()
            )));
        }
        reference.active = Some(active);
    }
    if planned(<Nevpt2Step as Step<MainBus>>::NAME) {
        let o = plan.output(Nevpt2Step);
        reference.nevpt2 = Some(Nevpt2 {
            correlation: o.correlation_energies().to_vec(),
            states: (o.qd_energies())
                .zip(o.qd_vectors())
                .map(|(e, r)| (e.to_vec(), r.to_vec())),
        });
    }
    drop(run);
    Ok(reference)
}
