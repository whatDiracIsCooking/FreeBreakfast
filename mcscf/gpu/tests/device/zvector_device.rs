//! `fb_mcscf::zvector` (tier 4): one root's multipliers over the
//! CI-relaxed Hessian against the two references of
//! `docs/casscf_gradient.md`, "The bars". The plan is
//! `relaxed_hessian_device.rs`'s: a step that builds the manager's B, and
//! a probe that, per case, takes the orbitals and roots, the active-space
//! integrals, the CI re-solved there, the weighted RDMs and the Fock, then
//! each root's g_I at its own RDMs, H and H̃, and solves every root's
//! Z-vector at the tolerance 1e-10.
//!
//! - **The stretched water** (`casscf_stretched.json`, 6-31G /
//!   cc-pVDZ-JKFIT CAS(4,4)), orbitals and roots loaded from the fixture,
//!   the CI re-solved from them to 1e-13 and its energies held to the
//!   fixture's at 1e-8 (its guard), H̃'s CI response at 1e-12: every root's
//!   z_o, z_c and Θ at (0.5, 0.3, 0.2) and at (0.7, 0.3) against the
//!   fixture's exact z, each block to 1e-9 of its largest element, at
//!   least 1 (`cpp-final:test/gtest/response_zvector_rotations_gpu.cpp`'s
//!   bar: the fixture's z exact over the same fit, this tree's good to the
//!   solve's 1e-10 and the response's 1e-12 over H̃'s conditioning), and
//!   at three equal weights the same z with Θ exactly zero.
//! - **H₂CO SA-2** (`casscf_gradient.json`, cc-pVDZ / cc-pVDZ-JKFIT
//!   CAS(4,3)): this tree's `solve` from `casscf_start.json`'s orbitals,
//!   put in the reference's canonical orbitals (core and virtual blocks of
//!   F^I + F^A diagonalized, ascending; the active space's natural
//!   orbitals, descending), their energies and occupations held to the
//!   fixture's at 1e-6 (its guard, which fixes each orbital up to its
//!   sign), the CI re-solved there, H̃'s response at
//!   `response_tolerance_for(1e-10)`: per root z_o by (p, q) and z_c
//!   against PySCF's `Lvec` at 1e-7 in magnitude
//!   (`cpp-final:test/gtest/response_zvector_gpu.cpp`'s bar: PySCF's
//!   Lagrange solve and the CI response's 1e-8), the orbitals' signs
//!   being PySCF's own choice.
//! - **Every solve's true residual at or under 1e-10**, and z_c off every
//!   root at 1e-12.
//!
//! The stretched water's roots are the fixture's up to sign, so z_c,r and
//! Θ_sr are compared in the fixture's phase of each root. Not gated
//! (implied by z against the references): H̃ z_o + b recomputed by hand.
//! - **The one restart** (`zvector`'s step 3.), on H₂CO SA-2 at an H̃
//!   whose response is loose, 1e-2: the gap between the recurrence's
//!   residual and the truth is then a floor far above 1e-10, root 0's
//!   solve at 1e-10 returning there unrestarted (its true residual past
//!   1.5 t). A solve at a third of that floor stops where the floor holds
//!   its true residual past 1.5 t again, unrestarted; one at 1 / 1.25 of
//!   that true residual, at or over the last stop, puts the same first
//!   pass in its window (t, 1.5 t]. The solve's iterates do not depend on
//!   t, so unrestarted it would stop no later than the last solve, and
//!   its products past that solve's are the restart's: held, with its
//!   true residual at or under t / 2.
//!
//! Each test runs in about 2 s or under in debug.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::solver::{Solver as CiSolver, Solving};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Hessian, host_len, store_len};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_mcscf::solve::{self, Options};
use fb_mcscf::zvector::{self, Solved, response_tolerance_for};
use fb_recipes::davidson::{ascending, jacobi};

use crate::common;
use common::pyscf_rows;

/// The Z-vector's tolerance on its true residual, the default.
const TOLERANCE: f64 = 1e-10;
/// The stretched water's: each block against the fixture's, of its
/// largest element at least 1, and H̃'s CI response.
const STRETCHED_BAR: f64 = 1e-9;
const STRETCHED_RESPONSE: f64 = 1e-12;
/// H₂CO's: z against PySCF's `Lvec` in magnitude.
const PYSCF_BAR: f64 = 1e-7;
/// z_c's overlap with every root.
const OFF_ROOTS_BAR: f64 = 1e-12;
/// The roots against the fixture's, hartree, and the canonical orbitals'
/// energies and occupations against PySCF's.
const ENERGY_BAR: f64 = 1e-8;
const ORBITAL_BAR: f64 = 1e-6;
/// The restart case's H̃ response, loose so that the gap between the
/// recurrence's residual and the truth is a floor far above
/// [`TOLERANCE`] (4.4e-7 on the gfx1200; 1e-3 leaves it at 2.6e-10, under
/// twice the 1.5 t the ladder's first step needs past).
const RESTART_RESPONSE: f64 = 1e-2;
/// The CI's relative residual and Davidson iterations.
const CI_TOLERANCE: f64 = 1e-13;
const CI_ITERATIONS: usize = 200;
/// H₂CO's CASSCF convergence, the gradient test's.
const CONV_TOL_GRAD: f64 = 1e-9;
/// The ring of the manager's passes.
const RING: usize = 2;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect(file)).expect(file)
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

fn atoms(v: &serde_json::Value) -> Vec<Atom> {
    (v.as_array().expect("atoms").iter())
        .map(|a| {
            let at = floats(&a["coord"]);
            Atom {
                position: Double3 {
                    x: at[0],
                    y: at[1],
                    z: at[2],
                },
                element: Element::from_symbol(a["symbol"].as_str().expect("a symbol")),
            }
        })
        .collect()
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// What a case's z is held to.
enum Want {
    /// The stretched water's exact z a root: z_o (`n_mo²`, K_pq at p > q),
    /// z_c (`L R`) and, at unequal weights, Θ (`R²`, Θ_sr at s + R r).
    Stretched {
        orbital: Vec<Vec<f64>>,
        ci: Vec<Vec<f64>>,
        theta: Option<Vec<Vec<f64>>>,
    },
    /// PySCF's `Lvec` a root over its `pairs`, and the canonical orbitals'
    /// core and virtual energies and natural occupations.
    Pyscf {
        pairs: Vec<(usize, usize)>,
        orbital: Vec<Vec<f64>>,
        ci: Vec<Vec<f64>>,
        orbitals: [Vec<f64>; 3],
    },
}

/// One state average.
struct Case {
    name: String,
    weights: Vec<f64>,
    /// The fixture's roots' energies.
    energies: Vec<f64>,
    /// The orbitals, in the tree's AO order: the fixture's, or the
    /// CASSCF's start.
    c: Vec<f64>,
    /// The fixture's roots, full layout, side by side; none for a case the
    /// CASSCF solves first.
    ci: Option<Vec<f64>>,
    want: Want,
    /// Root 0's restart ladder in place of every root's solve at
    /// [`TOLERANCE`] (the module's last item).
    restart: bool,
}

/// One molecule's cases.
struct Reference {
    molecule: Molecule,
    basis: String,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    electrons: (usize, usize),
    cases: Vec<Case>,
}

/// The stretched water's three state averages.
fn stretched() -> Reference {
    let doc = json("casscf_stretched.json");
    let all = doc["cases"].as_array().expect("cases");
    let first = &all[0];
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let electrons = floats(&first["nelecas"]);
    let cases = [
        "h2o_631g_sa3_unequal",
        "h2o_631g_sa2_unequal",
        "h2o_631g_sa3",
    ]
    .iter()
    .map(|name| {
        let case = all.iter().find(|c| c["name"] == *name).expect("the case");
        assert_eq!(case["basis"], "6-31g");
        assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
        let array = |key: &str| read(case["arrays"][key].as_str().expect("a file"));
        let weights = floats(&case["weights"]);
        let roots = 0..weights.len();
        let per_root = |key: &str| -> Vec<Vec<f64>> {
            roots
                .clone()
                .map(|r| array(&format!("root{r}_{key}")))
                .collect()
        };
        let equal = case["equal_weights"].as_bool().expect("a flag");
        Case {
            name: (*name).to_owned(),
            energies: floats(&case["energies"]),
            c: array("c"),
            ci: Some(array("ci")),
            restart: false,
            want: Want::Stretched {
                orbital: per_root("z_orb"),
                ci: per_root("z_ci"),
                theta: (!equal).then(|| per_root("z_theta")),
            },
            weights,
        }
    })
    .collect();
    Reference {
        molecule: Molecule::new(atoms(&first["atoms"]), 0, 1),
        basis: "6-31g".to_owned(),
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        electrons: (electrons[0] as usize, electrons[1] as usize),
        cases,
    }
}

/// H₂CO SA-2 of `casscf_gradient.json`, from `casscf_start.json`'s
/// orbitals; root 0's restart ladder in place of its checks against
/// PySCF's when `restart`.
fn formaldehyde(restart: bool) -> Reference {
    let doc = json("casscf_gradient.json");
    let entry = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == "h2co_ccpvdz_sa2")
        .expect("the case");
    assert_eq!(entry["aux_basis"]["name"], "cc-pVDZ-JKFIT");
    assert_eq!(entry["basis"], "cc-pvdz");
    let size = |key: &str| entry[key].as_u64().expect("a size") as usize;
    let start = &json("casscf_start.json")["cases"][entry["from"].as_str().expect("a start")];
    let pairs = (entry["pairs"].as_array().expect("pairs").iter())
        .map(|p| {
            let p = floats(p);
            (p[0] as usize, p[1] as usize)
        })
        .collect();
    let roots = entry["roots"].as_array().expect("roots");
    let orbital = roots.iter().map(|r| floats(&r["z"]["orbital"])).collect();
    let ci = (roots.iter())
        .map(|r| {
            (r["z"]["ci"].as_array().expect("a matrix a root").iter())
                .flat_map(|m| m.as_array().expect("rows").iter().flat_map(floats))
                .collect()
        })
        .collect();
    let orbitals = ["core_energies", "virtual_energies", "natural_occupations"]
        .map(|key| floats(&entry["orbitals"][key]));
    let half = size("nelecas") / 2;
    Reference {
        molecule: Molecule::new(atoms(&entry["atoms"]), 0, 1),
        basis: "cc-pvdz".to_owned(),
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        electrons: (half, half),
        cases: vec![Case {
            name: "h2co_ccpvdz_sa2".to_owned(),
            weights: floats(&entry["weights"]),
            energies: floats(&entry["energies"]),
            c: read(start["c"].as_str().expect("a file")),
            ci: None,
            restart,
            want: Want::Pyscf {
                pairs,
                orbital,
                ci,
                orbitals,
            },
        }],
    }
}

/// What every step of the plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// `T + V`, square.
    h: Vec<f64>,
    e_nuc: f64,
    reference: Reference,
    alpha: StringSet,
    beta: StringSet,
    /// syevd's work at n_mo, the CASSCF's rotation's.
    lwork: usize,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<ProbeOutput>,
}

impl Bus for Run {
    type Shared = Shared;
    fn shared(&self) -> &Shared {
        &self.shared
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// The manager and the metric it is built from.
struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

/// The manager's lock and every GPU's.
fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

#[derive(Clone, Copy)]
struct EriS;

impl Step<Run> for EriS {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = Eri;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Eri> {
        let q = s.dims.n_aux;
        let demand = budget.demand();
        let manager = EriManager::new(
            &s.dims,
            1,
            RING,
            None,
            (0.0, false, false),
            (demand.device, demand.pinned),
            budget,
        );
        lock_eri_and_every_gpu(budget);
        Ok(Eri {
            manager,
            metric: (0..budget.gpus())
                .map(|g| budget.device(g, q * q))
                .collect(),
            staging: Some(budget.pinned(0, q * q)),
        })
    }

    fn compute(
        out: &mut Eri,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&s.metric);
        for (g, metric) in out.metric.iter_mut().enumerate() {
            staging = held.gpu(g).stream().upload(metric, staging)?.sync()?;
        }
        out.staging = Some(staging);
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            &out.metric,
            held,
            streams,
            scratch,
        )
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// What the probe read back for one case.
#[derive(Default)]
struct Got {
    /// The roots' energies at the case's orbitals.
    energies: Vec<f64>,
    /// The canonical orbitals' core and virtual energies and natural
    /// occupations, where the case solved the CASSCF.
    orbitals: Option<[Vec<f64>; 3]>,
    /// The roots, full layout, side by side.
    roots: Vec<f64>,
    /// A root's solve, z_o, z_c and Θ.
    solved: Vec<Solved>,
    /// A restart case's ladder: each solve's tolerance and what it
    /// reported, in order.
    ladder: Vec<(f64, Solved)>,
    z_o: Vec<Vec<f64>>,
    z_c: Vec<Vec<f64>>,
    theta: Vec<Vec<f64>>,
}

/// The layouts of one case's tenants.
struct Layouts {
    casscf: Option<solve::Spans>,
    ci: CiSolver,
    response: Response,
    zvector: zvector::Spans,
}

/// The probe's device buffers on gpu0, its scratch's layouts, and what it
/// read back.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    root_matrices: [DeviceBuf<f64>; 4],
    gradients: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    tables: Option<common::Tables>,
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    start: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    layouts: Vec<Option<Layouts>>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    got: Vec<Got>,
}

#[derive(Clone, Copy)]
struct Probe;

/// Upload `host` into the head of `device` through `staging`.
fn upload(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    mut staging: PinnedBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    staging[..host.len()].copy_from_slice(host);
    held.gpu(0)
        .stream()
        .upload(&mut part_mut(device, 0, host.len()), staging)?
        .sync()
}

/// Download the head `len` of `device` through `staging`.
fn download(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    staging: PinnedBuf<f64>,
) -> Result<(Vec<f64>, PinnedBuf<f64>)> {
    let staging = held
        .gpu(0)
        .stream()
        .download(staging, &part(device, 0, len))?
        .sync()?;
    Ok((staging[..len].to_vec(), staging))
}

/// The `n × n` column-major `a`'s eigenvectors, ascending in `sign`
/// times their eigenvalues, and the eigenvalues in that order.
fn eigen(mut a: Vec<f64>, n: usize, sign: f64) -> (Vec<f64>, Vec<f64>) {
    for v in &mut a {
        *v *= sign;
    }
    let mut vectors = vec![0.0; n * n];
    jacobi(&mut a, &mut vectors, n);
    let order = ascending(&a, n);
    let values = order.iter().map(|&j| sign * a[j + n * j]).collect();
    let sorted = (order.iter())
        .flat_map(|&j| vectors[n * j..n * (j + 1)].to_vec())
        .collect();
    (sorted, values)
}

impl ProbeOutput {
    /// At the orbitals in `c`: the active-space integrals, H₀ into the
    /// sigma, the CI's roots, from `start` when `warm`, into `roots`, the
    /// weighted RDMs and the Fock; the roots' energies, E_core and the
    /// staging back.
    fn point(
        &mut self,
        s: &Shared,
        manager: &EriManager,
        held: &mut Held<'_>,
        t: &mut common::Carved<'_>,
        (solving, weights, warm): (&mut Solving<'_>, &[f64], bool),
        staging: PinnedBuf<f64>,
    ) -> Result<(Vec<f64>, f64, PinnedBuf<f64>)> {
        let r = &s.reference;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut self.h_eff, 0, a * a),
            eri: part_mut(&mut self.eri, 0, a * a * a * a),
            ppaa: part_mut(&mut self.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut self.papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (r.n_core, a),
            s.e_nuc,
            (&mut t.work, &mut self.slab),
            &mut into,
        )?;
        // H₀ from the integrals: (tu|vw) column-major is its row-major
        // order, by its 8-fold symmetry, and h_eff is symmetric.
        let (h_eff, staging) = download(held, &into.h_eff, a * a, staging)?;
        let (eri, staging) = download(held, &into.eri, a.pow(4), staging)?;
        let staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, staging)?
            .sync()?;
        let block = ci_dim(s) * weights.len();
        let roots = solving.solve(
            held,
            &t.sigma,
            (&t.sets.0, &t.sets.1),
            (CI_TOLERANCE, CI_ITERATIONS),
            warm.then(|| part(&self.start, 0, block)),
            &mut part_mut(&mut self.roots, 0, block),
        )?;
        let len = self.rdm_scratch.len();
        rdm::rdm12(
            held.gpu(0),
            (&t.sets.0, &t.sets.1),
            CiLayout::Full,
            weights,
            &part(&self.roots, 0, block),
            &mut part_mut(&mut self.gamma, 0, a * a),
            &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
            &mut part_mut(&mut self.rdm_scratch, 0, len),
        )?;
        let [inactive, active, generalized, gradient] = &mut self.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, gradient.len()),
        };
        let (_, staging) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&self.h, 0, n * n), part(&self.c, 0, n * m), m),
            (r.n_core, a),
            (e_core, &into),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, staging),
            &mut matrices,
        )?;
        Ok((roots.energies, e_core, staging))
    }

    /// The CASSCF's orbitals in `c` put in PySCF's canonical ones: the core
    /// and virtual blocks of F^I + F^A at the weighted RDMs diagonalized,
    /// ascending, and the active space's natural orbitals, descending;
    /// their energies and occupations back, and the staging.
    fn canonicalize(
        &mut self,
        s: &Shared,
        held: &mut Held<'_>,
        staging: PinnedBuf<f64>,
    ) -> Result<([Vec<f64>; 3], PinnedBuf<f64>)> {
        let r = &s.reference;
        let (n, m, nc, a) = (s.dims.n_ao, r.n_mo, r.n_core, r.n_act);
        let (inactive, staging) = download(held, &self.matrices[0], m * m, staging)?;
        let (active, staging) = download(held, &self.matrices[1], m * m, staging)?;
        let (gamma, staging) = download(held, &self.gamma, a * a, staging)?;
        let (c, staging) = download(held, &self.c, n * m, staging)?;
        let f = |p: usize, q: usize| inactive[p + m * q] + active[p + m * q];
        let block = |from: usize, len: usize| -> Vec<f64> {
            (0..len * len)
                .map(|at| f(from + at % len, from + at / len))
                .collect()
        };
        let nv = m - nc - a;
        let (core, core_energies) = eigen(block(0, nc), nc, 1.0);
        let (natural, occupations) = eigen(gamma, a, -1.0);
        let (virtual_, virtual_energies) = eigen(block(nc + a, nv), nv, 1.0);
        let mut u = vec![0.0; m * m];
        for (from, len, v) in [(0, nc, &core), (nc, a, &natural), (nc + a, nv, &virtual_)] {
            for j in 0..len {
                for i in 0..len {
                    u[from + i + m * (from + j)] = v[i + len * j];
                }
            }
        }
        let mut rotated = vec![0.0; n * m];
        for j in 0..m {
            for k in 0..m {
                let ukj = u[k + m * j];
                if ukj != 0.0 {
                    for i in 0..n {
                        rotated[i + n * j] += c[i + n * k] * ukj;
                    }
                }
            }
        }
        let staging = upload(held, &rotated, &mut self.c, staging)?;
        Ok(([core_energies, virtual_energies, occupations], staging))
    }
}

/// The full layout's length of the probe's CI.
fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let r = &s.reference;
        let integrals = EriManager::active_space_least(&s.dims, (r.n_mo, r.n_act), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(r.n_core + r.n_act), 1), (2, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let r = &s.reference;
        let (m, a) = (r.n_mo, r.n_act);
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = ci_dim(s);
        let most = r.cases.iter().map(|c| c.weights.len()).max().unwrap_or(1);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The tables after the step's other tenants, which may need the
        // start of gpu0's region; sized by a sigma laid out apart.
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let sigma = &sizing;
        let mut layouts = Vec::new();
        for case in &r.cases {
            let roots = case.weights.len();
            // The loop's order or a canonical space's, under it: `lwork`
            // is the largest over them.
            let lwork = |order| match order <= m {
                true => Ok(s.lwork),
                false => Err(Error::config(format!("no syevd at order {order}"))),
            };
            let casscf = match case.ci {
                Some(_) => None,
                None => Some(solve::Spans::new(
                    &mut device,
                    &mut pinned,
                    &s.dims,
                    (sigma, &s.alpha, &s.beta),
                    (m, r.n_core, a),
                    roots,
                    lwork,
                )?),
            };
            let ci = CiSolver::new(
                &mut device,
                &mut pinned,
                sigma,
                (&s.alpha, &s.beta),
                roots,
                lwork,
            )?;
            let response = Response::new(
                &mut device,
                &mut pinned,
                sigma,
                (&s.alpha, &s.beta),
                (m, r.n_core, a),
                (roots, 1),
            )
            .deflating(&mut device, &mut pinned);
            let zvector = zvector::Spans::new(&mut device, &mut pinned, count, roots);
            layouts.push(Some(Layouts {
                casscf,
                ci,
                response,
                zvector,
            }));
        }
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a.pow(4)),
            h_eff: budget.device(0, a * a),
            eri: budget.device(0, a.pow(4)),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            root_matrices: [m * m, m * m, m * m, count].map(|len| budget.device(0, len)),
            gradients: budget.device(0, count * most),
            z_o: budget.device(0, count * most),
            z_c: budget.device(0, dim * most * most),
            fock_scratch: budget.device(0, fock::scratch_len(n, m, a)),
            store: budget.device(0, store_len(n, m, r.n_core, a)),
            roots: budget.device(0, dim * most),
            start: budget.device(0, dim * most),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            staging: Some(
                budget.pinned(
                    0,
                    [
                        n * m,
                        n * n,
                        host_len(m, r.n_core, a),
                        sigma.staging_len(),
                        dim * most * most,
                        count * most,
                    ]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
                ),
            ),
            layouts,
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            got: Vec::new(),
            tables: Some(tables),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut t = (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let r = &s.reference;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = ci_dim(s);
        let manager = &view.read(EriS).manager;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        for (index, case) in r.cases.iter().enumerate() {
            let nroots = case.weights.len();
            let block = dim * nroots;
            let layouts = out.layouts[index].take().expect("the layouts are home");
            let mut solving = layouts.ci.carve(lease);
            let mut responding = layouts.response.carve(lease);
            let mut tenants = layouts.zvector.carve(lease);
            let mut got = Got::default();
            staging = upload(held, &case.c, &mut out.c, staging)?;
            let e_core;
            if let Some(ci) = &case.ci {
                staging = upload(held, ci, &mut out.start, staging)?;
                (got.energies, e_core, staging) = out.point(
                    s,
                    manager,
                    held,
                    &mut t,
                    (&mut solving, &case.weights, true),
                    staging,
                )?;
            } else {
                // The CASSCF, then its canonical orbitals, the CI solved
                // there afresh.
                let casscf = layouts.casscf.expect("a solve's layout");
                let options = Options {
                    conv_tol_grad: CONV_TOL_GRAD,
                    ..Options::default()
                };
                casscf.carve(lease).solve(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.h, 0, n * n), s.e_nuc),
                    (&mut t.sigma, &mut t.response),
                    (&t.sets.0, &t.sets.1),
                    (&case.weights, &options),
                    None,
                    (&mut out.c, &mut out.start),
                )?;
                (_, _, staging) = out.point(
                    s,
                    manager,
                    held,
                    &mut t,
                    (&mut solving, &case.weights, true),
                    staging,
                )?;
                let orbitals;
                (orbitals, staging) = out.canonicalize(s, held, staging)?;
                got.orbitals = Some(orbitals);
                (got.energies, e_core, staging) = out.point(
                    s,
                    manager,
                    held,
                    &mut t,
                    (&mut solving, &case.weights, false),
                    staging,
                )?;
            }
            (got.roots, staging) = download(held, &out.roots, block, staging)?;

            // Each root's g_I at its own RDMs and the averaged orbitals.
            for root in 0..nroots {
                let mut one_hot = vec![0.0; nroots];
                one_hot[root] = 1.0;
                let len = out.rdm_scratch.len();
                rdm::rdm12(
                    held.gpu(0),
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &one_hot,
                    &part(&out.roots, 0, block),
                    &mut part_mut(&mut out.gamma, 0, a * a),
                    &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
                    &mut part_mut(&mut out.rdm_scratch, 0, len),
                )?;
                let [inactive, active, generalized, gradient] = &mut out.root_matrices;
                let mut matrices = Matrices {
                    inactive: part_mut(inactive, 0, m * m),
                    active: part_mut(active, 0, m * m),
                    generalized: part_mut(generalized, 0, m * m),
                    gradient: part_mut(gradient, 0, count),
                };
                let integrals = ActiveSpaceInto {
                    h_eff: part_mut(&mut out.h_eff, 0, a * a),
                    eri: part_mut(&mut out.eri, 0, a * a * a * a),
                    ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
                    papa: part_mut(&mut out.papa, 0, m * m * a * a),
                };
                (_, staging) = fock::build(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                    (r.n_core, a),
                    (e_core, &integrals),
                    (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                    (&mut out.fock_scratch, staging),
                    &mut matrices,
                )?;
                held.gpu(0).stream().copy_device(
                    &mut part_mut(&mut out.gradients, root * count, count),
                    &matrices.gradient,
                )?;
            }
            // The weighted RDMs again, for H.
            let len = out.rdm_scratch.len();
            rdm::rdm12(
                held.gpu(0),
                (&t.sets.0, &t.sets.1),
                CiLayout::Full,
                &case.weights,
                &part(&out.roots, 0, block),
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
                &mut part_mut(&mut out.rdm_scratch, 0, len),
            )?;

            // H and H̃ at the averaged RDMs, then each root's Z-vector.
            {
                let [inactive, active, generalized, gradient] = &mut out.matrices;
                let matrices = Matrices {
                    inactive: part_mut(inactive, 0, m * m),
                    active: part_mut(active, 0, m * m),
                    generalized: part_mut(generalized, 0, m * m),
                    gradient: part_mut(gradient, 0, count),
                };
                let integrals = ActiveSpaceInto {
                    h_eff: part_mut(&mut out.h_eff, 0, a * a),
                    eri: part_mut(&mut out.eri, 0, a * a * a * a),
                    ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
                    papa: part_mut(&mut out.papa, 0, m * m * a * a),
                };
                let (hessian, host) = Hessian::new(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                    (r.n_core, a),
                    &integrals,
                    (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                    &matrices,
                    (&mut out.store, staging),
                )?;
                let diagonal = host[..count].to_vec();
                staging = host;
                let response = match (&case.want, case.restart) {
                    (_, true) => RESTART_RESPONSE,
                    (Want::Stretched { .. }, false) => STRETCHED_RESPONSE,
                    (Want::Pyscf { .. }, false) => response_tolerance_for(TOLERANCE),
                };
                let mut relaxed = RelaxedHessian::new(
                    hessian,
                    held,
                    (&t.sigma, &mut t.response),
                    (&t.sets.0, &t.sets.1),
                    (&got.energies, &case.weights, part(&out.roots, 0, block)),
                    (
                        part(&matrices.inactive, 0, m * m),
                        part(&integrals.ppaa, 0, m * m * a * a),
                        part(&integrals.papa, 0, m * m * a * a),
                    ),
                    &mut responding,
                )?
                .response_tolerance(response);
                // The ladder: the floor at TOLERANCE, a stop under a third
                // of it, then one just under that stop's true residual.
                if case.restart {
                    let mut tolerance = TOLERANCE;
                    for share in [None, Some(1.0 / 3.0), Some(1.0 / 1.25)] {
                        if let (Some(share), Some((_, last))) = (share, got.ladder.last()) {
                            tolerance = share * last.residual;
                        }
                        let mut theta = vec![0.0; nroots * (nroots - 1) / 2];
                        let solved = tenants.solve(
                            held,
                            &mut relaxed,
                            (&part(&out.gradients, 0, count), &diagonal),
                            tolerance,
                            (
                                &mut part_mut(&mut out.z_o, 0, count),
                                &mut part_mut(&mut out.z_c, 0, block),
                            ),
                            &mut theta,
                        )?;
                        got.ladder.push((tolerance, solved));
                    }
                }
                for root in (0..nroots).filter(|_| !case.restart) {
                    let mut theta = vec![0.0; nroots * (nroots - 1) / 2];
                    let solved = tenants.solve(
                        held,
                        &mut relaxed,
                        (&part(&out.gradients, root * count, count), &diagonal),
                        TOLERANCE,
                        (
                            &mut part_mut(&mut out.z_o, root * count, count),
                            &mut part_mut(&mut out.z_c, root * block, block),
                        ),
                        &mut theta,
                    )?;
                    got.solved.push(solved);
                    got.theta.push(theta);
                }
            }
            let (z_o, z_c);
            (z_o, staging) = download(held, &out.z_o, count * nroots, staging)?;
            (z_c, staging) = download(held, &out.z_c, block * nroots, staging)?;
            got.z_o = z_o.chunks(count).map(<[f64]>::to_vec).collect();
            got.z_c = z_c.chunks(block).map(<[f64]>::to_vec).collect();
            out.got.push(got);
        }
        out.staging = Some(staging);
        Ok(())
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The plan over `reference` on gpu0, budgeted and run, its orbitals
/// in the tree's AO order first.
fn run(mut reference: Reference) -> Plan<Run> {
    fb_core_gpu::check_library().unwrap();
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
    let basis = place(fb_io::basis::resolve_basis(&reference.basis).unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    // The stretched fixture's rows are PySCF's; casscf_start.json's are
    // the tree's already.
    if reference.cases.iter().any(|c| c.ci.is_some()) {
        let order = pyscf_rows(&basis);
        let rows = order.len();
        for case in &mut reference.cases {
            let c = case.c.clone();
            for (to, &from) in order.iter().enumerate() {
                for i in 0..c.len() / rows {
                    case.c[to + rows * i] = c[from + rows * i];
                }
            }
        }
    }
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&reference.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    // Both are the packed lower triangle, row p's columns `q <= p` at
    // `p (p + 1) / 2 + q`, as the metric's.
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&reference.molecule);
    let alpha = StringSet::new(reference.n_act, reference.electrons.0).unwrap();
    let beta = StringSet::new(reference.n_act, reference.electrons.1).unwrap();
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        // The loop's order, and the canonical core's and virtuals'.
        let virtuals = reference.n_mo - reference.n_core - reference.n_act;
        let orders = [reference.n_mo, reference.n_core, virtuals].into_iter();
        let orders = orders.filter(|&k| k > 0);
        fb_core_gpu::device::syevd_lwork(orders, |k| gpu.syevd_lwork(k)).unwrap()
    };
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            h,
            e_nuc,
            reference,
            alpha,
            beta,
            lwork,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// The largest |a_i − b_i|, or of their magnitudes.
fn off(a: &[f64], b: &[f64], magnitude: bool) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0_f64, |l, (x, y)| {
        l.max(match magnitude {
            true => (x.abs() - y.abs()).abs(),
            false => (x - y).abs(),
        })
    })
}

/// Every case's checks (the module's list).
fn check(plan: &Plan<Run>) {
    let s = &plan.bus().shared;
    let r = &s.reference;
    let m = r.n_mo;
    let pairs = Pairs::new(m, r.n_core, r.n_act).unwrap();
    let dim = s.alpha.count() * s.beta.count();
    for (case, got) in r.cases.iter().zip(&plan.output(Probe).got) {
        let name = &case.name;
        let nroots = case.weights.len();
        for (root, (e, want)) in got.energies.iter().zip(&case.energies).enumerate() {
            let missed = (e - want).abs();
            println!("{name} root {root}: E {e:.12}, off the reference {missed:.2e}");
            assert!(missed <= ENERGY_BAR, "{name} root {root}'s energy");
        }
        if let (Some(got), Want::Pyscf { orbitals, .. }) = (&got.orbitals, &case.want) {
            for (what, (mine, theirs)) in ["core", "virtual", "occupations"]
                .iter()
                .zip(got.iter().zip(orbitals))
            {
                let missed = off(mine, theirs, false);
                println!("{name}: canonical {what} off PySCF's by {missed:.2e}");
                assert!(missed <= ORBITAL_BAR, "{name}: the canonical {what}");
            }
        }
        if case.restart {
            check_restart(name, &got.ladder);
            continue;
        }
        for root in 0..nroots {
            let solved = got.solved[root];
            let (z_o, z_c, theta) = (&got.z_o[root], &got.z_c[root], &got.theta[root]);
            println!(
                "{name} root {root}: {} products, true residual {:.2e}",
                solved.products, solved.residual
            );
            assert!(
                solved.residual <= TOLERANCE,
                "{name} root {root}'s residual"
            );
            let mut overlap = 0.0_f64;
            for of in 0..nroots {
                for with in 0..nroots {
                    let z = &z_c[of * dim..][..dim];
                    let c = &got.roots[with * dim..][..dim];
                    overlap = overlap.max(z.iter().zip(c).map(|(x, y)| x * y).sum::<f64>().abs());
                }
            }
            println!("{name} root {root}: z_c's largest overlap with a root {overlap:.2e}");
            assert!(
                overlap <= OFF_ROOTS_BAR,
                "{name} root {root}: z_c off the roots"
            );
            match &case.want {
                Want::Stretched {
                    orbital,
                    ci,
                    theta: want_theta,
                } => {
                    let mut want_o = vec![0.0; pairs.count()];
                    for q in 0..m {
                        for p in q + 1..m {
                            if let Some(at) = pairs.position(p, q) {
                                want_o[at] = orbital[root][p + m * q];
                            }
                        }
                    }
                    let want_t: Vec<f64> = match want_theta {
                        Some(t) => (0..nroots)
                            .flat_map(|low| {
                                (low + 1..nroots).map(move |high| t[root][high + nroots * low])
                            })
                            .collect(),
                        None => vec![0.0; theta.len()],
                    };
                    // z_c,r and Θ_sr in the fixture's phase of each root:
                    // the re-solved roots are the fixture's up to sign.
                    let phase: Vec<f64> = (0..nroots)
                        .map(|rr| {
                            let mine = &got.roots[rr * dim..][..dim];
                            let theirs = &case.ci.as_ref().expect("the roots")[rr * dim..][..dim];
                            mine.iter()
                                .zip(theirs)
                                .map(|(x, y)| x * y)
                                .sum::<f64>()
                                .signum()
                        })
                        .collect();
                    let z_c: Vec<f64> = (z_c.iter().enumerate())
                        .map(|(at, z)| phase[at / dim] * z)
                        .collect();
                    let theta: Vec<f64> = (0..nroots)
                        .flat_map(|low| (low + 1..nroots).map(move |high| (low, high)))
                        .zip(theta)
                        .map(|((low, high), t)| phase[low] * phase[high] * t)
                        .collect();
                    for (what, mine, theirs) in [
                        ("z_o", &z_o[..], &want_o[..]),
                        ("z_c", &z_c[..], &ci[root][..]),
                        ("Θ", &theta[..], &want_t[..]),
                    ] {
                        let bar = STRETCHED_BAR * largest(theirs).max(1.0);
                        let missed = off(mine, theirs, false);
                        println!(
                            "{name} root {root}: {what} off the fixture by {missed:.2e} (bar \
                             {bar:.1e}, largest {:.3e})",
                            largest(theirs)
                        );
                        assert!(missed <= bar, "{name} root {root}: {what}");
                    }
                    if want_theta.is_none() {
                        assert!(
                            theta.iter().all(|t| *t == 0.0),
                            "{name} root {root}: Θ at equal weights"
                        );
                    }
                }
                Want::Pyscf {
                    pairs: theirs,
                    orbital,
                    ci,
                    ..
                } => {
                    let mine: Vec<f64> = (theirs.iter())
                        .map(|&(p, q)| z_o[pairs.position(p, q).expect("a pair")])
                        .collect();
                    assert_eq!(theirs.len(), pairs.count(), "{name}: every pair");
                    for (what, mine, theirs) in [
                        ("z_o", &mine[..], &orbital[root][..]),
                        ("z_c", &z_c[..], &ci[root][..]),
                    ] {
                        let missed = off(mine, theirs, true);
                        println!(
                            "{name} root {root}: |{what}| off PySCF's by {missed:.2e} (largest \
                             {:.3e})",
                            largest(theirs)
                        );
                        assert!(missed <= PYSCF_BAR, "{name} root {root}: {what}");
                    }
                }
            }
        }
    }
}

/// The restart ladder's checks (the module's last item).
fn check_restart(name: &str, ladder: &[(f64, Solved)]) {
    for (tolerance, solved) in ladder {
        println!(
            "{name} root 0 at the tolerance {tolerance:.3e}: {} products, true residual {:.3e}",
            solved.products, solved.residual
        );
    }
    let [(_, floor), (stop, below), (window, restarted)] = ladder else {
        panic!("{name}: a ladder of three solves");
    };
    assert!(
        floor.residual > 1.5 * TOLERANCE,
        "{name}: the true residual's floor above 1.5 t at t {TOLERANCE:.1e}"
    );
    assert!(
        below.residual > 1.5 * stop,
        "{name}: the stop's true residual past its window, so it returned unrestarted"
    );
    assert!(
        stop <= window,
        "{name}: the window's tolerance at or over the stop's"
    );
    assert!(
        restarted.products > below.products,
        "{name}: the window's solve took the restart: more products than the stop's"
    );
    assert!(
        restarted.residual <= 0.5 * window,
        "{name}: the restart's true residual under t / 2"
    );
}

/// The stretched water at (0.5, 0.3, 0.2), (0.7, 0.3) and equal weights.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn stretched_water_z_and_rotations_match_the_fixture() {
    check(&run(stretched()));
}

/// H₂CO SA-2, this tree's CASSCF in PySCF's canonical orbitals, against
/// PySCF's `Lvec`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_sa2_z_matches_pyscfs_lvec() {
    check(&run(formaldehyde(false)));
}

/// H₂CO SA-2 at a loose H̃, root 0's solve set into its restart's window
/// (the module's last item).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_sa2_z_takes_its_one_restart() {
    check(&run(formaldehyde(true)));
}
