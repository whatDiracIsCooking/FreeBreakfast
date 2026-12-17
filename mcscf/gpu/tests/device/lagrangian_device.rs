//! `fb_mcscf::gradient`'s state-averaged Lagrangian (tier 4):
//! [`gradient::Tenants::lagrangian`] against the references of
//! `docs/casscf_gradient.md`, "The bars". The plan is
//! `zvector_device.rs`'s: a step that builds the manager's B, and a probe
//! that, per case, takes the orbitals and roots, the active-space
//! integrals, the CI re-solved there, each root's g_I, H and H̃ at the
//! weighted RDMs and each root's Z-vector at 1e-10, then each root's
//! Lagrangian, the one-hot mix at its own multipliers, and the gradient's
//! terms on the host from D, W, the pass's three-center term and W_PQ, as
//! `gradient_device.rs` contracts them.
//!
//! - **The stretched water** (`casscf_stretched.json`, 6-31G /
//!   cc-pVDZ-JKFIT CAS(4,4)), orbitals and roots from the fixture, the CI
//!   re-solved to 1e-13, H̃'s response at 1e-12: every root's total at
//!   (0.7, 0.3), three equal weights and (0.5, 0.3, 0.2) against the
//!   fixture's exact gradient to 1e-9 hartree/bohr
//!   (`cpp-final:test/gtest/mcscf_gradient_weights_gpu.cpp`'s bar: no solve
//!   of this tree's is in it but the Z-vector's 1e-10). At (0.5, 0.3, 0.2)
//!   Θ is in it: left out, the C++ tree missed by 3.3e-3.
//! - **Mixes** at (0.5, 0.3, 0.2): `[0.8, −0.5, 0.7]`, summing to 1, and
//!   `[0.6, −1.0, 0.4]`, summing to 0 (the core's own part off), each at its
//!   own Z-vector from the right-hand side `Σ_s v_s g_s`, every term against
//!   `Σ_s v_s` times the roots' to 1e-10 of the largest element compared,
//!   over every term of the mix: the two sides' Z-vectors are separate
//!   solves at 1e-10.
//! - **H₂CO SA-2** (`casscf_gradient.json`, cc-pVDZ / cc-pVDZ-JKFIT
//!   CAS(4,3), [0.5, 0.5]): this tree's `solve` from `casscf_start.json`'s
//!   orbitals to ‖g‖ < 1e-9, both roots' every term and total against
//!   PySCF's `df.grad.sacasscf` to 1e-8 hartree/bohr (the state-specific
//!   bar; the Z-vector's 1e-10 is under it).
//!
//! - **The relaxed dipole** (`casscf_dipole_relaxed.json`, #3382): at
//!   `casscf_hessian.json`'s stretched water, state-specific, (0.5, 0.3,
//!   0.2) and (0.4, 0.4, 0.2), every root's `Σ_A Z_A R_Ac − tr(d r_c)`,
//!   d the root's Lagrangian [`gradient::Tenants::lagrangian`] leaves at
//!   its own Z-vector (the field's relaxed density, `docs/casscf_hessian.md`,
//!   "The dipole derivative"), against −dE_I/dF_c by a five-point
//!   difference of PySCF-integral energies in the field, within twice the
//!   file's error estimate plus 1e-7 e (the milestone's dipole bar: the two
//!   codes' solves, z's and the orbitals', through dipole integrals of a
//!   few bohr).
//!
//! Every root's energy is held to the fixture's at 1e-8 first, its guard.
//! Not gated (implied by the unequal-weight fixture): Θ's fold alone. Each
//! test runs in a few seconds in debug.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy, nuclear_repulsion_gradient};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::solver::{Solver as CiSolver, Solving};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    Span,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager, GradientInto};
use fb_integrals_host::r_moment::moment_into;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::gradient;
use fb_mcscf::hessian::{Hessian, host_len, store_len};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_mcscf::solve::{self, Options};
use fb_mcscf::zvector::{self, response_tolerance_for};

use crate::common;
use common::pyscf_rows;

/// The Z-vector's tolerance on its true residual, the default.
const TOLERANCE: f64 = 1e-10;
/// H̃'s CI response on the stretched water.
const STRETCHED_RESPONSE: f64 = 1e-12;
/// The stretched water's totals against the fixture's, hartree/bohr.
const STRETCHED_BAR: f64 = 1e-9;
/// H₂CO's terms and totals against PySCF's, hartree/bohr.
const PYSCF_BAR: f64 = 1e-8;
/// A mix against the roots', of the largest element compared.
const MIX_BAR: f64 = 1e-10;
/// The roots against the fixture's, hartree.
const ENERGY_BAR: f64 = 1e-8;
/// The CI's relative residual and Davidson iterations.
const CI_TOLERANCE: f64 = 1e-13;
const CI_ITERATIONS: usize = 200;
/// H₂CO's CASSCF convergence, the gradient test's.
const CONV_TOL_GRAD: f64 = 1e-9;
/// The relaxed dipole's bar past twice the reference's estimate, e bohr.
const DIPOLE_BAR: f64 = 1e-7;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The mixes of the three unequal roots: summing to 1, and to 0.
const MIXES: [[f64; 3]; 2] = [[0.8, -0.5, 0.7], [0.6, -1.0, 0.4]];

/// The terms the test compares, in `casscf_gradient.json`'s names.
const TERMS: [&str; 5] = [
    "kinetic",
    "potential",
    "overlap",
    "two_electron",
    "nuclear_repulsion",
];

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

/// An `n_atom × 3` array of rows, flattened at `3 A + k`.
fn rows(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("rows").iter())
        .flat_map(floats)
        .collect()
}

/// What a root's Lagrangian is held to: the fixture's total gradient,
/// PySCF's terms in [`TERMS`]' order then the total, or the relaxed
/// dipole's three components, each with its bar.
enum Want {
    Total(Vec<f64>),
    Terms(Vec<Vec<f64>>),
    Dipole { dipole: Vec<f64>, bar: Vec<f64> },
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
    /// A root's reference.
    want: Vec<Want>,
    /// The mixes run beside the roots.
    mixes: Vec<Vec<f64>>,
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
        let want = (case["roots"].as_array().expect("roots").iter())
            .map(|r| Want::Total(rows(&r["gradient"])))
            .collect();
        Case {
            name: (*name).to_owned(),
            weights: floats(&case["weights"]),
            energies: floats(&case["energies"]),
            c: array("c"),
            ci: Some(array("ci")),
            want,
            mixes: match *name == "h2o_631g_sa3_unequal" {
                true => MIXES.iter().map(|v| v.to_vec()).collect(),
                false => Vec::new(),
            },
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
/// orbitals.
fn formaldehyde() -> Reference {
    let doc = json("casscf_gradient.json");
    let entry = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == "h2co_ccpvdz_sa2")
        .expect("the case");
    assert_eq!(entry["aux_basis"]["name"], "cc-pVDZ-JKFIT");
    assert_eq!(entry["basis"], "cc-pvdz");
    let size = |key: &str| entry[key].as_u64().expect("a size") as usize;
    let start = &json("casscf_start.json")["cases"][entry["from"].as_str().expect("a start")];
    let want = (entry["roots"].as_array().expect("roots").iter())
        .map(|r| {
            let mut terms: Vec<Vec<f64>> = TERMS.iter().map(|t| rows(&r["parts"][t])).collect();
            terms.push(rows(&r["total"]));
            Want::Terms(terms)
        })
        .collect();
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
            want,
            mixes: Vec::new(),
        }],
    }
}

/// `casscf_hessian.json`'s stretched water at the relaxed dipole's
/// references, `casscf_dipole_relaxed.json`: its R0's orbitals and roots,
/// each root held to `nuclear − dE_I/dF` within twice its estimate plus
/// [`DIPOLE_BAR`].
fn relaxed() -> Reference {
    let fixture = json("casscf_hessian.json");
    let reference = json("casscf_dipole_relaxed.json");
    let all = fixture["cases"].as_array().expect("cases");
    let wanted = reference["cases"].as_array().expect("cases");
    let first = all
        .iter()
        .find(|c| c["name"] == wanted[0]["name"])
        .expect("the case");
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let electrons = floats(&first["nelecas"]);
    let cases = (wanted.iter())
        .map(|dipoles| {
            let name = dipoles["name"].as_str().expect("a name");
            let case = all.iter().find(|c| c["name"] == name).expect("the case");
            assert_eq!(case["basis"], "6-31g");
            assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
            let array = |key: &str| read(case["arrays"][key].as_str().expect("a file"));
            let want = (dipoles["roots"].as_array().expect("roots").iter())
                .map(|r| Want::Dipole {
                    dipole: floats(&r["dipole"]),
                    bar: floats(&r["error_estimate"])
                        .iter()
                        .map(|e| 2.0 * e + DIPOLE_BAR)
                        .collect(),
                })
                .collect();
            Case {
                name: name.to_owned(),
                weights: floats(&case["weights"]),
                energies: floats(&case["energies"]),
                c: array("c"),
                ci: Some(array("ci")),
                want,
                mixes: Vec::new(),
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
    /// syevd's work, the largest over the CASSCF's orders.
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

/// One Lagrangian's results read back: the mix, its ω, D, W, the
/// three-center term and W_PQ.
struct Evaluated {
    mix: Vec<f64>,
    omega: f64,
    d: Vec<f64>,
    w: Vec<f64>,
    three_center: Vec<f64>,
    w_pq: Vec<f64>,
}

/// What the probe read back for one case.
#[derive(Default)]
struct Got {
    /// The roots' energies at the case's orbitals.
    energies: Vec<f64>,
    /// Each root's one-hot Lagrangian, then each mix's.
    roots: Vec<Evaluated>,
    mixes: Vec<Evaluated>,
    /// Every Z-vector's true residual.
    residuals: Vec<f64>,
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
    /// Each root's g_I, then the mix's right-hand side.
    gradients: DeviceBuf<f64>,
    /// Each root's z_o and z_c, then each mix's.
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    tables: Option<common::Tables>,
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    start: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    gradient: Option<gradient::Spans>,
    layouts: Vec<Option<Layouts>>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    lagrange_store: Vec<f64>,
    partner: Vec<f64>,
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

/// Upload `host` into `device` from `at` through `staging`.
fn upload_at(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    at: usize,
    mut staging: PinnedBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    staging[..host.len()].copy_from_slice(host);
    held.gpu(0)
        .stream()
        .upload(&mut part_mut(device, at, host.len()), staging)?
        .sync()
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
}

/// The full layout's length of the probe's CI.
fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

/// The most roots of a case and the most Lagrangians.
fn most(r: &Reference) -> (usize, usize) {
    let roots = r.cases.iter().map(|c| c.weights.len()).max().unwrap_or(1);
    let calls = (r.cases.iter())
        .map(|c| c.weights.len() + c.mixes.len())
        .max()
        .unwrap_or(1);
    (roots, calls)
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

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let r = &s.reference;
        let o = r.n_core + r.n_act;
        let calls = [
            EriManager::active_space_least(&s.dims, (r.n_mo, r.n_act), RING),
            EriManager::jk_least(&s.dims, (Some(o), 1), (2, RING)),
            gradient::lagrangian_least(&s.dims, &s.aux, (o, r.n_mo), gpus),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    #[allow(clippy::too_many_lines, reason = "every buffer of the probe")]
    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let r = &s.reference;
        let (m, a, o) = (r.n_mo, r.n_act, r.n_core + r.n_act);
        gradient::lagrangian_fits(&s.dims, &s.aux, (o, m), budget.gpus(), None)?;
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = ci_dim(s);
        let (roots, calls) = most(r);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The tables after the step's other tenants, which may need the
        // start of gpu0's region; sized by a sigma laid out apart.
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let sigma = &sizing;
        // The gradient's tenants first, where its manager call takes them.
        let grad = gradient::Spans::lagrangian(
            &s.dims,
            s.basis.natoms() as usize,
            (m, r.n_core, a),
            (roots, dim),
        );
        let (d, p) = grad.gpu0();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let mut layouts = Vec::new();
        for case in &r.cases {
            let nroots = case.weights.len();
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
                    nroots,
                    lwork,
                )?),
            };
            let ci = CiSolver::new(
                &mut device,
                &mut pinned,
                sigma,
                (&s.alpha, &s.beta),
                nroots,
                lwork,
            )?;
            let response = Response::new(
                &mut device,
                &mut pinned,
                sigma,
                (&s.alpha, &s.beta),
                (m, r.n_core, a),
                (nroots, 1),
            );
            let zvector = zvector::Spans::new(&mut device, &mut pinned, count, nroots);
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
            gradients: budget.device(0, count * (roots + 1)),
            z_o: budget.device(0, count * calls),
            z_c: budget.device(0, dim * roots * calls),
            fock_scratch: budget.device(0, fock::scratch_len(n, m, a)),
            store: budget.device(0, store_len(n, m, r.n_core, a)),
            roots: budget.device(0, dim * roots),
            start: budget.device(0, dim * roots),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            d: budget.device(0, n * n),
            w: budget.device(0, n * n),
            staging: Some(
                budget.pinned(
                    0,
                    [
                        n * m,
                        n * n,
                        host_len(m, r.n_core, a),
                        sigma.staging_len(),
                        dim * roots,
                        count * (roots + 1),
                    ]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
                ),
            ),
            gradient: Some(grad),
            layouts,
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            lagrange_store: vec![f64::NAN; q * o * m],
            partner: vec![f64::NAN; q * o * m],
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
        let (n, m, a, q) = (s.dims.n_ao, r.n_mo, r.n_act, s.dims.n_aux);
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = ci_dim(s);
        let n_atom = s.basis.natoms() as usize;
        let manager = &view.read(EriS).manager;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        let mut lagrange = (out.gradient.take().expect("the layout is home")).carve(lease)?;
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
                (got.energies, e_core, staging) = out.point(
                    s,
                    manager,
                    held,
                    &mut t,
                    (&mut solving, &case.weights, true),
                    staging,
                )?;
            }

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

            // H and H̃ at the averaged RDMs, then each root's Z-vector and
            // each mix's, at Σ_s v_s g_s.
            let mut thetas = Vec::new();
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
                let response = match case.ci {
                    Some(_) => STRETCHED_RESPONSE,
                    None => response_tolerance_for(TOLERANCE),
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
                let per_root;
                (per_root, staging) = download(held, &out.gradients, count * nroots, staging)?;
                for call in 0..nroots + case.mixes.len() {
                    let rhs = match call.checked_sub(nroots) {
                        None => call,
                        Some(mix) => {
                            let v = &case.mixes[mix];
                            let b: Vec<f64> = (0..count)
                                .map(|k| (0..nroots).map(|s| v[s] * per_root[k + count * s]).sum())
                                .collect();
                            staging =
                                upload_at(held, &b, &mut out.gradients, nroots * count, staging)?;
                            nroots
                        }
                    };
                    let mut theta = vec![0.0; nroots * (nroots - 1) / 2];
                    let solved = tenants.solve(
                        held,
                        &mut relaxed,
                        (&part(&out.gradients, rhs * count, count), &diagonal),
                        TOLERANCE,
                        (
                            &mut part_mut(&mut out.z_o, call * count, count),
                            &mut part_mut(&mut out.z_c, call * block, block),
                        ),
                        &mut theta,
                    )?;
                    got.residuals.push(solved.residual);
                    thetas.push(theta);
                }
            }

            // Each root's Lagrangian at its one-hot mix, then each mix's.
            for (call, theta) in thetas.iter().enumerate() {
                let mix = match call.checked_sub(nroots) {
                    None => (0..nroots)
                        .map(|s| f64::from(u8::from(s == call)))
                        .collect(),
                    Some(mix) => case.mixes[mix].clone(),
                };
                let mut three_center = vec![f64::NAN; 3 * n_atom];
                let mut w_pq = vec![f64::NAN; q * q];
                lagrange.lagrangian(
                    manager,
                    (&s.dims, (&s.basis, &s.aux)),
                    held,
                    (part(&out.c, 0, n * m), m),
                    (r.n_core, a),
                    (
                        (&t.sets.0, &t.sets.1),
                        part(&out.roots, 0, block),
                        &case.weights,
                    ),
                    &mix,
                    (
                        part(&out.z_o, call * count, count),
                        part(&out.z_c, call * block, block),
                        theta,
                    ),
                    (
                        part(&out.matrices[0], 0, m * m),
                        part(&out.ppaa, 0, m * m * a * a),
                        part(&out.papa, 0, m * m * a * a),
                    ),
                    (&mut out.lagrange_store, &mut out.partner),
                    (&mut out.d, &mut out.w),
                    GradientInto {
                        three_center: &mut three_center,
                        w: &mut w_pq,
                        exchange: None,
                    },
                )?;
                let (d, w);
                (d, staging) = download(held, &out.d, n * n, staging)?;
                (w, staging) = download(held, &out.w, n * n, staging)?;
                let evaluated = Evaluated {
                    omega: mix.iter().sum::<f64>().round(),
                    mix,
                    d,
                    w,
                    three_center,
                    w_pq,
                };
                match call < nroots {
                    true => got.roots.push(evaluated),
                    false => got.mixes.push(evaluated),
                }
            }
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

/// The largest |a_i − b_i|.
fn off(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// One Lagrangian's terms in [`TERMS`]' order, then the total, contracted
/// on the host as the gradient steps do.
fn terms(s: &Shared, got: &Evaluated) -> Vec<Vec<f64>> {
    let basis = &s.basis;
    let molecule = &s.reference.molecule;
    let charges = fb_integrals_host::v_potential_en::point_charges(molecule);
    let metric = fb_integrals_host::df_metric_gradient::metric_gradient(&s.aux, &got.w_pq);
    let overlap = fb_integrals_host::s_overlap_gradient::overlap_gradient(basis, &got.w);
    let mut terms: Vec<Vec<f64>> = vec![
        fb_integrals_host::t_kinetic_gradient::kinetic_gradient(basis, &got.d),
        fb_integrals_host::v_potential_en_gradient::potential_en_gradient(basis, &charges, &got.d),
        overlap.iter().map(|v| -v).collect(),
        (got.three_center.iter().zip(&metric))
            .map(|(g, m)| g + m)
            .collect(),
        (nuclear_repulsion_gradient(molecule).iter())
            .map(|v| got.omega * v)
            .collect(),
    ];
    let total = (0..terms[0].len())
        .map(|i| terms.iter().map(|t| t[i]).sum())
        .collect();
    terms.push(total);
    terms
}

/// The relaxed dipole of a Lagrangian's D about the origin,
/// `Σ_A Z_A R_Ac − tr(D r_c)`, from `r`, the three `r_c` matrices.
fn dipole(s: &Shared, r: &[f64], d: &[f64]) -> Vec<f64> {
    let n = s.dims.n_ao;
    let atoms = s.reference.molecule.atoms();
    (0..3)
        .map(|c| {
            let nuclear: f64 = (atoms.iter())
                .map(|a| {
                    let at = [a.position.x, a.position.y, a.position.z];
                    f64::from(a.element.z()) * at[c]
                })
                .sum();
            let electrons: f64 = (r[c * n * n..(c + 1) * n * n].iter())
                .zip(d)
                .map(|(x, y)| x * y)
                .sum();
            nuclear - electrons
        })
        .collect()
}

/// Every case's checks (the module's list).
fn check(plan: &Plan<Run>) {
    let s = &plan.bus().shared;
    let r = &s.reference;
    let n = s.dims.n_ao;
    let mut moments = vec![0.0; 3 * n * n];
    moment_into(&s.basis, [0.0; 3], 1, &mut moments);
    let named: Vec<&str> = TERMS.iter().copied().chain(["total"]).collect();
    for (case, got) in r.cases.iter().zip(&plan.output(Probe).got) {
        let name = &case.name;
        for (root, (e, want)) in got.energies.iter().zip(&case.energies).enumerate() {
            let missed = (e - want).abs();
            println!("{name} root {root}: E {e:.12}, off the reference {missed:.2e}");
            assert!(missed <= ENERGY_BAR, "{name} root {root}'s energy");
        }
        for (at, residual) in got.residuals.iter().enumerate() {
            println!("{name} solve {at}: true residual {residual:.2e}");
            assert!(*residual <= TOLERANCE, "{name} solve {at}'s residual");
        }
        for (root, (got, want)) in got.roots.iter().zip(&case.want).enumerate() {
            if let Want::Dipole { dipole: want, bar } = want {
                let mine = dipole(s, &moments, &got.d);
                for (c, ((g, w), b)) in mine.iter().zip(want).zip(bar).enumerate() {
                    let missed = (g - w).abs();
                    println!(
                        "{name} root {root}: relaxed μ_{c} {g:.10} e bohr, off {missed:.2e} (bar {b:.2e})"
                    );
                    assert!(missed <= *b, "{name} root {root}: μ_{c}");
                }
            }
        }
        let roots: Vec<Vec<Vec<f64>>> = got.roots.iter().map(|e| terms(s, e)).collect();
        for (root, (mine, want)) in roots.iter().zip(&case.want).enumerate() {
            let (pairs, bar) = match want {
                Want::Dipole { .. } => continue,
                Want::Total(total) => (vec![("total", &mine[5][..], &total[..])], STRETCHED_BAR),
                Want::Terms(terms) => (
                    (named.iter().zip(mine).zip(terms))
                        .map(|((t, g), w)| (*t, &g[..], &w[..]))
                        .collect(),
                    PYSCF_BAR,
                ),
            };
            for (term, g, w) in pairs {
                let missed = off(g, w);
                println!(
                    "{name} root {root}: {term:17} off {missed:.2e} (max |g| {:.2e})",
                    largest(w)
                );
                assert!(missed <= bar, "{name} root {root}: {term}");
            }
        }
        for mix in &got.mixes {
            let mine = terms(s, mix);
            let wants: Vec<Vec<f64>> = (0..mine.len())
                .map(|k| {
                    (0..mine[k].len())
                        .map(|i| (mix.mix.iter().zip(&roots)).map(|(v, t)| v * t[k][i]).sum())
                        .collect()
                })
                .collect();
            // The largest element compared, over every term of the mix: a
            // term zero on both sides (the nuclear one at ω = 0) is held to
            // the others' scale, not to its own rounding.
            let scale = (mine.iter().chain(&wants)).fold(0.0_f64, |l, t| l.max(largest(t)));
            for (k, (term, want)) in named.iter().zip(&wants).enumerate() {
                let missed = off(&mine[k], want);
                println!(
                    "{name} mix {:?} (ω {}): {term:17} off {missed:.2e} (largest {scale:.2e})",
                    mix.mix, mix.omega
                );
                assert!(
                    missed <= MIX_BAR * scale,
                    "{name} mix {:?}: {term}",
                    mix.mix
                );
            }
        }
    }
}

/// The stretched water's roots at (0.5, 0.3, 0.2), (0.7, 0.3) and equal
/// weights against the fixture, and two mixes against the roots'.
///
/// Slow (#4103): `formaldehyde_sa2_roots_match_pyscfs_sacasscf` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn stretched_water_roots_and_mixes_match_the_fixture() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&run(stretched()));
}

/// The stretched water's relaxed dipole, state-specific, (0.5, 0.3, 0.2)
/// and (0.4, 0.4, 0.2), every root against finite-field energies.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn stretched_water_relaxed_dipole_matches_finite_field_energies() {
    check(&run(relaxed()));
}

/// H₂CO SA-2, this tree's CASSCF, both roots against PySCF's
/// `df.grad.sacasscf`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_sa2_roots_match_pyscfs_sacasscf() {
    check(&run(formaldehyde()));
}
