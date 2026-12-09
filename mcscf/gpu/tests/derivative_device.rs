//! `fb_mcscf::derivative::Tenants::run` (tier 4) on `casscf_hessian.json`'s
//! stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals,
//! state-specific and at the four state averages
//! (`tools/emit/casscf_stretched_reference.py --part hessian`). A step
//! builds the manager's B; a probe, at each case's committed orbitals and
//! roots (loaded, not solved: the MO and CI bases are the fixture's own,
//! so every MO- and CI-basis array is compared in its gauge with no sign
//! to fix), forms the active-space integrals, and at each set of weights
//! (the case's, and one-hot on each root) the RDMs, the Fock and the
//! derivatives over every atom.
//!
//! - **F^[x] and the right-hand sides** against the fixture, each within
//!   1e-9 of the array's largest element (`docs/casscf_hessian.md`, "The
//!   bars": no solve of this tree's is in them, the fit's at the JKFIT
//!   set's conditioning): `fock_x` at each root's one-hot weights, and
//!   `rhs_orb`, `rhs_ci` and `rhs_theta` at the case's weights; each
//!   root's own `root_rhs_orb` and `root_rhs_ci` at its one-hot weights
//!   beside them.
//! - **The fixed-weight gradient**: `Σ_r w_r H̃^x_rr + V_nn^x` against
//!   `Σ_r w_r` of the fixture's per-root gradients (the relaxed gradients'
//!   weighted sum is E_SA's, z summing to zero at a stationary average),
//!   within 1e-9 hartree/bohr. H̃^x is the Hamiltonian at I^x, whose
//!   one-index transform by τ^x = −½ S^x is the connection's −Σ F S^x.
//! - **Two runs are one**: at `h2o_631g_sa3_unequal`'s weights, the runs
//!   {0} and {1, 2} against one run of every atom, every stack within
//!   1e-12 of its largest element: the same sums, but for the passes'
//!   order.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy, nuclear_repulsion_gradient};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{self, Point, Spans, Stacks};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;

mod common;
use common::pyscf_rows;

/// F^[x] and the right-hand sides against the fixture, relative to each
/// array's largest element.
const FIXTURE_BAR: f64 = 1e-9;
/// The fixed-weight gradient, hartree/bohr.
const GRADIENT_BAR: f64 = 1e-9;
/// Two runs against one, relative to each stack's largest element.
const RUNS_BAR: f64 = 1e-12;
/// The cases, and the one whose runs are split.
const CASES: [&str; 5] = [
    "h2o_631g",
    "h2o_631g_sa2",
    "h2o_631g_sa2_unequal",
    "h2o_631g_sa3",
    "h2o_631g_sa3_unequal",
];
const SPLIT: &str = "h2o_631g_sa3_unequal";
/// The ring of the manager's passes.
const RING: usize = 2;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

/// One case of the fixture.
struct Case {
    name: String,
    weights: Vec<f64>,
    c: Vec<f64>,
    ci: Vec<f64>,
    /// `rhs_orb`, `rhs_ci` and, at unequal weights, `rhs_theta`.
    rhs: [Option<Vec<f64>>; 3],
    /// Per root: `fock_x`, `root_rhs_orb`, `root_rhs_ci` (the last two at
    /// a state average) and its gradient.
    roots: Vec<[Option<Vec<f64>>; 4]>,
}

struct Reference {
    molecule: Molecule,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    n_alpha: usize,
    n_beta: usize,
    cases: Vec<Case>,
}

fn reference() -> Reference {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let all = doc["cases"].as_array().expect("cases");
    let first = &all[0];
    let atoms = first["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|a| {
            let at: Vec<f64> = (a["coord"].as_array().expect("a coordinate").iter())
                .map(|v| v.as_f64().expect("a number"))
                .collect();
            Atom {
                position: Double3 {
                    x: at[0],
                    y: at[1],
                    z: at[2],
                },
                element: Element::from_symbol(a["symbol"].as_str().expect("a symbol")),
            }
        })
        .collect();
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let floats = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().expect("numbers").iter())
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    };
    let electrons = floats(&first["nelecas"]);
    let cases = CASES
        .iter()
        .map(|name| {
            let case = all.iter().find(|c| c["name"] == *name).expect("the case");
            assert_eq!(case["basis"], "6-31g");
            assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
            let array = |arrays: &serde_json::Value, key: &str| arrays[key].as_str().map(read);
            let arrays = &case["arrays"];
            Case {
                name: (*name).to_owned(),
                weights: floats(&case["weights"]),
                c: array(arrays, "c").expect("c"),
                ci: array(arrays, "ci").expect("ci"),
                rhs: ["rhs_orb", "rhs_ci", "rhs_theta"].map(|key| array(arrays, key)),
                roots: (case["roots"].as_array().expect("roots").iter())
                    .map(|root| {
                        let arrays = &root["arrays"];
                        [
                            array(arrays, "fock_x"),
                            array(arrays, "root_rhs_orb"),
                            array(arrays, "root_rhs_ci"),
                            Some(floats(&root["gradient"])),
                        ]
                    })
                    .collect(),
            }
        })
        .collect();
    Reference {
        molecule: Molecule::new(atoms, 0, 1),
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        n_alpha: electrons[0] as usize,
        n_beta: electrons[1] as usize,
        cases,
    }
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    e_nuc: f64,
    reference: Reference,
    alpha: StringSet,
    beta: StringSet,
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

struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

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

/// What one call over every atom gave, whole stacks.
#[derive(Clone, Default)]
struct Got {
    fock: Vec<f64>,
    rhs_orbital: Vec<f64>,
    rhs_ci: Vec<f64>,
    rhs_theta: Vec<f64>,
    hamiltonian: Vec<f64>,
}

/// Per case: at its weights, at each root's one-hot weights, and at its
/// weights over two runs (the split case alone).
#[derive(Default)]
struct CaseGot {
    average: Got,
    one_hot: Vec<Got>,
    split: Option<Got>,
}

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
    fock_scratch: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    layouts: Vec<Option<Spans>>,
    tables: Option<common::Tables>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    got: Vec<CaseGot>,
}

fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

#[derive(Clone, Copy)]
struct Probe;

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

/// The first derivatives of S and of `T + V` over the atoms `atoms`.
fn one_electron(s: &Shared, atoms: Range<usize>) -> (Vec<f64>, Vec<f64>) {
    let n = s.dims.n_ao;
    let len = 3 * atoms.len() * n * n;
    let (mut sx, mut tx, mut vx) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    overlap_derivative_into(&s.basis, atoms.clone(), &mut sx);
    kinetic_derivative_into(&s.basis, atoms.clone(), &mut tx);
    let charges = point_charges(&s.reference.molecule);
    potential_en_derivative_into(&s.basis, &charges, atoms, &mut vx);
    for (t, v) in tx.iter_mut().zip(&vx) {
        *t += v;
    }
    (sx, tx)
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
        let calls = derivative::least(&s.dims, &s.aux, (r.n_mo, r.n_core, r.n_act));
        on.bytes(EriS, integrals.0.max(calls.0), integrals.1.max(calls.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let r = &s.reference;
        let (m, a) = (r.n_mo, r.n_act);
        derivative::fits(&s.dims, &s.aux, (m, r.n_core, a), None)?;
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = ci_dim(s);
        let most = r.cases.iter().map(|c| c.weights.len()).max().unwrap_or(1);
        let atoms = r.molecule.natoms() as usize;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let layouts = (r.cases.iter())
            .map(|case| {
                Some(Spans::new(
                    (&mut device, &mut pinned),
                    &s.dims,
                    &sizing,
                    (m, r.n_core, a),
                    (case.weights.len(), atoms),
                ))
            })
            .collect();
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
            fock_scratch: budget.device(0, fock::scratch_len(n, m, a)),
            roots: budget.device(0, dim * most),
            rdm_scratch: budget.device(0, rdm::scratch_len(a, dim)),
            m1: budget.device(0, 3 * q * q),
            layouts,
            tables: Some(tables),
            staging: Some(
                budget.pinned(
                    0,
                    [n * m, n * n, 3 * q * q, dim * most]
                        .into_iter()
                        .max()
                        .unwrap_or(0),
                ),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
            got: Vec::new(),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, case by case")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut tables =
            (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let r = &s.reference;
        let (n, m, a, q) = (s.dims.n_ao, r.n_mo, r.n_act, s.dims.n_aux);
        let count = Pairs::new(m, r.n_core, a)?.count();
        let dim = ci_dim(s);
        let n_atom = r.molecule.natoms() as usize;
        let manager = &view.read(EriS).manager;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [
            (&mut tables.sets.0, &s.alpha),
            (&mut tables.sets.1, &s.beta),
        ] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        staging = upload(held, &m1, &mut out.m1, staging)?;
        for (index, case) in r.cases.iter().enumerate() {
            let nroots = case.weights.len();
            let mut tenants = (out.layouts[index].take().expect("the layout is home")).carve(lease);
            staging = upload(held, &case.c, &mut out.c, staging)?;
            staging = upload(held, &case.ci, &mut out.roots, staging)?;
            let mut into = ActiveSpaceInto {
                h_eff: part_mut(&mut out.h_eff, 0, a * a),
                eri: part_mut(&mut out.eri, 0, a.pow(4)),
                ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
                papa: part_mut(&mut out.papa, 0, m * m * a * a),
            };
            let e_core = manager.active_space(
                &s.dims,
                &s.basis,
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (r.n_core, a),
                s.e_nuc,
                (&mut tables.work, &mut out.slab),
                &mut into,
            )?;
            // The case's weights, then each root's one-hot ones.
            let mut sets: Vec<Vec<f64>> = vec![case.weights.clone()];
            if nroots > 1 {
                sets.extend(
                    (0..nroots).map(|i| (0..nroots).map(|j| f64::from(u8::from(i == j))).collect()),
                );
            }
            let mut got = CaseGot::default();
            for (set, weights) in sets.iter().enumerate() {
                rdm::rdm12(
                    held.gpu(0),
                    (&tables.sets.0, &tables.sets.1),
                    CiLayout::Full,
                    weights,
                    &part(&out.roots, 0, dim * nroots),
                    &mut part_mut(&mut out.gamma, 0, a * a),
                    &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
                    &mut out.rdm_scratch,
                )?;
                let [inactive, active, generalized, gradient] = &mut out.matrices;
                let mut matrices = Matrices {
                    inactive: part_mut(inactive, 0, m * m),
                    active: part_mut(active, 0, m * m),
                    generalized: part_mut(generalized, 0, m * m),
                    gradient: part_mut(gradient, 0, count),
                };
                let (_, back) = fock::build(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                    (r.n_core, a),
                    (e_core, &into),
                    (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                    (&mut out.fock_scratch, staging),
                    &mut matrices,
                )?;
                staging = back;
                let point = Point {
                    c: part(&out.c, 0, n * m),
                    h: part(&out.h, 0, n * n),
                    fock: &matrices,
                    integrals: (
                        part(&into.ppaa, 0, m * m * a * a),
                        part(&into.papa, 0, m * m * a * a),
                    ),
                    rdms: (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                    roots: part(&out.roots, 0, dim * nroots),
                    weights,
                };
                let n_theta = rotating_pairs(weights).filter(|&p| p).count();
                let splits: Vec<Vec<Range<usize>>> = if set == 0 && case.name == SPLIT {
                    vec![vec![0..n_atom], vec![0..1, 1..n_atom]]
                } else {
                    vec![vec![0..n_atom]]
                };
                for (split, runs) in splits.iter().enumerate() {
                    let per = [m * m, count, dim * nroots, n_theta, nroots * nroots];
                    let mut whole: [Vec<f64>; 5] = per.map(|p| vec![f64::NAN; 3 * n_atom * p]);
                    for atoms in runs {
                        let (sx, hx) = one_electron(s, atoms.clone());
                        let at = |p: usize| 3 * atoms.start * p..3 * atoms.end * p;
                        let [fock_x, orb, ci, theta, ham] = &mut whole;
                        let mut stacks = Stacks {
                            fock: &mut fock_x[at(per[0])],
                            rhs_orbital: &mut orb[at(per[1])],
                            rhs_ci: &mut ci[at(per[2])],
                            rhs_theta: &mut theta[at(per[3])],
                            hamiltonian: &mut ham[at(per[4])],
                        };
                        tenants.run(
                            manager,
                            (&s.dims, (&s.basis, &s.aux)),
                            held,
                            (&mut tables.response, (&tables.sets.0, &tables.sets.1)),
                            atoms.clone(),
                            (&sx, &hx),
                            part(&out.m1, 0, 3 * q * q),
                            &point,
                            &mut stacks,
                        )?;
                    }
                    let [fock, rhs_orbital, rhs_ci, rhs_theta, hamiltonian] = whole;
                    let g = Got {
                        fock,
                        rhs_orbital,
                        rhs_ci,
                        rhs_theta,
                        hamiltonian,
                    };
                    match (set, split) {
                        (0, 0) => got.average = g,
                        (0, _) => got.split = Some(g),
                        _ => got.one_hot.push(g),
                    }
                }
            }
            if nroots == 1 {
                got.one_hot.push(got.average.clone());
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

/// The plan on gpu0, budgeted and run.
fn run() -> Plan<Run> {
    let reference = reference();
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let mut reference = reference;
    let order = pyscf_rows(&basis);
    for case in &mut reference.cases {
        let rows = order.len();
        let c = case.c.clone();
        for (to, &from) in order.iter().enumerate() {
            for i in 0..c.len() / rows {
                case.c[to + rows * i] = c[from + rows * i];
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
    let charges = point_charges(&reference.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&reference.molecule);
    let alpha = StringSet::new(reference.n_act, reference.n_alpha).unwrap();
    let beta = StringSet::new(reference.n_act, reference.n_beta).unwrap();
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

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// `got` against `want` within `bar` of `want`'s largest element.
fn check(what: &str, got: &[f64], want: &[f64], bar: f64) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let scale = largest(want);
    let gap = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
    println!("{what}: {gap:.2e} of max {scale:.4e} (bar {bar:.0e} relative)");
    assert!(gap <= bar * scale, "{what} is off by {gap:e}");
}

/// `S² x` over the full layout's determinants, `I_α n_β + I_β`:
/// `S_z (S_z + 1) + N_β − Σ_pq E^β_qp E^α_pq`, at `S_z = 0`.
fn spin_square(alpha: &StringSet, beta: &StringSet, x: &[f64]) -> Vec<f64> {
    let nb = beta.count();
    let mut y: Vec<f64> = x.iter().map(|v| beta.n_electrons() as f64 * v).collect();
    for ia in 0..alpha.count() {
        for ra in alpha.replacements(ia) {
            for ib in 0..nb {
                let value = x[ia * nb + ib];
                for rb in beta.replacements(ib) {
                    if rb.p == ra.q && rb.q == ra.p {
                        let to = ra.target as usize * nb + rb.target as usize;
                        y[to] -= f64::from(ra.sign) * f64::from(rb.sign) * value;
                    }
                }
            }
        }
    }
    y
}

/// The singlet part of every `dim` column of `x`: `(S² − 2)(S² − 6) / 12`,
/// the projector onto S = 0 where S is 0, 1 or 2 (four electrons, S_z =
/// 0). The fixture's roots carry a quintet part of under 1e-6 that its CI
/// covectors, taken over the singlet space, leave out.
fn singlet(alpha: &StringSet, beta: &StringSet, x: &[f64]) -> Vec<f64> {
    let dim = alpha.count() * beta.count();
    x.chunks(dim)
        .flat_map(|col| {
            let s1 = spin_square(alpha, beta, col);
            let t: Vec<f64> = s1.iter().zip(col).map(|(s, c)| s - 2.0 * c).collect();
            let s2 = spin_square(alpha, beta, &t);
            s2.iter()
                .zip(&t)
                .map(|(s, t)| (s - 6.0 * t) / 12.0)
                .collect::<Vec<f64>>()
        })
        .collect()
}

/// Every check, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_derivatives_are_the_fixtures() {
    let plan = run();
    let s = &plan.bus().shared;
    let r = &s.reference;
    let (m, nc, a) = (r.n_mo, r.n_core, r.n_act);
    let pairs = Pairs::new(m, nc, a).unwrap();
    let count = pairs.count();
    let n = 3 * r.molecule.natoms() as usize;
    let v_nn = nuclear_repulsion_gradient(&r.molecule);
    // The fixture's orbital covector, (p, q, x) at p + m (q + m x), packed.
    let packed = |full: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n * count];
        for x in 0..n {
            for q in 0..m {
                for p in q + 1..m {
                    if let Some(at) = pairs.position(p, q) {
                        out[x * count + at] = full[p + m * (q + m * x)];
                    }
                }
            }
        }
        out
    };
    for (case, got) in r.cases.iter().zip(&plan.output(Probe).got) {
        let name = &case.name;
        let nr = case.weights.len();
        let avg = &got.average;
        let [orb, ci, theta] = &case.rhs;
        check(
            &format!("{name} rhs_orb"),
            &avg.rhs_orbital,
            &packed(orb.as_ref().expect("rhs_orb")),
            FIXTURE_BAR,
        );
        let spin = |x: &[f64]| singlet(&s.alpha, &s.beta, x);
        check(
            &format!("{name} rhs_ci, singlet parts"),
            &spin(&avg.rhs_ci),
            &spin(ci.as_ref().expect("rhs_ci")),
            FIXTURE_BAR,
        );
        if let Some(theta) = theta {
            // (s, r, x) at s + nr (r + nr x): 2 (w_r − w_s) H̃_rs for r < s.
            let rotating: Vec<(usize, usize)> = (0..nr)
                .flat_map(|r| (r + 1..nr).map(move |s| (r, s)))
                .zip(rotating_pairs(&case.weights))
                .filter_map(|(pair, rotates)| rotates.then_some(pair))
                .collect();
            let want: Vec<f64> = (0..n)
                .flat_map(|x| {
                    rotating
                        .iter()
                        .map(move |&(r, s)| theta[s + nr * (r + nr * x)])
                })
                .collect();
            check(
                &format!("{name} rhs_theta"),
                &avg.rhs_theta,
                &want,
                FIXTURE_BAR,
            );
        }
        // The fixed-weight gradient: Σ w_r H̃_rr + V_nn^x.
        let mut want = vec![0.0; n];
        let mut mine = v_nn.clone();
        for (root, w) in case.weights.iter().enumerate() {
            let gradient = case.roots[root][3].as_ref().expect("the gradient");
            for x in 0..n {
                want[x] += w * gradient[x];
                mine[x] += w * avg.hamiltonian[x * nr * nr + root * (nr + 1)];
            }
        }
        let gap = mine
            .iter()
            .zip(&want)
            .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
        println!("{name} gradient: {gap:.2e} hartree/bohr (bar {GRADIENT_BAR:.0e})");
        assert!(
            gap <= GRADIENT_BAR,
            "{name}: the gradient is off by {gap:e}"
        );
        // Each root's F^[x] and own right-hand sides at its one-hot weights.
        for (root, one) in got.one_hot.iter().enumerate() {
            let [fock_x, root_orb, root_ci, _] = &case.roots[root];
            // (x, p, q) at x + n (p + m q).
            let fock_x = fock_x.as_ref().expect("fock_x");
            let want: Vec<f64> = (0..n * m * m)
                .map(|at| {
                    let (x, pq) = (at / (m * m), at % (m * m));
                    fock_x[x + n * pq]
                })
                .collect();
            check(
                &format!("{name} root {root} fock_x"),
                &one.fock,
                &want,
                FIXTURE_BAR,
            );
            if let (Some(orb), Some(ci)) = (root_orb, root_ci) {
                check(
                    &format!("{name} root {root} root_rhs_orb"),
                    &one.rhs_orbital,
                    &packed(orb),
                    FIXTURE_BAR,
                );
                check(
                    &format!("{name} root {root} root_rhs_ci, singlet parts"),
                    &spin(&one.rhs_ci),
                    &spin(ci),
                    FIXTURE_BAR,
                );
            }
        }
        // Two runs against one.
        if let Some(split) = &got.split {
            for (what, two, one) in [
                ("fock", &split.fock, &avg.fock),
                ("rhs_orbital", &split.rhs_orbital, &avg.rhs_orbital),
                ("rhs_ci", &split.rhs_ci, &avg.rhs_ci),
                ("rhs_theta", &split.rhs_theta, &avg.rhs_theta),
                ("hamiltonian", &split.hamiltonian, &avg.hamiltonian),
            ] {
                check(&format!("{name} two runs' {what}"), two, one, RUNS_BAR);
            }
        }
    }
}
