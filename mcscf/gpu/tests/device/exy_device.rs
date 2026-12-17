//! `fb_mcscf::exy::Tenants::build` (tier 4) on `casscf_hessian.json`'s
//! stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals
//! (`tools/emit/casscf_stretched_reference.py --part hessian`), at each
//! case's committed orbitals and roots (loaded, not solved), state-specific
//! and every root of the four state averages. One step forms each root's
//! one-hot RDMs and F^\[x\] by `fb_mcscf::derivative`; a second, in one body,
//! runs `fb_mcscf::hessian_explicit` and `exy` root after root in tenants
//! carved once, as a state average's step calls them.
//!
//! - **The connection terms against the fixture**: `connection_second`
//!   (the ⅜ part, plus the host's `−Σ W S^xy` at the returned W),
//!   `connection_fock` and `connection_twice`, each within 1e-8
//!   hartree/bohr² (`docs/casscf_hessian.md`, "The bars":
//!   `df_casscf_exy`'s bar; no CASSCF solve is in them, the fit's solves at
//!   the JKFIT set's conditioning).
//! - **E_xy whole**: with the host's one-electron term at the returned
//!   D^AO, V_nn's, and the explicit two-electron part (`hessian_explicit`'s
//!   pieces and the host's metric term), `exy` and its `one_electron` and
//!   `two_electron` within the same 1e-8.
//! - **Dropping the ⅜ terms misses** (`cpp-final`'s
//!   `DroppingTheThreeEighthsTermsMisses`): on `h2o_631g`, the term
//!   formed on the host from the fixture's F and S^x is the device's ⅜ part
//!   within 1e-8, and E_xy without it misses the fixture by more than 1e-2:
//!   the term is of E_xy's own size, 0.92 here, so the control loses by
//!   construction.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy, nuclear_repulsion_hessian};
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    Span,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::{metric_derivative_into, metric_hessian};
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use fb_mcscf::derivative::{self, Point, Stacks};
use fb_mcscf::exy::{self, Connection};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_explicit::{self, Pieces};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;

use crate::common;
use common::pyscf_rows;

/// Every piece and E_xy against the fixture, hartree/bohr² absolute.
const BAR: f64 = 1e-8;
/// How far E_xy without the ⅜ terms must miss, hartree/bohr².
const CONTROL_MISS: f64 = 1e-2;
const CASES: [&str; 5] = [
    "h2o_631g",
    "h2o_631g_sa2",
    "h2o_631g_sa2_unequal",
    "h2o_631g_sa3",
    "h2o_631g_sa3_unequal",
];
/// The ring of the manager's passes.
const RING: usize = 2;
/// The fixture's arrays a root, in [`Want`]'s order.
const KEYS: [&str; 8] = [
    "one_electron",
    "nuclear_repulsion",
    "two_electron",
    "connection_second",
    "connection_fock",
    "connection_twice",
    "exy",
    "fock",
];

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

struct Case {
    name: String,
    weights: Vec<f64>,
    c: Vec<f64>,
    ci: Vec<f64>,
    /// Per root, [`KEYS`]' arrays.
    roots: Vec<[Vec<f64>; 8]>,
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
    let atoms = (first["atoms"].as_array().expect("atoms").iter())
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
            let array = |arrays: &serde_json::Value, key: &str| {
                read(
                    arrays[key]
                        .as_str()
                        .unwrap_or_else(|| panic!("{name}'s {key}")),
                )
            };
            let arrays = &case["arrays"];
            Case {
                name: (*name).to_owned(),
                weights: floats(&case["weights"]),
                c: array(arrays, "c"),
                ci: array(arrays, "ci"),
                roots: (case["roots"].as_array().expect("roots").iter())
                    .map(|root| KEYS.map(|key| array(&root["arrays"], key)))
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
    /// Every (case, root), in the fixture's order.
    jobs: Vec<(usize, usize)>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    first: Slot<First>,
    second: Slot<Second>,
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
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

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

/// Every step's `load` and `write`: the bus neither loads nor writes.
macro_rules! no_files {
    () => {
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
    };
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
            metric: budget.device(0, q * q),
            m1: budget.device(0, 3 * q * q),
            staging: Some(budget.pinned(0, 3 * q * q)),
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
        staging = upload(held, &s.metric, &mut out.metric, staging)?;
        let mut m1 = vec![0.0; 3 * s.dims.n_aux * s.dims.n_aux];
        metric_derivative_into(&s.aux, &mut m1);
        staging = upload(held, &m1, &mut out.m1, staging)?;
        out.staging = Some(staging);
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            std::slice::from_ref(&out.metric),
            held,
            streams,
            scratch,
        )
    }

    no_files!();
}

fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

/// The first derivatives of S and of `T + V` over every atom.
fn one_electron(s: &Shared) -> (Vec<f64>, Vec<f64>) {
    let n = s.dims.n_ao;
    let atoms = 0..s.reference.molecule.natoms() as usize;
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

/// Each job's one-hot RDMs and F^[x], on the host.
struct First {
    /// Per job, γ, Γ and F^[x] (`n_mo²` a coordinate).
    jobs: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>,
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
    layouts: Vec<Option<derivative::Spans>>,
    tables: Option<common::Tables>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
}

#[derive(Clone, Copy)]
struct FirstS;

impl Step<Run> for FirstS {
    const NAME: &'static str = "first";
    type Output = First;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<First> {
        &bus.first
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

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<First> {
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
                Some(derivative::Spans::new(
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
        Ok(First {
            jobs: Vec::new(),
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
            layouts,
            tables: Some(tables),
            staging: Some(
                budget.pinned(
                    0,
                    [n * m, n * n, a.pow(4), dim * most]
                        .into_iter()
                        .max()
                        .unwrap_or(0),
                ),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, case by case")]
    fn compute(
        out: &mut First,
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
        let eri = view.read(EriS);
        let manager = &eri.manager;
        let (sx, hx) = one_electron(s);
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
            for root in 0..nroots {
                let weights: Vec<f64> = (0..nroots)
                    .map(|j| f64::from(u8::from(root == j)))
                    .collect();
                rdm::rdm12(
                    held.gpu(0),
                    (&tables.sets.0, &tables.sets.1),
                    CiLayout::Full,
                    &weights,
                    &part(&out.roots, 0, dim * nroots),
                    &mut part_mut(&mut out.gamma, 0, a * a),
                    &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
                    &mut out.rdm_scratch,
                )?;
                let gpu = held.gpu(0);
                staging = gpu.stream().download(staging, &out.gamma)?.sync()?;
                let gamma = staging[..a * a].to_vec();
                staging = gpu.stream().download(staging, &out.gamma2)?.sync()?;
                let gamma2 = staging[..a.pow(4)].to_vec();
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
                    weights: &weights,
                };
                let n_theta = rotating_pairs(&weights).filter(|&p| p).count();
                let per = [m * m, count, dim * nroots, n_theta, nroots * nroots];
                let mut whole: [Vec<f64>; 5] = per.map(|p| vec![f64::NAN; 3 * n_atom * p]);
                {
                    let [fock_x, orb, ci, theta, ham] = &mut whole;
                    let mut stacks = Stacks {
                        fock: fock_x,
                        rhs_orbital: orb,
                        rhs_ci: ci,
                        rhs_theta: theta,
                        hamiltonian: ham,
                    };
                    tenants.run(
                        manager,
                        (&s.dims, (&s.basis, &s.aux)),
                        held,
                        (&mut tables.response, (&tables.sets.0, &tables.sets.1)),
                        0..n_atom,
                        (&sx, &hx),
                        part(&eri.m1, 0, 3 * q * q),
                        &point,
                        &mut stacks,
                    )?;
                }
                let [fock_x, ..] = whole;
                out.jobs.push((gamma, gamma2, fock_x));
            }
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// What one job gave: the explicit pieces summed with the host's metric
/// term, and the connection's.
#[derive(Default)]
struct Got {
    two_electron: Vec<f64>,
    second: Vec<f64>,
    fock: Vec<f64>,
    twice: Vec<f64>,
    density: Vec<f64>,
    weight: Vec<f64>,
}

/// Every job's explicit part and connection terms, one body.
struct Second {
    got: Vec<Got>,
    spans: Option<(hessian_explicit::Spans, exy::Spans)>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
}

#[derive(Clone, Copy)]
struct SecondS;

impl Step<Run> for SecondS {
    const NAME: &'static str = "second";
    type Output = Second;
    type Reads = (EriS, FirstS);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Second> {
        &bus.second
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let r = &s.reference;
        let explicit = hessian_explicit::least(&s.dims, &s.aux, (r.n_core, r.n_act), 1);
        let connection = exy::least(&s.dims, r.n_mo);
        on.bytes(
            EriS,
            explicit.0.max(connection.0),
            explicit.1.max(connection.1),
        );
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Second> {
        let r = &s.reference;
        let (n, m) = (s.dims.n_ao, r.n_mo);
        let orbitals = (m, r.n_core, r.n_act);
        hessian_explicit::fits(&s.dims, &s.aux, (r.n_core, r.n_act), 1, None)?;
        exy::fits(&s.dims, m, None)?;
        let n_atom = r.molecule.natoms() as usize;
        let explicit = hessian_explicit::Spans::new(&s.dims, n_atom, orbitals, 1);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(explicit.gpu0().0);
        let _: Span<u8> = pinned.span(explicit.gpu0().1);
        let connection = exy::Spans::new((&mut device, &mut pinned), &s.dims, n_atom, orbitals, 1);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(Second {
            got: Vec::new(),
            spans: Some((explicit, connection)),
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            staging: Some(budget.pinned(0, n * m.max(n))),
        })
    }

    fn compute(
        out: &mut Second,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = &s.reference;
        let (n, q, m) = (s.dims.n_ao, s.dims.n_aux, r.n_mo);
        let (nc, a) = (r.n_core, r.n_act);
        let o = nc + a;
        let n3 = 3 * r.molecule.natoms() as usize;
        let eri = view.read(EriS);
        let first = view.read(FirstS);
        let (sx, _) = one_electron(s);
        let (explicit, connection) = out.spans.take().expect("laid out once");
        // Carved once: every job below runs in the same tenants.
        let (mut explicit, mut connection) = (explicit.carve(lease), connection.carve(lease));
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        let (mut store, mut partner) = (vec![0.0; q * o * o], vec![0.0; q * o * o]);
        for (&(case, _), (gamma, gamma2, fock_x)) in s.jobs.iter().zip(&first.jobs) {
            staging = upload(held, &r.cases[case].c, &mut out.c, staging)?;
            let mut pieces = vec![vec![f64::NAN; n3 * n3]; 4];
            let mut w = vec![f64::NAN; q * q];
            {
                let [three_center, cross_coulomb, cross_exchange, cross_active] = &mut pieces[..]
                else {
                    unreachable!("four pieces")
                };
                explicit.build(
                    &eri.manager,
                    (&s.dims, (&s.basis, &s.aux)),
                    held,
                    (part(&out.c, 0, n * m), m),
                    (nc, a),
                    (gamma, gamma2, 1.0),
                    (part(&eri.metric, 0, q * q), part(&eri.m1, 0, 3 * q * q)),
                    (&mut store, &mut partner),
                    Pieces {
                        three_center,
                        cross_coulomb,
                        cross_exchange,
                        cross_active,
                        w: &mut w,
                    },
                )?;
            }
            let metric = metric_hessian(&s.aux, &w);
            let two_electron = (0..n3 * n3)
                .map(|at| pieces.iter().map(|p| p[at]).sum::<f64>() + metric[at])
                .collect();
            let mut got = Got {
                two_electron,
                second: vec![f64::NAN; n3 * n3],
                fock: vec![f64::NAN; n3 * n3],
                twice: vec![f64::NAN; n3 * n3],
                density: vec![f64::NAN; n * n],
                weight: vec![f64::NAN; n * n],
            };
            connection.build(
                &eri.manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.c, 0, n * m), m),
                (nc, a),
                (gamma, gamma2, 1.0),
                part(&out.h, 0, n * n),
                (&sx, fock_x),
                Connection {
                    second: &mut got.second,
                    fock: &mut got.fock,
                    twice: &mut got.twice,
                    density: &mut got.density,
                    weight: &mut got.weight,
                },
            )?;
            out.got.push(got);
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// The plan on gpu0, budgeted and run.
fn run() -> Plan<Run> {
    let mut reference = reference();
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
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
    let jobs = (reference.cases.iter().enumerate())
        .flat_map(|(i, case)| (0..case.weights.len()).map(move |root| (i, root)))
        .collect();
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
            jobs,
        },
        eri: Slot::new(),
        first: Slot::new(),
        second: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(FirstS).add(SecondS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

fn gap(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "lengths");
    got.iter()
        .zip(want)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// `got` against `want` within [`BAR`], hartree/bohr².
fn check(what: &str, got: &[f64], want: &[f64]) {
    let gap = gap(got, want);
    println!(
        "{what}: {gap:.2e} of max {:.4e} (bar {BAR:.0e})",
        largest(want)
    );
    assert!(gap <= BAR, "{what} is off by {gap:e}");
}

/// `2 Σ F ⅜ (S^x S^y + S^y S^x)` on the host from the fixture's F and
/// `S^x = Cᵀ ∂S/∂x C`, at `x · 3 n_atom + y`: the ⅜ part of τ^xy that the
/// control drops.
fn three_eighths(s: &Shared, c: &[f64], fock: &[f64]) -> Vec<f64> {
    let (n, m) = (s.dims.n_ao, s.reference.n_mo);
    let (sx, _) = one_electron(s);
    let n3 = sx.len() / (n * n);
    let s_mo: Vec<Vec<f64>> = (sx.chunks(n * n))
        .map(|ao| {
            let mut half = vec![0.0; n * m];
            for q in 0..m {
                for mu in 0..n {
                    half[mu + n * q] = (0..n).map(|k| ao[mu + n * k] * c[k + n * q]).sum();
                }
            }
            let mut mo = vec![0.0; m * m];
            for q in 0..m {
                for p in 0..m {
                    mo[p + m * q] = (0..n).map(|mu| c[mu + n * p] * half[mu + n * q]).sum();
                }
            }
            mo
        })
        .collect();
    let mut term = vec![0.0; n3 * n3];
    for x in 0..n3 {
        for y in 0..n3 {
            let mut sum = 0.0;
            for q in 0..m {
                for p in 0..m {
                    let product: f64 = (0..m)
                        .map(|k| {
                            s_mo[x][p + m * k] * s_mo[y][k + m * q]
                                + s_mo[y][p + m * k] * s_mo[x][k + m * q]
                        })
                        .sum();
                    sum += fock[p + m * q] * product;
                }
            }
            term[x * n3 + y] = 2.0 * 0.375 * sum;
        }
    }
    term
}

/// Every check, over one run.
///
/// Slow (#4103): `casscf_hessian_roots_device.rs`' `a_state_averages_root_matches_the_fixture` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_connection_terms_are_the_fixtures() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = run();
    let s = &plan.bus().shared;
    let r = &s.reference;
    let n3 = 3 * r.molecule.natoms() as usize;
    let charges = point_charges(&r.molecule);
    let nuclear = nuclear_repulsion_hessian(&r.molecule);
    let second = plan.output(SecondS);
    let mut control = None;
    for (&(case, root), got) in s.jobs.iter().zip(&second.got) {
        let name = format!("{} root {root}", r.cases[case].name);
        // The fixture's (x, y) at x + n3 y; ours at x n3 + y.
        let want: Vec<Vec<f64>> = (r.cases[case].roots[root][..7].iter())
            .map(|a| (0..n3 * n3).map(|at| a[at / n3 + n3 * (at % n3)]).collect())
            .collect();
        let one = kinetic_hessian(&s.basis, &got.density);
        let one: Vec<f64> = (one.iter())
            .zip(potential_en_hessian(&s.basis, &charges, &got.density))
            .map(|(t, v)| t + v)
            .collect();
        let overlap = overlap_hessian(&s.basis, &got.weight);
        let connection_second: Vec<f64> = (got.second.iter())
            .zip(&overlap)
            .map(|(a, b)| a - b)
            .collect();
        let pieces = [
            &one,
            &nuclear,
            &got.two_electron,
            &connection_second,
            &got.fock,
            &got.twice,
        ];
        let exy: Vec<f64> = (0..n3 * n3)
            .map(|at| pieces.iter().map(|p| p[at]).sum())
            .collect();
        for ((key, mine), want) in KEYS.iter().zip(pieces.iter().chain([&&exy])).zip(&want) {
            check(&format!("{name} {key}"), mine, want);
        }
        if case == 0 {
            control = Some((exy, want[6].clone(), got.second.clone()));
        }
    }
    // Dropping the ⅜ terms, on the state-specific case.
    let (exy, want, device) = control.expect("the state-specific case");
    let case = &r.cases[0];
    let term = three_eighths(s, &case.c, &case.roots[0][7]);
    check(
        "h2o_631g root 0 the ⅜ term, host against device",
        &device,
        &term,
    );
    let without: Vec<f64> = exy.iter().zip(&term).map(|(e, t)| e - t).collect();
    let miss = gap(&without, &want);
    println!(
        "h2o_631g root 0 E_xy without the ⅜ terms: off by {miss:.3e} of max {:.3e} (must miss by \
         more than {CONTROL_MISS:.0e})",
        largest(&want)
    );
    assert!(
        miss > CONTROL_MISS,
        "E_xy without the ⅜ terms misses by only {miss:e}"
    );
}
