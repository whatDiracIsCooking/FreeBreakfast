//! `fb_mcscf::derivative::Tenants::fock_rotated` and
//! `fb_mcscf::exy::Tenants::rotated` (tier 4) on `casscf_hessian.json`'s
//! stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, at
//! each of the four state averages' committed orbitals and roots (loaded,
//! not solved), the averaged RDMs and K = root 0's `z_orb`: L_xy's z_o
//! part's rotation, E_xy's pieces differentiated along C → C (1 + ε K) at
//! fixed MO-basis RDMs.
//!
//! One step runs, per case, `derivative`'s F^\[x\] and `exy`'s pieces at
//! C exp(ε K), C exp(−ε K) and C, then the rotated calls at C, and each
//! rotated piece is held to the central difference of the unrotated one,
//! ε = 1e-4, within 1e-7 of its largest element: the difference's
//! truncation is ε² times the piece's third derivative along K, ‖K‖ ≤ 0.17
//! here, and its rounding 1e-16 / ε of the piece's size, both far under
//! the bar. The difference is over parameters at one geometry, a fraction
//! of a second, so it is taken here and not committed.
//!
//! - **F^\[x\]**: its outer index rotates with C in the difference, so
//!   `fock_rotated`, whose outer index is held, is the difference
//!   less `F^[x] K − K F^[x]` (`Kᵀ F − F Kᵀ` with K antisymmetric).
//! - **`exy`'s pieces**: `second`, `fock` (at each C's F^\[x\], and the
//!   rotated one's at `fock_rotated`), `twice`, `density` and `weight`
//!   are basis-free contractions or AO matrices: the difference is their
//!   derivative as it stands.
//!
//! Measured on the gfx1200 (HIP): at most 7.7e-9 of the largest element
//! for `fock_rotated`, 4.6e-8 for `weight`, 7.7e-9 for the rest, 6 s.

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
use fb_mcscf::derivative::{self, Point, Stacks};
use fb_mcscf::exy::{self, Connection};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;

mod common;
use common::{pyscf_rows, rotated};

/// Each rotated piece against its difference, of its largest element.
const BAR: f64 = 1e-7;
/// The difference's step along K.
const EPSILON: f64 = 1e-4;
const CASES: [&str; 4] = [
    "h2o_631g_sa2",
    "h2o_631g_sa2_unequal",
    "h2o_631g_sa3",
    "h2o_631g_sa3_unequal",
];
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

struct Case {
    name: String,
    weights: Vec<f64>,
    /// C at exp(±ε K) and at 0, in that order, the tree's AO rows.
    c: [Vec<f64>; 3],
    ci: Vec<f64>,
    /// K, root 0's `z_orb`, `n_mo²`.
    kappa: Vec<f64>,
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    e_nuc: f64,
    molecule: Molecule,
    orbitals: (usize, usize, usize),
    alpha: StringSet,
    beta: StringSet,
    cases: Vec<Case>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<Probe>,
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
    let atoms = 0..s.molecule.natoms() as usize;
    let len = 3 * atoms.len() * n * n;
    let (mut sx, mut tx, mut vx) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    overlap_derivative_into(&s.basis, atoms.clone(), &mut sx);
    kinetic_derivative_into(&s.basis, atoms.clone(), &mut tx);
    let charges = point_charges(&s.molecule);
    potential_en_derivative_into(&s.basis, &charges, atoms, &mut vx);
    for (t, v) in tx.iter_mut().zip(&vx) {
        *t += v;
    }
    (sx, tx)
}

/// `exy`'s five pieces at one C, or rotated: second, fock, twice (`3
/// n_atom` squared each), density and weight (`n_ao²` each).
type Pieces = [Vec<f64>; 5];

/// One case's results: F^\[x\] and `exy`'s pieces at C exp(±ε K) and C,
/// then the rotated ones.
struct Got {
    fock: [Vec<f64>; 3],
    pieces: [Pieces; 3],
    fock_rotated: Vec<f64>,
    pieces_rotated: Pieces,
}

struct Probe {
    got: Vec<Got>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    kappa: DeviceBuf<f64>,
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
    connection: Option<exy::Spans>,
    tables: Option<common::Tables>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
}

#[derive(Clone, Copy)]
struct ProbeS;

impl Step<Run> for ProbeS {
    const NAME: &'static str = "probe";
    type Output = Probe;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Probe> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, nc, a) = s.orbitals;
        let calls = [
            EriManager::active_space_least(&s.dims, (m, a), RING),
            derivative::least(&s.dims, &s.aux, (m, nc, a)),
            exy::least(&s.dims, m),
        ];
        let most = calls
            .into_iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, most.0, most.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Probe> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        derivative::fits(&s.dims, &s.aux, (m, nc, a), None)?;
        exy::fits(&s.dims, m, None)?;
        let count = Pairs::new(m, nc, a)?.count();
        let dim = ci_dim(s);
        let most = s.cases.iter().map(|c| c.weights.len()).max().unwrap_or(1);
        let atoms = s.molecule.natoms() as usize;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let layouts = (s.cases.iter())
            .map(|case| {
                let spans = derivative::Spans::new(
                    (&mut device, &mut pinned),
                    &s.dims,
                    &sizing,
                    (m, nc, a),
                    (case.weights.len(), atoms),
                );
                Some(spans.with_rotation((&mut device, &mut pinned)))
            })
            .collect();
        let connection = exy::Spans::new((&mut device, &mut pinned), &s.dims, atoms, (m, nc, a), 1)
            .with_rotation(&mut device);
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        Ok(Probe {
            got: Vec::new(),
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            kappa: budget.device(0, m * m),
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
            connection: Some(connection),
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
        out: &mut Probe,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut tables =
            (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let mut connection = (out.connection.take().expect("laid out once")).carve(lease);
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let count = Pairs::new(m, nc, a)?.count();
        let dim = ci_dim(s);
        let n_atom = s.molecule.natoms() as usize;
        let n3 = 3 * n_atom;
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
        let pieces = || -> Pieces {
            [n3 * n3, n3 * n3, n3 * n3, n * n, n * n].map(|len| vec![f64::NAN; len])
        };
        for (index, case) in s.cases.iter().enumerate() {
            let nroots = case.weights.len();
            let weights = &case.weights[..];
            let mut tenants = (out.layouts[index].take().expect("the layout is home")).carve(lease);
            staging = upload(held, &case.ci, &mut out.roots, staging)?;
            staging = upload(held, &case.kappa, &mut out.kappa, staging)?;
            let mut fock_at = [vec![], vec![], vec![]];
            let mut pieces_at = [pieces(), pieces(), pieces()];
            let mut fock_rotated = vec![f64::NAN; n3 * m * m];
            let mut pieces_rotated = pieces();
            for (at, c) in case.c.iter().enumerate() {
                staging = upload(held, c, &mut out.c, staging)?;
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
                    (nc, a),
                    s.e_nuc,
                    (&mut tables.work, &mut out.slab),
                    &mut into,
                )?;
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
                    (nc, a),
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
                let per = [m * m, count, dim * nroots, n_theta, nroots * nroots];
                let mut whole: [Vec<f64>; 5] = per.map(|p| vec![f64::NAN; n3 * p]);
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
                let functional = (&gamma[..], &gamma2[..], 1.0);
                let [second, fock, twice, density, weight] = &mut pieces_at[at];
                connection.build(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.c, 0, n * m), m),
                    (nc, a),
                    functional,
                    part(&out.h, 0, n * n),
                    (&sx, &fock_x),
                    Connection {
                        second,
                        fock,
                        twice,
                        density,
                        weight,
                    },
                )?;
                if at == 2 {
                    let kappa = part(&out.kappa, 0, m * m);
                    tenants.fock_rotated(
                        manager,
                        (&s.dims, (&s.basis, &s.aux)),
                        held,
                        0..n_atom,
                        &hx,
                        part(&eri.m1, 0, 3 * q * q),
                        &point,
                        kappa,
                        &mut fock_rotated,
                    )?;
                    let [second, fock, twice, density, weight] = &mut pieces_rotated;
                    connection.rotated(
                        manager,
                        (&s.dims, &s.basis),
                        held,
                        (part(&out.c, 0, n * m), m),
                        (nc, a),
                        functional,
                        part(&out.h, 0, n * n),
                        (&sx, &fock_rotated),
                        kappa,
                        Connection {
                            second,
                            fock,
                            twice,
                            density,
                            weight,
                        },
                    )?;
                }
                fock_at[at] = fock_x;
            }
            out.got.push(Got {
                fock: fock_at,
                pieces: pieces_at,
                fock_rotated,
                pieces_rotated,
            });
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// The plan on gpu0, budgeted and run.
fn run() -> Plan<Run> {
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
    let molecule = Molecule::new(atoms, 0, 1);
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let floats = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().expect("numbers").iter())
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    };
    let electrons = floats(&first["nelecas"]);
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let cases = CASES
        .iter()
        .map(|name| {
            let case = all.iter().find(|c| c["name"] == *name).expect("the case");
            assert_eq!(case["basis"], "6-31g");
            assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
            let file = |arrays: &serde_json::Value, key: &str| {
                read(
                    arrays[key]
                        .as_str()
                        .unwrap_or_else(|| panic!("{name}'s {key}")),
                )
            };
            let pyscf = file(&case["arrays"], "c");
            let mut c = vec![0.0; n * m];
            for (to, &from) in order.iter().enumerate() {
                for i in 0..m {
                    c[to + n * i] = pyscf[from + n * i];
                }
            }
            let kappa = file(&case["roots"][0]["arrays"], "z_orb");
            assert_eq!(kappa.len(), m * m, "{name}'s z_orb is the full K");
            Case {
                name: (*name).to_owned(),
                weights: floats(&case["weights"]),
                c: [
                    rotated(&c, n, m, &kappa, EPSILON),
                    rotated(&c, n, m, &kappa, -EPSILON),
                    c,
                ],
                ci: file(&case["arrays"], "ci"),
                kappa,
            }
        })
        .collect();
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
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&molecule);
    let alpha = StringSet::new(a, electrons[0] as usize).unwrap();
    let beta = StringSet::new(a, electrons[1] as usize).unwrap();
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
            molecule,
            orbitals: (m, nc, a),
            alpha,
            beta,
            cases,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(ProbeS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// The central difference of the pieces at exp(±ε K).
fn central(plus: &[f64], minus: &[f64]) -> Vec<f64> {
    plus.iter()
        .zip(minus)
        .map(|(p, m)| (p - m) / (2.0 * EPSILON))
        .collect()
}

/// `got` against `want` within [`BAR`] of `got`'s largest element.
fn check(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}'s lengths");
    let largest = got.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let gap = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
    println!(
        "{what}: {gap:.2e} of max {largest:.4e}, {:.2e} relative (bar {BAR:.0e})",
        gap / largest
    );
    assert!(
        largest > 0.0 && gap <= BAR * largest,
        "{what} is off by {gap:e} of {largest:e}"
    );
}

/// Every check, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rotations_are_their_central_differences() {
    let plan = run();
    let s = &plan.bus().shared;
    let m = s.orbitals.0;
    let probe = plan.output(ProbeS);
    for (case, got) in s.cases.iter().zip(&probe.got) {
        let name = &case.name;
        // F^[x]: the difference less `F^[x] K − K F^[x]`, its outer index's.
        let k = &case.kappa;
        let mut want = central(&got.fock[0], &got.fock[1]);
        for (block, f) in want.chunks_mut(m * m).zip(got.fock[2].chunks(m * m)) {
            for qq in 0..m {
                for p in 0..m {
                    block[p + m * qq] -= (0..m)
                        .map(|r| f[p + m * r] * k[r + m * qq] - k[p + m * r] * f[r + m * qq])
                        .sum::<f64>();
                }
            }
        }
        check(&format!("{name} fock_rotated"), &got.fock_rotated, &want);
        let [plus, minus, _] = &got.pieces;
        for (((key, rotated), plus), minus) in ["second", "fock", "twice", "density", "weight"]
            .iter()
            .zip(&got.pieces_rotated)
            .zip(plus)
            .zip(minus)
        {
            check(&format!("{name} exy {key}"), rotated, &central(plus, minus));
        }
    }
}
