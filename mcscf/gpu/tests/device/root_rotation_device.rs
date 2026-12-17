//! `fb_mcscf::root_rotation::Tenants::run` (tier 4) on `casscf_hessian.json`'s
//! stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, at
//! the five state averages (`tools/emit/casscf_stretched_reference.py
//! --part hessian`). A step builds the manager's B; a probe, at each case's
//! committed orbitals and roots (loaded, not solved: the MO and CI bases are
//! the fixture's own, so ℋ is compared in its gauge with no sign to fix),
//! forms the active-space integrals, the RDMs and the Fock at the case's
//! weights, H̃^x by `derivative` over every atom, and then the eliminated
//! pairs' term at the fixture's λ^x orbital part.
//!
//! - **Equal weights**, (0.5, 0.5) and three equal: each root's ΔH_I
//!   against the fixture's `rot` within 1e-7 hartree/bohr²
//!   (`docs/casscf_hessian.md`, "The bars", `df_sacasscf_hessian_gpu.cpp`'s
//!   bar), and its ℋ against `coupling` within 1e-7 hartree/bohr, which
//!   the term carries at about 2 ℋ / ΔE ≈ 1.5 times.
//! - **Unequal weights**, (0.7, 0.3) and (0.5, 0.3, 0.2): no pair is
//!   eliminated, and ℋ, θ and ΔH are exactly zero.
//! - **Partly equal**, (0.4, 0.4, 0.2), whose fixture has no λ^x (κ is the
//!   three-equal case's, any vector serving): only the pair (0, 1)
//!   contributes, ΔH_0 and ΔH_1 equal 2 ℋ^x_01 ℋ^y_01 / ± (E_0 − E_1) of
//!   the same orbitals and κ at three equal weights within 1e-12 (the same
//!   arithmetic), and ΔH_2 is exactly zero.
//! - **Two stacks**, at three equal weights: the last three coordinates
//!   taken as a stack of their own, as a field's three columns are,
//!   `Tenants::coupling`'s ℋ of them and `term`'s ΔH_I(x, y) of every
//!   coordinate against them are `run`'s own columns within 1e-12 (the
//!   same arithmetic).
//! - **Refusals**: at three equal weights roots 0 and 1 given energies
//!   1e-9 hartree apart, and at (0.5, 0.5) 1e-3 apart (ℋ up to 0.055, so
//!   |θ| ≈ 55 per bohr, past 10), each `Numerical`.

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
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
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
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::root_rotation::{self, Rotations};
use fb_mcscf::zvector::rotating_pairs;

use crate::common;
use common::pyscf_rows;

/// ΔH_I against `rot`, hartree/bohr², and ℋ against `coupling`,
/// hartree/bohr.
const ROT_BAR: f64 = 1e-7;
/// The partly equal term against the equal one's pair: the same arithmetic.
const SAME_BAR: f64 = 1e-12;
/// The cases; the partly equal one borrows the three-equal case's κ.
const CASES: [&str; 5] = [
    "h2o_631g_sa2",
    "h2o_631g_sa2_unequal",
    "h2o_631g_sa3",
    "h2o_631g_sa3_unequal",
    "h2o_631g_sa3_mixed",
];
const MIXED: &str = "h2o_631g_sa3_mixed";
const KAPPA_OF_MIXED: &str = "h2o_631g_sa3";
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
    energies: Vec<f64>,
    c: Vec<f64>,
    ci: Vec<f64>,
    /// `lambda_orb`, (p, q, x) at `p + m (q + m x)`, where the case has it.
    lambda_orb: Option<Vec<f64>>,
    /// Per root, at equal weights: `coupling` ((s, x) at `s + R x`) and
    /// `rot` ((x, y) at `x + n y`).
    roots: Vec<Option<(Vec<f64>, Vec<f64>)>>,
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
                energies: floats(&case["energies"]),
                c: array(arrays, "c").expect("c"),
                ci: array(arrays, "ci").expect("ci"),
                lambda_orb: array(arrays, "lambda_orb"),
                roots: (case["roots"].as_array().expect("roots").iter())
                    .map(|root| {
                        let arrays = &root["arrays"];
                        array(arrays, "coupling").zip(array(arrays, "rot"))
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

/// One call's ℋ, θ and ΔH.
#[derive(Clone, Default)]
struct Got {
    coupling: Vec<f64>,
    theta: Vec<f64>,
    term: Vec<f64>,
}

/// Per case: at its weights, and for the partly equal one at three equal
/// weights too; then the two refusals.
#[derive(Default)]
struct Found {
    cases: Vec<(Got, Option<Got>)>,
    degenerate: Option<Error>,
    mixing: Option<Error>,
    /// At three equal weights, the last three coordinates as a second
    /// stack: their ℋ by `coupling` and the term against every
    /// coordinate's by `term`, `(x, y)` at `x + n (y + 3 I)`.
    sides: Option<(Vec<f64>, Vec<f64>)>,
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
    layouts: Vec<Option<derivative::Spans>>,
    rotation: Option<root_rotation::Spans>,
    tables: Option<common::Tables>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    found: Found,
}

fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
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

/// The fixture's full (p, q, x) κ packed, `count` a coordinate.
fn packed(pairs: &Pairs, m: usize, n: usize, full: &[f64]) -> Vec<f64> {
    let count = pairs.count();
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
}

#[derive(Clone, Copy)]
struct Probe;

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
                Some(derivative::Spans::new(
                    (&mut device, &mut pinned),
                    &s.dims,
                    &sizing,
                    (m, r.n_core, a),
                    (case.weights.len(), atoms),
                ))
            })
            .collect();
        let rotation = root_rotation::Spans::new(
            (&mut device, &mut pinned),
            (&s.alpha, &s.beta),
            (m, r.n_core, a),
        )?;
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
            rotation: Some(rotation),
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
            found: Found::default(),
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
        let mut rotation = (out.rotation.take().expect("laid out once")).carve(lease);
        let r = &s.reference;
        let (n, m, a, q) = (s.dims.n_ao, r.n_mo, r.n_act, s.dims.n_aux);
        let pairs = Pairs::new(m, r.n_core, a)?;
        let count = pairs.count();
        let dim = ci_dim(s);
        let n_atom = r.molecule.natoms() as usize;
        let nx = 3 * n_atom;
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
        let (sx, hx) = one_electron(s);
        let borrowed = (r.cases.iter())
            .find(|c| c.name == KAPPA_OF_MIXED)
            .and_then(|c| c.lambda_orb.as_ref())
            .expect("the three-equal case's λ");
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
            rdm::rdm12(
                held.gpu(0),
                (&tables.sets.0, &tables.sets.1),
                CiLayout::Full,
                &case.weights,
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
                weights: &case.weights,
            };
            // H̃^x over every atom; the other stacks are derivative's own.
            let n_theta = rotating_pairs(&case.weights).filter(|&p| p).count();
            let (mut fock_x, mut orb, mut ci, mut theta) = (
                vec![0.0; nx * m * m],
                vec![0.0; nx * count],
                vec![0.0; nx * dim * nroots],
                vec![0.0; nx * n_theta],
            );
            let mut hamiltonian = vec![f64::NAN; nx * nroots * nroots];
            tenants.run(
                manager,
                (&s.dims, (&s.basis, &s.aux)),
                held,
                (&mut tables.response, (&tables.sets.0, &tables.sets.1)),
                0..n_atom,
                (&sx, &hx),
                part(&out.m1, 0, 3 * q * q),
                &point,
                &mut Stacks {
                    fock: &mut fock_x,
                    rhs_orbital: &mut orb,
                    rhs_ci: &mut ci,
                    rhs_theta: &mut theta,
                    hamiltonian: &mut hamiltonian,
                },
            )?;
            let full = case.lambda_orb.as_ref().unwrap_or(borrowed);
            let kappa = packed(&pairs, m, nx, full);
            let sets = (&tables.sets.0, &tables.sets.1);
            let mut call = |point: &Point<'_>, energies: &[f64]| -> Result<Got> {
                let mut got = Got {
                    coupling: vec![f64::NAN; nx * nroots * nroots],
                    theta: vec![f64::NAN; nx * nroots * nroots],
                    term: vec![f64::NAN; nx * nx * nroots],
                };
                rotation.run(
                    held,
                    sets,
                    point,
                    energies,
                    (&hamiltonian, &kappa),
                    &mut Rotations {
                        coupling: &mut got.coupling,
                        theta: &mut got.theta,
                        term: &mut got.term,
                    },
                )?;
                Ok(got)
            };
            let got = call(&point, &case.energies)?;
            let mut equal = None;
            if case.name == MIXED {
                let weights = vec![1.0 / nroots as f64; nroots];
                // F^I, ppaa, papa and the roots are the point's: only the
                // weights move.
                let at_equal = Point {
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
                equal = Some(call(&at_equal, &case.energies)?);
            }
            if case.name == "h2o_631g_sa3" {
                let mut close = case.energies.clone();
                close[1] = close[0] + 1e-9;
                out.found.degenerate = call(&point, &close).err();
            }
            if case.name == "h2o_631g_sa2" {
                let mut close = case.energies.clone();
                close[1] = close[0] + 1e-3;
                out.found.mixing = call(&point, &close).err();
            }
            if case.name == "h2o_631g_sa3" {
                // The last three coordinates as a stack of their own, as a
                // field's three columns are taken.
                let (rr, tail) = (nroots * nroots, nx - 3);
                let mut side = vec![f64::NAN; 3 * rr];
                rotation.coupling(
                    held,
                    sets,
                    &point,
                    (&hamiltonian[tail * rr..], &kappa[tail * count..]),
                    &mut side,
                )?;
                let mut term = vec![f64::NAN; nx * 3 * nroots];
                root_rotation::term(
                    &case.weights,
                    &case.energies,
                    (&got.coupling, &side),
                    &mut term,
                )?;
                out.found.sides = Some((side, term));
            }
            out.found.cases.push((got, equal));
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

/// The largest absolute difference of `got` and `want`, printed.
fn gap(what: &str, got: &[f64], want: &[f64], bar: f64) -> f64 {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let gap = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
    let scale = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    println!("{what}: {gap:.2e} of max {scale:.4e} (bar {bar:.0e})");
    gap
}

/// Every check, over one run.
///
/// Slow (#4103): `casscf_hessian_roots_device.rs`' `an_equal_pairs_root_matches_the_fixture` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_eliminated_pairs_term_is_the_fixtures() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = run();
    let s = &plan.bus().shared;
    let r = &s.reference;
    let n = 3 * r.molecule.natoms() as usize;
    let found = &plan.output(Probe).found;
    for (case, (got, equal)) in r.cases.iter().zip(&found.cases) {
        let name = &case.name;
        let nr = case.weights.len();
        let eliminated: Vec<bool> = rotating_pairs(&case.weights).map(|p| !p).collect();
        if eliminated.iter().all(|&e| e) {
            for (root, want) in case.roots.iter().enumerate() {
                let (coupling, rot) = want.as_ref().expect("coupling and rot");
                let mine: Vec<f64> = (0..n)
                    .flat_map(|x| (0..nr).map(move |s| (x, s)))
                    .map(|(x, s)| got.coupling[root + nr * (s + nr * x)])
                    .collect();
                let theirs: Vec<f64> = (0..n)
                    .flat_map(|x| (0..nr).map(move |s| coupling[s + nr * x]))
                    .collect();
                let off = gap(
                    &format!("{name} root {root} coupling"),
                    &mine,
                    &theirs,
                    ROT_BAR,
                );
                assert!(off <= ROT_BAR, "{name} root {root}: ℋ is off by {off:e}");
                let term = &got.term[n * n * root..][..n * n];
                let off = gap(&format!("{name} root {root} term"), term, rot, ROT_BAR);
                assert!(off <= ROT_BAR, "{name} root {root}: ΔH is off by {off:e}");
            }
        } else if eliminated.iter().all(|&e| !e) {
            for (what, values) in [
                ("coupling", &got.coupling),
                ("theta", &got.theta),
                ("term", &got.term),
            ] {
                assert!(
                    values.iter().all(|v| *v == 0.0),
                    "{name}: {what} is not zero at unequal weights"
                );
            }
            println!("{name}: ℋ, θ and ΔH exactly zero");
        } else {
            // (0.4, 0.4, 0.2): the pair (0, 1) alone, against the equal
            // weights' run of the same arithmetic.
            assert_eq!(eliminated, [true, false, false], "{name}: the pairs");
            let equal = equal.as_ref().expect("the equal weights' run");
            let h = |x: usize| equal.coupling[nr * (1 + nr * x)];
            let de = case.energies[0] - case.energies[1];
            for (root, sign) in [(0, 1.0), (1, -1.0)] {
                let want: Vec<f64> = (0..n * n)
                    .map(|at| 2.0 * h(at % n) * h(at / n) / (sign * de))
                    .collect();
                let term = &got.term[n * n * root..][..n * n];
                let off = gap(
                    &format!("{name} root {root} term against the pair's"),
                    term,
                    &want,
                    SAME_BAR,
                );
                assert!(off <= SAME_BAR, "{name} root {root}: off by {off:e}");
            }
            assert!(
                got.term[2 * n * n..].iter().all(|v| *v == 0.0),
                "{name}: root 2 takes a term"
            );
            assert!(
                (0..n).all(|x| [(0, 2), (2, 0), (1, 2), (2, 1)]
                    .iter()
                    .all(|&(i, j)| got.coupling[i + nr * (j + nr * x)] == 0.0)),
                "{name}: a rotating pair carries a coupling"
            );
            println!("{name}: root 2's term and the rotating pairs' ℋ exactly zero");
        }
    }
    // Two stacks: the tail's ℋ and its term against every coordinate are
    // `run`'s own columns, the same arithmetic.
    let (side, term) = found.sides.as_ref().expect("the two stacks ran");
    let at = (r.cases.iter().position(|c| c.name == "h2o_631g_sa3")).expect("three equal");
    let nr = 3;
    let (got, _) = &found.cases[at];
    let rr = nr * nr;
    let off = gap(
        "two stacks: coupling",
        side,
        &got.coupling[(n - 3) * rr..],
        SAME_BAR,
    );
    assert!(off <= SAME_BAR, "the tail's ℋ is off by {off:e}");
    let want: Vec<f64> = (0..n * 3 * nr)
        .map(|at| {
            let (x, y, root) = (at % n, at / n % 3, at / (3 * n));
            got.term[x + n * (n - 3 + y + n * root)]
        })
        .collect();
    let off = gap("two stacks: term", term, &want, SAME_BAR);
    assert!(off <= SAME_BAR, "the two stacks' term is off by {off:e}");
    for (what, error, says) in [
        ("degenerate pair", &found.degenerate, "hartree apart"),
        ("mixing rate", &found.mixing, "per bohr"),
    ] {
        let error = error.as_ref().unwrap_or_else(|| panic!("the {what} ran"));
        println!("{what}: {error}");
        assert_eq!(error.kind, ErrorKind::Numerical, "{what}: {error}");
        assert!(error.to_string().contains(says), "{what}: {error}");
    }
}
