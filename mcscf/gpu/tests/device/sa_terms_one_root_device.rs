//! `fb_mcscf::sa_terms` at one root (tier 4): the z terms at a caller's
//! multipliers Z = (z_o, z_c) on a one-root reference, the port of
//! `cpp-final:src/hessian/df_sacasscf_z.cpp`'s `df_casscf_z` (its README,
//! "The single-state Z terms"; `docs/nevpt2_hessian.md`, "The Z terms"), on
//! `casscf_hessian.json`'s state-specific stretched water, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, its orbitals (rows into the
//! tree's AO order, `pyscf_rows`) and root loaded, at
//! `sa_terms_one_root.json`'s seeded random Z and three columns Λ.
//!
//! One step builds the manager's B; a second makes the operator at Z (one
//! root of weight 1) and runs, as a caller would:
//!
//! - **Z·∂²g/∂R∂λ**, `lxl` with no right-hand side (I^x Z, the covector
//!   per coordinate, the walk a run of one atom at a time), each column
//!   against each Λ_j;
//! - **Λᵀ (Z·∂²g/∂λ∂λ) Λ**, [`ThirdDerivative::apply`] over the three
//!   columns, then Λᵀ Y;
//! - **Z·∂²g/∂R∂R**, L_AB, `lxy` at the root's point (the active space,
//!   its RDMs and Fock built here, as the step's are), the host's
//!   one-electron, overlap and metric terms included.
//!
//! Each against the committed mixed difference of Z·g itself
//! (`tools/emit/casscf_hessian_prototype.py --z-terms`: g the exact
//! gradient along the displaced Löwdin path C(R) e^K, e^A c), to 1e-7
//! hartree/bohr² absolute (`docs/casscf_hessian.md`, "The bars": T(·, ·, z)
//! and I^x z), every element; the generator refuses to write an entry
//! whose error estimate is past a tenth of that. The fixture's orbitals
//! are orthonormal over this tree's S to 4e-10, which the generator's
//! Löwdin C(R₀) absorbs, well under the bar. Every input is the fixture's
//! or drawn on the host from the reference's seed, none from a backend's
//! eigensolver or generator, so the reference holds on either card.
//!
//! Measured on the RTX A6000 (CUDA): Z·∂²g/∂R∂λ Λ within 8.1e-11 of a
//! largest 1.6e-2, Λᵀ (Z·∂²g/∂λ∂λ) Λ within 6.2e-11 of 0.19; 0.6 s.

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
    Span,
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
use fb_mcscf::derivative::{self, Point};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::third_derivative::{self, ThirdDerivative};
use fb_mcscf::{exy, hessian_explicit, sa_terms};

use crate::common;
use common::pyscf_rows;

/// Each term against its difference, hartree/bohr² absolute.
const BAR: f64 = 1e-7;
/// The one root's weight.
const WEIGHTS: [f64; 1] = [1.0];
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
    /// C, the tree's AO rows.
    c: Vec<f64>,
    ci: Vec<f64>,
    /// Z, one column in the operator's layout.
    z: Vec<f64>,
    /// Λ, the reference's columns in the operator's layout.
    lambda: Vec<f64>,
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

struct Probe {
    /// I^x Z, every coordinate's column in the operator's layout.
    lxl: Vec<f64>,
    /// Y = T(·, Λ_j, Z), the columns in the operator's layout.
    third: Vec<f64>,
    /// L_AB, `3 n_atom × 3 n_atom`.
    lab: Vec<f64>,
    /// h_eff, the active ERIs, ppaa and papa at the point.
    integrals: [DeviceBuf<f64>; 4],
    /// F^I, F^A, F and the packed gradient at the root.
    matrices: [DeviceBuf<f64>; 4],
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    slab: Vec<f64>,
    parts: Option<(exy::Spans, hessian_explicit::Spans)>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    layouts: Option<(derivative::Spans, third_derivative::Spans, sa_terms::Spans)>,
    tables: Option<common::Tables>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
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
            derivative::least(&s.dims, &s.aux, (m, nc, a)),
            sa_terms::least(&s.dims, &s.aux, m),
            EriManager::active_space_least(&s.dims, (m, a), RING),
            exy::least(&s.dims, m),
            hessian_explicit::rotated_least(&s.dims, &s.aux, (m, nc, a), 1),
        ];
        let most = calls
            .into_iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, most.0, most.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Probe> {
        let n = s.dims.n_ao;
        let (m, nc, a) = s.orbitals;
        derivative::fits(&s.dims, &s.aux, (m, nc, a), None)?;
        sa_terms::fits(&s.dims, &s.aux, m, None)?;
        exy::fits(&s.dims, m, None)?;
        hessian_explicit::fits(&s.dims, &s.aux, (nc, a), 1, None)?;
        let (q, count) = (s.dims.n_aux, Pairs::new(m, nc, a)?.count());
        let dim = ci_dim(s);
        let atoms = s.molecule.natoms() as usize;
        let explicit = hessian_explicit::Spans::new(&s.dims, atoms, (m, nc, a), 1).with_rotation();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(explicit.gpu0().0);
        let _: Span<u8> = pinned.span(explicit.gpu0().1);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            (m, nc, a),
            (1, atoms),
        )
        .with_rotation((&mut device, &mut pinned));
        let op = third_derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (&s.alpha, &s.beta),
            (m, nc, a),
            1,
        )?;
        let connection = exy::Spans::new((&mut device, &mut pinned), &s.dims, atoms, (m, nc, a), 1)
            .with_rotation(&mut device);
        // The walk a run of one atom at a time.
        let terms = sa_terms::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (m, nc, a),
            (dim, &WEIGHTS),
            (1, 1),
        )?
        .with_lxy((&mut device, &mut pinned), atoms);
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        let columns = s.lambda.len();
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(Probe {
            lxl: Vec::new(),
            third: Vec::new(),
            lab: Vec::new(),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            slab: vec![f64::NAN; q * a * m],
            parts: Some((connection, explicit)),
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            z: budget.device(0, s.z.len()),
            lambda: budget.device(0, columns),
            y: budget.device(0, columns),
            roots: budget.device(0, dim),
            layouts: Some((walk, op, terms)),
            tables: Some(tables),
            staging: Some(budget.pinned(
                0,
                [n * m, n * n, dim, columns].into_iter().max().unwrap_or(0),
            )),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    fn compute(
        out: &mut Probe,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let tables = (out.tables.take().expect("laid out once")).carve(lease, (&s.alpha, &s.beta));
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let m = s.orbitals.0;
        let dim = ci_dim(s);
        let n3 = 3 * s.molecule.natoms() as usize;
        let size = s.z.len();
        let columns = s.lambda.len() / size;
        let eri = view.read(EriS);
        let manager = &eri.manager;
        let m1 = part(&eri.m1, 0, 3 * q * q);
        let (sx, hx) = one_electron(s);
        let mut sets = tables.sets;
        let mut response = tables.response;
        let mut work = tables.work;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.alpha), (&mut sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let (walk, op_spans, terms) = out.layouts.take().expect("the layout is home");
        let mut walk = walk.carve(lease);
        let mut op_tenants = op_spans.carve(lease);
        let mut terms = terms.carve(lease);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.c, &mut out.c, staging)?;
        staging = upload(held, &s.ci, &mut out.roots, staging)?;
        staging = upload(held, &s.z, &mut out.z, staging)?;
        staging = upload(held, &s.lambda, &mut out.lambda, staging)?;
        let mut op = ThirdDerivative::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.c, 0, n * m), part(&out.h, 0, n * n)),
            (&sets.0, &sets.1),
            (part(&out.roots, 0, dim), &WEIGHTS),
            part(&out.z, 0, size),
            &mut op_tenants,
        )?;
        // Z·∂²g/∂R∂λ: I^x Z alone, no right-hand side.
        let mut lxl = vec![f64::NAN; n3 * size];
        terms.lxl(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut walk, &mut op),
            (&sx, &hx),
            m1,
            part(&out.c, 0, n * m),
            None,
            &mut lxl,
        )?;
        out.lxl = lxl;
        // Λᵀ (Z·∂²g/∂λ∂λ) Λ: Y over the columns.
        op.apply(
            held,
            columns,
            &part(&out.lambda, 0, columns * size),
            &mut part_mut(&mut out.y, 0, columns * size),
        )?;
        staging = held
            .gpu(0)
            .stream()
            .download(staging, &part(&out.y, 0, columns * size))?
            .sync()?;
        out.third = staging[..columns * size].to_vec();
        // Z·∂²g/∂R∂R at the root's point: its active space, RDMs and Fock.
        let a = s.orbitals.2;
        let nc = s.orbitals.1;
        let [h_eff, eri_aa, ppaa, papa] = &mut out.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri_aa, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * a * a),
            papa: part_mut(papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            s.e_nuc,
            (&mut work, &mut out.slab),
            &mut into,
        )?;
        rdm::rdm12(
            held.gpu(0),
            (&sets.0, &sets.1),
            CiLayout::Full,
            &WEIGHTS,
            &part(&out.roots, 0, dim),
            &mut part_mut(&mut out.gamma, 0, a * a),
            &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            &mut out.rdm_scratch,
        )?;
        let count = Pairs::new(m, nc, a)?.count();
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
            roots: part(&out.roots, 0, dim),
            weights: &WEIGHTS,
        };
        let (connection, explicit) = out.parts.take().expect("laid out once");
        let (mut connection, mut explicit) = (connection.carve(lease), explicit.carve(lease));
        let mut lab = vec![f64::NAN; n3 * n3];
        terms.lxy(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut walk, &mut response, (&sets.0, &sets.1)),
            (&mut connection, &mut explicit),
            (&sx, &hx, &point_charges(&s.molecule)),
            (part(&eri.metric, 0, q * q), m1),
            &point,
            (e_core, &into),
            &s.z,
            &mut lab,
        )?;
        out.lab = lab;
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// The reference, its `[row][column]` values as `(rows, columns, values)`
/// row-major.
fn matrix(doc: &serde_json::Value, key: &str) -> (usize, usize, Vec<f64>) {
    let rows = doc[key]["value"].as_array().expect("rows");
    let columns = rows[0].as_array().expect("a row").len();
    let values = (rows.iter())
        .flat_map(|r| r.as_array().expect("a row").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect();
    (rows.len(), columns, values)
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

fn reference() -> serde_json::Value {
    serde_json::from_str(
        &std::fs::read_to_string(data().join("sa_terms_one_root.json")).expect("the reference"),
    )
    .expect("the reference")
}

/// The plan on gpu0, budgeted and run.
fn run(z_terms: &serde_json::Value) -> Plan<Run> {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let name = z_terms["case"].as_str().expect("the case");
    let case = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case");
    assert_eq!(case["basis"], "6-31g");
    assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
    assert_eq!(floats(&case["weights"]), WEIGHTS);
    let atoms = (case["atoms"].as_array().expect("atoms").iter())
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
        .collect();
    let molecule = Molecule::new(atoms, 0, 1);
    let size = |key: &str| case[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let electrons = floats(&case["nelecas"]);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let arrays = &case["arrays"];
    let file = |key: &str| read(arrays[key].as_str().expect("an array"));
    let pyscf = file("c");
    let mut c = vec![0.0; n * m];
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + n * i] = pyscf[from + n * i];
        }
    }
    let z = floats(&z_terms["z"]);
    let lambda: Vec<f64> = (z_terms["lambda"].as_array().expect("columns").iter())
        .flat_map(floats)
        .collect();
    let count = Pairs::new(m, nc, a).unwrap().count();
    let dim = size("na") * size("nb");
    assert_eq!(
        z.len(),
        count + dim,
        "Z is one column of the operator's layout"
    );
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
            c,
            ci: file("ci"),
            z,
            lambda,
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

/// `got` against `want`, both row-major `rows × columns`, every element
/// within [`BAR`].
fn check(what: &str, got: &[f64], (rows, columns, want): &(usize, usize, Vec<f64>)) {
    assert_eq!(got.len(), rows * columns, "{what}: the reference's shape");
    let off = (got.iter())
        .zip(want)
        .fold(0.0_f64, |w, (g, f)| w.max((g - f).abs()));
    let top = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    println!("{what}: off the difference by {off:.2e} of max {top:.3e} (bar {BAR:.0e})");
    assert!(top > 0.0 && off <= BAR, "{what}: off by {off:e}");
}

/// Every check, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_z_terms_at_one_root_are_z_gs_differences() {
    let z_terms = reference();
    let plan = run(&z_terms);
    let s = &plan.bus().shared;
    let probe = plan.output(ProbeS);
    let n3 = 3 * s.molecule.natoms() as usize;
    let size = s.z.len();
    let columns = s.lambda.len() / size;
    let dot = |x: &[f64], y: &[f64]| -> f64 { x.iter().zip(y).map(|(a, b)| a * b).sum() };
    let lambda = |j: usize| &s.lambda[j * size..][..size];
    // Z·∂²g/∂R_x∂λ · Λ_j, [x][j].
    let mut l_ax = Vec::with_capacity(n3 * columns);
    for x in 0..n3 {
        for j in 0..columns {
            l_ax.push(dot(&probe.lxl[x * size..][..size], lambda(j)));
        }
    }
    check("Z·∂²g/∂R∂λ Λ", &l_ax, &matrix(&z_terms, "l_ax"));
    // Λ_iᵀ Y_j, [i][j].
    let mut third = Vec::with_capacity(columns * columns);
    for i in 0..columns {
        for j in 0..columns {
            third.push(dot(lambda(i), &probe.third[j * size..][..size]));
        }
    }
    check("Λᵀ (Z·∂²g/∂λ∂λ) Λ", &third, &matrix(&z_terms, "third"));
    check("Z·∂²g/∂R∂R", &probe.lab, &matrix(&z_terms, "l_ab"));
}
