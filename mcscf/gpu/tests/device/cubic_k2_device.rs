//! `fb_mcscf::cubic::k2` (tier 4), the Hessian's E_xy at a run of
//! first-order densities, at one value, ∂_λ 𝔡·a, on `casscf_cubic.json`'s
//! state-specific `h2o_631g`: `casscf_hessian.json`'s stretched water,
//! 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, its orbitals (rows
//! into the tree's AO order, `pyscf_rows`) and root, and the harness's
//! seeded unit vector a (`random_orb`, `random_ci`, column 0).
//!
//! One step builds the manager's B; a second forms, as `sa_terms`' z terms
//! do, a's density: K_a on the root's RDMs, its F^\[x\] along K_a
//! (`derivative::Tenants::fock_rotated`), and the transition RDMs and
//! F^\[x\]_T of a's CI row (`sa_terms::Tenants::z_c`), then `k2` at the one
//! value at weights (1, 1), and `sa_terms::Tenants::lxy` at z := a.
//!
//! - **Check (a)**: `k2` against the harness's `g_xy_a_root`, G^xy·a by a
//!   Richardson difference of the exact gradient along the path, within
//!   twice its committed `error_bar` (`docs/casscf_cubic.md`, "The bars").
//! - **Path agreement**: `k2` against `lxy` at z := a, the same E_xy by
//!   another assembly, and against `k2` at the density as two values, one
//!   weighted on each pass, within 1e-10 of the largest element
//!   (`docs/testing.md`, "Acceptance criteria").
//!
//! Measured on the A100 (CUDA): within 3.1e-10 of `g_xy_a_root`'s largest
//! 0.14 (bar 1.3e-8), 1.6e-13 of `lxy`; 1.1 s.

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
use fb_mcscf::cubic::densities::FirstOrder;
use fb_mcscf::cubic::k2::{self, Weighted};
use fb_mcscf::derivative::{self, Point};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::sa_terms::{self, Transition};
use fb_mcscf::{exy, hessian_explicit};

use crate::common;
use common::pyscf_rows;

/// Path agreement, relative to the largest element.
const PATH_BAR: f64 = 1e-10;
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
    /// a, in the operator's layout: the packed pairs, then the CI row.
    a: Vec<f64>,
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
    /// k2 at a's density, `3 n_atom × 3 n_atom`.
    k2: Vec<f64>,
    /// k2 at the same density as two values, one weighted on each pass.
    apart: Vec<f64>,
    /// L_xy's z part at z := a.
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
    parts: Option<(exy::Spans, hessian_explicit::Spans, k2::Spans)>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    packed: DeviceBuf<f64>,
    kappa: DeviceBuf<f64>,
    layouts: Option<(derivative::Spans, sa_terms::Spans)>,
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
        let connection = exy::Spans::new((&mut device, &mut pinned), &s.dims, atoms, (m, nc, a), 1)
            .with_rotation(&mut device);
        let group = k2::Spans::new((&mut device, &mut pinned), &s.dims, atoms, (m, nc, a));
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
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(Probe {
            k2: Vec::new(),
            apart: Vec::new(),
            lab: Vec::new(),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            rdm_scratch: dev(rdm::scratch_len(a, dim)),
            slab: vec![f64::NAN; q * a * m],
            parts: Some((connection, explicit, group)),
            c: dev(n * m),
            h: dev(n * n),
            roots: dev(dim),
            packed: dev(count),
            kappa: dev(m * m),
            layouts: Some((walk, terms)),
            tables: Some(tables),
            staging: Some(
                budget.pinned(
                    0,
                    [n * m, n * n, dim, count, a.pow(4)]
                        .into_iter()
                        .max()
                        .unwrap_or(0),
                ),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the point, then the two routes")]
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
        let (m, nc, a) = s.orbitals;
        let o = nc + a;
        let dim = ci_dim(s);
        let n3 = 3 * s.molecule.natoms() as usize;
        let eri = view.read(EriS);
        let manager = &eri.manager;
        let m1 = part(&eri.m1, 0, 3 * q * q);
        let fit = (part(&eri.metric, 0, q * q), m1);
        let (sx, hx) = one_electron(s);
        let charges = point_charges(&s.molecule);
        let mut sets = tables.sets;
        let mut response = tables.response;
        let mut work = tables.work;
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, &s.alpha), (&mut sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let (walk, terms) = out.layouts.take().expect("the layout is home");
        let mut walk = walk.carve(lease);
        let mut terms = terms.carve(lease);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.c, &mut out.c, staging)?;
        staging = upload(held, &s.ci, &mut out.roots, staging)?;
        // The root's point: its active space, RDMs and Fock.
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
        let (connection, explicit, group) = out.parts.take().expect("laid out once");
        let (mut connection, mut explicit, mut group) = (
            connection.carve(lease),
            explicit.carve(lease),
            group.carve(lease),
        );
        // lxy at z := a.
        let mut lab = vec![f64::NAN; n3 * n3];
        terms.lxy(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut walk, &mut response, (&sets.0, &sets.1)),
            (&mut connection, &mut explicit),
            (&sx, &hx, &charges),
            fit,
            &point,
            (e_core, &into),
            &s.a,
            &mut lab,
        )?;
        out.lab = lab;
        // a's density: the transition and F^[x]_T of its CI row, K_a and
        // F^[x] along it, and the root's RDMs on the host.
        let (mut gamma_t, mut gamma2_t, mut fock_t) =
            (vec![0.0; a * a], vec![0.0; a.pow(4)], vec![0.0; n3 * m * m]);
        terms.z_c(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut walk, &mut response, (&sets.0, &sets.1)),
            (&sx, &hx),
            m1,
            &point,
            (e_core, &into),
            &s.a,
            Transition {
                gamma: &mut gamma_t,
                gamma2: &mut gamma2_t,
                fock: &mut fock_t,
            },
        )?;
        staging = upload(held, &s.a[..count], &mut out.packed, staging)?;
        Pairs::new(m, nc, a)?.unpack(held.gpu(0), &out.packed, &mut out.kappa)?;
        let kappa = part(&out.kappa, 0, m * m);
        let mut fock_rotated = vec![0.0; n3 * m * m];
        walk.fock_rotated(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            0..n3 / 3,
            &hx,
            m1,
            &point,
            kappa,
            &mut fock_rotated,
        )?;
        staging = held
            .gpu(0)
            .stream()
            .download(staging, &part(&out.gamma, 0, a * a))?
            .sync()?;
        let gamma = staging[..a * a].to_vec();
        staging = held
            .gpu(0)
            .stream()
            .download(staging, &part(&out.gamma2, 0, a.pow(4)))?
            .sync()?;
        let gamma2 = staging[..a.pow(4)].to_vec();
        out.staging = Some(staging);
        let value = Weighted {
            density: FirstOrder::rotation(
                part(&out.c, 0, n * m),
                kappa,
                (&gamma, &gamma2),
                (&gamma_t, &gamma2_t),
            ),
            fock: (&fock_rotated, &fock_t),
            weights: (1.0, 1.0),
        };
        let (mut store, mut partner) = (vec![0.0; q * o * m], vec![0.0; q * o * m]);
        let mut e = vec![f64::NAN; n3 * n3];
        group.build(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut explicit, &mut connection),
            (part(&out.h, 0, n * n), &sx, &charges),
            fit,
            (&mut store, &mut partner),
            &[value],
            &mut e,
        )?;
        out.k2 = e;
        let mut apart = vec![f64::NAN; n3 * n3];
        group.build(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut explicit, &mut connection),
            (part(&out.h, 0, n * n), &sx, &charges),
            fit,
            (&mut store, &mut partner),
            &[
                Weighted {
                    weights: (1.0, 0.0),
                    ..value
                },
                Weighted {
                    weights: (0.0, 1.0),
                    ..value
                },
            ],
            &mut apart,
        )?;
        out.apart = apart;
        Ok(())
    }

    no_files!();
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect("the fixture"))
        .expect("the fixture")
}

/// The harness's case, then the point's.
fn cases() -> (serde_json::Value, serde_json::Value) {
    let harness = json("casscf_cubic.json");
    let case = (harness["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == "h2o_631g")
        .expect("the case")
        .clone();
    let doc = json("casscf_hessian.json");
    let point = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == case["point"]["case"])
        .expect("the point")
        .clone();
    (case, point)
}

/// The plan on gpu0, budgeted and run.
fn run(case: &serde_json::Value, point: &serde_json::Value) -> Plan<Run> {
    assert_eq!(point["basis"], "6-31g");
    assert_eq!(point["aux_basis"], "cc-pvdz-jkfit");
    assert_eq!(floats(&point["weights"]), WEIGHTS);
    assert_eq!(floats(&case["weights"]), WEIGHTS);
    let atoms = (point["atoms"].as_array().expect("atoms").iter())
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
    let size = |key: &str| point[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let electrons = floats(&point["nelecas"]);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let file = |key: &str| read(point["arrays"][key].as_str().expect("an array"));
    let pyscf = file("c");
    let mut c = vec![0.0; n * m];
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + n * i] = pyscf[from + n * i];
        }
    }
    let dim = size("na") * size("nb");
    // a: column 0 of the seeded vectors, K's lower pairs packed, then its
    // CI row.
    let input = |key: &str| read(case["inputs"][key].as_str().expect("an input"));
    let orb = input("random_orb");
    let mut vector = Vec::new();
    let o = nc + a;
    for col in 0..o {
        for row in (if col < nc { nc } else { o })..m {
            vector.push(orb[row + m * col]);
        }
    }
    vector.extend_from_slice(&input("random_ci")[..dim]);
    assert_eq!(vector.len(), Pairs::new(m, nc, a).unwrap().count() + dim);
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
            ci: file("ci")[..dim].to_vec(),
            a: vector,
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

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

fn off(x: &[f64], y: &[f64]) -> f64 {
    x.iter()
        .zip(y)
        .fold(0.0_f64, |w, (a, b)| w.max((a - b).abs()))
}

/// Both checks, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn k2_at_one_density_is_the_harness_g_xy_a_and_lxy() {
    let (case, point) = cases();
    let plan = run(&case, &point);
    let probe = plan.output(ProbeS);
    let entry = &case["arrays"]["g_xy_a_root"];
    let want = read(entry["file"].as_str().expect("the array's file"));
    let bar = 2.0 * entry["error_bar"].as_f64().expect("the error bar");
    // The array is [x][y] in Fortran order, x + n y; G^xy·a is symmetric.
    let n3 = probe.k2.len().isqrt();
    let want: Vec<f64> = (0..n3 * n3).map(|i| want[i / n3 + n3 * (i % n3)]).collect();
    let fd = off(&probe.k2, &want);
    println!(
        "k2 vs g_xy_a_root: off {fd:.2e} of max {:.3e} (bar {bar:.2e})",
        largest(&want)
    );
    assert!(
        largest(&want) > 0.0 && fd <= bar,
        "check (a): off by {fd:e}"
    );
    let top = largest(&probe.k2).max(largest(&probe.lab));
    let path = off(&probe.k2, &probe.lab);
    println!(
        "k2 vs lxy: off {path:.2e} of max {top:.3e} (bar {:.2e})",
        PATH_BAR * top
    );
    assert!(path <= PATH_BAR * top, "path agreement: off by {path:e}");
    let apart = off(&probe.k2, &probe.apart);
    println!("k2 as two values: off {apart:.2e}");
    assert!(
        apart <= PATH_BAR * top,
        "the passes apart: off by {apart:e}"
    );
}
