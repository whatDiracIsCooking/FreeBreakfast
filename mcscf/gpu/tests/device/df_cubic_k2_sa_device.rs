//! `fb_mcscf::df_cubic::k2` at a state average's root (tier 4), the
//! first-order values of k = 2 by `k2_averaged`, one coordinate z = 0 a
//! call:
//!
//! - **The harness**, `casscf_cubic.json`'s `h2o_631g_sa2_unequal`
//!   (`casscf_hessian.json`'s stretched water, 6-31G / cc-pVDZ-JKFIT
//!   CAS(4,4) over 3 core orbitals, two roots at weights (0.7, 0.3), root
//!   1), its orbitals (rows into the tree's AO order, `pyscf_rows`) and
//!   roots, and its seeded unit vector a, loaded. The call at λ^0 = a less
//!   the call at λ = 0 is `e^xy[∂_λ 𝔡_I·a]`, the harness's `g_xy_a_root`; at
//!   z^0 = a less λ = z^x = 0, `e^xy[∂_λ 𝔡_w·a]`, its `g_xy_a_sa`. Each
//!   within twice its committed `error_bar` plus the fit's rounding
//!   ε κ(M) max|g|, κ(M) = 2e6 for the JKFIT metric (`docs/casscf_cubic.md`,
//!   "The bars"). The difference cancels the moved term 𝔡_I ∘ τ^0.
//! - **Path agreement**, at `h2o_631g`'s one root at weight 1 and its
//!   converged λ^x: the state-specific `k2` at λ against `k2_averaged` at
//!   λ = 0 and z^x = λ, the one root's average, within 1e-10 of
//!   the largest element (`docs/testing.md`, "Acceptance criteria").
//!
//! A call over z = 0 alone leaves `e^xy[𝔡^0]_xy` at `(x, y, 0)` once,
//! twice on the row or column x = 0 or y = 0 and thrice at (0, 0)
//! (`cubic::k2::split`).
//!
//! Measured on the A100 (CUDA): `g_xy_a_root` within 2.2e-10 of its
//! largest 0.20 (bar 7.9e-9), `g_xy_a_sa` within 1.5e-10 of 0.20 (bar
//! 5.9e-9), path agreement within 1.1e-13 of 0.062; 0.5 s a call, 2.8 s
//! the two cases.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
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
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{df_cubic, exy, hessian_explicit, sa_terms};

use crate::common;
use common::pyscf_rows;

/// κ(M), the JKFIT metric's condition number the fit's rounding carries.
const METRIC_CONDITION: f64 = 2e6;
/// Path agreement, relative to the largest element.
const PATH_BAR: f64 = 1e-10;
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

/// One call of `k2` over z = 0: λ^x and z^x, a column a coordinate.
struct Call {
    lambda: Vec<f64>,
    zx: Vec<f64>,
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
    /// The roots, root-major.
    ci: Vec<f64>,
    weights: Vec<f64>,
    root: usize,
    /// Whether the spans are [`df_cubic::K2Spans::averaged`].
    averaged: bool,
    calls: Vec<Call>,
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
    /// Each call's accumulator, `(3 n_atom)³`.
    got: Vec<Vec<f64>>,
    /// h_eff, the active ERIs, ppaa and papa at the point.
    integrals: [DeviceBuf<f64>; 4],
    /// F^I, F^A, F and the packed gradient at root I, then at the average.
    matrices: [[DeviceBuf<f64>; 4]; 2],
    /// γ and Γ at root I, then at the average.
    gamma: [DeviceBuf<f64>; 2],
    gamma2: [DeviceBuf<f64>; 2],
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    slab: Vec<f64>,
    spans: Option<(df_cubic::K2Spans, common::Tables)>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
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
        let (m, _, a) = s.orbitals;
        let calls = [
            df_cubic::k2_least(&s.dims, &s.aux, s.orbitals, 1),
            EriManager::active_space_least(&s.dims, (m, a), RING),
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
        let lr = ci_dim(s) * s.weights.len();
        let atoms = s.molecule.natoms() as usize;
        let orbitals = (m, nc, a);
        let sets = (&s.alpha, &s.beta);
        let spans = if s.averaged {
            df_cubic::K2Spans::averaged(
                (&mut Layout::new(), &mut Layout::new()),
                (&s.dims, atoms),
                orbitals,
                sets,
                (&s.weights, s.root),
                1,
            )?
        } else {
            df_cubic::K2Spans::new((&s.dims, atoms), orbitals, sets, 1)?
        };
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(spans.bytes().0);
        let _: Span<u8> = pinned.span(spans.bytes().1);
        let tables = common::Tables::new(&mut device, &s.dims, sets, (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(Probe {
            got: Vec::new(),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [0, 1].map(|_| [m * m, m * m, m * m, count].map(dev)),
            gamma: [a * a; 2].map(dev),
            gamma2: [a.pow(4); 2].map(dev),
            fock_scratch: dev(fock::scratch_len(n, m, a)),
            rdm_scratch: dev(rdm::scratch_len(a, ci_dim(s))),
            slab: vec![f64::NAN; q * a * m],
            spans: Some((spans, tables)),
            c: dev(n * m),
            h: dev(n * n),
            roots: dev(lr),
            staging: Some(budget.pinned(
                0,
                [n * m, n * n, lr, a.pow(4)].into_iter().max().unwrap_or(0),
            )),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the two points, then the calls")]
    fn compute(
        out: &mut Probe,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (spans, tables) = out.spans.take().expect("laid out once");
        let mut tenants = spans.carve(lease);
        let tables = tables.carve(lease, (&s.alpha, &s.beta));
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.orbitals;
        let lr = ci_dim(s) * s.weights.len();
        let n3 = 3 * s.molecule.natoms() as usize;
        let eri = view.read(EriS);
        let manager = &eri.manager;
        let fit = (part(&eri.metric, 0, q * q), part(&eri.m1, 0, 3 * q * q));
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
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.c, &mut out.c, staging)?;
        staging = upload(held, &s.ci, &mut out.roots, staging)?;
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
        // Root I's RDMs and Fock at its one-hot weights, then the average's.
        let count = Pairs::new(m, nc, a)?.count();
        let mut one_hot = vec![0.0; s.weights.len()];
        one_hot[s.root] = 1.0;
        let mut host = Vec::new();
        let mut built = Vec::new();
        for ((weights, matrices), (gamma, gamma2)) in [&one_hot, &s.weights]
            .into_iter()
            .zip(&mut out.matrices)
            .zip(out.gamma.iter_mut().zip(&mut out.gamma2))
        {
            rdm::rdm12(
                held.gpu(0),
                (&sets.0, &sets.1),
                CiLayout::Full,
                weights,
                &part(&out.roots, 0, lr),
                &mut part_mut(gamma, 0, a * a),
                &mut part_mut(gamma2, 0, a.pow(4)),
                &mut out.rdm_scratch,
            )?;
            let [inactive, active, generalized, gradient] = matrices;
            let mut fock_at = Matrices {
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
                (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4))),
                (&mut out.fock_scratch, staging),
                &mut fock_at,
            )?;
            staging = held
                .gpu(0)
                .stream()
                .download(back, &part(gamma, 0, a * a))?
                .sync()?;
            let g1 = staging[..a * a].to_vec();
            staging = held
                .gpu(0)
                .stream()
                .download(staging, &part(gamma2, 0, a.pow(4)))?
                .sync()?;
            host.push((g1, staging[..a.pow(4)].to_vec()));
            built.push((fock_at, (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4)))));
        }
        out.staging = Some(staging);
        let point_at = |k: usize, weights| Point {
            c: part(&out.c, 0, n * m),
            h: part(&out.h, 0, n * n),
            fock: &built[k].0,
            integrals: (
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            rdms: built[k].1,
            roots: part(&out.roots, 0, lr),
            weights,
        };
        let (point, average) = (point_at(0, &one_hot), point_at(1, &s.weights));
        let size = s.calls[0].lambda.len() / n3;
        let z = vec![0.0; size];
        for call in &s.calls {
            let input = df_cubic::K2Inputs {
                basis: (&s.basis, &s.aux),
                charges: &charges,
                point: &point,
                active: (e_core, &into),
                rdms: (&host[0].0, &host[0].1),
                fit,
                first: (&sx, &hx),
                lambda: &call.lambda,
            };
            let mut got = vec![0.0; n3.pow(3)];
            let started = Instant::now();
            let guards = (&mut tenants, &mut response, (&sets.0, &sets.1));
            if s.averaged {
                let average = df_cubic::K2Average {
                    point: &average,
                    rdms: (&host[1].0, &host[1].1),
                    z: &z,
                    zx: &call.zx,
                };
                df_cubic::k2_averaged(
                    manager,
                    &s.dims,
                    held,
                    guards,
                    &input,
                    &average,
                    0..1,
                    &mut got,
                )?;
            } else {
                df_cubic::k2(manager, &s.dims, held, guards, &input, 0..1, &mut got)?;
            }
            println!("k2 over z = 0: {:.2} s", started.elapsed().as_secs_f64());
            out.got.push(got);
        }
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

/// The harness's case `name`, then its point's.
fn cases(name: &str) -> (serde_json::Value, serde_json::Value) {
    let harness = json("casscf_cubic.json");
    let case = (harness["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case")
        .clone();
    let doc = json("casscf_hessian.json");
    let point = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == case["point"]["case"])
        .expect("the point")
        .clone();
    (case, point)
}

/// The harness's (orb, ci, theta) of `columns` vectors in the operator's
/// layout at `weights`: the packed pairs, each root's d, then Θ_sr for
/// each pair r < s rotating at `weights`.
fn pack(
    (orb, ci, theta): (&[f64], &[f64], &[f64]),
    (m, nc, a): (usize, usize, usize),
    dim: usize,
    weights: &[f64],
    columns: usize,
) -> Vec<f64> {
    let o = nc + a;
    let r = weights.len();
    let mut out = Vec::new();
    for col in 0..columns {
        let k = &orb[col * m * m..][..m * m];
        for q in 0..o {
            for p in (if q < nc { nc } else { o })..m {
                out.push(k[p + m * q]);
            }
        }
        out.extend_from_slice(&ci[col * dim * r..][..dim * r]);
        let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
        for ((low, high), rotates) in pairs.zip(rotating_pairs(weights)) {
            if rotates {
                out.push(theta[col * r * r + high + r * low]);
            }
        }
    }
    out
}

/// The case's point, its vectors by `calls` (from the case and the point's
/// sizes), on gpu0, budgeted and run with spans `averaged`.
#[allow(
    clippy::too_many_lines,
    reason = "the point, its integrals and the plan"
)]
fn run(
    (case, point): (&serde_json::Value, &serde_json::Value),
    averaged: bool,
    calls: impl FnOnce(&dyn Fn(&str, usize) -> Vec<f64>, usize) -> Vec<Call>,
) -> Plan<Run> {
    assert_eq!(point["basis"], "6-31g");
    assert_eq!(point["aux_basis"], "cc-pvdz-jkfit");
    let weights = floats(&case["weights"]);
    let root = case["root"].as_u64().expect("the root") as usize;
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
    let n3 = 3 * molecule.natoms() as usize;
    // A vector set of the case's (`lambda`, `zx`, `random`) packed, its
    // first `columns` columns.
    let packed = |set: &str, columns: usize| {
        let array = |key: &str| {
            let holder = if set == "random" { "inputs" } else { "vectors" };
            case[holder][format!("{set}_{key}")]
                .as_str()
                .map(read)
                .unwrap_or_default()
        };
        pack(
            (&array("orb"), &array("ci"), &array("theta")),
            (m, nc, a),
            dim,
            &weights,
            columns,
        )
    };
    let calls = calls(&packed, n3);
    let metric_packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = metric_packed[p * (p + 1) / 2 + r];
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
            ci: file("ci")[..dim * weights.len()].to_vec(),
            weights,
            root,
            averaged,
            calls,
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

/// `e^xy[𝔡^0]` from a call over z = 0 (the module's counts), `(3 n_atom)²`.
fn unsplit(group: &[f64], n3: usize) -> Vec<f64> {
    (0..n3 * n3)
        .map(|i| {
            let (x, y) = (i / n3, i % n3);
            let times = 1.0 + f64::from(u8::from(x == 0)) + f64::from(u8::from(y == 0));
            group[(x * n3 + y) * n3] / times
        })
        .collect()
}

/// The harness's g_xy_a_root and g_xy_a_sa, one plan of three calls.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn k2_first_order_values_are_the_harness_g_xy_a() {
    let (case, point) = cases("h2o_631g_sa2_unequal");
    let plan = run((&case, &point), true, |packed, n3| {
        let a = packed("random", 1);
        let mut along = vec![0.0; n3 * a.len()];
        along[..a.len()].copy_from_slice(&a);
        let zero = vec![0.0; along.len()];
        vec![
            Call {
                lambda: zero.clone(),
                zx: zero.clone(),
            },
            Call {
                lambda: along.clone(),
                zx: zero.clone(),
            },
            Call {
                lambda: zero,
                zx: along,
            },
        ]
    });
    let got = &plan.output(ProbeS).got;
    let n3 = (1..)
        .find(|n: &usize| n.pow(3) >= got[0].len())
        .expect("a cube");
    let base = unsplit(&got[0], n3);
    for (key, call) in [("g_xy_a_root", 1), ("g_xy_a_sa", 2)] {
        let entry = &case["arrays"][key];
        let want = read(entry["file"].as_str().expect("the array's file"));
        let value: Vec<f64> = (unsplit(&got[call], n3).iter().zip(&base))
            .map(|(v, b)| v - b)
            .collect();
        // The array is [x][y] in Fortran order; it is symmetric.
        let top = largest(&want);
        let bar = 2.0 * entry["error_bar"].as_f64().expect("the error bar")
            + f64::EPSILON * METRIC_CONDITION * top;
        let fd = off(&value, &want);
        println!("k2 vs {key}: off {fd:.2e} of max {top:.3e} (bar {bar:.2e})");
        assert!(top > 0.0 && fd <= bar, "{key}: off by {fd:e}");
    }
}

/// Path agreement: one root at weight 1, the averaged spans' z^x = λ
/// against the state-specific λ.
///
/// Slow (`docs/testing.md`, "Slow cases"): both paths' runs;
/// `k2_first_order_values_are_the_harness_g_xy_a` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn k2_at_one_root_is_the_state_specific() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    let (case, point) = cases("h2o_631g");
    let lambda = |packed: &dyn Fn(&str, usize) -> Vec<f64>, n3| packed("lambda", n3);
    let state_specific = run((&case, &point), false, |packed, n3| {
        let lambda = lambda(packed, n3);
        vec![Call {
            zx: vec![0.0; lambda.len()],
            lambda,
        }]
    });
    let averaged = run((&case, &point), true, |packed, n3| {
        let zx = lambda(packed, n3);
        vec![Call {
            lambda: vec![0.0; zx.len()],
            zx,
        }]
    });
    let (want, got) = (
        &state_specific.output(ProbeS).got[0],
        &averaged.output(ProbeS).got[0],
    );
    let top = largest(want);
    let fd = off(got, want);
    println!("averaged at one root vs state-specific: off {fd:.2e} of max {top:.3e}");
    assert!(
        top > 0.0 && fd <= PATH_BAR * top,
        "path agreement: off by {fd:e}"
    );
}
