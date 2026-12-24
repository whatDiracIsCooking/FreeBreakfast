//! `fb_mcscf::df_cubic::k2_averaged` at a nonzero z (tier 4): k = 2 at a
//! state average's root with the gradient's multiplier z, z^x and λ^x
//! loaded, so the run holds the second-order values ∂_λ 𝔡_z·λ^z and
//! 𝔡_z ∘ τ^z beside the first-order ones, on `casscf_cubic.json`'s
//! `h2o_631g_sa2_unequal` (`casscf_hessian.json`'s stretched water, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, two roots at weights (0.7,
//! 0.3), root 1): its orbitals (rows into the tree's AO order,
//! `pyscf_rows`), roots and converged λ, z and z^x, never solved.
//!
//! **Check (a)**: the group against the harness's `e2`, `Σ_(xy|z)
//! e^xy[𝔡^z]` at the converged point, within twice its committed
//! `error_bar` plus the fit's rounding ε κ(M) max|e2|, κ(M) = 2e6 for the
//! JKFIT metric (`docs/casscf_cubic.md`, "The bars"). An entry (x, y, z)
//! sums the three splits, so runs over a set of coordinates give every
//! entry whose three indices are in the set. The gate's case takes z = 2,
//! oxygen's z, and its one entry (2, 2, 2); the slow cases z = 2 and 4,
//! oxygen's z and the first hydrogen's y, the `2³` entries over them, and
//! every coordinate and the whole tensor ("Slow cases"), about eight
//! active-space builds and Fock walks a coordinate. Each case over a set
//! also runs at z = 0 for the z terms' share of its entries, which the
//! check would miss were the values not built: printed, and at the gate's
//! one entry held past the check's bar, so the check sees them.
//!
//! Path agreement at one root of weight 1 is
//! `df_cubic_k2_sa_device.rs`'s, which runs `k2_averaged` through the
//! same body at z = 0.
//!
//! Measured on the A100 (CUDA): over z = 2 and 4 within 5.6e-11 of the
//! entries' largest 0.51 (bar 1.3e-7), the z terms 1.9e-2 of them; 2.3 s a
//! coordinate at a nonzero z, 0.5 s at z = 0, 5.9 s the case. The whole
//! tensor within 1.3e-10 (bar 1.3e-7), 20 s. On the GH200 (CUDA), warm:
//! at (2, 2, 2) within 5.5e-11 (bar 1.3e-7), the z terms 8.0e-3 of 0.52,
//! 2.1 s the case; over z = 2 and 4, 4.0 s; the whole tensor 14.6 s.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::ops::Range;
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

/// One call of `k2_averaged` over the coordinates `runs`: λ^x and z^x, a
/// column a coordinate, and z, one column.
struct Call {
    lambda: Vec<f64>,
    zx: Vec<f64>,
    z: Vec<f64>,
    runs: Vec<Range<usize>>,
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
        let spans = df_cubic::K2Spans::averaged(
            (&mut Layout::new(), &mut Layout::new()),
            (&s.dims, atoms),
            orbitals,
            sets,
            (&s.weights, s.root),
            1,
        )?;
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
            let average = df_cubic::K2Average {
                point: &average,
                rdms: (&host[1].0, &host[1].1),
                z: &call.z,
                zx: &call.zx,
            };
            let mut got = vec![0.0; n3.pow(3)];
            for run in &call.runs {
                let started = Instant::now();
                df_cubic::k2_averaged(
                    manager,
                    &s.dims,
                    held,
                    (&mut tenants, &mut response, (&sets.0, &sets.1)),
                    &input,
                    &average,
                    run.clone(),
                    &mut got,
                )?;
                println!(
                    "k2 over z = {run:?}: {:.2} s",
                    started.elapsed().as_secs_f64()
                );
            }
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
/// sizes), on gpu0, budgeted and run.
#[allow(
    clippy::too_many_lines,
    reason = "the point, its integrals and the plan"
)]
fn run(
    (case, point): (&serde_json::Value, &serde_json::Value),
    calls: impl FnOnce(Packed<'_>, usize) -> Vec<Call>,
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

/// The largest difference of `got` and `want` over the entries whose three
/// indices are in `set`, and `want`'s largest there.
fn off_over(got: &[f64], want: &[f64], set: &[usize], n3: usize) -> (f64, f64) {
    let mut out = (0.0_f64, 0.0_f64);
    for &x in set {
        for &y in set {
            for &z in set {
                let at = (x * n3 + y) * n3 + z;
                out = (
                    out.0.max((got[at] - want[at]).abs()),
                    out.1.max(want[at].abs()),
                );
            }
        }
    }
    out
}

/// What [`run`] asks of the case: its packed vectors by set and columns.
type Packed<'a> = &'a dyn Fn(&str, usize) -> Vec<f64>;

/// The case's converged λ^x, z^x and z, over `runs`; `with_z` false sets
/// z to zero.
fn converged(runs: Vec<Range<usize>>, with_z: bool) -> impl FnOnce(Packed<'_>, usize) -> Vec<Call> {
    move |packed, n3| {
        let z = packed("z", 1);
        vec![Call {
            lambda: packed("lambda", n3),
            zx: packed("zx", n3),
            z: if with_z { z } else { vec![0.0; z.len()] },
            runs,
        }]
    }
}

/// Check (a) over `set`, the entries of `e2` whose indices are in it;
/// the check's bar.
fn check(got: &[f64], case: &serde_json::Value, set: &[usize]) -> f64 {
    let entry = &case["arrays"]["e2"];
    let want = read(entry["file"].as_str().expect("the array's file"));
    let n3 = (1..)
        .find(|n: &usize| n.pow(3) >= want.len())
        .expect("a cube");
    // The array is [x][y][z] in Fortran order; it is symmetric.
    let bar = 2.0 * entry["error_bar"].as_f64().expect("the error bar")
        + f64::EPSILON * METRIC_CONDITION * largest(&want);
    let (fd, top) = off_over(got, &want, set, n3);
    println!("k2 vs e2 over {set:?}: off {fd:.2e} of max {top:.3e} (bar {bar:.2e})");
    assert!(top > 0.0 && fd <= bar, "e2 over {set:?}: off by {fd:e}");
    bar
}

/// Check (a) over `set`, a run a coordinate, and the z terms' share of
/// its entries and the check's bar.
fn over(set: &[usize]) -> (f64, f64) {
    let (case, point) = cases("h2o_631g_sa2_unequal");
    let runs = || set.iter().map(|&z| z..z + 1).collect::<Vec<_>>();
    let plan = run((&case, &point), |packed, n3| {
        let mut calls = converged(runs(), true)(packed, n3);
        calls.extend(converged(runs(), false)(packed, n3));
        calls
    });
    let got = &plan.output(ProbeS).got;
    let bar = check(&got[0], &case, set);
    let n3 = (1..)
        .find(|n: &usize| n.pow(3) >= got[0].len())
        .expect("a cube");
    let (share, top) = off_over(&got[0], &got[1], set, n3);
    println!("the z terms' share over {set:?}: {share:.3e} of max {top:.3e}");
    (share, bar)
}

/// Check (a) at the gate: z = 2, oxygen's, its one entry, and the z
/// terms' share of it past the check's bar.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn k2_at_a_nonzero_z_is_the_harness_e2_at_oxygens_z() {
    let (share, bar) = over(&[2]);
    assert!(share > bar, "the z terms' share {share:e} within the bar");
}

/// Check (a) over z = 2 and 4, two atoms', and the z terms' share; slow
/// ("Slow cases"): two coordinates at a nonzero z.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn k2_at_a_nonzero_z_is_the_harness_e2_over_two_atoms() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    over(&[2, 4]);
}

/// Check (a) over every coordinate: the whole tensor, slow ("Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn k2_at_a_nonzero_z_is_the_harness_e2() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    let (case, point) = cases("h2o_631g_sa2_unequal");
    let n3 = 9;
    let plan = run(
        (&case, &point),
        converged(std::iter::once(0..n3).collect(), true),
    );
    let set: Vec<usize> = (0..n3).collect();
    check(&plan.output(ProbeS).got[0], &case, &set);
}
