//! `fb_mcscf::df_cubic::response_averaged` (tier 4, `docs/casscf_cubic.md`,
//! "A state average's root", "The bars"): `casscf_cubic_response`'s groups
//! k = 2, 1 and 0 at root I of a state average at fixed weights,
//! composed over `k2_averaged`, `k1` and `k0`, on the CASSCF cubic's
//! harness (`casscf_cubic.json`, `tools/emit/casscf_cubic_prototype.py`):
//! `casscf_hessian.json`'s stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4)
//! over 3 core orbitals, at each case's committed orbitals and CI (rows
//! into the tree's AO order, `pyscf_rows`) and the harness's converged λ^x,
//! z and z^x, loaded and never solved. One step builds the manager's B; a
//! second forms the point and runs the body.
//!
//! - **Path agreement**, slow ("Slow cases"): `h2o_631g` root 0 as an
//!   average of one root at weight 1, z = z^x = 0, through `response_averaged`, equals
//!   the state-specific `response`, each group within 1e-10 of the largest
//!   element of the three (`docs/testing.md`, "Acceptance criteria").
//! - **Check (a)**, slow ("Slow cases"): `h2o_631g_sa2_unequal`, root 1 at
//!   (0.7, 0.3), against the harness's `e2`, `e1` and `e0`, each within
//!   twice the array's error bar plus the fit's rounding ε κ(M) max|e|,
//!   κ(M) = 2e6 for the JKFIT metric (`cubic_explicit_device.rs`). k = 2 at
//!   a nonzero z holds about eight active-space builds and Fock walks a
//!   coordinate.
//! - **Check (a) at an equal-weight block**, slow: `h2o_631g_sa2` root 1
//!   at (0.5, 0.5) and `h2o_631g_sa3_mixed` root 0 at (0.4, 0.4, 0.2),
//!   the block's ℍ^x and φ^x the harness's `block_h_x` and `phi_x`: e2
//!   against `e2 + elim_second`, e1 against `e1 + elim_block +
//!   elim_diagonal` and e0 against `e0`, each within the sum of twice its
//!   arrays' error bars plus the fit's rounding. The control (rule row
//!   "Equal weights without eq. elim's terms"): at (0.5, 0.5), with ℍ^x
//!   and φ^x zero, the groups' sum misses the harness's by more than ten
//!   times its bar; and at both points eq. elim's own arrays sum past
//!   eleven times it, so groups within the bar of the harness's e2, e1 and
//!   e0 alone miss by more than ten.
//!
//! Measured on the A100 (CUDA): path agreement within 4.7e-14 of the
//! groups' largest 0.30, 2.3 s state-specific and 7.2 s averaged; check
//! (a) within 1.3e-10 (e2, bar 1.3e-7), 1.9e-11 (e1, bar 4.2e-9) and
//! 7.6e-10 (e0, bar 1.3e-7), 19 s. At the blocks, (0.5, 0.5) within
//! 1.2e-10 (e2, bar 7.6e-8), 2.6e-11 (e1, bar 1.1e-8) and 7.8e-10 (e0,
//! bar 6.6e-8), and (0.4, 0.4, 0.2) within 3.1e-10, 6.8e-11 and 1.1e-7
//! (bars 4.2e-7, 6.5e-8, 4.3e-6); without eq. elim 7.7e-2 and 8.9e-2 off,
//! the harness's own misses; 21 s a run, three runs.
//!
//! The total with k = 3 and the directional reference are the steps':
//! the body is `casscf_cubic_response`'s alone.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use common::pyscf_rows;
use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::{max_abs, unpack_lower};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf, Span,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::testing::{self, upload_at};
use fb_integrals::df_eri::{ActiveSpaceInto, Bases, EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{self, Point};
use fb_mcscf::df_cubic::{self, ResponseSpans};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{exy, hessian_explicit, sa_terms};

use crate::common;

/// κ(M), the JKFIT metric's condition number the fit's rounding carries.
const METRIC_CONDITION: f64 = 2e6;
/// The ring of the manager's passes.
const RING: usize = 2;

fn data() -> PathBuf {
    fb_mcscf::testing::data_dir()
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

/// The body's vectors: λ^x and z^x, a column a coordinate, and z, one
/// column, in the operator's layout at the weights; at an equal-weight
/// block holding the root, its ℍ^x and φ^x in `Block`'s layouts.
struct Vectors {
    lambda: Vec<f64>,
    zx: Vec<f64>,
    z: Vec<f64>,
    block: Option<(Vec<f64>, Vec<f64>)>,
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
    sets: (StringSet, StringSet),
    /// C, the tree's AO rows.
    c: Vec<f64>,
    /// The roots, root-major.
    ci: Vec<f64>,
    weights: Vec<f64>,
    root: usize,
    /// Whether the run is `response_averaged`'s, else `response`'s.
    averaged: bool,
    vectors: Vectors,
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
            _: &WriteScratch<'_>,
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
        staging = upload_at(held.gpu(0).stream(), &s.metric, &mut out.metric, 0, staging)?;
        let mut m1 = vec![0.0; 3 * s.dims.n_aux * s.dims.n_aux];
        metric_derivative_into(&s.aux, &mut m1);
        staging = upload_at(held.gpu(0).stream(), &m1, &mut out.m1, 0, staging)?;
        out.staging = Some(staging);
        out.manager.build(
            &s.dims,
            Bases::new(&s.basis, &s.aux),
            std::slice::from_ref(&out.metric),
            held,
            streams,
            scratch,
        )
    }

    no_files!();
}

fn ci_dim(s: &Shared) -> usize {
    s.sets.0.count() * s.sets.1.count()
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
    /// e2, e1 and e0, `(3 n_atom)³` each.
    got: [Vec<f64>; 3],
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
    spans: Option<(ResponseSpans, common::Tables)>,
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
            df_cubic::response_least(&s.dims, &s.aux, s.orbitals, 1),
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
        let sets = (&s.sets.0, &s.sets.1);
        let spans = if s.averaged {
            ResponseSpans::averaged(
                (&mut Layout::new(), &mut Layout::new()),
                (&s.dims, atoms),
                orbitals,
                &s.sets,
                (&s.weights, s.root),
                atoms,
            )?
        } else {
            ResponseSpans::new((&s.dims, atoms), orbitals, &s.sets, atoms)?
        };
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(spans.bytes().0);
        let _: Span<u8> = pinned.span(spans.bytes().1);
        let tables = common::Tables::new(&mut device, &s.dims, sets, (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.sets.0).max(DeviceStringSet::staging_len(&s.sets.1));
        lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        Ok(Probe {
            got: [0; 3].map(|_| Vec::new()),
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

    #[expect(clippy::too_many_lines, reason = "the two points, then the calls")]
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
        let tables = tables.carve(lease, (&s.sets.0, &s.sets.1));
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
        for (device, set) in [(&mut sets.0, &s.sets.0), (&mut sets.1, &s.sets.1)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload_at(held.gpu(0).stream(), &s.h, &mut out.h, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), &s.c, &mut out.c, 0, staging)?;
        staging = upload_at(held.gpu(0).stream(), &s.ci, &mut out.roots, 0, staging)?;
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
        let v = &s.vectors;
        let input = df_cubic::K2Inputs {
            basis: (&s.basis, &s.aux),
            charges: &charges,
            point: &point,
            active: (e_core, &into),
            rdms: (&host[0].0, &host[0].1),
            fit,
            first: (&sx, &hx),
            lambda: &v.lambda,
        };
        let average = df_cubic::K2Average {
            point: &average,
            rdms: (&host[1].0, &host[1].1),
            z: &v.z,
            zx: &v.zx,
        };
        let mut got = [0; 3].map(|_| vec![0.0; n3.pow(3)]);
        let [e2, e1, e0] = &mut got;
        let groups = [&mut e2[..], &mut e1[..], &mut e0[..]];
        let started = Instant::now();
        let body = (&mut tenants, &mut response, (&sets.0, &sets.1));
        if s.averaged {
            // ℍ^xy_Is's rows, `cubic_rotation_device.rs`' to check.
            let mut rows = vec![
                0.0;
                v.block
                    .as_ref()
                    .map_or(0, |(c, _)| c.len() / s.weights.len() * n3)
            ];
            let block =
                (v.block.as_ref()).map(|(coupling, phi)| (&coupling[..], &phi[..], &mut rows[..]));
            let terms = (&input, &average, block);
            df_cubic::response_averaged(manager, &s.dims, held, body, terms, groups)?;
        } else {
            df_cubic::response(manager, &s.dims, held, body, &input, groups)?;
        }
        println!(
            "response (averaged {}): {:.2} s",
            s.averaged,
            started.elapsed().as_secs_f64()
        );
        out.got = got;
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

/// The case's point at `weights` (the case's when `None`) and its
/// vectors by `vectors` (from the case and the point's sizes), on gpu0,
/// budgeted and run through `response_averaged` when `averaged`.
fn run(
    (case, point): (&serde_json::Value, &serde_json::Value),
    (weights, averaged): (Option<Vec<f64>>, bool),
    vectors: impl FnOnce(Packed<'_>, usize) -> Vectors,
) -> Plan<Run> {
    assert_eq!(point["basis"], "6-31g");
    assert_eq!(point["aux_basis"], "cc-pvdz-jkfit");
    let weights = weights.unwrap_or_else(|| floats(&case["weights"]));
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
    let vectors = vectors(&packed, n3);
    let mut metric = fb_integrals_host::df_metric::metric(&aux);
    metric.resize(q * q, 0.0);
    unpack_lower(q, &mut metric);
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h: Vec<f64> = kinetic.iter().zip(&potential).map(|(t, v)| t + v).collect();
    h.resize(n * n, 0.0);
    unpack_lower(n, &mut h);
    let e_nuc = nuclear_repulsion_energy(&molecule);
    let sets = (
        StringSet::new(a, electrons[0] as usize).unwrap(),
        StringSet::new(a, electrons[1] as usize).unwrap(),
    );
    let devices = [0];
    let bus = Arc::new(Run {
        ledger: testing::ledger(&devices).unwrap(),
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
            sets,
            c,
            ci: file("ci")[..dim * weights.len()].to_vec(),
            weights,
            root,
            averaged,
            vectors,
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

/// What [`run`] asks of the case: its packed vectors by set and columns.
type Packed<'a> = &'a dyn Fn(&str, usize) -> Vec<f64>;

/// The groups' names, `e2` to `e0`.
const GROUPS: [&str; 3] = ["e2", "e1", "e0"];

/// Path agreement: one root at weight 1 with z = z^x = 0 through
/// `response_averaged` is the state-specific `response`.
///
/// Slow (`docs/testing.md`, "Slow cases"): both paths' three groups;
/// `k2_first_order_values_are_the_harness_g_xy_a` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_root_at_weight_one_is_the_state_specific_response() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let (case, point) = cases("h2o_631g");
    let vectors = |packed: Packed<'_>, n3: usize| {
        let lambda = packed("lambda", n3);
        let size = lambda.len() / n3;
        Vectors {
            zx: vec![0.0; lambda.len()],
            z: vec![0.0; size],
            lambda,
            block: None,
        }
    };
    let one = Some(vec![1.0]);
    let plain = run((&case, &point), (one.clone(), false), vectors);
    let averaged = run((&case, &point), (one, true), vectors);
    let (plain, averaged) = (&plain.output(ProbeS).got, &averaged.output(ProbeS).got);
    let top = plain.iter().map(|g| max_abs(g)).fold(0.0_f64, f64::max);
    let bar = 1e-10 * top;
    for ((name, want), got) in GROUPS.iter().zip(plain).zip(averaged) {
        let off = want
            .iter()
            .zip(got)
            .fold(0.0_f64, |l, (w, g)| l.max((w - g).abs()));
        println!("{name}: averaged off {off:.2e} of the groups' max {top:.3e} (bar {bar:.2e})");
        assert!(top > 0.0 && off <= bar, "{name}: off by {off:e}");
    }
}

/// Check (a): the groups at the state average's converged point against
/// the harness's, slow ("Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_average_roots_groups_are_the_harness_e2_e1_and_e0() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let (case, point) = cases("h2o_631g_sa2_unequal");
    let plan = run((&case, &point), (None, true), |packed, n3| Vectors {
        lambda: packed("lambda", n3),
        zx: packed("zx", n3),
        z: packed("z", 1),
        block: None,
    });
    for (name, got) in GROUPS.iter().zip(&plan.output(ProbeS).got) {
        let entry = &case["arrays"][*name];
        let want = read(entry["file"].as_str().expect("the array's file"));
        // The array is [x][y][z] in Fortran order; it is symmetric.
        let bar = 2.0 * entry["error_bar"].as_f64().expect("the error bar")
            + f64::EPSILON * METRIC_CONDITION * max_abs(&want);
        let off = want
            .iter()
            .zip(got)
            .fold(0.0_f64, |l, (w, g)| l.max((w - g).abs()));
        println!(
            "{name}: off {off:.2e} of max {:.3e} (bar {bar:.2e})",
            max_abs(&want)
        );
        assert!(max_abs(&want) > 0.0 && off <= bar, "{name}: off by {off:e}");
    }
}

/// The harness's ℍ^x (`block_h_x`, [s][s′][x] over the block) and φ^x
/// (`phi_x`, [s][x] over its other roots), Fortran order, into `Block`'s
/// layouts over every root; zero when `zero`, eq. elim's terms then
/// nothing.
fn block(case: &serde_json::Value, n3: usize, zero: bool) -> (Vec<f64>, Vec<f64>) {
    let index = |v: &serde_json::Value| v.as_u64().expect("an index") as usize;
    let (r, root) = (
        case["weights"].as_array().expect("weights").len(),
        index(&case["root"]),
    );
    let block: Vec<usize> = (case["block"].as_array().expect("the block").iter())
        .map(index)
        .collect();
    let others: Vec<usize> = block.iter().copied().filter(|&s| s != root).collect();
    let array = |key: &str| read(case["arrays"][key]["file"].as_str().expect(key));
    let (hx, angles) = (array("block_h_x"), array("phi_x"));
    let (m, k) = (block.len(), others.len());
    let (mut coupling, mut phi) = (vec![0.0; r * r * n3], vec![0.0; r * r * n3]);
    if !zero {
        for x in 0..n3 {
            for (j, &t) in block.iter().enumerate() {
                for (i, &s) in block.iter().enumerate() {
                    coupling[s + r * (t + r * x)] = hx[i + m * (j + m * x)];
                }
            }
            for (i, &s) in others.iter().enumerate() {
                phi[s + r * (root + r * x)] = angles[i + k * x];
            }
        }
    }
    (coupling, phi)
}

/// Each group's harness array and where eq. elim's terms join it: e2
/// with `elim_second`, e1 with `elim_block` and `elim_diagonal`.
const WITH_ELIM: [(&str, &[&str]); 3] = [
    ("e2", &["e2", "elim_second"]),
    ("e1", &["e1", "elim_block", "elim_diagonal"]),
    ("e0", &["e0"]),
];

/// Check (a) at an equal-weight block, and its control (rule row 156),
/// slow ("Slow cases"): at `h2o_631g_sa2` root 1 and `h2o_631g_sa3_mixed`
/// root 0, each group with eq. elim's terms within the sum of twice its
/// arrays' error bars plus the fit's rounding ε κ(M) max|e|; with the
/// block's ℍ^x and φ^x zero, at the first alone, the groups' sum misses the
/// harness's by more than ten times its bar, and at both eq. elim's arrays
/// sum past eleven times it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_equal_weight_blocks_groups_are_the_harness_with_eq_elim() {
    if fb_core::testing::fast_tests() {
        return;
    }
    for (name, control) in [("h2o_631g_sa2", true), ("h2o_631g_sa3_mixed", false)] {
        let (case, point) = cases(name);
        let at = |zero: bool| {
            let started = Instant::now();
            let plan = run((&case, &point), (None, true), |packed, n3| Vectors {
                lambda: packed("lambda", n3),
                zx: packed("zx", n3),
                z: packed("z", 1),
                block: Some(block(&case, n3, zero)),
            });
            println!(
                "{name} (elim {}): {:.1} s",
                !zero,
                started.elapsed().as_secs_f64()
            );
            plan
        };
        let plan = at(false);
        let got = plan.output(ProbeS).got.clone();
        let mut totals = (vec![0.0; got[0].len()], 0.0_f64);
        let mut elim = vec![0.0; got[0].len()];
        for ((group, keys), got) in WITH_ELIM.iter().zip(&got) {
            let mut want = vec![0.0; got.len()];
            let mut bar = 0.0;
            for key in *keys {
                let entry = &case["arrays"][*key];
                let array = read(entry["file"].as_str().expect("the array's file"));
                want.iter_mut().zip(&array).for_each(|(w, a)| *w += a);
                if key.starts_with("elim_") {
                    elim.iter_mut().zip(&array).for_each(|(e, a)| *e += a);
                }
                bar += 2.0 * entry["error_bar"].as_f64().expect("the error bar");
            }
            // The arrays are [x][y][z] in Fortran order; they are symmetric.
            bar += f64::EPSILON * METRIC_CONDITION * max_abs(&want);
            let off = want
                .iter()
                .zip(got)
                .fold(0.0_f64, |l, (w, g)| l.max((w - g).abs()));
            println!(
                "{name} {group} with eq. elim: off {off:.2e} of max {:.3e} (bar {bar:.2e})",
                max_abs(&want)
            );
            assert!(
                max_abs(&want) > 0.0 && off <= bar,
                "{name} {group}: off by {off:e}"
            );
            totals.0.iter_mut().zip(&want).for_each(|(t, w)| *t += w);
            totals.1 += bar;
        }
        drop(plan);
        let (want, bar) = totals;
        println!(
            "{name} eq. elim's terms sum to {:.2e} (bar {bar:.2e})",
            max_abs(&elim)
        );
        assert!(
            max_abs(&elim) > 11.0 * bar,
            "{name}: eq. elim's terms sum to only {:e}",
            max_abs(&elim)
        );
        if !control {
            continue;
        }
        let plan = at(true);
        let mut without = vec![0.0; want.len()];
        for got in &plan.output(ProbeS).got {
            without.iter_mut().zip(got).for_each(|(t, g)| *t += g);
        }
        let miss = want
            .iter()
            .zip(&without)
            .fold(0.0_f64, |l, (w, g)| l.max((w - g).abs()));
        println!(
            "{name} without eq. elim: the groups' sum misses by {miss:.2e} (bar {bar:.2e}, the \
             harness's check (a) miss {:.2e})",
            case["checks"]["without_elimination_miss"]
                .as_f64()
                .unwrap_or(f64::NAN)
        );
        assert!(
            miss > 10.0 * bar,
            "{name}: without eq. elim off by only {miss:e}"
        );
    }
}
