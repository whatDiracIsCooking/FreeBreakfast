//! `fb_mcscf::df_cubic::{k2_z, k1_z, k0_z}` (tier 4), the cubic's terms
//! that carry the multiplier at a caller's z and z^x with no root's own
//! term (`docs/nevpt2_cubic.md`, "One root, assembled";
//! `docs/casscf_cubic.md`, "A state average's root"), on
//! `casscf_cubic.json`'s `h2o_631g` (one root of weight 1, the
//! state-specific point) and `h2o_631g_sa2_unequal` (two roots at (0.7,
//! 0.3), root 1): `casscf_hessian.json`'s stretched water, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, its orbitals (rows into
//! the tree's AO order, `pyscf_rows`) and roots, and the harness's seeded
//! unit vectors a, b, c and ζ (`random_*`) as the caller's multipliers and
//! parameter columns. One step builds the manager's B; a second runs each
//! entry point at columns that leave one term in a known entry: λ^x zero
//! but at a few coordinates, z or z^x zero, and a sign of b or a flipped
//! where a term must be taken apart from one even in it.
//!
//! **Check (a)**, at the average's weights (`root` at one root, `sa` at
//! two), each within twice the array's committed `error_bar` plus the
//! fit's rounding ε κ(M) max|array|, κ(M) = 2e6 for the JKFIT metric
//! (`docs/casscf_cubic.md`, "The bars"):
//!
//! | Entry point | Columns | Entry | Array |
//! |---|---|---|---|
//! | `k1_z` | z = ζ, λ^0 = a, λ^1 = ±b | the difference at (0, 1, w) over 2 m_w | `t_z_zeta_a_b`, 𝒯^w(ζ, a, b) |
//! | `k1_z` | z^0 = a, λ^1 = b | (0, 1, w) over m_w | `a_z_b_a`, a·A^w b |
//! | `k0_z` | z = ζ, λ^0..2 = a, b, c | (0, 1, 2) | `q_zeta_abc`, 𝒬(ζ, a, b, c) |
//! | `k0_z` | z^2 = c, λ^0 = a, λ^1 = b | (0, 1, 2) | `t_abc`, 𝒯(a, b, c) |
//! | `k2_z` over z = 0 | z = ζ, λ^0 = ±a | the difference at (x, y, 0) over 2 n_xy | `a_xy_zeta_a`, (A^xy ζ)·a |
//! | `k2_z` over z = 0 | z^0 = a | (x, y, 0) over n_xy | `g_xy_a`, G^xy·a |
//!
//! m_w is 2 at w = 0, 1 and 1 past them, n_xy = 1 + [x = 0] + [y = 0]: the
//! splits of [`fb_mcscf::cubic::k2::split`] that land on the entry. The
//! sign flips take the bilinear term apart from what is even in b or a:
//! 𝒯^1(ζ, a, a) at (0, 1, 0), and k = 2's connection share 𝔡_ζ ∘ τ^0,
//! linear in ζ alone. The gate's case is the one root's table but its
//! (A^xy ζ)·a row, whose two `k2_z` calls at a nonzero z are 2.6 s of the
//! whole table's 4.2 s; the whole table, at one root and at two, is slow
//! ("Slow cases").
//!
//! Measured on the GH200 (CUDA): at one root 𝒯^w 1.5e-11 of 0.038 (bar
//! 2.0e-9), a·A^w b 1.7e-11 of 0.082 (bar 7.2e-11), 𝒬 4.3e-9 of 0.49
//! (bar 7.4e-8), 𝒯 1.1e-10 of 0.16 (bar 3.4e-9), (A^xy ζ)·a 4.1e-9 of
//! 0.10 (bar 1.7e-7), G^xy·a 2.9e-10 of 0.14 (bar 1.3e-8); at two roots
//! 8.2e-12, 1.7e-11 (bar 3.3e-11), 1.9e-9, 5.7e-11, 3.9e-9 and 1.5e-10,
//! each under its bar. Warm, the gate's case 1.5 s, the whole table 4.1 s
//! at one root and 4.3 s at two.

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
use fb_mcscf::df_cubic::{self, K10Inputs, K10Spans};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{exy, hessian_explicit, sa_terms};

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

/// The entry point a call runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Group {
    K2,
    K1,
    K0,
}

/// One call of an entry point at λ^x and z^x, a column a coordinate, and
/// z, one column; `k2_z` over coordinate 0 alone.
struct Call {
    group: Group,
    lambda: Vec<f64>,
    zx: Vec<f64>,
    z: Vec<f64>,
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
    spans: Option<(df_cubic::K2Spans, K10Spans, common::Tables)>,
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
            df_cubic::k10_least(&s.dims, &s.aux, m),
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
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let spans = df_cubic::K2Spans::averaged(
            (&mut device, &mut pinned),
            (&s.dims, atoms),
            orbitals,
            sets,
            (&s.weights, s.root),
            1,
        )?;
        let k10 = K10Spans::new(
            (&mut device, &mut pinned),
            (&s.dims, atoms),
            orbitals,
            &(s.alpha.clone(), s.beta.clone()),
            atoms,
            Some((&s.weights, s.root)),
        )?;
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
            spans: Some((spans, k10, tables)),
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
        let (spans, k10, tables) = out.spans.take().expect("laid out once");
        let mut tenants = spans.carve(lease);
        let mut k10 = k10.carve(lease);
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
            let mut got = vec![0.0; n3.pow(3)];
            let started = Instant::now();
            if call.group == Group::K2 {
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
                df_cubic::k2_z(
                    manager,
                    &s.dims,
                    held,
                    (&mut tenants, &mut response, (&sets.0, &sets.1)),
                    &input,
                    &average,
                    0..1,
                    &mut got,
                )?;
            } else {
                let input = K10Inputs {
                    basis: (&s.basis, &s.aux),
                    h_c: (part(&out.h, 0, n * n), part(&out.c, 0, n * m)),
                    roots: part(&out.roots, 0, lr),
                    first: (&sx, &hx),
                    m1: fit.1,
                    lambda: &call.lambda,
                    z: Some((&call.z, &call.zx)),
                };
                let entry = if call.group == Group::K1 {
                    df_cubic::k1_z
                } else {
                    df_cubic::k0_z
                };
                entry(
                    manager,
                    &s.dims,
                    held,
                    (&mut k10, (&sets.0, &sets.1)),
                    &input,
                    &mut got,
                )?;
            }
            println!("a call: {:.2} s", started.elapsed().as_secs_f64());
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
    calls: impl FnOnce(&[f64], usize) -> Vec<Call>,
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
    // The harness's seeded a, b, c and ζ, packed side by side.
    let array = |key: &str| {
        case["inputs"][format!("random_{key}")]
            .as_str()
            .map(read)
            .unwrap_or_default()
    };
    let random = pack(
        (&array("orb"), &array("ci"), &array("theta")),
        (m, nc, a),
        dim,
        &weights,
        4,
    );
    let calls = calls(&random, n3);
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

/// The calls of check (a) (the module's table) at the random columns a,
/// b, c and ζ, side by side; with `a_xy` false, not (A^xy ζ)·a's two.
fn calls(random: &[f64], n3: usize, a_xy: bool) -> Vec<Call> {
    let size = random.len() / 4;
    let column = |k: usize, sign: f64| -> Vec<f64> {
        random[k * size..(k + 1) * size]
            .iter()
            .map(|v| sign * v)
            .collect()
    };
    // n3 columns, the given ones at their coordinates and zero elsewhere.
    let columns = |at: &[(usize, Vec<f64>)]| {
        let mut out = vec![0.0; n3 * size];
        for (x, v) in at {
            out[x * size..(x + 1) * size].copy_from_slice(v);
        }
        out
    };
    let (a, b, c, zeta) = (
        column(0, 1.0),
        column(1, 1.0),
        column(2, 1.0),
        column(3, 1.0),
    );
    let zero = vec![0.0; size];
    let call = |group, lambda: &[(usize, Vec<f64>)], zx: &[(usize, Vec<f64>)], z: &[f64]| Call {
        group,
        lambda: columns(lambda),
        zx: columns(zx),
        z: z.to_vec(),
    };
    let mut calls = vec![
        call(Group::K1, &[(0, a.clone()), (1, b.clone())], &[], &zeta),
        call(
            Group::K1,
            &[(0, a.clone()), (1, column(1, -1.0))],
            &[],
            &zeta,
        ),
        call(Group::K1, &[(1, b.clone())], &[(0, a.clone())], &zero),
        call(
            Group::K0,
            &[(0, a.clone()), (1, b.clone()), (2, c.clone())],
            &[],
            &zeta,
        ),
        call(Group::K0, &[(0, a.clone()), (1, b)], &[(2, c)], &zero),
    ];
    if a_xy {
        calls.push(call(Group::K2, &[(0, a.clone())], &[], &zeta));
        calls.push(call(Group::K2, &[(0, column(0, -1.0))], &[], &zeta));
    }
    calls.push(call(Group::K2, &[], &[(0, a)], &zero));
    calls
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// One comparison of check (a): ours against the array `key` at the
/// average's weight set, printed and held to its bar.
fn hold(case: &serde_json::Value, key: &str, ours: &[f64]) {
    let set = if floats(&case["weights"]).len() > 1 {
        "sa"
    } else {
        "root"
    };
    let entry = &case["arrays"][format!("{key}_{set}")];
    let want = match entry["file"].as_str() {
        Some(file) => read(file),
        None => vec![entry["value"].as_f64().expect("a value")],
    };
    let bar = 2.0 * entry["error_bar"].as_f64().expect("the error bar")
        + f64::EPSILON * METRIC_CONDITION * largest(&want);
    let off = (ours.iter().zip(&want)).fold(0.0_f64, |g, (o, w)| g.max((o - w).abs()));
    let top = largest(&want);
    println!(
        "{} {key}_{set}: off {off:.2e} of max {top:.3e} (bar {bar:.2e})",
        case["name"]
    );
    assert!(
        ours.len() == want.len() && top > 0.0 && off <= bar,
        "{key}_{set}: off by {off:e}"
    );
}

/// Check (a) at the case `name` (the module's table; with `a_xy` false,
/// not its (A^xy ζ)·a row).
fn z_terms_are_the_harness_arrays(name: &str, a_xy: bool) {
    let (case, point) = cases(name);
    let plan = run((&case, &point), |random, n3| calls(random, n3, a_xy));
    let got = &plan.output(ProbeS).got;
    let n3 = 3 * plan.bus().shared.molecule.natoms() as usize;
    let at = |x: usize, y: usize, w: usize| (x * n3 + y) * n3 + w;
    let m = |w: usize| if w < 2 { 2.0 } else { 1.0 };
    let t_z: Vec<f64> = (0..n3)
        .map(|w| (got[0][at(0, 1, w)] - got[1][at(0, 1, w)]) / (2.0 * m(w)))
        .collect();
    hold(&case, "t_z_zeta_a_b", &t_z);
    let a_z: Vec<f64> = (0..n3).map(|w| got[2][at(0, 1, w)] / m(w)).collect();
    hold(&case, "a_z_b_a", &a_z);
    hold(&case, "q_zeta_abc", &[got[3][at(0, 1, 2)]]);
    hold(&case, "t_abc", &[got[4][at(0, 1, 2)]]);
    // [x][y] in Fortran order, x + n3 y.
    let n = |x: usize, y: usize| 1.0 + f64::from(u8::from(x == 0)) + f64::from(u8::from(y == 0));
    let pairs = |f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        (0..n3 * n3).map(|i| f(i % n3, i / n3)).collect()
    };
    if a_xy {
        let a_xy = pairs(&|x, y| (got[5][at(x, y, 0)] - got[6][at(x, y, 0)]) / (2.0 * n(x, y)));
        hold(&case, "a_xy_zeta_a", &a_xy);
    }
    let g_xy = pairs(&|x, y| got[got.len() - 1][at(x, y, 0)] / n(x, y));
    hold(&case, "g_xy_a", &g_xy);
}

/// Check (a) at one root of weight 1 but its (A^xy ζ)·a row.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_z_terms_at_one_root_but_a_xy_zeta_are_the_harness_arrays() {
    z_terms_are_the_harness_arrays("h2o_631g", false);
}

/// Check (a) at one root of weight 1, the whole table; slow ("Slow
/// cases"): `k2_z`'s two calls at a nonzero z.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_z_terms_at_one_root_are_the_harness_arrays() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    z_terms_are_the_harness_arrays("h2o_631g", true);
}

/// Check (a) at two roots, slow ("Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_z_terms_at_two_roots_are_the_harness_arrays() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    z_terms_are_the_harness_arrays("h2o_631g_sa2_unequal", true);
}
