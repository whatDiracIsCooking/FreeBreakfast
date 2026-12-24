//! `fb_mcscf::cubic::exyz::Tenants::rotated` (tier 4), eq. exyz's
//! connection pieces differentiated along C → C (1 + ε K) at fixed MO-basis
//! RDMs, against the central difference of `Tenants::build` (check (a),
//! seeded): `casscf_hessian.json`'s stretched water, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4), at the orbitals of the CASSCF cubic's harness
//! (`casscf_cubic.json`) first case, its random density (γ, Γ, ω), and K
//! seeded antisymmetric with `‖K‖_F = 1`. A plan of two steps on GPU 0: one
//! that builds the manager's B from the host's metric, and a probe.
//!
//! **The difference.** f(t) is `build`'s five pieces at C(t) = C (1 + t
//! K) with every input formed again there as `cubic_exyz_device.rs` forms
//! it: the active space and F by `fock::build`, F\[I^(z)\] by the
//! derivative's walk, h^(z) and W^z by its integrals and L by the
//! manager's transform. Each is a polynomial in t of degree at most 10 (F
//! and F\[I^(z)\] of degree four, a piece's other factors two each), so
//! the central stencil over t = ±h, …, ±5h ([`STENCIL`], h = [`H`]) is
//! f′(0) to the rounding alone; F′ and F\[I^(z)\]′, of degree four, are
//! the same stencil's, and `rotated` takes them with K at t = 0. Where
//! `rotated` moves L, h^(z) and W^z by `Xᵀ · X` and F by `F + t F′`, this
//! side fits and walks again at each C(t), at another h.
//!
//! **The bar.** Each side's is the stencil's rounding, `Σ_k 2 |c_k| / h`
//! times an evaluation's, `ε κ(M) max|f|` as `cubic_exyz_device.rs` takes a
//! fitted piece's (κ(M) = [`KAPPA`]); `rotated`'s h is larger than
//! this side's, so twice this side's bounds both. Each piece is held to
//! it and must have an element over ten times its bar.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_ci::sigma::SigmaSpans;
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
use fb_mcscf::cubic::exyz::{self, Connection};
use fb_mcscf::derivative::{self, Point, Stacks};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;

use crate::common;
use common::pyscf_rows;

/// The ring of the manager's passes.
const RING: usize = 2;
/// The JKFIT set's metric conditioning, which a fitted F's rounding carries.
const KAPPA: f64 = 2e6;
/// The pieces, in `Connection`'s order.
const KEYS: [&str; 5] = [
    "third",
    "fock_first",
    "twice_first",
    "twice_second",
    "thrice",
];
/// The central stencil's weights, `f′(0) = Σ_k c_k (f(kh) − f(−kh)) / h`
/// at k = 1, …, 5: exact through degree 10.
const STENCIL: [f64; 5] = [
    5.0 / 6.0,
    -5.0 / 21.0,
    5.0 / 84.0,
    -5.0 / 504.0,
    1.0 / 1260.0,
];
/// The stencil's step at `‖K‖_F = 1`, apart from `rotated`'s.
const H: f64 = 0.15;
/// The seed of K.
const SEED: u64 = 0x4945;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data().join(file))
        .expect("the array")
        .data
}

/// `len` numbers in ±½ from `seed` (splitmix64).
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        })
        .collect()
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect("the fixture"))
        .expect("the fixture")
}

/// One harness case.
struct Case {
    weights: Vec<f64>,
    root: usize,
    c: Vec<f64>,
    ci: Vec<f64>,
    gamma: Vec<f64>,
    gamma2: Vec<f64>,
    omega: f64,
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    e_nuc: f64,
    molecule: Molecule,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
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

/// The probe's results, each piece `(3 n_atom)³` at `(x 3 n_atom + y) 3
/// n_atom + z`.
struct Got {
    /// The stencil of `build`'s pieces.
    difference: [Vec<f64>; 5],
    /// `rotated`'s pieces.
    rotated: [Vec<f64>; 5],
    /// Each piece's largest element over the stencil's points.
    largest: [f64; 5],
    /// The seconds of one point's evaluation and of `rotated`.
    seconds: (f64, f64),
}

struct Probe {
    got: Option<Got>,
    kappa: DeviceBuf<f64>,
    fock_k: DeviceBuf<f64>,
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
    fock: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    factor: DeviceBuf<f64>,
    h_x: DeviceBuf<f64>,
    tau_x: DeviceBuf<f64>,
    w_x: DeviceBuf<f64>,
    fit: Vec<f64>,
    layouts: Vec<Option<derivative::Spans>>,
    connection: Option<exyz::Spans>,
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
        let integrals = EriManager::active_space_least(&s.dims, (s.n_mo, s.n_act), RING);
        let calls = derivative::least(&s.dims, &s.aux, (s.n_mo, s.n_core, s.n_act));
        let m = (s.n_mo, s.n_mo);
        let fit = EriManager::transform_least(&s.dims, m);
        let walk = EriManager::transform_derivative_least(&s.dims, &s.aux, m);
        on.bytes(
            EriS,
            integrals.0.max(calls.0).max(fit.0).max(walk.0),
            integrals.1.max(calls.1).max(fit.1).max(walk.1),
        );
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Probe> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, a) = (s.n_mo, s.n_act);
        derivative::fits(&s.dims, &s.aux, (m, s.n_core, a), None)?;
        let count = Pairs::new(m, s.n_core, a)?.count();
        let dim = ci_dim(s);
        let most = s.cases.iter().map(|c| c.weights.len()).max().unwrap_or(1);
        let atoms = s.molecule.natoms() as usize;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let layouts = (s.cases.iter())
            .map(|case| {
                Some(derivative::Spans::new(
                    (&mut device, &mut pinned),
                    &s.dims,
                    &sizing,
                    (m, s.n_core, a),
                    (case.weights.len(), atoms),
                ))
            })
            .collect();
        let connection =
            exyz::Spans::new((&mut device, &mut pinned), &s.dims, atoms, (m, s.n_core, a))
                .with_rotation((&mut device, &mut pinned));
        let tables = common::Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        Ok(Probe {
            got: None,
            kappa: budget.device(0, m * m),
            fock_k: budget.device(0, m * m),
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
            fock: budget.device(0, m * m),
            roots: budget.device(0, dim * most),
            factor: budget.device(0, q * m * m),
            h_x: budget.device(0, 3 * atoms * m * m),
            tau_x: budget.device(0, 3 * atoms * m * m),
            w_x: budget.device(0, 3 * atoms * q * m * m),
            fit: vec![f64::NAN; q * m * m],
            layouts,
            connection: Some(connection),
            tables: Some(tables),
            staging: Some(
                budget.pinned(
                    0,
                    [n * m, n * n, a.pow(4), dim * most, q * m * m]
                        .into_iter()
                        .max()
                        .unwrap_or(0),
                ),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
            slab: vec![f64::NAN; q * a * m],
        })
    }

    #[allow(clippy::too_many_lines, reason = "the probe, point by point")]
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
        let (n, m, a, q) = (s.dims.n_ao, s.n_mo, s.n_act, s.dims.n_aux);
        let count = Pairs::new(m, s.n_core, a)?.count();
        let dim = ci_dim(s);
        let n_atom = s.molecule.natoms() as usize;
        let (n3, mm) = (3 * n_atom, m * m);
        let n33 = n3.pow(3);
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
        let case = &s.cases[0];
        let nroots = case.weights.len();
        let mut tenants = (out.layouts[0].take().expect("the layout is home")).carve(lease);
        staging = upload(held, &case.ci, &mut out.roots, staging)?;
        // The density at ω = 1 whose ω multiple is the case's.
        let w = case.omega;
        let gamma: Vec<f64> = case.gamma.iter().map(|g| g / w).collect();
        let gamma2: Vec<f64> = case.gamma2.iter().map(|g| g / w).collect();
        staging = upload(held, &gamma, &mut out.gamma, staging)?;
        staging = upload(held, &gamma2, &mut out.gamma2, staging)?;
        let weights: Vec<f64> = (0..nroots)
            .map(|j| f64::from(u8::from(case.root == j)))
            .collect();
        let raw = seeded(SEED, mm);
        let mut kappa: Vec<f64> = (0..mm)
            .map(|e| 0.5 * (raw[e] - raw[e % m * m + e / m]))
            .collect();
        let norm = kappa.iter().map(|k| k * k).sum::<f64>().sqrt();
        kappa.iter_mut().for_each(|k| *k /= norm);
        // t = ±h, …, ±5h, then t = 0, whose inputs `rotated` takes.
        let ts: Vec<f64> = (1..=5)
            .flat_map(|k| [1.0, -1.0].map(|sign| sign * f64::from(k) * H))
            .chain(std::iter::once(0.0))
            .collect();
        let mut got = Got {
            difference: KEYS.map(|_| vec![0.0; n33]),
            rotated: KEYS.map(|_| vec![f64::NAN; n33]),
            largest: [0.0; 5],
            seconds: (0.0, 0.0),
        };
        let mut fock_k = vec![0.0; mm];
        let mut fock_x_k = vec![0.0; n3 * mm];
        let mut fock_x = Vec::new();
        for (index, &t) in ts.iter().enumerate() {
            let start = Instant::now();
            let mut c = case.c.clone();
            for y in 0..m {
                for mu in 0..n {
                    c[mu + n * y] += t
                        * (0..m)
                            .map(|r| case.c[mu + n * r] * kappa[r + m * y])
                            .sum::<f64>();
                }
            }
            staging = upload(held, &c, &mut out.c, staging)?;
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
                (s.n_core, a),
                s.e_nuc,
                (&mut tables.work, &mut out.slab),
                &mut into,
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
                (s.n_core, a),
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
            [fock_x, ..] = whole;
            for f in &mut fock_x {
                *f *= w;
            }
            tenants.integrals(
                manager,
                (&s.dims, (&s.basis, &s.aux)),
                held,
                0..n_atom,
                (&sx, &hx),
                part(&eri.m1, 0, 3 * q * q),
                part(&out.c, 0, n * m),
                (&mut out.h_x, &mut out.tau_x, &mut out.w_x),
            )?;
            manager.transform(
                &s.dims,
                &s.basis,
                held,
                (part(&out.c, 0, n * m), m),
                (part(&out.c, 0, n * m), m),
                (None, &mut out.fit),
            )?;
            staging = upload(held, &out.fit, &mut out.factor, staging)?;
            // F at the case's ω, back up scaled.
            let gpu = held.gpu(0);
            staging = gpu
                .stream()
                .download(staging, &part(&matrices.generalized, 0, m * m))?
                .sync()?;
            let f: Vec<f64> = staging[..m * m].iter().map(|v| v * w).collect();
            staging = upload(held, &f, &mut out.fock, staging)?;
            let mut pieces = KEYS.map(|_| vec![f64::NAN; n33]);
            {
                let [third, fock_first, twice_first, twice_second, thrice] = &mut pieces;
                connection.build(
                    &s.basis,
                    held,
                    (part(&out.c, 0, n * m), part(&out.fock, 0, m * m)),
                    (&case.gamma, &case.gamma2, case.omega),
                    (&sx, &fock_x),
                    (
                        part(&out.factor, 0, q * m * m),
                        part(&out.h, 0, n * n),
                        part(&out.h_x, 0, 3 * n_atom * m * m),
                        part(&out.w_x, 0, 3 * n_atom * q * m * m),
                    ),
                    0..3 * n_atom,
                    Connection {
                        third,
                        fock_first,
                        twice_first,
                        twice_second,
                        thrice,
                    },
                )?;
            }
            got.seconds.0 = start.elapsed().as_secs_f64();
            if t == 0.0 {
                break;
            }
            let k = index / 2;
            let scale = t.signum() * STENCIL[k] / H;
            for ((d, largest), piece) in (got.difference.iter_mut())
                .zip(&mut got.largest)
                .zip(&pieces)
            {
                for (d, p) in d.iter_mut().zip(piece) {
                    *d += scale * p;
                    *largest = largest.max(p.abs());
                }
            }
            for (d, p) in fock_k.iter_mut().zip(&f) {
                *d += scale * p;
            }
            for (d, p) in fock_x_k.iter_mut().zip(&fock_x) {
                *d += scale * p;
            }
        }
        staging = upload(held, &kappa, &mut out.kappa, staging)?;
        staging = upload(held, &fock_k, &mut out.fock_k, staging)?;
        let start = Instant::now();
        {
            let [third, fock_first, twice_first, twice_second, thrice] = &mut got.rotated;
            connection.rotated(
                &s.basis,
                held,
                (part(&out.c, 0, n * m), part(&out.kappa, 0, mm)),
                (part(&out.fock, 0, mm), part(&out.fock_k, 0, mm)),
                (&case.gamma, &case.gamma2, case.omega),
                (&sx, &fock_x, &fock_x_k),
                (
                    part(&out.factor, 0, q * mm),
                    part(&out.h, 0, n * n),
                    part(&out.h_x, 0, n3 * mm),
                    part(&out.w_x, 0, n3 * q * mm),
                ),
                0..3 * n_atom,
                Connection {
                    third,
                    fock_first,
                    twice_first,
                    twice_second,
                    thrice,
                },
            )?;
        }
        got.seconds.1 = start.elapsed().as_secs_f64();
        out.got = Some(got);
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// The cases of the harness, each at its point in `casscf_hessian.json`.
fn shared() -> Shared {
    let cubic = json("casscf_cubic.json");
    let points = json("casscf_hessian.json");
    let all = points["cases"].as_array().expect("cases");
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
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let cases = (cubic["cases"].as_array().expect("cases").iter())
        .map(|rec| {
            let point = (all.iter())
                .find(|c| c["name"] == rec["point"]["case"])
                .expect("the point");
            assert_eq!(point["basis"], "6-31g");
            assert_eq!(point["aux_basis"], "cc-pvdz-jkfit");
            let pyscf = read(point["arrays"]["c"].as_str().expect("C's file"));
            let rows = order.len();
            let mut c = pyscf.clone();
            for (to, &from) in order.iter().enumerate() {
                for i in 0..pyscf.len() / rows {
                    c[to + rows * i] = pyscf[from + rows * i];
                }
            }
            let inputs = &rec["inputs"];
            let file = |v: &serde_json::Value| read(v.as_str().expect("a file"));
            Case {
                weights: floats(&point["weights"]),
                root: rec["root"].as_u64().expect("the root") as usize,
                c,
                ci: file(&point["arrays"]["ci"]),
                gamma: file(&inputs["gamma"]),
                gamma2: file(&inputs["gamma2"]),
                omega: inputs["omega"].as_f64().expect("ω"),
            }
        })
        .take(1)
        .collect();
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
    let n_act = size("ncas");
    Shared {
        e_nuc: fb_basis::molecule::nuclear_repulsion_energy(&molecule),
        basis,
        aux,
        dims,
        metric,
        h,
        molecule,
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act,
        alpha: StringSet::new(n_act, electrons[0] as usize).unwrap(),
        beta: StringSet::new(n_act, electrons[1] as usize).unwrap(),
        cases,
    }
}

/// The plan on gpu0, budgeted and run.
fn run() -> Plan<Run> {
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: shared(),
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

/// Each piece of `rotated` against the stencil of `build`'s.
///
/// Slow (`docs/testing.md`, "Slow cases"): a difference of the build along the
/// generator; `the_connection_terms_are_the_harness_arrays` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rotated_pieces_are_the_difference_of_the_build() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    let plan = run();
    let probe = plan.output(ProbeS);
    let got = probe.got.as_ref().expect("the probe ran");
    let (one, rotated) = got.seconds;
    println!("one point {one:.2} s, rotated {rotated:.2} s");
    let reach = 2.0 * STENCIL.iter().map(|c| 2.0 * c.abs()).sum::<f64>() / H;
    for (((key, mine), want), largest) in KEYS
        .iter()
        .zip(&got.rotated)
        .zip(&got.difference)
        .zip(got.largest)
    {
        let bar = reach * f64::EPSILON * KAPPA * largest;
        let gap = mine
            .iter()
            .zip(want)
            .fold(0.0_f64, |g, (a, b)| g.max((a - b).abs()));
        let size = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        println!("{key}: {gap:.2e} of max {size:.3e} (bar {bar:.2e})");
        assert!(gap <= bar, "{key} is off by {gap:e}");
        assert!(size > 10.0 * bar, "{key}'s derivative is within its bar");
    }
}
