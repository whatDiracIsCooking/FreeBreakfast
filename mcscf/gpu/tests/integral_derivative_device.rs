//! `fb_mcscf::third_derivative::ThirdDerivative::apply_integrals` over
//! `fb_mcscf::derivative::Tenants::integrals` (tier 4): I^x z, the averaged
//! parameter Hessian at the derivative integrals I^x (the connection
//! included) applied to z, on `casscf_hessian.json`'s stretched water,
//! 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals
//! (`tools/emit/casscf_stretched_reference.py --part hessian`), at the four
//! state averages, (0.5, 0.5), (0.7, 0.3), three equal and (0.5, 0.3, 0.2),
//! every root's z: the fixture's orbitals (rows into the tree's AO order,
//! `pyscf_rows`), roots, z and λ^x loaded, not solved. One step builds the
//! manager's B; a second, in one body, makes the operator at each root's z
//! and walks the atoms a run of one at a time, each run's h^x, τ^x and B^x
//! handed to the operator before the next.
//!
//! - **L_xλ λ^y against `lxl_lambda`** to 1e-7 hartree/bohr² absolute
//!   (`df_sacasscf_hessian_gpu.cpp`'s bar, `docs/casscf_hessian.md`, "The
//!   bars"; `cpp-final` measured 3.2e-13 on the same formulas), with
//!   L_xλ = root I's CP right-hand side at one-hot weights + I^x z. The
//!   right-hand side is the fixture's `root_rhs_*`, which
//!   `derivative_device.rs` holds `derivative`'s own to at 1e-9 of its
//!   largest element.
//! - **I^x z along one coordinate against its difference**: the column of
//!   the coordinate the fixture names (`lxl_z_fd`'s `coordinate`) against
//!   `lxl_z_fd`, the generator's committed central difference (fourth
//!   order, h = 1e-3 bohr) of the SA Hessian along z at fixed parameters
//!   at the displaced geometries, within that array's recorded error
//!   estimate, |five-point − three-point| over the same points
//!   (`docs/testing.md`, "Finite-difference references are generated, not
//!   recomputed"). The CI rows are compared by their singlet parts: the
//!   fixture's roots carry a quintet part under 1e-6 that its covectors,
//!   over the singlet space, leave out.
//!
//! Not gated (implied by `lxl_lambda`): the runs of one atom leaving the
//! covectors as one run of every atom would; the sum over atoms, printed.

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
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_ci::sigma::SigmaSpans;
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
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::third_derivative::{Spans, ThirdDerivative};
use fb_mcscf::zvector::rotating_pairs;

mod common;
use common::pyscf_rows;

/// L_xλ λ^y against `lxl_lambda`, hartree/bohr² absolute.
const BAR: f64 = 1e-7;
/// The fixture's state averages.
const CASES: [&str; 4] = [
    "h2o_631g_sa2",
    "h2o_631g_sa2_unequal",
    "h2o_631g_sa3",
    "h2o_631g_sa3_unequal",
];
/// The water's coordinates.
const N3: usize = 9;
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

/// One root's z, its right-hand sides and `lxl_lambda`, and the
/// difference along one coordinate with its estimate, each vector and
/// covector in the operator's layout.
struct Root {
    z: Vec<f64>,
    rhs: Vec<f64>,
    lxl_lambda: Vec<f64>,
    fd: Vec<f64>,
    coordinate: usize,
    estimate: f64,
}

struct Case {
    name: String,
    weights: Vec<f64>,
    c: Vec<f64>,
    ci: Vec<f64>,
    /// λ^x, every coordinate's column in the operator's layout.
    lambda: Vec<f64>,
    roots: Vec<Root>,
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

/// The fixture's (orb, ci, theta) of `columns` vectors or covectors in the
/// operator's layout: the packed pairs, each root's d, then Θ_sr for each
/// rotating pair r < s.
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

fn reference() -> Reference {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let all = doc["cases"].as_array().expect("cases");
    let first = &all[0];
    let floats = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().expect("numbers").iter())
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    };
    let atoms = (first["atoms"].as_array().expect("atoms").iter())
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
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let dim = size("na") * size("nb");
    let electrons = floats(&first["nelecas"]);
    let shape = (m, nc, a);
    let cases = CASES
        .iter()
        .map(|name| {
            let case = all.iter().find(|c| c["name"] == *name).expect("the case");
            assert_eq!(case["basis"], "6-31g");
            assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
            let weights = floats(&case["weights"]);
            let array = |arrays: &serde_json::Value, key: &str| -> Vec<f64> {
                match arrays[key].as_str() {
                    Some(file) => read(file),
                    // No Θ where no pair rotates.
                    None => Vec::new(),
                }
            };
            let three = |arrays: &serde_json::Value, prefix: &str, columns: usize| {
                pack(
                    (
                        &array(arrays, &format!("{prefix}orb")),
                        &array(arrays, &format!("{prefix}ci")),
                        &array(arrays, &format!("{prefix}theta")),
                    ),
                    shape,
                    dim,
                    &weights,
                    columns,
                )
            };
            let arrays = &case["arrays"];
            let roots = (case["roots"].as_array().expect("roots").iter())
                .map(|root| {
                    let ra = &root["arrays"];
                    let fd = &root["lxl_z_fd"];
                    Root {
                        z: three(ra, "z_", 1),
                        rhs: three(ra, "root_rhs_", N3),
                        lxl_lambda: array(ra, "lxl_lambda"),
                        fd: three(ra, "lxl_z_fd_", 1),
                        coordinate: fd["coordinate"].as_u64().expect("the coordinate") as usize,
                        estimate: fd["error_estimate"].as_f64().expect("the estimate"),
                    }
                })
                .collect();
            Case {
                name: (*name).to_owned(),
                c: array(arrays, "c"),
                ci: array(arrays, "ci"),
                lambda: three(arrays, "lambda_", N3),
                roots,
                weights,
            }
        })
        .collect();
    Reference {
        molecule: Molecule::new(atoms, 0, 1),
        n_mo: m,
        n_core: nc,
        n_act: a,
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
    reference: Reference,
    alpha: StringSet,
    beta: StringSet,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    ix: Slot<Ix>,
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

/// The first derivatives of S and of `T + V` over the atoms `atoms`.
fn one_electron(s: &Shared, atoms: Range<usize>) -> (Vec<f64>, Vec<f64>) {
    let n = s.dims.n_ao;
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
        let staging = out.staging.take().expect("the staging is home");
        out.staging = Some(upload(held, &s.metric, &mut out.metric, staging)?);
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

/// Every (case, root)'s I^x z, `size × 9`, and the seconds of its
/// operator and walk.
struct Ix {
    got: Vec<(usize, usize, Vec<f64>, f64)>,
    layouts: Vec<Option<Spans>>,
    walk: Option<derivative::Spans>,
    sets: Option<(Span<u64>, Span<u64>)>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    /// A run's h^x, τ^x and B^x.
    h_x: DeviceBuf<f64>,
    tau: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
}

fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

/// The largest column of any case: the pairs, its roots' d and a Θ each
/// pair.
fn widest(s: &Shared) -> usize {
    let r = &s.reference;
    let count = Pairs::new(r.n_mo, r.n_core, r.n_act).unwrap().count();
    (r.cases.iter())
        .map(|c| {
            let n = c.weights.len();
            count + ci_dim(s) * n + n * (n - 1) / 2
        })
        .max()
        .unwrap_or(0)
}

#[derive(Clone, Copy)]
struct IxS;

impl Step<Run> for IxS {
    const NAME: &'static str = "ix";
    type Output = Ix;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Ix> {
        &bus.ix
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let m = s.reference.n_mo;
        let operator = EriManager::transform_least(&s.dims, (m, m));
        let walk = EriManager::transform_derivative_least(&s.dims, &s.aux, (m, m));
        on.bytes(EriS, operator.0.max(walk.0), operator.1.max(walk.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Ix> {
        let r = &s.reference;
        let (n, m, q) = (s.dims.n_ao, r.n_mo, s.dims.n_aux);
        EriManager::transform_fits(&s.dims, (m, m), None)?;
        EriManager::transform_derivative_fits(&s.dims, &s.aux, (m, m), None)?;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let layouts = (r.cases.iter())
            .map(|case| {
                Spans::new(
                    (&mut device, &mut pinned),
                    &s.dims,
                    (&s.alpha, &s.beta),
                    (m, r.n_core, r.n_act),
                    case.weights.len(),
                )
                .map(Some)
            })
            .collect::<Result<Vec<_>>>()?;
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let most = r.cases.iter().map(|c| c.weights.len()).max().unwrap_or(1);
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            (m, r.n_core, r.n_act),
            (most, 1),
        );
        let sets = (
            device.span(DeviceStringSet::staging_len(&s.alpha)),
            device.span(DeviceStringSet::staging_len(&s.beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let (dim, size) = (ci_dim(s), widest(s));
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        Ok(Ix {
            got: Vec::new(),
            layouts,
            walk: Some(walk),
            sets: Some(sets),
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            roots: budget.device(0, dim * most),
            z: budget.device(0, size),
            y: budget.device(0, N3 * size),
            m1: budget.device(0, 3 * q * q),
            h_x: budget.device(0, 3 * m * m),
            tau: budget.device(0, 3 * m * m),
            w: budget.device(0, 3 * q * m * m),
            staging: Some(
                budget.pinned(
                    0,
                    [N3 * size, n * n, n * m, 3 * q * q]
                        .into_iter()
                        .max()
                        .unwrap_or(0),
                ),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the cases, root by root, atom by atom"
    )]
    fn compute(
        out: &mut Ix,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = &s.reference;
        let (n, m, q) = (s.dims.n_ao, r.n_mo, s.dims.n_aux);
        let dim = ci_dim(s);
        let eri = view.read(EriS);
        let (alpha_span, beta_span) = out.sets.take().expect("laid out once");
        let mut alpha = DeviceStringSet::new(lease.device(0, alpha_span), &s.alpha);
        let mut beta = DeviceStringSet::new(lease.device(0, beta_span), &s.beta);
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut alpha, &s.alpha), (&mut beta, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        staging = upload(held, &m1, &mut out.m1, staging)?;
        let mut walk = (out.walk.take().expect("laid out once")).carve(lease);
        let n_atom = r.molecule.natoms() as usize;
        let (m2, qm2) = (m * m, q * m * m);
        for (index, case) in r.cases.iter().enumerate() {
            let nroots = case.weights.len();
            let mut tenants = (out.layouts[index].take().expect("the layout is home")).carve(lease);
            staging = upload(held, &case.c, &mut out.c, staging)?;
            staging = upload(held, &case.ci, &mut out.roots, staging)?;
            let size = case.lambda.len() / N3;
            for (root, want) in case.roots.iter().enumerate() {
                assert_eq!(want.z.len(), size, "{} root {root}: z's size", case.name);
                staging = upload(held, &want.z, &mut out.z, staging)?;
                let begin = Instant::now();
                let mut op = ThirdDerivative::new(
                    &eri.manager,
                    (&s.dims, &s.basis),
                    held,
                    (part(&out.c, 0, n * m), part(&out.h, 0, n * n)),
                    (&alpha, &beta),
                    (part(&out.roots, 0, dim * nroots), &case.weights),
                    part(&out.z, 0, size),
                    &mut tenants,
                )?;
                assert_eq!(op.size(), size, "{} root {root}: the layout", case.name);
                // The walk, a run of one atom at a time, each run's
                // integrals handed to the operator before the next.
                for atom in 0..n_atom {
                    let atoms = atom..atom + 1;
                    let (sx, hx) = one_electron(s, atoms.clone());
                    walk.integrals(
                        &eri.manager,
                        (&s.dims, (&s.basis, &s.aux)),
                        held,
                        atoms,
                        (&sx, &hx),
                        part(&out.m1, 0, 3 * q * q),
                        part(&out.c, 0, n * m),
                        (
                            &mut part_mut(&mut out.h_x, 0, 3 * m2),
                            &mut part_mut(&mut out.tau, 0, 3 * m2),
                            &mut part_mut(&mut out.w, 0, 3 * qm2),
                        ),
                    )?;
                    op.apply_integrals(
                        held,
                        3,
                        (
                            &part(&out.h_x, 0, 3 * m2),
                            &part(&out.tau, 0, 3 * m2),
                            &part(&out.w, 0, 3 * qm2),
                        ),
                        &mut part_mut(&mut out.y, 3 * atom * size, 3 * size),
                    )?;
                }
                staging = held
                    .gpu(0)
                    .stream()
                    .download(staging, &part(&out.y, 0, N3 * size))?
                    .sync()?;
                let seconds = begin.elapsed().as_secs_f64();
                out.got
                    .push((index, root, staging[..N3 * size].to_vec(), seconds));
            }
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
            reference,
            alpha,
            beta,
        },
        eri: Slot::new(),
        ix: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(IxS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// `S² x` over the full layout's determinants, `I_α n_β + I_β`:
/// `S_z (S_z + 1) + N_β − Σ_pq E^β_qp E^α_pq`, at `S_z = 0`.
fn spin_square(alpha: &StringSet, beta: &StringSet, x: &[f64]) -> Vec<f64> {
    let nb = beta.count();
    let mut y: Vec<f64> = x.iter().map(|v| beta.n_electrons() as f64 * v).collect();
    for ia in 0..alpha.count() {
        for ra in alpha.replacements(ia) {
            for ib in 0..nb {
                let value = x[ia * nb + ib];
                for rb in beta.replacements(ib) {
                    if rb.p == ra.q && rb.q == ra.p {
                        let to = ra.target as usize * nb + rb.target as usize;
                        y[to] -= f64::from(ra.sign) * f64::from(rb.sign) * value;
                    }
                }
            }
        }
    }
    y
}

/// The singlet part of every `dim` column of `x`: `(S² − 2)(S² − 6) / 12`,
/// the projector onto S = 0 where S is 0, 1 or 2 (four electrons, S_z =
/// 0).
fn singlet(alpha: &StringSet, beta: &StringSet, x: &[f64]) -> Vec<f64> {
    let dim = alpha.count() * beta.count();
    x.chunks(dim)
        .flat_map(|col| {
            let s1 = spin_square(alpha, beta, col);
            let t: Vec<f64> = s1.iter().zip(col).map(|(s, c)| s - 2.0 * c).collect();
            let s2 = spin_square(alpha, beta, &t);
            s2.iter()
                .zip(&t)
                .map(|(s, t)| (s - 6.0 * t) / 12.0)
                .collect::<Vec<f64>>()
        })
        .collect()
}

/// Every check, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn i_x_z_is_the_fixtures_and_its_difference() {
    let plan = run();
    let s = &plan.bus().shared;
    let r = &s.reference;
    let got = &plan.output(IxS).got;
    assert_eq!(
        got.len(),
        (r.cases.iter()).map(|c| c.weights.len()).sum::<usize>(),
        "every root ran"
    );
    let pairs = Pairs::new(r.n_mo, r.n_core, r.n_act).unwrap().count();
    let dim = ci_dim(s);
    for (case, root, y, seconds) in got {
        let case = &r.cases[*case];
        let want = &case.roots[*root];
        let size = case.lambda.len() / N3;
        // L_xλ λ^y = (root I's right-hand side + I^x z) · λ^y.
        let mut lxl = [0.0; N3 * N3];
        for yy in 0..N3 {
            for x in 0..N3 {
                lxl[x + N3 * yy] = (0..size)
                    .map(|i| {
                        (want.rhs[i + size * x] + y[i + size * x]) * case.lambda[i + size * yy]
                    })
                    .sum();
            }
        }
        let largest = want.lxl_lambda.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let off = (lxl.iter())
            .zip(&want.lxl_lambda)
            .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        // The one coordinate's column, its CI rows' singlet parts, against
        // the difference.
        let x = want.coordinate;
        let mut column = y[x * size..(x + 1) * size].to_vec();
        let nroots = case.weights.len();
        let ci = singlet(&s.alpha, &s.beta, &column[pairs..pairs + dim * nroots]);
        column[pairs..pairs + dim * nroots].copy_from_slice(&ci);
        let fd_off = (column.iter())
            .zip(&want.fd)
            .fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        // Translational invariance, printed: the integrals' derivatives sum
        // to zero over the atoms, so the covectors do.
        let rule = (0..3 * size).fold(0.0_f64, |l, at| {
            let (k, i) = (at / size, at % size);
            let sum: f64 = (0..N3 / 3).map(|a| y[i + size * (3 * a + k)]).sum();
            l.max(sum.abs())
        });
        println!(
            "{} root {root}: {seconds:.3} s; L_xλ λ off `lxl_lambda` by {off:.2e} of max \
             {largest:.3e} (bar {BAR:.0e}); coordinate {x} off its difference by {fd_off:.2e} \
             (its estimate {:.2e}); sum over atoms {rule:.1e}",
            case.name, want.estimate
        );
        assert!(
            off <= BAR,
            "{} root {root}: L_xλ λ off by {off:e}",
            case.name
        );
        assert!(
            fd_off <= want.estimate,
            "{} root {root}: coordinate {x} off its difference by {fd_off:e}",
            case.name
        );
    }
}
