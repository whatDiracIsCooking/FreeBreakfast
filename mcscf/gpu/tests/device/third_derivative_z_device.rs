//! `fb_mcscf::third_derivative`'s `apply_integrals_along` (tier 4), the
//! third derivative at the derivative integrals Ĩ^z, through
//! `fb_mcscf::cubic::k1` at a column ζ, on `casscf_cubic.json`'s two
//! cases: `casscf_hessian.json`'s stretched water, 6-31G / cc-pVDZ-JKFIT
//! CAS(4,4) over 3 core orbitals, its orbitals (rows into the tree's AO
//! order, `pyscf_rows`) and roots, and the harness's seeded unit vectors
//! a, b and ζ (`random_*`, columns 0, 1 and 3). One step builds the
//! manager's B; a second runs `k1` at ζ at each weight set over the
//! columns (a, b) on both sides, the atoms walked in one run.
//!
//! - **Check (a)**: `P[z, a, b] = a·𝒯^z(ζ, ·, b)` against the harness's
//!   `t_z_zeta_a_b_root` (state-specific root 0, and the state average's
//!   root 1 one-hot) and `t_z_zeta_a_b_sa` (weights (0.7, 0.3)), the
//!   Richardson second difference along a and b of the exact gradient at
//!   the integrals Ĩ^z dotted with ζ, within twice its committed
//!   `error_bar` (`docs/casscf_cubic.md`, "The bars").
//!
//! Not gated (implied by check (a)): `P[z, b, a] = P[z, a, b]`, printed.
//!
//! Measured on the A100 (CUDA): `h2o_631g` 1.6e-11 of 0.038 (bar 2.0e-9);
//! `h2o_631g_sa2_unequal` one-hot 3.1e-11 of 0.016 (bar 2.1e-9) and at
//! (0.7, 0.3) 8.2e-12 of 0.026 (bar 1.9e-9); the swap under 3e-15; 0.1 s.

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
use fb_mcscf::cubic::k1;
use fb_mcscf::derivative;
use fb_mcscf::third_derivative;
use fb_mcscf::zvector::rotating_pairs;

use crate::common;
use common::pyscf_rows;

/// The harness's cases.
const CASES: [&str; 2] = ["h2o_631g", "h2o_631g_sa2_unequal"];
/// The columns (a, b) on both sides.
const COLUMNS: usize = 2;
/// The harness's random columns: a, b, c and ζ.
const RANDOM: usize = 4;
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

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect("the file"))
        .expect("the file")
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// The harness's (orb, ci, theta) of `columns` vectors in the operator's
/// layout: the packed pairs, each root's d, then Θ_sr for each pair r < s
/// rotating at `weights`.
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

/// One weight set of a case: its name, weights and the harness's array
/// with its error bar.
struct Set {
    name: &'static str,
    weights: Vec<f64>,
    want: Vec<f64>,
    error_bar: f64,
}

struct Case {
    name: String,
    /// The average's weights, the layout's.
    weights: Vec<f64>,
    c: Vec<f64>,
    ci: Vec<f64>,
    /// a, b, c then ζ, in the operator's layout.
    columns: Vec<f64>,
    sets: Vec<Set>,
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
    let points = json("casscf_hessian.json");
    let harness = json("casscf_cubic.json");
    let all = points["cases"].as_array().expect("cases");
    let first = &all[0];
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
    let cases = CASES
        .iter()
        .map(|name| {
            let case = (harness["cases"].as_array().expect("cases").iter())
                .find(|c| c["name"] == *name)
                .expect("the case");
            let point = all
                .iter()
                .find(|c| c["name"] == case["point"]["case"])
                .expect("the point");
            assert_eq!(point["basis"], "6-31g");
            assert_eq!(point["aux_basis"], "cc-pvdz-jkfit");
            assert_eq!(point["atoms"], first["atoms"], "{name}: one geometry");
            let weights = floats(&case["weights"]);
            let root = case["root"].as_u64().expect("the root") as usize;
            let inputs = &case["inputs"];
            let array = |key: &str| inputs[key].as_str().map(read).unwrap_or_default();
            let columns = pack(
                (
                    &array("random_orb"),
                    &array("random_ci"),
                    &array("random_theta"),
                ),
                (m, nc, a),
                dim,
                &weights,
                RANDOM,
            );
            let mut one_hot = vec![0.0; weights.len()];
            one_hot[root] = 1.0;
            let mut sets = vec![("root", one_hot)];
            if weights.len() > 1 {
                sets.push(("sa", weights.clone()));
            }
            let sets = (sets.into_iter())
                .map(|(set, w)| {
                    let entry = &case["arrays"][format!("t_z_zeta_a_b_{set}")];
                    Set {
                        name: set,
                        weights: w,
                        want: read(entry["file"].as_str().expect("the file")),
                        error_bar: entry["error_bar"].as_f64().expect("the error bar"),
                    }
                })
                .collect();
            Case {
                name: (*name).to_owned(),
                c: read(case["point"]["c"].as_str().expect("C")),
                ci: read(case["point"]["ci"].as_str().expect("the roots")),
                columns,
                sets,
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
    products: Slot<Products>,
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

/// Every (case, set)'s P, `9 × 2 × 2`, and its seconds.
struct Products {
    got: Vec<(usize, usize, Vec<f64>, f64)>,
    operators: Vec<Option<third_derivative::Spans>>,
    layouts: Vec<Vec<Option<k1::Spans>>>,
    walk: Option<derivative::Spans>,
    sets: Option<(Span<u64>, Span<u64>)>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
}

fn ci_dim(s: &Shared) -> usize {
    s.alpha.count() * s.beta.count()
}

fn n_atom(s: &Shared) -> usize {
    s.reference.molecule.natoms() as usize
}

#[derive(Clone, Copy)]
struct ProductsS;

impl Step<Run> for ProductsS {
    const NAME: &'static str = "products";
    type Output = Products;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Products> {
        &bus.products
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

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Products> {
        let r = &s.reference;
        let (n, m, q) = (s.dims.n_ao, r.n_mo, s.dims.n_aux);
        let orbitals = (m, r.n_core, r.n_act);
        EriManager::transform_fits(&s.dims, (m, m), None)?;
        EriManager::transform_derivative_fits(&s.dims, &s.aux, (m, m), None)?;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let dim = ci_dim(s);
        let mut operators = Vec::new();
        let mut layouts = Vec::new();
        for case in &r.cases {
            operators.push(Some(third_derivative::Spans::new(
                (&mut device, &mut pinned),
                &s.dims,
                (&s.alpha, &s.beta),
                orbitals,
                case.weights.len(),
            )?));
            layouts.push(
                (case.sets.iter())
                    .map(|set| {
                        k1::Spans::new(
                            (&mut device, &mut pinned),
                            &s.dims,
                            orbitals,
                            (dim, &set.weights),
                            n_atom(s),
                        )
                        .map(Some)
                    })
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let most = r.cases.iter().map(|c| c.weights.len()).max().unwrap_or(1);
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            orbitals,
            (most, n_atom(s)),
        );
        let sets = (
            device.span(DeviceStringSet::staging_len(&s.alpha)),
            device.span(DeviceStringSet::staging_len(&s.beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        Ok(Products {
            got: Vec::new(),
            operators,
            layouts,
            walk: Some(walk),
            sets: Some(sets),
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            roots: budget.device(0, dim * most),
            m1: budget.device(0, 3 * q * q),
            staging: Some(
                budget.pinned(0, [n * n, n * m, 3 * q * q].into_iter().max().unwrap_or(0)),
            ),
            strings_staging: Some(budget.pinned(0, strings)),
        })
    }

    fn compute(
        out: &mut Products,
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
        let ao = one_electron(s, 0..n_atom(s));
        let mut walk = (out.walk.take().expect("laid out once")).carve(lease);
        for (index, case) in r.cases.iter().enumerate() {
            let nroots = case.weights.len();
            let mut operator =
                (out.operators[index].take().expect("the layout is home")).carve(lease);
            staging = upload(held, &case.c, &mut out.c, staging)?;
            staging = upload(held, &case.ci, &mut out.roots, staging)?;
            for (at, set) in case.sets.iter().enumerate() {
                let mut tenants =
                    (out.layouts[index][at].take().expect("the layout is home")).carve(lease);
                let size = tenants.size();
                assert_eq!(
                    size * RANDOM,
                    case.columns.len(),
                    "{} {}: the layout",
                    case.name,
                    set.name
                );
                let mut into = vec![0.0; 3 * n_atom(s) * COLUMNS * COLUMNS];
                let begin = Instant::now();
                tenants.products(
                    &eri.manager,
                    (&s.dims, (&s.basis, &s.aux)),
                    held,
                    (&mut walk, &mut operator),
                    (part(&out.c, 0, n * m), part(&out.h, 0, n * n)),
                    (
                        (&alpha, &beta),
                        part(&out.roots, 0, dim * nroots),
                        &set.weights,
                    ),
                    ((&ao.0, &ao.1), part(&out.m1, 0, 3 * q * q)),
                    (
                        &case.columns[..COLUMNS * size],
                        &case.columns[..COLUMNS * size],
                        Some(&case.columns[3 * size..]),
                    ),
                    &mut into,
                )?;
                let seconds = begin.elapsed().as_secs_f64();
                out.got.push((index, at, into, seconds));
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
        products: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(ProductsS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

/// Check (a), over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn t_z_is_the_harness_t_z_zeta_a_b() {
    let plan = run();
    let s = &plan.bus().shared;
    let r = &s.reference;
    let got = &plan.output(ProductsS).got;
    assert_eq!(
        got.len(),
        (r.cases.iter()).map(|c| c.sets.len()).sum::<usize>(),
        "every set ran"
    );
    let at = |z: usize, i: usize, j: usize| (z * COLUMNS + i) * COLUMNS + j;
    for (case, set, p, seconds) in got {
        let case = &r.cases[*case];
        let set = &case.sets[*set];
        let n = set.want.len();
        let (mut off, mut swap, mut largest) = (0.0_f64, 0.0_f64, 0.0_f64);
        for z in 0..n {
            off = off.max((p[at(z, 0, 1)] - set.want[z]).abs());
            swap = swap.max((p[at(z, 0, 1)] - p[at(z, 1, 0)]).abs());
            largest = largest.max(set.want[z].abs());
        }
        let bar = 2.0 * set.error_bar;
        println!(
            "{} {}: {seconds:.3} s; a·𝒯^z(ζ, ·, b) off `t_z_zeta_a_b_{}` by {off:.2e} of max \
             {largest:.3e} (bar {bar:.2e}); |a·𝒯^z(ζ) b − b·𝒯^z(ζ) a| {swap:.1e}",
            case.name, set.name, set.name
        );
        assert!(
            largest > 0.0 && off <= bar,
            "{} {}: a·𝒯^z(ζ, ·, b) off by {off:e}",
            case.name,
            set.name
        );
    }
}
