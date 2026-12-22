//! `fb_mcscf::fourth_derivative` (tier 4), 𝒬 and ℰ⁽⁴⁾ on the harness's
//! seeded columns, on `casscf_cubic.json`'s `h2o_631g` (root 0) and
//! `h2o_631g_sa2_unequal` (root 1): `casscf_hessian.json`'s stretched
//! water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, its
//! orbitals (rows into the tree's AO order, `pyscf_rows`) and roots, and
//! the harness's unit vectors a, b, c, ζ (`random_{orb,ci,theta}`,
//! columns 0 to 3) in the operator's layout at [`Rotations::Unequal`].
//! One step builds the manager's B; a second runs
//! `ParameterDerivative::value` at each weight set, one-hot at the root
//! and, at the average, (0.7, 0.3), and `FourthDerivative::value` at the
//! four K and the harness's seeded density.
//!
//! - **Check (a)**: 𝒬(ζ, a, b, c) against the harness's
//!   `q_zeta_abc_<set>`, the Richardson difference of the exact gradient
//!   along a, b and c dotted with ζ, within twice its committed
//!   `error_bar` (`docs/casscf_cubic.md`, "The bars").
//! - **The orbital jets' fourth**: ℰ⁽⁴⁾\[I; K_a, K_b, K_c, K_ζ\] against
//!   the harness's `e4_abc_zeta`, within twice its `error_bar`.
//!
//! Not gated (implied by the per-term array): the symmetry under the
//! columns' orderings, printed.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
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
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::fourth_derivative::{FourthDerivative, ParameterDerivative, ParameterSpans, Spans};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::third_derivative::Rotations;
use fb_mcscf::zvector::rotating_pairs;

use crate::common;
use common::pyscf_rows;

/// The harness's cases.
const CASES: [&str; 2] = ["h2o_631g", "h2o_631g_sa2_unequal"];
/// The columns: a, b, c and ζ.
const COLUMNS: usize = 4;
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
    serde_json::from_str(&std::fs::read_to_string(data().join(file)).expect("the fixture"))
        .expect("the fixture")
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// A reference value and its error bar.
struct Reference {
    value: f64,
    error_bar: f64,
}

fn reference(entry: &serde_json::Value) -> Reference {
    Reference {
        value: entry["value"].as_f64().expect("the value"),
        error_bar: entry["error_bar"].as_f64().expect("the error bar"),
    }
}

/// A weight set's reference: 𝒬(ζ, a, b, c).
struct Set {
    name: String,
    weights: Vec<f64>,
    q: Reference,
}

struct Case {
    name: String,
    /// The average's weights, whose layout the columns are in.
    weights: Vec<f64>,
    /// C, the tree's AO rows, and the roots.
    c: Vec<f64>,
    ci: Vec<f64>,
    /// a, b, c and ζ in the operator's layout, side by side.
    columns: Vec<f64>,
    /// K_a, K_b, K_c and K_ζ, `n_mo²` each, side by side.
    kappas: Vec<f64>,
    /// The harness's seeded γ, Γ and ω, and ℰ⁽⁴⁾ there.
    density: (Vec<f64>, Vec<f64>, f64),
    e4: Reference,
    sets: Vec<Set>,
}

/// `columns` of the harness's (orb, ci, theta) in the operator's layout:
/// the packed pairs, each root's d, then Θ_sr for each rotating pair r < s.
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

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    orbitals: (usize, usize, usize),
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

/// One (case, weight set)'s 𝒬(ζ, a, b, c), and at (b, ζ, c, a).
struct Got {
    q: f64,
    permuted: f64,
}

struct Probe {
    got: Vec<(usize, usize, Got)>,
    /// Each case's ℰ⁽⁴⁾ at the four K.
    e4: Vec<f64>,
    layouts: Vec<Option<(ParameterSpans, Spans)>>,
    sets: Option<(Span<u64>, Span<u64>)>,
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    columns: DeviceBuf<f64>,
    kappas: DeviceBuf<f64>,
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
        let m = s.orbitals.0;
        let least = EriManager::transform_least(&s.dims, (m, m));
        on.bytes(EriS, least.0, least.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Probe> {
        let (m, nc, a) = s.orbitals;
        let n = s.dims.n_ao;
        EriManager::transform_fits(&s.dims, (m, m), None)?;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let layouts = (s.cases.iter())
            .map(|case| {
                let q = ParameterSpans::new(
                    (&mut device, &mut pinned),
                    &s.dims,
                    (&s.alpha, &s.beta),
                    (m, nc, a),
                    case.weights.len(),
                );
                Some((
                    q,
                    Spans::new((&mut device, &mut pinned), &s.dims, (m, nc, a)),
                ))
            })
            .collect();
        let sets = (
            device.span(DeviceStringSet::staging_len(&s.alpha)),
            device.span(DeviceStringSet::staging_len(&s.beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let widest = (s.cases.iter()).map(|c| c.columns.len()).max().unwrap_or(0);
        let kappas = COLUMNS * m * m;
        let roots = (s.cases.iter()).map(|c| c.ci.len()).max().unwrap_or(0);
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        Ok(Probe {
            got: Vec::new(),
            e4: Vec::new(),
            layouts,
            sets: Some(sets),
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            roots: budget.device(0, roots),
            columns: budget.device(0, widest),
            kappas: budget.device(0, kappas),
            staging: Some(budget.pinned(0, widest.max(n * n).max(n * m).max(roots).max(kappas))),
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
        let (n, m) = (s.dims.n_ao, s.orbitals.0);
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
        for (index, case) in s.cases.iter().enumerate() {
            let (q_spans, e4_spans) = out.layouts[index].take().expect("the layout is home");
            let mut tenants = q_spans.carve(lease);
            let mut e4_tenants = e4_spans.carve(lease);
            staging = upload(held, &case.c, &mut out.c, staging)?;
            staging = upload(held, &case.ci, &mut out.roots, staging)?;
            staging = upload(held, &case.columns, &mut out.columns, staging)?;
            staging = upload(held, &case.kappas, &mut out.kappas, staging)?;
            let size = case.columns.len() / COLUMNS;
            let column = |i: usize| part(&out.columns, i * size, size);
            let (a_col, b_col, c_col, zeta) = (column(0), column(1), column(2), column(3));
            let point = (part(&out.c, 0, n * m), part(&out.h, 0, n * n));
            let roots = part(&out.roots, 0, case.ci.len());
            for (at, set) in case.sets.iter().enumerate() {
                let mut q = ParameterDerivative::new(
                    &eri.manager,
                    (&s.dims, &s.basis),
                    held,
                    point,
                    (&alpha, &beta),
                    (roots, &set.weights[..], Rotations::Unequal),
                    &mut tenants,
                )?;
                assert_eq!(q.size(), size, "the columns are the operator's");
                let value = q.value(held, [&zeta, &a_col, &b_col, &c_col])?;
                let permuted = q.value(held, [&b_col, &zeta, &c_col, &a_col])?;
                out.got.push((index, at, Got { q: value, permuted }));
            }
            let mut fourth = FourthDerivative::new(
                &eri.manager,
                (&s.dims, &s.basis),
                held,
                point.0,
                &mut e4_tenants,
            )?;
            let k = |i: usize| part(&out.kappas, i * m * m, m * m);
            let (gamma, gamma2, omega) = &case.density;
            out.e4.push(fourth.value(
                held,
                (gamma, gamma2, *omega),
                [&k(0), &k(1), &k(2), &k(3)],
            )?);
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

/// The plan on gpu0, budgeted and run.
#[allow(clippy::too_many_lines, reason = "the fixture's point, then the plan")]
fn run() -> Plan<Run> {
    let harness = json("casscf_cubic.json");
    let points = json("casscf_hessian.json");
    let point = |name: &serde_json::Value| {
        (points["cases"].as_array().expect("cases").iter())
            .find(|c| c["name"] == *name)
            .expect("the point")
            .clone()
    };
    let entries: Vec<(serde_json::Value, serde_json::Value)> = CASES
        .iter()
        .map(|name| {
            let case = (harness["cases"].as_array().expect("cases").iter())
                .find(|c| c["name"] == *name)
                .expect("the case")
                .clone();
            let at = point(&case["point"]["case"]);
            (case, at)
        })
        .collect();
    let first = &entries[0].1;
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
    let molecule = Molecule::new(atoms, 0, 1);
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let dim = size("na") * size("nb");
    let electrons = floats(&first["nelecas"]);
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let count = Pairs::new(m, nc, a).unwrap().count();
    let cases = (entries.iter())
        .map(|(case, at)| {
            assert_eq!(at["basis"], "6-31g");
            assert_eq!(at["aux_basis"], "cc-pvdz-jkfit");
            assert_eq!(at["atoms"], first["atoms"], "one molecule");
            let weights = floats(&case["weights"]);
            assert_eq!(floats(&at["weights"]), weights);
            let file = |key: &str| read(at["arrays"][key].as_str().expect("an array"));
            let pyscf = file("c");
            let mut c = vec![0.0; n * m];
            for (to, &from) in order.iter().enumerate() {
                for i in 0..m {
                    c[to + n * i] = pyscf[from + n * i];
                }
            }
            let input = |key: &str| match case["inputs"][key].as_str() {
                Some(name) => read(name),
                // No Θ where no pair rotates.
                None => Vec::new(),
            };
            let columns = pack(
                (
                    &input("random_orb"),
                    &input("random_ci"),
                    &input("random_theta"),
                ),
                (m, nc, a),
                dim,
                &weights,
                COLUMNS,
            );
            let r = weights.len();
            let slots = Rotations::Unequal.slots(&weights);
            assert_eq!(columns.len(), COLUMNS * (count + dim * r + slots));
            let root = case["root"].as_u64().expect("the root") as usize;
            let mut one_hot = vec![0.0; r];
            one_hot[root] = 1.0;
            assert_eq!(
                Rotations::Unequal.slots(&one_hot),
                slots,
                "the root's layout is the average's"
            );
            let mut sets = vec![("root", one_hot)];
            if r > 1 {
                sets.push(("sa", weights.clone()));
            }
            let sets = (sets.into_iter())
                .map(|(name, w)| Set {
                    name: name.to_owned(),
                    weights: w,
                    q: reference(&case["arrays"][format!("q_zeta_abc_{name}")]),
                })
                .collect();
            let omega = case["inputs"]["omega"].as_f64().expect("ω");
            Case {
                name: case["name"].as_str().expect("a name").to_owned(),
                weights,
                c,
                ci: file("ci")[..dim * r].to_vec(),
                columns,
                kappas: input("random_orb")[..COLUMNS * m * m].to_vec(),
                density: (input("gamma"), input("gamma2"), omega),
                e4: reference(&case["arrays"]["e4_abc_zeta"]),
                sets,
            }
        })
        .collect();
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
            orbitals: (m, nc, a),
            alpha,
            beta,
            cases,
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

/// Both checks, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_parameters_fourth_derivative_is_the_harness_q_zeta_abc() {
    let plan = run();
    let s = &plan.bus().shared;
    let probe = plan.output(ProbeS);
    assert_eq!(
        probe.got.len(),
        s.cases.iter().map(|c| c.sets.len()).sum::<usize>(),
        "every weight set ran"
    );
    assert_eq!(probe.e4.len(), s.cases.len(), "every case's ℰ⁽⁴⁾ ran");
    for (case, e4) in s.cases.iter().zip(&probe.e4) {
        let (bar, off) = (2.0 * case.e4.error_bar, (e4 - case.e4.value).abs());
        println!(
            "{}: ℰ⁽⁴⁾[K_a, K_b, K_c, K_ζ] {e4:.12} against {:.12}, off {off:.2e} (bar {bar:.2e})",
            case.name, case.e4.value
        );
        assert!(off <= bar, "ℰ⁽⁴⁾, {}: off by {off:e}", case.name);
    }
    for (case, set, got) in &probe.got {
        let case = &s.cases[*case];
        let set = &case.sets[*set];
        let (bar, off) = (2.0 * set.q.error_bar, (got.q - set.q.value).abs());
        println!(
            "{} {}: 𝒬(ζ, a, b, c) {:.12} against {:.12}, off {off:.2e} (bar {bar:.2e}); \
             at (b, ζ, c, a) off {:.1e}",
            case.name,
            set.name,
            got.q,
            set.q.value,
            (got.q - got.permuted).abs()
        );
        assert!(
            off <= bar,
            "check (a), {} {}: off by {off:e}",
            case.name,
            set.name
        );
    }
}
