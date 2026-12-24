//! `fb_mcscf::df_cubic::{k1, k0}` at a state average's root (tier 4,
//! `docs/casscf_cubic.md`, "A state average's root", "The bars"), on the
//! CASSCF cubic's harness (`casscf_cubic.json`,
//! `tools/emit/casscf_cubic_prototype.py`): `casscf_hessian.json`'s
//! stretched water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals,
//! at each case's committed orbitals and CI (rows into the tree's AO
//! order, `pyscf_rows`) and the harness's converged λ^x, z and z^x, loaded
//! and never solved, in the operator's layout at `Rotations::Every`. One
//! step builds the manager's B; a second runs both groups at each of the
//! case's variants.
//!
//! - **Check (a)**: `h2o_631g_sa2_unequal` root 1 at (0.7, 0.3), z and
//!   z^x loaded, against the harness's `e1` and `e0`, each element within
//!   twice the array's error bar plus the device side's rounding,
//!   `ε κ(M) max|e|`, κ(M) = 2e6 the JKFIT metric's conditioning
//!   (`cubic_exyz_device.rs`).
//! - **Path agreement**: `h2o_631g` root 0 as an average of one root at
//!   weight 1, z = z^x = 0, equals the state-specific groups, within
//!   1e-10 of the largest element (`docs/testing.md`, "Acceptance
//!   criteria").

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
use fb_mcscf::df_cubic::{K10Inputs, K10Spans, k0, k1, k10_least};

use crate::common;
use common::pyscf_rows;

/// The ring of the manager's passes.
const RING: usize = 2;
/// The JKFIT set's metric conditioning, which a fitted term's rounding carries.
const KAPPA: f64 = 2e6;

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
/// layout at every pair: the packed pairs, each of `r` roots' d, then
/// Θ_sr for each pair r < s.
fn pack(
    (orb, ci, theta): (&[f64], &[f64], &[f64]),
    (m, nc, a): (usize, usize, usize),
    (dim, r): (usize, usize),
    columns: usize,
) -> Vec<f64> {
    let o = nc + a;
    let mut out = Vec::new();
    for col in 0..columns {
        let k = &orb[col * m * m..][..m * m];
        for s in 0..o {
            for p in (if s < nc { nc } else { o })..m {
                out.push(k[p + m * s]);
            }
        }
        out.extend_from_slice(&ci[col * dim * r..][..dim * r]);
        for low in 0..r {
            for high in low + 1..r {
                out.push(theta[col * r * r + high + r * low]);
            }
        }
    }
    out
}

/// A harness array, `[x, y, z]` at `x + n3 (y + n3 z)`, and its error bar.
struct Want {
    value: Vec<f64>,
    error_bar: f64,
}

/// One run of both groups: the average's weights and the root, and z and
/// z^x, or the state-specific.
struct Variant {
    average: Option<(Vec<f64>, usize)>,
    z: Option<(Vec<f64>, Vec<f64>)>,
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    molecule: Molecule,
    /// `(n_mo, n_core, n_act)`.
    orbitals: (usize, usize, usize),
    sets: (StringSet, StringSet),
    /// C in the tree's AO order and the roots.
    c: Vec<f64>,
    ci: Vec<f64>,
    /// λ^x in the operator's layout, a column a coordinate.
    lambda: Vec<f64>,
    variants: Vec<Variant>,
    /// The harness's e1 and e0, for check (a).
    want: Option<(Want, Want)>,
}

impl Shared {
    fn n_atom(&self) -> usize {
        self.molecule.natoms() as usize
    }
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    groups: Slot<Groups>,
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

/// The manager and, on gpu0, the metric, h, C, the roots and M¹.
struct Eri {
    manager: EriManager,
    metric: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    c: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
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
        let (q, n) = (s.dims.n_aux, s.dims.n_ao);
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
        let most = (3 * q * q).max(n * n).max(s.c.len()).max(s.ci.len());
        Ok(Eri {
            manager,
            metric: budget.device(0, q * q),
            h: budget.device(0, n * n),
            c: budget.device(0, s.c.len()),
            roots: budget.device(0, s.ci.len()),
            m1: budget.device(0, 3 * q * q),
            staging: Some(budget.pinned(0, most)),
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
        let mut m1 = vec![0.0; 3 * s.dims.n_aux.pow(2)];
        metric_derivative_into(&s.aux, &mut m1);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.metric, &mut out.metric, staging)?;
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.c, &mut out.c, staging)?;
        staging = upload(held, &s.ci, &mut out.roots, staging)?;
        out.staging = Some(upload(held, &m1, &mut out.m1, staging)?);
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

/// Each variant's groups k = 1 and k = 0, `(3 n_atom)³` at `(x 3 n_atom +
/// y) 3 n_atom + z`, and each one's seconds.
struct Groups {
    got: Vec<Got>,
    spans: Vec<K10Spans>,
    sets: Option<(Span<u64>, Span<u64>)>,
    strings: Option<PinnedBuf<u64>>,
}

/// A variant's e1 and e0 and each one's seconds.
struct Got {
    e1: Vec<f64>,
    e0: Vec<f64>,
    seconds: (f64, f64),
}

#[derive(Clone, Copy)]
struct GroupsS;

impl Step<Run> for GroupsS {
    const NAME: &'static str = "casscf_cubic_response";
    type Output = Groups;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Groups> {
        &bus.groups
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = k10_least(&s.dims, &s.aux, s.orbitals.0);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Groups> {
        let n_atom = s.n_atom();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let spans = (s.variants.iter())
            .map(|v| {
                K10Spans::new(
                    (&mut device, &mut pinned),
                    (&s.dims, n_atom),
                    s.orbitals,
                    &s.sets,
                    n_atom,
                    v.average.as_ref().map(|(w, root)| (&w[..], *root)),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let (alpha, beta) = &s.sets;
        let sets = (
            device.span(DeviceStringSet::staging_len(alpha)),
            device.span(DeviceStringSet::staging_len(beta)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        let strings = DeviceStringSet::staging_len(alpha).max(DeviceStringSet::staging_len(beta));
        Ok(Groups {
            got: Vec::new(),
            spans,
            sets: Some(sets),
            strings: Some(budget.pinned(0, strings)),
        })
    }

    fn compute(
        out: &mut Groups,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let eri = view.read(EriS);
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (spans_a, spans_b) = out.sets.take().expect("laid out once");
        let (alpha, beta) = &s.sets;
        let mut sets = (
            DeviceStringSet::new(lease.device(0, spans_a), alpha),
            DeviceStringSet::new(lease.device(0, spans_b), beta),
        );
        let mut strings = out.strings.take().expect("the staging is home");
        for (device, set) in [(&mut sets.0, alpha), (&mut sets.1, beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings = Some(strings);
        let first = {
            let atoms = 0..s.n_atom();
            let len = 3 * atoms.len() * n * n;
            let (mut sx, mut hx, mut vx) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
            overlap_derivative_into(&s.basis, atoms.clone(), &mut sx);
            kinetic_derivative_into(&s.basis, atoms.clone(), &mut hx);
            potential_en_derivative_into(&s.basis, &point_charges(&s.molecule), atoms, &mut vx);
            hx.iter_mut().zip(&vx).for_each(|(t, v)| *t += v);
            (sx, hx)
        };
        let n3 = 3 * s.n_atom();
        for (variant, spans) in s.variants.iter().zip(std::mem::take(&mut out.spans)) {
            let input = K10Inputs {
                basis: (&s.basis, &s.aux),
                h_c: (part(&eri.h, 0, n * n), part(&eri.c, 0, s.c.len())),
                roots: part(&eri.roots, 0, s.ci.len()),
                first: (&first.0, &first.1),
                m1: part(&eri.m1, 0, 3 * q * q),
                lambda: &s.lambda,
                z: variant.z.as_ref().map(|(z, zx)| (&z[..], &zx[..])),
            };
            let mut tenants = spans.carve(lease);
            let (mut e1, mut e0) = (vec![0.0; n3.pow(3)], vec![0.0; n3.pow(3)]);
            let start = Instant::now();
            k1(
                &eri.manager,
                &s.dims,
                held,
                (&mut tenants, (&sets.0, &sets.1)),
                &input,
                0..n3,
                &mut e1,
            )?;
            let middle = Instant::now();
            k0(
                &eri.manager,
                &s.dims,
                held,
                (&mut tenants, (&sets.0, &sets.1)),
                &input,
                0..n3,
                &mut e0,
            )?;
            let seconds = (
                (middle - start).as_secs_f64(),
                middle.elapsed().as_secs_f64(),
            );
            out.got.push(Got { e1, e0, seconds });
        }
        Ok(())
    }

    no_files!();
}

/// The harness's case `name` as a plan of its variants, budgeted and run:
/// at an average, the average's root with z and z^x loaded; state-specific,
/// the root alone and as an average of one root at weight 1, z = z^x = 0.
fn run(name: &str) -> Plan<Run> {
    let hessian = json("casscf_hessian.json");
    let cubic = json("casscf_cubic.json");
    let harness = (cubic["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == name)
        .expect("the case");
    let point = (hessian["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == harness["point"]["case"])
        .expect("the point");
    assert_eq!(point["basis"], "6-31g");
    assert_eq!(point["aux_basis"], "cc-pvdz-jkfit");
    let weights = floats(&harness["weights"]);
    let root = harness["root"].as_u64().expect("the root") as usize;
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
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let size = |key: &str| point[key].as_u64().expect("a size") as usize;
    let electrons = floats(&point["nelecas"]);
    let orbitals = (size("nmo"), size("ncore"), size("ncas"));
    let m = orbitals.0;
    let (dim, r) = (size("na") * size("nb"), weights.len());
    let n3 = 3 * molecule.natoms() as usize;

    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let pyscf = read(point["arrays"]["c"].as_str().expect("C"));
    let mut c = pyscf.clone();
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + n * i] = pyscf[from + n * i];
        }
    }
    let vector = |key: &str| {
        harness["vectors"][key]
            .as_str()
            .map(read)
            .unwrap_or_default()
    };
    let columns = |key: &str, count: usize| {
        pack(
            (
                &vector(&format!("{key}_orb")),
                &vector(&format!("{key}_ci")),
                &vector(&format!("{key}_theta")),
            ),
            orbitals,
            (dim, r),
            count,
        )
    };
    let lambda = columns("lambda", n3);
    let (variants, want) = if r > 1 {
        let want = |key: &str| {
            let entry = &harness["arrays"][key];
            Want {
                value: read(entry["file"].as_str().expect("the file")),
                error_bar: entry["error_bar"].as_f64().expect("an error bar"),
            }
        };
        let variant = Variant {
            average: Some((weights, root)),
            z: Some((columns("z", 1), columns("zx", n3))),
        };
        (vec![variant], Some((want("e1"), want("e0"))))
    } else {
        let zero = (vec![0.0; lambda.len() / n3], vec![0.0; lambda.len()]);
        let variants = vec![
            Variant {
                average: None,
                z: None,
            },
            Variant {
                average: Some((weights, root)),
                z: Some(zero),
            },
        ];
        (variants, None)
    };

    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for s in 0..=p {
            let v = packed[p * (p + 1) / 2 + s];
            metric[p + q * s] = v;
            metric[s + q * p] = v;
        }
    }
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = point_charges(&molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for s in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + s] + potential[p * (p + 1) / 2 + s];
            h[p + n * s] = v;
            h[s + n * p] = v;
        }
    }
    let shared = Shared {
        sets: (
            StringSet::new(orbitals.2, electrons[0] as usize).unwrap(),
            StringSet::new(orbitals.2, electrons[1] as usize).unwrap(),
        ),
        basis,
        aux,
        dims,
        metric,
        h,
        molecule,
        orbitals,
        c,
        ci: read(point["arrays"]["ci"].as_str().expect("the roots"))[..dim * r].to_vec(),
        lambda,
        variants,
        want,
    };

    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared,
        eri: Slot::new(),
        groups: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(GroupsS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

/// Check (a): the average's root's groups k = 1 and k = 0 at the loaded
/// λ^x, z and z^x against the harness's e1 and e0.
///
/// Slow (`docs/testing.md`, "Slow cases"): both groups at every variant of the
/// case; `the_k1_and_k0_groups_are_the_harness_e1_and_e0` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_average_roots_k1_and_k0_are_the_harness_e1_and_e0() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    let case = "h2o_631g_sa2_unequal";
    let plan = run(case);
    let s = &plan.bus().shared;
    let Got { e1, e0, seconds } = &plan.output(GroupsS).got[0];
    let (want1, want0) = s.want.as_ref().expect("the harness's arrays");
    let n3 = 3 * s.n_atom();
    let at = |x: usize, y: usize, z: usize| (x * n3 + y) * n3 + z;
    for (name, ours, want, seconds) in [("e1", e1, want1, seconds.0), ("e0", e0, want0, seconds.1)]
    {
        let top = largest(&want.value);
        let bar = 2.0 * want.error_bar + f64::EPSILON * KAPPA * top;
        let mut gap = 0.0_f64;
        for x in 0..n3 {
            for y in 0..n3 {
                for z in 0..n3 {
                    let v = ours[at(x, y, z)];
                    gap = gap.max((v - want.value[x + n3 * (y + n3 * z)]).abs());
                }
            }
        }
        println!(
            "{case} {name}: {gap:.2e} of max {top:.3e} (bar {bar:.2e}, error bar {:.1e}); \
             {seconds:.2} s",
            want.error_bar
        );
        assert!(top > 0.0 && gap <= bar, "{name} is off by {gap:e}");
    }
}

/// Path agreement: an average of one root at weight 1, z = z^x = 0, is the
/// state-specific groups.
///
/// Slow (`docs/testing.md`, "Slow cases"): both groups at every variant of the
/// case; `the_k1_and_k0_groups_are_the_harness_e1_and_e0` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_root_at_weight_one_is_the_state_specific_k1_and_k0() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    let case = "h2o_631g";
    let plan = run(case);
    let got = &plan.output(GroupsS).got;
    let (specific, average) = (&got[0], &got[1]);
    for (name, ours, theirs, seconds) in [
        ("e1", &average.e1, &specific.e1, average.seconds.0),
        ("e0", &average.e0, &specific.e0, average.seconds.1),
    ] {
        let top = largest(theirs);
        let gap = (ours.iter().zip(theirs.iter())).fold(0.0_f64, |g, (a, b)| g.max((a - b).abs()));
        println!("{case} {name}: {gap:.2e} of max {top:.3e}; {seconds:.2} s");
        assert!(top > 0.0 && gap <= 1e-10 * top, "{name} is off by {gap:e}");
    }
}
