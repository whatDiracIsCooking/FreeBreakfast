//! `EriManager::lambda_derivative`, the store against the derivative
//! three-index integrals with one orbital index open (tier 4), on a skew
//! water (no symmetry to hide a sign) in cc-pVDZ / cc-pVDZ-JKFIT,
//! unscreened (`data/lambda_derivative_reference.py`). Each run is a plan of
//! two steps on GPU 0, or on every GPU of a list, as the steps run them: one
//! that builds the manager, and a probe that calls it, carrying each run's
//! matrices out.
//!
//! **The bar** is `n_aux n_ao ε` of the largest element: each element of Z
//! is a sum of at most `n_aux n_ao` products of the derivative integrals and
//! the weight, and both sides of each comparison round so. The call solves
//! nothing, so no condition number enters. It is 6.2e-13 of the largest
//! element here.
//!
//! - **Against PySCF.** At a seeded store of `k = n_ao` columns and two
//!   Coulomb pairs, every coordinate's matrix against the reference's,
//!   libcint's derivative integrals against the same weight. At the DF-RHF
//!   store (`k = n_occ`, its occupied orbitals on both sides, the fitted
//!   occupied pairs and one pair `(d, 2 C Cᵀ)`), against the reference's
//!   `(J_a − ½ K_a) D`.
//! - **The sum over the atoms per axis** is zero: the integrals are
//!   translationally invariant, and the weight does not move.
//! - **One atom a run at the narrowest buffer** against every atom in one
//!   run with the buffer unset: the least `[eri] mem_per_gpu` that holds
//!   the call, so each run's aux atoms outside it build only the cells with
//!   a shell on its atom.
//! - **Every GPU against one.** Over two logical GPUs of one card (tier
//!   4) and two devices (tier 5): the call runs on gpu0 alone, so the
//!   other GPUs change nothing.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, Store};

/// One of the reference's cases.
#[derive(Clone)]
struct Case {
    /// The store's widths, `(n_occ, k)`, and its pairs.
    widths: (usize, usize),
    pairs: usize,
    /// The factors, `n_ao × n_occ` and `n_ao × k`; the store,
    /// `n_aux × n_occ × k`; the pairs' vectors, `n_aux` each, and
    /// densities, `n_ao²` each; and Z, `n_ao²` a coordinate.
    left: Vec<f64>,
    right: Vec<f64>,
    store: Vec<f64>,
    v: Vec<f64>,
    dm: Vec<f64>,
    z: Vec<f64>,
}

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The molecule and `lambda_derivative.json`'s case `name`.
fn case(name: &str) -> (Molecule, Case) {
    let c: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("lambda_derivative.json")).expect("the manifest"),
    )
    .expect("the manifest is JSON");
    let atoms = c["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|a| {
            let at: Vec<f64> = a["coord"]
                .as_array()
                .expect("a coordinate")
                .iter()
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
    let c = &c[name];
    let read = |key: &str| {
        fb_io::npy::read_npy(&data().join(c[key].as_str().expect("a file")))
            .expect("the array")
            .data
    };
    let width = |key: &str| c[key].as_u64().expect("a width") as usize;
    let case = Case {
        widths: (width("n_occ"), width("k")),
        pairs: width("pairs"),
        left: read("left"),
        right: read("right"),
        store: read("store"),
        v: read("v"),
        dm: read("dm"),
        z: read("z"),
    };
    (Molecule::new(atoms, 0, 1), case)
}

/// What every step of a plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    case: Case,
    /// `[eri] mem_per_gpu`, unset the default, and the atoms a run.
    mem_per_gpu: Option<u64>,
    most: usize,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<ProbeOutput>,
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

/// The manager and the metric it is built from.
struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

/// The manager's lock and every GPU's.
fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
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
        let least =
            EriManager::lambda_derivative_least(&s.dims, &s.aux, s.case.widths, s.case.pairs);
        let manager = EriManager::new(
            &s.dims,
            1,
            2,
            s.mem_per_gpu,
            (0.0, false, false),
            least,
            budget,
        );
        lock_eri_and_every_gpu(budget);
        Ok(Eri {
            manager,
            metric: (0..budget.gpus())
                .map(|g| budget.device(g, q * q))
                .collect(),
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
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&s.metric);
        for (g, metric) in out.metric.iter_mut().enumerate() {
            staging = held.gpu(g).stream().upload(metric, staging)?.sync()?;
        }
        out.staging = Some(staging);
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            &out.metric,
            held,
            streams,
            scratch,
        )
    }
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
}

/// The probe's buffers and what it leaves on the host.
struct ProbeOutput {
    left: DeviceBuf<f64>,
    right: DeviceBuf<f64>,
    dm: DeviceBuf<f64>,
    slab: DeviceBuf<f64>,
    h_left: Option<PinnedBuf<f64>>,
    h_right: Option<PinnedBuf<f64>>,
    h_dm: Option<PinnedBuf<f64>>,
    h_slab: Option<PinnedBuf<f64>>,
    /// The runs `carry` was handed, in order.
    runs: Vec<Range<usize>>,
    /// Every coordinate's matrix, `3 n_atom` of them.
    z: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let n = s.dims.n_ao;
        let (n_occ, k) = s.case.widths;
        let n_atom = s.basis.natoms() as usize;
        let (device, pinned) = EriManager::gradient_scratch(&s.dims, n_atom);
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        EriManager::lambda_derivative_fits(
            &s.dims,
            &s.aux,
            s.case.widths,
            s.case.pairs,
            s.mem_per_gpu,
        )?;
        let (slab, dm) = (3 * s.most * n * n, s.case.pairs * n * n);
        Ok(ProbeOutput {
            left: budget.device(0, n * n_occ),
            right: budget.device(0, n * k),
            dm: budget.device(0, dm),
            slab: budget.device(0, slab),
            h_left: Some(budget.pinned(0, n * n_occ)),
            h_right: Some(budget.pinned(0, n * k)),
            h_dm: Some(budget.pinned(0, dm)),
            h_slab: Some(budget.pinned(0, slab)),
            runs: Vec::new(),
            z: vec![0.0; 3 * n_atom * n * n],
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let n2 = n * n;
        let gpu = held.gpu(0);
        for (h, from, to) in [
            (&mut out.h_left, &s.case.left, &mut out.left),
            (&mut out.h_right, &s.case.right, &mut out.right),
            (&mut out.h_dm, &s.case.dm, &mut out.dm),
        ] {
            let mut staged = h.take().expect("the staging is home");
            staged.copy_from_slice(from);
            *h = Some(gpu.stream().upload(to, staged)?.sync()?);
        }
        let coulomb: Vec<_> = (0..s.case.pairs)
            .map(|r| (&s.case.v[r * q..(r + 1) * q], part(&out.dm, r * n2, n2)))
            .collect();
        let eri = view.read(EriS);
        let (z, h_slab, runs) = (&mut out.z, &mut out.h_slab, &mut out.runs);
        eri.manager.lambda_derivative(
            &s.dims,
            (&s.basis, &s.aux),
            held,
            scratch,
            &coulomb,
            Store {
                slab: &s.case.store,
                left: part(&out.left, 0, out.left.len()),
                right: part(&out.right, 0, out.right.len()),
                scale: -1.0,
            },
            (&mut out.slab, s.most),
            |gpu, atoms, matrices| {
                runs.push(atoms.clone());
                let h = h_slab.take().expect("the slab's staging is home");
                let h = gpu.stream().download(h, &matrices)?.sync()?;
                let (at, len) = (3 * atoms.start * n2, 3 * atoms.len() * n2);
                z[at..at + len].copy_from_slice(&h[..len]);
                *h_slab = Some(h);
                Ok(())
            },
        )
    }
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
}

/// The case's orbital and aux sets, primitive-normalized as the steps
/// place them.
fn bases(molecule: &Molecule) -> (BasisSet, BasisSet) {
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(molecule)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(molecule)
        .unwrap();
    (basis, aux)
}

/// The plan on a GPU on each device of `devices` at `case`, at `[eri]
/// mem_per_gpu` and `most` atoms a run: the runs `carry` saw and every
/// coordinate's matrix.
fn run_on(
    devices: &[i32],
    (molecule, case): (&Molecule, &Case),
    (mem_per_gpu, most): (Option<u64>, usize),
) -> (Vec<Range<usize>>, Vec<f64>) {
    let (basis, aux) = bases(molecule);
    let dims = EriDims::count(&basis, Some(&aux));
    let q = dims.n_aux;
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let caps = Caps::read(devices, &vec![None; devices.len()], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            case: case.clone(),
            mem_per_gpu,
            most,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let probe = plan.output(Probe);
    (probe.runs.clone(), probe.z.clone())
}

/// The bar, `n_aux n_ao ε` of the reference's largest element, and that
/// element (module docs).
fn bar(molecule: &Molecule, case: &Case) -> (f64, f64) {
    let (basis, aux) = bases(molecule);
    let dims = EriDims::count(&basis, Some(&aux));
    let largest = case.z.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let unit = (dims.n_aux * dims.n_ao) as f64 * f64::EPSILON;
    (unit * largest, largest)
}

/// The largest difference of `a` from `b`.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert!(a.iter().all(|v| v.is_finite()), "not finite");
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// Against PySCF at the seeded store and at the DF-RHF store, the sum over
/// the atoms per axis, and one atom a run at the narrowest buffer against
/// every atom in one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn store_against_derivative_integrals_matches_pyscf_sums_to_zero_and_one_atom_a_run() {
    for name in ["seeded", "hf"] {
        let (molecule, case) = case(name);
        let n_atom = molecule.atoms().len();
        let (bar, largest) = bar(&molecule, &case);
        let (runs, all) = run_on(&[0], (&molecule, &case), (None, n_atom));
        assert_eq!(runs, vec![0..n_atom], "{name}: every atom in one run");
        let off = worst(&all, &case.z);
        println!(
            "{name}: max |Z| = {largest:.3e}, max |against PySCF| = {off:.2e}, bar {bar:.2e}, \
             {:.2e} of it",
            off / largest
        );
        assert!(largest > 1.0, "{name}: the matrices are not empty");
        assert!(off <= bar, "{name}: against PySCF: {off:e} over {bar:e}");

        let blk = all.len() / (3 * n_atom);
        for k in 0..3 {
            let drift = (0..blk)
                .map(|i| (0..n_atom).map(|a| all[(3 * a + k) * blk + i]).sum::<f64>())
                .fold(0.0_f64, |m, v: f64| m.max(v.abs()));
            println!("{name}: axis {k}: max |Σ_A Z^[3A+k]| = {drift:.2e}");
            assert!(drift <= bar, "{name}: axis {k}: {drift:e} over {bar:e}");
        }
        if name != "seeded" {
            continue;
        }
        let (basis, aux) = bases(&molecule);
        let dims = EriDims::count(&basis, Some(&aux));
        let least =
            EriManager::lambda_derivative_least(&dims, &aux, case.widths, case.pairs).0 as u64;
        let narrowest = EriManager::least_mem_per_gpu(&dims, 1, 2).max(least);
        let (runs, one) = run_on(&[0], (&molecule, &case), (Some(narrowest), 1));
        let singles: Vec<_> = (0..n_atom).map(|a| a..a + 1).collect();
        assert_eq!(runs, singles, "one atom a run");
        let off = worst(&one, &all);
        println!("one atom a run at {narrowest} bytes against one run: {off:.2e}");
        assert!(off <= bar, "one atom a run: {off:e} over {bar:e}");
    }
}

/// The call on a GPU on each of `devices` against one GPU, every atom in
/// one run, at the seeded store.
fn across_gpus_against_one(devices: &[i32]) {
    let (molecule, case) = case("seeded");
    let n_atom = molecule.atoms().len();
    let (bar, _) = bar(&molecule, &case);
    let (_, one) = run_on(&[0], (&molecule, &case), (None, n_atom));
    let (runs, many) = run_on(devices, (&molecule, &case), (None, n_atom));
    assert_eq!(runs, vec![0..n_atom], "every atom in one run");
    let off = worst(&many, &one);
    println!("{devices:?} against one GPU: {off:.2e}");
    assert!(off <= bar, "{devices:?}: {off:e} over {bar:e}");
}

/// Two logical GPUs of one card against one GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_give_one_gpus_store_against_derivative_integrals() {
    across_gpus_against_one(&[0, 0]);
}

/// And two devices.
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_two_devices_give_one_gpus_store_against_derivative_integrals() {
    across_gpus_against_one(&[0, 1]);
}
