//! `EriManager::active_space`, the active-space integrals over density
//! fitting (tier 4), on the skew water of `data/active_space.json` in
//! cc-pVDZ / cc-pVDZ-JKFIT, unscreened, at PySCF's DF-RHF orbitals with a
//! core of one orbital and an active space of six. The run is a plan of
//! two steps, as the steps run them: one that builds the manager's B from
//! the host's metric, made at the least its reader demands
//! (`Budget::demand`), and a probe, the model reader, that declares the
//! call's least (`EriManager::active_space_least`), uploads the orbitals
//! and the core Hamiltonian, and calls it.
//!
//! - **Against the dense formula over B.** E_core, h_eff, (tu|vw), ppaa
//!   and papa against the same quantities summed on the host from the
//!   run's own B read back whole (`EriManager::b_whole`), carried to the
//!   orbitals whole (`B_Q,pq = (Cᵀ B_Q C)_pq`), each within 1e-12 of its
//!   largest element's magnitude: the same sums in another order,
//!   rounding alone (`cpp-final:test/gtest/active_space_gpu.cpp`'s bar).
//!   An element is a sum over `n_aux = 116` products of transformed rows,
//!   each a double sum over `n_ao² = 576` terms: `≈ 700 ε ≈ 1.6e-13` of
//!   the terms' magnitudes, with a factor for the orders the gemms, the
//!   passes and the host take.
//! - **Against PySCF.** The same five against PySCF's DF-CASSCF over the
//!   same aux set (`tools/emit/active_integrals_reference.py`), within
//!   1e-10 of each one's largest element: the same approximation on both
//!   sides, the tree's B and PySCF's fitted factor parting by the metric's
//!   and the integrals' rounding (the C++ test's bar).
//! - **With no core.** At `n_core = 0`, the same six orbitals counted from
//!   C's first column: no core pass runs, E_core is nuclear repulsion
//!   alone, exactly, and h_eff is h in the active basis, all against the
//!   dense formula over B at its bar. PySCF's reference has a core, so it
//!   is not this case's.
//! - **At its least memory.** `[eri] mem_per_gpu` at the smallest the call
//!   accepts (`EriManager::active_space_fits`) and the manager's passes
//!   hold (`EriManager::least_mem_per_gpu`): no resident rows of B
//!   (asserted), so every pass streams B from the host, and the pinned
//!   staging L goes up through at its least. Against the dense formula
//!   over B and against PySCF, each at its bar: B is built under the limit
//!   too, which only PySCF's reference sees.
//!
//! The outputs start as NaN, so an element the call did not write fails
//! every case.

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
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    Span,
};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{
    ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager, pair_columns,
};

/// The bar against the dense formula over the run's own B, relative to
/// each quantity's largest element.
const B_BAR: f64 = 1e-12;
/// The bar against PySCF's DF-CASSCF over the same aux set, relative.
const PYSCF_BAR: f64 = 1e-10;
/// The ring of the manager's passes.
const RING: usize = 2;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The reference: the case's sizes, its inputs (the tree's normalization)
/// and PySCF's five quantities.
struct Reference {
    molecule: Molecule,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    e_nuc: f64,
    c: Vec<f64>,
    h: Vec<f64>,
    want: Quantities,
}

/// The five quantities, in the call's layouts.
#[derive(Clone)]
struct Quantities {
    e_core: f64,
    h_eff: Vec<f64>,
    eri: Vec<f64>,
    ppaa: Vec<f64>,
    papa: Vec<f64>,
}

fn reference() -> Reference {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("active_space.json")).expect("the manifest"),
    )
    .expect("the manifest is JSON");
    let atoms = doc["atoms"]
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
    let read = |key: &str| {
        fb_io::npy::read_npy(&data().join(doc[key].as_str().expect("a file")))
            .expect("the array")
            .data
    };
    let size = |key: &str| doc[key].as_u64().expect("a size") as usize;
    let number = |key: &str| doc[key].as_f64().expect("a number");
    Reference {
        molecule: Molecule::new(atoms, 0, 1),
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        e_nuc: number("e_nuc"),
        c: read("c"),
        h: read("h"),
        want: Quantities {
            e_core: number("e_core"),
            h_eff: read("h_eff"),
            eri: read("eri"),
            ppaa: read("ppaa"),
            papa: read("papa"),
        },
    }
}

/// What every step of the plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// `[eri] mem_per_gpu`, unset but in the least-memory case.
    mem_per_gpu: Option<u64>,
    reference: Reference,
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
        let demand = budget.demand();
        let manager = EriManager::new(
            &s.dims,
            1,
            RING,
            s.mem_per_gpu,
            (0.0, false, false),
            (demand.device, demand.pinned),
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

/// The probe's inputs and outputs on gpu0, its scratch, and what it read
/// back.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    /// The call's scratch, laid out in the step's, carved by the run.
    scratch: Option<ActiveSpaceScratch<Span<f64>>>,
    staging: Option<PinnedBuf<f64>>,
    slab: Vec<f64>,
    got: Option<Quantities>,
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

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let r = &s.reference;
        let (device, pinned) = EriManager::active_space_least(&s.dims, (r.n_mo, r.n_act), RING);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let r = &s.reference;
        let (m, a) = (r.n_mo, r.n_act);
        EriManager::active_space_fits(&s.dims, (m, a), RING, s.mem_per_gpu)?;
        let mut device = Layout::new();
        let scratch = EriManager::active_space_scratch(&mut device, &s.dims, (m, a));
        budget.scratch(0, Kind::Device, device.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            h_eff: budget.device(0, a * a),
            eri: budget.device(0, a * a * a * a),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            scratch: Some(scratch),
            staging: Some(budget.pinned(0, (m * m * a * a).max(n * n))),
            slab: vec![f64::NAN; q * a * m],
            got: None,
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let r = &s.reference;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let mut scratch = out.scratch.take().expect("laid out once").carve(lease);
        let mut staging = out.staging.take().expect("the staging is home");
        for (host, device) in [(&r.c, &mut out.c), (&r.h, &mut out.h)] {
            staging[..host.len()].copy_from_slice(host);
            staging = held
                .gpu(0)
                .stream()
                .upload(&mut part_mut(device, 0, host.len()), staging)?
                .sync()?;
        }
        // NaN in every output, so an element the call leaves fails.
        for device in [&mut out.h_eff, &mut out.eri, &mut out.ppaa, &mut out.papa] {
            held.gpu(0).stream().fill(device, 0xFF)?;
        }
        let eri = view.read(EriS);
        let e_core = {
            let mut into = ActiveSpaceInto {
                h_eff: part_mut(&mut out.h_eff, 0, a * a),
                eri: part_mut(&mut out.eri, 0, a * a * a * a),
                ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
                papa: part_mut(&mut out.papa, 0, m * m * a * a),
            };
            eri.manager.active_space(
                &s.dims,
                &s.basis,
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (r.n_core, a),
                r.e_nuc,
                (&mut scratch, &mut out.slab),
                &mut into,
            )?
        };
        let mut read = Vec::new();
        for device in [&out.h_eff, &out.eri, &out.ppaa, &out.papa] {
            let len = device.len();
            staging = held
                .gpu(0)
                .stream()
                .download(staging, &part(device, 0, len))?
                .sync()?;
            read.push(staging[..len].to_vec());
        }
        let [h_eff, eri, ppaa, papa] = <[Vec<f64>; 4]>::try_from(read).expect("four arrays");
        let got = Quantities {
            e_core,
            h_eff,
            eri,
            ppaa,
            papa,
        };
        out.got = Some(got);
        out.staging = Some(staging);
        Ok(())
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

/// The five quantities summed on the host from B's packed rows `b`, with
/// `B_Q,pq = (Cᵀ B_Q C)_pq` over every orbital: the dense formula.
fn host_quantities(dims: &EriDims, basis: &BasisSet, b: &[f64], r: &Reference) -> Quantities {
    let (n, q, n_col) = (dims.n_ao, dims.n_aux, dims.n_col);
    let (m, nc, a) = (r.n_mo, r.n_core, r.n_act);
    let c = &r.c;
    let mut pair = vec![(0, 0); n_col];
    pair_columns(dims, basis, |col, mu, nu, _| {
        pair[col] = (mu as usize, nu as usize)
    });
    // bmo[Q][p + m q]
    let mut bmo = vec![0.0; q * m * m];
    let mut square = vec![0.0; n * n];
    let mut half = vec![0.0; n * m];
    for row in 0..q {
        for (&(mu, nu), &x) in pair.iter().zip(&b[row * n_col..][..n_col]) {
            square[mu + n * nu] = x;
            square[nu + n * mu] = x;
        }
        for p in 0..m {
            for mu in 0..n {
                half[mu + n * p] = (0..n).map(|nu| square[mu + n * nu] * c[nu + n * p]).sum();
            }
        }
        for qq in 0..m {
            for p in 0..m {
                bmo[row * m * m + p + m * qq] =
                    (0..n).map(|mu| c[mu + n * p] * half[mu + n * qq]).sum();
            }
        }
    }
    let bq = |row: usize, p: usize, qq: usize| bmo[row * m * m + p + m * qq];
    let eri4 = |p: usize, qq: usize, rr: usize, ss: usize| -> f64 {
        (0..q).map(|row| bq(row, p, qq) * bq(row, rr, ss)).sum()
    };
    let hmo = |p: usize, qq: usize| -> f64 {
        (0..n)
            .map(|mu| {
                c[mu + n * p]
                    * (0..n)
                        .map(|nu| r.h[mu + n * nu] * c[nu + n * qq])
                        .sum::<f64>()
            })
            .sum()
    };
    let g = |p: usize, qq: usize| -> f64 {
        (0..nc)
            .map(|i| 2.0 * eri4(p, qq, i, i) - eri4(p, i, qq, i))
            .sum()
    };
    let e_core = r.e_nuc + (0..nc).map(|i| 2.0 * hmo(i, i) + g(i, i)).sum::<f64>();
    let mut h_eff = vec![0.0; a * a];
    for u in 0..a {
        for t in 0..a {
            h_eff[t + a * u] = hmo(nc + t, nc + u) + g(nc + t, nc + u);
        }
    }
    let mut eri = vec![0.0; a * a * a * a];
    for w in 0..a {
        for v in 0..a {
            for u in 0..a {
                for t in 0..a {
                    eri[t + a * (u + a * (v + a * w))] = eri4(nc + t, nc + u, nc + v, nc + w);
                }
            }
        }
    }
    let (mut ppaa, mut papa) = (vec![0.0; m * m * a * a], vec![0.0; m * m * a * a]);
    for v in 0..a {
        for u in 0..a {
            for qq in 0..m {
                for p in 0..m {
                    let at = p + m * (qq + m * (u + a * v));
                    ppaa[at] = eri4(p, qq, nc + u, nc + v);
                    papa[at] = eri4(p, nc + u, qq, nc + v);
                }
            }
        }
    }
    Quantities {
        e_core,
        h_eff,
        eri,
        ppaa,
        papa,
    }
}

/// The plan on gpu0, budgeted and run, with a core of `n_core` orbitals
/// (the reference's when `None`) and, when `least`, `[eri] mem_per_gpu` at
/// the least the call accepts and the manager's passes hold.
fn run(n_core: Option<usize>, least: bool) -> Plan<Run> {
    let mut reference = reference();
    if let Some(n_core) = n_core {
        reference.n_core = n_core;
    }
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let dims = EriDims::count(&basis, Some(&aux));
    let mem_per_gpu = least.then(|| {
        let call = EriManager::active_space_least(&dims, (reference.n_mo, reference.n_act), RING);
        EriManager::least_mem_per_gpu(&dims, 1, RING).max(call.0 as u64)
    });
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
            mem_per_gpu,
            reference,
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
    plan
}

/// Each quantity of `got` against `want` within `bar` of its largest
/// element.
fn check(what: &str, got: &Quantities, want: &Quantities, bar: f64) {
    let e_off = (got.e_core - want.e_core).abs();
    println!(
        "{what}: E_core {:.12} against {:.12}, {:.2e} of it",
        got.e_core,
        want.e_core,
        e_off / want.e_core.abs()
    );
    assert!(e_off <= bar * want.e_core.abs(), "{what}: E_core {e_off:e}");
    for (name, g, w) in [
        ("h_eff", &got.h_eff, &want.h_eff),
        ("(tu|vw)", &got.eri, &want.eri),
        ("ppaa", &got.ppaa, &want.ppaa),
        ("papa", &got.papa, &want.papa),
    ] {
        assert_eq!(g.len(), w.len(), "{what}: {name}'s length");
        assert!(
            g.iter().all(|v| v.is_finite()),
            "{what}: every element of {name} is written"
        );
        let largest = w.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let off = g
            .iter()
            .zip(w)
            .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
        println!(
            "{what}: {name}, max |x| {largest:.3e}, max off {off:.2e}, {:.2e} of it",
            off / largest
        );
        assert!(largest > 1e-2, "{what}: {name} is not empty");
        assert!(
            off <= bar * largest,
            "{what}: {name} {off:e} of {largest:e}"
        );
    }
}

/// The five quantities against the dense formula over the run's own B.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_active_space_integrals_are_the_dense_formula_over_b() {
    let plan = run(None, false);
    let s = &plan.bus().shared;
    let eri = plan.output(EriS);
    let (b, _) = eri.manager.b_whole().expect("B is read back");
    let want = host_quantities(&s.dims, &s.basis, &b, &s.reference);
    let probe = plan.output(Probe);
    check(
        "against the formula over B",
        probe.got.as_ref().expect("the probe ran"),
        &want,
        B_BAR,
    );
}

/// The five quantities against PySCF's DF-CASSCF over the same aux set.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_active_space_integrals_are_pyscfs_over_the_same_aux_set() {
    let plan = run(None, false);
    let s = &plan.bus().shared;
    let probe = plan.output(Probe);
    check(
        "against PySCF",
        probe.got.as_ref().expect("the probe ran"),
        &s.reference.want,
        PYSCF_BAR,
    );
}

/// With no core: E_core is nuclear repulsion alone and h_eff is h in the
/// active basis, the five against the dense formula over the run's own B.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn with_no_core_the_active_space_integrals_are_the_dense_formula_over_b() {
    let plan = run(Some(0), false);
    let s = &plan.bus().shared;
    let eri = plan.output(EriS);
    let (b, _) = eri.manager.b_whole().expect("B is read back");
    let want = host_quantities(&s.dims, &s.basis, &b, &s.reference);
    let probe = plan.output(Probe);
    let got = probe.got.as_ref().expect("the probe ran");
    assert_eq!(
        got.e_core.to_bits(),
        s.reference.e_nuc.to_bits(),
        "with no core, E_core is E_nuc"
    );
    check(
        "with no core, against the formula over B",
        got,
        &want,
        B_BAR,
    );
}

/// At `[eri] mem_per_gpu`'s least the call accepts, the five against the
/// dense formula over the run's own B and against PySCF.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_its_least_memory_the_active_space_integrals_are_the_formula_and_pyscfs() {
    let plan = run(None, true);
    let s = &plan.bus().shared;
    let eri = plan.output(EriS);
    let (b, _) = eri.manager.b_whole().expect("B is read back");
    let want = host_quantities(&s.dims, &s.basis, &b, &s.reference);
    let probe = plan.output(Probe);
    let got = probe.got.as_ref().expect("the probe ran");
    println!(
        "[eri] mem_per_gpu = {:?}: resident rows {:?}, widths {} and {}",
        s.mem_per_gpu,
        eri.manager.resident_rows(),
        eri.manager.width(),
        eri.manager.jk_width()
    );
    assert!(
        eri.manager.resident_rows().iter().all(|&rows| rows == 0),
        "at its least memory no row of B is resident"
    );
    check(
        "at its least memory, against the formula over B",
        got,
        &want,
        B_BAR,
    );
    check(
        "at its least memory, against PySCF",
        got,
        &s.reference.want,
        PYSCF_BAR,
    );
}
