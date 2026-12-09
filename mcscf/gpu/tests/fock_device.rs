//! `fb_mcscf::fock::build` (tier 4) on `casscf_df.json`'s water,
//! cc-pVDZ / cc-pVDZ-JKFIT CAS(4,4) from `active` [2, 3, 5, 6], at its two
//! recorded points: the start (the CASCI over the exact RHF's sorted
//! orbitals) and the converged DF-CASSCF minimum, each with its orbitals
//! and weighted RDMs from `casscf_fock.json`
//! (`tools/emit/casscf_fock_reference.py`, which regenerates them by the
//! fixture's own route and checks them against it). The run is a plan of
//! two steps, as `fb-integrals`' `active_space_device` makes it: one that
//! builds the manager's B, and a probe that declares the active-space
//! integrals' least, and at each point calls `EriManager::active_space`
//! and then the Fock over its integrals.
//!
//! - **Against the dense formulas over B.** F^I, F^A, F, g and the energy
//!   against the module's formulas summed on the host from the run's own B
//!   read back whole (`EriManager::b_whole`), carried to the orbitals
//!   whole, with the RDMs as given: the same sums in another order,
//!   rounding alone (`cpp-final:test/gtest/response_fock_gpu.cpp`'s
//!   bar). F^I, F^A and F within 1e-12 of each one's largest element,
//!   the energy within 1e-12 of itself; g within 1e-12 of F's largest
//!   element, since g is a difference of F's elements and carries their
//!   rounding, not its own size (at the minimum g is 1e-10 against an F
//!   of 40). An element is a sum over `n_aux = 116` products of
//!   transformed rows, each a double sum over `n_ao² = 576` terms: about
//!   `700 ε ≈ 1.6e-13` of the terms' magnitudes, with a factor for the
//!   orders the gemms, the pass and the host take.
//! - **Against the fixture.** The energy against the recorded CASCI and
//!   converged energies within 1e-9 hartree, and g against the recorded
//!   per-pair `sqrt Σ g²` and |g| within 1e-7
//!   (`cpp-final:test/gtest/response_fock_gpu.cpp`'s `kEnergyTolerance`
//!   and `kGradientTolerance`). The fixture is PySCF's DF-CASSCF over the
//!   same aux set, so what parts the two is the tree's B against PySCF's
//!   fitted factor, 1e-10 relative in the integrals (`fb-integrals`'
//!   `active_space_device`), 1e-8 hartree at most in an energy of 76.
//!
//! The outputs start as NaN, so an element the call did not write fails.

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
use fb_mcscf::fock::{Matrices, build, scratch_len};
use fb_mcscf::orbital_pairs::Pairs;

/// The bar against the dense formulas over the run's own B, relative.
const B_BAR: f64 = 1e-12;
/// The bars against the fixture: the energy's, hartree, and g's.
const ENERGY_BAR: f64 = 1e-9;
const GRADIENT_BAR: f64 = 1e-7;
/// The ring of the manager's passes.
const RING: usize = 2;
/// The two points, in `casscf_fock.json`'s keys.
const POINTS: [&str; 2] = ["start", "converged"];

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn json(name: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(data().join(name)).expect(name)).expect(name)
}

/// One point's orbitals and weighted RDMs, in the tree's normalization.
struct Point {
    c: Vec<f64>,
    gamma: Vec<f64>,
    gamma2: Vec<f64>,
}

/// The case's sizes and inputs.
struct Reference {
    molecule: Molecule,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    e_nuc: f64,
    h: Vec<f64>,
    points: Vec<Point>,
}

fn reference() -> Reference {
    let doc = json("casscf_fock.json");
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
    let read = |file: &serde_json::Value| {
        fb_io::npy::read_npy(&data().join(file.as_str().expect("a file")))
            .expect("the array")
            .data
    };
    let size = |key: &str| doc[key].as_u64().expect("a size") as usize;
    Reference {
        molecule: Molecule::new(atoms, 0, 1),
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        e_nuc: doc["e_nuc"].as_f64().expect("E_nuc"),
        h: read(&doc["h"]),
        points: POINTS
            .iter()
            .map(|p| {
                let point = &doc["points"][p];
                Point {
                    c: read(&point["c"]),
                    gamma: read(&point["gamma"]),
                    gamma2: read(&point["gamma2"]),
                }
            })
            .collect(),
    }
}

/// What every step of the plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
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
            None,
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

/// What the Fock left at one point, read back.
struct Got {
    energy: f64,
    inactive: Vec<f64>,
    active: Vec<f64>,
    generalized: Vec<f64>,
    gradient: Vec<f64>,
}

/// The probe's device buffers on gpu0, and what it read back.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    /// The active-space call's scratch, laid out in the step's.
    scratch: Option<ActiveSpaceScratch<Span<f64>>>,
    fock_scratch: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    slab: Vec<f64>,
    got: Vec<Got>,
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
        let pairs = Pairs::new(m, r.n_core, a)?;
        let mut device = Layout::new();
        let scratch = EriManager::active_space_scratch(&mut device, &s.dims, (m, a));
        budget.scratch(0, Kind::Device, device.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            c: budget.device(0, n * m),
            h: budget.device(0, n * n),
            gamma: budget.device(0, a * a),
            gamma2: budget.device(0, a * a * a * a),
            h_eff: budget.device(0, a * a),
            eri: budget.device(0, a * a * a * a),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            matrices: [m * m, m * m, m * m, pairs.count()].map(|len| budget.device(0, len)),
            scratch: Some(scratch),
            fock_scratch: budget.device(0, scratch_len(n, m, a)),
            staging: Some(budget.pinned(0, (n * m).max(n * n))),
            slab: vec![f64::NAN; q * a * m],
            got: Vec::new(),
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
        let mut work = (out.scratch.take().expect("laid out once")).carve(lease);
        let r = &s.reference;
        let (n, m, a) = (s.dims.n_ao, r.n_mo, r.n_act);
        let eri = view.read(EriS);
        let mut staging = out.staging.take().expect("the staging is home");
        for point in &r.points {
            for (host, device) in [
                (&point.c, &mut out.c),
                (&r.h, &mut out.h),
                (&point.gamma, &mut out.gamma),
                (&point.gamma2, &mut out.gamma2),
            ] {
                staging[..host.len()].copy_from_slice(host);
                staging = held
                    .gpu(0)
                    .stream()
                    .upload(&mut part_mut(device, 0, host.len()), staging)?
                    .sync()?;
            }
            // NaN in every output, so an element the call leaves fails.
            for device in &mut out.matrices {
                held.gpu(0).stream().fill(device, 0xFF)?;
            }
            let mut into = ActiveSpaceInto {
                h_eff: part_mut(&mut out.h_eff, 0, a * a),
                eri: part_mut(&mut out.eri, 0, a * a * a * a),
                ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
                papa: part_mut(&mut out.papa, 0, m * m * a * a),
            };
            let e_core = eri.manager.active_space(
                &s.dims,
                &s.basis,
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (r.n_core, a),
                r.e_nuc,
                (&mut work, &mut out.slab),
                &mut into,
            )?;
            let [inactive, active, generalized, gradient] = &mut out.matrices;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, gradient.len()),
            };
            let energy;
            (energy, staging) = build(
                &eri.manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (r.n_core, a),
                (e_core, &into),
                (
                    part(&out.gamma, 0, a * a),
                    part(&out.gamma2, 0, a * a * a * a),
                ),
                (&mut out.fock_scratch, staging),
                &mut matrices,
            )?;
            let mut read = Vec::new();
            for device in &out.matrices {
                let len = device.len();
                staging = held
                    .gpu(0)
                    .stream()
                    .download(staging, &part(device, 0, len))?
                    .sync()?;
                read.push(staging[..len].to_vec());
            }
            let [inactive, active, generalized, gradient] =
                <[Vec<f64>; 4]>::try_from(read).expect("four arrays");
            out.got.push(Got {
                energy,
                inactive,
                active,
                generalized,
                gradient,
            });
        }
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

/// The module's formulas at `point`, summed on the host from B's packed
/// rows `b`, with `B_Q,pq = (Cᵀ B_Q C)_pq` over every orbital.
fn host_fock(dims: &EriDims, basis: &BasisSet, b: &[f64], r: &Reference, point: &Point) -> Got {
    let (n, q, n_col) = (dims.n_ao, dims.n_aux, dims.n_col);
    let (m, nc, a) = (r.n_mo, r.n_core, r.n_act);
    let c = &point.c;
    let mut pair = vec![(0, 0); n_col];
    pair_columns(dims, basis, |col, mu, nu, _| {
        pair[col] = (mu as usize, nu as usize)
    });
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
    let eri4 = |p: usize, qq: usize, rr: usize, ss: usize| -> f64 {
        (0..q)
            .map(|row| bmo[row * m * m + p + m * qq] * bmo[row * m * m + rr + m * ss])
            .sum()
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
    let (gamma, gamma2) = (&point.gamma, &point.gamma2);
    let mut inactive = vec![0.0; m * m];
    let mut active = vec![0.0; m * m];
    for qq in 0..m {
        for p in 0..m {
            inactive[p + m * qq] = hmo(p, qq)
                + (0..nc)
                    .map(|i| 2.0 * eri4(p, qq, i, i) - eri4(p, i, qq, i))
                    .sum::<f64>();
            let mut fa = 0.0;
            for u in 0..a {
                for t in 0..a {
                    fa += gamma[t + a * u]
                        * (eri4(p, qq, nc + t, nc + u) - 0.5 * eri4(p, nc + t, qq, nc + u));
                }
            }
            active[p + m * qq] = fa;
        }
    }
    let mut generalized = vec![0.0; m * m];
    let mut energy_two = 0.0;
    for p in 0..m {
        for i in 0..nc {
            generalized[p + m * i] = 2.0 * (inactive[p + m * i] + active[p + m * i]);
        }
        for t in 0..a {
            let mut f = (0..a)
                .map(|v| inactive[p + m * (nc + v)] * gamma[v + a * t])
                .sum::<f64>();
            for w in 0..a {
                for v in 0..a {
                    for u in 0..a {
                        let x =
                            eri4(p, nc + u, nc + v, nc + w) * gamma2[t + a * (u + a * (v + a * w))];
                        f += x;
                        if p == nc + t {
                            energy_two += x;
                        }
                    }
                }
            }
            generalized[p + m * (nc + t)] = f;
        }
    }
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let mut gradient = vec![0.0; pairs.count()];
    for qq in 0..m {
        for p in qq + 1..m {
            if let Some(at) = pairs.position(p, qq) {
                gradient[at] = 2.0 * (generalized[p + m * qq] - generalized[qq + m * p]);
            }
        }
    }
    let e_core = r.e_nuc
        + (0..nc)
            .map(|i| hmo(i, i) + inactive[i + m * i])
            .sum::<f64>();
    let one: f64 = (0..a)
        .flat_map(|u| (0..a).map(move |t| (t, u)))
        .map(|(t, u)| inactive[nc + t + m * (nc + u)] * gamma[t + a * u])
        .sum();
    Got {
        energy: e_core + one + 0.5 * energy_two,
        inactive,
        active,
        generalized,
        gradient,
    }
}

/// The plan on gpu0, budgeted and run.
fn run() -> Plan<Run> {
    let reference = reference();
    let place = |stamp: fb_basis::BasisStamp| {
        stamp
            .primitive_normalized()
            .place(&reference.molecule)
            .unwrap()
    };
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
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

/// The largest magnitude of `x`.
fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// The largest difference of `got` from `want`, every element written.
fn off(what: &str, got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "{what}'s length");
    assert!(
        got.iter().all(|v| v.is_finite()),
        "every element of {what} is written"
    );
    got.iter()
        .zip(want)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// F^I, F^A, F, g and the energy against the dense formulas over the
/// run's own B, at both points.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_fock_is_the_dense_formula_over_b() {
    let plan = run();
    let s = &plan.bus().shared;
    let r = &s.reference;
    let (b, _) = plan.output(EriS).manager.b_whole().expect("B is read back");
    for ((name, point), got) in POINTS.iter().zip(&r.points).zip(&plan.output(Probe).got) {
        let want = host_fock(&s.dims, &s.basis, &b, r, point);
        let scale = largest(&want.generalized);
        for (what, g, w, of) in [
            (
                "F^I",
                &got.inactive,
                &want.inactive,
                largest(&want.inactive),
            ),
            ("F^A", &got.active, &want.active, largest(&want.active)),
            ("F", &got.generalized, &want.generalized, scale),
            ("g", &got.gradient, &want.gradient, scale),
        ] {
            let off = off(what, g, w);
            println!(
                "{name}: {what}, max off {off:.2e} of {of:.3e}, {:.2e}",
                off / of
            );
            assert!(of > 1e-2, "{name}: {what} is not empty");
            assert!(off <= B_BAR * of, "{name}: {what} {off:e} of {of:e}");
        }
        let e_off = (got.energy - want.energy).abs();
        println!("{name}: E {:.12}, off {e_off:.2e}", got.energy);
        assert!(e_off <= B_BAR * want.energy.abs(), "{name}: E {e_off:e}");
    }
}

/// The energy and g at the start and at the minimum against the fixture's
/// recorded values.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_energy_and_gradient_are_the_fixtures() {
    let plan = run();
    let r = &plan.bus().shared.reference;
    let doc = json("casscf_df.json");
    let case = doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == json("casscf_fock.json")["case"])
        .expect("the case");
    let pairs = Pairs::new(r.n_mo, r.n_core, r.n_act).unwrap();
    for (name, got) in POINTS.iter().zip(&plan.output(Probe).got) {
        let recorded = &case[if *name == "start" { "casci" } else { "casscf" }];
        let number = |key: &str| recorded[key].as_f64().expect(key);
        let e_off = (got.energy - number("energy")).abs();
        let norm = got.gradient.iter().map(|x| x * x).sum::<f64>().sqrt();
        let g_off = (norm - number("gradient_norm")).abs();
        println!(
            "{name}: E {:.12} off {e_off:.2e}, |g| {norm:.6e} off {g_off:.2e}",
            got.energy
        );
        assert!(e_off <= ENERGY_BAR, "{name}: E {e_off:e}");
        assert!(g_off <= GRADIENT_BAR, "{name}: |g| {g_off:e}");
        if *name == "start" {
            let index = |v: &serde_json::Value| -> Vec<usize> {
                v.as_array()
                    .expect("indices")
                    .iter()
                    .map(|i| i.as_u64().expect("an index") as usize)
                    .collect()
            };
            let mut worst = 0.0_f64;
            for set in recorded["pairs"].as_array().expect("pairs") {
                let mut sum = 0.0;
                for &p in &index(&set["p"]) {
                    for &q in &index(&set["q"]) {
                        let at = pairs.position(p, q).expect("a non-redundant pair");
                        sum += got.gradient[at] * got.gradient[at];
                    }
                }
                worst = worst.max((sum.sqrt() - set["gradient"].as_f64().expect("g")).abs());
            }
            println!("{name}: per pair, max off {worst:.2e}");
            assert!(worst <= GRADIENT_BAR, "{name}: a pair's g {worst:e}");
        }
    }
}
