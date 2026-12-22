//! `fb_mcscf::fourth_derivative::FourthDerivative` (tier 4), ℰ⁽⁴⁾ on four
//! seeded random general matrices at seeded random active γ, Γ and a core
//! weight ω = 0.7, on `casscf_hessian.json`'s water, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4) over 3 core orbitals, at its `h2o_631g`
//! orbitals (rows into the tree's AO order, `pyscf_rows`). One step builds
//! the manager's B; a second makes the derivative and the energy at the
//! displaced orbitals.
//!
//! - **ℰ⁽⁴⁾ is the energy's mixed fourth difference**, to 1e-10 of the
//!   largest summand, a path agreement (`docs/testing.md`, "Acceptance
//!   criteria: one run, a bar from analysis"). The energy `E(X) = ω E_cc + Σ h_eff
//!   γ + ½ Σ (tu|vw) Γ` at the orbitals `C X`, from
//!   `EriManager::active_space` at `C X`, is a polynomial of degree four
//!   in X, so `Σ_s s₁s₂s₃s₄ E(1 + h Σ s_i a_i) / (16 h⁴)` over the 16 signs
//!   is its coefficient of `t₁t₂t₃t₄` exactly, whatever h: ℰ⁽⁴⁾. What
//!   parts the two is the rounding of the 16 energies, about 80 hartree
//!   each at h = 1 over unit matrices, so some 16 · 80 ε / 16 ≈ 2e-14 in
//!   the difference, under the bar, 1e-10 of a summand of 5.
//!
//! Not gated (implied by the difference): symmetry in the four
//! arguments, printed.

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
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::fourth_derivative::{FourthDerivative, Spans};

use crate::common::fd;
use crate::common::pyscf_rows;

/// The difference against ℰ⁽⁴⁾, relative to the largest summand.
const BAR: f64 = 1e-10;
/// The difference's step: any step is exact for a quartic.
const STEP: f64 = 1.0;
/// The core's weight.
const OMEGA: f64 = 0.7;
/// The seeds of the four matrices, then of γ and of Γ.
const SEEDS: [u64; 6] = [4731, 4732, 4733, 4734, 4735, 4736];
/// The ring of the manager's passes.
const RING: usize = 2;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    /// The fixture's orbitals, in the tree's AO order.
    c: Vec<f64>,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    /// The four matrices, `n_mo²` each, side by side.
    a: Vec<f64>,
    gamma: Vec<f64>,
    gamma2: Vec<f64>,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    fourth: Slot<Fourth>,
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

/// The derivative, the 16 energies by sign pattern (bit i of the index
/// set: a_i's sign negative), and ℰ⁽⁴⁾ at the matrices permuted.
struct Fourth {
    layout: Option<(Spans, ActiveSpaceScratch<fb_core_gpu::budget::Span<f64>>)>,
    c: DeviceBuf<f64>,
    moved: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    a: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    slab: Vec<f64>,
    value: f64,
    permuted: f64,
    energies: Vec<f64>,
}

#[derive(Clone, Copy)]
struct FourthS;

impl Step<Run> for FourthS {
    const NAME: &'static str = "fourth";
    type Output = Fourth;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Fourth> {
        &bus.fourth
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let m = s.n_mo;
        let transform = EriManager::transform_least(&s.dims, (m, m));
        let active = EriManager::active_space_least(&s.dims, (m, s.n_act), RING);
        on.bytes(EriS, transform.0.max(active.0), transform.1.max(active.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Fourth> {
        let (n, q, m, a) = (s.dims.n_ao, s.dims.n_aux, s.n_mo, s.n_act);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let spans = Spans::new((&mut device, &mut pinned), &s.dims, (m, s.n_core, a));
        let work = EriManager::active_space_scratch(&mut device, &s.dims, (m, a));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(Fourth {
            layout: Some((spans, work)),
            c: budget.device(0, n * m),
            moved: budget.device(0, n * m),
            h: budget.device(0, n * n),
            a: budget.device(0, 4 * m * m),
            h_eff: budget.device(0, a * a),
            eri: budget.device(0, a.pow(4)),
            ppaa: budget.device(0, m * m * a * a),
            papa: budget.device(0, m * m * a * a),
            staging: Some(budget.pinned(0, (n * n).max(4 * m * m).max(a.pow(4)))),
            slab: vec![f64::NAN; q * a * m],
            value: f64::NAN,
            permuted: f64::NAN,
            energies: Vec::new(),
        })
    }

    fn compute(
        out: &mut Fourth,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, m, a) = (s.dims.n_ao, s.n_mo, s.n_act);
        let m2 = m * m;
        let eri = view.read(EriS);
        let (spans, work) = out.layout.take().expect("laid out once");
        let mut tenants = spans.carve(lease);
        let mut work = work.carve(lease);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &s.c, &mut out.c, staging)?;
        staging = upload(held, &s.a, &mut out.a, staging)?;
        let densities = (&s.gamma[..], &s.gamma2[..], OMEGA);
        {
            let mut fourth = FourthDerivative::new(
                &eri.manager,
                (&s.dims, &s.basis),
                held,
                part(&out.c, 0, n * m),
                &mut tenants,
            )?;
            let at = |i: usize| part(&out.a, i * m2, m2);
            let (a0, a1, a2, a3) = (at(0), at(1), at(2), at(3));
            out.value = fourth.value(held, densities, [&a0, &a1, &a2, &a3])?;
            out.permuted = fourth.value(held, densities, [&a2, &a0, &a3, &a1])?;
        }

        // The energy at C (1 + h Σ s_i a_i), each sign pattern.
        for signs in 0..16_usize {
            let mut x = vec![0.0; m2];
            for p in 0..m {
                x[p * (m + 1)] = 1.0;
            }
            for i in 0..4 {
                let sign = if signs >> i & 1 == 1 { -STEP } else { STEP };
                for (to, from) in x.iter_mut().zip(&s.a[i * m2..][..m2]) {
                    *to += sign * from;
                }
            }
            let mut moved = vec![0.0; n * m];
            for q in 0..m {
                for r in 0..m {
                    let xr = x[r + m * q];
                    for mu in 0..n {
                        moved[mu + n * q] += s.c[mu + n * r] * xr;
                    }
                }
            }
            staging = upload(held, &moved, &mut out.moved, staging)?;
            let mut into = ActiveSpaceInto {
                h_eff: part_mut(&mut out.h_eff, 0, a * a),
                eri: part_mut(&mut out.eri, 0, a.pow(4)),
                ppaa: part_mut(&mut out.ppaa, 0, m2 * a * a),
                papa: part_mut(&mut out.papa, 0, m2 * a * a),
            };
            let e_core = eri.manager.active_space(
                &s.dims,
                &s.basis,
                held,
                (part(&out.h, 0, n * n), part(&out.moved, 0, n * m), m),
                (s.n_core, a),
                0.0,
                (&mut work, &mut out.slab),
                &mut into,
            )?;
            let mut energy = OMEGA * e_core;
            staging = held
                .gpu(0)
                .stream()
                .download(staging, &part(&out.h_eff, 0, a * a))?
                .sync()?;
            energy += (0..a * a).map(|i| staging[i] * s.gamma[i]).sum::<f64>();
            staging = held
                .gpu(0)
                .stream()
                .download(staging, &part(&out.eri, 0, a.pow(4)))?
                .sync()?;
            energy += 0.5 * (0..a.pow(4)).map(|i| staging[i] * s.gamma2[i]).sum::<f64>();
            out.energies.push(energy);
        }
        out.staging = Some(staging);
        Ok(())
    }

    no_files!();
}

fn run() -> Plan<Run> {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_hessian.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let case = (doc["cases"].as_array().expect("cases").iter())
        .find(|c| c["name"] == "h2o_631g")
        .expect("the case");
    assert_eq!(case["basis"], "6-31g");
    assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
    let atoms = (case["atoms"].as_array().expect("atoms").iter())
        .map(|a| {
            let at: Vec<f64> = (a["coord"].as_array().expect("a coordinate").iter())
                .map(|x| x.as_f64().expect("a number"))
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
    let size = |key: &str| case[key].as_u64().expect("a size") as usize;
    let (m, nc, a) = (size("nmo"), size("ncore"), size("ncas"));
    let file = case["arrays"]["c"].as_str().expect("the orbitals");
    let c_pyscf = fb_io::npy::read_npy(&data().join(file))
        .expect("the orbitals")
        .data;
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("6-31g").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    let order = pyscf_rows(&basis);
    let n = order.len();
    let mut c = vec![0.0; n * m];
    for (to, &from) in order.iter().enumerate() {
        for i in 0..m {
            c[to + n * i] = c_pyscf[from + n * i];
        }
    }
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
    // Four general unit matrices, a symmetric γ and a Γ, each seeded.
    let a_all = (SEEDS[..4].iter())
        .flat_map(|&seed| fd::direction(seed, m * m))
        .collect();
    let raw = fd::direction(SEEDS[4], a * a);
    let gamma = (0..a * a)
        .map(|i| raw[i] + raw[i / a + a * (i % a)])
        .collect();
    let gamma2 = fd::direction(SEEDS[5], a.pow(4));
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
            c,
            n_mo: m,
            n_core: nc,
            n_act: a,
            a: a_all,
            gamma,
            gamma2,
        },
        eri: Slot::new(),
        fourth: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS);
    dag.add(FourthS);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_fourth_derivative_is_the_energys_mixed_difference() {
    let plan = run();
    let got = plan.output(FourthS);
    assert_eq!(got.energies.len(), 16, "every sign pattern ran");
    let scale = 16.0 * STEP.powi(4);
    let (difference, largest) =
        (got.energies.iter().enumerate()).fold((0.0, 0.0_f64), |(sum, largest), (signs, e)| {
            let sign = if (signs as u32).count_ones().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            (sum + sign * e / scale, largest.max((e / scale).abs()))
        });
    let off = (got.value - difference).abs();
    println!(
        "ℰ⁽⁴⁾ {:.12e}, the difference {difference:.12e}: off by {off:.2e} of a largest \
         summand {largest:.3e}; at the arguments permuted {:.12e}, asymmetry {:.1e}",
        got.value,
        got.permuted,
        (got.value - got.permuted).abs()
    );
    assert!(
        off <= BAR * largest,
        "ℰ⁽⁴⁾ {} against the mixed difference {difference}: off by {off:.3e}, past {:.3e}",
        got.value,
        BAR * largest
    );
}
