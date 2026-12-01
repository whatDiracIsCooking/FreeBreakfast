//! `EriManager::hessian`, the Hessian's explicit pass (tier 4), on a skew
//! water (no symmetry to hide a sign) in cc-pVDZ / cc-pVDZ-JKFIT,
//! unscreened (`schwarz_threshold = 0`), at a fixed `C`, a fixed
//! `n_ao × 5` of mixed sign, and the fitted pairs the gradient pass leaves
//! at it on the undisplaced water. Each run is a plan of two steps on one
//! GPU, or on every GPU of a list, as the steps run them: one that builds
//! the manager's B from the host's metric, and a probe that calls the
//! gradient pass (for the pairs) or the explicit pass. A lease's records
//! are carved once a run, so each plan's probe makes one manager's call.
//!
//! - **Against the gradient's difference.** The pass's term,
//!   `Σ Γ d²(mn|P)/dR_x dR_y`, against a central difference (h = 1e-4
//!   bohr) of the gradient's three-center term `Σ Γ d(mn|P)/dR` at the
//!   same fixed Γ inputs (C and the pairs), which the pass leaves beside
//!   its own (`HessianInto::gradient`), the manager built again at each
//!   displaced geometry: within 1e-7 hartree/bohr². The second-order
//!   difference's truncation is `h² g‴ / 6`, about 2e-9 at an O(10) third
//!   derivative of the gradient (the gradient's own case measured its
//!   energy's at this C and found the second-order difference within
//!   1.6e-9); its rounding, about `ε |g| / h`, is 1e-11, and the analytic
//!   side's far below. So the bar holds the second-order difference with
//!   room: no truncation to remove. Measured (RTX 3080): 4.1e-9.
//! - **Narrowest and split against widest and fused.** The same pass at
//!   the narrowest aux batches a limit gives, the least `[eri]
//!   mem_per_gpu` (a J/K width of a few rows, which caps the pass's), and
//!   split into its Coulomb and exchange terms (summed on the host), at
//!   the narrowest and at the default limit, each against the fused pass
//!   at the default limit, within 1e-11 of its largest element: the same
//!   arithmetic but for the order of the kernel's atomic adds into the
//!   accumulator, about `√N ε` over N of them, and of the aux sum across
//!   batches.
//! - **Two GPUs of one card against one.** The pass over two logical GPUs
//!   of one card, each GPU over its run of the batches, D and C crossing
//!   through the host and the terms summed on the host, against the same
//!   plan on one GPU, fused and split at the narrowest batches, within
//!   1e-11 of the largest element, for the same reason.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{part, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, GradientInto, HessianInto};

/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The bar against the difference, hartree/bohr².
const BAR: f64 = 1e-7;
/// The bar of the narrowest, split and two-GPU passes against the widest
/// fused one on one GPU, relative to its largest element.
const SAME_BAR: f64 = 1e-11;
/// The occupied columns of C.
const N_OCC: usize = 5;

/// What a plan's probe calls.
#[derive(Clone, Copy, PartialEq)]
enum Job {
    /// The gradient pass, which leaves the fitted pairs.
    Gradient,
    /// The explicit pass at the shared pairs, fused or split, and the
    /// gradient's term at the same Γ beside it.
    Hessian { split: bool },
}

/// What every step of a plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// `[eri] mem_per_gpu`, unset the default.
    mem_per_gpu: Option<u64>,
    job: Job,
    /// The fitted pairs the explicit pass reads: empty for the gradient.
    pairs: Vec<f64>,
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

/// The manager and the metric it is built from, on every GPU.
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

    fn slot(bus: &Run) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Eri> {
        let q = s.dims.n_aux;
        let manager = EriManager::new(&s.dims, 1, 2, s.mem_per_gpu, 0.0, (0, 0), budget);
        lock_eri_and_every_gpu(budget);
        Ok(Eri {
            manager,
            metric: (0..budget.gpus())
                .map(|g| budget.device(g, q * q))
                .collect(),
            staging: Some(budget.pinned(0, q * q)),
        })
    }

    fn run(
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
}

/// The probe's buffers and what it leaves on the host.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    h_c: Option<PinnedBuf<f64>>,
    /// The gradient pass's pairs, and its three-center term and W.
    pairs: Vec<f64>,
    three_center: Vec<f64>,
    w: Vec<f64>,
    /// The explicit pass's terms: fused, the first; split, Coulomb's then
    /// exchange's; and the gradient's term at the same Γ.
    hessian: [Vec<f64>; 2],
    gradient: Vec<f64>,
    jk_width: usize,
}

#[derive(Clone, Copy)]
struct Probe;

/// C, a fixed `n × n_occ` of mixed sign.
fn c_of(n: usize, n_occ: usize) -> Vec<f64> {
    (0..n * n_occ)
        .map(|i| ((i * 7919 % 1013) as f64 / 1013.0 - 0.5) * 0.4)
        .collect()
}

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);

    fn slot(bus: &Run) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q, n_atom) = (s.dims.n_ao, s.dims.n_aux, s.basis.natoms() as usize);
        let (device, pinned) = match s.job {
            Job::Gradient => EriManager::gradient_scratch(&s.dims, n_atom),
            Job::Hessian { .. } => EriManager::hessian_scratch(&s.dims, n_atom),
        };
        for gpu in 0..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let n3 = 3 * n_atom;
        Ok(ProbeOutput {
            c: budget.device(0, n * N_OCC),
            d: budget.device(0, n * n),
            h_c: Some(budget.pinned(0, n * N_OCC)),
            pairs: vec![0.0; q * N_OCC * N_OCC],
            three_center: vec![0.0; n3],
            w: vec![0.0; q * q],
            hessian: [vec![0.0; n3 * n3], vec![0.0; n3 * n3]],
            gradient: vec![0.0; n3],
            jk_width: 0,
        })
    }

    fn run(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let n = s.dims.n_ao;
        let ni = n as i32;
        let mut h_c = out.h_c.take().expect("C's staging is home");
        h_c.copy_from_slice(&c_of(n, N_OCC));
        let gpu = held.gpu(0);
        out.h_c = Some(gpu.stream().upload(&mut out.c, h_c)?.sync()?);
        let eri = view.read(EriS);
        out.jk_width = eri.manager.jk_width();
        let c = part(&out.c, 0, n * N_OCC);
        match s.job {
            Job::Gradient => {
                let (op_n, op_t) = (
                    wwr_blas_operation::WWR_BLAS_OP_N,
                    wwr_blas_operation::WWR_BLAS_OP_T,
                );
                gpu.gemm(
                    op_n,
                    op_t,
                    ni,
                    ni,
                    N_OCC as i32,
                    2.0,
                    &out.c,
                    ni,
                    &out.c,
                    ni,
                    0.0,
                    &mut out.d,
                    ni,
                )?;
                eri.manager.gradient(
                    &s.dims,
                    (&s.basis, &s.aux),
                    held,
                    scratch,
                    part(&out.d, 0, n * n),
                    &[(c, N_OCC, -1.0)],
                    &mut out.pairs,
                    GradientInto {
                        three_center: &mut out.three_center,
                        w: &mut out.w,
                        exchange: None,
                    },
                )
            }
            Job::Hessian { split } => {
                let [three_center, h_k] = &mut out.hessian;
                eri.manager.hessian(
                    &s.dims,
                    (&s.basis, &s.aux),
                    held,
                    scratch,
                    (c, N_OCC),
                    &s.pairs,
                    HessianInto {
                        three_center,
                        exchange: split.then_some(h_k.as_mut_slice()),
                        gradient: Some(&mut out.gradient),
                    },
                )
            }
        }
    }
}

/// A water with no symmetry, bohr: `fb-integrals-host`'s gradients' own.
fn water() -> Molecule {
    let at = |element, [x, y, z]: [f64; 3]| Atom {
        position: Double3 { x, y, z },
        element,
    };
    Molecule::new(
        Vec::from([
            at(Element::O, [0.0, 0.0, 0.0]),
            at(Element::H, [1.43, 0.21, -1.07]),
            at(Element::H, [-1.38, 0.35, -1.12]),
        ]),
        0,
        1,
    )
}

/// `m` with coordinate `x = 3 A + k` moved by `step` bohr.
fn displaced(m: &Molecule, x: usize, step: f64) -> Molecule {
    let mut atoms = m.atoms().to_vec();
    let p = &mut atoms[x / 3].position;
    match x % 3 {
        0 => p.x += step,
        1 => p.y += step,
        _ => p.z += step,
    }
    Molecule::new(atoms, m.charge(), m.multiplicity())
}

/// What a plan left: the probe's results, outside the plan.
struct Found {
    pairs: Vec<f64>,
    /// The explicit pass's term, split summed on the host.
    hessian: Vec<f64>,
    gradient: Vec<f64>,
    jk_width: usize,
}

/// The plan of `job` on `m` at `mem_per_gpu` with the explicit pass's
/// `pairs`, on a GPU on each device of `devices`.
fn run_on(
    devices: &[i32],
    m: &Molecule,
    mem_per_gpu: Option<u64>,
    job: Job,
    pairs: &[f64],
) -> Found {
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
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
            mem_per_gpu,
            job,
            pairs: pairs.to_vec(),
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
    Found {
        pairs: probe.pairs.clone(),
        hessian: (probe.hessian[0].iter().zip(&probe.hessian[1]))
            .map(|(a, b)| a + b)
            .collect(),
        gradient: probe.gradient.clone(),
        jk_width: probe.jk_width,
    }
}

/// The plan on GPU 0.
fn run(m: &Molecule, mem_per_gpu: Option<u64>, job: Job, pairs: &[f64]) -> Found {
    run_on(&[0], m, mem_per_gpu, job, pairs)
}

/// The fitted pairs the gradient pass leaves at C on `m`.
fn pairs_of(m: &Molecule) -> Vec<f64> {
    run(m, None, Job::Gradient, &[]).pairs
}

/// The largest difference of `a` from `b`, and the largest `|b|`.
fn worst(a: &[f64], b: &[f64]) -> (f64, f64) {
    assert!(a.iter().all(|v| v.is_finite()), "not finite: {a:?}");
    let off = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    (off, b.iter().fold(0.0_f64, |m, v| m.max(v.abs())))
}

/// The least `[eri] mem_per_gpu` of water's plan.
fn least(m: &Molecule) -> u64 {
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(m)
        .unwrap();
    EriManager::least_mem_per_gpu(&EriDims::count(&basis, Some(&aux)), 1, 2)
}

/// The pass's term against the central difference of the gradient's
/// three-center term at the same C and pairs, within 1e-7 hartree/bohr².
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pass_matches_the_gradients_difference_on_a_skew_water() {
    let m = water();
    let pairs = pairs_of(&m);
    let plain = run(&m, None, Job::Hessian { split: false }, &pairs);
    let n3 = plain.gradient.len();
    let mut want = vec![0.0; n3 * n3];
    for x in 0..n3 {
        let up = run(
            &displaced(&m, x, H),
            None,
            Job::Hessian { split: false },
            &pairs,
        );
        let down = run(
            &displaced(&m, x, -H),
            None,
            Job::Hessian { split: false },
            &pairs,
        );
        for y in 0..n3 {
            want[x * n3 + y] = (up.gradient[y] - down.gradient[y]) / (2.0 * H);
        }
    }
    let (off, largest) = worst(&plain.hessian, &want);
    println!("max |H| = {largest:.3e}, max |H − difference| = {off:.2e}");
    assert!(largest > 1e-1, "the term is not empty");
    assert!(off <= BAR, "{:?} against {want:?}", plain.hessian);
}

/// The pass at the narrowest batches the ERI buffer admits, and split into
/// its two terms there and at the widest, against the widest fused pass,
/// within 1e-11 of its largest element.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn narrowest_and_split_passes_agree_with_the_widest_fused_one() {
    let m = water();
    let pairs = pairs_of(&m);
    let fused = run(&m, None, Job::Hessian { split: false }, &pairs);
    let least = least(&m);
    for (what, mem, split) in [
        ("narrowest", Some(least), false),
        ("split", None, true),
        ("narrowest split", Some(least), true),
    ] {
        let out = run(&m, mem, Job::Hessian { split }, &pairs);
        println!(
            "{what}: mem_per_gpu {mem:?}, aux batches of at most {} rows (the J/K width)",
            out.jk_width
        );
        if mem.is_some() {
            assert!(out.jk_width <= 3, "{what}: the J/K width caps the batches");
        }
        let (off, largest) = worst(&out.hessian, &fused.hessian);
        println!(
            "{what}: max |against widest fused| = {off:.2e} of {largest:.3e}, {:.2e}",
            off / largest
        );
        assert!(
            off <= SAME_BAR * largest,
            "{what}: {:?} against {:?}",
            out.hessian,
            fused.hessian
        );
    }
}

/// Two logical GPUs of one card against one GPU: each GPU over its run of
/// the batches, the terms summed on the host.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_give_one_gpus_hessian() {
    let m = water();
    let pairs = pairs_of(&m);
    let least = least(&m);
    for (what, mem, split) in [
        ("fused", None, false),
        ("narrowest split", Some(least), true),
    ] {
        let job = Job::Hessian { split };
        let one = run(&m, mem, job, &pairs);
        let many = run_on(&[0, 0], &m, mem, job, &pairs);
        let (off, largest) = worst(&many.hessian, &one.hessian);
        println!(
            "{what} on two GPUs: max |against one GPU| = {off:.2e} of {largest:.3e}, {:.2e}",
            off / largest
        );
        assert!(
            off <= SAME_BAR * largest,
            "{what}: {:?} against {:?}",
            many.hessian,
            one.hessian
        );
    }
}
