//! `EriManager::jk_derivative_densities`, the derivative J/K at several
//! densities over one walk (tier 4), on HF in cc-pVTZ / cc-pVTZ-JKFIT,
//! unscreened, whose orbital set has p, d and f shells: three seeded
//! symmetric densities `D_i = 2 L_i R_iᵀ` as two factors each, `L_i = X_i`
//! and `R_i = X_i P_i`, X_i `n_ao × 4` and P_i a symmetric `4 × 4` of
//! seeded entries of mixed sign. The run is a plan of two steps on GPU 0,
//! as the steps run them: one that builds the manager's B from the host's
//! metric, and a probe that makes the call over the three densities, then
//! `EriManager::jk_derivative` at each alone, with one `ResidentScratch`.
//!
//! - **One walk against a call a density.** Each density's J^(x) and
//!   K^(x), the fit's response in them, against its own call within 1e-12
//!   of each stack's largest element: the same products, the walk's X
//!   shared, so they differ only in the order of the sums where the widths
//!   do (the gemm over B's rows and the trsm over the group's columns), a
//!   rounding of about `n_aux u` (`n_aux` in the low hundreds, about 1e-14).
//! - **One group.** With the manager made at
//!   `EriManager::jk_derivative_densities_least` for the three, they are one
//!   group of every atom in one run (`carry` sees it), so each aux block's
//!   X is built once for the three. The seconds of the call and of the
//!   three calls are printed, not gated.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, ResidentScratch};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;

/// The bar of one walk against a call a density, relative to each stack's
/// largest element.
const BAR: f64 = 1e-12;
/// The factors' columns, and the densities.
const K: usize = 4;
const M: usize = 3;

/// What every step of a plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    /// The left and the right factors side by side, `n_ao × K M` each.
    lefts: Vec<f64>,
    rights: Vec<f64>,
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

struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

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
        let n_atom = s.basis.natoms() as usize;
        // Room for the three densities in one group of every atom.
        let least = EriManager::jk_derivative_densities_least(&s.dims, &s.aux, 2 * K, n_atom, M);
        let manager = EriManager::new(&s.dims, 1, 2, None, (0.0, false, false), least, budget);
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

struct ProbeOutput {
    lefts: DeviceBuf<f64>,
    rights: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    h_factors: Option<PinnedBuf<f64>>,
    h_m1: Option<PinnedBuf<f64>>,
    h_stack: Option<PinnedBuf<f64>>,
    /// `(run, densities)` as the walk's `carry` was handed them.
    groups: Vec<(Range<usize>, Range<usize>)>,
    /// J^(x) and K^(x) of each density, `n_ao² × 3 n_atom` a density,
    /// from the walk and from a call a density.
    walk: [Vec<f64>; 2],
    single: [Vec<f64>; 2],
    /// The walk's seconds and the calls'.
    seconds: (f64, f64),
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
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let n_atom = s.basis.natoms() as usize;
        let (device, pinned) = EriManager::gradient_scratch(&s.dims, n_atom);
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        lock_eri_and_every_gpu(budget);
        let all = M * 3 * n_atom * n * n;
        Ok(ProbeOutput {
            lefts: budget.device(0, n * K * M),
            rights: budget.device(0, n * K * M),
            m1: budget.device(0, 3 * q * q),
            h_factors: Some(budget.pinned(0, n * K * M)),
            h_m1: Some(budget.pinned(0, 3 * q * q)),
            h_stack: Some(budget.pinned(0, all)),
            groups: Vec::new(),
            walk: [vec![0.0; all], vec![0.0; all]],
            single: [vec![0.0; all], vec![0.0; all]],
            seconds: (0.0, 0.0),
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
        let (nk, n2) = (n * K, n * n);
        let n_atom = s.basis.natoms() as usize;
        let per = 3 * n_atom * n2;
        let gpu = held.gpu(0);
        let mut h = out.h_factors.take().expect("the staging is home");
        h.copy_from_slice(&s.lefts);
        let mut h = gpu.stream().upload(&mut out.lefts, h)?.sync()?;
        h.copy_from_slice(&s.rights);
        out.h_factors = Some(gpu.stream().upload(&mut out.rights, h)?.sync()?);
        let mut h_m1 = out.h_m1.take().expect("M¹'s staging is home");
        metric_derivative_into(&s.aux, &mut h_m1);
        out.h_m1 = Some(gpu.stream().upload(&mut out.m1, h_m1)?.sync()?);
        let eri = view.read(EriS);
        let m1 = part(&out.m1, 0, 3 * q * q);
        let densities: Vec<_> = (0..M)
            .map(|i| {
                (
                    part(&out.lefts, nk * i, nk),
                    Some(part(&out.rights, nk * i, nk)),
                )
            })
            .collect();
        let mut records = ResidentScratch::new(scratch, (0, 0));
        let h_stack = &mut out.h_stack;
        // Into `into`, density i's coordinate x at `n_ao² (x + 3 n_atom i)`.
        let mut keep = |gpu: &fb_core_gpu::device::GpuResources,
                        atoms: Range<usize>,
                        dens: Range<usize>,
                        got: [fb_core_gpu::device::Part<'_, f64>; 2],
                        into: &mut [Vec<f64>; 2]|
         -> Status {
            let slab = 3 * atoms.len() * n2;
            for (from, into) in got.into_iter().zip(into.iter_mut()) {
                let h = h_stack.take().expect("the stacks' staging is home");
                let h = gpu.stream().download(h, &from)?.sync()?;
                for (il, i) in dens.clone().enumerate() {
                    let at = per * i + 3 * atoms.start * n2;
                    into[at..at + slab].copy_from_slice(&h[slab * il..][..slab]);
                }
                *h_stack = Some(h);
            }
            Ok(())
        };
        let (walk, single, groups) = (&mut out.walk, &mut out.single, &mut out.groups);
        let start = Instant::now();
        eri.manager.jk_derivative_densities(
            &s.dims,
            (&s.basis, &s.aux),
            held,
            &mut records,
            0..n_atom,
            (&densities, K),
            m1,
            n_atom,
            |gpu, atoms, dens, j, k| {
                groups.push((atoms.clone(), dens.clone()));
                keep(gpu, atoms, dens, [j, k], walk)
            },
        )?;
        let walked = start.elapsed().as_secs_f64();
        let start = Instant::now();
        for (i, &(l, r)) in densities.iter().enumerate() {
            eri.manager.jk_derivative(
                &s.dims,
                (&s.basis, &s.aux),
                held,
                &mut records,
                0..n_atom,
                (l, r, K),
                m1,
                n_atom,
                |gpu, atoms, j, k| keep(gpu, atoms, i..i + 1, [j, k], single),
            )?;
        }
        out.seconds = (walked, start.elapsed().as_secs_f64());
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

/// A seeded value in `[-½, ½)`.
fn seeded(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// HF in cc-pVTZ / cc-pVTZ-JKFIT, and the seeded factors.
fn shared() -> Shared {
    let molecule = fb_io::xyz::parse_xyz("2\n\nF 0 0 0\nH 0.1 0.2 0.92\n", 0, 1).unwrap();
    let place =
        |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&molecule).unwrap();
    let basis = place(fb_io::basis::resolve_basis("cc-pvtz").unwrap());
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvtz-jkfit").unwrap());
    for l in 1..=3 {
        assert!(
            basis.shells().iter().any(|sh| sh.angular_momentum() == l),
            "the orbital set has a shell of l = {l}"
        );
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
    let mut state = 6151;
    let lefts: Vec<f64> = (0..n * K * M).map(|_| seeded(&mut state)).collect();
    let mut rights = vec![0.0; n * K * M];
    for i in 0..M {
        let mut p = [0.0; K * K];
        for a in 0..K {
            for b in 0..=a {
                let v = seeded(&mut state);
                p[a + K * b] = v;
                p[b + K * a] = v;
            }
        }
        let x = &lefts[n * K * i..][..n * K];
        for b in 0..K {
            for m in 0..n {
                rights[n * K * i + m + n * b] = (0..K).map(|a| x[m + n * a] * p[a + K * b]).sum();
            }
        }
    }
    Shared {
        basis,
        aux,
        dims,
        metric,
        lefts,
        rights,
    }
}

/// The largest difference of `a` from `b`, and the largest `|b|`.
fn worst(a: &[f64], b: &[f64]) -> (f64, f64) {
    assert!(a.iter().all(|v| v.is_finite()), "not finite");
    let off = (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    (off, b.iter().fold(0.0_f64, |m, v| m.max(v.abs())))
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn derivative_jk_over_several_densities_matches_a_call_a_density() {
    let s = shared();
    let (n, n_atom) = (s.dims.n_ao, s.basis.natoms() as usize);
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, vec![0], false),
        locks: Locks::new(&[0]),
        shared: s,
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
    assert_eq!(
        probe.groups,
        [(0..n_atom, 0..M)],
        "every atom in one run and the densities in one group"
    );
    let (walked, calls) = probe.seconds;
    println!("{M} densities: one walk {walked:.3} s, a call each {calls:.3} s");
    let per = 3 * n_atom * n * n;
    for i in 0..M {
        for (got, want, what) in [
            (&probe.walk[0], &probe.single[0], "J"),
            (&probe.walk[1], &probe.single[1], "K"),
        ] {
            let (off, largest) = worst(&got[per * i..][..per], &want[per * i..][..per]);
            println!("density {i}: max |{what}^(x)| = {largest:.3e}, off {off:.2e}");
            assert!(largest > 1e-2, "{what}^(x) of density {i} is not empty");
            assert!(
                off <= BAR * largest,
                "{what}^(x) of density {i}: {off:e} of {largest:e}"
            );
        }
    }
}
