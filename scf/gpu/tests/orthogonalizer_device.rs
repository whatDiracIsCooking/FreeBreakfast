//! [`Orthogonalizer`], X = S^(-1/2), on a card (tier 4, device 0):
//! benzene in cc-pVDZ, S the host integrals' overlap uploaded, X brought
//! back and held against the host's from the same S. The `orthogonalizer`
//! step's chain run, water's, is fb-steps' (`steps/tests/device/steps_device.rs`).
//!
//! The reference is cyclic Jacobi on the host's S, then `V diag(w^(-1/2))
//! Vᵀ`. The bar is fixed by analysis, one run: X moves by about
//! `½ λ_min^(-3/2)` per unit of backward error in S, so its error relative
//! to its largest element, `λ_min^(-1/2)`, is the eigensolve's backward
//! error relative to `‖S‖₂` times `κ₂(S) / 2`. A Householder eigensolve's
//! backward error is a modest multiple of `ε ‖S‖₂` (the worst-case bound
//! carries a factor `n` that is not seen in practice), and `κ₂(S)` is
//! 2.4e4 for benzene in cc-pVDZ (printed), so the error is about
//! `ε κ₂ / 2 ≈ 3e-12`, and 1e-10 of the largest element holds over a
//! decade of margin, Jacobi's own error, `ε κ₂`-sized too, inside it.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plan and host reference; it reads its result back, the harness waits"
)]

use std::path::Path;
use std::sync::Arc;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, PinnedBuf,
};
use fb_core_gpu::device::{GpuResources, syevd_lwork};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_scf::{EIGENVALUE_FLOOR, Orthogonalizer};

/// The bar: X's error relative to its largest element.
const BAR: f64 = 1e-10;

/// The eigenvalues (ascending) and eigenvectors (column-major) of the
/// symmetric `n × n` `a`, by cyclic Jacobi to round-off.
fn jacobi(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i + n * i] = 1.0;
    }
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|j| (0..j).map(move |i| (i, j)))
            .map(|(i, j)| a[i + n * j] * a[i + n * j])
            .sum();
        if off < 1e-32 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p + n * q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q + n * q] - a[p + n * p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k + n * p], a[k + n * q]);
                    a[k + n * p] = c * akp - s * akq;
                    a[k + n * q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p + n * k], a[q + n * k]);
                    a[p + n * k] = c * apk - s * aqk;
                    a[q + n * k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k + n * p], v[k + n * q]);
                    v[k + n * p] = c * vkp - s * vkq;
                    v[k + n * q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i + n * i].total_cmp(&a[j + n * j]));
    let values = order.iter().map(|&i| a[i + n * i]).collect();
    let vectors = order
        .iter()
        .flat_map(|&j| v[n * j..n * (j + 1)].to_vec())
        .collect();
    (values, vectors)
}

/// The host's S^(-1/2) of the packed `s`, and κ₂(S).
fn host_x(packed: &[f64], n: usize) -> (Vec<f64>, f64) {
    let mut s = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..=p {
            let v = packed[p * (p + 1) / 2 + q];
            s[p + n * q] = v;
            s[q + n * p] = v;
        }
    }
    let (w, v) = jacobi(s, n);
    let scale: Vec<f64> = w
        .iter()
        .map(|&w| {
            if w <= EIGENVALUE_FLOOR {
                0.0
            } else {
                1.0 / w.sqrt()
            }
        })
        .collect();
    let mut x = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            x[i + n * j] = (0..n).map(|k| v[i + n * k] * scale[k] * v[j + n * k]).sum();
        }
    }
    (x, w[n - 1] / w[0])
}

/// What the plan's one step reads: S, `n × n` column-major, and syevd's
/// work at the order `n`.
struct Shared {
    s: Vec<f64>,
    n: usize,
    lwork: usize,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    probe: Slot<Found>,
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

/// S and X on gpu0, their staging, and X on the host.
struct Found {
    s: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    host: Vec<f64>,
}

/// The body's tenants at the shared order.
fn tenants(s: &Shared) -> (Layout, Layout, Orthogonalizer) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let body = Orthogonalizer::new(&mut device, &mut pinned, (s.n, s.lwork));
    (device, pinned, body)
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "orthogonalizer probe";
    type Output = Found;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Found> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Found> {
        let (device, pinned, _) = tenants(s);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        budget.locks([LockId::Gpu(0)]);
        let n2 = s.n * s.n;
        Ok(Found {
            s: budget.device(0, n2),
            x: budget.device(0, n2),
            staging: Some(budget.pinned(0, n2)),
            host: Vec::new(),
        })
    }

    fn compute(
        out: &mut Found,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let gpu = held.gpu(0);
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&s.s);
        staging = gpu.stream().upload(&mut out.s, staging)?.sync()?;
        let (_, _, body) = tenants(s);
        body.run(gpu, scratch, &out.s, &mut out.x)?;
        staging = gpu.stream().download(staging, &out.x)?.sync()?;
        out.host = staging.to_vec();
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

/// `xyz` of the workspace's `tests/data` in cc-pVDZ: X on the card against
/// the host's, within [`BAR`] of its largest element.
fn x_against_the_host(xyz: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data")
        .join(xyz);
    let m = fb_io::xyz::read_xyz(&path, 0, 1).unwrap();
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&m)
        .unwrap();
    let n = basis.nao_sphe() as usize;
    let packed = fb_integrals_host::s_overlap::overlap(&basis);
    let (want, kappa) = host_x(&packed, n);
    let mut s = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..=p {
            let v = packed[p * (p + 1) / 2 + q];
            s[p + n * q] = v;
            s[q + n * p] = v;
        }
    }
    let _card = fb_core_gpu::device::hold_the_card();
    let lwork = {
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();
        syevd_lwork([n], |k| gpu.syevd_lwork(k)).unwrap()
    };
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, vec![0], false),
        locks: Locks::new(&[0]),
        shared: Shared { s, n, lwork },
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(1);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let got = &plan.output(Probe).host;
    let largest = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let error = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, |m, d| if d.is_nan() { f64::NAN } else { m.max(d) })
        / largest;
    println!(
        "{xyz}: n {n}, κ₂(S) {kappa:.3e}, ε κ₂ / 2 = {:.1e}, max |X - X_host| / max |X_host| = \
         {error:.2e} (bar {BAR:e})",
        f64::EPSILON * kappa / 2.0
    );
    assert!(
        !error.is_nan() && error <= BAR,
        "{xyz}: {error:e} > {BAR:e}"
    );
}

/// Benzene, κ₂(S) a hundred times water's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn benzenes_x_matches_the_hosts_inverse_square_root_of_s() {
    x_against_the_host("benzene.xyz");
}
