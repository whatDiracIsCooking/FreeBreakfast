//! `gradient::Tenants::with_adjoints` (tier 4; `docs/gradient.md`, "One
//! pass for several adjoints"): k adjoints' derivative pass from one
//! partner, one fit and one `three_center_run`, against each adjoint's own
//! `with_adjoint` call on the same tenants. Each adjoint's three-center
//! term, D, W and W_PQ within [`BAR`] of the largest element of its own
//! call's: the same fp64 products, summed in another order (the fit's
//! weight over the k stores, the several-density kernel's adds), with T,
//! the stores and the Coulomb vectors each made the same way.
//!
//! The point is `common::water`'s state-averaged water at SA3 of equal
//! weights, where `common::pass` runs the pass; each adjoint's mix
//! (summing to 1), ζ's pair matrix, `(z_o, z_c, Θ)` and extra MO adjoint
//! (h̄ and each Λ_Q symmetric) are seeded, a seed of their own each. k = 2
//! and 3, and k = 7, past `FB_THREE_CENTER_GRADIENT_MAX_DENSITIES`' six a
//! launch, so `three_center_run`'s second batch.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::gradient::MoAdjoint;

use crate::common;

use common::fd::direction;
use common::pass::Pass;
use common::water::{self, Cas, EriS, Run, Sa, Shared};

/// SA3 at equal weights, the module's point.
const SA3: [f64; 3] = [1.0 / 3.0; 3];
/// Each piece against its own call's, of its largest element: the same
/// products summed in another order, a few ulps of each sum's terms.
const BAR: f64 = 1e-12;
/// The pieces' names, in `Pass::raw`'s order.
const NAMES: [&str; 4] = ["three-center term", "D", "W", "W_PQ"];

/// One adjoint's seeded inputs on the host.
struct Seeded {
    mix: Vec<f64>,
    pairs: Vec<f64>,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    x: Vec<f64>,
    z_o: Vec<f64>,
    z_c: Vec<f64>,
    theta: Vec<f64>,
}

/// The symmetric part of `v`, `n × n` column-major.
fn symmetric(v: &[f64], n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|at| 0.5 * (v[at] + v[at / n + n * (at % n)]))
        .collect()
}

impl Seeded {
    /// Adjoint `seed`'s inputs at the water's shape.
    fn new<E>(s: &Shared<E>, seed: u64) -> Seeded {
        let w = &s.water;
        let (m, q, nr) = (w.n_mo, s.dims.n_aux, SA3.len());
        let seeded = |at: u64, len: usize| direction(1000 * seed + at, len);
        // A mix summing to 1, each root near a third.
        let raw: Vec<f64> = (seeded(0, nr).iter())
            .map(|d| 1.0 / 3.0 + 0.2 * d)
            .collect();
        let sum: f64 = raw.iter().sum();
        let mut pairs = vec![0.0; nr * nr];
        let upper = seeded(1, nr * (nr - 1) / 2);
        let mut at = 0;
        for r in 0..nr {
            for s in r + 1..nr {
                pairs[r + nr * s] = upper[at];
                at += 1;
            }
        }
        let lambda = seeded(3, q * m * m);
        let lambda = (0..q * m * m)
            .map(|at| {
                let (k, xy) = (at % q, at / q);
                let yx = xy / m + m * (xy % m);
                0.5 * (lambda[at] + lambda[k + q * yx])
            })
            .collect();
        Seeded {
            mix: raw.iter().map(|v| v / sum).collect(),
            pairs,
            h_bar: symmetric(&seeded(2, m * m), m),
            lambda,
            x: seeded(4, m * m),
            z_o: seeded(5, s.count()),
            z_c: seeded(6, nr * s.dim()),
            theta: seeded(7, nr * (nr - 1) / 2),
        }
    }
}

struct ProbeOutput {
    pass: Pass,
    sa: Sa,
    /// Each adjoint's worst piece against its own call's, by piece.
    worst: Vec<[f64; 4]>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, usize>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, usize>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<usize>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<usize>,
        gpus: usize,
        on: &mut Demands<'_, Run<ProbeOutput, usize>, Self>,
    ) {
        let (cas, pass) = (Cas::demands(s), Pass::demands(s, gpus));
        on.bytes(EriS, cas.0.max(pass.0), cas.1.max(pass.1));
    }

    fn mem_budget(s: &Shared<usize>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The pass's tenants first, where its manager calls take them.
        let pass = Pass::new(s, budget, (&mut device, &mut pinned), (SA3.len(), s.extra))?;
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &SA3)?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            pass,
            sa,
            worst: Vec::new(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, usize>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let k = s.extra;
        let seeded: Vec<Seeded> = (0..k as u64)
            .map(|j| Seeded::new(s, 10 * k as u64 + j))
            .collect();
        let extras: Vec<MoAdjoint<'_>> = (seeded.iter())
            .map(|x| MoAdjoint {
                h_bar: &x.h_bar,
                lambda: &x.lambda,
                x: &x.x,
            })
            .collect();
        let adjoints: Vec<_> = (seeded.iter().zip(&extras))
            .map(|(x, extra)| {
                (
                    &x.mix[..],
                    &x.pairs[..],
                    extra,
                    (&x.z_o[..], &x.z_c[..], &x.theta[..]),
                )
            })
            .collect();
        let ProbeOutput { pass, sa, worst } = out;
        let mut tenants = pass.carve(lease)?;
        sa.run(s, manager, held, lease, |held, p| {
            let alone = pass.raw(&mut tenants, (s, manager, held), &p, &adjoints, false)?;
            let start = std::time::Instant::now();
            let together = pass.raw(&mut tenants, (s, manager, held), &p, &adjoints, true)?;
            println!(
                "k = {k}: one with_adjoints call in {:.2} s",
                start.elapsed().as_secs_f64()
            );
            *worst = (alone.iter().zip(&together))
                .map(|(alone, together)| {
                    std::array::from_fn(|piece| {
                        let (want, got) = (&alone[piece], &together[piece]);
                        let scale = want.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
                        let off =
                            (want.iter().zip(got)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
                        off / scale
                    })
                })
                .collect();
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, usize>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, usize>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// k adjoints in one pass against k calls of one (the module's doc).
fn shared_pass(k: usize) {
    let start = std::time::Instant::now();
    let plan = water::run(Probe, k);
    println!(
        "k = {k}: the plan in {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let worst = &plan.output(Probe).worst;
    assert_eq!(worst.len(), k, "a row an adjoint");
    for (j, row) in worst.iter().enumerate() {
        for (name, off) in NAMES.iter().zip(row) {
            println!(
                "k = {k}, adjoint {j}: {name} off its own call's by {off:.1e} of its largest (bar {BAR:e})"
            );
            assert!(
                *off <= BAR,
                "adjoint {j}'s {name} is {off:e} off its own call's"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn sa3_water_two_adjoints_in_one_pass_match_their_own_passes() {
    shared_pass(2);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn sa3_water_three_adjoints_in_one_pass_match_their_own_passes() {
    shared_pass(3);
}

/// Slow (`docs/testing.md`, "Slow cases"): seven adjoints' own passes;
/// `sa3_water_three_adjoints_in_one_pass_match_their_own_passes` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sa3_water_seven_adjoints_past_a_launch_match_their_own_passes() {
    if fb_core_gpu::device::fast_tests() {
        return;
    }
    shared_pass(7);
}
