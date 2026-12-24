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
//!
//! **Λ in parts** (`docs/nevpt2_gradient.md`, "The derivative pass"): at
//! k = 2, each adjoint's Λ uploaded to gpu0 and handed to one
//! `with_adjoints` call as a device piece of no rows, as two pieces (the
//! occupied rows, then a run ending inside the virtual rows) beside the
//! host rest, and whole, each against the all-host call within [`BAR`]:
//! the store's `−½ Λ` reads the same doubles either way, so this bar holds
//! only the card's run-to-run differences.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{Part, part, part_mut};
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

/// The run's adjoints and whether it hands Λ in parts.
type Case = (usize, bool);

/// How many of Λ's leading rows a way holds on gpu0, in its two pieces.
const WAYS: [&str; 3] = ["no rows", "two pieces into the virtuals", "whole"];

struct ProbeOutput {
    pass: Pass,
    sa: Sa,
    /// Every adjoint's Λ on gpu0 and its way up, when in parts.
    parts: Option<(DeviceBuf<f64>, PinnedBuf<f64>)>,
    /// Each adjoint's worst piece against its own call's, by piece; in
    /// parts, against the all-host call's, a way's k rows after another's.
    worst: Vec<[f64; 4]>,
}

/// The worst of each piece of `got` against `want`, of its largest.
fn worst_of(want: &[[Vec<f64>; 4]], got: &[[Vec<f64>; 4]]) -> Vec<[f64; 4]> {
    (want.iter().zip(got))
        .map(|(want, got)| {
            std::array::from_fn(|piece| {
                let (want, got) = (&want[piece], &got[piece]);
                let scale = want.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
                let off = (want.iter().zip(got)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
                off / scale
            })
        })
        .collect()
}

/// Λ's device pieces and host rest at `way` ([`WAYS`]), adjoint j's Λ at
/// `at` of `device` and `host`, `rows` its rows of `row` elements and
/// `occ` the occupied ones.
fn split<'a>(
    way: usize,
    (device, at, host): (&'a DeviceBuf<f64>, usize, &'a [f64]),
    (rows, row, occ): (usize, usize, usize),
) -> ([Option<Part<'a, f64>>; 2], &'a [f64]) {
    match way {
        0 => ([Some(part(device, at, 0)), None], host),
        1 => {
            let end = rows - 2;
            assert!(occ < end, "the cut lies inside the virtual rows");
            (
                [
                    Some(part(device, at, occ * row)),
                    Some(part(device, at + occ * row, (end - occ) * row)),
                ],
                &host[end * row..],
            )
        }
        _ => ([Some(part(device, at, rows * row)), None], &[]),
    }
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Case>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Case>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Case>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Case>, gpus: usize, on: &mut Demands<'_, Run<ProbeOutput, Case>, Self>) {
        let (cas, pass) = (Cas::demands(s), Pass::demands(s, gpus));
        on.bytes(EriS, cas.0.max(pass.0), cas.1.max(pass.1));
    }

    fn mem_budget(s: &Shared<Case>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The pass's tenants first, where its manager calls take them.
        let (k, in_parts) = s.extra;
        let pass = Pass::new(s, budget, (&mut device, &mut pinned), (SA3.len(), k))?;
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &SA3)?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let big = s.dims.n_aux * s.water.n_mo * s.water.n_mo;
        let parts = in_parts.then(|| (budget.device(0, k * big), budget.pinned(0, big)));
        Ok(ProbeOutput {
            pass,
            sa,
            parts,
            worst: Vec::new(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Case>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let (k, in_parts) = s.extra;
        let seeded: Vec<Seeded> = (0..k as u64)
            .map(|j| Seeded::new(s, 10 * k as u64 + j))
            .collect();
        let extras: Vec<MoAdjoint<'_>> = (seeded.iter())
            .map(|x| MoAdjoint {
                h_bar: &x.h_bar,
                lambda: ([None, None], &x.lambda),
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
        let ProbeOutput {
            pass,
            sa,
            parts,
            worst,
        } = out;
        let mut tenants = pass.carve(lease)?;
        if in_parts {
            let (m, row) = (s.water.n_mo, s.dims.n_aux * s.water.n_mo);
            let occ = s.water.n_core + s.water.n_act;
            let (mut device, mut end) = parts.take().expect("in parts, Λ's buffers");
            for (j, x) in seeded.iter().enumerate() {
                end[..x.lambda.len()].copy_from_slice(&x.lambda);
                let up = &mut part_mut(&mut device, j * m * row, m * row);
                end = held.gpu(0).stream().upload(up, end)?.sync()?;
            }
            let device = &device;
            return sa.run(s, manager, held, lease, |held, p| {
                let host = pass.raw(&mut tenants, (s, manager, held), &p, &adjoints, true)?;
                for way in 0..WAYS.len() {
                    let extras: Vec<MoAdjoint<'_>> = (seeded.iter().enumerate())
                        .map(|(j, x)| MoAdjoint {
                            h_bar: &x.h_bar,
                            lambda: split(way, (device, j * m * row, &x.lambda), (m, row, occ)),
                            x: &x.x,
                        })
                        .collect();
                    let these: Vec<_> = (adjoints.iter().zip(&extras))
                        .map(|(&(mix, pairs, _, z), extra)| (mix, pairs, extra, z))
                        .collect();
                    let got = pass.raw(&mut tenants, (s, manager, held), &p, &these, true)?;
                    worst.extend(worst_of(&host, &got));
                }
                Ok(())
            });
        }
        sa.run(s, manager, held, lease, |held, p| {
            let alone = pass.raw(&mut tenants, (s, manager, held), &p, &adjoints, false)?;
            let start = std::time::Instant::now();
            let together = pass.raw(&mut tenants, (s, manager, held), &p, &adjoints, true)?;
            println!(
                "k = {k}: one with_adjoints call in {:.2} s",
                start.elapsed().as_secs_f64()
            );
            *worst = worst_of(&alone, &together);
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Case>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Case>, Self>,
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
    let plan = water::run(Probe, (k, false));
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

/// Λ in parts at k = 2 against the all-host call (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sa3_water_lambda_on_gpu0_in_parts_matches_the_all_host_pass() {
    let plan = water::run(Probe, (2, true));
    let worst = &plan.output(Probe).worst;
    assert_eq!(worst.len(), 2 * WAYS.len(), "a row an adjoint a way");
    for (at, row) in worst.iter().enumerate() {
        let (way, j) = (WAYS[at / 2], at % 2);
        for (name, off) in NAMES.iter().zip(row) {
            println!(
                "Λ {way}, adjoint {j}: {name} off the all-host call's by {off:.1e} of its largest (bar {BAR:e})"
            );
            assert!(
                *off <= BAR,
                "Λ {way}: adjoint {j}'s {name} is {off:e} off the all-host call's"
            );
        }
    }
}
