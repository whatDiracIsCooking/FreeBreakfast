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
//!
//! **The store and its partner in parts** (`docs/casscf_gradient.md`, "The
//! store and the pairs"): at k = 2, Λ in the two pieces above, the stores'
//! and the partner's leading rows on gpu0 at no rows, a run ending inside
//! the virtual rows before Λ's second piece does, and every row, each
//! against the all-host call. The store as the call leaves it (fitted) and
//! its partner within [`STORE_BAR`] of the largest element, D and W within
//! [`BAR`], the three-center term within [`TERM_BAR`] of its largest and
//! W_PQ within [`W_PQ_BAR`] of its Frobenius norm: the same products with
//! the S⁰ terms' and the fit's sums reordered.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use common::fd::direction;
use common::pass::Pass;
use common::water::{self, Cas, EriS, Run, Sa, Shared};
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::{max_abs, symmetrize};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_mcscf::gradient::MoAdjoint;

use crate::common;

/// SA3 at equal weights, the module's point.
const SA3: [f64; 3] = [1.0 / 3.0; 3];
/// Each piece against its own call's, of its largest element: the same
/// products summed in another order, a few ulps of each sum's terms.
const BAR: f64 = 1e-12;
/// The store and its partner in parts against the all-host call's, of the
/// largest element: `n_mo` terms of a few ulps each reordered
/// (`experimental/derivative_pass_share`'s store bar).
const STORE_BAR: f64 = 1e-12;
/// The three-center term in parts, of its largest: the pass two's bar of
/// `experimental/derivative_pass_share`.
const TERM_BAR: f64 = 1e-10;
/// W_PQ in parts, of its Frobenius norm: the fit's bar of
/// `experimental/derivative_pass_share`.
const W_PQ_BAR: f64 = 3.4e-8;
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
    let mut s = v.to_vec();
    symmetrize(&mut s, n);
    s
}

impl Seeded {
    /// Adjoint `seed`'s inputs at the water's shape.
    fn new<E>(s: &Shared<E>, seed: u64) -> Self {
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
        Self {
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

/// What a run hands over in parts beside its all-host call.
#[derive(Clone, Copy, PartialEq)]
enum Parts {
    /// Nothing: each adjoint's own call against the one pass.
    None,
    /// Λ, at each of [`WAYS`].
    Lambda,
    /// Λ in two pieces, and the store and partner at each of [`ROWS`].
    Store,
}

/// The run's adjoints and what it hands in parts.
type Case = (usize, Parts);

/// The store's and partner's device rows a run of [`Parts::Store`] takes.
const ROWS: [&str; 3] = ["no rows", "a run into the virtuals", "every row"];

/// How many of Λ's leading rows a way holds on gpu0, in its two pieces.
const WAYS: [&str; 3] = ["no rows", "two pieces into the virtuals", "whole"];

struct ProbeOutput {
    pass: Pass,
    sa: Sa,
    /// Every adjoint's Λ on gpu0 and its way up, when in parts.
    parts: Option<(DeviceBuf<f64>, PinnedBuf<f64>)>,
    /// The stores' and the partner's device parts, when they are in parts.
    stores: Option<(DeviceBuf<f64>, DeviceBuf<f64>)>,
    /// The store, its partner, the three-center term and W_PQ against
    /// the all-host call's, by [`ROWS`], in parts.
    rows: Vec<[f64; 4]>,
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
                let scale = max_abs(want);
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
        let (k, parts) = s.extra;
        let pass = Pass::new(s, budget, (&mut device, &mut pinned), (SA3.len(), k))?;
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &SA3)?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let big = s.dims.n_aux * s.water.n_mo * s.water.n_mo;
        let stores =
            (parts == Parts::Store).then(|| (budget.device(0, k * big), budget.device(0, big)));
        let parts =
            (parts != Parts::None).then(|| (budget.device(0, k * big), budget.pinned(0, big)));
        Ok(ProbeOutput {
            pass,
            sa,
            parts,
            stores,
            rows: Vec::new(),
            worst: Vec::new(),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's forward and adjoint calls in the order its buffers are written"
    )]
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
            stores,
            rows,
            worst,
        } = out;
        let mut tenants = pass.carve(lease)?;
        if in_parts == Parts::Store {
            let (m, row) = (s.water.n_mo, s.dims.n_aux * s.water.n_mo);
            let occ = s.water.n_core + s.water.n_act;
            let (mut device, mut end) = parts.take().expect("in parts, Λ's buffers");
            let (mut store_dev, mut partner_dev) = stores.take().expect("the stores' parts");
            for (j, x) in seeded.iter().enumerate() {
                end[..x.lambda.len()].copy_from_slice(&x.lambda);
                let up = &mut part_mut(&mut device, j * m * row, m * row);
                end = held.gpu(0).stream().upload(up, end)?.sync()?;
            }
            let device = &device;
            // The run's cut: inside the virtual rows, before Λ's second
            // piece ends at `m - 2`.
            let cut = (occ + m - 2) / 2;
            assert!(
                occ < cut && cut < m - 2,
                "the cut lies inside Λ's second piece"
            );
            let mut end = Some(end);
            return sa.run(s, manager, held, lease, |held, p| {
                let host = pass.raw(
                    &mut tenants,
                    (s, manager, held),
                    &p,
                    &adjoints,
                    Some((None, None)),
                )?;
                let (want_store, want_partner) = (pass.host().0.to_vec(), pass.host().1.to_vec());
                let extras: Vec<MoAdjoint<'_>> = (seeded.iter().enumerate())
                    .map(|(j, x)| MoAdjoint {
                        h_bar: &x.h_bar,
                        lambda: split(1, (device, j * m * row, &x.lambda), (m, row, occ)),
                        x: &x.x,
                    })
                    .collect();
                let these: Vec<_> = (adjoints.iter().zip(&extras))
                    .map(|(&(mix, pairs, _, z), extra)| (mix, pairs, extra, z))
                    .collect();
                for r in [0, cut, m] {
                    let on = r * row;
                    let parts = (r > 0).then(|| {
                        (
                            part_mut(&mut store_dev, 0, k * on),
                            part_mut(&mut partner_dev, 0, on),
                        )
                    });
                    let (store, partner) = parts.map_or((None, None), |(a, b)| (Some(a), Some(b)));
                    let got = pass.raw(
                        &mut tenants,
                        (s, manager, held),
                        &p,
                        &these,
                        Some((store, partner)),
                    )?;
                    // The whole store and partner from their two parts.
                    let (h_store, h_partner) = pass.host();
                    let mut down =
                        |from: &DeviceBuf<f64>, at: usize, len: usize| -> Result<Vec<f64>> {
                            let e = end.take().expect("the end is home");
                            let e = held
                                .gpu(0)
                                .stream()
                                .download(e, &part(from, at, len))?
                                .sync()?;
                            let got = e[..len].to_vec();
                            end = Some(e);
                            Ok(got)
                        };
                    let mut got_store = Vec::with_capacity(want_store.len());
                    let rest = m * row - on;
                    for j in 0..k {
                        got_store.extend(down(&store_dev, j * on, on)?);
                        got_store.extend_from_slice(&h_store[j * rest..(j + 1) * rest]);
                    }
                    let mut got_partner = down(&partner_dev, 0, on)?;
                    got_partner.extend_from_slice(&h_partner[..rest]);
                    let of_largest = |want: &[f64], got: &[f64]| {
                        let scale = max_abs(want);
                        let off =
                            (want.iter().zip(got)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
                        off / scale
                    };
                    let worst_got = worst_of(&host, &got);
                    let w_pq = (host.iter().zip(&got))
                        .map(|(want, got)| {
                            let norm = want[3].iter().map(|x| x * x).sum::<f64>().sqrt();
                            let off = (want[3].iter().zip(&got[3]))
                                .map(|(a, b)| (a - b) * (a - b))
                                .sum::<f64>()
                                .sqrt();
                            off / norm
                        })
                        .fold(0.0_f64, f64::max);
                    let term = worst_got.iter().map(|w| w[0]).fold(0.0_f64, f64::max);
                    rows.push([
                        of_largest(&want_store[..k * m * row], &got_store),
                        of_largest(&want_partner, &got_partner),
                        term,
                        w_pq,
                    ]);
                    worst.extend(worst_got);
                }
                Ok(())
            });
        }
        if in_parts == Parts::Lambda {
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
                let host = pass.raw(
                    &mut tenants,
                    (s, manager, held),
                    &p,
                    &adjoints,
                    Some((None, None)),
                )?;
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
                    let got = pass.raw(
                        &mut tenants,
                        (s, manager, held),
                        &p,
                        &these,
                        Some((None, None)),
                    )?;
                    worst.extend(worst_of(&host, &got));
                }
                Ok(())
            });
        }
        sa.run(s, manager, held, lease, |held, p| {
            let alone = pass.raw(&mut tenants, (s, manager, held), &p, &adjoints, None)?;
            let start = std::time::Instant::now();
            let together = pass.raw(
                &mut tenants,
                (s, manager, held),
                &p,
                &adjoints,
                Some((None, None)),
            )?;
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// k adjoints in one pass against k calls of one (the module's doc).
fn shared_pass(k: usize) {
    let start = std::time::Instant::now();
    let plan = water::run(Probe, (k, Parts::None));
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
    if fb_core::testing::fast_tests() {
        return;
    }
    shared_pass(7);
}

/// Λ in parts at k = 2 against the all-host call (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sa3_water_lambda_on_gpu0_in_parts_matches_the_all_host_pass() {
    let plan = water::run(Probe, (2, Parts::Lambda));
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

/// The store and its partner in parts at k = 2 against the all-host call
/// (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sa3_water_store_on_gpu0_in_parts_matches_the_all_host_pass() {
    let plan = water::run(Probe, (2, Parts::Store));
    let (rows, worst) = (&plan.output(Probe).rows, &plan.output(Probe).worst);
    assert_eq!(rows.len(), ROWS.len(), "a row a device part");
    assert_eq!(
        worst.len(),
        2 * ROWS.len(),
        "a row an adjoint a device part"
    );
    let names = ["store", "partner", "three-center term", "W_PQ"];
    let bars = [STORE_BAR, STORE_BAR, TERM_BAR, W_PQ_BAR];
    for (at, row) in rows.iter().enumerate() {
        for ((name, off), bar) in names.iter().zip(row).zip(bars) {
            println!(
                "store at {}: {name} off the all-host call's by {off:.1e} (bar {bar:e})",
                ROWS[at]
            );
            assert!(
                *off <= bar,
                "store at {}: the {name} is {off:e} off",
                ROWS[at]
            );
        }
    }
    for (at, row) in worst.iter().enumerate() {
        let (rows, j) = (ROWS[at / 2], at % 2);
        for (name, off) in NAMES.iter().zip(row).skip(1).take(2) {
            println!(
                "store at {rows}, adjoint {j}: {name} off the all-host call's by {off:.1e} of its largest (bar {BAR:e})"
            );
            assert!(
                *off <= BAR,
                "store at {rows}: adjoint {j}'s {name} is {off:e} off"
            );
        }
    }
}
