//! `fb_mcscf::nevpt2::cubic_product`'s `qd_sc_cubic_product` with its
//! weight slot on GPU 0 (tier 4): the second line tangent of E\[W\] +
//! Φ^SA's adjoint at fixed multipliers z along straight lines of the raw
//! inputs and the weights, (h + s ḣ, B + s Ḃ, c + s ċ, w + s ẇ), and p̈, the
//! second line tangent of p_r = ⟨γ̄_SA + 𝒲, γ_r⟩
//! (`docs/nevpt2_cubic.md`, "Dynamic weights"). The point, W and the lines
//! are `nevpt2_qd_sc_cubic_product_device`'s, each with a seeded ẇ = (x,
//! −x), x in [0.15, 0.35] (`TAKEN`'s seed).
//!
//! - **Check (a), against the difference of the first tangent**: each of
//!   ḧ̄, Λ̈, Ÿ, Ẍ, Ä and p̈ whole, against the committed five-point central
//!   difference at h = `TAKEN.h` of the raw first tangent along the line
//!   at the inputs and the weights moved along it. Each must be within
//!   1e-7 of that output's largest element (`docs/nevpt2_cubic.md`, "The
//!   bars"). The first tangent is E\[W\]'s by `qd_adjoint_tangent` with its
//!   weight slot and its ṗ, plus Φ^SA's by the odd five-point stencil over
//!   `zc::adjoint` at the weights moved with the rung, and Φ^SA's share of
//!   ṗ, ⟨𝒲̇, γ_r⟩ + ⟨𝒲, γ̇_r⟩, 𝒲̇ that stencil over `zc::adjoint`'s 𝒲 and
//!   γ_r and γ̇_r the walks' own dm1 and its tangent. Ẋ and Ȧ are
//!   `source_tangent`'s at the sums.
//! - **The term is what the case tests**: with ẇ dropped from the line,
//!   some output misses by more than ten times the bar.
//!
//! The guard is E\[W\] and Φ^SA at the point, within 1e-10. The whole line
//! is slow, and the CI line is its representative on the push gate.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::collections::BTreeMap;
use std::time::Instant;

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::DeviceStringSet;
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{GpuResources, part, split_at_mut};
use fb_mcscf::nevpt2::cubic_product::{qd_sc_cubic_product, qd_sc_cubic_product_scratch};
use fb_mcscf::nevpt2::hessian_product::{
    product_len, qd_adjoint_tangent, qd_adjoint_tangent_scratch, source_tangent,
};
use fb_mcscf::nevpt2::qd_adjoint::arrays_len;
use fb_mcscf::nevpt2::qd_hvp::{
    sc_effective_hamiltonian_hvp_partnered, sc_effective_hamiltonian_hvp_scratch,
};
use fb_mcscf::nevpt2::sc_adjoint::{
    sc_effective_hamiltonian_adjoint, sc_effective_hamiltonian_adjoint_scratch,
};
use fb_mcscf::nevpt2::tangent::qd_outputs_len;
use fb_mcscf::nevpt2::zc;

use crate::common::fd;
use crate::nevpt2_qd_sc_cubic_product_device::{PHI_STEP, WEIGHTS, line, point, w};
use crate::nevpt2_sc_cubic_product_device::{
    BAR, BATCH, GUARD, NAMES, Point, dot, functional, ledger, multipliers, set,
};
use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::testing::{download, upload};

const TEST: &str = "nevpt2_qd_sc_cubic_weight_device";
/// Check (a)'s step, ẇ's seed and the lines' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: 9.765_625e-4,
    seed: 5239,
    directions: [52_331, 52_332],
};

/// ẇ = (x, −x), x seeded in [0.15, 0.35].
fn w_dot() -> Vec<f64> {
    let x = 0.25 + 0.1 * fd::direction(TAKEN.seed, 2)[0];
    vec![x, -x]
}

/// The weights at s along ẇ.
fn weights_at(s: f64) -> Vec<f64> {
    WEIGHTS
        .iter()
        .zip(w_dot())
        .map(|(w, d)| w + s * d)
        .collect()
}

/// What one evaluation asks for.
#[derive(Clone, Copy, PartialEq)]
enum Ask {
    /// The second line tangent, with ẇ or with it dropped.
    Cubic { dropped: bool },
    /// The raw first tangent along the line.
    Tangent,
}

/// One evaluation: the six outputs, E\[W\] and Φ^SA.
struct Eval {
    outputs: [Vec<f64>; 6],
    energy: f64,
    phi: f64,
}

/// `ask` at `at` and the weights `weights` along `d` and ẇ.
#[allow(
    clippy::too_many_lines,
    reason = "the harness, then one of two products"
)]
fn evaluate(at: &Point, weights: &[f64], d: &Point, ask: Ask) -> Eval {
    let heap = ledger();
    let budget = heap.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let set = set();
    let mut layout = Layout::new();
    let span = layout.span(DeviceStringSet::staging_len(&set));
    let spans = SigmaSpans::new(&mut layout, &set, &set).unwrap();
    let f = functional();
    let n = weights.len();
    let tables = ledger();
    tables
        .budget("tables")
        .scratch(0, Kind::Device, layout.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let mut strings = DeviceStringSet::new(lease.device(0, span), &set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&set));
    drop(
        strings
            .upload(stream, &set, staging)
            .unwrap()
            .sync()
            .unwrap(),
    );
    let zc_lens = zc::adjoint_scratch(&f, n, &spans);
    let cubic_lens = qd_sc_cubic_product_scratch(&f, &spans, n, BATCH).unwrap();
    let mut sigma = spans.carve(&lease, 0);
    let strings = (&strings, &strings);

    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let (m2, bq, ny) = (m * m, m * m * q, at.c.len());
    let up = |x: &[f64]| upload(&budget, 0, stream, x).unwrap();
    let (h, b, c, z) = (up(&at.h), up(&at.b), up(&at.c), up(&multipliers()));
    let (hd, bd, cd) = (up(&d.h), up(&d.b), up(&d.c));
    let (w, wd) = (w(), w_dot());
    let integrals = (part(&h, 0, m2), part(&b, 0, bq));
    let (vectors, zp) = (part(&c, 0, ny), part(&z, 0, m2));
    let line = (part(&hd, 0, m2), part(&bd, 0, bq), part(&cd, 0, ny));
    let len = product_len(&f, ny);
    let mut product = budget.device::<f64>(0, len);
    let (mut outputs, energy, phi, p) = match ask {
        Ask::Cubic { dropped } => {
            let (device, pinned, work) = cubic_lens;
            let mut scratch = budget.device::<f64>(0, device);
            let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
            let mut work = vec![0.0; work];
            let got = qd_sc_cubic_product(
                &gpu,
                &f,
                integrals,
                (&mut sigma, strings),
                (weights, vectors),
                (&w, zp),
                BATCH,
                (line.0, line.1, line.2, (!dropped).then_some(&wd[..])),
                &mut product,
                (&mut host, &mut work),
                &mut scratch,
            )
            .unwrap();
            let energy: f64 = (got.adjoint.walked.iter().zip(&w))
                .map(|(e, w)| w * e.total)
                .sum();
            let all = download(&budget, 0, stream, &part(&product, 0, len)).unwrap();
            (all, energy, got.phi, got.p_ddot)
        }
        Ask::Tangent => {
            let (ad, ap) = sc_effective_hamiltonian_adjoint_scratch(&f.counts, BATCH).unwrap();
            let (hd2, hp) = sc_effective_hamiltonian_hvp_scratch(&f.counts, BATCH).unwrap();
            let (device, pinned) =
                qd_adjoint_tangent_scratch(&f, n, ny / n, (ad.max(hd2), ap.max(hp))).unwrap();
            let mut scratch = budget.device::<f64>(0, device.max(zc_lens.0));
            let mut host = Some(budget.pinned::<f64>(0, pinned.max(zc_lens.1).max(1)));
            let mut work = vec![0.0; zc_lens.2];
            let (outs, bars) = (qd_outputs_len(&f, n), arrays_len(&f, n).1);
            let mut buffers = [outs, outs, bars, bars].map(|l| budget.device::<f64>(0, l));
            let mut adjoint = [m2, bq, ny].map(|l| budget.device::<f64>(0, l));
            let (mut ht, mut rest) = split_at_mut(&mut product, m2);
            let (mut lt, mut rest) = split_at_mut(&mut rest, bq);
            let (mut yt, mut rest) = split_at_mut(&mut rest, ny);
            let (mut xt, mut at_) = split_at_mut(&mut rest, m2);
            let counts = f.counts;
            let [v0, v1, v2, v3] = &mut buffers;
            let [a0, a1, a2] = &mut adjoint;
            // The roots' dm1 and their tangents, as the walks are handed them.
            let own = |pairs: &[fb_mcscf::nevpt2::sc::EnergyInputs<'_>]| -> Vec<Vec<f64>> {
                (0..n)
                    .map(|r| download(&budget, 0, stream, &pairs[r * n + r].dm1).unwrap())
                    .collect()
            };
            let (mut gammas, mut gamma_dots) = (Vec::new(), Vec::new());
            let (base, _, p_dot) = qd_adjoint_tangent(
                &gpu,
                &f,
                weights,
                integrals,
                strings,
                &vectors,
                (line.0, line.1, line.2, Some(&wd[..])),
                (
                    |qd, bars, lambda, transition, host, scratch| {
                        gammas = own(&qd.pairs());
                        sc_effective_hamiltonian_adjoint(
                            &gpu,
                            &counts,
                            &qd.blocks(),
                            &qd.pairs(),
                            &w,
                            BATCH,
                            bars,
                            lambda,
                            transition,
                            host,
                            scratch,
                        )
                    },
                    |x, along, bars, (lambda, frozen), transition, host, scratch| {
                        gamma_dots = own(&along.pairs());
                        let (blocks, pairs) = (along.blocks(), along.pairs());
                        sc_effective_hamiltonian_hvp_partnered(
                            &gpu,
                            &counts,
                            &x.blocks(),
                            &x.pairs(),
                            &w,
                            BATCH,
                            &[(&blocks, &pairs[..])],
                            &[],
                            bars,
                            (std::slice::from_mut(lambda), frozen),
                            |_, bra, ket, got| transition(bra, ket, got),
                            host,
                            scratch,
                        )
                        .map(|(_, mut reports)| reports.remove(0))
                    },
                ),
                (v0, v1, v2, v3),
                (a0, a1, a2),
                (&mut ht, &mut lt, &mut yt),
                &mut host,
                &mut scratch,
            )
            .unwrap();
            let energy: f64 = (base.walked.iter().zip(&w)).map(|(e, w)| w * e.total).sum();
            // Φ^SA's adjoint onto E[W]'s and its tangent onto theirs, the
            // weights moved with the rung, 𝒲's tangent by the same stencil.
            let mut w_act = budget.device::<f64>(0, a * a);
            let mut sink = budget.device::<f64>(0, m2);
            let phi = zc::adjoint(
                &gpu,
                &f,
                integrals,
                (&mut sigma, strings),
                (weights, vectors),
                zp,
                (a0, a1, a2, &mut w_act),
                (&mut host, &mut work),
                &mut scratch,
            )
            .unwrap();
            let w_now = download(&budget, 0, stream, &part(&w_act, 0, a * a)).unwrap();
            let mut w_tangent = vec![0.0; a * a];
            for (k, weight) in [(1.0, 2.0 / 3.0), (2.0, -1.0 / 12.0)] {
                for sign in [1.0, -1.0] {
                    let s = sign * k * PHI_STEP;
                    let moved = at.moved(d, s);
                    let (bs, cs) = (up(&moved.b), up(&moved.c));
                    let ws: Vec<f64> = weights.iter().zip(&wd).map(|(w, d)| w + s * d).collect();
                    let zs: Vec<f64> = multipliers()
                        .iter()
                        .map(|x| sign * weight / PHI_STEP * x)
                        .collect();
                    let zs = up(&zs);
                    zc::adjoint(
                        &gpu,
                        &f,
                        (integrals.0, part(&bs, 0, bq)),
                        (&mut sigma, strings),
                        (&ws, part(&cs, 0, ny)),
                        part(&zs, 0, m2),
                        (&mut sink, &mut lt, &mut yt, &mut w_act),
                        (&mut host, &mut work),
                        &mut scratch,
                    )
                    .unwrap();
                    let got = download(&budget, 0, stream, &part(&w_act, 0, a * a)).unwrap();
                    w_tangent.iter_mut().zip(got).for_each(|(t, x)| *t += x);
                }
            }
            let p: Vec<f64> = (0..n)
                .map(|r| p_dot[r] + dot(&w_tangent, &gammas[r]) + dot(&w_now, &gamma_dots[r]))
                .collect();
            source_tangent(
                &gpu,
                &f,
                integrals,
                (part(&*a0, 0, m2), part(&*a1, 0, bq)),
                (line.0, line.1),
                (part(&ht, 0, m2), part(&lt, 0, bq)),
                (&mut xt, &mut at_),
            )
            .unwrap();
            let all = download(&budget, 0, stream, &part(&product, 0, len)).unwrap();
            (all, energy, phi, p)
        }
    };
    outputs.extend(p);
    let mut from = 0;
    let outputs = [m2, bq, ny, m2, m2, n].map(|l| {
        from += l;
        outputs[from - l..from].to_vec()
    });
    Eval {
        outputs,
        energy,
        phi,
    }
}

fn key(k: usize) -> String {
    format!("line{k}")
}

/// The worst output's miss of the difference along line `k`, in bars.
fn misses(k: usize, got: &Eval, reference: &fd::Case, what: &str) -> f64 {
    let names = NAMES.iter().copied().chain(["p̈"]);
    let mut from = 0;
    let mut most = 0.0_f64;
    for (name, output) in names.zip(&got.outputs) {
        let diff = &reference.difference[0][from..from + output.len()];
        from += output.len();
        let (off, big) = (max_abs_diff(output, diff), max_abs(diff));
        eprintln!("line {k} (a{what}) {name}: off {off:.1e} of its largest element {big:.1e}");
        most = most.max(off / (BAR * big));
    }
    most
}

/// Check (a) along line `k`, and with `dropped` that ẇ is what it tests.
fn check(k: usize, dropped: bool) {
    let at = point();
    let d = line(k, &at);
    let reference = fd::read(TEST, &TAKEN, &key(k));
    let started = Instant::now();
    let got = evaluate(&at, &WEIGHTS, &d, Ask::Cubic { dropped: false });
    eprintln!(
        "line {k}: the second line tangent in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    fd::guard(TEST, &reference, &[got.energy, got.phi], GUARD);
    let most = misses(k, &got, &reference, "");
    assert!(
        most <= 1.0,
        "line {k}: an output's second tangent is {most:.2} bars off the difference"
    );
    if dropped {
        let without = evaluate(&at, &WEIGHTS, &d, Ask::Cubic { dropped: true });
        let most = misses(k, &without, &reference, ", ẇ dropped");
        assert!(
            most > 10.0,
            "line {k}: with ẇ dropped the worst output misses by {most:.2} bars, not past ten"
        );
    }
}

/// The CI line (0, 0, {ċ_r}, ẇ), the push gate's representative of the
/// slow whole line.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_ci_lines_weight_slot_matches_the_differences() {
    check(1, false);
}

/// Slow: the line (ḣ, Ḃ, {ċ_r}, ẇ) moves every builder, and with ẇ
/// dropped it misses.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_whole_lines_weight_slot_matches_the_differences() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(0, true);
}

/// Check (a)'s five-point differences of the raw first tangent along each
/// line, E\[W\] and Φ^SA at the point their guard (`docs/testing.md`,
/// "Finite-difference references are generated, not recomputed").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let at = point();
    let mut cases = BTreeMap::new();
    for k in 0..2 {
        let d = line(k, &at);
        let tangent = |s: f64| evaluate(&at.moved(&d, s), &weights_at(s), &d, Ask::Tangent);
        let started = Instant::now();
        let base = tangent(0.0);
        eprintln!(
            "line {k}: one first tangent in {:.2} s",
            started.elapsed().as_secs_f64()
        );
        let five = |h: f64| -> Vec<f64> {
            let f: Vec<Vec<f64>> = [-2.0, -1.0, 1.0, 2.0]
                .iter()
                .map(|t| tangent(t * h).outputs.concat())
                .collect();
            (0..f[0].len())
                .map(|i| (f[0][i] - 8.0 * f[1][i] + 8.0 * f[2][i] - f[3][i]) / (12.0 * h))
                .collect()
        };
        let (one, half, twice) = (five(TAKEN.h), five(TAKEN.h / 2.0), five(2.0 * TAKEN.h));
        eprintln!(
            "line {k} (a): the difference's largest {:.3e}, moved at h / 2 by {:.1e}, at 2h by \
             {:.1e}",
            max_abs(&one),
            max_abs_diff(&one, &half),
            max_abs_diff(&one, &twice)
        );
        cases.insert(
            key(k),
            fd::Case {
                value: vec![base.energy, base.phi],
                difference: vec![one],
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
