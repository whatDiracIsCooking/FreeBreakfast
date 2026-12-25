//! `fb_mcscf::nevpt2::cubic_product`'s `qd_sc_cubic_product` on GPU 0
//! (tier 4). It checks the second line tangent of E\[W\] + Φ^SA's adjoint
//! at fixed multipliers z along straight lines of the raw inputs
//! (`docs/nevpt2_cubic.md`, "The second line tangent", eq. nabc). The
//! point is `nevpt2_sc_cubic_product_device`'s seeded h, B and z with two
//! orthonormal seeded singlet roots (the first that file's root) at the
//! weights (0.6, 0.4) and a seeded symmetric W with tr W ≠ 0, so Sijrs's
//! share at tr W is held. Two seeded lines are taken (`TAKEN`'s):
//! (ḣ, Ḃ, {ċ_r}) and (0, 0, {ċ_r}). ḣ and Ḃ are symmetric and of unit
//! norm, and each ċ_r is a unit singlet plus 0.3 of the other root, raw.
//!
//! - **Check (a), against the difference of the first tangent**: each of
//!   ḧ̄, Λ̈, Ÿ, Ẍ and Ä whole, against the committed five-point central
//!   difference at h = `TAKEN.h` of the raw first tangent along the line
//!   at the inputs moved along it. Each must be within 1e-7 of that
//!   output's largest element (`docs/nevpt2_cubic.md`, "The bars"). The
//!   first tangent is E\[W\]'s by `qd_adjoint_tangent`, plus Φ^SA's by the
//!   odd five-point stencil over `zc::adjoint`, which is exact because
//!   Φ^SA's adjoint is cubic along the line. Ẋ and Ȧ are `source_tangent`'s
//!   at the sums.
//! - **Check (c), against the third difference of the energy**:
//!   ⟨d, g″(d)⟩ = ⟨ḣ, ḧ̄⟩ + ⟨Ḃ, Λ̈⟩ + ⟨Ċ, Ÿ⟩, against the committed nine-point
//!   third central difference D of E\[W\] + Φ^SA along the straight line at
//!   `H3`. Its bar is twice |D(h₃) − D(2h₃)| plus D(h₃)'s rounding bound
//!   `7.55 σ_E / h₃³`, σ_E = 4 ε |E|.
//!
//! The guard is E\[W\] and Φ^SA at the point, within 1e-10. Along neither
//! line is a perturber empty. Both lines are slow: the push gate's is
//! `nevpt2_qd_sc_cubic_weight_device`'s CI line, the weights moving too.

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

use crate::common;
use crate::common::fd;
use crate::nevpt2_sc_cubic_product_device::{
    BAR, BATCH, GUARD, H3, NAMES, Point, ROUNDING, ULPS, dot, functional, ledger, multipliers,
    point as one_root, set,
};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::testing::{download, upload};

const TEST: &str = "nevpt2_qd_sc_cubic_product_device";
/// Check (a)'s step, the seed of W and the lines' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: 9.765_625e-4,
    seed: 5233,
    directions: [52_331, 52_332],
};
/// The roots' weights.
pub(crate) const WEIGHTS: [f64; 2] = [0.6, 0.4];
/// The odd stencil's step for Φ^SA's first tangent, exact at any step.
pub(crate) const PHI_STEP: f64 = 0.125;

/// A unit singlet from `seed`, orthogonal to each of `against`.
fn singlet(seed: u64, against: &[&[f64]]) -> Vec<f64> {
    let set = set();
    let n_det = set.count() * set.count();
    let mut u = common::singlet(&set, &set, &fd::direction(seed, n_det));
    for c in against {
        let along = dot(&u, c);
        u.iter_mut().zip(*c).for_each(|(u, c)| *u -= along * c);
    }
    let norm = dot(&u, &u).sqrt();
    u.into_iter().map(|x| x / norm).collect()
}

/// The seeded point: one-root's h and B, its root and a second orthogonal
/// to it.
pub(crate) fn point() -> Point {
    let mut p = one_root();
    let second = singlet(TAKEN.seed * 100 + 7, &[&p.c]);
    p.c.extend(second);
    p
}

/// W: seeded, symmetric, of order one.
pub(crate) fn w() -> Vec<f64> {
    let r = fd::direction(TAKEN.seed + 40, 4);
    let off = 0.5 * r[1];
    vec![0.8 + 0.3 * r[0], off, off, 0.5 + 0.3 * r[3]]
}

/// Line `k` of `TAKEN`'s: (ḣ, Ḃ, {ċ_r}), or (0, 0, {ċ_r}).
pub(crate) fn line(k: usize, at: &Point) -> Point {
    let base = crate::nevpt2_sc_cubic_product_device::line(0, &one_root());
    let n_det = at.c.len() / 2;
    let seed = TAKEN.directions[k];
    let (c0, c1) = (&at.c[..n_det], &at.c[n_det..]);
    let mut c = singlet(seed * 100 + 2, &[]);
    c.iter_mut().zip(c1).for_each(|(u, x)| *u += 0.3 * x);
    let mut second = singlet(seed * 100 + 3, &[]);
    second.iter_mut().zip(c0).for_each(|(u, x)| *u += 0.3 * x);
    c.extend(second);
    let (h, b) = match k {
        0 => (base.h, base.b),
        _ => (vec![0.0; base.h.len()], vec![0.0; base.b.len()]),
    };
    Point { h, b, c }
}

/// What one evaluation asks for.
#[derive(Clone, Copy, PartialEq)]
enum Ask {
    /// The second line tangent.
    Cubic,
    /// The raw first tangent along the line.
    Tangent,
}

/// One evaluation: the five outputs, E\[W\] and Φ^SA, and whether a
/// perturber was empty.
struct Eval {
    outputs: [Vec<f64>; 5],
    energy: f64,
    phi: f64,
    empty: bool,
}

/// `ask` at `at` along `d`.
#[allow(
    clippy::too_many_lines,
    reason = "the harness, then one of two products"
)]
fn evaluate(at: &Point, d: &Point, ask: Ask) -> Eval {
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
    let n = WEIGHTS.len();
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
    let w = w();
    let integrals = (part(&h, 0, m2), part(&b, 0, bq));
    let (vectors, zp) = (part(&c, 0, ny), part(&z, 0, m2));
    let line = (part(&hd, 0, m2), part(&bd, 0, bq), part(&cd, 0, ny), None);
    let len = product_len(&f, ny);
    let mut product = budget.device::<f64>(0, len);
    let (outputs, energy, phi, empty) = match ask {
        Ask::Cubic => {
            let (device, pinned, work) = cubic_lens;
            let mut scratch = budget.device::<f64>(0, device);
            let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
            let mut work = vec![0.0; work];
            let got = qd_sc_cubic_product(
                &gpu,
                &f,
                integrals,
                (&mut sigma, strings),
                (&WEIGHTS, vectors),
                (&w, zp),
                BATCH,
                line,
                &mut product,
                (&mut host, &mut work),
                &mut scratch,
            )
            .unwrap();
            let energy: f64 = (got.adjoint.walked.iter().zip(&w))
                .map(|(e, w)| w * e.total)
                .sum();
            let empty = (got.report.kets.iter()).any(|r| r.populated.iter().any(|p| !p.is_empty()))
                || got.empty.kets.iter().any(|k| !k.is_empty())
                || !got.empty.couplings.is_empty();
            let all = download(&budget, 0, stream, &part(&product, 0, len)).unwrap();
            (all, energy, got.phi, empty)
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
            let (base, _, _) = qd_adjoint_tangent(
                &gpu,
                &f,
                &WEIGHTS,
                integrals,
                strings,
                &vectors,
                (line.0, line.1, line.2, None),
                (
                    |qd, bars, lambda, transition, host, scratch| {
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
            // Φ^SA's adjoint onto E[W]'s and its tangent onto theirs.
            let mut w_act = budget.device::<f64>(0, a * a);
            let mut sink = budget.device::<f64>(0, m2);
            let phi = zc::adjoint(
                &gpu,
                &f,
                integrals,
                (&mut sigma, strings),
                (&WEIGHTS, vectors),
                zp,
                (a0, a1, a2, &mut w_act),
                (&mut host, &mut work),
                &mut scratch,
            )
            .unwrap();
            // FIRST_5's weights over 12, paired and folded into the multipliers: kept.
            for (k, weight) in [(1.0, 2.0 / 3.0), (2.0, -1.0 / 12.0)] {
                for sign in [1.0, -1.0] {
                    let s = sign * k * PHI_STEP;
                    let moved = at.moved(d, s);
                    let (bs, cs) = (up(&moved.b), up(&moved.c));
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
                        (&WEIGHTS, part(&cs, 0, ny)),
                        part(&zs, 0, m2),
                        (&mut sink, &mut lt, &mut yt, &mut w_act),
                        (&mut host, &mut work),
                        &mut scratch,
                    )
                    .unwrap();
                }
            }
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
            (all, energy, phi, false)
        }
    };
    let mut from = 0;
    let outputs = [m2, bq, ny, m2, m2].map(|l| {
        from += l;
        outputs[from - l..from].to_vec()
    });
    Eval {
        outputs,
        energy,
        phi,
        empty,
    }
}

fn key(k: usize) -> String {
    format!("line{k}")
}

/// Checks (a) and (c) along line `k`.
fn check(k: usize) {
    let at = point();
    let d = line(k, &at);
    let reference = fd::read(TEST, &TAKEN, &key(k));
    let started = Instant::now();
    let got = evaluate(&at, &d, Ask::Cubic);
    eprintln!(
        "line {k}: the second line tangent in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    fd::guard(TEST, &reference, &[got.energy, got.phi], GUARD);
    assert!(!got.empty, "line {k}: a perturber is empty");
    let mut from = 0;
    for (name, output) in NAMES.iter().zip(&got.outputs) {
        let diff = &reference.difference[0][from..from + output.len()];
        from += output.len();
        let (off, big) = (max_abs_diff(output, diff), max_abs(diff));
        eprintln!("line {k} (a) {name}: off {off:.1e} of its largest element {big:.1e}");
        assert!(
            off <= BAR * big,
            "line {k}: {name}'s second tangent is {off:e} off the difference, past {BAR:e} \
             of {big:e}"
        );
    }
    let sum = dot(&d.h, &got.outputs[0]) + dot(&d.b, &got.outputs[1]) + dot(&d.c, &got.outputs[2]);
    let [diff, twice] = [0, 1].map(|j| reference.difference[1][j]);
    let sigma = ULPS * f64::EPSILON * (got.energy + got.phi).abs();
    let bar = 2.0 * (diff - twice).abs() + ROUNDING * sigma / H3.powi(3);
    let off = (sum - diff).abs();
    eprintln!(
        "line {k} (c): ⟨d, g″(d)⟩ {sum:.12e}, third difference {diff:.12e} at h₃ {H3:e} \
         ({twice:.12e} at 2h₃), off {off:.1e} against the bar {bar:.1e}"
    );
    assert!(
        off <= bar,
        "line {k}: ⟨d, g″(d)⟩ is {off:e} off the third difference, past its bar {bar:e}"
    );
}

/// The CI line (0, 0, {ċ_r}), beside the slow whole line.
///
/// Slow (`docs/testing.md`, "Slow cases"): three products of the CI line;
/// `the_qd_ci_lines_weight_slot_matches_the_differences` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_ci_lines_second_tangent_matches_the_differences() {
    if fb_core::testing::fast_tests() {
        return;
    }
    check(1);
}

/// Slow: the line (ḣ, Ḃ, {ċ_r}) moves every builder.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_whole_lines_second_tangent_matches_the_differences() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(0);
}

/// Check (a)'s five-point differences of the raw first tangent along each
/// line and check (c)'s nine-point third differences of E\[W\] + Φ^SA,
/// E\[W\] and Φ^SA at the point their guard (`docs/testing.md`,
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
        let tangent = |s: f64| evaluate(&at.moved(&d, s), &d, Ask::Tangent);
        let started = Instant::now();
        let base = tangent(0.0);
        eprintln!(
            "line {k}: one first tangent in {:.2} s",
            started.elapsed().as_secs_f64()
        );
        let five = |h: f64| -> Vec<f64> {
            FIRST_5.accumulate(h, |k| tangent(f64::from(k) * h).outputs.concat())
        };
        let (one, half, twice) = (five(TAKEN.h), five(TAKEN.h / 2.0), five(2.0 * TAKEN.h));
        eprintln!(
            "line {k} (a): the difference's largest {:.3e}, moved at h / 2 by {:.1e}, at 2h by \
             {:.1e}",
            max_abs(&one),
            max_abs_diff(&one, &half),
            max_abs_diff(&one, &twice)
        );
        let energy = |s: f64| {
            let got = tangent(s);
            got.energy + got.phi
        };
        let nine = |h: f64| -> f64 {
            // THIRD_9's weights in paired antisymmetric sums, descending: kept.
            let f: Vec<f64> = [4.0, 3.0, 2.0, 1.0, -1.0, -2.0, -3.0, -4.0]
                .iter()
                .map(|t| energy(t * h))
                .collect();
            (7.0 * (f[0] - f[7]) - 72.0 * (f[1] - f[6]) + 338.0 * (f[2] - f[5])
                - 488.0 * (f[3] - f[4]))
                / (240.0 * h * h * h)
        };
        let (d1, d_half, d2) = (nine(H3), nine(H3 / 2.0), nine(2.0 * H3));
        eprintln!(
            "line {k} (c): the third difference {d1:.12e}, at h₃ / 2 {d_half:.12e}, at 2 h₃ \
             {d2:.12e}"
        );
        cases.insert(
            key(k),
            fd::Case {
                value: vec![base.energy, base.phi],
                difference: vec![one, vec![d1, d2]],
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
