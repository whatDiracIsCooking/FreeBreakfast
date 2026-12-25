//! `fb_mcscf::nevpt2::cubic_product`'s `pc_cubic_product` on GPU 0 (tier
//! 4), PC's second line tangent of E_corr + Φ's adjoint at fixed
//! multipliers z on the sphere (`docs/nevpt2_cubic.md`, "The second line
//! tangent"), at `nevpt2_sc_cubic_product_device.rs`'s seeded point off
//! stationarity with its core and virtual orbital energies two hartree
//! further from the active ones (`SPREAD`), its fixed multipliers and its
//! two lines, (ḣ, Ḃ, ċ) and (0, 0, ċ), PC at the raised floor 1e-3
//! (`FLOOR`), which drops a real mode of Srs and of Sij and two of Sir,
//! so the kept span's rotation is in the derivative. At the default
//! 1e-10 the point keeps Srs's and Sij's thin modes (2e-4 and 5e-4 of
//! their largest) and an intruder of Sij's meets line 0 within the third
//! difference's reach, where no difference converges; at the SC case's
//! own orbital energies PC refuses an intruder of Sir's at the point.
//!
//! - **Check (a), against the difference of the Hessian's product**: each
//!   of ḧ̄, Λ̈, Ÿ, Ẍ and Ä whole against the committed five-point central
//!   difference at h = `TAKEN.h` of `pc_hessian_product`'s along the line
//!   at the inputs moved along it, taken on the sphere as the SC case
//!   takes it, within 1e-7 of that output's largest element plus ε / kept
//!   of it, kept the least kept metric eigenvalue over its largest of any
//!   class (`docs/nevpt2_cubic.md`, "The bars"). Every class's dropped
//!   count is the generator's at every rung, asserted there.
//! - **Check (c), against the third difference of the energy**:
//!   ⟨d, g″(d)⟩ = ⟨ḣ, ḧ̄⟩ + ⟨Ḃ, Λ̈⟩ + ⟨ċ, Ÿ⟩ against the committed nine-point
//!   third central difference D of E_corr + Φ at (h + s ḣ, B + s Ḃ, ĉ(s))
//!   at `H3`, within its own bar: twice |D(h₃) − D(2h₃)|, both from one
//!   run, plus D(h₃)'s rounding bound `7.55 σ_E / h₃³`, σ_E = 4 ε |E|.
//! - **The lifts** are `pc_hessian_product`'s along the line at the point:
//!   each class's null count the same and its lift within 1e-12, absolute,
//!   L's largest eigenvalue being relative to S's (here Sr's and Si's null
//!   modes', lifted at round-off, about 1e-15).
//!
//! The guard is E_corr and Φ at the point, within 1e-10. The whole line is
//! slow, the CI line its representative on the push gate.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::collections::BTreeMap;
use std::time::Instant;

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{GpuResources, part, syevd_lwork};
use fb_mcscf::nevpt2::cubic_product::{
    pc_cubic_product, pc_cubic_product_pool, pc_cubic_product_scratch,
};
use fb_mcscf::nevpt2::hessian_product::{
    pc_hessian_product, pc_hessian_product_pool, pc_hessian_product_scratch, product_len,
};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::pc::ClassEnergies;
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::nevpt2::pc_lift::Lift;
use fb_mcscf::nevpt2::sc::Class;

use crate::common::fd;
use crate::nevpt2_sc_cubic_product_device::{
    BAR, BATCH, GUARD, H3, NAMES, Point, ROUNDING, TAKEN, ULPS, dot, functional, key, ledger, line,
    multipliers, point, set,
};
use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::testing::{download, upload};

const TEST: &str = "nevpt2_pc_cubic_product_device";
/// The floor: raised, it drops real modes of Srs, Sij and Sir.
const FLOOR: f64 = 1e-3;
/// Each lift against the Hessian's, absolute: both relative to S's largest
/// eigenvalue.
const LIFTS: f64 = 1e-12;
/// The core's and the virtuals' orbital energies past the SC case's, away
/// from the active ones, hartree.
const SPREAD: f64 = 2.0;

/// The SC case's point with its core and virtual orbital energies
/// [`SPREAD`] further from the active ones: at the SC case's own, Sir's
/// λ + Δ is 6e-3 and PC refuses its intruder.
pub(crate) fn pc_point() -> Point {
    let mut p = point();
    let c = functional().counts;
    let m = functional().n_mo();
    for k in 0..m {
        if k < c.core {
            p.h[k * m + k] -= SPREAD;
        } else if k >= c.core + c.act {
            p.h[k * m + k] += SPREAD;
        }
    }
    p
}

/// syevd's work at every order up to the largest PC basis.
pub(crate) fn lwork(gpu: &GpuResources, c: &Counts) -> usize {
    let d = c.act.pow(3).max(2 * c.act.pow(2));
    syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap()
}

/// One evaluation: the product's five outputs, PC's class energies, Φ and
/// the line's lifts.
struct Eval {
    outputs: [Vec<f64>; 5],
    energies: ClassEnergies,
    phi: f64,
    lifts: [Lift; 8],
}

impl Eval {
    fn e_corr(&self) -> f64 {
        self.energies.total
    }

    /// Each class's dropped count.
    fn dropped(&self) -> Vec<usize> {
        self.energies.classes.iter().map(|c| c.dropped).collect()
    }

    /// The least kept metric eigenvalue over its largest, of any class
    /// with a solve.
    fn kept(&self) -> f64 {
        Class::ALL
            .iter()
            .zip(&self.energies.classes)
            .filter(|(c, e)| **c != Class::Sijrs && e.kept > 0.0)
            .fold(1.0_f64, |l, (_, e)| l.min(e.kept))
    }
}

/// `pc_cubic_product` along `d` at `at`, or with `hessian`
/// `pc_hessian_product`'s, `at`'s root of unit norm.
fn evaluate(at: &Point, d: &Point, hessian: bool) -> Eval {
    let heap = ledger();
    let budget = heap.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let set: StringSet = set();
    let mut layout = Layout::new();
    let span = layout.span(DeviceStringSet::staging_len(&set));
    let spans = SigmaSpans::new(&mut layout, &set, &set).unwrap();
    let f = functional();
    let lwork = lwork(&gpu, &f.counts);
    let (device, pinned, work) = match hessian {
        true => pc_hessian_product_scratch(&f, &spans, 1, (BATCH, lwork)).unwrap(),
        false => pc_cubic_product_scratch(&f, &spans, (BATCH, lwork)).unwrap(),
    };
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
    let mut sigma = spans.carve(&lease, 0);

    let (m, q) = (f.n_mo(), f.counts.aux);
    let (m2, bq, n_det) = (m * m, m * m * q, at.c.len());
    let up = |x: &[f64]| upload(&budget, 0, stream, x).unwrap();
    let (h, b, c, z) = (up(&at.h), up(&at.b), up(&at.c), up(&multipliers()));
    let (hd, bd, cd) = (up(&d.h), up(&d.b), up(&d.c));
    let len = product_len(&f, n_det);
    let mut product = budget.device::<f64>(0, len);
    let mut scratch = budget.device::<f64>(0, device);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let mut info = budget.device::<i32>(0, 1);
    let mut work = vec![0.0; work];
    let slabs: Vec<usize> = match hessian {
        true => pc_hessian_product_pool(&f.counts, 1).collect(),
        false => pc_cubic_product_pool(&f.counts).collect(),
    };
    let pool = HeldPool::new(slabs.into_iter().map(|len| budget.heap(len)).collect());
    let integrals = (part(&h, 0, m2), part(&b, 0, bq));
    let (vector, z) = (part(&c, 0, n_det), part(&z, 0, m2));
    let line = (part(&hd, 0, m2), part(&bd, 0, bq), part(&cd, 0, n_det));
    let (energies, phi, lifts) = match hessian {
        true => {
            let got = pc_hessian_product(
                &gpu,
                &f,
                integrals,
                (&mut sigma, (&strings, &strings)),
                vector,
                z,
                (BATCH, FLOOR, lwork),
                line,
                &mut product,
                (&mut host, &mut host_info, &mut work, &pool),
                &mut scratch,
                &mut info,
            )
            .unwrap();
            (got.energies, got.phi, got.lifts[0])
        }
        false => {
            let got = pc_cubic_product(
                &gpu,
                &f,
                integrals,
                (&mut sigma, (&strings, &strings)),
                vector,
                z,
                (BATCH, FLOOR),
                line,
                &mut product,
                (&mut host, &mut host_info, &mut work, &pool),
                &mut scratch,
                &mut info,
            )
            .unwrap();
            (got.energies, got.phi, got.lifts)
        }
    };
    assert_eq!(
        pool.free(),
        slabs_len(hessian),
        "every slab is back in the pool"
    );
    let all = download(&budget, 0, stream, &part(&product, 0, len)).unwrap();
    let mut at = 0;
    let outputs = [m2, bq, n_det, m2, m2].map(|l| {
        at += l;
        all[at - l..at].to_vec()
    });
    Eval {
        outputs,
        energies,
        phi,
        lifts,
    }
}

/// The slabs of the pool `evaluate` hands either product.
fn slabs_len(hessian: bool) -> usize {
    let counts = functional().counts;
    match hessian {
        true => pc_hessian_product_pool(&counts, 1).count(),
        false => pc_cubic_product_pool(&counts).count(),
    }
}

/// Checks (a) and (c) along line `k`, and the lifts.
fn check(k: usize) {
    let at = pc_point();
    let d = line(k, &at);
    let reference = fd::read(TEST, &TAKEN, &key(k));
    let started = Instant::now();
    let got = evaluate(&at, &d, false);
    eprintln!(
        "line {k}: the second line tangent in {:.2} s; dropped {:?}, kept {:.2e}",
        started.elapsed().as_secs_f64(),
        got.dropped(),
        got.kept()
    );
    fd::guard(TEST, &reference, &[got.e_corr(), got.phi], GUARD);
    let kept = got.kept();
    let mut from = 0;
    for (name, output) in NAMES.iter().zip(&got.outputs) {
        let diff = &reference.difference[0][from..from + output.len()];
        from += output.len();
        let (off, big) = (max_abs_diff(output, diff), max_abs(diff));
        let bar = (BAR + f64::EPSILON / kept) * big;
        eprintln!("line {k} (a) {name}: off {off:.1e} of its largest element {big:.1e}");
        assert!(
            off <= bar,
            "line {k}: {name}'s second tangent is {off:e} off the difference, past {bar:e}"
        );
    }
    let sum = dot(&d.h, &got.outputs[0]) + dot(&d.b, &got.outputs[1]) + dot(&d.c, &got.outputs[2]);
    let [diff, twice] = [0, 1].map(|j| reference.difference[1][j]);
    let sigma = ULPS * f64::EPSILON * (got.e_corr() + got.phi).abs();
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
    let hessian = evaluate(&at, &d, true);
    for (c, (a, b)) in got.lifts.iter().zip(&hessian.lifts).enumerate() {
        eprintln!("line {k}: {:?}'s lift {a:?}", Class::ALL[c]);
        assert!(
            a.null == b.null && (a.lift - b.lift).abs() <= LIFTS,
            "line {k}: {:?}'s lift {a:?} is not the Hessian's {b:?}",
            Class::ALL[c]
        );
    }
}

/// The CI line (0, 0, ċ), the push gate's representative of the slow
/// whole line.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ci_lines_second_tangent_matches_the_differences() {
    check(1);
}

/// Slow: the line (ḣ, Ḃ, ċ) moves every builder, past the CI line's
/// representative's time; `nevpt2_sc_cubic_product_device`'s case is its
/// neighbour in the nightly.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_whole_lines_second_tangent_matches_the_differences() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(0);
}

/// Check (a)'s five-point differences of `pc_hessian_product` along each
/// line and check (c)'s nine-point third differences of E_corr + Φ, E_corr
/// and Φ at the point their guard (`docs/testing.md`, "Finite-difference
/// references are generated, not recomputed"); every class's dropped count
/// at every rung the point's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let at = pc_point();
    let mut cases = BTreeMap::new();
    for k in 0..2 {
        let d = line(k, &at);
        let started = Instant::now();
        let base = evaluate(&at, &d, true);
        let dropped = base.dropped();
        eprintln!(
            "line {k}: one product in {:.2} s; dropped {dropped:?}, kept {:.2e} ({:?}), lifts {:?}",
            started.elapsed().as_secs_f64(),
            base.kept(),
            base.energies
                .classes
                .iter()
                .map(|c| c.kept)
                .collect::<Vec<_>>(),
            base.lifts
        );
        let same = |got: &Eval, s: f64| {
            assert_eq!(
                got.dropped(),
                dropped,
                "line {k}: the cut moved at s = {s:e}"
            );
        };
        // The product at the inputs moved by s, on the sphere.
        let product = |s: f64| -> Vec<f64> {
            let (p, norm) = at.moved(&d, s).normalized();
            let mut along = d.clone();
            along.c.iter_mut().for_each(|x| *x /= norm);
            let got = evaluate(&p, &along, true);
            same(&got, s);
            let mut out = got.outputs;
            out[2].iter_mut().for_each(|x| *x /= norm);
            out.concat()
        };
        let energy = |s: f64| -> f64 {
            let (p, _) = at.moved(&d, s).normalized();
            let got = evaluate(&p, &d, true);
            same(&got, s);
            got.e_corr() + got.phi
        };
        let five = |h: f64| -> Vec<f64> {
            let f: Vec<Vec<f64>> = [-2.0, -1.0, 1.0, 2.0]
                .iter()
                .map(|t| product(t * h))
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
        let nine = |h: f64| -> f64 {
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
                value: vec![base.e_corr(), base.phi],
                difference: vec![one, vec![d1, d2]],
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
