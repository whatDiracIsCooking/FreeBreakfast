//! `fb_mcscf::nevpt2::cubic_product`'s `sc_cubic_product` on GPU 0 (tier
//! 4), the second line tangent of E_corr + Φ's adjoint at fixed multipliers
//! z on the sphere (`docs/nevpt2_cubic.md`, "The second line tangent"), at a
//! seeded point off stationarity (`POINT_SEED`): `COUNTS`, all-electron,
//! two active electrons of each spin, h_MO symmetric with a diagonal of
//! orbital energies (`ENERGIES`) under seeded noise of 0.05, each B_L
//! symmetric over its orbital pair with elements of order 0.1, the root a
//! seeded unit singlet, and z seeded symmetric over the core–core and
//! virtual–virtual pairs, 0.05 in scale, as `nevpt2_hessian_product_device.rs`
//! seeds it. The gaps keep every perturber's denominator past half a
//! hartree and every perturber populated. Along two seeded lines (`TAKEN`'s):
//! (ḣ, Ḃ, ċ) and (0, 0, ċ), ḣ and Ḃ symmetric and of unit norm, each ċ a
//! unit singlet orthogonal to the root plus 0.3 c, so the sphere's terms in
//! α = c·ċ are taken.
//!
//! - **Check (a), against the difference of the Hessian's product**: each
//!   of ḧ̄, Λ̈, Ÿ, Ẍ and Ä whole against the committed five-point central
//!   difference at h = `TAKEN.h` of `sc_hessian_product`'s along the line
//!   at the inputs moved along it, within 1e-7 of that output's largest
//!   element (`docs/nevpt2_cubic.md`, "The bars"). F is of degree 0 in c,
//!   so the product at c + s ċ is the one at ĉ = (c + s ċ) / λ along
//!   (ḣ, Ḃ, ċ / λ), λ = |c + s ċ|, its c-gradient's tangent over λ: the
//!   generator takes it there, `sc_hessian_product` holding a unit root.
//!   The step and the bar: the difference's truncation `h⁴ P⁽⁵⁾ / 30` and
//!   its rounding `~ ε |P| / h`; the generator prints its ladder at h / 2
//!   and 2h.
//! - **Check (c), against the third difference of the energy**:
//!   ⟨d, g″(d)⟩ = ⟨ḣ, ḧ̄⟩ + ⟨Ḃ, Λ̈⟩ + ⟨ċ, Ÿ⟩ against the committed nine-point
//!   third central difference D of E_corr + Φ at (h + s ḣ, B + s Ḃ, ĉ(s))
//!   at `H3`, within its own bar (the run's rule, `docs/nevpt2_cubic.md`,
//!   "The bars"): twice |D(h₃) − D(2h₃)|, both from one run, plus D(h₃)'s
//!   rounding bound `7.55 σ_E / h₃³`, σ_E = 4 ε |E|.
//!
//! The guard is E_corr and Φ at the point, within 1e-10. Along neither
//! line is a perturber empty: every report's `populated` and every class's
//! empty list is empty. The whole line is slow, the CI line its
//! representative on the push gate.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::collections::BTreeMap;
use std::time::Instant;

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Layout, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, Stream, part};
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::cubic_product::{sc_cubic_product, sc_cubic_product_scratch};
use fb_mcscf::nevpt2::hessian_product::{
    product_len, sc_hessian_product, sc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::sc::Batch;

use crate::common;
use crate::common::fd;

const TEST: &str = "nevpt2_sc_cubic_product_device";
/// Check (a)'s step, the seed of z and the lines' seeds.
pub(crate) const TAKEN: fd::Taken = fd::Taken {
    h: 9.765_625e-4,
    seed: 5223,
    directions: [52_231, 52_232],
};
/// Check (c)'s step h₃.
pub(crate) const H3: f64 = 7.812_5e-3;
/// Check (a) against its difference, of each output's largest element.
pub(crate) const BAR: f64 = 1e-7;
/// The energy's rounding σ_E, in units of ε |E|: a few ulp.
pub(crate) const ULPS: f64 = 4.0;
/// The nine-point third difference's rounding bound, in units of σ_E / h₃³.
pub(crate) const ROUNDING: f64 = 7.55;
/// The guard, absolute.
pub(crate) const GUARD: f64 = 1e-10;
/// The seed of the point.
const POINT_SEED: u64 = 52_230;
/// The orbital spaces and the aux functions.
pub(crate) const COUNTS: Counts = Counts {
    aux: 12,
    core: 2,
    act: 4,
    virt: 5,
};
/// The active electrons of each spin.
const ELECTRONS: usize = 2;
/// h's diagonal: the core's, the active orbitals' and the virtuals'.
const ENERGIES: [f64; 11] = [-2.0, -1.6, -0.4, -0.15, 0.15, 0.4, 0.8, 1.1, 1.5, 2.0, 2.6];
pub(crate) const BATCH: Batch = Batch::Budget;
/// The outputs, in the product's order.
pub(crate) const NAMES: [&str; 5] = ["h̄", "Λ", "y", "X", "A"];

pub(crate) fn functional() -> Functional {
    Functional {
        counts: COUNTS,
        frozen: 0,
        electrons: 2 * ELECTRONS,
        tile_bytes: TILE_BYTES,
    }
}

pub(crate) fn set() -> StringSet {
    StringSet::new(COUNTS.act, ELECTRONS).unwrap()
}

/// `x` symmetrized over its leading pair of `m` orbitals, `rest` elements
/// a pair.
fn symmetric(x: &[f64], m: usize, rest: usize) -> Vec<f64> {
    (0..x.len())
        .map(|k| {
            let (p, r, l) = (k / (m * rest), (k / rest) % m, k % rest);
            0.5 * (x[k] + x[(r * m + p) * rest + l])
        })
        .collect()
}

fn unit(x: Vec<f64>) -> Vec<f64> {
    let norm = x.iter().map(|a| a * a).sum::<f64>().sqrt();
    x.into_iter().map(|a| a / norm).collect()
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A point or a line of (h, B, c), h `n_mo²`, B `[p][q][Q]`.
#[derive(Clone)]
pub(crate) struct Point {
    pub(crate) h: Vec<f64>,
    pub(crate) b: Vec<f64>,
    pub(crate) c: Vec<f64>,
}

impl Point {
    /// `self + t along`.
    pub(crate) fn moved(&self, along: &Point, t: f64) -> Point {
        let at = |x: &[f64], d: &[f64]| x.iter().zip(d).map(|(a, b)| a + t * b).collect();
        Point {
            h: at(&self.h, &along.h),
            b: at(&self.b, &along.b),
            c: at(&self.c, &along.c),
        }
    }

    /// The point with its root on the sphere, and λ = |c|.
    pub(crate) fn normalized(&self) -> (Point, f64) {
        let norm = dot(&self.c, &self.c).sqrt();
        let mut p = self.clone();
        p.c.iter_mut().for_each(|x| *x /= norm);
        (p, norm)
    }
}

/// A unit singlet from `seed`, orthogonal to `c` where it is given.
fn singlet(seed: u64, c: Option<&[f64]>) -> Vec<f64> {
    let set = set();
    let n_det = set.count() * set.count();
    let mut u = common::singlet(&set, &set, &fd::direction(seed, n_det));
    if let Some(c) = c {
        let along = dot(&u, c);
        u.iter_mut().zip(c).for_each(|(u, c)| *u -= along * c);
    }
    unit(u)
}

/// The seeded point.
pub(crate) fn point() -> Point {
    let (m, q) = (functional().n_mo(), COUNTS.aux);
    let noise = symmetric(&fd::direction(POINT_SEED, m * m), m, 1);
    let scale = (m * m) as f64;
    let h = (0..m * m)
        .map(|k| {
            let diagonal = if k / m == k % m { ENERGIES[k / m] } else { 0.0 };
            diagonal + 0.05 * scale.sqrt() * noise[k]
        })
        .collect();
    let b = symmetric(&fd::direction(POINT_SEED + 1, m * m * q), m, q);
    let scale = ((m * m * q) as f64).sqrt();
    Point {
        h,
        b: b.into_iter().map(|x| 0.1 * scale * x).collect(),
        c: singlet(POINT_SEED + 2, None),
    }
}

/// Line `k` of `TAKEN`'s: (ḣ, Ḃ, ċ), or (0, 0, ċ).
pub(crate) fn line(k: usize, at: &Point) -> Point {
    let (m, q) = (functional().n_mo(), COUNTS.aux);
    let seed = TAKEN.directions[k];
    let mut c = singlet(seed * 100 + 2, Some(&at.c));
    c.iter_mut().zip(&at.c).for_each(|(u, c)| *u += 0.3 * c);
    let (h, b) = match k {
        0 => (
            unit(symmetric(&fd::direction(seed * 100, m * m), m, 1)),
            unit(symmetric(&fd::direction(seed * 100 + 1, m * m * q), m, q)),
        ),
        _ => (vec![0.0; m * m], vec![0.0; m * m * q]),
    };
    Point { h, b, c }
}

/// The fixed multipliers z: symmetric, over the core–core and the
/// virtual–virtual pairs off the diagonal, 0.05 in scale.
pub(crate) fn multipliers() -> Vec<f64> {
    let m = functional().n_mo();
    let (nc, v0) = (COUNTS.core, COUNTS.core + COUNTS.act);
    let r = fd::direction(TAKEN.seed + 30, m * m);
    let mut z = vec![0.0; m * m];
    for p in 0..m {
        for qq in 0..p {
            if (p < nc && qq < nc) || (p >= v0 && qq >= v0) {
                let v = 0.05 * m as f64 * r[p * m + qq];
                z[p * m + qq] = v;
                z[qq * m + p] = v;
            }
        }
    }
    z
}

pub(crate) fn ledger() -> Ledger {
    fb_ci::check_library().unwrap();
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// `values` on GPU 0, synced; one element at least.
pub(crate) fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

pub(crate) fn download(budget: &Budget<'_>, stream: &Stream, buf: &Part<'_, f64>) -> Vec<f64> {
    let len = buf.len();
    let host = budget.pinned::<f64>(0, len.max(1));
    let host = stream.download(host, buf).unwrap().sync().unwrap();
    host[..len].to_vec()
}

/// One evaluation: the product's five outputs, E_corr and Φ, and whether
/// a perturber was empty along the line.
struct Eval {
    outputs: [Vec<f64>; 5],
    e_corr: f64,
    phi: f64,
    empty: bool,
}

/// `sc_cubic_product` along `d` at `at`, or with `hessian`
/// `sc_hessian_product`'s, `at`'s root of unit norm.
fn evaluate(at: &Point, d: &Point, hessian: bool) -> Eval {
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
    let (device, pinned, work) = match hessian {
        true => sc_hessian_product_scratch(&f, &spans, 1, BATCH).unwrap(),
        false => sc_cubic_product_scratch(&f, &spans, BATCH).unwrap(),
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

    let (m, q) = (f.n_mo(), COUNTS.aux);
    let (m2, bq, n_det) = (m * m, m * m * q, at.c.len());
    let up = |x: &[f64]| upload(&budget, stream, x);
    let (h, b, c, z) = (up(&at.h), up(&at.b), up(&at.c), up(&multipliers()));
    let (hd, bd, cd) = (up(&d.h), up(&d.b), up(&d.c));
    let len = product_len(&f, n_det);
    let mut product = budget.device::<f64>(0, len);
    let mut scratch = budget.device::<f64>(0, device);
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut work = vec![0.0; work];
    let integrals = (part(&h, 0, m2), part(&b, 0, bq));
    let (vector, z) = (part(&c, 0, n_det), part(&z, 0, m2));
    let line = (part(&hd, 0, m2), part(&bd, 0, bq), part(&cd, 0, n_det));
    let (e_corr, phi, empty) = match hessian {
        true => {
            let got = sc_hessian_product(
                &gpu,
                &f,
                integrals,
                (&mut sigma, (&strings, &strings)),
                vector,
                z,
                BATCH,
                line,
                (part(&hd, 0, 0), part(&bd, 0, 0), part(&cd, 0, 0)),
                (&mut product, false),
                (&mut host, &mut work),
                &mut scratch,
            )
            .unwrap();
            let empty = got
                .reports
                .iter()
                .any(|r| r.populated.iter().any(|p| !p.is_empty()));
            (got.energies.total, got.phi, empty)
        }
        false => {
            let got = sc_cubic_product(
                &gpu,
                &f,
                integrals,
                (&mut sigma, (&strings, &strings)),
                vector,
                z,
                BATCH,
                line,
                &mut product,
                (&mut host, &mut work),
                &mut scratch,
            )
            .unwrap();
            let empty = got.report.populated.iter().any(|p| !p.is_empty())
                || got.empty.iter().any(|e| !e.is_empty());
            (got.energies.total, got.phi, empty)
        }
    };
    let all = download(&budget, stream, &part(&product, 0, len));
    let mut at = 0;
    let outputs = [m2, bq, n_det, m2, m2].map(|l| {
        at += l;
        all[at - l..at].to_vec()
    });
    Eval {
        outputs,
        e_corr,
        phi,
        empty,
    }
}

pub(crate) fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

pub(crate) fn worst(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

pub(crate) fn key(k: usize) -> String {
    format!("line{k}")
}

/// Checks (a) and (c) along line `k`.
fn check(k: usize) {
    let at = point();
    let d = line(k, &at);
    let reference = fd::read(TEST, &TAKEN, &key(k));
    let started = Instant::now();
    let got = evaluate(&at, &d, false);
    eprintln!(
        "line {k}: the second line tangent in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    fd::guard(TEST, &reference, &[got.e_corr, got.phi], GUARD);
    assert!(!got.empty, "line {k}: a perturber is empty");
    let mut from = 0;
    for (name, output) in NAMES.iter().zip(&got.outputs) {
        let diff = &reference.difference[0][from..from + output.len()];
        from += output.len();
        let (off, big) = (worst(output, diff), largest(diff));
        eprintln!("line {k} (a) {name}: off {off:.1e} of its largest element {big:.1e}");
        assert!(
            off <= BAR * big,
            "line {k}: {name}'s second tangent is {off:e} off the difference, past {BAR:e} \
             of {big:e}"
        );
    }
    let sum = dot(&d.h, &got.outputs[0]) + dot(&d.b, &got.outputs[1]) + dot(&d.c, &got.outputs[2]);
    let [diff, twice] = [0, 1].map(|j| reference.difference[1][j]);
    let sigma = ULPS * f64::EPSILON * (got.e_corr + got.phi).abs();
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

/// The CI line (0, 0, ċ), the push gate's representative of the slow
/// whole line.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ci_lines_second_tangent_matches_the_differences() {
    check(1);
}

/// Slow: the line (ḣ, Ḃ, ċ) moves every builder, past the CI line's
/// representative's time; `nevpt2_sc_second_device`'s case is its
/// neighbour in the nightly.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_whole_lines_second_tangent_matches_the_differences() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(0);
}

/// Check (a)'s five-point differences of `sc_hessian_product` along each
/// line and check (c)'s nine-point third differences of E_corr + Φ, E_corr
/// and Φ at the point their guard (`docs/testing.md`, "Finite-difference
/// references are generated, not recomputed").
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
        // The product at the inputs moved by s, on the sphere.
        let product = |s: f64| -> Vec<f64> {
            let (p, norm) = at.moved(&d, s).normalized();
            let mut along = d.clone();
            along.c.iter_mut().for_each(|x| *x /= norm);
            let got = evaluate(&p, &along, true);
            let mut out = got.outputs;
            out[2].iter_mut().for_each(|x| *x /= norm);
            out.concat()
        };
        let energy = |s: f64| -> f64 {
            let (p, _) = at.moved(&d, s).normalized();
            let got = evaluate(&p, &d, true);
            got.e_corr + got.phi
        };
        let started = Instant::now();
        let base = evaluate(&at, &d, true);
        eprintln!(
            "line {k}: one product in {:.2} s",
            started.elapsed().as_secs_f64()
        );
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
            largest(&one),
            worst(&one, &half),
            worst(&one, &twice)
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
                value: vec![base.e_corr, base.phi],
                difference: vec![one, vec![d1, d2]],
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
