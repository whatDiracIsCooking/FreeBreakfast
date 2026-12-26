//! The NEVPT2 products' line step (`fb_mcscf::nevpt2::sc_hvp`, "Exact by
//! degree, not a difference") on GPU 0 (tier 4): each product's stencil is
//! exact, so the product taken at a shorter step is the same to rounding,
//! where a function of a degree past the stencil's would move by the sixth
//! power of the step. At the committed points `nevpt2_sc_second_device.rs`,
//! `nevpt2_pc_second_device.rs` and `nevpt2_qd_second_device.rs` hold their
//! products at, along their seeded random tangents:
//!
//! - **One root**: every class's first and second products of SC and of PC.
//!   A tangent in an input the class does not read (another class's
//!   `h1e_v`; B_aa for Sijrs) leaves the product as it is and shortens the
//!   step, which is taken from every input, to half.
//! - **QD**: the pair walk reads every input, so its products are held by
//!   their dependence on the direction instead, along v, a tangent of the
//!   orbital energies long enough to halve every walk's step: the first
//!   product and the second's ẍ part are linear, P(u) = P(u + v) − P(v),
//!   and the second's ẋ part quadratic, 2 Q(u) = Q(u + v) + Q(u − v) −
//!   2 Q(v).
//!
//! Each bar's fields and Λ agree within 1e-10 of the largest element the
//! comparison reads: the fixed-path bar (`docs/testing.md`, "Acceptance
//! criteria: one run, a bar from analysis"), over the two steps' rounding,
//! about 1e-14 of the bars' size times what the multipliers amplify, and
//! under a seventh-degree term's 36 ρ⁶, 1.4e-4 at the step ρ = 1/8.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use std::time::Instant;

use common::{fd, qd_point};
use fb_core::primitives::max_abs;
use fb_core_gpu::device::GpuResources;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::sc::{Batch, Class};

use super::nevpt2_qd_second_device::Call;
use super::{
    nevpt2_pc_hvp_device as pc, nevpt2_pc_second_device as pc_second,
    nevpt2_qd_second_device as qd, nevpt2_sc_hvp_device as sc,
    nevpt2_sc_second_device as sc_second,
};

/// The bars at two steps, relative to the largest element compared.
const BAR: f64 = 1e-10;
/// The seed of the tangents that shorten the step.
const SEED: u64 = 7181;

/// Σ x² over B's blocks the walks read, B_aa, B_ca, B_va and B_cv.
fn b_square(c: &Counts, b: &[f64]) -> f64 {
    let (n_mo, act) = (c.core + c.act + c.virt, c.core..c.core + c.act);
    let mut sum = 0.0;
    for x in 0..n_mo {
        for y in 0..n_mo {
            if act.contains(&y) || (x < act.start && y >= act.end) {
                let at = (x * n_mo + y) * c.aux;
                sum += b[at..at + c.aux].iter().map(|v| v * v).sum::<f64>();
            }
        }
    }
    sum
}

/// Σ x² over `fields`.
fn square(fields: &[&Vec<f64>]) -> f64 {
    fields.iter().flat_map(|f| f.iter()).map(|x| x * x).sum()
}

/// The smallest ‖x‖ / ‖ẋ‖ over the groups' (Σ x², Σ ẋ²) that ẋ moves.
fn ratio(groups: &[(f64, f64)]) -> f64 {
    groups
        .iter()
        .filter(|(_, d)| *d > 0.0)
        .map(|(x, d)| (x / d).sqrt())
        .fold(f64::INFINITY, f64::min)
}

/// `d` at `at` with a random tangent added in an input `class` does not
/// read, of the size that halves its line's step.
fn shortened(
    c: &Counts,
    class: Class,
    at: (&[Vec<f64>], &[f64]),
    d: (&[Vec<f64>], &[f64]),
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let of = |fields: &[Vec<f64>], k: std::ops::Range<usize>| {
        square(&fields[k].iter().collect::<Vec<_>>())
    };
    let b = (b_square(c, at.1), b_square(c, d.1));
    let (mut fields, mut blocks) = (d.0.to_vec(), d.1.to_vec());
    if class == Class::Sijrs {
        // Its line is B's alone, and it reads B_cv: B_aa set to 4 ‖Ḃ‖²
        // less the rest halves
        // ‖B‖ / ‖Ḃ‖.
        let n_mo = c.core + c.act + c.virt;
        let mut pad = fd::direction(SEED, c.act * c.act * c.aux).into_iter();
        for x in c.core..c.core + c.act {
            for y in c.core..c.core + c.act {
                for l in 0..c.aux {
                    blocks[(x * n_mo + y) * c.aux + l] = pad.next().unwrap();
                }
            }
        }
        let rest = b_square(c, &blocks) - 1.0;
        let scale = (4.0 * b.1 - rest).sqrt();
        for x in c.core..c.core + c.act {
            for y in c.core..c.core + c.act {
                for l in 0..c.aux {
                    blocks[(x * n_mo + y) * c.aux + l] *= scale;
                }
            }
        }
        return (fields, blocks);
    }
    let integrals = (of(at.0, 0..5), of(d.0, 0..5));
    let least = ratio(&[
        b,
        integrals,
        (of(at.0, 5..10), of(d.0, 5..10)),
        (of(at.0, 10..12), of(d.0, 10..12)),
    ]);
    let unread = if class == Class::Sr { 3 } else { 2 };
    let rest = integrals.1 - square(&[&d.0[unread]]);
    let scale = (4.0 * integrals.0 / (least * least) - rest).sqrt();
    fields[unread] = fd::direction(SEED, d.0[unread].len())
        .iter()
        .map(|x| scale * x)
        .collect();
    (fields, blocks)
}

/// Whether two sets of bars, field by field and Λ last, agree within
/// [`BAR`] of `scale`'s largest element of the field, and how far off they
/// are at worst.
fn agree(what: &str, a: &[&[f64]], b: &[&[f64]], scale: &[f64]) {
    let mut worst = 0.0_f64;
    for (k, ((x, y), big)) in a.iter().zip(b).zip(scale).enumerate() {
        let off = x
            .iter()
            .zip(*y)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            off <= BAR * big,
            "{what}: field {k} is {off:e} off itself at a shorter step, past {BAR:e} of {big:e}"
        );
        if *big > 0.0 {
            worst = worst.max(off / big);
        }
    }
    assert!(scale.iter().any(|x| *x > 0.0), "{what}: no bar");
    eprintln!("{what}: {worst:.1e} of its field's largest at worst");
}

/// The fields of a product and its Λ, and each one's largest element.
fn rows<'a>(fields: &'a [Vec<f64>], lambda: &'a [f64]) -> (Vec<&'a [f64]>, Vec<f64>) {
    let all: Vec<&[f64]> = fields
        .iter()
        .map(Vec::as_slice)
        .chain(std::iter::once(lambda))
        .collect();
    let largest = all.iter().map(|x| max_abs(x)).collect();
    (all, largest)
}

/// SC's first and second products of every class, at the step and at half
/// of it, the one-function classes' where the rungs move dm1's trace off
/// their count of electrons. Slow: forty products.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_sc_class_products_are_the_same_at_half_the_step() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = sc::ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let started = Instant::now();
    for (v, point, classes) in sc_second::POINTS {
        let (c, at) = sc::load(&sc::VARIANTS[v]);
        let (u, a) = sc_second::tangents(&at);
        for &(class, _) in classes {
            let half = |d: &sc::Point| {
                let (fields, b) = shortened(&c, class, (&at.fields, &at.b), (&d.fields, &d.b));
                sc::Point { fields, b }
            };
            let (hu, ha) = (half(&u), half(&a));
            let first = |d| sc::hvp(&budget, &gpu, &c, class, (&at, d), Batch::Budget).1;
            let second = |u, a| sc_second::second(&budget, &gpu, &c, class, (&at, u, a)).1;
            for (what, long, short) in [
                ("first", first(&u), first(&hu)),
                ("second", second(&u, &a), second(&hu, &ha)),
            ] {
                let ((x, scale), (y, _)) =
                    (rows(&long.fields, &long.b), rows(&short.fields, &short.b));
                agree(&format!("{point} {class:?}'s {what}"), &x, &y, &scale);
            }
        }
    }
    eprintln!("in {:.2} s", started.elapsed().as_secs_f64());
}

/// PC's first and second products of every class with a solve, at the step
/// and at half of it; Sir, Sr and Si, whose cut drops modes at the point,
/// along the lines that move no metric. Slow: twenty-eight products.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_pc_class_products_are_the_same_at_half_the_step() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = pc::ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let started = Instant::now();
    let (c, at) = pc::load(&pc::VARIANT);
    let (u, a) = pc_second::tangents(&at);
    let still = (pc_second::held(&u), pc_second::held(&a));
    let classes = (pc_second::POINTS
        .iter()
        .map(|&(class, _)| (class, (&u, &a))))
    .chain(pc_second::HELD.map(|class| (class, (&still.0, &still.1))));
    for (class, (u, a)) in classes {
        let half = |d: &pc::Point| {
            let (fields, b) = shortened(&c, class, (&at.fields, &at.b), (&d.fields, &d.b));
            pc::Point { fields, b }
        };
        let (hu, ha) = (half(u), half(a));
        let first = |d| pc_second::hvp(&budget, &gpu, &c, class, (&at, d));
        let second = |u, a| pc_second::second(&budget, &gpu, &c, class, (&at, u, a)).1;
        for (what, long, short) in [
            ("first", first(u), first(&hu)),
            ("second", second(u, a), second(&hu, &ha)),
        ] {
            let ((x, scale), (y, _)) = (rows(&long.fields, &long.b), rows(&short.fields, &short.b));
            agree(&format!("{class:?}'s {what}"), &x, &y, &scale);
        }
    }
    eprintln!("in {:.2} s", started.elapsed().as_secs_f64());
}

/// The SC pair walk's first and second products, by their linearity and
/// their parallelogram along a tangent that halves every walk's step.
/// Slow: ten pair walks.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pair_walks_products_are_the_same_at_a_shorter_step() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = qd_point::ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let started = Instant::now();
    let (c, at) = qd_point::load(qd::CASE);
    let w = qd::weight(at.n);
    let [u, a] = [SEED + 1, SEED + 2].map(|s| qd_point::direction(s, &at));
    // v: the orbital energies' tangent at half the smallest ratio of any
    // state's or pair's walk along u or a.
    let least = [&u, &a]
        .iter()
        .flat_map(|d| {
            let pair = |p: &qd_point::Point, i: usize, j: usize| {
                let of: Vec<&Vec<f64>> = (0..5).map(|k| &p.fields[p.rdm(i, j, k)]).collect();
                square(&of)
            };
            let shared = |p: &qd_point::Point, k: std::ops::Range<usize>| {
                square(&p.fields[k].iter().collect::<Vec<_>>())
            };
            let mut groups = vec![
                (b_square(&c, &at.b), b_square(&c, &d.b)),
                (shared(&at, 0..5), shared(d, 0..5)),
                (shared(&at, 5..7), shared(d, 5..7)),
            ];
            for i in 0..at.n {
                for j in 0..at.n {
                    groups.push((pair(&at, i, j), pair(d, i, j)));
                }
            }
            groups
        })
        .fold(f64::INFINITY, |m, g| m.min(ratio(&[g])));
    let mut v = qd::nothing(&u);
    let energies = square(&[&at.fields[5], &at.fields[6]]).sqrt();
    for (f, k) in [(5, 0), (6, 1)] {
        // Each a unit vector of its own, √2 the pair's norm; the factor 3
        // over the half keeps u's and a's own energies from undoing it.
        v.fields[f] = fd::direction(SEED * 10 + k, at.fields[f].len())
            .iter()
            .map(|x| 3.0 * energies / (2.0_f64.sqrt() * least) * x)
            .collect();
    }
    let run = |call: &Call<'_>| {
        let (_, bars, _) = qd::bars(&budget, &gpu, &c, (&at, &w), call);
        let mut fields = bars.fields;
        fields.push(bars.lambda);
        fields
    };
    let combined = |parts: &[(f64, &Vec<Vec<f64>>)]| -> Vec<Vec<f64>> {
        (0..parts[0].1.len())
            .map(|f| {
                (0..parts[0].1[f].len())
                    .map(|i| parts.iter().map(|(c, p)| c * p[f][i]).sum())
                    .collect()
            })
            .collect()
    };
    let check = |what: &str, long: &[(f64, &Vec<Vec<f64>>)], short: &[(f64, &Vec<Vec<f64>>)]| {
        let (x, y) = (combined(long), combined(short));
        let scale: Vec<f64> = (0..x.len())
            .map(|f| {
                (long.iter().chain(short))
                    .map(|(c, p)| c.abs() * max_abs(&p[f]))
                    .fold(0.0, f64::max)
            })
            .collect();
        let (x, y): (Vec<&[f64]>, Vec<&[f64]>) = (
            x.iter().map(Vec::as_slice).collect(),
            y.iter().map(Vec::as_slice).collect(),
        );
        agree(what, &x, &y, &scale);
    };
    let (up, down, turned) = (u.moved(&v, 1.0), u.moved(&v, -1.0), a.moved(&v, 1.0));
    let none = qd::nothing(&a);

    let first = [&u, &up, &v].map(|d| run(&Call::Tangent(d)));
    check(
        "the first product",
        &[(1.0, &first[0])],
        &[(1.0, &first[1]), (-1.0, &first[2])],
    );
    let straight = [&u, &up, &down, &v].map(|d| run(&Call::Second(d, &none)));
    check(
        "the second product along ẋ",
        &[(2.0, &straight[0])],
        &[
            (1.0, &straight[1]),
            (1.0, &straight[2]),
            (-2.0, &straight[3]),
        ],
    );
    let curved = [&a, &turned, &v].map(|x| run(&Call::Second(&u, x)));
    check(
        "the second product along ẍ",
        &[(1.0, &curved[0]), (-1.0, &straight[0])],
        &[(1.0, &curved[1]), (-1.0, &curved[2])],
    );
    eprintln!("in {:.2} s", started.elapsed().as_secs_f64());
}

/// Srs at two active electrons is one function along the whole line: the
/// direction is dm1 itself, so the rungs take its trace off two, and the
/// product is taken in the point's form at every one of them, the same at
/// half the step.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_one_function_class_keeps_its_form_where_the_rungs_move_its_count() {
    let ledger = sc::ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (class, dm1) = (Class::Srs, 5);
    let (v, ..) = (sc_second::POINTS.iter().copied())
        .find(|(_, point, _)| *point == "cas44_two_electrons")
        .unwrap();
    let (c, at) = sc::load(&sc::VARIANTS[v]);
    let mut d = sc_second::nothing(&at);
    d.fields[dm1].clone_from(&at.fields[dm1]);
    let (fields, b) = shortened(&c, class, (&at.fields, &at.b), (&d.fields, &d.b));
    let half = sc::Point { fields, b };
    let [long, short] =
        [&d, &half].map(|d| sc::hvp(&budget, &gpu, &c, class, (&at, d), Batch::Budget).1);
    let ((x, scale), (y, _)) = (rows(&long.fields, &long.b), rows(&short.fields, &short.b));
    agree("Srs's along dm1", &x, &y, &scale);
}
