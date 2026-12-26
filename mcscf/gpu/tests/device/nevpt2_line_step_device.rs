//! The NEVPT2 products' line at a one-function class
//! (`fb_mcscf::nevpt2::sc_hvp`) on GPU 0 (tier 4): the rungs are taken in
//! the point's form, so the product at half the step is the same within
//! 1e-10 of each field's largest element, the fixed-path bar
//! (`docs/testing.md`, "Acceptance criteria: one run, a bar from analysis").

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use common::fd;
use fb_core::primitives::max_abs;
use fb_core_gpu::device::GpuResources;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::sc::{Batch, Class};

use super::{nevpt2_sc_hvp_device as sc, nevpt2_sc_second_device as sc_second};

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
