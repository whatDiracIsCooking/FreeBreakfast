//! `fb_mcscf::nevpt2::pc_second`'s second line tangent with the kept
//! span's rotation at second order on GPU 0 (tier 4), at
//! `nevpt2_pc_hvp_walk_device.rs`'s point (N₂ cc-pVDZ, the DF-CASSCF
//! CAS(4,4), all-electron, its core and its virtual orbitals mixed) and
//! its raised floor, 2e-3, which drops real modes of Srs, Sij, Sir, Sr and
//! Si. Along two lines with the CI moving, x(s) = x + s ẋ + s²/2 ẍ with ẋ
//! and ẍ that file's two directions with the CI moving, one order then the
//! other, for every class with a solve:
//!
//! - **Check (a), against the difference of the first tangent**: Ë by
//!   `class_energy_second` with `Rotation::In`, contracted with a fixed
//!   random unit weight over every bar and Λ, against the committed
//!   five-point central difference in s of `pc_hvp`'s product with
//!   `Rotation::In` at x(s) along x′(s), contracted the same way
//!   (`tests/data/nevpt2_pc_second_span_device_fd.json`, the generator
//!   below), within 1e-7 of the contraction's largest term plus ε / kept
//!   of it, kept the class's least kept eigenvalue over its largest
//!   (`docs/nevpt2_cubic.md`, "The bars"). No stationarity is used: the
//!   point is a golden's inputs, the lines seeded.
//! - **The drop check**: with `Rotation::Out`, every class that drops a
//!   real mode misses the difference by more than ten times that bar (Si's
//!   rows are empty at this point, its class energy 0, so no rotation
//!   reaches its bars).
//! - **At the default floor**, 1e-10, where only null modes drop (Sir 2,
//!   Sr and Si 44), check (a) again, against that floor's committed
//!   difference: a CI direction moves some of those null modes
//!   (`nevpt2_pc_hvp_walk_device.rs`, "The directions"), so the rotation is
//!   in the derivative there too, and `Rotation::Out` is printed, not held.
//!
//! The class energy and the contraction of `pc_hvp`'s product at the
//! undisplaced inputs are the guard, within 1e-12; each class's dropped
//! count is asserted constant over the generator's stencils. Slow: each
//! class's line is about thirty fixed walks, and the case sits in the
//! nightly with `pc_hvp`'s.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;
use crate::nevpt2_pc_hvp_device::{OnCard, Point, VARIANT, ledger, lwork, weight, with_bars};
use crate::nevpt2_pc_hvp_walk_device::{
    FLOOR, RAISED, REAL, SOLVED, Setup, adjoint, hvp, moving, setup,
};

use std::collections::BTreeMap;
use std::time::Instant;

use common::fd;
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Budget;
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::pc::ClassEnergy;
use fb_mcscf::nevpt2::pc_adjoint::{Held, class_energy_walk, matrices_len};
use fb_mcscf::nevpt2::pc_hvp::{Rotation, hvp_scratch};
use fb_mcscf::nevpt2::pc_second::class_energy_second;
use fb_mcscf::nevpt2::sc::{Batch, Class};

const TEST: &str = "nevpt2_pc_second_span_device";
/// Check (a)'s step, the weight's seed (`nevpt2_pc_hvp_device.rs`'s) and
/// the directions' (`nevpt2_pc_hvp_walk_device.rs`'s).
const TAKEN: fd::Taken = fd::Taken {
    h: 1.220_703_125e-4,
    seed: 3350,
    directions: [33_531, 33_532],
};
/// Check (a) against its difference, relative to the largest term, before
/// the kept span's ε / kept.
const BAR: f64 = 1e-7;
/// The guard: the class energy and the contraction of the first tangent
/// at the undisplaced inputs.
const GUARD: f64 = 1e-12;
/// The floors: the raised one, which drops real modes, and the default,
/// which drops only null modes, some of which a CI direction moves.
const FLOORS: [f64; 2] = [RAISED, FLOOR];

/// The base walk of `class` at `p` at `floor` and its matrices, then the
/// second line tangent along (ẋ, ẍ) with `rotation`, into zeroed bars.
fn second(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    class: Class,
    (p, u, a): (&Point, &Point, &Point),
    (floor, rotation): (f64, Rotation),
) -> (ClassEnergy, Point) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let (first, second) = (
        OnCard::new(budget, stream, c, u),
        OnCard::new(budget, stream, c, a),
    );
    let (inputs, u_inputs, a_inputs) = (card.inputs(p), first.inputs(u), second.inputs(a));
    let (dev, pinned) = hvp_scratch(class, c, Batch::Budget, lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let len = matrices_len(class, c);
    let mut mats = budget.device::<f64>(0, len.max(1));
    let (energy, held): (ClassEnergy, Held) = with_bars(budget, stream, p, |bars, lambda| {
        class_energy_walk(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            (Batch::Budget, floor),
            None,
            bars,
            (lambda, 0),
            (Some(&mut part_mut(&mut mats, 0, len)), true),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap()
    })
    .0;
    let ((), bars) = with_bars(budget, stream, p, |bars, lambda| {
        class_energy_second(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            ((&first.blocks, &u_inputs), (&second.blocks, &a_inputs)),
            (Batch::Budget, floor, rotation),
            (&held, part(&mats, 0, len)),
            bars,
            (lambda, 0),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
        .unwrap();
    });
    (energy, bars)
}

fn key(class: Class, line: usize, floor: f64) -> String {
    format!("{}/{floor:e}/{class:?}/{line}", VARIANT.key)
}

/// The two lines: (ẋ, ẍ) the CI-moving directions one order, then the
/// other.
fn lines(d: &[Point; 2]) -> [(&Point, &Point); 2] {
    [(&d[0], &d[1]), (&d[1], &d[0])]
}

/// Slow: `nevpt2_pc_hvp_walk_device.rs`'s `the_whole_walk_is_symmetric` is
/// its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_kept_spans_rotation_at_second_order_matches_the_difference() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let Setup { c, at, ci } = setup(&budget, &gpu);
    let w = weight(&at);
    let dirs = moving(&budget, &gpu, &ci, &at);
    for (floor, class) in FLOORS.iter().flat_map(|&f| SOLVED.map(|c| (f, c))) {
        for (line, (u, a)) in lines(&dirs).into_iter().enumerate() {
            let what = key(class, line, floor);
            let reference = fd::read(TEST, &TAKEN, &what);
            let product = hvp(
                &budget,
                &gpu,
                &c,
                class,
                (&at, u),
                Batch::Budget,
                (floor, Rotation::In),
            );
            let started = Instant::now();
            let (e, inside) = second(&budget, &gpu, &c, class, (&at, u, a), (floor, Rotation::In));
            eprintln!(
                "{what}: dropped {}, the largest dropped {:.2e} and the smallest kept {:.2e} of \
                 the largest; the second line tangent in {:.2} s",
                e.dropped,
                e.cut,
                e.kept,
                started.elapsed().as_secs_f64()
            );
            let value: f64 = w.terms(&product).iter().sum();
            fd::guard(TEST, &reference, &[e.energy, value], GUARD);
            let (_, outside) = second(
                &budget,
                &gpu,
                &c,
                class,
                (&at, u, a),
                (floor, Rotation::Out),
            );
            let diff = reference.difference[0][0];
            let terms = w.terms(&inside);
            let (sum, big) = (terms.iter().sum::<f64>(), max_abs(&terms));
            let bar = (BAR + f64::EPSILON / e.kept) * big;
            let off = (sum - diff).abs();
            let missed = (w.terms(&outside).iter().sum::<f64>() - diff).abs();
            eprintln!(
                "{what} (a): ⟨w, Ë⟩ {sum:.12e}, difference {diff:.12e}, off {off:.1e} against the \
                 bar {bar:.1e}; with the rotation out off {missed:.1e}"
            );
            assert!(
                off <= bar,
                "{what}: Ë is {off:e} off the difference of Ė, past its bar {bar:e}"
            );
            // Si's rows are empty at this point (its class energy is 0), so
            // no rotation of its span reaches its bars.
            if floor == RAISED && e.cut > REAL && class != Class::Si {
                assert!(
                    missed > 10.0 * bar,
                    "{what} drops real modes, and without the rotation Ë is only {missed:e} off \
                     the difference"
                );
            }
        }
    }
}

/// Check (a)'s five-point differences of `pc_hvp`'s contracted product with
/// the rotation taken along each line, with the class energy and the
/// contracted product at the undisplaced inputs their guard
/// (`docs/testing.md`, "Finite-difference references are generated, not
/// recomputed"); each printed beside its ladder, which the step was chosen
/// by, and each class's dropped count asserted constant over the stencils.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let Setup { c, at, ci } = setup(&budget, &gpu);
    let w = weight(&at);
    let dirs = moving(&budget, &gpu, &ci, &at);
    let mut cases = BTreeMap::new();
    for (floor, class) in FLOORS.iter().flat_map(|&f| SOLVED.map(|c| (f, c))) {
        for (line, (u, a)) in lines(&dirs).into_iter().enumerate() {
            let base = adjoint(&budget, &gpu, &c, (class, floor), &at).0;
            let tangent_at = |s: f64| -> f64 {
                let p = at.moved(u, s).moved(a, 0.5 * s * s);
                let d = u.moved(a, s);
                let (e, _) = adjoint(&budget, &gpu, &c, (class, floor), &p);
                assert_eq!(e.dropped, base.dropped, "{class:?}'s kept rank moves");
                w.terms(&hvp(
                    &budget,
                    &gpu,
                    &c,
                    class,
                    (&p, &d),
                    Batch::Budget,
                    (floor, Rotation::In),
                ))
                .iter()
                .sum()
            };
            let started = Instant::now();
            let value = tangent_at(0.0);
            eprintln!(
                "{class:?} line {line} at {floor:e}: one first tangent in {:.2} s",
                started.elapsed().as_secs_f64()
            );
            let five = |h: f64| -> f64 {
                let f: Vec<f64> = [-2.0, -1.0, 1.0, 2.0]
                    .iter()
                    .map(|t| tangent_at(t * h))
                    .collect();
                (f[0] - 8.0 * f[1] + 8.0 * f[2] - f[3]) / (12.0 * h)
            };
            let [one, half, twice] = [1.0, 0.5, 2.0].map(|k| five(k * TAKEN.h));
            eprintln!(
                "{class:?} line {line} at {floor:e}: dropped {}, the difference {one:.12e}, at h / 2 \
                 {half:.12e}, at 2h {twice:.12e}",
                base.dropped
            );
            cases.insert(
                key(class, line, floor),
                fd::Case {
                    value: vec![base.energy, value],
                    difference: vec![vec![one]],
                },
            );
        }
    }
    fd::write(TEST, &TAKEN, &cases);
}
