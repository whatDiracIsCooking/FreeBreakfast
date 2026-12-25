//! `fb_mcscf::nevpt2::sc_second`'s second line tangent on GPU 0 (tier 4),
//! on `nevpt2_sc_hvp_device.rs`'s points: N₂ cc-pVDZ's DF-CASSCF CAS(4,4),
//! all-electron, its core and virtual orbitals mixed by the fixed rotations
//! (Sijrs, Sijr, Srsi, Srs and Sij, every perturber populated), the DF-RHF
//! CAS(8,8) mixed the same way (Sr, Si and Sir, every perturber populated,
//! where the mixed CAS(4,4) leaves Si's empty), and the DF-RHF CAS(4,4) with
//! dm1 scaled to two active electrons and to two active holes (Srs and Sij
//! as one-function classes, so each η block is differentiated twice). Along seeded random tangents ẋ and ẍ, each moving every field of
//! `EnergyInputs` but δ and every element of B:
//!
//! - **Check (a), against the difference of the first tangent**: Ë along
//!   the curve x + s ẋ + s²/2 ẍ, contracted with a fixed random unit weight
//!   over every bar and Λ, against the committed five-point central
//!   difference in s of `sc_hvp`'s Ė at x(s) along x′(s) contracted the
//!   same way (`tests/data/nevpt2_sc_second_device_fd.json`, the generator
//!   below), within 1e-7 of the contraction's largest term
//!   (`docs/nevpt2_cubic.md`, "The bars"). The difference is taken at h =
//!   2⁻¹², where the generator's ladder against h / 2 and 2h moves by
//!   under a tenth of the bar; its truncation is `h⁴ Ë⁽³⁾ / 30` and its
//!   rounding `~ ε |Ė| / h`.
//! - **Check (c), against the third difference of the energy**: ⟨Ë, ẋ⟩
//!   along the straight line (ẍ zero) against the committed nine-point
//!   third central difference D of the class energy along ẋ at each
//!   class's step h₃ (`POINTS`), within its own bar (`docs/nevpt2_cubic.md`,
//!   "The bars"): twice the ladder's spread |D(h₃) − D(2h₃)|, both
//!   committed from one run, which bounds its O(h₃⁶) truncation, plus
//!   D(h₃)'s rounding bound `7.55 σ_E / h₃³`, σ_E = 4 ε |E| a few ulp of
//!   the class energy. 1e-7 of the largest term is past what a third
//!   difference of a GPU energy resolves for Sijr and Srsi at the mixed
//!   point, whose small-norm perturbers bound the step from above: check
//!   (a) is the one that holds Ë, and this is its scalar consistency.
//!
//! The class energy and the contraction of `sc_hvp`'s product at the
//! undisplaced inputs are the guard, within 1e-12; the returned energy is
//! the forward's within 1e-13, and no perturber is empty at these points.
//! Sijrs's part along ε at fixed B is analytic: Ë less it, the line
//! along ε̇ and ε̈ alone, misses check (a) by more than ten times its bar,
//! so the check holds those terms.
//!
//! Slow: each class's line is twenty reverse walks, and the case sits in
//! the nightly with `sc_hvp`'s.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use std::collections::BTreeMap;
use std::time::Instant;

use common::fd;
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Budget;
use fb_core_gpu::device::GpuResources;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::sc::{Batch, Class, ClassEnergy};
use fb_mcscf::nevpt2::sc_second::{class_energy_second, second_scratch};

use super::nevpt2_sc_hvp_device::{
    OnCard, Point, VARIANTS, direction, energy, hvp, ledger, with_bars,
};

const TEST: &str = "nevpt2_sc_second_device";
/// Check (a)'s step, the weight's seed and the seeds of ẋ and ẍ.
const TAKEN: fd::Taken = fd::Taken {
    h: 2.441_406_25e-4,
    seed: 5203,
    directions: [52_031, 52_032],
};
/// Check (a) against its difference, relative to the largest term.
const BAR: f64 = 1e-7;
/// The class energy's rounding σ_E, in units of ε |E|: a few ulp.
const ULPS: f64 = 4.0;
/// The nine-point third difference's rounding bound, in units of σ_E / h₃³:
/// Σ_k 2 |a_k| / 240 over its weights a = (488, 338, 72, 7).
const ROUNDING: f64 = 7.55;
/// The guard: the class energy and the contraction of the first tangent
/// at the undisplaced inputs.
const GUARD: f64 = 1e-12;
/// The returned energy against the forward's.
const ENERGY: f64 = 1e-13;

/// The points, by their index in `VARIANTS`, their keys and their
/// classes, each with check (c)'s step h₃: where the generator's ladder
/// from 2⁻³ to 2⁻¹¹ is tightest, between the mixed point's radius of
/// convergence (past about 2⁻⁶) and the rounding (under about 2⁻⁹).
#[allow(
    clippy::type_complexity,
    reason = "a table: the point, its key, and each class with its step"
)]
const POINTS: [(usize, &str, &[(Class, f64)]); 4] = [
    (
        0,
        "cas44_casscf_mixed",
        &[
            (Class::Sijrs, 1.953_125e-3),
            (Class::Sijr, 1.953_125e-3),
            (Class::Srsi, 1.953_125e-3),
            (Class::Srs, 1.953_125e-3),
            (Class::Sij, 1.953_125e-3),
        ],
    ),
    (
        2,
        "cas88_mixed",
        &[
            (Class::Sr, 1.953_125e-3),
            (Class::Si, 1.953_125e-3),
            (Class::Sir, 1.953_125e-3),
        ],
    ),
    (3, "cas44_two_electrons", &[(Class::Srs, 1.5625e-2)]),
    (4, "cas44_two_holes", &[(Class::Sij, 1.953_125e-3)]),
];

/// The fixed random unit weight the bars are contracted with, shaped as
/// `at`.
fn weight(at: &Point) -> Point {
    direction(TAKEN.seed, at)
}

/// `TAKEN`'s ẋ and ẍ at `at`.
fn tangents(at: &Point) -> (Point, Point) {
    let [u, a] = TAKEN.directions.map(|s| direction(s, at));
    (u, a)
}

/// `p` scaled by zero: a line's ẍ when it is straight.
fn nothing(p: &Point) -> Point {
    p.moved(p, -1.0)
}

/// `p`'s orbital energies alone, every other field and B zeroed: a
/// tangent along ε at fixed B.
fn orbital_energies(p: &Point) -> Point {
    let mut out = nothing(p);
    for f in [10, 11] {
        out.fields[f].clone_from(&p.fields[f]);
    }
    out
}

/// The second line tangent of `class` at `p` along (ẋ, ẍ), its returned
/// energy and its empty perturbers.
fn second(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    class: Class,
    (p, u, a): (&Point, &Point, &Point),
) -> ((ClassEnergy, Vec<(usize, f64)>), Point) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let (first, second) = (
        OnCard::new(budget, stream, c, u),
        OnCard::new(budget, stream, c, a),
    );
    let (dev, pinned) = second_scratch(class, c, Batch::Budget).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let inputs = card.inputs(p);
    let (u_inputs, a_inputs) = (first.inputs(u), second.inputs(a));
    with_bars(budget, stream, p, |bars, lambda| {
        class_energy_second(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            ((&first.blocks, &u_inputs), (&second.blocks, &a_inputs)),
            Batch::Budget,
            bars,
            (lambda, 0),
            &mut host,
            &mut work,
        )
        .unwrap()
    })
}

fn key(point: &str, class: Class, check: &str) -> String {
    format!("{point}/{class:?}/{check}")
}

/// Slow: each class's line is twenty reverse walks; `nevpt2_sc_hvp_device`'s
/// cases are its neighbours in the nightly.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_classs_second_tangent_matches_the_differences() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let mut seen = 0;
    for (v, point, classes) in POINTS {
        let (c, at) = super::nevpt2_sc_hvp_device::load(&VARIANTS[v]);
        let w = weight(&at);
        let (u, a) = tangents(&at);
        for &(class, h3) in classes {
            let tangent = fd::read(TEST, &TAKEN, &key(point, class, "tangent"));
            let third = fd::read(TEST, &TAKEN, &key(point, class, "third"));
            let forward = energy(&budget, &gpu, &c, class, &at);
            let (_, product) = hvp(&budget, &gpu, &c, class, (&at, &u), Batch::Budget);
            let value: f64 = w.terms(&product).iter().sum();
            fd::guard(TEST, &tangent, &[forward, value], GUARD);
            fd::guard(TEST, &third, &[forward], GUARD);
            let started = Instant::now();
            let ((got, empty), bars) = second(&budget, &gpu, &c, class, (&at, &u, &a));
            eprintln!(
                "{point} {class:?}: the second line tangent in {:.2} s",
                started.elapsed().as_secs_f64()
            );
            assert!(
                (got.energy - forward).abs() <= ENERGY,
                "{point} {class:?}: the energy {} is off the forward's {forward}",
                got.energy
            );
            assert!(
                empty.is_empty(),
                "{point} {class:?}: perturbers {empty:?} are empty"
            );
            let terms = w.terms(&bars);
            let (sum, diff) = (terms.iter().sum::<f64>(), tangent.difference[0][0]);
            let (off, big) = ((sum - diff).abs(), max_abs(&terms));
            eprintln!(
                "{point} {class:?} (a): ⟨w, Ë⟩ {sum:.12e}, difference {diff:.12e}, off {off:.1e} \
                 of the largest term {big:.1e}"
            );
            assert!(
                off <= BAR * big,
                "{point} {class:?}: Ë is {off:e} off the difference of Ė, past {BAR:e} of {big:e}"
            );
            if class == Class::Sijrs {
                // The curve along ε at fixed B alone: its ε̈ and ε̇² terms.
                let along = (&at, &orbital_energies(&u), &orbital_energies(&a));
                let ((_, _), curve) = second(&budget, &gpu, &c, class, along);
                let curve: f64 = w.terms(&curve).iter().sum();
                let missed = (sum - curve - diff).abs();
                eprintln!(
                    "{point} {class:?} (a): without the curve along ε ({curve:.3e}) off {missed:.1e}"
                );
                assert!(
                    missed > 10.0 * BAR * big,
                    "{point} {class:?}: Ë less its curve along ε is {missed:e} off the \
                     difference, within ten bars of {big:e}"
                );
            }
            let ((_, _), bars) = second(&budget, &gpu, &c, class, (&at, &u, &nothing(&a)));
            let terms = u.terms(&bars);
            let [diff, twice] = [0, 1].map(|k| third.difference[0][k]);
            let sum = terms.iter().sum::<f64>();
            let sigma = ULPS * f64::EPSILON * forward.abs();
            let bar = 2.0 * (diff - twice).abs() + ROUNDING * sigma / h3.powi(3);
            let off = (sum - diff).abs();
            eprintln!(
                "{point} {class:?} (c): ⟨ẋ, Ë⟩ {sum:.12e}, third difference {diff:.12e} at h₃ \
                 {h3:e} ({twice:.12e} at 2h₃), off {off:.1e} against the bar {bar:.1e}"
            );
            assert!(
                off <= bar,
                "{point} {class:?}: ⟨ẋ, Ë⟩ is {off:e} off the third difference, past its bar \
                 {bar:e}"
            );
            seen += 1;
        }
    }
    assert_eq!(seen, 10);
}

/// Check (a)'s five-point differences of `sc_hvp`'s contracted tangent
/// along the curve and check (c)'s nine-point third differences of each
/// class energy along ẋ, with the class energy and the contracted tangent
/// at the undisplaced inputs their guard (`docs/testing.md`,
/// "Finite-difference references are generated, not recomputed").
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
    let mut cases = BTreeMap::new();
    for (v, point, classes) in POINTS {
        let (c, at) = super::nevpt2_sc_hvp_device::load(&VARIANTS[v]);
        let w = weight(&at);
        let (u, a) = tangents(&at);
        for &(class, h3) in classes {
            // Ė at x(s) = x + s ẋ + s²/2 ẍ along x′(s) = ẋ + s ẍ.
            let tangent_at = |s: f64| -> f64 {
                let p = at.moved(&u, s).moved(&a, 0.5 * s * s);
                let d = u.moved(&a, s);
                let (_, product) = hvp(&budget, &gpu, &c, class, (&p, &d), Batch::Budget);
                w.terms(&product).iter().sum()
            };
            let started = Instant::now();
            let value = tangent_at(0.0);
            eprintln!(
                "{point} {class:?}: one first tangent in {:.2} s",
                started.elapsed().as_secs_f64()
            );
            let five = |h: f64| -> f64 {
                let f: Vec<f64> = [-2.0, -1.0, 1.0, 2.0]
                    .iter()
                    .map(|t| tangent_at(t * h))
                    .collect();
                (f[0] - 8.0 * f[1] + 8.0 * f[2] - f[3]) / (12.0 * h)
            };
            let (one, half, twice) = (five(TAKEN.h), five(TAKEN.h / 2.0), five(2.0 * TAKEN.h));
            eprintln!(
                "{point} {class:?} (a): the difference {one:.12e}, at h / 2 {half:.12e}, at 2h \
                 {twice:.12e}"
            );
            let forward = energy(&budget, &gpu, &c, class, &at);
            cases.insert(
                key(point, class, "tangent"),
                fd::Case {
                    value: vec![forward, value],
                    difference: vec![vec![one]],
                },
            );
            let e = |t: f64| energy(&budget, &gpu, &c, class, &at.moved(&u, t));
            let nine = |h: f64| -> f64 {
                let f: Vec<f64> = [4.0, 3.0, 2.0, 1.0, -1.0, -2.0, -3.0, -4.0]
                    .iter()
                    .map(|t| e(t * h))
                    .collect();
                (7.0 * (f[0] - f[7]) - 72.0 * (f[1] - f[6]) + 338.0 * (f[2] - f[5])
                    - 488.0 * (f[3] - f[4]))
                    / (240.0 * h * h * h)
            };
            let (one, half, twice) = (nine(h3), nine(h3 / 2.0), nine(2.0 * h3));
            eprintln!(
                "{point} {class:?} (c): the third difference {one:.12e}, at h₃ / 2 {half:.12e}, \
                 at 2 h₃ {twice:.12e}"
            );
            cases.insert(
                key(point, class, "third"),
                fd::Case {
                    value: vec![forward],
                    difference: vec![vec![one, twice]],
                },
            );
        }
    }
    fd::write(TEST, &TAKEN, &cases);
}
