//! `fb_mcscf::nevpt2::pc_second`'s second line tangent on GPU 0 (tier 4),
//! on `nevpt2_pc_hvp_device.rs`'s point: N₂ cc-pVDZ's DF-CASSCF CAS(4,4),
//! all-electron, its core and virtual orbitals mixed by the fixed
//! rotations, where Sijr's, Srsi's, Srs's and Sij's cuts drop no mode and
//! each class's smallest kept metric eigenvalue is well conditioned (Srs's
//! and Sij's 1.2e-4 of their largest), so the kept span's rotation is not
//! in the derivative. Along seeded random tangents ẋ and ẍ, each moving
//! every field of `EnergyInputs` but δ and every element of B, for those
//! four:
//!
//! - **Check (a), against the difference of the first tangent**: Ë along
//!   the curve x + s ẋ + s²/2 ẍ, contracted with a fixed random unit weight
//!   over every bar and Λ, against the committed five-point central
//!   difference in s of `pc_hvp`'s Ė at x(s) along x′(s), the kept span's
//!   rotation off, contracted the same way
//!   (`tests/data/nevpt2_pc_second_device_fd.json`, the generator below),
//!   within 1e-7 of the contraction's largest term (`docs/nevpt2_cubic.md`,
//!   "The bars"). The difference is taken at h = 2⁻²⁰, its truncation `h⁴
//!   Ë⁽³⁾ / 30` and its rounding `~ ε κ |Ė| / h`, κ the solve's 1 / kept:
//!   Srs's and Sij's metrics are thin along ẋ, whose RDM fields are unit
//!   vectors, and the generator's ladder still falls as h⁴ down to 2⁻¹⁹
//!   (Sij's moves by 9e-9 of its value from 2⁻¹⁹ to 2⁻²⁰), Sijr's and
//!   Srsi's flat from 2⁻¹² at under 1e-9 of theirs.
//! - **Check (c), against the third difference of the energy**: ⟨Ë, v⟩
//!   along the straight line v (ẍ zero), ẋ with its RDM fields scaled by
//!   `RDMS`, against the committed nine-point third central difference D
//!   of the class energy along v at each class's step h₃ (`POINTS`):
//!   along ẋ itself Srs's and Sij's thin kept modes leave the span or meet
//!   an intruder past 4 · 2⁻¹¹, before a third difference resolves. It is
//!   held within its own bar (`docs/nevpt2_cubic.md`,
//!   "The bars"): twice the ladder's spread |D(h₃) − D(2h₃)|, both
//!   committed from one run, plus D(h₃)'s rounding bound `7.55 σ_E / h₃³`,
//!   σ_E = 4 ε |E| a few ulp of the class energy.
//!
//! Sir, Sr and Si drop their null modes at the round-off cut, which a line
//! moving the RDMs lifts, so theirs is check (a) alone along ẋ and ẍ with
//! their RDM fields held (`HELD`): S stays put, its null modes stay null,
//! and the kept span does not turn, while K, y and Δ move with every other
//! field. Their difference is of `pc_hvp`'s product with the kept span's
//! rotation taken.
//!
//! The class energy and the contraction of `pc_hvp`'s product at the
//! undisplaced inputs are the guard, within 1e-12. Slow: each class's
//! line is nineteen fixed walks, and the case sits in the nightly with
//! `pc_hvp`'s.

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
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::pc::ClassEnergy;
use fb_mcscf::nevpt2::pc_adjoint::{Held, class_energy_walk, matrices_len};
use fb_mcscf::nevpt2::pc_hvp::{Rotation, class_energy_hvp_at, hvp_scratch};
use fb_mcscf::nevpt2::pc_second::class_energy_second;
use fb_mcscf::nevpt2::sc::{Batch, Class};

use super::nevpt2_pc_hvp_device::{
    OnCard, Point, VARIANT, direction, ledger, load, lwork, with_bars,
};

const TEST: &str = "nevpt2_pc_second_device";
/// Check (a)'s step, the weight's seed and the seeds of ẋ and ẍ.
const TAKEN: fd::Taken = fd::Taken {
    h: 9.536_743_164_062_5e-7,
    seed: 5212,
    directions: [52_121, 52_122],
};
/// Check (a) against its difference, relative to the largest term.
const BAR: f64 = 1e-7;
/// The class energy's rounding σ_E, in units of ε |E|: a few ulp.
const ULPS: f64 = 4.0;
/// The nine-point third difference's rounding bound, in units of σ_E / h₃³:
/// Σ_k 2 |a_k| / 240 over its weights a = (488, 338, 72, 7).
const ROUNDING: f64 = 7.55;
/// Check (c)'s line's scale on the RDM fields of ẋ.
const RDMS: f64 = 1.5625e-2;
/// The guard: the class energy and the contraction of the first tangent
/// at the undisplaced inputs.
const GUARD: f64 = 1e-12;

/// The classes, each with check (c)'s step h₃: where the generator's
/// ladder from 2⁻² to 2⁻¹² is tightest, the cut dropping no mode and no
/// intruder met over its stencil.
pub(crate) const POINTS: [(Class, f64); 4] = [
    (Class::Sijr, 1.5625e-2),
    (Class::Srsi, 1.5625e-2),
    (Class::Srs, 9.765_625e-4),
    (Class::Sij, 4.882_812_5e-4),
];

/// The classes whose cut drops their null modes at the point, check (a)'s
/// alone along `held`'s lines.
pub(crate) const HELD: [Class; 3] = [Class::Sir, Class::Sr, Class::Si];

/// The fixed random unit weight the bars are contracted with, shaped as
/// `at`.
fn weight(at: &Point) -> Point {
    direction(TAKEN.seed, at)
}

/// `TAKEN`'s ẋ and ẍ at `at`.
pub(crate) fn tangents(at: &Point) -> (Point, Point) {
    let [u, a] = TAKEN.directions.map(|s| direction(s, at));
    (u, a)
}

/// Check (c)'s line: ẋ with its RDM fields (dm1, dm2, dm3, f3ca and f3ac)
/// scaled by `RDMS`, so the class metrics move slowly enough along it for
/// a third difference to resolve before a thin kept mode leaves the span.
fn straight(u: &Point) -> Point {
    let mut out = u.clone();
    for f in &mut out.fields[5..10] {
        for x in f.iter_mut() {
            *x *= RDMS;
        }
    }
    out
}

/// `u` with its RDM fields (dm1, dm2, dm3, f3ca and f3ac) zero: a line
/// that moves no metric, along which a null mode stays null.
pub(crate) fn held(u: &Point) -> Point {
    let mut out = u.clone();
    for f in &mut out.fields[5..10] {
        f.fill(0.0);
    }
    out
}

/// `p` scaled by zero: a line's ẍ when it is straight.
fn nothing(p: &Point) -> Point {
    p.moved(p, -1.0)
}

/// What `class`'s second line tangent and first tangent take at a point:
/// its base walk at floor 0, its report and its matrices kept, and the
/// scratch they run in.
struct Base {
    energy: ClassEnergy,
    held: Held,
    mats: DeviceBuf<f64>,
    len: usize,
    work: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
    info: DeviceBuf<i32>,
    host_info: Option<PinnedBuf<i32>>,
}

/// `class`'s base walk at `p`, uploaded as `card`: the walk's error where
/// it refuses the point.
fn base(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    class: Class,
    (p, card): (&Point, &OnCard),
) -> fb_core::error_handling::Result<Base> {
    let stream = gpu.stream();
    let (dev, pinned) = hvp_scratch(class, c, Batch::Budget, lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let len = matrices_len(class, c);
    let mut mats = budget.device::<f64>(0, len.max(1));
    let inputs = card.inputs(p);
    let (energy, held) = with_bars(budget, stream, p, |bars, lambda| {
        class_energy_walk(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            (Batch::Budget, 0.0),
            None,
            bars,
            (lambda, 0),
            (Some(&mut part_mut(&mut mats, 0, len)), true),
            (&mut host, &mut host_info),
            &mut work,
            &mut info,
        )
    })
    .0?;
    Ok(Base {
        energy,
        held,
        mats,
        len,
        work,
        host,
        info,
        host_info,
    })
}

/// The class energy at `p`, none where its cut drops a mode or the walk
/// refuses it (an intruder).
fn energy(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    class: Class,
    p: &Point,
) -> Option<f64> {
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let b = base(budget, gpu, c, class, (p, &card)).ok()?;
    (b.energy.dropped == 0).then_some(b.energy.energy)
}

/// `pc_hvp`'s product of `class` at `p` along `d`, the kept span's rotation
/// taken (none where the cut drops no mode).
pub(crate) fn hvp(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    class: Class,
    (p, d): (&Point, &Point),
) -> Point {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let dot = OnCard::new(budget, stream, c, d);
    let mut b = base(budget, gpu, c, class, (p, &card)).unwrap();
    let (inputs, dot_inputs) = (card.inputs(p), dot.inputs(d));
    with_bars(budget, stream, p, |bars, lambda| {
        class_energy_hvp_at(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            (&dot.blocks, &dot_inputs),
            (Batch::Budget, 0.0, Rotation::In),
            (&b.held, part(&b.mats, 0, b.len)),
            bars,
            (lambda, 0),
            (&mut b.host, &mut b.host_info),
            &mut b.work,
            &mut b.info,
        )
        .unwrap();
    })
    .1
}

/// The second line tangent of `class` at `p` along (ẋ, ẍ).
pub(crate) fn second(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    class: Class,
    (p, u, a): (&Point, &Point, &Point),
) -> (f64, Point) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let (first, second) = (
        OnCard::new(budget, stream, c, u),
        OnCard::new(budget, stream, c, a),
    );
    let mut b = base(budget, gpu, c, class, (p, &card)).unwrap();
    let inputs = card.inputs(p);
    let (u_inputs, a_inputs) = (first.inputs(u), second.inputs(a));
    let ((), bars) = with_bars(budget, stream, p, |bars, lambda| {
        class_energy_second(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            ((&first.blocks, &u_inputs), (&second.blocks, &a_inputs)),
            (Batch::Budget, 0.0, Rotation::In),
            (&b.held, part(&b.mats, 0, b.len)),
            bars,
            (lambda, 0),
            (&mut b.host, &mut b.host_info),
            &mut b.work,
            &mut b.info,
        )
        .unwrap();
    });
    (b.energy.energy, bars)
}

fn key(class: Class, check: &str) -> String {
    format!("{}/{class:?}/{check}", VARIANT.key)
}

/// Slow: each class's line is nineteen fixed walks;
/// `nevpt2_pc_hvp_device`'s cases are its neighbours in the nightly.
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
    let (c, at) = load(&VARIANT);
    let w = weight(&at);
    let (u, a) = tangents(&at);
    for (class, h3) in POINTS {
        let tangent = fd::read(TEST, &TAKEN, &key(class, "tangent"));
        let third = fd::read(TEST, &TAKEN, &key(class, "third"));
        let forward = energy(&budget, &gpu, &c, class, &at).expect("no mode is dropped");
        let product = hvp(&budget, &gpu, &c, class, (&at, &u));
        let value: f64 = w.terms(&product).iter().sum();
        fd::guard(TEST, &tangent, &[forward, value], GUARD);
        fd::guard(TEST, &third, &[forward], GUARD);
        let started = Instant::now();
        let (_, bars) = second(&budget, &gpu, &c, class, (&at, &u, &a));
        eprintln!(
            "{class:?}: the second line tangent in {:.2} s",
            started.elapsed().as_secs_f64()
        );
        let terms = w.terms(&bars);
        let (sum, diff) = (terms.iter().sum::<f64>(), tangent.difference[0][0]);
        let (off, big) = ((sum - diff).abs(), max_abs(&terms));
        eprintln!(
            "{class:?} (a): ⟨w, Ë⟩ {sum:.12e}, difference {diff:.12e}, off {off:.1e} of the \
             largest term {big:.1e}"
        );
        assert!(
            off <= BAR * big,
            "{class:?}: Ë is {off:e} off the difference of Ė, past {BAR:e} of {big:e}"
        );
        let v = straight(&u);
        let (_, bars) = second(&budget, &gpu, &c, class, (&at, &v, &nothing(&a)));
        let terms = v.terms(&bars);
        let [diff, twice] = [0, 1].map(|k| third.difference[0][k]);
        let sum = terms.iter().sum::<f64>();
        let sigma = ULPS * f64::EPSILON * forward.abs();
        let bar = 2.0 * (diff - twice).abs() + ROUNDING * sigma / h3.powi(3);
        let off = (sum - diff).abs();
        eprintln!(
            "{class:?} (c): ⟨v, Ë⟩ {sum:.12e}, third difference {diff:.12e} at h₃ {h3:e} \
             ({twice:.12e} at 2h₃), off {off:.1e} against the bar {bar:.1e}"
        );
        assert!(
            off <= bar,
            "{class:?}: ⟨v, Ë⟩ is {off:e} off the third difference, past its bar {bar:e}"
        );
    }
    let (u, a) = (held(&u), held(&a));
    for class in HELD {
        let tangent = fd::read(TEST, &TAKEN, &key(class, "tangent"));
        let card = OnCard::new(&budget, gpu.stream(), &c, &at);
        let forward = base(&budget, &gpu, &c, class, (&at, &card))
            .unwrap()
            .energy
            .energy;
        let product = hvp(&budget, &gpu, &c, class, (&at, &u));
        let value: f64 = w.terms(&product).iter().sum();
        fd::guard(TEST, &tangent, &[forward, value], GUARD);
        let started = Instant::now();
        let (_, bars) = second(&budget, &gpu, &c, class, (&at, &u, &a));
        eprintln!(
            "{class:?}: the second line tangent in {:.2} s",
            started.elapsed().as_secs_f64()
        );
        let terms = w.terms(&bars);
        let (sum, diff) = (terms.iter().sum::<f64>(), tangent.difference[0][0]);
        let (off, big) = ((sum - diff).abs(), max_abs(&terms));
        eprintln!(
            "{class:?} (a), the RDMs held: ⟨w, Ë⟩ {sum:.12e}, difference {diff:.12e}, off \
             {off:.1e} of the largest term {big:.1e}"
        );
        assert!(
            off <= BAR * big,
            "{class:?}: Ë is {off:e} off the difference of Ė, past {BAR:e} of {big:e}"
        );
    }
}

/// Check (a)'s five-point differences of `pc_hvp`'s contracted tangent
/// along the curve and check (c)'s nine-point third differences of each
/// class energy along check (c)'s line, with the class energy and the contracted tangent
/// at the undisplaced inputs their guard (`docs/testing.md`,
/// "Finite-difference references are generated, not recomputed"); each
/// printed beside its ladder, which the steps were chosen by.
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
    let (c, at) = load(&VARIANT);
    let w = weight(&at);
    let (u, a) = tangents(&at);
    let mut cases = BTreeMap::new();
    // Check (a)'s case of `class` along (ẋ, ẍ): the five-point difference
    // of Ė at x(s) = x + s ẋ + s²/2 ẍ along x′(s) = ẋ + s ẍ, beside its
    // ladder.
    let differences = |class: Class, (u, a): (&Point, &Point)| -> fd::Case {
        let tangent_at = |s: f64| -> f64 {
            let p = at.moved(u, s).moved(a, 0.5 * s * s);
            let d = u.moved(a, s);
            w.terms(&hvp(&budget, &gpu, &c, class, (&p, &d)))
                .iter()
                .sum()
        };
        let started = Instant::now();
        let value = tangent_at(0.0);
        eprintln!(
            "{class:?}: one first tangent in {:.2} s",
            started.elapsed().as_secs_f64()
        );
        let five = |h: f64| -> f64 { FIRST_5.accumulate(h, |k| [tangent_at(f64::from(k) * h)])[0] };
        for e in 12..=20 {
            let h = 0.5_f64.powi(e);
            eprintln!("{class:?} (a): the difference at 2^-{e} {:.12e}", five(h));
        }
        let card = OnCard::new(&budget, gpu.stream(), &c, &at);
        let forward = base(&budget, &gpu, &c, class, (&at, &card))
            .unwrap()
            .energy
            .energy;
        fd::Case {
            value: vec![forward, value],
            difference: vec![vec![five(TAKEN.h)]],
        }
    };
    for (class, h3) in POINTS {
        let forward = energy(&budget, &gpu, &c, class, &at).expect("no mode is dropped");
        cases.insert(key(class, "tangent"), differences(class, (&u, &a)));
        let v = straight(&u);
        let e = |t: f64| energy(&budget, &gpu, &c, class, &at.moved(&v, t));
        // Paired terms over 240 h³, not THIRD_9's ascending sum: kept for its rounding.
        let nine = |h: f64| -> Option<f64> {
            let f: Vec<f64> = [4.0, 3.0, 2.0, 1.0, -1.0, -2.0, -3.0, -4.0]
                .iter()
                .map(|t| e(t * h))
                .collect::<Option<_>>()?;
            Some(
                (7.0 * (f[0] - f[7]) - 72.0 * (f[1] - f[6]) + 338.0 * (f[2] - f[5])
                    - 488.0 * (f[3] - f[4]))
                    / (240.0 * h * h * h),
            )
        };
        for k in 2..=12 {
            match nine(0.5_f64.powi(k)) {
                Some(d) => eprintln!("{class:?} (c): the third difference at 2^-{k} {d:.12e}"),
                None => eprintln!(
                    "{class:?} (c): at 2^-{k} the stencil drops a mode or meets an intruder"
                ),
            }
        }
        let [one, twice] = [h3, 2.0 * h3]
            .map(|h| nine(h).expect("the stencil drops no mode and meets no intruder"));
        cases.insert(
            key(class, "third"),
            fd::Case {
                value: vec![forward],
                difference: vec![vec![one, twice]],
            },
        );
    }
    for class in HELD {
        cases.insert(
            key(class, "tangent"),
            differences(class, (&held(&u), &held(&a))),
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
