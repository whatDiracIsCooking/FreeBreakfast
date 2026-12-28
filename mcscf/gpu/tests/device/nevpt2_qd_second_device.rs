//! `fb_mcscf::nevpt2::qd_second::sc_effective_hamiltonian_second` on GPU 0
//! (tier 4), on `qd_nevpt2/`'s `h8_ring_sto3g_sa3_polished`
//! (`mcscf/gpu/tests/data/README.md`, "`qd_nevpt2/`"), three roots, at the
//! point `nevpt2_qd_adjoint_device.rs` checks its reverse pass at: the core
//! and virtual orbitals mixed by a fixed random rotation, and B and the
//! three `h1e_v` displaced by a fixed random 1e-2 off the symmetric point,
//! so no perturber is empty (`tests/common/qd_point.rs`, "The points are
//! moved off their symmetric ones"). W is a fixed random symmetric 3 × 3,
//! tr W ≠ 1, so Sijrs's share at tr W is held. Along seeded random tangents
//! ẋ and ẍ, each moving every shared field, every state's own RDMs, every
//! ordered pair's transition dm1, dm2 and dm3 and every element of B:
//!
//! - **Check (a), against the difference of the pair walk's tangent**: Ë
//!   along the curve x + s ẋ + s²/2 ẍ, contracted with a fixed random
//!   direction over every bar, the transition bars those handed to the
//!   callback, and Λ, against the committed five-point central difference
//!   in s of `qd_hvp`'s `sc_effective_hamiltonian_hvp` at x(s) along x′(s)
//!   contracted the same way (`tests/data/nevpt2_qd_second_device_fd.json`,
//!   the generator below), within 1e-7 of the contraction's largest term
//!   (`docs/nevpt2_cubic.md`, "The bars"): the difference's truncation
//!   `h⁴ Ë⁽³⁾ / 30` and rounding `~ ε |Ė| / h` at `TAKEN.h` = 2⁻¹⁸, where
//!   the generator's ladder from 2⁻¹² to 2⁻¹⁹ has settled to 1e-10 of the
//!   difference (at 2⁻¹² it is still 5e-4 off: the skewed point's small
//!   denominators bound the step from above).
//! - **Check (c), against the third difference of E[W]**: ⟨ẋ, Ë⟩ along the
//!   straight line (ẍ zero) against the committed nine-point third central
//!   difference D of E[W] = Σ_MN W_MN C_MN along ẋ at `STEP` = 2⁻¹⁴, where
//!   the generator's ladder from 2⁻¹⁰ to 2⁻¹⁸ is tightest, within its own
//!   bar: twice the ladder's spread |D(h₃) − D(2h₃)|, both committed from
//!   one run, plus D(h₃)'s rounding bound `7.55 σ_E / h₃³`, σ_E = 4 ε |E|.
//!
//! E[W] and the contraction of the pair walk's tangent at the point are the
//! guard, E[W] within 1e-12 and the contraction within that plus what the
//! point's conditioning moves it by from one card to another
//! (`fd::conditioned`, from two more calls of the function tested, along
//! ẋ ± the contraction's direction), a control holding that a changed input
//! is still caught; the returned elements are `sc_effective_hamiltonian`'s
//! within 1e-12, and the empty report is empty.
//!
//! Slow: each of four lines is twenty walks of every class a ket and an
//! ordered pair, and the case sits in the nightly with `qd_hvp`'s.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use std::collections::BTreeMap;
use std::time::Instant;

use common::fd;
use common::qd_point::{
    Bars, OnCard, Point, RDMS, bar_buffers, direction, forward, functional, ledger, load, terms,
};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, Part, Stream, part, part_mut};
use fb_core_gpu::testing::{download, upload};
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::qd_hvp::{
    sc_effective_hamiltonian_hvp, sc_effective_hamiltonian_hvp_scratch,
};
use fb_mcscf::nevpt2::qd_second::{
    QdSecondEmpty, sc_effective_hamiltonian_second, sc_effective_hamiltonian_second_scratch,
};
use fb_mcscf::nevpt2::sc::{Batch, ClassEnergies, EnergyInputs};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;

const TEST: &str = "nevpt2_qd_second_device";
/// Check (a)'s step, the seed of the contraction and W, and the seeds of ẋ
/// and ẍ.
const TAKEN: fd::Taken = fd::Taken {
    h: 3.814_697_265_625e-6,
    seed: 5227,
    directions: [52_271, 52_272],
};
/// Check (c)'s step h₃.
const STEP: f64 = 6.103_515_625e-5;
/// Check (a) against its difference, relative to the largest term.
const BAR: f64 = 1e-7;
/// E[W]'s rounding σ_E, in units of ε |E|: a few ulp.
const ULPS: f64 = 4.0;
/// The nine-point third difference's rounding bound, in units of σ_E / h₃³:
/// Σ_k 2 |a_k| / 240 over its weights a = (488, 338, 72, 7).
const ROUNDING: f64 = 7.55;
/// The guard but for the point's conditioning, and the elements against the
/// forward's.
const GUARD: f64 = 1e-12;
/// The seed of the guard's control.
const STALE_SEED: u64 = 7189;
/// The case.
pub(crate) const CASE: &str = "h8_ring_sto3g_sa3_polished";

/// One state set's bar buffers and their lengths.
type Set = (Vec<DeviceBuf<f64>>, Vec<usize>);
/// Each ordered pair's handed transition dm1, dm2 and dm3 bars.
type Handed = BTreeMap<(usize, usize), Vec<Vec<f64>>>;

/// The fixed random symmetric W over `n` states.
pub(crate) fn weight(n: usize) -> Vec<f64> {
    let a = fd::direction(TAKEN.seed, n * n);
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[(k % n) * n + k / n]))
        .collect()
}

/// `p` scaled by zero: a line's ẍ when it is straight.
pub(crate) fn nothing(p: &Point) -> Point {
    p.moved(p, -1.0)
}

/// `fields` and then `b`, end to end.
fn flat(fields: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    [&fields.concat(), b].concat()
}

/// The point of [`flat`] `x`, laid as `like`.
fn point(like: &Point, x: &[f64]) -> Point {
    let mut rest = x;
    let mut take = |len: usize| {
        let (head, tail) = rest.split_at(len);
        rest = tail;
        head.to_vec()
    };
    Point {
        n: like.n,
        fields: like.fields.iter().map(|f| take(f.len())).collect(),
        b: take(like.b.len()),
    }
}

/// One state set's bars, laid on `bufs` (h1e, h2e, the three `h1e_v`,
/// then the five RDMs') and the host's orbital energies.
fn energy_bars<'a>(
    (bufs, lens): &'a mut Set,
    e_core: &'a mut Vec<f64>,
    e_virt: &'a mut Vec<f64>,
) -> EnergyBars<'a> {
    let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..] else {
        unreachable!()
    };
    EnergyBars {
        h1e: part_mut(h1e, 0, lens[0]),
        h2e: part_mut(h2e, 0, lens[1]),
        h1e_v_sr: part_mut(sr, 0, lens[2]),
        h1e_v_si: part_mut(si, 0, lens[3]),
        h1e_v_sir: part_mut(sir, 0, lens[4]),
        dm1: part_mut(dm1, 0, lens[5]),
        dm2: part_mut(dm2, 0, lens[6]),
        dm3: part_mut(dm3, 0, lens[7]),
        f3ca: part_mut(f3ca, 0, lens[8]),
        f3ac: part_mut(f3ac, 0, lens[9]),
        e_core,
        e_virt,
    }
}

/// The bars read back, laid as `Point`'s fields: the shared fields' from
/// the first of `sets`, each state's own RDMs' from its own, each ordered
/// pair's transition dm1, dm2 and dm3 from `handed`.
fn read_back(
    budget: &Budget<'_>,
    stream: &Stream,
    p: &Point,
    (sets, cores, virts): (&[Set], &[Vec<f64>], &[Vec<f64>]),
    handed: &Handed,
    lambda: &DeviceBuf<f64>,
) -> Bars {
    let n = p.n;
    let mut fields: Vec<Vec<f64>> = p.fields.iter().map(|f| vec![0.0; f.len()]).collect();
    let (shared, _) = &sets[0];
    for (f, field) in fields.iter_mut().enumerate().take(5) {
        *field = download(budget, 0, stream, &part(&shared[f], 0, p.fields[f].len())).unwrap();
    }
    fields[5].clone_from(&cores[0]);
    fields[6].clone_from(&virts[0]);
    for (j, (bufs, lens)) in sets.iter().enumerate() {
        for k in 0..RDMS.len() {
            fields[p.rdm(j, j, k)] =
                download(budget, 0, stream, &part(&bufs[5 + k], 0, lens[5 + k])).unwrap();
        }
    }
    assert_eq!(handed.len(), n * (n - 1), "every ordered pair handed once");
    for (&(bra, ket), got) in handed {
        for (k, bar) in got.iter().enumerate() {
            fields[p.rdm(bra, ket, k)].clone_from(bar);
        }
    }
    let lambda = download(budget, 0, stream, &part(lambda, 0, p.b.len())).unwrap();
    Bars { fields, lambda }
}

/// Which call [`bars`] makes.
pub(crate) enum Call<'a> {
    /// `sc_effective_hamiltonian_hvp` along the direction.
    Tangent(&'a Point),
    /// `sc_effective_hamiltonian_second` along the line (ẋ, ẍ).
    Second(&'a Point, &'a Point),
}

/// The call at `p` and `w`: the elements, the bars and, from the second
/// line tangent, its empty report.
#[allow(
    clippy::too_many_lines,
    reason = "the inputs on the card, the two calls and the bars read back"
)]
pub(crate) fn bars(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    (p, w): (&Point, &[f64]),
    call: &Call<'_>,
) -> (Vec<ClassEnergies>, Bars, Option<QdSecondEmpty>) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let tangents: Vec<&Point> = match call {
        Call::Tangent(d) => vec![d],
        Call::Second(u, a) => vec![u, a],
    };
    let cards: Vec<OnCard> = tangents
        .iter()
        .map(|d| OnCard::new(budget, stream, c, d))
        .collect();
    let n = p.n;
    let mut sets: Vec<Set> = (0..n).map(|_| bar_buffers(budget, stream, p)).collect();
    let mut cores = vec![vec![0.0; c.core]; n];
    let mut virts = vec![vec![0.0; c.virt]; n];
    let mut lambda = upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap();
    let (dev, pinned) = match call {
        Call::Tangent(_) => sc_effective_hamiltonian_hvp_scratch(c, Batch::Width(0)),
        Call::Second(..) => sc_effective_hamiltonian_second_scratch(c, Batch::Width(0), 0),
    }
    .unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut handed: Handed = BTreeMap::new();
    let mut report = None;
    let elements = {
        let mut on: Vec<EnergyBars<'_>> = sets
            .iter_mut()
            .zip(cores.iter_mut().zip(virts.iter_mut()))
            .map(|(set, (e_core, e_virt))| energy_bars(set, e_core, e_virt))
            .collect();
        let pairs = card.pairs(p);
        let dots: Vec<Vec<EnergyInputs<'_>>> = cards
            .iter()
            .zip(&tangents)
            .map(|(k, d)| k.pairs(d))
            .collect();
        let mut keep = |bra: usize, ket: usize, rdms: [Part<'_, f64>; 3]| {
            let got: Vec<Vec<f64>> = rdms
                .iter()
                .map(|r| download(budget, 0, stream, r).unwrap())
                .collect();
            assert!(
                handed.insert((bra, ket), got).is_none(),
                "({bra}, {ket}) twice"
            );
            Ok(())
        };
        let len = p.b.len();
        let along: Vec<(&MoBlocks<DeviceBuf<f64>>, &[EnergyInputs<'_>])> = cards
            .iter()
            .zip(&dots)
            .map(|(k, d)| (&k.blocks, &d[..]))
            .collect();
        match call {
            Call::Tangent(_) => sc_effective_hamiltonian_hvp(
                gpu,
                c,
                &card.blocks,
                &pairs,
                w,
                Batch::Width(0),
                &along,
                &mut on,
                (std::slice::from_mut(&mut lambda), 0),
                |_, bra, ket, rdms| keep(bra, ket, rdms),
                &mut host,
                &mut work,
            )
            .unwrap(),
            Call::Second(..) => {
                let (elements, got) = sc_effective_hamiltonian_second(
                    gpu,
                    c,
                    &card.blocks,
                    &pairs,
                    w,
                    Batch::Width(0),
                    (along[0], along[1]),
                    &mut on,
                    (&mut part_mut(&mut lambda, 0, len), 0),
                    keep,
                    &mut host,
                    &mut work,
                )
                .unwrap();
                report = Some(got);
                elements
            }
        }
    };
    let bars = read_back(budget, stream, p, (&sets, &cores, &virts), &handed, &lambda);
    (elements, bars, report)
}

/// Slow: each of four lines is twenty walks of every class a ket and an
/// ordered pair;
/// `nevpt2_qd_hvp_device`'s cases are its neighbours in the nightly.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_second_tangent_matches_the_differences() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASE);
    let w = weight(at.n);
    let contraction = direction(TAKEN.seed, &at);
    let [u, a] = TAKEN.directions.map(|s| direction(s, &at));
    let tangent = fd::read(TEST, &TAKEN, "tangent");
    let third = fd::read(TEST, &TAKEN, "third");
    let ahead = forward(&budget, &gpu, &c, &at);
    let energy = functional(&ahead, &w);
    let contracted = |p: &Point| -> f64 {
        let (_, product, _) = bars(&budget, &gpu, &c, (p, &w), &Call::Tangent(&u));
        terms(&product, &contraction).iter().sum()
    };
    let value = contracted(&at);
    let straight = nothing(&a);
    let [plus, minus] = [1.0, -1.0].map(|sign| {
        let line = Call::Second(&u.moved(&contraction, sign), &straight);
        let (_, got, _) = bars(&budget, &gpu, &c, (&at, &w), &line);
        flat(&got.fields, &got.lambda)
    });
    let x = flat(&at.fields, &at.b);
    let shares = fd::shares(&x, &plus, &minus);
    let bar = fd::conditioned(GUARD, &shares);
    let moved = fd::guard_each(TEST, &tangent, &[energy, value], &[GUARD, bar]);
    eprintln!("the guard moved by {moved:.1e}, its bar {bar:.1e}");
    fd::guard(TEST, &third, &[energy], GUARD);
    let stale = fd::Stale::new(STALE_SEED, &x, &shares, bar);
    stale.caught(
        "the control",
        contracted(&point(&at, &stale.x)),
        value,
        tangent.value[1],
    );

    let started = Instant::now();
    let (got, line, empty) = bars(&budget, &gpu, &c, (&at, &w), &Call::Second(&u, &a));
    eprintln!(
        "the second line tangent in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    for (k, (g, f)) in got.iter().zip(&ahead).enumerate() {
        for (class, (x, y)) in g.classes.iter().zip(&f.classes).enumerate() {
            let (dn, de) = (x.norm - y.norm, x.energy - y.energy);
            assert!(
                dn.abs() <= GUARD && de.abs() <= GUARD,
                "element {k} class {class}: {dn:e}, {de:e} off the forward's"
            );
        }
    }
    assert_eq!(
        empty,
        Some(QdSecondEmpty {
            kets: vec![Vec::new(); at.n],
            couplings: Vec::new(),
        }),
        "nothing is empty"
    );
    let t = terms(&line, &contraction);
    let (sum, diff) = (t.iter().sum::<f64>(), tangent.difference[0][0]);
    let (off, big) = ((sum - diff).abs(), max_abs(&t));
    eprintln!(
        "(a): ⟨w, Ë⟩ {sum:.12e}, difference {diff:.12e}, off {off:.1e} of the largest term \
         {big:.1e}"
    );
    assert!(
        off <= BAR * big,
        "Ë is {off:e} off the difference of Ė, past {BAR:e} of {big:e}"
    );

    let (_, along, _) = bars(&budget, &gpu, &c, (&at, &w), &Call::Second(&u, &straight));
    let t = terms(&along, &u);
    let [diff, twice] = [0, 1].map(|k| third.difference[0][k]);
    let sum = t.iter().sum::<f64>();
    let sigma = ULPS * f64::EPSILON * energy.abs();
    let bar = 2.0 * (diff - twice).abs() + ROUNDING * sigma / STEP.powi(3);
    let off = (sum - diff).abs();
    eprintln!(
        "(c): ⟨ẋ, Ë⟩ {sum:.12e}, third difference {diff:.12e} at h₃ {STEP:e} ({twice:.12e} at \
         2h₃), off {off:.1e} against the bar {bar:.1e}"
    );
    assert!(
        off <= bar,
        "⟨ẋ, Ë⟩ is {off:e} off the third difference, past its bar {bar:e}"
    );
}

/// Writes `tests/data/nevpt2_qd_second_device_fd.json` (`fd::command(TEST)`):
/// check (a)'s five-point difference of `sc_effective_hamiltonian_hvp`'s
/// contracted tangent along the curve and check (c)'s nine-point third
/// difference of E[W] along ẋ, with E[W] and the contracted tangent at the
/// point their guard (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed").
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
    let (c, at) = load(CASE);
    let w = weight(at.n);
    let contraction = direction(TAKEN.seed, &at);
    let [u, a] = TAKEN.directions.map(|s| direction(s, &at));
    // Ė at x(s) = x + s ẋ + s²/2 ẍ along x′(s) = ẋ + s ẍ.
    let tangent_at = |s: f64| -> f64 {
        let p = at.moved(&u, s).moved(&a, 0.5 * s * s);
        let d = u.moved(&a, s);
        let (_, product, _) = bars(&budget, &gpu, &c, (&p, &w), &Call::Tangent(&d));
        terms(&product, &contraction).iter().sum()
    };
    let started = Instant::now();
    let value = tangent_at(0.0);
    eprintln!(
        "one first tangent in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let five = |h: f64| -> f64 { FIRST_5.accumulate(h, |k| [tangent_at(f64::from(k) * h)])[0] };
    for h in (0..8).map(|k| 2.0_f64.powi(-12 - k)) {
        eprintln!("(a): the difference at {h:e}: {:.12e}", five(h));
    }
    let one = five(TAKEN.h);
    let energy = functional(&forward(&budget, &gpu, &c, &at), &w);
    let mut cases = BTreeMap::new();
    cases.insert(
        "tangent".to_owned(),
        fd::Case {
            value: vec![energy, value],
            difference: vec![vec![one]],
        },
    );
    let e = |t: f64| functional(&forward(&budget, &gpu, &c, &at.moved(&u, t)), &w);
    let nine = |h: f64| -> f64 {
        // THIRD_9's weights in paired antisymmetric sums, descending: kept.
        let f: Vec<f64> = [4.0, 3.0, 2.0, 1.0, -1.0, -2.0, -3.0, -4.0]
            .iter()
            .map(|t| e(t * h))
            .collect();
        (7.0 * (f[0] - f[7]) - 72.0 * (f[1] - f[6]) + 338.0 * (f[2] - f[5]) - 488.0 * (f[3] - f[4]))
            / (240.0 * h * h * h)
    };
    for h3 in (0..9).map(|k| 2.0_f64.powi(-10 - k)) {
        eprintln!("(c): the third difference at {h3:e}: {:.12e}", nine(h3));
    }
    cases.insert(
        "third".to_owned(),
        fd::Case {
            value: vec![energy],
            difference: vec![vec![nine(STEP), nine(2.0 * STEP)]],
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}
