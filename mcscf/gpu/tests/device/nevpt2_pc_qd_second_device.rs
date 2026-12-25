//! `fb_mcscf::nevpt2::qd_second::pc_effective_hamiltonian_second` on GPU 0
//! (tier 4), on `qd_nevpt2/`'s `h8_ring_sto3g_sa3_polished`
//! (`mcscf/gpu/tests/data/README.md`, "`qd_nevpt2/`"), three roots, at a
//! seeded random symmetric W, tr W ≠ 1 so Sijrs's share at tr W is held.
//! Each ket's base walks are `pc_adjoint::class_couplings_walk`'s at the
//! point, its bras beside it, its report on and its matrices kept.
//!
//! - **Check (a), against the difference of the pair walk's tangent**: Ë
//!   along the curve x + s ẋ + s²/2 ẍ, contracted with a seeded random
//!   direction over every bar, the transition bars those handed to the
//!   callback, and Λ, against the committed five-point central difference
//!   in s of `qd_hvp`'s `pc_effective_hamiltonian_hvp` at x(s) along x′(s)
//!   = ẋ + s ẍ, contracted the same way
//!   (`tests/data/nevpt2_pc_qd_second_device_fd.json`, the generator
//!   below), within 1e-7 of the contraction's largest term plus ε / kept of
//!   it, kept the least kept eigenvalue over its largest of any ket's
//!   class (`docs/nevpt2_cubic.md`, "The bars").
//!
//! **The floor and the line** are `nevpt2_pc_couplings_second_device.rs`'s
//! raised ones: at 2e-3 every class with a solve is taken at every ket and
//! real modes drop beside the bras, so the kept span's rotation over every
//! bra's rows is in the derivative; ẋ and ẍ are its seeded directions,
//! every input moved and every pair's RDM fields scaled by `RDM_SCALE`, on
//! which each class's dropped count stays put over the ladder. At 1e-10
//! the line lifts Sij's, Sir's, Sr's and Si's null modes through the cut
//! within 2⁻²⁰, so no difference there keeps its rank. The generator
//! asserts every ket's dropped counts constant over the stencil.
//!
//! **The step**: `TAKEN.h` = 2⁻¹⁸, the couplings case's, at which every
//! class's ladder there is flat to its rounding; the generator prints the
//! difference from 2⁻¹³ to 2⁻²⁰. The sum of the base walks' class
//! energies and the contraction of the pair walk's tangent at the point
//! are the guard, within 1e-12.
//!
//! **Backend independence.** Every input, the golden arrays, the mixing
//! rotations, the directions, W and the contraction, is built on the host
//! from fixed seeds; the differenced quantity, the contracted bars, is a
//! gradient no eigenvector's phase or gauge moves.
//!
//! Slow: the line is nineteen walks and more of every class a ket, and the
//! case sits in the nightly with `qd_hvp`'s.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use std::collections::BTreeMap;
use std::time::Instant;

use common::fd;
use common::qd_point::{Bars, OnCard, Point, RDMS, bar_buffers, direction, ledger, load, terms};
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, Stream, part, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download, upload};
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::pc_adjoint::{
    Held, class_couplings_walk, matrices_len, transition_matrices_len,
};
use fb_mcscf::nevpt2::pc_hvp::couplings_hvp_scratch;
use fb_mcscf::nevpt2::qd_hvp::{
    pc_effective_hamiltonian_hvp, pc_effective_hamiltonian_hvp_scratch,
};
use fb_mcscf::nevpt2::qd_second::{
    pc_effective_hamiltonian_second, pc_effective_hamiltonian_second_scratch,
};
use fb_mcscf::nevpt2::sc::{Batch, Class, EnergyInputs};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;

const TEST: &str = "nevpt2_pc_qd_second_device";
/// The case.
const CASE: &str = "h8_ring_sto3g_sa3_polished";
/// Check (a)'s step, the seed of the contraction and the seeds of ẋ and ẍ
/// (`nevpt2_pc_couplings_second_device.rs`'s).
const TAKEN: fd::Taken = fd::Taken {
    h: 3.814_697_265_625e-6,
    seed: 52_320,
    directions: [54_931, 54_932],
};
/// W's seed.
const W_SEED: u64 = 52_321;
/// The scale of every pair's RDM fields along ẋ and ẍ, the couplings
/// case's.
const RDM_SCALE: f64 = 1.5625e-2;
/// The raised floor, which drops real modes beside the bras.
const FLOOR: f64 = 2e-3;
/// ⟨contraction, Ë⟩ against the difference, relative to the largest term,
/// before the kept span's ε / kept.
const BAR: f64 = 1e-7;
/// The guard: the base walks' energies and the contracted tangent at the
/// point.
const GUARD: f64 = 1e-12;
/// The batch every walk takes: the whole extent.
const BATCH: Batch = Batch::Width(0);

/// One state set's bar buffers and their lengths.
type Set = (Vec<DeviceBuf<f64>>, Vec<usize>);
/// Each ordered pair's handed transition dm1, dm2 and dm3 bars, by (ket,
/// bra).
type Handed = BTreeMap<(usize, usize), Vec<Vec<f64>>>;

/// syevd's work at every order up to the largest PC basis.
fn lwork(gpu: &GpuResources, c: &Counts) -> usize {
    let d = c.act.pow(3).max(2 * c.act.pow(2));
    syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap()
}

/// The seeded direction `seed` at `at`, every pair's RDM fields scaled by
/// [`RDM_SCALE`].
fn line(seed: u64, at: &Point) -> Point {
    let mut d = direction(seed, at);
    for i in 0..at.n {
        for j in 0..at.n {
            for k in 0..RDMS.len() {
                for x in &mut d.fields[at.rdm(i, j, k)] {
                    *x *= RDM_SCALE;
                }
            }
        }
    }
    d
}

/// W, seeded and symmetric.
fn weight(n: usize) -> Vec<f64> {
    let a = fd::direction(W_SEED, n * n);
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[(k % n) * n + k / n]))
        .collect()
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
/// pair's transition dm1, dm2 and dm3 from `handed`, the pair (J, I)'s
/// entry's at (J, I).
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
    for (&(ket, bra), got) in handed {
        for (k, bar) in got.iter().enumerate() {
            fields[p.rdm(ket, bra, k)].clone_from(bar);
        }
    }
    let lambda = download(budget, 0, stream, &part(lambda, 0, p.b.len())).unwrap();
    Bars { fields, lambda }
}

/// What the base walks at a point give the check: each ket's class
/// energies' sum, every class's dropped count, ket by ket, and the least
/// kept over every class with a solve.
struct Walked {
    energy: f64,
    dropped: Vec<usize>,
    kept: f64,
}

/// Each ket's base walks at `p` and `w`, laid as
/// `pc_effective_hamiltonian_hvp` and `pc_effective_hamiltonian_second`
/// take them: per ket and class `class_couplings_walk`'s held set, its
/// bras beside it, and the store of the matrices each walk kept. Their
/// bars go onto a set the test drops.
fn bases(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
    w: &[f64],
) -> (Vec<Held>, DeviceBuf<f64>, Walked) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let pairs = card.pairs(p);
    let n = p.n;
    let lens: Vec<usize> = Class::ALL
        .iter()
        .map(|&k| {
            if k == Class::Sijrs {
                0
            } else {
                matrices_len(k, c) + (n - 1) * transition_matrices_len(k, c)
            }
        })
        .collect();
    let per_ket: usize = lens.iter().sum();
    let mut store = budget.device::<f64>(0, (n * per_ket).max(1));
    let plen = c.act.pow(2) + c.act.pow(4) + c.act.pow(6);
    let mut held = Vec::new();
    let mut walked = Walked {
        energy: 0.0,
        dropped: Vec::new(),
        kept: 1.0,
    };
    for j in 0..n {
        let bras: Vec<(&EnergyInputs<'_>, f64)> = (0..n)
            .filter(|&i| i != j)
            .map(|i| (&pairs[j * n + i], w[i * n + j]))
            .collect();
        let mut at = j * per_ket;
        for (&class, &len) in Class::ALL.iter().zip(&lens) {
            if class == Class::Sijrs {
                held.push(Held::default());
                continue;
            }
            let (dev, pinned) =
                couplings_hvp_scratch(class, c, BATCH, lwork(gpu, c), n - 1).unwrap();
            let mut work = budget.device::<f64>(0, dev.max(1));
            let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
            let mut info = budget.device::<i32>(0, 1);
            let mut host_info = Some(budget.pinned::<i32>(0, 1));
            let mut set = bar_buffers(budget, stream, p);
            let (mut e_core, mut e_virt) = (vec![0.0; c.core], vec![0.0; c.virt]);
            let mut lambda = upload(budget, 0, stream, &vec![0.0; p.b.len()]).unwrap();
            let mut pair = upload(budget, 0, stream, &vec![0.0; ((n - 1) * plen).max(1)]).unwrap();
            let mut bars = energy_bars(&mut set, &mut e_core, &mut e_virt);
            let (energy, _, got) = class_couplings_walk(
                gpu,
                class,
                c,
                &card.blocks,
                (&pairs[j * n + j], w[j * n + j]),
                &bras,
                (BATCH, FLOOR),
                None,
                &mut bars,
                &mut part_mut(&mut pair, 0, (n - 1) * plen),
                (&mut lambda, 0),
                (Some(&mut part_mut(&mut store, at, len)), true),
                (&mut host, &mut host_info),
                &mut work,
                &mut info,
            )
            .unwrap();
            walked.energy += energy.energy;
            walked.dropped.push(energy.dropped);
            walked.kept = walked.kept.min(energy.kept);
            held.push(got);
            at += len;
        }
    }
    (held, store, walked)
}

/// Which call [`bars`] makes.
enum Call<'a> {
    /// `pc_effective_hamiltonian_hvp` along the direction.
    Tangent(&'a Point),
    /// `pc_effective_hamiltonian_second` along the line (ẋ, ẍ).
    Second(&'a Point, &'a Point),
}

/// The call at `p` and `w` over the base walks there: its bars and what
/// the base walks gave.
#[allow(
    clippy::too_many_lines,
    reason = "the base walks, the inputs on the card, the two calls and the bars read back"
)]
fn bars(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    (p, w): (&Point, &[f64]),
    call: &Call<'_>,
) -> (Bars, Walked) {
    let stream = gpu.stream();
    let (held, store, walked) = bases(budget, gpu, c, p, w);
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
        Call::Tangent(_) => pc_effective_hamiltonian_hvp_scratch(c, n, BATCH, lwork(gpu, c)),
        Call::Second(..) => pc_effective_hamiltonian_second_scratch(c, n, BATCH, lwork(gpu, c), 0),
    }
    .unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let mut handed: Handed = BTreeMap::new();
    {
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
        let mut keep = |ket: usize, bra: usize, rdms: [Part<'_, f64>; 3]| {
            let got: Vec<Vec<f64>> = rdms
                .iter()
                .map(|r| download(budget, 0, stream, r).unwrap())
                .collect();
            assert!(
                handed.insert((ket, bra), got).is_none(),
                "({ket}, {bra}) twice"
            );
            Ok(())
        };
        let along: Vec<(&MoBlocks<DeviceBuf<f64>>, &[EnergyInputs<'_>])> = cards
            .iter()
            .zip(&dots)
            .map(|(k, d)| (&k.blocks, &d[..]))
            .collect();
        let len = store.len();
        let bases = (&held[..], part(&store, 0, len));
        match call {
            Call::Tangent(_) => pc_effective_hamiltonian_hvp(
                gpu,
                c,
                &card.blocks,
                &pairs,
                w,
                (BATCH, FLOOR),
                bases,
                &along,
                &mut on,
                (std::slice::from_mut(&mut lambda), 0),
                |_, ket, bra, rdms| keep(ket, bra, rdms),
                (&mut host, &mut host_info),
                (&mut work, &mut info),
            ),
            Call::Second(..) => pc_effective_hamiltonian_second(
                gpu,
                c,
                &card.blocks,
                &pairs,
                w,
                (BATCH, FLOOR),
                bases,
                (along[0], along[1]),
                &mut on,
                (&mut part_mut(&mut lambda, 0, p.b.len()), 0),
                keep,
                (&mut host, &mut host_info),
                (&mut work, &mut info),
            ),
        }
        .unwrap();
    }
    let bars = read_back(budget, stream, p, (&sets, &cores, &virts), &handed, &lambda);
    (bars, walked)
}

/// The largest |x| of `xs`.
fn largest(xs: &[f64]) -> f64 {
    xs.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// Slow: the line is nineteen walks and more of every class a ket;
/// `fb-steps`' `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pc_pair_walks_second_tangent_matches_the_difference_of_its_first() {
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
    let [u, a] = TAKEN.directions.map(|s| line(s, &at));
    let reference = fd::read(TEST, &TAKEN, "tangent");
    let (product, walked) = bars(&budget, &gpu, &c, (&at, &w), &Call::Tangent(&u));
    let value: f64 = terms(&product, &contraction).iter().sum();
    fd::guard(TEST, &reference, &[walked.energy, value], GUARD);

    let started = Instant::now();
    let (second, _) = bars(&budget, &gpu, &c, (&at, &w), &Call::Second(&u, &a));
    eprintln!(
        "the second line tangent in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let t = terms(&second, &contraction);
    let (sum, diff) = (t.iter().sum::<f64>(), reference.difference[0][0]);
    let (off, big) = ((sum - diff).abs(), largest(&t));
    let bar = (BAR + f64::EPSILON / walked.kept) * big;
    eprintln!(
        "(a): dropped {:?}, kept {:.1e}, ⟨w, Ë⟩ {sum:.12e}, difference {diff:.12e}, off {off:.1e} \
         of the largest term {big:.1e}, {:.2} of its bar",
        walked.dropped,
        walked.kept,
        off / bar
    );
    assert!(
        off <= bar,
        "Ë is {off:e} off the difference of Ė, past its bar {bar:e}"
    );
}

/// Writes `tests/data/nevpt2_pc_qd_second_device_fd.json`
/// (`fd::command(TEST)`): check (a)'s five-point difference of
/// `pc_effective_hamiltonian_hvp`'s contracted tangent along the curve,
/// with the base walks' energies and the contracted tangent at the point
/// their guard (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"), every ket's dropped counts asserted
/// constant over the stencils.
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
    let [u, a] = TAKEN.directions.map(|s| line(s, &at));
    // Ė at x(s) = x + s ẋ + s²/2 ẍ along x′(s) = ẋ + s ẍ, and the base
    // walks there.
    let tangent_at = |s: f64| -> (f64, Walked) {
        let p = at.moved(&u, s).moved(&a, 0.5 * s * s);
        let d = u.moved(&a, s);
        let (product, walked) = bars(&budget, &gpu, &c, (&p, &w), &Call::Tangent(&d));
        (terms(&product, &contraction).iter().sum(), walked)
    };
    let started = Instant::now();
    let (value, base) = tangent_at(0.0);
    eprintln!(
        "one first tangent in {:.2} s, dropped {:?}, kept {:.1e}",
        started.elapsed().as_secs_f64(),
        base.dropped,
        base.kept
    );
    let five = |h: f64| -> f64 {
        let f: Vec<f64> = [-2.0, -1.0, 1.0, 2.0]
            .iter()
            .map(|t| {
                let (v, walked) = tangent_at(t * h);
                assert_eq!(
                    walked.dropped,
                    base.dropped,
                    "the cut's dropped counts move at s = {:e}",
                    t * h
                );
                v
            })
            .collect();
        (f[0] - 8.0 * f[1] + 8.0 * f[2] - f[3]) / (12.0 * h)
    };
    for e in 13..=20 {
        eprintln!(
            "(a): the difference at 2^-{e}: {:.12e}",
            five(0.5_f64.powi(e))
        );
    }
    let mut cases = BTreeMap::new();
    cases.insert(
        "tangent".to_owned(),
        fd::Case {
            value: vec![base.energy, value],
            difference: vec![vec![five(TAKEN.h)]],
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}
