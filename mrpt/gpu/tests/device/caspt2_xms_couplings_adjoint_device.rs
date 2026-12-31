//! The couplings backwards on GPU 0 (tier 4;
//! `fb_mrpt::caspt2::xms_adjoint::couplings_adjoint`;
//! `docs/caspt2_gradient.md`, "The multistate functional"), over three
//! seeded orthonormal states of CAS(3,3) at N_α = 2, N_β = 1 with a frozen
//! orbital, seeded B blocks and F^I and a seeded W, unsymmetric. Each
//! state's bases are its own classes' at its own RDMs, cut where they are
//! singular, its amplitudes seeded, and both are held.
//!
//! - **The bars** (`the_couplings_bars_are_exact`): ⟨bars, direction⟩ on the
//!   states' vectors, off the orthonormal, on the B blocks and on F^I, each
//!   summed over the three kets, against the five-point difference of
//!   Σ_{I≠J} W_IJ C_IJ rebuilt by `couplings`: quadratic in the vectors, at
//!   most quartic in B and linear in F^I, so the stencil is exact at any
//!   step. The bars start from seeded values, which the call adds onto.
//! - **The amplitudes' seed** (`a_kets_seed_is_its_couplings`): s̄_J at a
//!   coordinate k against Σ_I W_IJ C_IJ at the unit amplitude there, one
//!   coordinate of every class a call, relative to the largest element of
//!   the class's seed, the scale its rounding has: V_k is a contraction over
//!   the class's basis that cancels where it is small. s̄_J·y_J at the
//!   seeded y_J, every coordinate at once, against the same sum, relative to
//!   its terms' magnitudes.
//! - **Its share over the dropped modes** (`a_kets_seed_turns_with_its_bases`):
//!   the couplings are linear in a class's U, so at V_n Θ in its place, V_n
//!   two seeded columns of a span and Θ seeded, Σ_I W_IJ C_IJ is Θ against
//!   the seed's `dropped`, each class's, relative to its terms' magnitudes.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::stencil::FIRST_5;
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Budget, Kind, Layout as Scratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, syevd_lwork};
use fb_mrpt::caspt2::xms_adjoint::{
    KetCouplings, KetCouplingsBars, KetSeed, couplings_adjoint, couplings_adjoint_scratch,
};
use fb_mrpt::caspt2::{Inputs, Shift, Solution, Span, couplings, couplings_scratch};
use fb_mrpt::class::Class;
use fb_mrpt::integrals::MoBlocks;

use crate::caspt2_classes_adjoint_device::{
    COUNTS, N_MO, OnCard, Point, basis, dm4f, point, solved,
};
use crate::caspt2_fixture::{device, largest_basis, ledger, rdms, read, strings};

/// The bars against the exact difference, relative.
const EXACT: f64 = 1e-10;
/// The seed against the couplings, relative.
const SEED: f64 = 1e-12;
/// The states.
const ROOTS: usize = 3;
/// N_α and N_β.
const ELECTRONS: (usize, usize) = (2, 1);
/// Coordinates of each class the seed is read at, drawn.
const DRAWS: usize = 4;

/// `a · b`, every element.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `a + t b`.
fn along(a: &[f64], t: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + t * y).collect()
}

/// What the couplings are functions of beside the held solves, or a
/// direction or a bar of each: the states' vectors side by side, B_aa, B_ca,
/// B_va, B_cv and B_vc, and F^I.
type At = [Vec<f64>; 7];

/// The seeded states on the card.
struct Card<'a> {
    budget: &'a Budget<'a>,
    gpu: &'a GpuResources,
    alpha: &'a DeviceStringSet<'a>,
    beta: &'a DeviceStringSet<'a>,
    /// The seeded state [`point`] made, whose energies and f every frame
    /// takes and no coupling reads.
    base: Point,
    at: At,
    weights: Vec<f64>,
    solutions: Vec<Solution>,
}

/// [`point`]'s state with `at`'s vector `ci`, blocks and F^I.
fn state(base: &Point, at: &At, ci: &[f64]) -> Point {
    let mut p = base.clone();
    [p[0], p[1], p[2]] = rdms(COUNTS.act, ELECTRONS, ci);
    p[4] = vec![dot(&p[3], &p[0])];
    for (k, x) in at[1..6].iter().enumerate() {
        p[7 + k].clone_from(x);
    }
    p[12] = dm4f(COUNTS.act, ci, &p[3]);
    p[13].clone_from(&at[6]);
    p
}

impl Card<'_> {
    /// Σ_{I≠J} W_IJ C_IJ's terms at `at` and the solves `of`, ket by ket,
    /// each class's.
    fn couplings(&self, at: &At, of: &[Solution]) -> Vec<Vec<[f64; 8]>> {
        let (gpu, budget) = (self.gpu, self.budget);
        let n_det = at[0].len() / ROOTS;
        let frame = OnCard::new(budget, gpu, &with(&self.base, at));
        let frame = frame.inputs();
        let vectors = device(budget, gpu.stream(), &at[0]);
        let lwork = syevd_lwork(1..=largest_basis(COUNTS.act), |k| gpu.syevd_lwork(k)).unwrap();
        let (len, pinned) = couplings_scratch(&frame.space, n_det, Parity::None, lwork).unwrap();
        let mut work = budget.device::<f64>(0, len);
        let mut host = Some(budget.pinned::<f64>(0, pinned));
        let mut info = budget.device::<i32>(0, 1);
        let mut host_info = Some(budget.pinned::<i32>(0, 1));
        let vector = |k: usize| part(&vectors, k * n_det, n_det);
        (of.iter().enumerate())
            .map(|(j, solution)| {
                (0..ROOTS)
                    .filter(|&i| i != j)
                    .map(|i| {
                        couplings(
                            gpu,
                            &frame,
                            ((self.alpha, self.beta), Parity::None),
                            (&vector(i), &vector(j)),
                            solution,
                            &mut host,
                            &mut host_info,
                            &mut work,
                            &mut info,
                        )
                        .unwrap()
                        .map(|c| self.weights[i * ROOTS + j] * c)
                    })
                    .collect()
            })
            .collect()
    }

    /// Every ket's bars, less what they started from, and its seed, on a
    /// scratch `more` doubles above the least.
    fn bars(&self, more: usize) -> (At, Vec<KetSeed>) {
        let (gpu, budget, stream) = (self.gpu, self.budget, self.gpu.stream());
        let n_det = self.at[0].len() / ROOTS;
        let frame = OnCard::new(budget, gpu, &with(&self.base, &self.at));
        let frame: Inputs<'_> = frame.inputs();
        let vectors = device(budget, stream, &self.at[0]);
        let (len, pinned) = couplings_adjoint_scratch(&frame.space, n_det, Parity::None).unwrap();
        let mut work = budget.device::<f64>(0, len + more);
        let mut host = Some(budget.pinned::<f64>(0, pinned + more));
        let mut seeded = Seeded::splitmix64(3527);
        let start = self.at.each_ref().map(|x| seeded.uniform(x.len()));
        let [mut rotated, aa, ca, va, cv, vc, mut inactive] =
            start.each_ref().map(|x| device(budget, stream, x));
        let mut slabs = MoBlocks { aa, ca, va, cv, vc };
        let seeds = (0..ROOTS)
            .map(|ket| {
                couplings_adjoint(
                    gpu,
                    &KetCouplings {
                        frame: &frame,
                        alpha: self.alpha,
                        beta: self.beta,
                        parity: Parity::None,
                        rotated: part(&vectors, 0, vectors.len()),
                        weights: &self.weights,
                        ket,
                        solution: &self.solutions[ket],
                    },
                    KetCouplingsBars {
                        rotated: &mut rotated,
                        inactive: &mut inactive,
                    },
                    &mut slabs,
                    &mut host,
                    &mut work,
                )
                .unwrap()
            })
            .collect();
        assert!(host.is_some(), "the host end is home");
        let MoBlocks { aa, ca, va, cv, vc } = slabs;
        let got = [rotated, aa, ca, va, cv, vc, inactive];
        let mut out = got.map(|d| read(budget, stream, &d));
        for (x, start) in out.iter_mut().zip(&start) {
            *x = along(x, -1.0, start);
        }
        (out, seeds)
    }
}

/// [`point`]'s state with `at`'s blocks and F^I: the couplings' frame, whose
/// RDMs are not read.
fn with(base: &Point, at: &At) -> Point {
    let mut p = base.clone();
    for (k, x) in at[1..6].iter().enumerate() {
        p[7 + k].clone_from(x);
    }
    p[13].clone_from(&at[6]);
    p
}

/// `point`'s bases for each class, at the seeded amplitudes, as a solve
/// reports them.
fn solution(budget: &Budget<'_>, gpu: &GpuResources, p: &Point, seeded: &mut Seeded) -> Solution {
    let card = OnCard::new(budget, gpu, p);
    let mut at = 0;
    let classes: Vec<_> = (fb_mrpt::caspt2::CLASSES.iter())
        .map(|&class| {
            let (mut s, _) = solved(budget, gpu, class, &card.inputs());
            s.at = at;
            at += s.len;
            s
        })
        .collect();
    let zeros = vec![0.0; at];
    Solution {
        shift: Shift::None,
        classes,
        amplitudes: seeded.uniform(at),
        denominators: zeros.clone(),
        rhs: zeros,
        metrics: vec![vec![]; 8],
        e_shift: 0.0,
        e2: 0.0,
        norm: 0.0,
        iterations: 0,
        residual: 0.0,
        least_denominator: f64::INFINITY,
    }
}

/// Runs `check` over the seeded states.
fn over_the_states(check: impl FnOnce(&Card<'_>, &mut Seeded)) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let n = COUNTS.act;
    let mut seeded = Seeded::splitmix64(7253);
    let sets = [ELECTRONS.0, ELECTRONS.1].map(|k| StringSet::new(n, k).unwrap());
    let n_det = sets[0].count() * sets[1].count();
    let mut tables = Scratch::new();
    let spans = [0, 1].map(|k| tables.span(DeviceStringSet::staging_len(&sets[k])));
    let held = ledger();
    held.budget("tables")
        .scratch(0, Kind::Device, tables.bytes());
    held.finish(&["tables"], &[vec![]]).unwrap();
    let lease = held.lease("tables");
    let ledger = ledger();
    let budget = ledger.budget("t");
    let [alpha, beta] = spans.map(|span| lease.device(0, span));
    let alpha = strings(&budget, gpu.stream(), alpha, &sets[0]);
    let beta = strings(&budget, gpu.stream(), beta, &sets[1]);
    let base = point(&mut seeded);
    let vectors = seeded.orthogonal(n_det)[..ROOTS * n_det].to_vec();
    let [aa, ca, va, cv, vc] = [7, 8, 9, 10, 11].map(|k| base[k].clone());
    let at = [vectors, aa, ca, va, cv, vc, base[13].clone()];
    let solutions = (at[0].chunks(n_det))
        .map(|ci| solution(&budget, &gpu, &state(&base, &at, ci), &mut seeded))
        .collect();
    let card = Card {
        budget: &budget,
        gpu: &gpu,
        alpha: &alpha,
        beta: &beta,
        weights: seeded.uniform(ROOTS * ROOTS),
        base,
        at,
        solutions,
    };
    check(&card, &mut seeded);
}

/// The sum of every term.
fn total(terms: &[Vec<[f64; 8]>]) -> f64 {
    terms.iter().flatten().flatten().sum()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_couplings_bars_are_exact() {
    over_the_states(|card, seeded| {
        // The least scratch, a batch of one and a tile of one, and room for
        // more of each.
        let got = [0, 1 << 16].map(|more| card.bars(more).0);
        let direction = card.at.each_ref().map(|x| seeded.uniform(x.len()));
        for (what, moved) in [("the vectors", 0..1), ("B", 1..6), ("F^I", 6..7)] {
            let h = 0.5;
            let want = FIRST_5.accumulate(h, |s| {
                let mut at = card.at.clone();
                for k in moved.clone() {
                    at[k] = along(&at[k], f64::from(s) * h, &direction[k]);
                }
                [total(&card.couplings(&at, &card.solutions))]
            })[0];
            for (bars, room) in got.iter().zip(["the least", "more"]) {
                let bar: f64 = moved.clone().map(|k| dot(&bars[k], &direction[k])).sum();
                let miss = ((bar - want) / want).abs();
                println!(
                    "along {what} at {room} scratch: {bar:.8e} against {want:.8e}, {miss:.1e}"
                );
                assert!(
                    miss <= EXACT,
                    "along {what} at {room} scratch: {bar:e} against {want:e}"
                );
            }
        }
        assert_eq!(got[0][6].len(), N_MO * N_MO);
    });
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_kets_seed_is_its_couplings() {
    over_the_states(|card, seeded| {
        let (_, seeds) = card.bars(1 << 16);
        let sum = |terms: &[[f64; 8]], k: usize| terms.iter().map(|c| c[k]).sum::<f64>();
        let whole = card.couplings(&card.at, &card.solutions);
        for ((seed, solution), terms) in seeds.iter().zip(&card.solutions).zip(&whole) {
            for (k, class) in solution.classes.iter().enumerate() {
                let share = class.at..class.at + class.len;
                let (s, y) = (&seed.amplitudes[share.clone()], &solution.amplitudes[share]);
                let (got, want) = (dot(s, y), sum(terms, k));
                let scale: f64 = s.iter().zip(y).map(|(s, y)| (s * y).abs()).sum();
                assert!(
                    (got - want).abs() <= SEED * scale,
                    "{:?}: s̄·y {got:e} against {want:e}",
                    class.class
                );
            }
        }
        let mut worst = 0.0_f64;
        for _ in 0..DRAWS {
            // One coordinate of every class of every ket.
            let draws: Vec<Vec<usize>> = (card.solutions.iter())
                .map(|s| {
                    (s.classes.iter())
                        .map(|c| {
                            let u = 0.5 * (seeded.uniform(1)[0] + 1.0);
                            c.at + ((u * c.len as f64) as usize).min(c.len - 1)
                        })
                        .collect()
                })
                .collect();
            let units: Vec<Solution> = (card.solutions.iter().zip(&draws))
                .map(|(s, draws)| {
                    let mut unit = s.clone();
                    unit.amplitudes.fill(0.0);
                    draws.iter().for_each(|&k| unit.amplitudes[k] = 1.0);
                    unit
                })
                .collect();
            let terms = card.couplings(&card.at, &units);
            for (ket, terms) in terms.iter().enumerate() {
                for (k, class) in units[ket].classes.iter().enumerate() {
                    let share = &seeds[ket].amplitudes[class.at..class.at + class.len];
                    let scale = share.iter().fold(0.0_f64, |b, x| b.max(x.abs()));
                    let (got, want) = (seeds[ket].amplitudes[draws[ket][k]], sum(terms, k));
                    assert!(
                        (got - want).abs() <= SEED * scale,
                        "{:?} at ket {ket}: s̄ {got:e} against {want:e}, of {scale:e}",
                        class.class
                    );
                    worst = worst.max((got - want).abs() / scale.max(f64::MIN_POSITIVE));
                }
            }
        }
        println!("s̄ off the couplings at a unit amplitude by {worst:.1e} at the most");
    });
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_kets_seed_turns_with_its_bases() {
    const DROPPED: usize = 2;
    over_the_states(|card, seeded| {
        let mut turned = card.solutions.clone();
        let mut thetas = Vec::new();
        let mut solutions = card.solutions.clone();
        for (solution, turned) in solutions.iter_mut().zip(&mut turned) {
            for (class, turned) in solution.classes.iter_mut().zip(&mut turned.classes) {
                if class.class == Class::Sijrs || class.len == 0 {
                    continue;
                }
                let d = basis(class.class);
                let m = class.u.len() / d;
                let v = seeded.uniform(d * (DROPPED + m));
                let theta = seeded.uniform(DROPPED * m);
                turned.u = (0..d * m)
                    .map(|k| {
                        let (l, x) = (k / d, k % d);
                        (0..DROPPED)
                            .map(|n| v[n * d + x] * theta[l * DROPPED + n])
                            .sum()
                    })
                    .collect();
                class.span = Some(Span {
                    dropped: DROPPED,
                    sigma: vec![1.0; DROPPED + m],
                    v,
                });
                thetas.push(theta);
            }
        }
        let terms = card.couplings(&card.at, &turned);
        let spanned = Card {
            solutions,
            weights: card.weights.clone(),
            base: card.base.clone(),
            at: card.at.clone(),
            ..*card
        };
        let mut thetas = thetas.iter();
        let mut worst = 0.0_f64;
        for ((seed, solution), terms) in spanned
            .bars(1 << 16)
            .1
            .iter()
            .zip(&spanned.solutions)
            .zip(&terms)
        {
            let mut from = &seed.dropped[..];
            for (k, class) in solution.classes.iter().enumerate() {
                if class.span.is_none() {
                    continue;
                }
                let theta = thetas.next().unwrap();
                let (own, rest) = from.split_at(theta.len());
                from = rest;
                let want: f64 = terms.iter().map(|c| c[k]).sum();
                let scale: f64 = own.iter().zip(theta).map(|(a, b)| (a * b).abs()).sum();
                let miss = (dot(own, theta) - want).abs() / scale;
                assert!(miss <= SEED, "{:?}: off {want:e} by {miss:e}", class.class);
                worst = worst.max(miss);
            }
            assert!(from.is_empty(), "every span's share, and no more");
        }
        println!("the seed over the dropped modes off the couplings by {worst:.1e} at the most");
    });
}
