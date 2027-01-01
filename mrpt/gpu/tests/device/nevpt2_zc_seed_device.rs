//! Φ = ⟨f̄ + z^c, f(h, B, γ)⟩ of a seeded f̄ on GPU 0 (tier 4;
//! `docs/caspt2_gradient.md`, "f̄, z^c and Φ"), through
//! `fb_mrpt::nevpt2::zc`'s `add_seed_source`, `multipliers` and `adjoint`,
//! at seeded random h, B and roots over three core, three active and three
//! virtual orbitals, at one root and at two of unequal weights. h is then
//! shifted so that f, `caspt2::fock`'s at the roots' γ, is diagonal in the
//! core and in the virtuals; its other blocks are full, and so is f̄.
//!
//! - **The adjoint against differences**
//!   (`the_adjoint_at_a_seed_and_z_c_is_the_difference_of_phi`):
//!   ⟨h̄, ḣ⟩ + ⟨Λ, Ḃ⟩ + Σ_r y^c_r·ċ_r along a seeded direction against the
//!   five-point difference of Φ at fixed z, within 1e-8 of the sum of the
//!   three terms' magnitudes; and Φ is Σ z f within 1e-12 of Σ |z f|, two
//!   orders of one sum.
//! - **Stationarity**
//!   (`with_the_seeds_share_every_inactive_pair_is_stationary`): h̄₀ and Λ₀
//!   seeded, the functional ⟨h̄₀, h⟩ + ⟨Λ₀, B⟩ + ⟨f̄, f⟩ + ⟨z^c, f⟩, z^c
//!   from A of the first two with the seed's share added. A of the summed
//!   bars vanishes at every inactive pair, and so does the functional's
//!   difference along one seeded rotation over every inactive pair at
//!   once, each within 1e-8 of A₀'s own size. The control divides A₀
//!   alone: both are then past 1e-3 of it.
//!
//! Along either line Φ is a polynomial of degree four at most, so the
//! stencil at a step of 1/4 is exact but for rounding, a few hundred unit
//! roundoffs of the terms: 1e-8 leaves four orders
//! (`docs/caspt2_gradient.md`, "The bars").

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::caspt2::{Space, fock, fock_host_len, fock_scratch};
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::zc::{add_seed_source, adjoint, adjoint_scratch, multipliers};

use crate::caspt2_fixture::{ledger, strings};

/// The adjoint against the difference, and the stationarity.
const DIFFERENCE: f64 = 1e-8;
/// Φ against Σ z f.
const SAME: f64 = 1e-12;
/// The stencil's step.
const STEP: f64 = 0.25;
/// The active electrons, α and β.
const ELECTRONS: (usize, usize) = (2, 1);
const COUNTS: Counts = Counts {
    aux: 7,
    core: 3,
    act: 3,
    virt: 3,
};

const F: Functional = Functional {
    counts: COUNTS,
    frozen: 0,
    electrons: ELECTRONS.0 + ELECTRONS.1,
    tile_bytes: TILE_BYTES,
};

/// (h, B, the roots side by side), or a direction of them, or their bars:
/// h `n_mo²`, B `[p][q][Q]`, symmetric in its pair.
#[derive(Clone)]
struct Point {
    h: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
}

impl Point {
    fn seeded(rng: &mut Seeded, roots: usize) -> Self {
        let (m, q) = (F.n_mo(), COUNTS.aux);
        let rows: Vec<Vec<f64>> = (0..q).map(|_| rng.symmetric(m)).collect();
        Self {
            h: rng.symmetric(m),
            b: (0..m * m * q).map(|k| rows[k % q][k / q]).collect(),
            c: rng.uniform(roots * 9),
        }
    }

    /// `self + t d`.
    fn moved(&self, t: f64, d: &Self) -> Self {
        let along = |x: &[f64], d: &[f64]| x.iter().zip(d).map(|(x, d)| x + t * d).collect();
        Self {
            h: along(&self.h, &d.h),
            b: along(&self.b, &d.b),
            c: along(&self.c, &d.c),
        }
    }

    /// The integrals at the orbitals C (1 + t κ), κ_pq at `p + n_mo q`.
    fn turned(&self, t: f64, kappa: &[f64]) -> Self {
        let (m, q) = (F.n_mo(), COUNTS.aux);
        let mut u: Vec<f64> = kappa.iter().map(|k| t * k).collect();
        (0..m).for_each(|p| u[p * (m + 1)] += 1.0);
        let mut b = vec![0.0; self.b.len()];
        for l in 0..q {
            let row: Vec<f64> = (0..m * m).map(|k| self.b[k * q + l]).collect();
            for (k, x) in similar(&u, &row).into_iter().enumerate() {
                b[k * q + l] = x;
            }
        }
        Self {
            h: similar(&u, &self.h),
            b,
            c: self.c.clone(),
        }
    }
}

/// `uᵀ x u`, x symmetric, u column-major.
fn similar(u: &[f64], x: &[f64]) -> Vec<f64> {
    let m = F.n_mo();
    let xu: Vec<f64> = (0..m * m)
        .map(|k| (0..m).map(|r| x[k % m + m * r] * u[r + m * (k / m)]).sum())
        .collect();
    (0..m * m)
        .map(|k| {
            (0..m)
                .map(|r| u[r + m * (k % m)] * xu[r + m * (k / m)])
                .sum()
        })
        .collect()
}

/// Adds `2 (x x̄ − x̄ x)`, both symmetric, onto `a` at `p + n_mo q`: ⟨x̄, x⟩'s
/// derivative as x turns with C (1 + κ), along κ_pq = −κ_qp.
fn turning(x: &[f64], bar: &[f64], a: &mut [f64]) {
    let m = F.n_mo();
    for (k, a) in a.iter_mut().enumerate() {
        let (p, q) = (k % m, k / m);
        *a += (0..m)
            .map(|r| 2.0 * (x[p + m * r] * bar[r + m * q] - bar[p + m * r] * x[r + m * q]))
            .sum::<f64>();
    }
}

/// A of `bars`' h̄ and Λ at `at`'s h and B.
fn source(at: &Point, bars: &Point) -> Vec<f64> {
    let (m, q) = (F.n_mo(), COUNTS.aux);
    let mut a = vec![0.0; m * m];
    turning(&at.h, &bars.h, &mut a);
    let row = |b: &[f64], l: usize| -> Vec<f64> { (0..m * m).map(|k| b[k * q + l]).collect() };
    for l in 0..q {
        turning(&row(&at.b, l), &row(&bars.b, l), &mut a);
    }
    a
}

/// Whether orbitals `p` ≠ `q` are both core or both virtual.
fn inactive(p: usize, q: usize) -> bool {
    let (nc, v0) = (COUNTS.core, COUNTS.core + COUNTS.act);
    p != q && ((p < nc && q < nc) || (p >= v0 && q >= v0))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// f at `at`, by `caspt2::fock` from the roots' γ by `rdm::rdm12`.
fn fock_at(weights: &[f64], at: &Point) -> Vec<f64> {
    on_card(|card| {
        let (m, a) = (F.n_mo(), COUNTS.act);
        let budget = card.budget;
        let stream = card.gpu.stream();
        let [h, b, c] = [&at.h, &at.b, &at.c].map(|x| upload(budget, 0, stream, x).unwrap());
        let mut gamma = budget.device::<f64>(0, a * a);
        let mut gamma2 = budget.device::<f64>(0, a.pow(4));
        let mut scratch = budget.device::<f64>(0, rdm::scratch_len(a, at.c.len() / weights.len()));
        rdm::rdm12(
            card.gpu,
            card.sets,
            CiLayout::Full,
            weights,
            &c,
            &mut gamma,
            &mut gamma2,
            &mut scratch,
        )
        .unwrap();
        let gamma = download(budget, 0, stream, &gamma).unwrap();
        let space = Space {
            counts: COUNTS,
            frozen: 0,
        };
        let mut f = budget.device::<f64>(0, m * m);
        let mut scratch = budget.device::<f64>(0, fock_scratch(&space, m));
        let host = budget.pinned::<f64>(0, fock_host_len(&space));
        let sent = fock(card.gpu, &space, &h, &b, &gamma, host, &mut f, &mut scratch);
        drop(sent.unwrap().sync().unwrap());
        download(budget, 0, stream, &f).unwrap()
    })
}

/// `a` with the seed's share added, by `add_seed_source`.
fn with_share(f: &[f64], seed: &[f64], a: &[f64]) -> Vec<f64> {
    on_card(|card| {
        let stream = card.gpu.stream();
        let [f, seed, mut a] = [f, seed, a].map(|x| upload(card.budget, 0, stream, x).unwrap());
        let mut scratch = card.budget.device::<f64>(0, F.n_mo().pow(2));
        add_seed_source(card.gpu, &F, &f, &seed, &mut a, &mut scratch).unwrap();
        download(card.budget, 0, stream, &a).unwrap()
    })
}

/// Φ = ⟨z, f⟩ at `at` and its adjoints, `zc::adjoint`'s.
fn phi(weights: &[f64], at: &Point, z: &[f64]) -> (f64, Point) {
    let set = [ELECTRONS.0, ELECTRONS.1].map(|k| StringSet::new(COUNTS.act, k).unwrap());
    on_card(|card| {
        let budget = card.budget;
        let stream = card.gpu.stream();
        let mut layout = Layout::new();
        let spans = SigmaSpans::new(&mut layout, &set[0], &set[1]).unwrap();
        let (device, pinned, work) = adjoint_scratch(&F, weights.len(), &spans);
        let tables = ledger();
        tables
            .budget("sigma")
            .scratch(0, Kind::Device, layout.bytes());
        tables.finish(&["sigma"], &[vec![]]).unwrap();
        let lease = tables.lease("sigma");
        let mut sigma = spans.carve(&lease, 0);
        let [h, b, c, z] =
            [&at.h[..], &at.b, &at.c, z].map(|x| upload(budget, 0, stream, x).unwrap());
        let [mut h_bar, mut lambda, mut y] =
            [&at.h, &at.b, &at.c].map(|x| upload(budget, 0, stream, &vec![0.0; x.len()]).unwrap());
        let mut w_act = budget.device::<f64>(0, COUNTS.act.pow(2));
        let mut scratch = budget.device::<f64>(0, device);
        let phi = adjoint(
            card.gpu,
            &F,
            (part(&h, 0, at.h.len()), part(&b, 0, at.b.len())),
            (&mut sigma, card.sets),
            (weights, part(&c, 0, at.c.len())),
            part(&z, 0, at.h.len()),
            (&mut h_bar, &mut lambda, &mut y, &mut w_act),
            (
                &mut Some(budget.pinned::<f64>(0, pinned)),
                &mut vec![0.0; work],
            ),
            &mut scratch,
        )
        .unwrap();
        let [h, b, c] = [&h_bar, &lambda, &y].map(|x| download(budget, 0, stream, x).unwrap());
        (phi, Point { h, b, c })
    })
}

/// GPU 0, a budget over it and the strings there.
struct Card<'c> {
    gpu: &'c GpuResources,
    budget: &'c fb_core_gpu::budget::Budget<'c>,
    sets: (&'c DeviceStringSet<'c>, &'c DeviceStringSet<'c>),
}

fn on_card<T>(run: impl FnOnce(&Card<'_>) -> T) -> T {
    let heap = ledger();
    let budget = heap.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let sets = [ELECTRONS.0, ELECTRONS.1].map(|k| StringSet::new(COUNTS.act, k).unwrap());
    let mut layout = Layout::new();
    let spans = (sets.each_ref()).map(|set| layout.span(DeviceStringSet::staging_len(set)));
    let tables = ledger();
    tables
        .budget("strings")
        .scratch(0, Kind::Device, layout.bytes());
    tables.finish(&["strings"], &[vec![]]).unwrap();
    let lease = tables.lease("strings");
    let [alpha, beta] = spans.map(|span| lease.device(0, span));
    let alpha = strings(&budget, gpu.stream(), alpha, &sets[0]);
    let beta = strings(&budget, gpu.stream(), beta, &sets[1]);
    run(&Card {
        gpu: &gpu,
        budget: &budget,
        sets: (&alpha, &beta),
    })
}

/// The case at `weights`: the point, h shifted so f's core and virtual
/// blocks are diagonal half a hartree apart; that f; f̄; h̄₀ and Λ₀ (its c
/// unread) and their A.
struct Case {
    at: Point,
    f: Vec<f64>,
    seed: Vec<f64>,
    blocks: Point,
    a: Vec<f64>,
}

fn case(weights: &[f64], rng: &mut Seeded) -> Case {
    let m = F.n_mo();
    let mut at = Point::seeded(rng, weights.len());
    let f = fock_at(weights, &at);
    for p in 0..m {
        for q in 0..m {
            if inactive(p, q) {
                at.h[p + m * q] -= f[p + m * q];
            }
        }
        at.h[p * (m + 1)] += 0.5 * p as f64 - f[p * (m + 1)];
    }
    let f = fock_at(weights, &at);
    let blocks = Point::seeded(rng, weights.len());
    let a = source(&at, &blocks);
    Case {
        f,
        seed: rng.symmetric(m),
        blocks,
        a,
        at,
    }
}

impl Case {
    /// z^c out of `a`.
    fn z_c(&self, a: &[f64]) -> Vec<f64> {
        let m = F.n_mo();
        let epsilon: Vec<f64> = (0..m).map(|p| self.f[p * (m + 1)]).collect();
        let mut z = vec![0.0; m * m];
        multipliers(&F, a, &epsilon, &mut z).unwrap();
        z
    }
}

const WEIGHTS: [&[f64]; 2] = [&[1.0], &[0.6, 0.4]];

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_adjoint_at_a_seed_and_z_c_is_the_difference_of_phi() {
    let mut rng = Seeded::splitmix64(7250);
    for weights in WEIGHTS {
        let case = case(weights, &mut rng);
        let z_c = case.z_c(&with_share(&case.f, &case.seed, &case.a));
        let z: Vec<f64> = z_c.iter().zip(&case.seed).map(|(a, b)| a + b).collect();
        let (value, bars) = phi(weights, &case.at, &z);
        let size: f64 = z.iter().zip(&case.f).map(|(z, f)| (z * f).abs()).sum();
        let off = (value - dot(&z, &case.f)).abs() / size;
        assert!(off <= SAME, "{weights:?}: Φ is off Σ z f by {off:e}");

        let d = Point::seeded(&mut rng, weights.len());
        let terms = [dot(&bars.h, &d.h), dot(&bars.b, &d.b), dot(&bars.c, &d.c)];
        let difference = FIRST_5.accumulate(STEP, |k| {
            [phi(weights, &case.at.moved(f64::from(k) * STEP, &d), &z).0]
        });
        let size: f64 = terms.iter().map(|t| t.abs()).sum();
        let off = (terms.iter().sum::<f64>() - difference[0]).abs() / size;
        println!("{weights:?}: terms {terms:?}, the difference off by {off:.2e}");
        assert!(off <= DIFFERENCE, "{weights:?}: off by {off:e}");
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn with_the_seeds_share_every_inactive_pair_is_stationary() {
    let m = F.n_mo();
    let mut rng = Seeded::splitmix64(7251);
    for weights in WEIGHTS {
        let case = case(weights, &mut rng);
        let upper = rng.symmetric(m);
        let kappa: Vec<f64> = (0..m * m)
            .map(|k| match (k % m, k / m) {
                (p, q) if inactive(p, q) => upper[k] * if p > q { 1.0 } else { -1.0 },
                _ => 0.0,
            })
            .collect();
        let whole = with_share(&case.f, &case.seed, &case.a);
        for (a, shared) in [(&whole, true), (&case.a, false)] {
            let z: Vec<f64> = (case.z_c(a).iter().zip(&case.seed))
                .map(|(a, b)| a + b)
                .collect();
            let (_, of_phi) = phi(weights, &case.at, &z);
            let summed = case.blocks.moved(1.0, &of_phi);
            let left = source(&case.at, &summed);
            let left = (0..m * m)
                .filter(|k| inactive(k % m, k / m))
                .fold(0.0_f64, |w, k| w.max(left[k].abs()))
                / max_abs(&case.a);
            let slope = FIRST_5.accumulate(STEP, |k| {
                let at = case.at.turned(f64::from(k) * STEP, &kappa);
                let blocks = dot(&case.blocks.h, &at.h) + dot(&case.blocks.b, &at.b);
                [blocks + phi(weights, &at, &z).0]
            });
            let size: f64 = (case.a.iter().zip(&kappa))
                .map(|(a, k)| (a * k).abs())
                .sum();
            let slope = slope[0].abs() / size;
            println!("{weights:?}, share {shared}: A left {left:.2e}, slope {slope:.2e}");
            if shared {
                assert!(
                    left <= DIFFERENCE && slope <= DIFFERENCE,
                    "{weights:?}: A left {left:e}, the slope {slope:e}"
                );
            } else {
                assert!(
                    left > 1e-3 && slope > 1e-3,
                    "{weights:?}: the control is stationary: {left:e}, {slope:e}"
                );
            }
        }
    }
}
