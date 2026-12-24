//! The first-order amplitudes (#6094) against the four-point difference of
//! `fb_dlpno_mp2::residual::solve`, over the seeded random equations of
//! `../mp2/tests/residual.rs`: couplings in ±0.05, PNO energies in (0.5, 3),
//! `F_ii` in (−1.5, −0.5), a subset of the pairs, spaces of random sizes.
//! Every input moves at once.
//!
//! A displaced virtual Fock block is no diagonal: each pair's equations are
//! solved in the PNOs that diagonalize its own, and its amplitudes carried
//! back.
//!
//! The bar, by the issue: [`BAR`], 1e-6 of the largest element. The
//! denominators are 2 at least and the displacements at [`STEP`] below 1e-3,
//! so the stencil truncates at 1e-12; both solves stop at [`TOLERANCE`],
//! which over the step is 1e-10.

use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::residual::{Equations, Pair, Partner, Solver, residual, solve};
use fb_dlpno_mp2_gradient::residual::partials;
use fb_dlpno_mp2_hessian::amplitudes::{
    EquationsTangent, PairTangent, energy_tangent, right_hand_side, solve_tangent,
};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-6;
const STEP: f64 = 1e-3;
const TOLERANCE: f64 = 1e-13;
const CASES: usize = 100;

/// A random `n × n` orthogonal matrix: the eigenvectors of a random
/// symmetric one.
fn orthogonal(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let mut a: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
    symmetrize(&mut a, n);
    eigh(&a, n).expect("eigh converges").1
}

fn symmetrize(a: &mut [f64], n: usize) {
    for j in 0..n {
        for i in 0..j {
            a[i + j * n] = a[j + i * n];
        }
    }
}

/// Random equations over `n_occ` LMOs in an `n`-dimensional space: every
/// diagonal pair, each off-diagonal one kept with probability `keep`, each
/// pair's `n_ij` uniform in `1..=n`; and each pair's PNOs in the space.
fn equations(
    rng: &mut XorShiftRng,
    n_occ: usize,
    n: usize,
    keep: f64,
) -> (Equations, Vec<Vec<f64>>) {
    let mut fock = vec![0.0; n_occ * n_occ];
    for j in 0..n_occ {
        for i in 0..n_occ {
            fock[i + j * n_occ] = if i == j {
                rng.random_range(-1.5..-0.5)
            } else {
                rng.random_range(-0.05..0.05)
            };
        }
    }
    symmetrize(&mut fock, n_occ);
    let mut index = vec![None; n_occ * n_occ];
    let mut spaces = Vec::new();
    let mut pairs = Vec::new();
    for j in 0..n_occ {
        for i in 0..=j {
            if i != j && rng.random_range(0.0..1.0) >= keep {
                continue;
            }
            let m = rng.random_range(1..=n);
            let q = orthogonal(rng, n)[..n * m].to_vec();
            let mut k: Vec<f64> = (0..m * m).map(|_| rng.random_range(-0.1..0.1)).collect();
            if i == j {
                symmetrize(&mut k, m);
            }
            index[i + j * n_occ] = Some(pairs.len());
            spaces.push(q);
            pairs.push(Pair {
                i,
                j,
                exchange: k,
                energies: (0..m).map(|_| rng.random_range(0.5..3.0)).collect(),
                kj: Vec::new(),
                ik: Vec::new(),
            });
        }
    }
    let find = |a: usize, b: usize| index[a.min(b) + a.max(b) * n_occ];
    let overlap = |p: usize, q: usize, pairs: &[Pair]| {
        let (m, l) = (pairs[p].len(), pairs[q].len());
        matmul(&spaces[p], (n, m), true, &spaces[q], (n, l), false)
    };
    for p in 0..pairs.len() {
        let (i, j) = (pairs[p].i, pairs[p].j);
        let mut kj = Vec::new();
        let mut ik = Vec::new();
        for k in 0..n_occ {
            if let (true, Some(q)) = (k != i, find(k, j)) {
                kj.push(Partner {
                    k,
                    pair: q,
                    overlap: overlap(p, q, &pairs),
                });
            }
            if let (true, Some(q)) = (k != j, find(i, k)) {
                ik.push(Partner {
                    k,
                    pair: q,
                    overlap: overlap(p, q, &pairs),
                });
            }
        }
        pairs[p].kj = kj;
        pairs[p].ik = ik;
    }
    let equations = Equations {
        n_occupied: n_occ,
        fock,
        pairs,
        f_cut: 0.0,
    };
    (equations, spaces)
}

fn random(rng: &mut XorShiftRng, len: usize, scale: f64) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-scale..scale)).collect()
}

fn axpy(y: &mut [f64], h: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += h * x);
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// A direction in every input at once. The overlaps' is the one the pairs'
/// spaces moving gives, `Q_ij^vᵀ Q_kl + Q_ijᵀ Q_kl^v`, so `S^{kl,ij}` stays
/// the transpose of `S^{ij,kl}` and L symmetric.
fn direction(
    rng: &mut XorShiftRng,
    equations: &Equations,
    spaces: &[Vec<f64>],
    n: usize,
) -> EquationsTangent {
    let sizes: Vec<usize> = equations.pairs.iter().map(Pair::len).collect();
    let spaces_v: Vec<Vec<f64>> = sizes.iter().map(|m| random(rng, n * m, 0.3)).collect();
    let mut fock = random(rng, equations.fock.len(), 0.05);
    symmetrize(&mut fock, equations.n_occupied);
    let overlap = |p: usize, partner: &Partner| {
        let q = partner.pair;
        let (left, right) = ((n, sizes[p]), (n, sizes[q]));
        let mut s_v = matmul(&spaces_v[p], left, true, &spaces[q], right, false);
        let second = matmul(&spaces[p], left, true, &spaces_v[q], right, false);
        axpy(&mut s_v, 1.0, &second);
        s_v
    };
    let pairs = equations
        .pairs
        .iter()
        .enumerate()
        .map(|(p, pair)| {
            let m = pair.len();
            let mut exchange = random(rng, m * m, 0.1);
            if pair.i == pair.j {
                symmetrize(&mut exchange, m);
            }
            let mut virtual_fock = random(rng, m * m, 0.5);
            symmetrize(&mut virtual_fock, m);
            PairTangent {
                exchange,
                virtual_fock,
                kj: pair.kj.iter().map(|x| overlap(p, x)).collect(),
                ik: pair.ik.iter().map(|x| overlap(p, x)).collect(),
            }
        })
        .collect();
    EquationsTangent { fock, pairs }
}

/// `Wᵀ A W'`, or `W A W'ᵀ` with `back`, A `m × n`.
fn carried(a: &[f64], [w, w2]: [&Vec<f64>; 2], [m, n]: [usize; 2], back: bool) -> Vec<f64> {
    let half = matmul(a, (m, n), false, w2, (n, n), back);
    matmul(w, (m, m), !back, &half, (m, n), false)
}

/// The equations at step h along `v`: f is no diagonal there, so each pair's
/// inputs are carried into the PNOs that diagonalize its own, returned
/// beside them.
fn displaced(equations: &Equations, v: &EquationsTangent, h: f64) -> (Equations, Vec<Vec<f64>>) {
    let mut at = equations.clone();
    axpy(&mut at.fock, h, &v.fock);
    let mut rotations = Vec::new();
    for (pair, v) in at.pairs.iter_mut().zip(&v.pairs) {
        let n = pair.len();
        let mut f: Vec<f64> = v.virtual_fock.iter().map(|x| h * x).collect();
        (0..n).for_each(|a| f[a + a * n] += pair.energies[a]);
        let (e, w) = eigh(&f, n).expect("eigh converges");
        pair.energies = e;
        rotations.push(w);
        axpy(&mut pair.exchange, h, &v.exchange);
        let partners = pair.kj.iter_mut().chain(&mut pair.ik);
        for (partner, s_v) in partners.zip(v.kj.iter().chain(&v.ik)) {
            axpy(&mut partner.overlap, h, s_v);
        }
    }
    let sizes: Vec<usize> = at.pairs.iter().map(Pair::len).collect();
    for (p, pair) in at.pairs.iter_mut().enumerate() {
        let (w, n) = (&rotations[p], sizes[p]);
        pair.exchange = carried(&pair.exchange, [w, w], [n, n], false);
        for partner in pair.kj.iter_mut().chain(&mut pair.ik) {
            let q = partner.pair;
            let both = [w, &rotations[q]];
            partner.overlap = carried(&partner.overlap, both, [n, sizes[q]], false);
        }
    }
    (at, rotations)
}

fn solver() -> Solver {
    Solver {
        tolerance: TOLERANCE,
        ..Solver::default()
    }
}

/// The amplitudes, in the reference's PNOs, and the energy at step h.
fn solved(equations: &Equations, v: &EquationsTangent, h: f64) -> (Vec<Vec<f64>>, f64) {
    let (at, rotations) = displaced(equations, v, h);
    let solution = solve(&at, &solver()).expect("the solve converges");
    let amplitudes = solution
        .amplitudes
        .iter()
        .zip(&rotations)
        .zip(&at.pairs)
        .map(|((t, w), pair)| carried(t, [w, w], [pair.len(); 2], true))
        .collect();
    (amplitudes, solution.energy)
}

#[test]
fn the_first_order_amplitudes_and_energy_are_the_differences() {
    let mut rng = XorShiftRng::seed_from_u64(6094);
    let mut worst = [0.0_f64; 3];
    let mut iterations = 0;
    for case in 0..CASES {
        let n_occ = rng.random_range(2..=6);
        let n = rng.random_range(3..=12);
        let (equations, spaces) = equations(&mut rng, n_occ, n, 0.7);
        let v = direction(&mut rng, &equations, &spaces, n);
        let t = solve(&equations, &solver())
            .expect("the solve converges")
            .amplitudes;
        let tangent = solve_tangent(&equations, &t, &v, &solver()).expect("it converges");
        let energy_v = energy_tangent(&partials(&equations, &t), &v);
        iterations = iterations.max(tangent.iterations);

        let [a, b, c, d] = [-2.0, -1.0, 1.0, 2.0].map(|k| solved(&equations, &v, k * STEP));
        let central = |a: f64, b: f64, c: f64, d: f64| (8.0 * (c - b) - (d - a)) / (12.0 * STEP);
        let scale = max_abs(&tangent.amplitudes.concat());
        let mut apart = 0.0_f64;
        for (p, t_v) in tangent.amplitudes.iter().enumerate() {
            for (x, t_v) in t_v.iter().enumerate() {
                let difference = central(a.0[p][x], b.0[p][x], c.0[p][x], d.0[p][x]);
                apart = apart.max((t_v - difference).abs());
            }
        }
        let energy = central(a.1, b.1, c.1, d.1);

        // Its own equations, by the forward's residual.
        let mut first_order = equations.clone();
        let sources = right_hand_side(&equations, &t, &v);
        for (pair, source) in first_order.pairs.iter_mut().zip(sources) {
            pair.exchange = source;
        }
        let left = max_abs(&residual(&first_order, &tangent.amplitudes).concat());
        let errors = [apart / scale, (energy_v - energy).abs() / energy_v.abs()];
        for (worst, error) in worst.iter_mut().zip([errors[0], errors[1], left]) {
            *worst = worst.max(error);
        }
        assert!(
            errors.iter().all(|&e| e <= BAR),
            "case {case}: T^v {:e}, E^v {:e}",
            errors[0],
            errors[1]
        );
        assert!(left <= TOLERANCE, "case {case}: residual {left:e}");
        assert!(tangent.residual <= TOLERANCE);
    }
    println!(
        "worst T^v {:.1e}, E^v {:.1e}, residual {:.1e}, {iterations} updates at most",
        worst[0], worst[1], worst[2]
    );
}

/// A coupling the equations skip has no first-order term: the right-hand
/// side is that of the equations without its partners.
#[test]
fn a_coupling_below_the_cutoff_is_skipped() {
    let mut rng = XorShiftRng::seed_from_u64(60940);
    let mut skipped = 0;
    for _ in 0..CASES {
        let (mut equations, spaces) = equations(&mut rng, 5, 6, 0.7);
        equations.f_cut = 0.02;
        let mut v = direction(&mut rng, &equations, &spaces, 6);
        let t: Vec<Vec<f64>> = equations
            .pairs
            .iter()
            .map(|p| random(&mut rng, p.len() * p.len(), 0.1))
            .collect();
        let whole = right_hand_side(&equations, &t, &v);
        let mut pruned = equations.clone();
        for (pair, v) in pruned.pairs.iter_mut().zip(&mut v.pairs) {
            let (i, j) = (pair.i, pair.j);
            for (o, partners, s_v) in [(i, &mut pair.kj, &mut v.kj), (j, &mut pair.ik, &mut v.ik)] {
                let kept: Vec<bool> = partners
                    .iter()
                    .map(|x| equations.fock[o + x.k * equations.n_occupied].abs() >= 0.02)
                    .collect();
                skipped += kept.iter().filter(|&&k| !k).count();
                let mut keep = kept.iter();
                partners.retain(|_| *keep.next().expect("one a partner"));
                let mut keep = kept.iter();
                s_v.retain(|_| *keep.next().expect("one a partner"));
            }
        }
        assert_eq!(whole, right_hand_side(&pruned, &t, &v));
    }
    assert!(skipped > CASES, "the cutoff skipped {skipped} partners");
}
