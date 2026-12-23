//! `residual` at seeded random inputs built consistently (#5529): one
//! orthonormal space of dimension n, each pair's PNOs a random orthonormal
//! `n × n_ij` block `Q_ij` of it, so `S^{ij,kl} = Q_ijᵀ Q_kl`; a random
//! symmetric occupied Fock with negative diagonal; random K with
//! `K^ji = K^ijᵀ`; random positive PNO energies.
//!
//! The bars, by the issue:
//!
//! - the Hylleraas stencil, [`STENCIL`] = 1e-10 relative: `E_H` is
//!   quadratic in T, so its central difference is its directional
//!   derivative at any step but for rounding, `u |E_H| / h` against a
//!   derivative of the same size, 1e-14 at the smaller step;
//! - the solver, [`SOLVE`] = 1e-8 in the energy: the solver stops at a
//!   largest residual element of 1e-9, the error in T is at most the
//!   residual times `‖A⁻¹‖ = 1 / σ_min(A)` (the denominators are at least
//!   2, the couplings `|F_ik| ≤ 0.3`; the test prints σ_min and the
//!   condition), and the energy is linear in T with a gradient of the size
//!   of K (0.1 an element), so the energy error is about the tolerance
//!   times the system's condition, 1e-9 at most a few times over;
//! - the semicanonical cases, [`EXACT`] = 1e-14 relative: one division per
//!   element.

use faer::Mat;
use faer::linalg::solvers::Solve;
use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::pno::amplitudes;
use fb_dlpno_mp2::residual::{Equations, Pair, Partner, Solver, energy, jacobi, residual, solve};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const STENCIL: f64 = 1e-10;
const SOLVE: f64 = 1e-8;
const EXACT: f64 = 1e-14;

/// How the occupied Fock's off-diagonal is drawn.
#[derive(Clone, Copy, PartialEq)]
enum Coupling {
    /// Uniform in ±0.05.
    Random,
    /// Uniform in ±0.3, the solver's harder case.
    Strong,
    /// Zero.
    Diagonal,
}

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

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|x| a[x / n + (x % n) * n]).collect()
}

fn max_abs(a: &[Vec<f64>]) -> f64 {
    a.iter().flatten().fold(0.0, |m, x| m.max(x.abs()))
}

/// Random equations over `n_occ` LMOs in an `n`-dimensional space: every
/// diagonal pair, each off-diagonal one kept with probability `keep`, each
/// pair's `n_ij` equal to n when `full`, else uniform in `1..=n`.
fn equations(
    rng: &mut XorShiftRng,
    n_occ: usize,
    n: usize,
    keep: f64,
    full: bool,
    coupling: Coupling,
) -> Equations {
    let mut fock = vec![0.0; n_occ * n_occ];
    for j in 0..n_occ {
        for i in 0..n_occ {
            fock[i + j * n_occ] = if i == j {
                rng.random_range(-1.5..-0.5)
            } else if coupling == Coupling::Random {
                rng.random_range(-0.05..0.05)
            } else if coupling == Coupling::Strong {
                rng.random_range(-0.3..0.3)
            } else {
                0.0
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
            let m = if full { n } else { rng.random_range(1..=n) };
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
    Equations {
        n_occupied: n_occ,
        fock,
        pairs,
        f_cut: 0.0,
    }
}

/// Random amplitudes, each diagonal pair's symmetric.
fn random_blocks(rng: &mut XorShiftRng, equations: &Equations) -> Vec<Vec<f64>> {
    equations
        .pairs
        .iter()
        .map(|pair| {
            let m = pair.len();
            let mut t: Vec<f64> = (0..m * m).map(|_| rng.random_range(-0.1..0.1)).collect();
            if pair.i == pair.j {
                symmetrize(&mut t, m);
            }
            t
        })
        .collect()
}

/// `(2 − δ_ij)`, the weight of an i ≤ j pair in a sum over ordered pairs.
fn weight(pair: &Pair) -> f64 {
    if pair.i == pair.j { 1.0 } else { 2.0 }
}

/// `E_H(T) = Σ_{ij ordered} ⟨2 T^ij − T^ijᵀ, K^ij + R^ij(T)⟩`.
fn hylleraas(equations: &Equations, t: &[Vec<f64>]) -> f64 {
    let r = residual(equations, t);
    equations
        .pairs
        .iter()
        .zip(t.iter().zip(&r))
        .map(|(pair, (t, r))| {
            let m = pair.len();
            let tt = transpose(t, m);
            weight(pair)
                * (0..m * m)
                    .map(|x| (2.0 * t[x] - tt[x]) * (pair.exchange[x] + r[x]))
                    .sum::<f64>()
        })
        .sum()
}

/// `dE_H · V = 2 Σ_{ij ordered} ⟨2 R^ij − R^ijᵀ, V^ij⟩`.
fn derivative(equations: &Equations, t: &[Vec<f64>], v: &[Vec<f64>]) -> f64 {
    let r = residual(equations, t);
    2.0 * equations
        .pairs
        .iter()
        .zip(r.iter().zip(v))
        .map(|(pair, (r, v))| {
            let m = pair.len();
            let rt = transpose(r, m);
            weight(pair) * (0..m * m).map(|x| (2.0 * r[x] - rt[x]) * v[x]).sum::<f64>()
        })
        .sum::<f64>()
}

fn shifted(t: &[Vec<f64>], v: &[Vec<f64>], h: f64) -> Vec<Vec<f64>> {
    t.iter()
        .zip(v)
        .map(|(t, v)| t.iter().zip(v).map(|(a, b)| a + h * b).collect())
        .collect()
}

/// Check (a): the central difference of `E_H` along V is its analytic
/// directional derivative, at two steps, with `f_cut = 0` and PNO spaces
/// of random sizes over a random subset of the pairs.
#[test]
fn hylleraas_central_difference_is_exact() {
    let mut rng = XorShiftRng::seed_from_u64(5529);
    let mut worst = 0.0_f64;
    for _ in 0..100 {
        let n_occ = rng.random_range(2..=6);
        let n = rng.random_range(3..=12);
        let equations = equations(&mut rng, n_occ, n, 0.7, false, Coupling::Random);
        let t = random_blocks(&mut rng, &equations);
        let v = random_blocks(&mut rng, &equations);
        let analytic = derivative(&equations, &t, &v);
        for h in [1e-2, 1.0] {
            let central = (hylleraas(&equations, &shifted(&t, &v, h))
                - hylleraas(&equations, &shifted(&t, &v, -h)))
                / (2.0 * h);
            let error = (central - analytic).abs() / analytic.abs();
            worst = worst.max(error);
            assert!(
                error < STENCIL,
                "n_occ {n_occ}, n {n}, h {h}: central {central:e}, analytic {analytic:e}, \
                 relative {error:e}"
            );
        }
    }
    println!("stencil: worst relative error {worst:e}");
}

/// The equations' matrix A, `R(T) = K + A T`, over every element of every
/// pair's block, column by column.
fn dense(equations: &Equations) -> Mat<f64> {
    let mut homogeneous = equations.clone();
    homogeneous
        .pairs
        .iter_mut()
        .for_each(|p| p.exchange.iter_mut().for_each(|x| *x = 0.0));
    let sizes: Vec<usize> = equations.pairs.iter().map(|p| p.len() * p.len()).collect();
    let total: usize = sizes.iter().sum();
    let mut a = Mat::<f64>::zeros(total, total);
    let mut column = 0;
    for (p, &size) in sizes.iter().enumerate() {
        for x in 0..size {
            let mut e: Vec<Vec<f64>> = sizes.iter().map(|&s| vec![0.0; s]).collect();
            e[p][x] = 1.0;
            for (row, value) in residual(&homogeneous, &e).iter().flatten().enumerate() {
                a[(row, column)] = *value;
            }
            column += 1;
        }
    }
    a
}

/// The solver against a dense direct solve of `A T = −K`, every pair's
/// space the full one (`n_ij = n`), every pair kept.
#[test]
fn solver_matches_dense_solve() {
    let mut rng = XorShiftRng::seed_from_u64(55291);
    for case in 0..10 {
        let n_occ = rng.random_range(2..=5);
        let n = rng.random_range(3..=8);
        let equations = equations(&mut rng, n_occ, n, 1.0, true, Coupling::Strong);
        let solution = solve(&equations, &Solver::default()).expect("the solver converges");
        let a = dense(&equations);
        let k: Vec<f64> = equations
            .pairs
            .iter()
            .flat_map(|p| p.exchange.iter().map(|x| -x))
            .collect();
        let rhs = Mat::from_fn(k.len(), 1, |i, _| k[i]);
        let x = a.partial_piv_lu().solve(&rhs);
        let mut offset = 0;
        let direct: Vec<Vec<f64>> = equations
            .pairs
            .iter()
            .map(|p| {
                let size = p.len() * p.len();
                let block = (offset..offset + size).map(|i| x[(i, 0)]).collect();
                offset += size;
                block
            })
            .collect();
        let reference = energy(&equations, &direct);
        // The condition the bar rests on: the smallest singular value of A.
        let singular = a.singular_values().expect("the SVD converges");
        let smallest = singular.iter().copied().fold(f64::INFINITY, f64::min);
        let largest = singular.iter().copied().fold(0.0, f64::max);
        let error = (solution.energy - reference).abs();
        println!(
            "case {case}: n_occ {n_occ}, n {n}, {} updates, residual {:e}, E {:.12}, \
             |ΔE| {error:e}, cond(A) {:.2}, σ_min {smallest:.3}",
            solution.iterations,
            solution.residual,
            solution.energy,
            largest / smallest
        );
        assert!(
            error < SOLVE,
            "case {case}: solver {:e}, dense {reference:e}, |ΔE| {error:e}",
            solution.energy
        );
    }
}

/// One Jacobi step from T = 0 gives the semicanonical amplitudes, and
/// their residual is zero; the solver stops after that one update.
fn semicanonical(equations: &Equations, label: &str) {
    let zero: Vec<Vec<f64>> = equations
        .pairs
        .iter()
        .map(|p| vec![0.0; p.len() * p.len()])
        .collect();
    let t = jacobi(equations, &zero, &residual(equations, &zero));
    let n_occ = equations.n_occupied;
    let scale = max_abs(&t);
    for (pair, t) in equations.pairs.iter().zip(&t) {
        let expected = amplitudes(
            &pair.exchange,
            &pair.energies,
            equations.fock[pair.i * (n_occ + 1)],
            equations.fock[pair.j * (n_occ + 1)],
        );
        let error = t
            .iter()
            .zip(&expected)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            error <= EXACT * scale,
            "{label}: amplitudes off by {error:e}"
        );
    }
    let r = residual(equations, &t);
    let k_scale = equations
        .pairs
        .iter()
        .flat_map(|p| &p.exchange)
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    assert!(
        max_abs(&r) <= EXACT * k_scale,
        "{label}: residual {:e}",
        max_abs(&r)
    );
    let solution = solve(equations, &Solver::default()).expect("the solver converges");
    assert_eq!(solution.iterations, 1, "{label}: one update");
}

#[test]
fn diagonal_fock_is_semicanonical() {
    let mut rng = XorShiftRng::seed_from_u64(55292);
    for _ in 0..50 {
        let n_occ = rng.random_range(2..=6);
        let n = rng.random_range(3..=12);
        let equations = equations(&mut rng, n_occ, n, 0.7, false, Coupling::Diagonal);
        semicanonical(&equations, "diagonal F");
    }
}

#[test]
fn f_cut_above_every_coupling_is_semicanonical() {
    let mut rng = XorShiftRng::seed_from_u64(55293);
    for _ in 0..50 {
        let n_occ = rng.random_range(2..=6);
        let n = rng.random_range(3..=12);
        let mut equations = equations(&mut rng, n_occ, n, 0.7, false, Coupling::Random);
        let largest = (0..n_occ * n_occ)
            .filter(|x| x % (n_occ + 1) != 0)
            .fold(0.0_f64, |m, x| m.max(equations.fock[x].abs()));
        equations.f_cut = 1.01 * largest;
        semicanonical(&equations, "f_cut above the couplings");
    }
}

/// The cap is an error, never a silent return.
#[test]
fn iteration_cap_is_an_error() {
    let mut rng = XorShiftRng::seed_from_u64(55294);
    let equations = equations(&mut rng, 4, 6, 1.0, false, Coupling::Random);
    let solver = Solver {
        max_iterations: 2,
        ..Solver::default()
    };
    assert!(solve(&equations, &solver).is_err());
}
