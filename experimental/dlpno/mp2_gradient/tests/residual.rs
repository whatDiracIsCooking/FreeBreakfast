//! `residual`'s partials against an exact stencil of the Hylleraas
//! functional built from `fb_dlpno_mp2::residual::residual` (#5753), over
//! the seeded random equations of `../mp2/tests/residual.rs` at random,
//! unconverged amplitudes.
//!
//! The bar, by the issue: [`STENCIL`], 1e-10 relative. The functional is
//! linear in K, in the PNO energies or the whole virtual Fock block, and in
//! the occupied Fock, and quadratic in each overlap, so its central
//! difference is its directional derivative at any step but for rounding,
//! `u |E_H| / h`. Two things keep that below the bar relative to the
//! directional derivative itself: a step the size of the input, and a random
//! block oriented along its adjoint, so the pairs' terms add and do not
//! cancel.

use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::residual::{Equations, Pair, Partner, residual};
use fb_dlpno_mp2_gradient::residual::{Partials, partials};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const STENCIL: f64 = 1e-10;
const CASES: usize = 100;
const STEPS: [f64; 2] = [0.5, 1.0];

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

/// Random equations over `n_occ` LMOs in an `n`-dimensional space: every
/// diagonal pair, each off-diagonal one kept with probability `keep`, each
/// pair's `n_ij` uniform in `1..=n`.
fn equations(rng: &mut XorShiftRng, n_occ: usize, n: usize, keep: f64) -> Equations {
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

fn random(rng: &mut XorShiftRng, len: usize, scale: f64) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-scale..scale)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A random block, negated if its product with `bar` is negative.
fn along(rng: &mut XorShiftRng, bar: &[f64], scale: f64) -> Vec<f64> {
    let v = random(rng, bar.len(), scale);
    let sign = dot(bar, &v).signum();
    v.iter().map(|x| sign * x).collect()
}

fn axpy(y: &mut [f64], h: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += h * x);
}

/// One random system: the equations, amplitudes and their partials.
fn case(rng: &mut XorShiftRng) -> (Equations, Vec<Vec<f64>>, Partials) {
    let n_occ = rng.random_range(2..=6);
    let n = rng.random_range(3..=12);
    let equations = equations(rng, n_occ, n, 0.7);
    let t = random_blocks(rng, &equations);
    let partials = partials(&equations, &t);
    (equations, t, partials)
}

/// The largest relative error, over [`STEPS`], of `analytic` against the
/// central difference of `energy`, a function of the displacement.
fn stencil(what: &str, analytic: f64, energy: impl Fn(f64) -> f64) -> f64 {
    STEPS.iter().fold(0.0, |worst: f64, &h| {
        let central = (energy(h) - energy(-h)) / (2.0 * h);
        let error = (central - analytic).abs() / analytic.abs();
        assert!(
            error < STENCIL,
            "{what}, h {h}: central {central:e}, analytic {analytic:e}, relative {error:e}"
        );
        worst.max(error)
    })
}

/// Each pair's K, then its PNO energies, every pair moved at once.
#[test]
fn exchange_and_energies() {
    let mut rng = XorShiftRng::seed_from_u64(5753);
    let mut worst = [0.0_f64; 2];
    for _ in 0..CASES {
        let (equations, t, bar) = case(&mut rng);
        let mut moved =
            |what: &str, field: fn(&mut Pair) -> &mut Vec<f64>, bars: Vec<Vec<f64>>, scale: f64| {
                let v: Vec<Vec<f64>> = bars.iter().map(|b| along(&mut rng, b, scale)).collect();
                let analytic = bars.iter().zip(&v).map(|(b, v)| dot(b, v)).sum();
                stencil(what, analytic, |h| {
                    let mut at = equations.clone();
                    for (pair, v) in at.pairs.iter_mut().zip(&v) {
                        axpy(field(pair), h, v);
                    }
                    hylleraas(&at, &t)
                })
            };
        let k_bars = bar.pairs.iter().map(|p| p.exchange.clone()).collect();
        let e_bars = bar.pairs.iter().map(|p| p.energies()).collect();
        worst[0] = worst[0].max(moved("K", |p| &mut p.exchange, k_bars, 0.1));
        worst[1] = worst[1].max(moved("ε", |p| &mut p.energies, e_bars, 1.0));
    }
    println!("K: worst {:e}; ε: worst {:e}", worst[0], worst[1]);
}

/// The occupied Fock along a symmetric direction, the diagonal and the
/// couplings apart so neither hides the other.
#[test]
fn occupied_fock() {
    let mut rng = XorShiftRng::seed_from_u64(57530);
    let mut worst = [0.0_f64; 2];
    for _ in 0..CASES {
        let (equations, t, bar) = case(&mut rng);
        let n = equations.n_occupied;
        for (kind, diagonal) in [true, false].into_iter().enumerate() {
            let mut v = random(&mut rng, n * n, 1.0);
            symmetrize(&mut v, n);
            for (x, v) in v.iter_mut().enumerate() {
                if (x % n == x / n) != diagonal {
                    *v = 0.0;
                }
            }
            let analytic = dot(&bar.fock, &v);
            // Two orbitals whose only pairs are diagonal couple to nothing.
            if analytic == 0.0 {
                continue;
            }
            let error = stencil("F", analytic, |h| {
                let mut at = equations.clone();
                axpy(&mut at.fock, h, &v);
                hylleraas(&at, &t)
            });
            worst[kind] = worst[kind].max(error);
        }
    }
    println!("F_ii: worst {:e}; F_ik: worst {:e}", worst[0], worst[1]);
}

/// Every stored partner overlap moved at once, `S^{ij,kl}` and `S^{kl,ij}`
/// independently: the quadratic input.
#[test]
fn overlaps() {
    let mut rng = XorShiftRng::seed_from_u64(57531);
    let mut worst = 0.0_f64;
    for _ in 0..CASES {
        let (equations, t, bar) = case(&mut rng);
        let bars: Vec<&Vec<f64>> = bar
            .pairs
            .iter()
            .flat_map(|p| p.kj.iter().chain(&p.ik))
            .collect();
        if bars.is_empty() {
            continue;
        }
        let v: Vec<Vec<f64>> = bars.iter().map(|b| along(&mut rng, b, 0.5)).collect();
        let analytic = bars.iter().zip(&v).map(|(b, v)| dot(b, v)).sum();
        let error = stencil("S", analytic, |h| {
            let mut at = equations.clone();
            at.pairs
                .iter_mut()
                .flat_map(|p| p.kj.iter_mut().chain(&mut p.ik))
                .zip(&v)
                .for_each(|(partner, v)| axpy(&mut partner.overlap, h, v));
            hylleraas(&at, &t)
        });
        worst = worst.max(error);
    }
    println!("S: worst {worst:e}");
}

/// Every pair's whole virtual Fock block along a symmetric direction with a
/// zero diagonal. `Equations` holds a diagonal block alone, so the
/// functional at `diag(ε) + h V = W e Wᵀ` is evaluated in the PNOs `W`
/// diagonalizes it in: K, T and the overlaps carried there, which leaves it
/// unchanged.
#[test]
fn virtual_fock_off_the_diagonal() {
    let mut rng = XorShiftRng::seed_from_u64(57532);
    let mut worst = 0.0_f64;
    for _ in 0..CASES {
        let (equations, t, bar) = case(&mut rng);
        let v: Vec<Vec<f64>> = equations
            .pairs
            .iter()
            .map(|pair| {
                let n = pair.len();
                let mut v = random(&mut rng, n * n, 1.0);
                symmetrize(&mut v, n);
                (0..n).for_each(|a| v[a + a * n] = 0.0);
                v
            })
            .collect();
        let analytic: f64 = bar
            .pairs
            .iter()
            .zip(&v)
            .map(|(b, v)| dot(&b.virtual_fock, v))
            .sum();
        // Every pair has one PNO: no off-diagonal element.
        if analytic == 0.0 {
            continue;
        }
        let error = stencil("f", analytic, |h| {
            let (at, t) = with_virtual_fock(&equations, &t, &v, h);
            hylleraas(&at, &t)
        });
        worst = worst.max(error);
    }
    println!("f off the diagonal: worst {worst:e}");
}

/// The equations and amplitudes with every pair's Fock block
/// `diag(ε) + h v`, each pair in the PNOs that diagonalize its own.
fn with_virtual_fock(
    equations: &Equations,
    t: &[Vec<f64>],
    v: &[Vec<f64>],
    h: f64,
) -> (Equations, Vec<Vec<f64>>) {
    let mut at = equations.clone();
    let rotations: Vec<Vec<f64>> = at
        .pairs
        .iter_mut()
        .zip(v)
        .map(|(pair, v)| {
            let n = pair.len();
            let mut f: Vec<f64> = v.iter().map(|x| h * x).collect();
            (0..n).for_each(|a| f[a + a * n] += pair.energies[a]);
            let (e, w) = eigh(&f, n).expect("eigh converges");
            pair.energies = e;
            w
        })
        .collect();
    // Wᵀ A W', A m × n.
    let carry = |a: &[f64], w: &[f64], m: usize, w2: &[f64], n: usize| {
        let aw = matmul(a, (m, n), false, w2, (n, n), false);
        matmul(w, (m, m), true, &aw, (m, n), false)
    };
    let sizes: Vec<usize> = at.pairs.iter().map(Pair::len).collect();
    for (p, pair) in at.pairs.iter_mut().enumerate() {
        let (w, n) = (&rotations[p], sizes[p]);
        pair.exchange = carry(&pair.exchange, w, n, w, n);
        for partner in pair.kj.iter_mut().chain(&mut pair.ik) {
            let q = partner.pair;
            partner.overlap = carry(&partner.overlap, w, n, &rotations[q], sizes[q]);
        }
    }
    let t = t
        .iter()
        .enumerate()
        .map(|(p, t)| carry(t, &rotations[p], sizes[p], &rotations[p], sizes[p]))
        .collect();
    (at, t)
}

/// A coupling below `f_cut` has no adjoint: the partials are those of the
/// equations without its partners, and its own are zero.
#[test]
fn a_coupling_below_the_cutoff_has_no_adjoint() {
    let mut rng = XorShiftRng::seed_from_u64(57533);
    let mut skipped = 0;
    for _ in 0..CASES {
        let (mut equations, t, _) = case(&mut rng);
        equations.f_cut = 0.02;
        let bar = partials(&equations, &t);
        let n = equations.n_occupied;
        let fock = equations.fock.clone();
        let kept = |p: usize, q: usize| fock[p + q * n].abs() >= 0.02;
        let mut pruned = equations.clone();
        for pair in &mut pruned.pairs {
            let (i, j) = (pair.i, pair.j);
            pair.kj.retain(|x| kept(i, x.k));
            pair.ik.retain(|x| kept(x.k, j));
        }
        let expected = partials(&pruned, &t);
        assert_eq!(bar.fock, expected.fock);
        for ((pair, b), e) in equations.pairs.iter().zip(&bar.pairs).zip(&expected.pairs) {
            let lists = [
                (&pair.kj, &b.kj, &e.kj, pair.i),
                (&pair.ik, &b.ik, &e.ik, pair.j),
            ];
            for (partners, bars, expected, o) in lists {
                let mut expected = expected.iter();
                for (partner, s_bar) in partners.iter().zip(bars) {
                    if kept(o, partner.k) {
                        assert_eq!(Some(s_bar), expected.next());
                    } else {
                        skipped += 1;
                        assert_eq!(s_bar.len(), partner.overlap.len());
                        assert!(s_bar.iter().all(|&x| x == 0.0));
                    }
                }
            }
        }
    }
    assert!(skipped > CASES, "the cutoff skipped {skipped} partners");
}
