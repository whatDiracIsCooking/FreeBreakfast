//! The partials' derivative (#6095) against the central difference of
//! `fb_dlpno_mp2_gradient::residual::partials`, over that crate's seeded
//! random equations and random amplitudes: nothing here relies on
//! stationarity. T moves alone, S alone, F alone, and every input at once,
//! `K^v` and `f^v`, which the partials do not read, among them. Every other
//! case skips the couplings below 0.02.
//!
//! The bar, by the issue: [`BAR`], 1e-7 of the output's largest element at
//! [`STEP`]. The partials are of degree four at most in inputs that a unit of
//! h moves by about themselves, so the difference truncates at some h² =
//! 1e-8, and rounds at ε/h = 1e-12.
//!
//! The second derivative's symmetry, [`SYMMETRY`], is an identity between
//! sums of products, relative to the pairing's elements added in magnitude.

use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::residual::{Equations, Pair, Partner};
use fb_dlpno_mp2_gradient::residual::{Partials, partials};
use fb_dlpno_mp2_hessian::amplitudes::{EquationsTangent, PairTangent, energy_tangent};
use fb_dlpno_mp2_hessian::partials::partials_tangent;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-7;
const SYMMETRY: f64 = 1e-12;
const STEP: f64 = 1e-4;
const CASES: usize = 60;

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

fn random(rng: &mut XorShiftRng, len: usize, scale: f64) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-scale..scale)).collect()
}

fn axpy(y: &mut [f64], h: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += h * x);
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// One random block per pair.
fn blocks(rng: &mut XorShiftRng, equations: &Equations) -> Vec<Vec<f64>> {
    equations
        .pairs
        .iter()
        .map(|p| random(rng, p.len() * p.len(), 0.1))
        .collect()
}

/// Random equations, every other one with a cutoff.
fn drawn(rng: &mut XorShiftRng, case: usize) -> Equations {
    let n_occ = rng.random_range(2..=6);
    let n = rng.random_range(3..=10);
    let mut equations = equations(rng, n_occ, n, 0.7);
    if case % 2 == 1 {
        equations.f_cut = 0.02;
    }
    equations
}

/// A direction in the coefficients: all of them, or `overlaps` alone or
/// `fock` alone.
fn direction(
    rng: &mut XorShiftRng,
    equations: &Equations,
    [overlaps, fock]: [bool; 2],
) -> EquationsTangent {
    let on = |moves: bool| f64::from(u8::from(moves));
    let both = on(overlaps && fock);
    let mut fock_v = random(rng, equations.fock.len(), 0.05);
    symmetrize(&mut fock_v, equations.n_occupied);
    fock_v.iter_mut().for_each(|x| *x *= on(fock));
    let mut draw = |partners: &[Partner]| -> Vec<Vec<f64>> {
        partners
            .iter()
            .map(|x| {
                let mut s_v = random(rng, x.overlap.len(), 0.3);
                s_v.iter_mut().for_each(|x| *x *= on(overlaps));
                s_v
            })
            .collect()
    };
    let partners: Vec<_> = equations
        .pairs
        .iter()
        .map(|p| (draw(&p.kj), draw(&p.ik)))
        .collect();
    let mut square = |n: usize, size: f64| -> Vec<f64> {
        let mut a = random(rng, n * n, size);
        symmetrize(&mut a, n);
        a.iter_mut().for_each(|x| *x *= both);
        a
    };
    let pairs = equations
        .pairs
        .iter()
        .zip(partners)
        .map(|(pair, (kj, ik))| PairTangent {
            exchange: square(pair.len(), 0.1),
            virtual_fock: square(pair.len(), 0.5),
            kj,
            ik,
        })
        .collect();
    EquationsTangent {
        fock: fock_v,
        pairs,
    }
}

/// K̄, f̄, every S̄, F̄, each kind end to end.
fn flat(partials: Partials) -> [Vec<f64>; 4] {
    let mut out = [const { Vec::new() }; 4];
    for pair in partials.pairs {
        out[0].extend(pair.exchange);
        out[1].extend(pair.virtual_fock);
        out[2].extend(pair.kj.into_iter().chain(pair.ik).flatten());
    }
    out[3] = partials.fock;
    out
}

/// The partials at step h; the energies and K, which they do not read, stay.
fn at(
    equations: &Equations,
    [t, t_v]: [&[Vec<f64>]; 2],
    v: &EquationsTangent,
    h: f64,
) -> [Vec<f64>; 4] {
    let mut moved = equations.clone();
    axpy(&mut moved.fock, h, &v.fock);
    for (pair, v) in moved.pairs.iter_mut().zip(&v.pairs) {
        let partners = pair.kj.iter_mut().chain(&mut pair.ik);
        for (partner, s_v) in partners.zip(v.kj.iter().chain(&v.ik)) {
            axpy(&mut partner.overlap, h, s_v);
        }
    }
    let mut t = t.to_vec();
    t.iter_mut().zip(t_v).for_each(|(t, t_v)| axpy(t, h, t_v));
    flat(partials(&moved, &t))
}

fn asymmetry(a: &[f64], n: usize) -> f64 {
    let pairs = (0..n).flat_map(|x| (0..x).map(move |y| (x, y)));
    pairs.fold(0.0, |m, (x, y)| m.max((a[x + y * n] - a[y + x * n]).abs()))
}

#[test]
fn every_output_is_the_central_difference() {
    // T, S, F.
    for (name, moving) in [
        ("T", [true, false, false]),
        ("S", [false, true, false]),
        ("F", [false, false, true]),
        ("all", [true; 3]),
    ] {
        let mut rng = XorShiftRng::seed_from_u64(6095);
        let mut worst = [0.0_f64; 4];
        for case in 0..CASES {
            let equations = drawn(&mut rng, case);
            let t = blocks(&mut rng, &equations);
            let mut t_v = blocks(&mut rng, &equations);
            if !moving[0] {
                t_v.iter_mut().flatten().for_each(|x| *x = 0.0);
            }
            let v = direction(&mut rng, &equations, [moving[1], moving[2]]);
            let tangent = partials_tangent(&equations, [&t, &t_v], &v);
            let f_bars = tangent.pairs.iter().zip(&equations.pairs);
            for (bar, pair) in f_bars {
                let f_bar = &bar.virtual_fock;
                assert!(asymmetry(f_bar, pair.len()) <= 1e-15 * max_abs(f_bar));
            }
            let f_bar = &tangent.fock;
            assert!(asymmetry(f_bar, equations.n_occupied) <= 1e-15 * max_abs(f_bar));

            let plus = at(&equations, [&t, &t_v], &v, STEP);
            let minus = at(&equations, [&t, &t_v], &v, -STEP);
            for (kind, tangent) in flat(tangent).iter().enumerate() {
                let apart = tangent
                    .iter()
                    .zip(plus[kind].iter().zip(&minus[kind]))
                    .map(|(x, (a, b))| (x - (a - b) / (2.0 * STEP)).abs())
                    .fold(0.0, f64::max);
                // An output that does not see what moves is still.
                let scale = max_abs(tangent);
                let error = if scale == 0.0 { apart } else { apart / scale };
                worst[kind] = worst[kind].max(error);
                assert!(
                    error <= BAR,
                    "{name}, case {case}, output {kind}: {error:e}"
                );
            }
        }
        println!(
            "{name}: worst K̄^v {:.1e}, f̄^v {:.1e}, S̄^v {:.1e}, F̄^v {:.1e}",
            worst[0], worst[1], worst[2], worst[3]
        );
    }
}

/// `⟨a, ∂(partials)[b]⟩ = ⟨b, ∂(partials)[a]⟩` over the coefficients at still
/// amplitudes: one scalar's second derivative.
#[test]
fn the_second_derivative_in_the_coefficients_is_symmetric() {
    let mut rng = XorShiftRng::seed_from_u64(60950);
    let mut worst = 0.0_f64;
    for case in 0..CASES {
        let equations = drawn(&mut rng, case);
        let t = blocks(&mut rng, &equations);
        let still: Vec<Vec<f64>> = t.iter().map(|t| vec![0.0; t.len()]).collect();
        let [a, b] = [0; 2].map(|_| direction(&mut rng, &equations, [true; 2]));
        let [of_a, of_b] = [&a, &b].map(|v| partials_tangent(&equations, [&t, &still], v));
        let [ab, ba] = [energy_tangent(&of_b, &a), energy_tangent(&of_a, &b)];
        let scale = magnitude(&of_b, &a);
        if scale == 0.0 {
            continue;
        }
        let error = (ab - ba).abs() / scale;
        worst = worst.max(error);
        assert!(error <= SYMMETRY, "case {case}: {ab:e} against {ba:e}");
    }
    println!("symmetry: worst {worst:.1e}");
}

/// `energy_tangent`'s sum over the overlaps and F, term by term in magnitude.
fn magnitude(bar: &Partials, v: &EquationsTangent) -> f64 {
    let overlaps = bar.pairs.iter().zip(&v.pairs).flat_map(|(bar, v)| {
        let bars = bar.kj.iter().chain(&bar.ik).flatten();
        bars.zip(v.kj.iter().chain(&v.ik).flatten())
    });
    overlaps
        .chain(bar.fock.iter().zip(&v.fock))
        .map(|(x, y)| (x * y).abs())
        .sum()
}
