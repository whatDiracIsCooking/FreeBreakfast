//! The PNOs' response at a fixed count (#5755) against central differences
//! of `Pnos::at_count` and of the energies built on it.
//!
//! The planted inputs: `D = Q diag(n) Qᵀ`, Q a random orthogonal matrix, the
//! largest occupation 1 and the kept and dropped ones at least [`GAP`]
//! apart, some at exactly that; PAO energies in (0.05, 5) redrawn until the
//! kept PNOs' are at least [`GAP`] apart.
//!
//! Beside ε, the whole PAO Fock block φ is moved along symmetric directions:
//! the PNOs at `diag(ε) + h V = W e Wᵀ` are those of the basis W, D and K
//! carried there.
//!
//! The bar, by the issue: [`BAR`], 1e-6 of the adjoint's largest element,
//! along unit directions, at the issue's step [`STEP`]. The central
//! difference is the five-point one: the kept space's expansion is in
//! `h / gap`, 1e-2 at the planted gap, so the two-point stencil truncates at
//! 1e-4 and this one at 1e-8. The canonical PNOs turn with the Fock block of
//! that space, so theirs is in `h Δε / (gap_n gap_e)`, 0.5 at that step where
//! both gaps are the smallest: their check alone takes [`CANONICAL_STEP`].
//! `notes/pno.md` has the step scan.

use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::pno::{Pnos, amplitudes, pair_at_count, pair_density};
use fb_dlpno_mp2_gradient::pno::{
    Input, InputAdjoint, PnoAdjoint, absorb_fock, canonical, correction, density, pair_energy,
    subspace,
};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-6;
const STEP: f64 = 1e-4;
const CANONICAL_STEP: f64 = 1e-5;
const GAP: f64 = 1e-2;
const CASES: usize = 100;
const PAIR: [usize; 2] = [3, 7];

fn random(rng: &mut XorShiftRng, len: usize, scale: f64) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-scale..scale)).collect()
}

fn symmetric(rng: &mut XorShiftRng, n: usize, scale: f64) -> Vec<f64> {
    let mut a = random(rng, n * n, scale);
    for j in 0..n {
        for i in 0..j {
            a[i + j * n] = a[j + i * n];
        }
    }
    a
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = dot(&v, &v).sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn moved(x: &[f64], h: f64, v: &[f64]) -> Vec<f64> {
    x.iter().zip(v).map(|(x, v)| x + h * v).collect()
}

/// The five-point central difference at step `step`, exact but for `h⁴`.
fn central(step: f64, value: impl Fn(f64) -> f64) -> f64 {
    let odd = |h: f64| value(h) - value(-h);
    (8.0 * odd(step) - odd(2.0 * step)) / (12.0 * step)
}

/// `Wᵀ A W`.
fn carried(a: &[f64], w: &[f64], n: usize) -> Vec<f64> {
    let aw = matmul(a, (n, n), false, w, (n, n), false);
    let mut out = matmul(w, (n, n), true, &aw, (n, n), false);
    if (0..n * n).all(|x| a[x] == a[x / n + (x % n) * n]) {
        for j in 0..n {
            for i in 0..j {
                out[i + j * n] = out[j + i * n];
            }
        }
    }
    out
}

/// The eigenvalues and eigenvectors of `diag(paos) + h v`.
fn basis(paos: &[f64], h: f64, v: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = paos.len();
    let mut phi: Vec<f64> = v.iter().map(|x| h * x).collect();
    (0..n).for_each(|a| phi[a + a * n] += paos[a]);
    eigh(&phi, n).expect("eigh converges")
}

fn diagonal_of(a: &[f64], n: usize) -> Vec<f64> {
    (0..n).map(|x| a[x + x * n]).collect()
}

/// `Q diag(values) Qᵀ`.
fn with_spectrum(rng: &mut XorShiftRng, values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let q = eigh(&symmetric(rng, n, 1.0), n).expect("eigh converges").1;
    let scaled: Vec<f64> = (0..n * n).map(|x| q[x] * values[x / n]).collect();
    let mut d = matmul(&scaled, (n, n), false, &q, (n, n), true);
    for j in 0..n {
        for i in 0..j {
            d[i + j * n] = d[j + i * n];
        }
    }
    d
}

/// A pair density with a planted gap, PAO energies, and the PNOs at the
/// count the gap follows.
struct Planted {
    n: usize,
    density: Vec<f64>,
    paos: Vec<f64>,
    pnos: Pnos,
}

fn planted(rng: &mut XorShiftRng) -> Planted {
    let n = rng.random_range(5..=20);
    let count = rng.random_range(1..n);
    // The dropped in [0, cut], the kept in [cut + GAP, 1], both ends of the
    // gap and of the kept range taken.
    let cut = rng.random_range(0.05..0.8);
    let values: Vec<f64> = (0..n)
        .map(|x| match x {
            0 => 1.0,
            _ if x + 1 == count => cut + GAP,
            _ if x < count => rng.random_range(cut + GAP..1.0),
            _ if x == count => cut,
            _ => rng.random_range(0.0..cut),
        })
        .collect();
    let density = with_spectrum(rng, &values);
    loop {
        let paos: Vec<f64> = (0..n).map(|_| rng.random_range(0.05..5.0)).collect();
        let pnos = Pnos::at_count(&density, &paos, count).expect("the PNOs");
        if pnos.energies.windows(2).all(|e| e[1] - e[0] >= GAP) {
            return Planted {
                n,
                density,
                paos,
                pnos,
            };
        }
    }
}

/// The PNOs at a displaced density and PAO energies, each column's sign the
/// reference's.
fn displaced(reference: &Pnos, density: &[f64], paos: &[f64]) -> Pnos {
    let mut pnos = Pnos::at_count(density, paos, reference.len()).expect("the PNOs");
    align(&mut pnos, reference);
    pnos
}

/// Each column's sign the reference's.
fn align(pnos: &mut Pnos, reference: &Pnos) {
    let n = reference.n;
    for (column, old) in pnos
        .transform
        .chunks_exact_mut(n)
        .zip(reference.transform.chunks_exact(n))
    {
        if dot(column, old) < 0.0 {
            column.iter_mut().for_each(|x| *x = -*x);
        }
    }
}

/// The two functions summed are the transposed Jacobian of `(D, ε) → (d, e)`.
#[test]
fn subspace_and_canonical_are_the_whole_jacobian() {
    let mut rng = XorShiftRng::seed_from_u64(5755);
    let mut worst = [0.0_f64; 3];
    for case in 0..CASES {
        let x = planted(&mut rng);
        let (n, m) = (x.n, x.pnos.len());
        let d_bar = random(&mut rng, n * m, 1.0);
        let e_bar = random(&mut rng, m, 1.0);
        let mut density_bar = subspace(PAIR, &x.density, &x.pnos, &d_bar).unwrap();
        let (rest, fock_bar) =
            canonical(PAIR, &x.density, &x.paos, &x.pnos, &d_bar, &e_bar).unwrap();
        density_bar.iter_mut().zip(&rest).for_each(|(a, b)| *a += b);

        let value = |density: &[f64], paos: &[f64]| {
            let pnos = displaced(&x.pnos, density, paos);
            dot(&d_bar, &pnos.transform) + dot(&e_bar, &pnos.energies)
        };
        let v = unit(symmetric(&mut rng, n, 1.0));
        let along_d = central(CANONICAL_STEP, |h| {
            value(&moved(&x.density, h, &v), &x.paos)
        });
        let error_d = (dot(&density_bar, &v) - along_d).abs() / max_abs(&density_bar);
        let v = unit(random(&mut rng, n, 1.0));
        let along_e = central(CANONICAL_STEP, |h| {
            value(&x.density, &moved(&x.paos, h, &v))
        });
        let paos_bar = diagonal_of(&fock_bar, n);
        let error_e = (dot(&paos_bar, &v) - along_e).abs() / max_abs(&paos_bar);
        let v = unit(symmetric(&mut rng, n, 1.0));
        let along_f = central(CANONICAL_STEP, |h| {
            let (e, w) = basis(&x.paos, h, &v);
            let mut pnos = Pnos::at_count(&carried(&x.density, &w, n), &e, m).unwrap();
            pnos.transform = matmul(&w, (n, n), false, &pnos.transform, (n, m), false);
            align(&mut pnos, &x.pnos);
            dot(&d_bar, &pnos.transform) + dot(&e_bar, &pnos.energies)
        });
        let error_f = (dot(&fock_bar, &v) - along_f).abs() / max_abs(&fock_bar);
        for (worst, error) in worst.iter_mut().zip([error_d, error_e, error_f]) {
            *worst = worst.max(error);
        }
        assert!(
            error_d <= BAR && error_e <= BAR && error_f <= BAR,
            "case {case}, n {n}, count {m}: D {error_d:e}, ε {error_e:e}, φ {error_f:e}"
        );
    }
    println!(
        "whole Jacobian: worst D {:e}, ε {:e}, φ {:e}",
        worst[0], worst[1], worst[2]
    );
}

/// `subspace` alone on `w = ∂⟨A, d dᵀ⟩/∂d = 2 A d`, a function of the kept
/// space only.
#[test]
fn subspace_alone_is_the_response_of_the_kept_space() {
    let mut rng = XorShiftRng::seed_from_u64(57550);
    let mut worst = 0.0_f64;
    for case in 0..CASES {
        let x = planted(&mut rng);
        let (n, m) = (x.n, x.pnos.len());
        let a = symmetric(&mut rng, n, 1.0);
        let two_a: Vec<f64> = a.iter().map(|x| 2.0 * x).collect();
        let d_bar = matmul(&two_a, (n, n), false, &x.pnos.transform, (n, m), false);
        let density_bar = subspace(PAIR, &x.density, &x.pnos, &d_bar).unwrap();
        let v = unit(symmetric(&mut rng, n, 1.0));
        let along = central(STEP, |h| {
            let density = moved(&x.density, h, &v);
            let d = Pnos::at_count(&density, &x.paos, m).unwrap().transform;
            dot(&a, &matmul(&d, (n, m), false, &d, (n, m), true))
        });
        let error = (dot(&density_bar, &v) - along).abs() / max_abs(&density_bar);
        worst = worst.max(error);
        assert!(error <= BAR, "case {case}, n {n}, count {m}: {error:e}");
    }
    println!("subspace alone: worst {worst:e}");
}

/// The largest element of the antisymmetric part of `dᵀ d̄`, over `d̄`'s.
fn asymmetry(pnos: &Pnos, d_bar: &[f64]) -> f64 {
    let (n, m) = (pnos.n, pnos.len());
    let dd = matmul(&pnos.transform, (n, m), true, d_bar, (n, m), false);
    let largest = (0..m * m).fold(0.0_f64, |s, x| {
        s.max((dd[x] - dd[x / m + (x % m) * m]).abs())
    });
    largest / max_abs(d_bar)
}

/// For an energy, `absorb_fock` then `subspace` is the whole response: the
/// semicanonical pair energy in the PNOs as a function of `(D, ε)` at fixed
/// K. The same adjoints through `canonical` agree, and `subspace` with the
/// off-diagonal of `f̄` dropped does not.
#[test]
fn an_energy_needs_no_canonical_response() {
    let mut rng = XorShiftRng::seed_from_u64(57551);
    let mut worst = [0.0_f64; 5];
    let mut diagonal_alone = 0.0_f64;
    for case in 0..CASES {
        let x = planted(&mut rng);
        let (n, m) = (x.n, x.pnos.len());
        let k = random(&mut rng, n * n, 0.1);
        let input = Input {
            pair: PAIR,
            exchange: &k,
            energies: &x.paos,
            f_ii: -0.8,
            f_jj: -0.5,
        };
        let mut out = InputAdjoint::zeros(n);
        let mut bar = PnoAdjoint::zeros(&x.pnos);
        pair_energy(&input, &x.pnos, 1.0, &mut out, &mut bar);

        // Through canonical, at the diagonal of f̄.
        let e_bar: Vec<f64> = (0..m).map(|a| bar.fock[a + a * m]).collect();
        let mut by_canonical = subspace(PAIR, &x.density, &x.pnos, &bar.transform).unwrap();
        let (rest, _) =
            canonical(PAIR, &x.density, &x.paos, &x.pnos, &bar.transform, &e_bar).unwrap();
        by_canonical
            .iter_mut()
            .zip(&rest)
            .for_each(|(a, b)| *a += b);

        // f̄'s diagonal alone.
        let mut wrong = bar.clone();
        for (y, f) in wrong.fock.iter_mut().enumerate() {
            if y % m != y / m {
                *f = 0.0;
            }
        }
        absorb_fock(&x.paos, &x.pnos, &mut wrong, &mut vec![0.0; n * n]);
        let wrong = subspace(PAIR, &x.density, &x.pnos, &wrong.transform).unwrap();

        absorb_fock(&x.paos, &x.pnos, &mut bar, &mut out.fock);
        assert!(bar.fock.iter().all(|&f| f == 0.0), "f̄ is absorbed");
        let symmetric_part = asymmetry(&x.pnos, &bar.transform);
        let density_bar = subspace(PAIR, &x.density, &x.pnos, &bar.transform).unwrap();

        let value = |density: &[f64], paos: &[f64]| {
            Pnos::at_count(density, paos, m)
                .unwrap()
                .pair_energy(&k, -0.8, -0.5, false)
        };
        let scale = max_abs(&density_bar);
        let v = unit(symmetric(&mut rng, n, 1.0));
        let along_d = central(STEP, |h| value(&moved(&x.density, h, &v), &x.paos));
        let error_d = (dot(&density_bar, &v) - along_d).abs() / scale;
        diagonal_alone = diagonal_alone.max((dot(&wrong, &v) - along_d).abs() / scale);
        let between = density_bar
            .iter()
            .zip(&by_canonical)
            .fold(0.0_f64, |s, (a, b)| s.max((a - b).abs()))
            / scale;
        let v = unit(random(&mut rng, n, 1.0));
        let along_e = central(STEP, |h| value(&x.density, &moved(&x.paos, h, &v)));
        let paos_bar = out.energies();
        let error_e = (dot(&paos_bar, &v) - along_e).abs() / max_abs(&paos_bar);
        let v = unit(symmetric(&mut rng, n, 1.0));
        let along_f = central(STEP, |h| {
            let (e, w) = basis(&x.paos, h, &v);
            Pnos::at_count(&carried(&x.density, &w, n), &e, m)
                .unwrap()
                .pair_energy(&carried(&k, &w, n), -0.8, -0.5, false)
        });
        let error_f = (dot(&out.fock, &v) - along_f).abs() / max_abs(&out.fock);
        let errors = [error_d, error_e, error_f, symmetric_part, between];
        for (worst, error) in worst.iter_mut().zip(errors) {
            *worst = worst.max(error);
        }
        assert!(
            error_d <= BAR && error_e <= BAR && error_f <= BAR,
            "case {case}, n {n}, count {m}: D {error_d:e}, ε {error_e:e}, φ {error_f:e}"
        );
        // Identities: rounding times the inverse gaps.
        assert!(
            symmetric_part <= 1e-12 && between <= 1e-10,
            "case {case}: dᵀ d̄ asymmetric by {symmetric_part:e}, canonical off by {between:e}"
        );
    }
    assert!(
        diagonal_alone > 1e3 * BAR,
        "ē alone is off by {diagonal_alone:e}"
    );
    println!(
        "energy: worst D {:e}, ε {:e}, φ {:e}, asymmetry of dᵀ d̄ {:e}, against canonical {:e}; ē alone \
         is off by {diagonal_alone:e}",
        worst[0], worst[1], worst[2], worst[3], worst[4]
    );
}

/// The chain the pair stage runs: `ΔE_PNO` of a pair in its K, ε, `F_ii`
/// and `F_jj`, the PNOs following, at the count of the widest gap, or
/// none kept in one pair of ten. The PNO energies are as close as they fall.
#[test]
fn the_correction_through_the_whole_pair() {
    let mut rng = XorShiftRng::seed_from_u64(57552);
    let mut worst = [0.0_f64; 4];
    let mut taken = 0;
    while taken < CASES {
        let diagonal = taken % 4 == 0;
        let n = rng.random_range(5..=20);
        let k = if diagonal {
            symmetric(&mut rng, n, 0.1)
        } else {
            random(&mut rng, n * n, 0.1)
        };
        let paos: Vec<f64> = (0..n).map(|_| rng.random_range(0.05..5.0)).collect();
        let f_ii = rng.random_range(-2.0..-0.3);
        let f_jj = if diagonal {
            f_ii
        } else {
            rng.random_range(-2.0..-0.3)
        };
        let d = pair_density(&amplitudes(&k, &paos, f_ii, f_jj), n, diagonal);
        let all = Pnos::at_count(&d, &paos, n).unwrap().occupations;
        let gap = |m: usize| (all[m - 1] - all[m]) / all[0];
        let widest = (1..n).max_by(|&a, &b| gap(a).total_cmp(&gap(b))).unwrap();
        let count = if taken % 10 == 9 { 0 } else { widest };
        if gap(widest) < GAP {
            continue;
        }
        taken += 1;

        let pair = if diagonal { [3, 3] } else { PAIR };
        let input = Input {
            pair,
            exchange: &k,
            energies: &paos,
            f_ii,
            f_jj,
        };
        let pnos = Pnos::at_count(&d, &paos, count).unwrap();
        let mut out = InputAdjoint::zeros(n);
        let mut bar = PnoAdjoint::zeros(&pnos);
        correction(&input, &pnos, &mut out, &mut bar);
        absorb_fock(&paos, &pnos, &mut bar, &mut out.fock);
        let density_bar = subspace(pair, &d, &pnos, &bar.transform).unwrap();
        density(&input, &density_bar, &mut out);

        let value = |k: &[f64], paos: &[f64], f: &[f64]| {
            pair_at_count(k, paos, f[0], f[1], diagonal, count)
                .unwrap()
                .correction
        };
        let f = [f_ii, f_jj];
        let v = unit(random(&mut rng, n * n, 1.0));
        let along = central(STEP, |h| value(&moved(&k, h, &v), &paos, &f));
        let error_k = (dot(&out.exchange, &v) - along).abs() / max_abs(&out.exchange);
        let v = unit(random(&mut rng, n, 1.0));
        let along = central(STEP, |h| value(&k, &moved(&paos, h, &v), &f));
        let paos_bar = out.energies();
        let error_e = (dot(&paos_bar, &v) - along).abs() / max_abs(&paos_bar);
        let v = unit(symmetric(&mut rng, n, 1.0));
        let along = central(STEP, |h| {
            let (e, w) = basis(&paos, h, &v);
            value(&carried(&k, &w, n), &e, &f)
        });
        let error_phi = (dot(&out.fock, &v) - along).abs() / max_abs(&out.fock);
        let v = unit(random(&mut rng, 2, 1.0));
        let along = central(STEP, |h| value(&k, &paos, &moved(&f, h, &v)));
        let f_bar = [out.f_ii, out.f_jj];
        let error_f = (dot(&f_bar, &v) - along).abs() / max_abs(&f_bar);
        for (worst, error) in worst.iter_mut().zip([error_k, error_e, error_f, error_phi]) {
            *worst = worst.max(error);
            assert!(
                error <= BAR,
                "case {taken}, n {n}, count {count}: K {error_k:e}, ε {error_e:e}, F {error_f:e}, \
                 φ {error_phi:e}"
            );
        }
    }
    println!(
        "ΔE_PNO whole: worst K {:e}, ε {:e}, F {:e}, φ {:e}",
        worst[0], worst[1], worst[2], worst[3]
    );
}

/// Two equal occupations, one kept and one dropped: an error naming the
/// pair. The same two both kept are no error, and equal PNO energies are one
/// for `canonical` alone.
#[test]
fn a_degenerate_cut_is_an_error() {
    let mut rng = XorShiftRng::seed_from_u64(57553);
    let density = with_spectrum(&mut rng, &[1.0, 0.5, 0.5, 0.1, 0.01]);
    let paos = [0.3, 0.9, 1.4, 2.0, 3.1];
    let at = |count: usize| {
        let pnos = Pnos::at_count(&density, &paos, count).unwrap();
        let d_bar = vec![1.0; 5 * count];
        subspace(PAIR, &density, &pnos, &d_bar)
    };
    let error = at(2).expect_err("the cut splits a degenerate pair");
    assert!(error.to_string().contains("pair (3, 7)"), "{error}");
    assert!(at(3).is_ok());
    // Nothing kept, nothing dropped: no response.
    for count in [0, 5] {
        assert!(at(count).unwrap().iter().all(|&x| x == 0.0));
    }

    let paos = [0.7; 5];
    let pnos = Pnos::at_count(&density, &paos, 3).unwrap();
    let d_bar = vec![1.0; 15];
    assert!(subspace(PAIR, &density, &pnos, &d_bar).is_ok());
    let error = canonical(PAIR, &density, &paos, &pnos, &d_bar, &[1.0; 3])
        .expect_err("the PNO energies are equal");
    assert!(error.to_string().contains("pair (3, 7)"), "{error}");
}
