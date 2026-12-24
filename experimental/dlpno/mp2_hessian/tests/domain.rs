//! A fixed-rank domain's tangent (#6099) against the central difference of
//! `Paos::domain_at_rank`.
//!
//! The domains are `../mp2_gradient/tests/pao.rs`'s: overlap eigenvalues
//! from 1 down to 1e-3 kept, the largest dropped 1e-4 below, among PAOs of
//! another atom; the quasi-canonical energies separated, or in exact pairs;
//! and some with nothing dropped. S̃ and F̃ move at once, each along its own
//! unit direction. What is compared does not depend on which orthonormal
//! PAOs of the span are taken: `T Tᵀ` and `T φ Tᵀ`.
//!
//! The bar, by the issue: [`BAR`], 1e-5 of the tangent's largest element, at
//! that file's step for a domain, [`STEP`]. The span turns by `h / gap`,
//! 1e-4, so the two-point difference truncates at 1e-8; the rest is the
//! forward's rounding over the step. `notes/domain.md` has the scan.
//!
//! `(Tᵀ S̃ T)^v = 0` to [`ORTHONORMAL`], the issue's 1e-12, of the size of
//! what cancels in it, `|T^v|ᵀ |S̃| |T|`: an identity, so rounding.
//! `notes/domain.md` has the step scan.

use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::pao::{Domain, Paos};
use fb_dlpno_mp2_hessian::domain::domain_tangent;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-5;
const STEP: f64 = 1e-8;
const ORTHONORMAL: f64 = 1e-12;
const CASES: usize = 100;

fn uniform(rng: &mut XorShiftRng, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn symmetrized(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[k / n + (k % n) * n]))
        .collect()
}

fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    symmetrized(&uniform(rng, n * n), n)
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn moved(x: &[f64], h: f64, v: &[f64]) -> Vec<f64> {
    x.iter().zip(v).map(|(x, v)| x + h * v).collect()
}

/// `A B` of `n × n` matrices, B transposed when asked.
fn product(a: &[f64], b: &[f64], n: usize, transpose_b: bool) -> Vec<f64> {
    matmul(a, (n, n), false, b, (n, n), transpose_b)
}

fn scaled_columns(a: &[f64], w: &[f64]) -> Vec<f64> {
    let n = a.len() / w.len();
    let mut out = a.to_vec();
    for (column, w) in out.chunks_exact_mut(n).zip(w) {
        column.iter_mut().for_each(|x| *x *= w);
    }
    out
}

/// The PAOs of a hand-made domain, `atom` theirs.
fn paos_of(s: &[f64], f: &[f64], atoms: &[usize]) -> Paos {
    Paos {
        nao: atoms.len(),
        coefficients: Vec::new(),
        overlap: s.to_vec(),
        fock: f.to_vec(),
        atoms: atoms.to_vec(),
    }
}

/// A seeded domain on atom 1 among PAOs of atom 0 too: its overlap
/// `Q diag(s) Qᵀ` with s_max = 1, the kept eigenvalues down to 1e-3 and
/// the largest of the `x` dropped 1e-4 below them; its Fock block's quasi-canonical
/// energies 1e-2 apart or more, or in exact pairs when `degenerate`.
struct Case {
    paos: Paos,
    rank: usize,
}

impl Case {
    fn new(rng: &mut XorShiftRng, degenerate: bool, x: usize) -> Case {
        let m = rng.random_range(2..12);
        let d = m + x;
        // Descending: 1, …, 1e-3 | 9e-4, ….
        let mut values = vec![1.0];
        values.extend((2..m).map(|_| 10.0_f64.powf(rng.random_range(-3.0..0.0))));
        values.push(1e-3);
        values.extend((0..x.min(1)).map(|_| 9e-4));
        values.extend((1..x).map(|_| 10.0_f64.powf(rng.random_range(-6.0..-3.1))));
        let roots: Vec<f64> = values.iter().map(|s| s.sqrt()).collect();
        let (_, q) = eigh(&symmetric(rng, d), d).unwrap();
        // The Fock block in the scaled eigenvectors: planted energies in
        // the kept block, anything outside it.
        let mut energies = vec![rng.random_range(0.1..0.3)];
        while energies.len() < m {
            let step = match (degenerate, energies.len()) {
                (true, k) if k % 2 == 1 => 0.0,
                (_, 1) => 0.01,
                _ => rng.random_range(0.01..0.3),
            };
            energies.push(energies.last().unwrap() + step);
        }
        let (_, w) = eigh(&symmetric(rng, m), m).unwrap();
        let kept = product(&scaled_columns(&w, &energies), &w, m, true);
        let mut phi = symmetric(rng, d);
        for b in 0..m {
            for a in 0..m {
                phi[a + b * d] = kept[a + b * m];
            }
        }
        let y = scaled_columns(&q, &roots);
        let s = symmetrized(&product(&y, &y, d, true), d);
        let f = symmetrized(&product(&product(&y, &phi, d, false), &y, d, true), d);
        // Among other PAOs, whose elements must stay untouched.
        let n = d + 4;
        let mut atoms = vec![1; n];
        for k in [0, 2, 3, n - 1] {
            atoms[k] = 0;
        }
        let at: Vec<usize> = (0..n).filter(|&k| atoms[k] == 1).collect();
        let mut full = [symmetric(rng, n), symmetric(rng, n)];
        for (full, block) in full.iter_mut().zip([&s, &f]) {
            for (b, &nu) in at.iter().enumerate() {
                for (a, &mu) in at.iter().enumerate() {
                    full[mu + nu * n] = block[a + b * d];
                }
            }
        }
        Case {
            paos: paos_of(&full[0], &full[1], &atoms),
            rank: m,
        }
    }

    /// The domain at overlap `s` and Fock `f`.
    fn domain(&self, s: &[f64], f: &[f64]) -> Domain {
        let paos = paos_of(s, f, &self.paos.atoms);
        paos.domain_at_rank(&[1], self.rank).unwrap()
    }
}

/// `X A Yᵀ`, X and Y `d × m`.
fn spread(x: &[f64], a: &[f64], y: &[f64], (d, m): (usize, usize)) -> Vec<f64> {
    let xa = matmul(x, (d, m), false, a, (m, m), false);
    matmul(&xa, (d, m), false, y, (d, m), true)
}

fn diagonal(values: &[f64]) -> Vec<f64> {
    let m = values.len();
    let mut out = vec![0.0; m * m];
    (0..m).for_each(|a| out[a * (m + 1)] = values[a]);
    out
}

/// `T Tᵀ` and `T φ Tᵀ`.
fn frame_free(domain: &Domain) -> [Vec<f64>; 2] {
    let (dims, t) = ((domain.paos.len(), domain.len()), &domain.transform);
    let one = diagonal(&vec![1.0; domain.len()]);
    [one, diagonal(&domain.energies)].map(|a| spread(t, &a, t, dims))
}

/// The worst errors in `T Tᵀ` and `T φ Tᵀ`, and the worst element of
/// `(Tᵀ S̃ T)^v` over the largest of `|T^v|ᵀ |S̃| |T|`, over [`CASES`]
/// domains.
fn worst(seed: u64, degenerate: bool) -> [f64; 3] {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let mut worst = [0.0_f64; 3];
    let mut of_metric = 0.0_f64;
    for index in 0..CASES {
        let case = Case::new(&mut rng, degenerate, index % 6);
        let n = case.paos.nao;
        let (s, f) = (&case.paos.overlap, &case.paos.fock);
        let v = [unit(symmetric(&mut rng, n)), unit(symmetric(&mut rng, n))];
        let domain = case.domain(s, f);
        let dims @ (d, m) = (domain.paos.len(), domain.len());
        let tangent = domain_tangent(&case.paos, &domain, [&v[0], &v[1]]).expect("a gap");
        assert_eq!(tangent.span.is_some(), d > m);
        if let Some(span) = &tangent.span {
            assert!((span.gap() - 1e-4).abs() <= 1e-13);
        }

        let [plus, minus] = [STEP, -STEP]
            .map(|h| frame_free(&case.domain(&moved(s, h, &v[0]), &moved(f, h, &v[1]))));
        let (t, t_v) = (&domain.transform, &tangent.transform);
        let zero = vec![0.0; m * m];
        let mut errors = [0.0; 3];
        for (k, (a, a_v)) in [
            (diagonal(&vec![1.0; m]), &zero),
            (diagonal(&domain.energies), &tangent.fock),
        ]
        .iter()
        .enumerate()
        {
            let mut out = spread(t, a_v, t, dims);
            out = moved(&out, 1.0, &spread(t_v, a, t, dims));
            out = moved(&out, 1.0, &spread(t, a, t_v, dims));
            let central: Vec<f64> = moved(&plus[k], -1.0, &minus[k])
                .iter()
                .map(|x| x / (2.0 * STEP))
                .collect();
            errors[k] = max_abs(&moved(&out, -1.0, &central)) / max_abs(&out);
            assert!(errors[k] <= BAR, "case {index}, {k}: {:e}", errors[k]);
        }

        // T^vᵀ S̃ T + Tᵀ S̃^v T + Tᵀ S̃ T^v, S̃'s block gathered here.
        let gathered = |full: &[f64]| -> Vec<f64> {
            let list = &domain.paos;
            (0..d * d)
                .map(|k| full[list[k % d] + list[k / d] * n])
                .collect()
        };
        let s_t = matmul(&gathered(s), (d, d), false, t, dims, false);
        let turned = matmul(t_v, dims, true, &s_t, dims, false);
        let sv_t = matmul(&gathered(&v[0]), (d, d), false, t, dims, false);
        let inside = matmul(t, dims, true, &sv_t, dims, false);
        let total = moved(&symmetrized(&inside, m), 2.0, &symmetrized(&turned, m));
        // The size of what cancels in the sum: |T^v|ᵀ |S̃| |T|.
        let size = |a: &[f64]| -> Vec<f64> { a.iter().map(|x| x.abs()).collect() };
        let s_t = matmul(&size(&gathered(s)), (d, d), false, &size(t), dims, false);
        let scale = max_abs(&matmul(&size(t_v), dims, true, &s_t, dims, false));
        errors[2] = max_abs(&total) / scale;
        of_metric = of_metric.max(max_abs(&total) / max_abs(&inside));
        assert!(
            errors[2] <= ORTHONORMAL,
            "case {index}: (Tᵀ S̃ T)^v {:e}",
            errors[2]
        );
        for (worst, error) in worst.iter_mut().zip(errors) {
            *worst = worst.max(error);
        }
    }
    println!("(Tᵀ S̃ T)^v over the largest of Tᵀ S̃^v T {of_metric:.1e}");
    worst
}

#[test]
fn separated_energies() {
    let [span, fock, metric] = worst(6099, false);
    println!("worst T Tᵀ {span:.1e}, T φ Tᵀ {fock:.1e}, (Tᵀ S̃ T)^v {metric:.1e}");
}

/// Every second energy equal to the one before it: the domain's orbitals
/// have no derivative of their own, the frame's have.
#[test]
fn degenerate_energies() {
    let [span, fock, metric] = worst(60990, true);
    println!("degenerate: worst T Tᵀ {span:.1e}, T φ Tᵀ {fock:.1e}, (Tᵀ S̃ T)^v {metric:.1e}");
}

/// A tie across the rank is an error naming the domain; ties inside each
/// set and among the energies are none, and an empty domain has no
/// tangent.
#[test]
fn a_tie_across_the_rank_is_an_error() {
    let run = |s: [f64; 4], rank: usize| {
        let paos = paos_of(&diagonal(&s), &diagonal(&[0.3; 4]), &[4, 4, 7, 7]);
        let domain = paos.domain_at_rank(&[7, 4], rank).expect("a rank");
        domain_tangent(&paos, &domain, [&[0.1; 16], &[0.1; 16]]).map_err(|e| e.to_string())
    };
    let error = run([1.0, 0.5, 0.5, 0.1], 2).expect_err("a tie");
    assert!(
        error.contains("the domain of atoms [4, 7] (2 of 4 PAOs)") && error.contains("rank 2"),
        "{error}"
    );
    assert!(run([1.0, 1.0, 0.5, 0.5], 2).is_ok());
    let empty = run([1.0, 1.0, 0.5, 0.5], 0).expect("nothing kept");
    assert!(empty.transform.is_empty() && empty.fock.is_empty() && empty.span.is_none());
}
