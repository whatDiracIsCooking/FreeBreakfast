//! What the oracle comparisons share: seeded random orthogonal matrices and
//! amplitudes, and a molecule's undressed dense integrals in its canonical
//! or localized orbitals.

#![allow(dead_code)] // Each test file uses its own part.

use fb_dlpno_ccsd::dense::{Amplitudes, Integrals};
use fb_dlpno_ccsd::linalg::{eigh, inverse_sqrt, matmul};
use fb_dlpno_mp2::molecules::{Golden, TestMolecule};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

pub fn rng(seed: u64) -> XorShiftRng {
    XorShiftRng::seed_from_u64(seed)
}

pub fn random(rng: &mut XorShiftRng, n: usize, scale: f64) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-scale..scale)).collect()
}

/// A random orthogonal `n × n` matrix: the eigenvectors of a random
/// symmetric one, orthonormalized once more to rounding.
pub fn orthogonal(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let x = random(rng, n * n, 1.0);
    let s: Vec<f64> = (0..n * n)
        .map(|at| x[at] + x[at / n + n * (at % n)])
        .collect();
    let (_, u) = eigh(&s, n).unwrap();
    let gram = matmul(&u, (n, n), true, &u, (n, n), false);
    let fix = inverse_sqrt(&gram, n).unwrap();
    matmul(&u, (n, n), false, &fix, (n, n), false)
}

/// Random amplitudes of a molecule's magnitude (elements up to 0.05), with
/// `t_ij^ab = t_ji^ba`.
pub fn amplitudes(rng: &mut XorShiftRng, o: usize, v: usize) -> Amplitudes {
    let t1 = random(rng, o * v, 0.05);
    let mut t2 = vec![0.0; o * o * v * v];
    for j in 0..o {
        for i in 0..=j {
            for b in 0..v {
                for a in 0..v {
                    let x = rng.random_range(-0.05..0.05);
                    t2[a + v * (b + v * (i + o * j))] = x;
                    t2[b + v * (a + v * (j + o * i))] = x;
                }
            }
        }
    }
    Amplitudes { o, v, t1, t2 }
}

pub fn diagonal(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    (0..n * n)
        .map(|at| {
            if at.is_multiple_of(n + 1) {
                values[at / n]
            } else {
                0.0
            }
        })
        .collect()
}

/// `molecule`'s undressed integrals in the golden's canonical orbitals.
pub fn canonical(molecule: &TestMolecule) -> Integrals {
    canonical_of(molecule, &molecule.golden().unwrap())
}

/// The same in `golden`'s, which may be an SCF computed here.
pub fn canonical_of(molecule: &TestMolecule, golden: &Golden) -> Integrals {
    Integrals::new(
        molecule,
        golden.valence(),
        golden.virtuals(),
        &diagonal(golden.valence_energies()),
        &diagonal(golden.virtual_energies()),
    )
    .unwrap()
}

pub fn norm(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

pub fn max_abs(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, x| f64::max(m, x.abs()))
}

/// `‖a − b‖ / ‖b‖`.
pub fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let difference: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    norm(&difference) / norm(b)
}
