//! The one-centre two-electron spin-orbit integrals (#5451) against PySCF's
//! `int2e_p1vxp1` on the atoms O, S and Br in contracted cc-pVDZ, and their
//! J, K1 and K2 contractions at a seeded random symmetric D against the same
//! contractions of PySCF's full array (`reference/so2e.py` writes both).
//!
//! The reference carries each component's canonical elements (`μ > ν`,
//! `λ ≥ σ`); the rest follow by the antisymmetry in `μν` and the symmetry in
//! `λσ`, which the generator asserts on PySCF's array and this test on the
//! module's, so every element is compared. The bar is 1e-10 of the largest
//! element: the radial recursions' rounding.

use std::time::Instant;

use fb_relativistic::molecules::{self, Contraction};
use fb_relativistic::so2e::{SpinOrbit2e, one_center};

const BAR: f64 = 1e-10;
const ATOMS: [&str; 3] = ["o", "s", "br"];
const AXES: [&str; 3] = ["x", "y", "z"];

fn integrals(name: &str) -> (SpinOrbit2e, f64) {
    let basis = molecules::load(name)
        .unwrap()
        .basis(Contraction::Contracted)
        .unwrap();
    let start = Instant::now();
    let g = one_center(basis.shells());
    let seconds = start.elapsed().as_secs_f64();
    assert_eq!(g.n, basis.nao_sphe() as usize);
    (g, seconds)
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

#[test]
fn integrals_match_pyscf() {
    for name in ATOMS {
        let (g, seconds) = integrals(name);
        let n = g.n;
        for (k, axis) in AXES.iter().enumerate() {
            let file = format!("so2e/{name}_g{axis}");
            let want = molecules::read_reference(&file).unwrap();
            let (rows, cols) = (n * (n - 1) / 2, n * (n + 1) / 2);
            assert_eq!(want.shape, [rows, cols], "{file}");
            let scale = largest(&want.data);
            let mut worst = 0.0_f64;
            let mut symmetry = 0.0_f64;
            for lambda in 0..n {
                for sigma in 0..=lambda {
                    let col = lambda * (lambda + 1) / 2 + sigma;
                    for mu in 0..n {
                        for nu in 0..mu {
                            let row = mu * (mu - 1) / 2 + nu;
                            let got = g.get(k, mu, nu, lambda, sigma);
                            worst = worst.max((got - want.data[row + rows * col]).abs());
                        }
                    }
                    for mu in 0..n {
                        for nu in 0..n {
                            let v = g.get(k, mu, nu, lambda, sigma);
                            symmetry = symmetry
                                .max((v + g.get(k, nu, mu, lambda, sigma)).abs())
                                .max((v - g.get(k, mu, nu, sigma, lambda)).abs());
                        }
                    }
                }
            }
            let (error, symmetry) = (worst / scale, symmetry / scale);
            println!("{file:12} n {n:2}  {error:.2e}  symmetry {symmetry:.1e}  ({seconds:.2} s)");
            assert!(error <= BAR, "{file}: {error:e} of the largest element");
            assert!(symmetry <= BAR, "{file}: symmetry broken by {symmetry:e}");
        }
    }
}

#[test]
fn contractions_match_pyscf() {
    for name in ATOMS {
        let (g, _) = integrals(name);
        let n = g.n;
        let d = molecules::read_reference(&format!("so2e/{name}_density")).unwrap();
        assert_eq!(d.shape, [n, n]);
        let got = g.contract(&d.data);
        for (label, value) in [("j", &got.j), ("k1", &got.k1), ("k2", &got.k2)] {
            let file = format!("so2e/{name}_{label}");
            let want = molecules::read_reference(&file).unwrap();
            assert_eq!(want.shape, [n, n, 3], "{file}");
            for (k, axis) in AXES.iter().enumerate() {
                let want = &want.data[k * n * n..(k + 1) * n * n];
                let worst = value[k]
                    .iter()
                    .zip(want)
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                let error = worst / largest(want);
                println!("{file}_{axis:3} n {n:2}  {error:.2e}");
                assert!(
                    error <= BAR,
                    "{file} {axis}: {error:e} of the largest element"
                );
            }
        }
    }
}
