//! The one-centre two-electron spin-orbit integrals (#5451) against PySCF's
//! `int2e_p1vxp1` on the atoms O, S and Br in contracted cc-pVDZ, and their
//! J, K1 and K2 contractions at a seeded random symmetric D against the same
//! contractions of PySCF's full array (`reference/so2e.py` writes both).
//! [`contract`] (#6163), which holds no such array, against
//! [`one_center`]'s on the same atoms, and against PySCF's on a synthetic
//! atom with two shells each of s, p, d and f.
//!
//! The reference carries each component's canonical elements (`μ > ν`,
//! `λ ≥ σ`); the rest follow by the antisymmetry in `μν` and the symmetry in
//! `λσ`, which the generator asserts on PySCF's array and this test on the
//! module's, so every element is compared. The bar is 1e-10 of the largest
//! element: the radial recursions' rounding; the module's two contractions
//! of the same integrals agree to 1e-13 of each matrix's largest.

use std::time::Instant;

use fb_basis::{BasisSet, Primitive, Shell, ShellStamp};
use fb_core::types::Double3;
use fb_relativistic::molecules::{self, Contraction};
use fb_relativistic::so2e::{Contracted, SpinOrbit2e, contract, one_center};

const BAR: f64 = 1e-10;
/// [`contract`] against [`one_center`]'s contraction, of each matrix's
/// largest element: the same terms summed in another order.
const ORDER_BAR: f64 = 1e-13;
const ATOMS: [&str; 3] = ["o", "s", "br"];
const AXES: [&str; 3] = ["x", "y", "z"];

fn basis(name: &str) -> BasisSet {
    molecules::load(name)
        .unwrap()
        .basis(Contraction::Contracted)
        .unwrap()
}

fn integrals(name: &str) -> (SpinOrbit2e, f64) {
    let basis = basis(name);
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
        check_against_pyscf(name, &got, n);
    }
}

/// Every matrix of `got` against `so2e/<name>_{j,k1,k2}`, each component by
/// its largest element.
fn check_against_pyscf(name: &str, got: &Contracted, n: usize) {
    for (label, value) in [("j", &got.j), ("k1", &got.k1), ("k2", &got.k2)] {
        let file = format!("so2e/{name}_{label}");
        let want = molecules::read_reference(&file).unwrap();
        assert_eq!(want.shape, [n, n, 3], "{file}");
        for (k, axis) in AXES.iter().enumerate() {
            let want = &want.data[k * n * n..(k + 1) * n * n];
            let error = relative_error(&value[k], want);
            println!("{file}_{axis:3} n {n:2}  {error:.2e}");
            assert!(
                error <= BAR,
                "{file} {axis}: {error:e} of the largest element"
            );
        }
    }
}

fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    worst / largest(want)
}

/// The synthetic atom's shells, normalized primitives as the generator's.
fn synthetic() -> Vec<Shell> {
    let meta = molecules::read_json("so2e/synthetic_shells.json").unwrap();
    let origin = Double3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    meta["shells"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let primitive = Primitive {
                exponent: s["exponent"].as_f64().unwrap(),
                coefficient: 1.0,
            };
            let l = i32::try_from(s["l"].as_i64().unwrap()).unwrap();
            ShellStamp::new(l, vec![primitive])
                .primitive_normalized()
                .place(origin)
        })
        .collect()
}

#[test]
fn contract_matches_the_stored_integrals() {
    let mut cases: Vec<(&str, Vec<Shell>)> = ATOMS
        .iter()
        .map(|&name| (name, basis(name).shells().to_vec()))
        .collect();
    cases.push(("synthetic", synthetic()));
    for (name, shells) in &cases {
        let stored = one_center(shells);
        let n = stored.n;
        let symmetric = molecules::read_reference(&format!("so2e/{name}_density"))
            .unwrap()
            .data;
        // Any D is taken: rows scaled apart break its symmetry.
        let general: Vec<f64> = symmetric
            .iter()
            .enumerate()
            .map(|(at, v)| v * (1.0 + ((at % n) as f64 / n as f64)))
            .collect();
        for (label, d) in [("symmetric", &symmetric), ("general", &general)] {
            let want = stored.contract(d);
            let got = contract(shells, d);
            for (matrix, got, want) in [
                ("j", &got.j, &want.j),
                ("k1", &got.k1, &want.k1),
                ("k2", &got.k2, &want.k2),
            ] {
                let error = got
                    .iter()
                    .zip(want)
                    .map(|(g, w)| relative_error(g, w))
                    .fold(0.0, f64::max);
                println!("{name} {label} D, {matrix}: {error:.2e}");
                assert!(error <= ORDER_BAR, "{name} {label} {matrix}: {error:e}");
            }
        }
    }
}

#[test]
fn contract_is_bitwise_the_same_at_any_thread_count() {
    let shells = synthetic();
    let d = molecules::read_reference("so2e/synthetic_density")
        .unwrap()
        .data;
    let bits = |threads: usize| -> Vec<u64> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let c = pool.install(|| contract(&shells, &d));
        [&c.j, &c.k1, &c.k2]
            .into_iter()
            .flatten()
            .flatten()
            .map(|v| v.to_bits())
            .collect()
    };
    let one = bits(1);
    for threads in [3, 4] {
        assert!(bits(threads) == one, "{threads} threads change a bit");
    }
}

#[test]
fn f_shells_match_pyscf() {
    let shells = synthetic();
    let n = shells
        .iter()
        .map(|s| s.function_count_sphe() as usize)
        .sum::<usize>();
    let d = molecules::read_reference("so2e/synthetic_density").unwrap();
    assert_eq!(d.shape, [n, n]);
    check_against_pyscf("synthetic", &contract(&shells, &d.data), n);
}
