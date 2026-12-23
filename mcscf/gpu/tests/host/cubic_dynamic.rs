//! `fb_mcscf::cubic::dynamic::products` (`docs/casscf_cubic.md`, "Dynamic
//! weights", eq. dw), host arithmetic on per-root scalars:
//!
//! - **check (a)**: at seeded random energies, two and three roots, β = 3
//!   and 10 Eh⁻¹, and seeded random cubic polynomials E_s(δ) and a_r(δ) in
//!   three coordinates, P + Σ_r w_r a_{r,xyz} + Σ_s u_s D_xyz E_s, u =
//!   W′ᵀ a, against the central third difference of f(δ) = Σ_r
//!   w_r(E(δ)) a_r(δ) in (δ_x, δ_y, δ_z), every one of the 27 entries. w
//!   is not polynomial in δ, so the difference is a Richardson one over
//!   three steps, h = c/β with c = 0.02, 0.01 and 0.005 (the weights are
//!   functions of β (E − E_0)): the largest miss quarters as h halves, each
//!   ratio in [3.9, 4.1], and the finer Richardson value is held to twice
//!   its error bar, the truncation |R₀₁ − R₁₂| / 15 (its error −B h⁴/4,
//!   sixteenfold at the coarser pair) plus its rounding, 5/3 of the eight
//!   values' 2 ε m / h³, m the size of f. No stationarity is used. The
//!   energies are `dynamic_weights_third.rs`'s: no step reaches a tie.
//! - **the harness** (`dw_casscf_cubic.json`,
//!   `tools/emit/casscf_cubic_prototype.py`, β = 3 and 10): from its own
//!   energies, `de_x`, `de_xy`, `a_r`, `a_x` and `a_xy`, P at a_r = 0
//!   against `dw_splits` and P at a_{r,x} = a_{r,xy} = 0 against `dw_w`
//!   less Σ_s u_s `de_xyz`[s], each within twice its error bar (P is linear
//!   in the three together). Control: the second less `dw_w3`, W‴'s term,
//!   misses by more than ten times its bar.
//! - **fixed weights**: one root's W′, W″ and W‴ are exactly 0, and so is
//!   P, the path agreement the dynamic cubic rests on.

#![allow(clippy::disallowed_macros, reason = "a test's own small host arrays")]

use std::path::{Path, PathBuf};

use fb_mcscf::cubic::dynamic::{Roots, products};
use fb_mcscf::dynamic_weights::DynamicWeights;
use serde_json::Value;

/// The ladder's steps in β (E − E_0).
const STEPS: [f64; 3] = [0.02, 0.01, 0.005];
/// Check (a)'s coordinates.
const N: usize = 3;

/// splitmix64's stream from `seed`, uniform in [-1, 1).
fn seeded(seed: u64, n: usize) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            2.0 * (z >> 11) as f64 / (1_u64 << 53) as f64 - 1.0
        })
        .collect()
}

/// `n` roots' energies from `seed` at β, hartree, the least at a seeded
/// place and the rest at least 0.2/β above it.
fn energies(seed: u64, n: usize, beta: f64) -> Vec<f64> {
    let u = seeded(seed, n + 1);
    let least = ((u[n] + 1.0) / 2.0 * n as f64) as usize % n;
    (0..n)
        .map(|r| {
            if r == least {
                -1.0
            } else {
                -1.0 + (0.2 + 1.5 * u[r].abs()) / beta
            }
        })
        .collect()
}

fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

fn missed(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// A polynomial's derivatives at 0 for `r` quantities in `N` coordinates,
/// seeded: the first at `q + r x`, the second and third symmetric at
/// `q + r (x + N y)` and `q + r (x + N (y + N z))`.
struct Cubic {
    first: Vec<f64>,
    second: Vec<f64>,
    third: Vec<f64>,
}

impl Cubic {
    fn seeded(seed: u64, r: usize) -> Cubic {
        let s = seeded(seed, r * (N + N * N + N * N * N));
        let (first, rest) = s.split_at(r * N);
        let (second, third) = rest.split_at(r * N * N);
        let second = (0..r * N * N)
            .map(|at| {
                let (q, x, y) = (at % r, at / r % N, at / r / N);
                (second[q + r * (x + N * y)] + second[q + r * (y + N * x)]) / 2.0
            })
            .collect();
        let third = (0..r * N * N * N)
            .map(|at| {
                let (q, i) = (at % r, at / r);
                let (x, y, z) = (i % N, i / N % N, i / (N * N));
                let t = |a: usize, b: usize, c: usize| third[q + r * (a + N * (b + N * c))];
                (t(x, y, z) + t(x, z, y) + t(y, x, z) + t(y, z, x) + t(z, x, y) + t(z, y, x)) / 6.0
            })
            .collect();
        Cubic {
            first: first.to_vec(),
            second,
            third,
        }
    }

    /// The `r` values at δ, each at 0 equal to `base`'s.
    fn at(&self, base: &[f64], d: [f64; N]) -> Vec<f64> {
        let r = base.len();
        (0..r)
            .map(|q| {
                let mut v = base[q];
                for x in 0..N {
                    v += self.first[q + r * x] * d[x];
                    for y in 0..N {
                        v += self.second[q + r * (x + N * y)] * d[x] * d[y] / 2.0;
                        for z in 0..N {
                            v += self.third[q + r * (x + N * (y + N * z))] * d[x] * d[y] * d[z]
                                / 6.0;
                        }
                    }
                }
                v
            })
            .collect()
    }
}

#[test]
fn the_products_match_the_third_difference_of_the_weighted_sum() {
    for beta in [3.0, 10.0] {
        for r in [2, 3] {
            for seed in [1, 2, 3] {
                let seed = seed + 10 * r as u64;
                let e = energies(seed, r, beta);
                let a0 = seeded(200 + seed, r);
                let (de, da) = (Cubic::seeded(300 + seed, r), Cubic::seeded(400 + seed, r));
                let dw = DynamicWeights::new(beta).unwrap();
                let f = |d: [f64; N]| -> f64 {
                    let w = dw.weights(&de.at(&e, d));
                    w.iter().zip(da.at(&a0, d)).map(|(w, a)| w * a).sum()
                };
                let p = products(
                    dw,
                    &Roots {
                        energies: &e,
                        energy_x: &de.first,
                        energy_xy: &de.second,
                        a: &a0,
                        a_x: &da.first,
                        a_xy: &da.second,
                    },
                );
                let (w, w1) = (dw.weights(&e), dw.jacobian(&e));
                let u: Vec<f64> = (0..r)
                    .map(|s| (0..r).map(|q| a0[q] * w1[q + r * s]).sum())
                    .collect();
                // P at (x N + y) N + z, the third derivatives at x + N (y + N z).
                let analytic: Vec<f64> = (0..N * N * N)
                    .map(|at| {
                        let (x, y, z) = (at / (N * N), at / N % N, at % N);
                        let xyz = x + N * (y + N * z);
                        let linear: f64 = (0..r)
                            .map(|q| w[q] * da.third[q + r * xyz] + u[q] * de.third[q + r * xyz])
                            .sum();
                        p[at] + linear
                    })
                    .collect();
                let stencil = |h: f64| -> Vec<f64> {
                    (0..N * N * N)
                        .map(|at| {
                            let on = [at / (N * N), at / N % N, at % N];
                            let mut sum = 0.0;
                            for signs in 0..8_usize {
                                let (mut d, mut sign) = ([0.0; N], 1.0);
                                for (bit, &i) in on.iter().enumerate() {
                                    let up = signs >> bit & 1 == 0;
                                    d[i] += if up { h } else { -h };
                                    sign *= if up { 1.0 } else { -1.0 };
                                }
                                sum += sign * f(d);
                            }
                            sum / (2.0 * h).powi(3)
                        })
                        .collect()
                };
                let what = format!("P at β {beta} {e:?}");
                let d: Vec<Vec<f64>> = STEPS.iter().map(|c| stencil(c / beta)).collect();
                let misses: Vec<f64> = d.iter().map(|d| missed(d, &analytic)).collect();
                for pair in misses.windows(2) {
                    let ratio = pair[0] / pair[1];
                    assert!(
                        (3.9..=4.1).contains(&ratio),
                        "{what}: the misses {misses:?} do not quarter ({ratio})"
                    );
                }
                let richardson = |fine: &[f64], coarse: &[f64]| -> Vec<f64> {
                    (fine.iter().zip(coarse))
                        .map(|(f, c)| (4.0 * f - c) / 3.0)
                        .collect()
                };
                let (coarse, fine) = (richardson(&d[1], &d[0]), richardson(&d[2], &d[1]));
                let size = 1.0 + largest(&a0);
                let rounding = 5.0 * f64::EPSILON * size / (STEPS[2] / beta).powi(3);
                let error_bar = missed(&coarse, &fine) / 15.0 + rounding;
                let got = missed(&fine, &analytic);
                println!(
                    "{what}: off {got:.3e} of {:.3e}, error bar {error_bar:.3e}",
                    largest(&analytic)
                );
                assert!(
                    got <= 2.0 * error_bar,
                    "{what}: Richardson misses by {got:e}, over twice {error_bar:e}"
                );
            }
        }
    }
}

fn data(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&data(file)).expect("the array").data
}

#[test]
fn the_products_are_the_harnesss_at_beta_3_and_10() {
    let text = std::fs::read_to_string(data("dw_casscf_cubic.json")).expect("the harness");
    let harness: Value = serde_json::from_str(&text).unwrap();
    for case in harness["cases"].as_array().expect("cases") {
        let beta = case["beta"].as_f64().expect("β");
        let e: Vec<f64> = (case["energies"].as_array().expect("energies").iter())
            .map(|x| x.as_f64().expect("an energy"))
            .collect();
        let (r, n) = (e.len(), case["n"].as_u64().expect("n") as usize);
        let array = |key: &str| {
            let entry = &case["arrays"][key];
            let bar = entry["error_bar"].as_f64().expect(key);
            (read(entry["file"].as_str().expect(key)), bar)
        };
        let ((de_x, _), (de_xy, _), (de_xyz, _)) = (array("de_x"), array("de_xy"), array("de_xyz"));
        let ((a, _), (a_x, _), (a_xy, _), (u, _)) =
            (array("a_r"), array("a_x"), array("a_xy"), array("u"));
        let ((splits, splits_bar), (dw_w, w_bar), (w3, _)) =
            (array("dw_splits"), array("dw_w"), array("dw_w3"));
        let dw = DynamicWeights::new(beta).unwrap();
        let (zero_r, zero_x, zero_xy) = (vec![0.0; r], vec![0.0; r * n], vec![0.0; r * n * n]);
        let at = |a: &[f64], a_x: &[f64], a_xy: &[f64]| -> Vec<f64> {
            let p = products(
                dw,
                &Roots {
                    energies: &e,
                    energy_x: &de_x,
                    energy_xy: &de_xy,
                    a,
                    a_x,
                    a_xy,
                },
            );
            // Into the harness's x + n (y + n z).
            (0..n * n * n)
                .map(|i| {
                    let (x, y, z) = (i % n, i / n % n, i / (n * n));
                    p[(x * n + y) * n + z]
                })
                .collect()
        };
        let weights: Vec<f64> = (0..n * n * n)
            .map(|i| dw_w[i] - (0..r).map(|s| u[s] * de_xyz[s + r * i]).sum::<f64>())
            .collect();
        let name = case["name"].as_str().expect("a name");
        for (what, got, want, bar) in [
            ("the splits", at(&zero_r, &a_x, &a_xy), &splits, splits_bar),
            ("the weights'", at(&a, &zero_x, &zero_xy), &weights, w_bar),
        ] {
            let off = missed(&got, want);
            println!(
                "{name} {what}: off {off:.3e} of {:.3e}, bar {:.3e}",
                largest(want),
                2.0 * bar
            );
            assert!(
                off <= 2.0 * bar,
                "{name} {what}: off {off:e}, over {:e}",
                2.0 * bar
            );
        }
        let without: Vec<f64> = (at(&a, &zero_x, &zero_xy).iter().zip(&w3))
            .map(|(p, w3)| p - w3)
            .collect();
        let off = missed(&without, &weights);
        println!("{name} without W‴: off {off:.3e}");
        assert!(
            off > 20.0 * w_bar,
            "{name}: without W‴ the weights' term misses by only {off:e}"
        );
    }
}

#[test]
fn one_root_has_no_products() {
    let dw = DynamicWeights::new(3.0).unwrap();
    let e = [-1.0];
    for w in [dw.jacobian(&e), dw.hessian(&e), dw.third(&e)] {
        assert!(w.iter().all(|&w| w == 0.0), "one root's derivatives {w:?}");
    }
    let s = seeded(7, 3 * (1 + N + N * N));
    let roots = Roots {
        energies: &e,
        energy_x: &s[..N],
        energy_xy: &s[N..N + N * N],
        a: &s[N + N * N..N + N * N + 1],
        a_x: &s[N + N * N + 1..2 * N + N * N + 1],
        a_xy: &s[2 * N + N * N + 1..2 * N + 2 * N * N + 1],
    };
    let p = products(dw, &roots);
    assert_eq!(p.len(), N * N * N);
    assert!(p.iter().all(|&p| p == 0.0), "P at one root: {p:?}");
}
