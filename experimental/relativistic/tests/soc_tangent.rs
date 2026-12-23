//! `fb_relativistic::soc_tangent` (#5649): the total derivative of a
//! spin-orbit coupling along a nuclear direction.
//!
//! - **The reorthonormalization's partial** at seeded random inputs:
//!   [`symmetric_gradient`] contracted with a seeded symmetric σ against a
//!   central difference of `s_IJ` under `C → C (1 + tσ)`, t = 1e-4, one
//!   Richardson level; bar 1e-8 relative to the directional derivative
//!   (`s` is a quartic in t, so only rounding is left, as for
//!   `soc_partials`' orbital check). Its antisymmetric twin `G − Gᵀ` is
//!   held to `Coupling::orbital_gradient`, 1e-12 of its largest element.
//! - **The tangent at the harness's point** (`reference/data/soc_harness/`,
//!   `notes/soc_harness.md`): `d SOC_IJ/dt = (d s_IJ/dt) / (2 SOC_IJ)` for
//!   (S₀, T₁) and (S₁, T₂), formaldehyde and thioformaldehyde, each of the
//!   three directions, Breit–Pauli and AMFI, against the harness's
//!   finite-difference totals; bar 1e-6 of the largest total over the
//!   directions (the harness's responses are held to 1e-6).

use std::time::Instant;

use fb_relativistic::molecules::{self, Contraction};
use fb_relativistic::soc_integral_gradient::Operator;
use fb_relativistic::soc_partials::Coupling;
use fb_relativistic::soc_tangent::{Point, Response, Tangent, symmetric_gradient};
use fb_relativistic::spin_rdm::{CiVector, strings};
use fb_relativistic::{amfi, soc};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

const STEP: f64 = 1e-4;
const SYMMETRIC_BAR: f64 = 1e-8;
const TWIN_BAR: f64 = 1e-12;
const TANGENT_BAR: f64 = 1e-6;

fn random(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `a b`, `a` `m × k`, `b` `k × n`, column-major.
fn product(a: &[f64], b: &[f64], m: usize, k: usize) -> Vec<f64> {
    let n = b.len() / k;
    let mut out = vec![0.0; m * n];
    for j in 0..n {
        for l in 0..k {
            let x = b[l + k * j];
            for i in 0..m {
                out[i + m * j] += a[i + m * l] * x;
            }
        }
    }
    out
}

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|k| a[k / n + n * (k % n)]).collect()
}

/// The Gram–Schmidt orthonormal columns of `a` (`n × n`), twice.
fn orthonormal(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    for _ in 0..2 {
        for j in 0..n {
            for i in 0..j {
                let overlap = dot(&a[n * i..n * (i + 1)], &a[n * j..n * (j + 1)]);
                for r in 0..n {
                    a[r + n * j] -= overlap * a[r + n * i];
                }
            }
            let norm = dot(&a[n * j..n * (j + 1)], &a[n * j..n * (j + 1)]).sqrt();
            a[n * j..n * (j + 1)].iter_mut().for_each(|x| *x /= norm);
        }
    }
    a
}

fn antisymmetric(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for q in 0..n {
        for p in 0..q {
            let x: f64 = rng.random_range(-1.0..1.0);
            m[p + n * q] = x;
            m[q + n * p] = -x;
        }
    }
    m
}

fn symmetric(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for q in 0..n {
        for p in 0..=q {
            let x: f64 = rng.random_range(-1.0..1.0);
            m[p + n * q] = x;
            m[q + n * p] = x;
        }
    }
    m
}

#[test]
fn symmetric_gradient_matches_a_difference_at_random_inputs() {
    let started = Instant::now();
    let mut rng = ChaCha8Rng::seed_from_u64(5649);
    let (nao, ncore, ncas) = (10, 2, 4);
    // S = V Λ Vᵀ, Λ in [0.5, 2), and C = V Λ^(−1/2) O: Cᵀ S C = 1.
    let v = orthonormal(random(&mut rng, nao * nao), nao);
    let lambda: Vec<f64> = (0..nao).map(|_| rng.random_range(0.5..2.0)).collect();
    let mut vl = v.clone();
    let mut vs = v.clone();
    for j in 0..nao {
        for i in 0..nao {
            vl[i + nao * j] *= lambda[j];
            vs[i + nao * j] /= lambda[j].sqrt();
        }
    }
    let s = product(&vl, &transpose(&v, nao), nao, nao);
    let o = orthonormal(random(&mut rng, nao * nao), nao);
    let orbitals = product(&vs, &o, nao, nao);
    let h = [(); 3].map(|()| antisymmetric(&mut rng, nao));
    let vector = |rng: &mut ChaCha8Rng, sector: [usize; 2]| {
        let len = strings(ncas, sector[0]).len() * strings(ncas, sector[1]).len();
        let c = random(rng, len);
        let norm = dot(&c, &c).sqrt();
        CiVector::new(ncas, sector, c.iter().map(|x| x / norm).collect()).unwrap()
    };
    let triplet = vector(&mut rng, [3, 1]);
    let triplet2 = vector(&mut rng, [3, 1]);
    let singlet = vector(&mut rng, [2, 2]);
    for (label, bra, ket) in [
        ("random (2,2)-(3,1) flip", &singlet, &triplet),
        ("random (3,1)-(3,1) difference", &triplet, &triplet2),
    ] {
        let coupling = |c: &[f64]| Coupling::new(c, nao, ncore, &h, bra, ket);
        let pair = coupling(&orbitals);
        let g = symmetric_gradient(&pair, &orbitals, nao, &h, &s);
        assert_eq!(g, transpose(&g, nao), "{label}: g^σ is symmetric");

        // G − Gᵀ, with G = (g^σ + twin) / 2 the general partial: the
        // rotation's g. Built here by the same algebra from P^k.
        let p = pair.operator_gradient();
        let mut x = vec![0.0; nao * nao];
        for (hk, pk) in h.iter().zip(&p) {
            let a = product(hk, &transpose(pk, nao), nao, nao);
            let b = product(&transpose(hk, nao), pk, nao, nao);
            x.iter_mut()
                .zip(a.iter().zip(&b))
                .for_each(|(o, (a, b))| *o += a + b);
        }
        let big = product(
            &transpose(&orbitals, nao),
            &product(&x, &product(&s, &orbitals, nao, nao), nao, nao),
            nao,
            nao,
        );
        let twin: Vec<f64> = big
            .iter()
            .zip(transpose(&big, nao))
            .map(|(a, b)| a - b)
            .collect();
        let rotation = pair.orbital_gradient();
        let twin_error = twin
            .iter()
            .zip(&rotation)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
            / largest(&rotation);
        println!("{label}: G − Gᵀ vs orbital_gradient {twin_error:.2e} (bar {TWIN_BAR:.0e})");
        assert!(twin_error <= TWIN_BAR, "{label}: {twin_error:e}");

        let sigma = symmetric(&mut rng, nao);
        let analytic = 0.5 * dot(&g, &sigma);
        let at = |t: f64| {
            let mut moved = sigma.iter().map(|x| t * x).collect::<Vec<_>>();
            (0..nao).for_each(|i| moved[i + nao * i] += 1.0);
            coupling(&product(&orbitals, &moved, nao, nao)).value()
        };
        let central = |t: f64| (at(t) - at(-t)) / (2.0 * t);
        let numeric = (4.0 * central(STEP / 2.0) - central(STEP)) / 3.0;
        let error = (analytic - numeric).abs() / analytic.abs();
        println!(
            "{label}: s_IJ {:.6e}, directional {analytic:.6e}, error {error:.2e} (bar {SYMMETRIC_BAR:.0e})",
            pair.value()
        );
        assert!(
            error <= SYMMETRIC_BAR,
            "{label}: {analytic:e} vs {numeric:e}, {error:e}"
        );
    }
    println!("random: {:.3} s", started.elapsed().as_secs_f64());
}

/// One molecule of the harness, both operators, both pairs, every
/// direction.
fn check_harness(name: &str) {
    let started = Instant::now();
    let dir = "soc_harness";
    let meta: Value = molecules::read_json(&format!("{dir}/{name}.json")).unwrap();
    let int = |key: &str| usize::try_from(meta[key].as_u64().unwrap()).unwrap();
    let (nao, ncore, ncas) = (int("nao"), int("ncore"), int("ncas"));
    assert_eq!(int("nmo"), nao);
    let read = |file: &str| {
        molecules::read_reference(&format!("{dir}/{name}_{file}"))
            .unwrap()
            .data
    };
    let state = |label: &str| {
        let entry = meta["states"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["label"] == label)
            .unwrap();
        let nelec = [0, 1].map(|k| usize::try_from(entry["nelec"][k].as_u64().unwrap()).unwrap());
        CiVector::new(ncas, nelec, read(&format!("ci_{label}"))).unwrap()
    };
    let pairs: Vec<[String; 2]> = meta["pairs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| [0, 1].map(|k| p[k].as_str().unwrap().to_owned()))
        .collect();
    let ndir = int("directions");

    let test = molecules::load(name).unwrap();
    let basis = test.basis(Contraction::Contracted).unwrap();
    assert_eq!(basis.nao_sphe() as usize, nao);
    let c = molecules::light_speed().unwrap();
    let orbitals = read("mo_coeff");
    let directions = read("directions");
    let ncoord = directions.len() / ndir;

    for op in ["pnucxp", "amfi"] {
        let (operator, h) = match op {
            "pnucxp" => (
                Operator::BreitPauli { effective: &[] },
                soc::breit_pauli(&basis, &soc::nuclear_charges(&test.molecule, &[]), c),
            ),
            _ => (
                Operator::Amfi,
                amfi::operator(&basis, &test.molecule, c).unwrap(),
            ),
        };
        let point = Point {
            basis: &basis,
            molecule: &test.molecule,
            light_speed: c,
            operator,
            h_ao: &h,
            orbitals: &orbitals,
            ncore,
        };
        let soc_ref = read(&format!("{op}_soc"));
        for (i, [bra, ket]) in pairs.iter().enumerate() {
            let label = format!("{name} {op} ({bra}, {ket})");
            let built = Instant::now();
            let tangent = Tangent::new(&point, &state(bra), &state(ket)).unwrap();
            let norm = tangent.value().sqrt();
            let value_error = (norm - soc_ref[i]).abs() / soc_ref[i];
            println!(
                "{label}: SOC {norm:.9e} vs committed {:.9e}, {value_error:.1e}; pieces {:.2} s",
                soc_ref[i],
                built.elapsed().as_secs_f64()
            );
            assert!(value_error <= 1e-8, "{label}: SOC {value_error:e}");

            let mut got = Vec::new();
            let mut want = Vec::new();
            for k in 0..ndir {
                let u = read(&format!("d{k}_u"));
                let dci = [bra, ket].map(|s| read(&format!("d{k}_dci_{s}")));
                let terms = tangent.along(
                    &directions[ncoord * k..ncoord * (k + 1)],
                    &Response {
                        u: &u,
                        ci: [&dci[0], &dci[1]],
                    },
                );
                let dsoc = terms.total() / (2.0 * norm);
                let total = read(&format!("d{k}_{op}_dsoc"))[i];
                println!(
                    "{label} d{k}: dSOC/dt {dsoc:.9e} vs {total:.9e}; ds/dt terms: integral {:.3e}, \
                     rotation {:.3e}, reorthonormalization {:.3e}, CI {:.3e} {:.3e}",
                    terms.integral,
                    terms.rotation,
                    terms.reorthonormalization,
                    terms.ci[0],
                    terms.ci[1]
                );
                got.push(dsoc);
                want.push(total);
            }
            let scale = largest(&want);
            let error = got
                .iter()
                .zip(&want)
                .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()))
                / scale;
            println!(
                "{label}: error {error:.2e} of the largest total {scale:.3e} (bar {TANGENT_BAR:.0e})"
            );
            assert!(error <= TANGENT_BAR, "{label}: {error:e} of {scale:e}");
        }
    }
    println!("{name}: {:.3} s", started.elapsed().as_secs_f64());
}

#[test]
fn tangent_matches_the_harness_on_formaldehyde() {
    check_harness("formaldehyde");
}

#[test]
fn tangent_matches_the_harness_on_thioformaldehyde() {
    check_harness("thioformaldehyde");
}
