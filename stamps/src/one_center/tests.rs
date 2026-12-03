//! The one-center integrals against PySCF's (`tests/data/README.md`,
//! `one_center_integrals.json`): C in cc-pVTZ and Fe in cc-pVDZ with an
//! even-tempered aux set through l = 10.

use std::f64::consts::PI;

use fb_basis::{Primitive, Shell};
use fb_core::primitives::double_factorial_odd;
use fb_core::types::Double3;
use fb_io::basis::resolve_basis;
use serde_json::Value;

use super::*;

/// One block of `tensor` per record, its first index fastest: each index's
/// first function, count and stride.
fn block(tensor: &[f64], places: &[(usize, usize, usize)]) -> Vec<f64> {
    let mut offsets = vec![0];
    for &(first, count, stride) in places {
        let mut next = Vec::with_capacity(offsets.len() * count);
        for k in 0..count {
            next.extend(offsets.iter().map(|base| base + ((first + k) * stride)));
        }
        offsets = next;
    }
    offsets.iter().map(|&at| tensor[at]).collect()
}

/// `√⟨φ_m|φ_m⟩` of any of `shell`'s functions: under the tree's scale the
/// harmonics of one primitive pair overlap `(2l−1)!! (π/p)^{3/2} / (2p)^l`.
fn norm(shell: &Shell) -> f64 {
    let l = shell.angular_momentum();
    let mut sum = 0.0;
    for a in shell.primitives() {
        for b in shell.primitives() {
            let p = a.exponent + b.exponent;
            sum += a.coefficient
                * b.coefficient
                * double_factorial_odd((2 * l) - 1)
                * (PI / p).powf(1.5)
                / (2.0 * p).powi(l);
        }
    }
    sum.sqrt()
}

/// The highest aux momentum at which PySCF's `int2c2e` is itself within
/// 1e-12 of the closed form ([`two_center_is_the_closed_form`]): 4e-16 at
/// f, 6e-14 at g, 4e-14 at h, 2e-12 at i, 3e-10 at l = 10, over this file's
/// aux set.
const PYSCF_TWO_CENTER_MAX_L: i32 = 5;

/// Over one kind's records, the largest difference of a block's Frobenius
/// norm and of its largest element from PySCF's, relative to the block's
/// Schwarz bound `sqrt(‖(X|X)‖ ‖(Y|Y)‖)` (PySCF's diagonal blocks' norms),
/// and the largest relative to the element itself among those at least a
/// hundredth of that bound. `places` gives each record's index places, its
/// functions' norms and its two sides' diagonal block norms.
///
/// The bound, not the value, is the scale: a contracted value sums
/// thousands of primitive terms, and where the cc sets' general
/// contractions cancel (Fe's core against valence s) it is 1e-8 of the
/// terms it sums, so both PySCF's and this rounding error is a few ε of
/// the terms, 1e-10 of the value.
fn worst(
    tensor: &[f64],
    records: &[Value],
    places: impl Fn(&[usize]) -> (Vec<(usize, usize, usize)>, f64, [f64; 2]),
) -> (f64, f64) {
    let (mut bound, mut value): (f64, f64) = (0.0, 0.0);
    for record in records {
        let record = record.as_array().unwrap();
        let k = record.len() - 3;
        let shells: Vec<usize> = record[..k]
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let (places, scale, diagonal) = places(&shells);
        let schwarz = (diagonal[0] * diagonal[1]).sqrt();
        let values: Vec<f64> = block(tensor, &places).iter().map(|v| v / scale).collect();
        let want_norm = record[k].as_f64().unwrap();
        let at = record[k + 1].as_u64().unwrap() as usize;
        let want = record[k + 2].as_f64().unwrap();
        let got_norm = values.iter().map(|v| v * v).sum::<f64>().sqrt();
        bound = bound.max((got_norm - want_norm).abs() / schwarz);
        bound = bound.max((values[at] - want).abs() / schwarz);
        if want.abs() >= 0.01 * schwarz {
            value = value.max((values[at] - want).abs() / want.abs());
        }
    }
    (bound, value)
}

/// Each record's shell indices and its Frobenius norm, by indices.
fn norms(records: &Value) -> std::collections::HashMap<Vec<u64>, f64> {
    records
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let r = r.as_array().unwrap();
            let k = r.len() - 3;
            (
                r[..k].iter().map(|v| v.as_u64().unwrap()).collect(),
                r[k].as_f64().unwrap(),
            )
        })
        .collect()
}

/// Each case's four-, three- and two-center integrals, scaled to unit
/// functions, against PySCF's per block.
#[test]
fn matches_pyscf_per_block() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/one_center_integrals.json"
    );
    let reference: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let origin = Double3::default();
    let aux_max_l = reference["aux"]["max_l"].as_i64().unwrap() as i32;
    let mut aux = Vec::new();
    for l in 0..=aux_max_l {
        for e in reference["aux"]["exponents"].as_array().unwrap() {
            let exponent = e.as_f64().unwrap();
            aux.push(Shell::new(
                l,
                vec![Primitive {
                    exponent,
                    coefficient: 1.0,
                }],
                origin,
            ));
        }
    }
    let (aux_first, naux) = firsts(&aux);
    let aux_norm: Vec<f64> = aux.iter().map(norm).collect();

    for case in reference["cases"].as_array().unwrap() {
        let name = case["basis"].as_str().unwrap();
        let z = case["z"].as_i64().unwrap() as i32;
        let stamp = resolve_basis(name).unwrap().primitive_normalized();
        let shells: Vec<Shell> = stamp
            .shells_for(z)
            .unwrap()
            .iter()
            .map(|s| s.place(origin))
            .collect();
        // The same shells as PySCF's, in the same order.
        let listed = case["shells"].as_array().unwrap();
        assert_eq!(shells.len(), listed.len(), "{name} Z={z}");
        for (shell, entry) in shells.iter().zip(listed) {
            assert_eq!(
                i64::from(shell.angular_momentum()),
                entry[0].as_i64().unwrap()
            );
            let exponents: Vec<f64> = shell.primitives().iter().map(|p| p.exponent).collect();
            let want: Vec<f64> = entry[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| e.as_f64().unwrap())
                .collect();
            assert_eq!(exponents, want, "{name} Z={z}");
        }
        let (first, n) = firsts(&shells);
        let shell_norm: Vec<f64> = shells.iter().map(norm).collect();
        let count = |s: &Shell| s.function_count_sphe() as usize;

        let (pairs, singles) = (norms(&case["four_center"]), norms(&case["two_center"]));
        let pair = |a: usize, b: usize| pairs[&vec![a as u64, b as u64, a as u64, b as u64]];
        let single = |p: usize| singles[&vec![p as u64, p as u64]];
        let eri = four_center(&shells);
        let four = worst(&eri, case["four_center"].as_array().unwrap(), |s| {
            let places = (0..4)
                .map(|i| (first[s[i]], count(&shells[s[i]]), n.pow(i as u32)))
                .collect();
            let diagonal = [pair(s[0], s[1]), pair(s[2], s[3])];
            (places, s.iter().map(|&i| shell_norm[i]).product(), diagonal)
        });
        let three_tensor = three_center(&shells, &aux);
        let three = worst(
            &three_tensor,
            case["three_center"].as_array().unwrap(),
            |s| {
                let places = vec![
                    (first[s[0]], count(&shells[s[0]]), 1),
                    (first[s[1]], count(&shells[s[1]]), n),
                    (aux_first[s[2]], count(&aux[s[2]]), n * n),
                ];
                (
                    places,
                    shell_norm[s[0]] * shell_norm[s[1]] * aux_norm[s[2]],
                    [pair(s[0], s[1]), single(s[2])],
                )
            },
        );
        let metric = two_center(&aux);
        // PySCF's int2c2e drifts from the closed form past h (2e-12 at i,
        // 3e-10 at l = 10; `two_center_is_the_closed_form` has the rest).
        let accurate: Vec<Value> = case["two_center"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| {
                aux[r[0].as_u64().unwrap() as usize].angular_momentum() <= PYSCF_TWO_CENTER_MAX_L
            })
            .cloned()
            .collect();
        let two = worst(&metric, &accurate, |s| {
            let places = vec![
                (aux_first[s[0]], count(&aux[s[0]]), 1),
                (aux_first[s[1]], count(&aux[s[1]]), naux),
            ];
            (
                places,
                aux_norm[s[0]] * aux_norm[s[1]],
                [single(s[0]), single(s[1])],
            )
        });
        eprintln!(
            "{name} Z={z}: worst difference over the Schwarz bound 4c {:e}, 3c {:e}, 2c {:e}; \
             over the value, where it is a hundredth of the bound, 4c {:e}, 3c {:e}, 2c {:e}",
            four.0, three.0, two.0, four.1, three.1, two.1
        );
        assert!(
            four.0 <= 1e-12 && three.0 <= 1e-12 && two.0 <= 1e-12,
            "{name} Z={z}"
        );
    }
}

/// `(P|Q)` of two unit-normalized functions of one `(l, m)`, exponents a and
/// b, from the Fourier transform of a solid-harmonic Gaussian:
/// `π/(2l+1) (ab)^{−3/2} (4ab)^{l/2+5/4} (a+b)^{−(l+½)}`, every factor
/// positive; zero between different `(l, m)`. Through l = 10 at three
/// exponents, to 1e-12 relative: PySCF's `int2c2e` is not that close past
/// h.
#[test]
fn two_center_is_the_closed_form() {
    let exponents = [0.25, 1.0, 4.0];
    let mut worst: f64 = 0.0;
    for l in 0..=10 {
        let aux: Vec<Shell> = exponents
            .iter()
            .map(|&exponent| {
                let primitive = Primitive {
                    exponent,
                    coefficient: 1.0,
                };
                Shell::new(l, vec![primitive], Double3::default())
            })
            .collect();
        let metric = two_center(&aux);
        let nl = (2 * l as usize) + 1;
        let n = aux.len() * nl;
        let lf = f64::from(l);
        for (i, a) in aux.iter().enumerate() {
            for (j, b) in aux.iter().enumerate() {
                let (ea, eb) = (a.primitives()[0].exponent, b.primitives()[0].exponent);
                let exact = PI / ((2.0 * lf) + 1.0)
                    * (ea * eb).powf(-1.5)
                    * (4.0 * ea * eb).powf((lf / 2.0) + 1.25)
                    * (ea + eb).powf(-(lf + 0.5));
                for m in 0..nl {
                    for mm in 0..nl {
                        let got =
                            metric[((i * nl) + m) + (n * ((j * nl) + mm))] / (norm(a) * norm(b));
                        let want = if m == mm { exact } else { 0.0 };
                        worst = worst.max((got - want).abs() / exact);
                    }
                }
            }
        }
    }
    assert!(worst <= 1e-12, "worst relative difference {worst:e}");
}
