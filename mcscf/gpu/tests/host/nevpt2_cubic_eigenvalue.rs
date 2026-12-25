//! `fb_mcscf::nevpt2::cubic::eigenvalue::eigenvalue_third`
//! (`docs/nevpt2_cubic.md`, "A QD state", "The divisions", "The bars") on
//! the page's model, the port of `tests/pytest/test_nevpt2_cubic_formula.py`'s
//! `check_qd3`: an eigenvalue of a seeded symmetric 4 × 4 matrix
//! H(R) = H0 + H1 R + ½ H2 RR + ⅙ H3 RRR in three coordinates, state P = 1.
//! Its couplings are the exact derivatives in H0's eigenvectors, so
//! R_Pᵀ H3 R_P plus the function's terms is the eigenvalue's third
//! derivative, held along seeded unit directions against the Richardson
//! third difference of the eigenvalue at twice the ladder's spread plus
//! its rounding bound; without the gap-squared sums a thousand bars off.
//! The pytest's H1 is scaled from 0.3 to 0.08 and H0's levels spread, so
//! every mixing rate is under the function's 0.5 per bohr. No device.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own small host arrays"
)]

use fb_core::testing;
use fb_core::testing::fd::extrapolated;
use fb_mcscf::nevpt2::cubic::eigenvalue::eigenvalue_third;

/// States and coordinates.
const M: usize = 4;
const N: usize = 3;
/// The third difference's step.
const STEP: f64 = 5e-3;
/// Directions a seed.
const DIRECTIONS: usize = 8;
/// QD state P.
const STATE: usize = 1;

/// splitmix64's stream, each number in ±√3 (unit variance).
struct Seeded(testing::Seeded);

impl Seeded {
    fn next(&mut self) -> f64 {
        3f64.sqrt() * self.0.next_f64()
    }
}

/// The seeded model: H0, then H1, H2 and H3, each an `M²` symmetric
/// matrix at the coordinates' index `A + N B + N² C`, symmetric in them.
struct Model {
    h0: Vec<f64>,
    h1: Vec<Vec<f64>>,
    h2: Vec<Vec<f64>>,
    h3: Vec<Vec<f64>>,
}

/// `raw`'s matrices of `order` coordinates averaged over the coordinates'
/// orderings.
fn symmetrized(raw: &[Vec<f64>], order: u32) -> Vec<Vec<f64>> {
    let len = N.pow(order);
    let digits = |e: usize| -> Vec<usize> {
        (0..order as usize)
            .map(|i| (e / N.pow(i as u32)) % N)
            .collect()
    };
    let index = |d: &[usize]| -> usize {
        (d.iter().enumerate())
            .map(|(i, x)| x * N.pow(i as u32))
            .sum()
    };
    let perms: &[&[usize]] = match order {
        1 => &[&[0]],
        2 => &[&[0, 1], &[1, 0]],
        _ => &[
            &[0, 1, 2],
            &[0, 2, 1],
            &[1, 0, 2],
            &[1, 2, 0],
            &[2, 0, 1],
            &[2, 1, 0],
        ],
    };
    (0..len)
        .map(|e| {
            let d = digits(e);
            let mut out = vec![0.0; M * M];
            for p in perms {
                let q: Vec<usize> = p.iter().map(|&i| d[i]).collect();
                for (o, v) in out.iter_mut().zip(&raw[index(&q)]) {
                    *o += v / perms.len() as f64;
                }
            }
            out
        })
        .collect()
}

impl Model {
    fn new(seed: u64) -> Self {
        let mut rng = Seeded(testing::Seeded::splitmix64(seed));
        let mut sym = |scale: f64| -> Vec<f64> {
            let a: Vec<f64> = (0..M * M).map(|_| scale * rng.next()).collect();
            (0..M * M)
                .map(|e| 0.5 * (a[e] + a[e / M + M * (e % M)]))
                .collect()
        };
        let levels = [0.0, 0.6, 1.3, 2.1];
        let noise = sym(0.05);
        let h0 = (0..M * M)
            .map(|e| noise[e] + if e % (M + 1) == 0 { levels[e % M] } else { 0.0 })
            .collect();
        let raw = |order: u32, scale: f64, sym: &mut dyn FnMut(f64) -> Vec<f64>| {
            (0..N.pow(order)).map(|_| sym(scale)).collect::<Vec<_>>()
        };
        let h1 = symmetrized(&raw(1, 0.08, &mut sym), 1);
        let h2 = symmetrized(&raw(2, 0.3, &mut sym), 2);
        let h3 = symmetrized(&raw(3, 0.3, &mut sym), 3);
        Self { h0, h1, h2, h3 }
    }

    fn at(&self, r: &[f64]) -> Vec<f64> {
        let mut h = self.h0.clone();
        let mut add = |s: f64, x: &[f64]| {
            for (o, v) in h.iter_mut().zip(x) {
                *o += s * v;
            }
        };
        for a in 0..N {
            add(r[a], &self.h1[a]);
            for b in 0..N {
                add(0.5 * r[a] * r[b], &self.h2[a + N * b]);
                for c in 0..N {
                    add(r[a] * r[b] * r[c] / 6.0, &self.h3[a + N * (b + N * c)]);
                }
            }
        }
        h
    }
}

/// A symmetric `M²`'s eigenvalues ascending and its eigenvectors, column Q
/// at `Q M`, by cyclic Jacobi to round-off.
fn eigh(a: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut v: Vec<f64> = (0..M * M)
        .map(|e| f64::from(u8::from(e % (M + 1) == 0)))
        .collect();
    for _ in 0..50 {
        let off: f64 = (0..M * M)
            .filter(|e| e % M != e / M)
            .map(|e| a[e] * a[e])
            .sum();
        if off == 0.0 {
            break;
        }
        for p in 0..M {
            for q in p + 1..M {
                let apq = a[p + M * q];
                if apq == 0.0 {
                    continue;
                }
                let theta = 0.5 * (a[q + M * q] - a[p + M * p]) / apq;
                // The smaller root of t² + 2θt − 1 = 0, t = tan of the turn.
                let t = if theta == 0.0 {
                    1.0
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..M {
                    let (akp, akq) = (a[k + M * p], a[k + M * q]);
                    a[k + M * p] = c * akp - s * akq;
                    a[k + M * q] = s * akp + c * akq;
                }
                for k in 0..M {
                    let (apk, aqk) = (a[p + M * k], a[q + M * k]);
                    a[p + M * k] = c * apk - s * aqk;
                    a[q + M * k] = s * apk + c * aqk;
                }
                for k in 0..M {
                    let (vkp, vkq) = (v[k + M * p], v[k + M * q]);
                    v[k + M * p] = c * vkp - s * vkq;
                    v[k + M * q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..M).collect();
    order.sort_by(|&i, &j| a[i * (M + 1)].total_cmp(&a[j * (M + 1)]));
    let values = order.iter().map(|&i| a[i * (M + 1)]).collect();
    let vectors = order
        .iter()
        .flat_map(|&i| v[M * i..M * (i + 1)].to_vec())
        .collect();
    (values, vectors)
}

/// x_Qᵀ h x_Q′.
fn sandwich(h: &[f64], r: &[f64], q: usize, q2: usize) -> f64 {
    (0..M)
        .map(|i| {
            (0..M)
                .map(|j| r[i + M * q] * h[i + M * j] * r[j + M * q2])
                .sum::<f64>()
        })
        .sum()
}

/// The model's inputs at R = 0: the eigenvalues, every h^A_QQ′, state P's
/// h^AB_PQ and term (i).
fn inputs(model: &Model) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let (e, r) = eigh(&model.h0);
    let mut first = vec![0.0; M * M * N];
    for a in 0..N {
        for q in 0..M {
            for q2 in 0..M {
                first[q + M * (q2 + M * a)] = sandwich(&model.h1[a], &r, q, q2);
            }
        }
    }
    let mut second = vec![0.0; M * N * N];
    for q in 0..M {
        for a in 0..N {
            for b in 0..N {
                second[q * N * N + a + N * b] = sandwich(&model.h2[a + N * b], &r, STATE, q);
            }
        }
    }
    let term_i = (0..N * N * N)
        .map(|e| {
            let (a, b, c) = (e / (N * N), (e / N) % N, e % N);
            sandwich(&model.h3[a + N * (b + N * c)], &r, STATE, STATE)
        })
        .collect();
    (e, first, second, term_i)
}

/// The third derivative of `f` at 0, Richardson over h and 2h, and the
/// ladder's spread.
// Kept: the spread apart from the rounding, which the bar doubles, and the
// four-point third difference's rounding weight, not fd::Ladder's corners'.
fn richardson(f: &dyn Fn(f64) -> f64, h: f64) -> (f64, f64) {
    let d = |s: f64| (f(2.0 * s) - 2.0 * f(s) + 2.0 * f(-s) - f(-2.0 * s)) / (2.0 * s.powi(3));
    let r = |s: f64| extrapolated(d(s), d(2.0 * s));
    let value = r(h);
    (value, (value - r(2.0 * h)).abs())
}

/// R(h)'s rounding bound for evaluations off by ε at `scale`: the pytest's.
fn rounding(scale: f64, h: f64) -> f64 {
    (12.0 + 3.0 / 8.0) / 3.0 * f64::EPSILON * scale / h.powi(3)
}

/// `t` (`N³` at `(A N + B) N + C`) along `d` thrice.
fn along(t: &[f64], d: &[f64]) -> f64 {
    (0..N * N * N)
        .map(|e| t[e] * d[e / (N * N)] * d[(e / N) % N] * d[e % N])
        .sum()
}

#[test]
fn the_terms_close_the_eigenvalues_third_difference() {
    let model = Model::new(17);
    let (e, first, second, term_i) = inputs(&model);
    let got = eigenvalue_third(&e, (&first, &second), STATE).unwrap();
    // Without the gap-squared sums: term (i) and the h^AB sum alone.
    let gaps: Vec<f64> = (0..M).map(|q| e[STATE] - e[q]).collect();
    let split = |a: usize, b: usize, c: usize| -> f64 {
        (0..M)
            .filter(|&q| q != STATE)
            .map(|q| 2.0 * second[q * N * N + a + N * b] * first[q + M * (STATE + M * c)] / gaps[q])
            .sum()
    };
    let (full, without): (Vec<f64>, Vec<f64>) = (0..N * N * N)
        .map(|i| {
            let (a, b, c) = (i / (N * N), (i / N) % N, i % N);
            let second_order = split(a, b, c) + split(a, c, b) + split(b, c, a);
            (term_i[i] + got.terms[i], term_i[i] + second_order)
        })
        .unzip();
    let scale = e.iter().fold(0.0_f64, |m, x| m.max(x.abs())) + 1.0;
    let mut rng = Seeded(testing::Seeded::splitmix64(17 ^ 0x5216));
    let (mut worst, mut bar, mut off, mut size) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for _ in 0..DIRECTIONS {
        let d: Vec<f64> = (0..N).map(|_| rng.next()).collect();
        let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
        let d: Vec<f64> = d.iter().map(|x| x / norm).collect();
        let exact = |s: f64| {
            let r: Vec<f64> = d.iter().map(|x| s * x).collect();
            eigh(&model.at(&r)).0[STATE]
        };
        let (reference, spread) = richardson(&exact, STEP);
        worst = worst.max((along(&full, &d) - reference).abs());
        off = off.max((along(&without, &d) - reference).abs());
        bar = bar.max(2.0 * (spread + rounding(scale, STEP)));
        size = size.max(reference.abs());
    }
    println!(
        "qd3: off {worst:.2e}, bar {bar:.2e}, max {size:.2e}; without the gap-squared sums \
         {off:.2e}; phi {:.3}, chi {:.3}",
        got.phi, got.chi
    );
    assert!(worst <= bar, "off {worst:.2e} past {bar:.2e}");
    assert!(
        off >= 1e3 * bar,
        "without the gap-squared sums only {off:.2e}, under 1e3 × {bar:.2e}"
    );
}

#[test]
fn a_qd_gap_under_the_floor_is_refused_naming_both_states() {
    let mut first = vec![0.0; 9];
    first[1] = 1e-3;
    first[3] = 1e-3;
    let e = eigenvalue_third(&[0.0, 0.1, 0.1 + 5e-9], (&first, &[0.0; 3]), 2).unwrap_err();
    assert!(e.to_string().contains("QD states 2 and 1"), "{e}");
}

#[test]
fn a_mixing_rate_past_half_a_bohr_is_refused_naming_the_states_and_coordinate() {
    // Three states, four coordinates; h^3_02 = 0.6 over a gap of 1.
    let mut first = vec![0.0; 9 * 4];
    first[9 * 3 + 2 * 3] = 0.6;
    first[9 * 3 + 2] = 0.6;
    let e = eigenvalue_third(&[0.0, 0.4, 1.0], (&first, &[0.0; 3 * 16]), 0).unwrap_err();
    let message = e.to_string();
    assert!(
        message.contains("QD state 0 mixes into state 2") && message.contains("coordinate 3"),
        "{message}"
    );
}
