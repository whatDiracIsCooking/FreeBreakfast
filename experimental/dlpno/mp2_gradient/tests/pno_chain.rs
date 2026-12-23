//! `pno`'s closed-form adjoints against central differences of the forward
//! functions (#5754), over the draws of `../mp2/tests/pno.rs`: K in ±0.1, ε
//! in (0.05, 5), `F_ii`, `F_jj` in (−2, −0.3), n from 5 to 60, one pair in
//! four diagonal.
//!
//! The bar, by the issue: [`BAR`], 1e-6 of the adjoint's largest element, at
//! step [`STEP`] along unit directions. The truncation is h² = 1e-8 times
//! the inverse denominators, the smallest of which these draws allow is 0.7;
//! rounding ε/h is 1e-12. Each input is moved alone, and held to its own
//! adjoint's largest element, so none hides behind K's n² elements.
//!
//! The PAO Fock block's adjoint is checked on its diagonal through ε and
//! whole along symmetric directions V: the forward at `diag(ε) + h V =
//! W e Wᵀ` is the forward functions' in the basis W, K carried there.

use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::pno::{Pnos, amplitudes, pair_at_count, pair_density, pair_energy};
use fb_dlpno_mp2_gradient::pno::{self, Input, InputAdjoint, PnoAdjoint};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-6;
const STEP: f64 = 1e-4;
const CASES: usize = 100;

/// One pair's inputs, owned.
#[derive(Clone)]
struct Draw {
    pair: [usize; 2],
    k: Vec<f64>,
    paos: Vec<f64>,
    f: [f64; 2],
}

impl Draw {
    fn new(rng: &mut XorShiftRng, diagonal: bool) -> Draw {
        let n = rng.random_range(5..=60);
        let mut k = random(rng, n * n, 0.1);
        if diagonal {
            symmetrize(&mut k, n);
        }
        let paos = (0..n).map(|_| rng.random_range(0.05..5.0)).collect();
        let f_ii = rng.random_range(-2.0..-0.3);
        let f_jj = if diagonal {
            f_ii
        } else {
            rng.random_range(-2.0..-0.3)
        };
        Draw {
            pair: [2, if diagonal { 2 } else { 3 }],
            k,
            paos,
            f: [f_ii, f_jj],
        }
    }

    fn n(&self) -> usize {
        self.paos.len()
    }

    fn diagonal(&self) -> bool {
        self.pair[0] == self.pair[1]
    }

    fn input(&self) -> Input<'_> {
        Input {
            pair: self.pair,
            exchange: &self.k,
            energies: &self.paos,
            f_ii: self.f[0],
            f_jj: self.f[1],
        }
    }

    fn density(&self) -> Vec<f64> {
        let t = amplitudes(&self.k, &self.paos, self.f[0], self.f[1]);
        pair_density(&t, self.n(), self.diagonal())
    }

    /// The draw with the PAO Fock block `diag(ε) + h v`, in the basis W that
    /// diagonalizes it, and W.
    fn with_fock(&self, h: f64, v: &[f64]) -> (Draw, Vec<f64>) {
        let n = self.n();
        let mut phi: Vec<f64> = v.iter().map(|x| h * x).collect();
        (0..n).for_each(|a| phi[a + a * n] += self.paos[a]);
        let (paos, w) = eigh(&phi, n).expect("eigh converges");
        let k = carried(&self.k, &w, n);
        (
            Draw {
                k,
                paos,
                ..self.clone()
            },
            w,
        )
    }

    /// PNOs of a random count, one to n − 1: at n the correction is
    /// identically zero.
    fn pnos(&self, rng: &mut XorShiftRng) -> Pnos {
        let count = rng.random_range(1..self.n());
        let [f_ii, f_jj] = self.f;
        pair_at_count(&self.k, &self.paos, f_ii, f_jj, self.diagonal(), count)
            .expect("the PNOs")
            .pnos
    }
}

/// `Wᵀ A W`.
fn carried(a: &[f64], w: &[f64], n: usize) -> Vec<f64> {
    let aw = matmul(a, (n, n), false, w, (n, n), false);
    matmul(w, (n, n), true, &aw, (n, n), false)
}

fn random(rng: &mut XorShiftRng, len: usize, scale: f64) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-scale..scale)).collect()
}

fn symmetrize(a: &mut [f64], n: usize) {
    for j in 0..n {
        for i in 0..j {
            a[i + j * n] = a[j + i * n];
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn show(worst: &[f64]) -> String {
    let each: Vec<String> = worst.iter().map(|x| format!("{x:.1e}")).collect();
    each.join(", ")
}

fn moved(x: &[f64], h: f64, v: &[f64]) -> Vec<f64> {
    x.iter().zip(v).map(|(x, v)| x + h * v).collect()
}

/// The error of `x_bar` along a seeded unit direction in x, against the
/// central difference of `value`, over `x_bar`'s largest element.
fn check(
    rng: &mut XorShiftRng,
    what: &str,
    x: &[f64],
    x_bar: &[f64],
    value: impl Fn(&[f64]) -> f64,
) -> f64 {
    assert_eq!(x.len(), x_bar.len(), "{what}: the adjoint's layout");
    let mut v = random(rng, x.len(), 1.0);
    let norm = dot(&v, &v).sqrt();
    v.iter_mut().for_each(|v| *v /= norm);
    let central = (value(&moved(x, STEP, &v)) - value(&moved(x, -STEP, &v))) / (2.0 * STEP);
    let error = (dot(x_bar, &v) - central).abs() / max_abs(x_bar);
    assert!(error <= BAR, "{what}, central {central:e}: {error:e}");
    error
}

/// [`check`] of every input of the pair: K, ε, the two Fock elements and the
/// whole PAO Fock block. `value` reads the draw in the basis it is handed.
fn check_inputs(
    rng: &mut XorShiftRng,
    worst: &mut [f64; 4],
    draw: &Draw,
    bar: &InputAdjoint,
    in_basis: impl Fn(&Draw, Option<&[f64]>) -> f64,
) {
    let n = draw.n();
    let value = |x: &Draw| in_basis(x, None);
    let mut v = random(rng, n * n, 1.0);
    symmetrize(&mut v, n);
    let norm = dot(&v, &v).sqrt();
    v.iter_mut().for_each(|v| *v /= norm);
    let at = |h: f64| {
        let (x, w) = draw.with_fock(h, &v);
        in_basis(&x, Some(&w))
    };
    let central = (at(STEP) - at(-STEP)) / (2.0 * STEP);
    let fock = (dot(&bar.fock, &v) - central).abs() / max_abs(&bar.fock);
    assert!(fock <= BAR, "φ, central {central:e}: {fock:e}");

    let errors = [
        check(rng, "K", &draw.k, &bar.exchange, |k| {
            let k = k.to_vec();
            value(&Draw { k, ..draw.clone() })
        }),
        check(rng, "ε", &draw.paos, &bar.energies(), |paos| {
            let paos = paos.to_vec();
            value(&Draw {
                paos,
                ..draw.clone()
            })
        }),
        check(rng, "F_ii, F_jj", &draw.f, &[bar.f_ii, bar.f_jj], |f| {
            value(&Draw {
                f: [f[0], f[1]],
                ..draw.clone()
            })
        }),
        fock,
    ];
    for (worst, error) in worst.iter_mut().zip(errors) {
        *worst = worst.max(error);
    }
}

#[test]
fn the_pair_density() {
    let mut rng = XorShiftRng::seed_from_u64(5754);
    let mut worst = [0.0; 4];
    for case in 0..CASES {
        let draw = Draw::new(&mut rng, case % 4 == 0);
        let n = draw.n();
        let mut w = random(&mut rng, n * n, 1.0);
        symmetrize(&mut w, n);
        let mut bar = InputAdjoint::zeros(n);
        pno::density(&draw.input(), &w, &mut bar);
        check_inputs(&mut rng, &mut worst, &draw, &bar, |x, basis| {
            let w = basis.map_or(w.clone(), |b| carried(&w, b, n));
            dot(&w, &x.density())
        });
    }
    println!("D: worst K, ε, F, φ {}", show(&worst));
}

#[test]
fn the_carried_exchange_block() {
    let mut rng = XorShiftRng::seed_from_u64(57540);
    let mut worst = [0.0_f64; 2];
    for case in 0..CASES {
        let draw = Draw::new(&mut rng, case % 4 == 0);
        let pnos = draw.pnos(&mut rng);
        let w = random(&mut rng, pnos.len() * pnos.len(), 1.0);
        let mut bar = InputAdjoint::zeros(draw.n());
        let mut pno_bar = PnoAdjoint::zeros(&pnos);
        pno::exchange(&draw.input(), &pnos, &w, &mut bar, &mut pno_bar);
        let k = check(&mut rng, "K", &draw.k, &bar.exchange, |k| {
            dot(&w, &pnos.exchange(k))
        });
        let d = check(&mut rng, "d", &pnos.transform, &pno_bar.transform, |d| {
            dot(&w, &with_transform(&pnos, d).exchange(&draw.k))
        });
        worst = [worst[0].max(k), worst[1].max(d)];
    }
    println!("dᵀ K d: worst K, d {}", show(&worst));
}

/// The pair energy in the PNOs and `ΔE_PNO`, in d and e and in the pair's
/// inputs at fixed `(d, e)`.
#[test]
fn the_pno_energies() {
    let mut rng = XorShiftRng::seed_from_u64(57541);
    let mut worst = [0.0_f64; 4];
    let mut worst_pno = [[0.0_f64; 2]; 2];
    for case in 0..CASES {
        let draw = Draw::new(&mut rng, case % 4 == 0);
        let pnos = draw.pnos(&mut rng);
        for (kind, corrected) in [false, true].into_iter().enumerate() {
            let value = |x: &Draw, pnos: &Pnos| {
                let ([f_ii, f_jj], diagonal) = (x.f, x.diagonal());
                if corrected {
                    let t = amplitudes(&x.k, &x.paos, f_ii, f_jj);
                    let full = pair_energy(&x.k, &t, x.n(), diagonal);
                    pnos.correction(&x.k, full, f_ii, f_jj, diagonal)
                } else {
                    0.7 * pnos.pair_energy(&x.k, f_ii, f_jj, diagonal)
                }
            };
            let mut bar = InputAdjoint::zeros(draw.n());
            let mut pno_bar = PnoAdjoint::zeros(&pnos);
            if corrected {
                pno::correction(&draw.input(), &pnos, &mut bar, &mut pno_bar);
            } else {
                pno::pair_energy(&draw.input(), &pnos, 0.7, &mut bar, &mut pno_bar);
            }
            let m = pnos.len();
            let e_bar: Vec<f64> = (0..m).map(|a| pno_bar.fock[a + a * m]).collect();
            let d = check(&mut rng, "d", &pnos.transform, &pno_bar.transform, |d| {
                value(&draw, &with_transform(&pnos, d))
            });
            let e = check(&mut rng, "e", &pnos.energies, &e_bar, |e| {
                let energies = e.to_vec();
                value(
                    &draw,
                    &Pnos {
                        energies,
                        ..pnos.clone()
                    },
                )
            });
            worst_pno[kind] = [worst_pno[kind][0].max(d), worst_pno[kind][1].max(e)];
            // The correction's K̄ and F̄ hold the pair energy's.
            if corrected {
                check_inputs(&mut rng, &mut worst, &draw, &bar, |x, basis| {
                    // d carried into the basis: Wᵀ d.
                    let (n, m) = (x.n(), pnos.len());
                    let pnos = basis.map_or(pnos.clone(), |w| {
                        let d = matmul(w, (n, n), true, &pnos.transform, (n, m), false);
                        with_transform(&pnos, &d)
                    });
                    value(x, &pnos)
                });
            }
        }
    }
    println!(
        "ΔE_PNO: worst K, ε, F, φ {}, d, e {}",
        show(&worst),
        show(&worst_pno[1])
    );
    println!("ε_ij[PNO]: worst d, e {}", show(&worst_pno[0]));
}

fn with_transform(pnos: &Pnos, d: &[f64]) -> Pnos {
    Pnos {
        transform: d.to_vec(),
        ..pnos.clone()
    }
}
