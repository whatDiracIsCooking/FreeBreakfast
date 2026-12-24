//! The closed-form PNO adjoints' tangents (#6108) against differences of
//! `fb_dlpno_mp2_gradient::pno`'s functions, and two identities of the chain
//! they make.
//!
//! The draws are `../mp2_gradient/tests/pno_chain.rs`'s: K in ±0.1, ε in
//! (0.05, 5), `F_ii`, `F_jj` in (−2, −0.3), n from 5 to 20, one pair in four
//! diagonal, the PNOs a pair's own.
//!
//! **The differences** move k, φ, the Fock elements, d, f and the adjoints
//! handed in all at once, each along its own unit direction: every function
//! here is closed-form in them, so none need be the direction the PNO stage
//! would give. At `φ + h φ^v = W e Wᵀ` and `f + h f^v = R e' Rᵀ` the adjoint
//! runs in the bases W and R, where its [`Input`] and [`Pnos`] are diagonal,
//! and its outputs are carried back to the reference's. The bar, by the
//! issue: [`BAR`], 1e-6 of each tangent's largest element. The denominators
//! are 0.7 at least, so the five-point difference at [`STEP`] truncates at
//! 1e-15 and rounds at 1e-16 / 1e-4, 1e-12 of the adjoint.
//!
//! **The identities** have no stencil: their bar, 1e-10, is rounding, 1e-16,
//! over the gap once or twice, [`GAP`] of the largest occupation.

use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::pno::{Pnos, amplitudes, pair_density};
use fb_dlpno_mp2_gradient::pno::{self, Input, InputAdjoint, PnoAdjoint};
use fb_dlpno_mp2_hessian::pno::{PnoInputTangent, PnosTangent, amplitudes_tangent, pnos_tangent};
use fb_dlpno_mp2_hessian::pno_adjoint::{
    absorb_fock_tangent, correction_tangent, density_tangent, exchange_tangent, pair_energy_tangent,
};
use fb_dlpno_mp2_hessian::subspace::subspace_tangent;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-6;
const IDENTITY: f64 = 1e-10;
const STEP: f64 = 1e-4;
const GAP: f64 = 1e-2;
const CASES: usize = 100;

fn random(rng: &mut XorShiftRng, len: usize, scale: f64) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-scale..scale)).collect()
}

fn symmetric(rng: &mut XorShiftRng, n: usize, scale: f64) -> Vec<f64> {
    let a = random(rng, n * n, scale);
    (0..n * n)
        .map(|x| a[(x % n).max(x / n) + (x % n).min(x / n) * n])
        .collect()
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn moved(x: &[f64], h: f64, v: &[f64]) -> Vec<f64> {
    x.iter().zip(v).map(|(x, v)| x + h * v).collect()
}

/// The largest element of `tangent − reference` over `tangent`'s largest.
fn error(tangent: &[f64], reference: &[f64]) -> f64 {
    assert_eq!(tangent.len(), reference.len(), "the layouts agree");
    let apart = tangent
        .iter()
        .zip(reference)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    apart / max_abs(tangent)
}

/// `Wᵀ A W`, or `W A Wᵀ` with `back`; W is `rows × cols`.
fn carried(a: &[f64], w: &[f64], (rows, cols): (usize, usize), back: bool) -> Vec<f64> {
    let inner = if back { cols } else { rows };
    let half = matmul(w, (rows, cols), !back, a, (inner, inner), false);
    let outer = if back { rows } else { cols };
    matmul(&half, (outer, inner), false, w, (rows, cols), back)
}

/// One pair and the direction it moves along.
struct Draw {
    diagonal: bool,
    k: Vec<f64>,
    paos: Vec<f64>,
    f: [f64; 2],
    v: PnoInputTangent,
}

impl Draw {
    fn new(rng: &mut XorShiftRng, diagonal: bool) -> Draw {
        let n = rng.random_range(5..=20);
        let block = |rng: &mut XorShiftRng, scale| {
            if diagonal {
                symmetric(rng, n, scale)
            } else {
                random(rng, n * n, scale)
            }
        };
        let k = block(rng, 0.1);
        let k_v = unit(block(rng, 1.0));
        let f_ii = rng.random_range(-2.0..-0.3);
        let f_v = unit(random(rng, 2, 1.0));
        let other = rng.random_range(-2.0..-0.3);
        Draw {
            diagonal,
            k,
            paos: (0..n).map(|_| rng.random_range(0.05..5.0)).collect(),
            f: [f_ii, if diagonal { f_ii } else { other }],
            v: PnoInputTangent {
                exchange: k_v,
                fock: unit(symmetric(rng, n, 1.0)),
                f_ii: f_v[0],
                f_jj: f_v[usize::from(!diagonal)],
            },
        }
    }

    fn n(&self) -> usize {
        self.paos.len()
    }

    fn input(&self) -> Input<'_> {
        Input {
            pair: [3, if self.diagonal { 3 } else { 7 }],
            exchange: &self.k,
            energies: &self.paos,
            f_ii: self.f[0],
            f_jj: self.f[1],
        }
    }

    fn density(&self) -> Vec<f64> {
        let t = amplitudes(&self.k, &self.paos, self.f[0], self.f[1]);
        pair_density(&t, self.n(), self.diagonal)
    }

    /// The count of the widest occupation gap, if at least [`GAP`].
    fn widest(&self) -> Option<usize> {
        let n = self.n();
        let all = Pnos::at_count(&self.density(), &self.paos, n)
            .expect("the PNOs")
            .occupations;
        let gap = |m: usize| (all[m - 1] - all[m]) / all[0];
        (1..n)
            .max_by(|&a, &b| gap(a).total_cmp(&gap(b)))
            .filter(|&m| gap(m) >= GAP)
    }
}

fn show(worst: &[f64]) -> String {
    let each: Vec<String> = worst.iter().map(|x| format!("{x:.1e}")).collect();
    each.join(", ")
}

/// Another direction of the same pair.
fn direction(rng: &mut XorShiftRng, x: &Draw) -> PnoInputTangent {
    let n = x.n();
    let f_v = unit(random(rng, 2, 1.0));
    PnoInputTangent {
        exchange: unit(if x.diagonal {
            symmetric(rng, n, 1.0)
        } else {
            random(rng, n * n, 1.0)
        }),
        fock: unit(symmetric(rng, n, 1.0)),
        f_ii: f_v[0],
        f_jj: f_v[usize::from(!x.diagonal)],
    }
}

/// Everything an adjoint here is a function of, along a line in h.
struct Line {
    x: Draw,
    pnos: Pnos,
    pnos_v: PnosTangent,
    /// The adjoints handed in, of `dᵀ k d`, f and D, and their derivatives.
    carried_bar: [Vec<f64>; 2],
    pno_fock_bar: [Vec<f64>; 2],
    density_bar: [Vec<f64>; 2],
}

/// A [`Line`] at step h, in the bases that make φ and f diagonal.
struct At {
    k: Vec<f64>,
    paos: Vec<f64>,
    f: [f64; 2],
    pnos: Pnos,
    w: Vec<f64>,
    r: Vec<f64>,
}

impl Line {
    fn new(rng: &mut XorShiftRng, case: usize) -> Line {
        let x = Draw::new(rng, case.is_multiple_of(4));
        let n = x.n();
        let m = rng.random_range(1..n);
        let pnos = Pnos::at_count(&x.density(), &x.paos, m).expect("the PNOs");
        // Any d^v and f^v; (dᵀ k d)^v is theirs.
        let d_v = unit(random(rng, n * m, 1.0));
        let d = &pnos.transform;
        let k_d = matmul(&x.k, (n, n), false, d, (n, m), false);
        let mut right = matmul(&x.k, (n, n), false, &d_v, (n, m), false);
        let k_v_d = matmul(&x.v.exchange, (n, n), false, d, (n, m), false);
        right = moved(&right, 1.0, &k_v_d);
        let inside = matmul(d, (n, m), true, &right, (n, m), false);
        let exchange = moved(
            &inside,
            1.0,
            &matmul(&d_v, (n, m), true, &k_d, (n, m), false),
        );
        let pnos_v = PnosTangent {
            transform: d_v,
            fock: unit(symmetric(rng, m, 1.0)),
            exchange,
            cut: None,
        };
        Line {
            carried_bar: [random(rng, m * m, 1.0), unit(random(rng, m * m, 1.0))],
            pno_fock_bar: [symmetric(rng, m, 1.0), unit(symmetric(rng, m, 1.0))],
            density_bar: [symmetric(rng, n, 1.0), unit(symmetric(rng, n, 1.0))],
            x,
            pnos,
            pnos_v,
        }
    }

    fn at(&self, h: f64) -> At {
        let (n, m) = (self.pnos.n, self.pnos.len());
        let basis = |values: &[f64], v: &[f64]| {
            let count = values.len();
            let mut a: Vec<f64> = v.iter().map(|x| h * x).collect();
            (0..count).for_each(|i| a[i + i * count] += values[i]);
            eigh(&a, count).expect("eigh converges")
        };
        let (paos, w) = basis(&self.x.paos, &self.x.v.fock);
        let (energies, r) = basis(&self.pnos.energies, &self.pnos_v.fock);
        let d = moved(&self.pnos.transform, h, &self.pnos_v.transform);
        let d = matmul(&w, (n, n), true, &d, (n, m), false);
        let v = &self.x.v;
        At {
            k: carried(&moved(&self.x.k, h, &v.exchange), &w, (n, n), false),
            paos,
            f: [self.x.f[0] + h * v.f_ii, self.x.f[1] + h * v.f_jj],
            pnos: Pnos {
                transform: matmul(&d, (n, m), false, &r, (m, m), false),
                energies,
                ..self.pnos.clone()
            },
            w,
            r,
        }
    }

    /// The largest error of `tangent`'s five outputs (K̄, φ̄, the two F̄, d̄,
    /// f̄) against the five-point difference of `adjoint` over the line.
    fn errors(
        &self,
        tangent: impl Fn(&mut InputAdjoint, &mut PnoAdjoint),
        adjoint: impl Fn(&Input<'_>, &At, f64, &mut InputAdjoint, &mut PnoAdjoint),
    ) -> [f64; 5] {
        let (n, m) = (self.pnos.n, self.pnos.len());
        let flat = |out: InputAdjoint, pno: PnoAdjoint| {
            let f = vec![out.f_ii, out.f_jj];
            [out.exchange, out.fock, f, pno.transform, pno.fock]
        };
        let value = |h: f64| {
            let y = self.at(h);
            let input = Input {
                pair: self.x.input().pair,
                exchange: &y.k,
                energies: &y.paos,
                f_ii: y.f[0],
                f_jj: y.f[1],
            };
            let mut out = InputAdjoint::zeros(n);
            let mut pno_out = PnoAdjoint::zeros(&y.pnos);
            adjoint(&input, &y, h, &mut out, &mut pno_out);
            out.exchange = carried(&out.exchange, &y.w, (n, n), true);
            out.fock = carried(&out.fock, &y.w, (n, n), true);
            let half = matmul(&y.w, (n, n), false, &pno_out.transform, (n, m), false);
            pno_out.transform = matmul(&half, (n, m), false, &y.r, (m, m), true);
            pno_out.fock = carried(&pno_out.fock, &y.r, (m, m), true);
            flat(out, pno_out)
        };
        let [a, b, c, d] = [-2.0, -1.0, 1.0, 2.0].map(|k| value(k * STEP));
        let mut out = InputAdjoint::zeros(n);
        let mut pno_out = PnoAdjoint::zeros(&self.pnos);
        tangent(&mut out, &mut pno_out);
        let tangent = flat(out, pno_out);
        [0, 1, 2, 3, 4].map(|q: usize| {
            let central: Vec<f64> = (0..tangent[q].len())
                .map(|x| (8.0 * (c[q][x] - b[q][x]) - (d[q][x] - a[q][x])) / (12.0 * STEP))
                .collect();
            // An output the adjoint does not touch is untouched.
            if max_abs(&central) == 0.0 && max_abs(&tangent[q]) == 0.0 {
                0.0
            } else {
                error(&tangent[q], &central)
            }
        })
    }
}

/// [`Line::errors`] over [`CASES`] lines, each at most [`BAR`].
fn check(what: &str, seed: u64, errors: impl Fn(&Line) -> [f64; 5]) {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let mut worst = [0.0_f64; 5];
    for case in 0..CASES {
        let line = Line::new(&mut rng, case);
        let errors = errors(&line);
        for (worst, error) in worst.iter_mut().zip(errors) {
            *worst = worst.max(error);
        }
        assert!(
            errors.iter().all(|&e| e <= BAR),
            "{what}, case {case}: K̄, φ̄, F̄, d̄, f̄ {}",
            show(&errors)
        );
    }
    println!("{what}: worst K̄, φ̄, F̄, d̄, f̄ {}", show(&worst));
}

#[test]
fn the_carried_exchange_block() {
    check("exchange", 6108, |l| {
        let m = l.pnos.len();
        let [bar, bar_v] = &l.carried_bar;
        l.errors(
            |out, pno_out| {
                let both = [&bar[..], &bar_v[..]];
                exchange_tangent(&l.x.input(), &l.x.v, &l.pnos, &l.pnos_v, both, out, pno_out);
            },
            |input, y, h, out, pno_out| {
                let bar = carried(&moved(bar, h, bar_v), &y.r, (m, m), false);
                pno::exchange(input, &y.pnos, &bar, out, pno_out);
            },
        )
    });
}

#[test]
fn the_pno_pair_energy() {
    check("pair_energy", 61080, |l| {
        l.errors(
            |out, pno_out| {
                pair_energy_tangent(&l.x.input(), &l.x.v, &l.pnos, &l.pnos_v, 0.7, out, pno_out);
            },
            |input, y, _, out, pno_out| pno::pair_energy(input, &y.pnos, 0.7, out, pno_out),
        )
    });
}

#[test]
fn the_correction() {
    check("correction", 61081, |l| {
        l.errors(
            |out, pno_out| {
                let (input, v) = (l.x.input(), &l.x.v);
                let t = amplitudes_tangent(&input, v);
                correction_tangent(&input, v, &t, &l.pnos, &l.pnos_v, out, pno_out);
            },
            |input, y, _, out, pno_out| pno::correction(input, &y.pnos, out, pno_out),
        )
    });
}

#[test]
fn the_absorbed_fock_block() {
    check("absorb_fock", 61082, |l| {
        let m = l.pnos.len();
        let [bar, bar_v] = &l.pno_fock_bar;
        l.errors(
            |out, pno_out| {
                pno_out.fock.copy_from_slice(bar_v);
                let (input, v) = (l.x.input(), &l.x.v);
                absorb_fock_tangent(&input, v, &l.pnos, &l.pnos_v, bar, pno_out, &mut out.fock);
            },
            |input, y, h, out, pno_out| {
                pno_out.fock = carried(&moved(bar, h, bar_v), &y.r, (m, m), false);
                pno::absorb_fock(input.energies, &y.pnos, pno_out, &mut out.fock);
            },
        )
    });
}

#[test]
fn the_pair_density() {
    check("density", 61083, |l| {
        let n = l.pnos.n;
        let [bar, bar_v] = &l.density_bar;
        l.errors(
            |out, _| {
                let (input, v) = (l.x.input(), &l.x.v);
                let t = amplitudes_tangent(&input, v);
                density_tangent(&input, v, &t, bar, bar_v, out);
            },
            |input, y, h, out, _| {
                let bar = carried(&moved(bar, h, bar_v), &y.w, (n, n), false);
                pno::density(input, &bar, out);
            },
        )
    });
}

/// `ε_ij[PNO]` of a pair as a function of its inputs, D and the PNOs
/// following at `count`: the derivative along `v` of its adjoints, and the
/// largest antisymmetric element of `(dᵀ d̄)^v` over `d̄^v`'s largest.
fn hessian_vector(x: &Draw, count: usize, v: &PnoInputTangent) -> (InputAdjoint, f64) {
    let (n, m) = (x.n(), count);
    let input = x.input();
    let t = amplitudes_tangent(&input, v);
    let pnos = Pnos::at_count(&t.density, &x.paos, m).expect("the PNOs");
    let pnos_v = pnos_tangent(&input, v, &pnos, &t.density, &t.density_v).expect("a gap");

    let (mut bar, mut bar_v) = (InputAdjoint::zeros(n), InputAdjoint::zeros(n));
    let (mut pno_bar, mut pno_bar_v) = (PnoAdjoint::zeros(&pnos), PnoAdjoint::zeros(&pnos));
    pno::pair_energy(&input, &pnos, 1.0, &mut bar, &mut pno_bar);
    pair_energy_tangent(&input, v, &pnos, &pnos_v, 1.0, &mut bar_v, &mut pno_bar_v);
    let f_bar = &pno_bar.fock;
    absorb_fock_tangent(
        &input,
        v,
        &pnos,
        &pnos_v,
        f_bar,
        &mut pno_bar_v,
        &mut bar_v.fock,
    );
    pno::absorb_fock(&x.paos, &pnos, &mut pno_bar, &mut bar.fock);

    let (d_bar, d_bar_v) = (&pno_bar.transform, &pno_bar_v.transform);
    let turned = matmul(&pnos_v.transform, (n, m), true, d_bar, (n, m), false);
    let still = matmul(&pnos.transform, (n, m), true, d_bar_v, (n, m), false);
    let inside = moved(&turned, 1.0, &still);
    let asymmetry = (0..m * m).fold(0.0_f64, |s, x| {
        s.max((inside[x] - inside[x / m + (x % m) * m]).abs())
    }) / max_abs(d_bar_v);

    let cut = pnos_v.cut.as_ref();
    let space = subspace_tangent(&pnos, cut, &t.density_v, d_bar, d_bar_v);
    density_tangent(&input, v, &t, &space.density, &space.density_v, &mut bar_v);
    (bar_v, asymmetry)
}

fn pairing(bar: &InputAdjoint, v: &PnoInputTangent) -> f64 {
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    dot(&bar.exchange, &v.exchange)
        + dot(&bar.fock, &v.fock)
        + bar.f_ii * v.f_ii
        + bar.f_jj * v.f_jj
}

/// `⟨a, H b⟩ = ⟨b, H a⟩` for that energy, relative: with every PNO kept, where the PNO space does not respond,
/// and with some dropped, where `subspace_tangent` has its part. In both
/// `(dᵀ d̄)^v` is symmetric.
#[test]
fn one_pairs_hessian_is_symmetric() {
    let mut rng = XorShiftRng::seed_from_u64(61084);
    let mut worst = [[0.0_f64; 2]; 2];
    let mut taken = 0;
    while taken < CASES {
        let x = Draw::new(&mut rng, taken % 4 == 0);
        let Some(widest) = x.widest() else { continue };
        let other = direction(&mut rng, &x);
        for (kind, count) in [x.n(), widest].into_iter().enumerate() {
            let (along_v, first) = hessian_vector(&x, count, &x.v);
            let (along_other, second) = hessian_vector(&x, count, &other);
            let (a, b) = (pairing(&along_v, &other), pairing(&along_other, &x.v));
            let errors = [(a - b).abs() / a.abs().max(b.abs()), first.max(second)];
            assert!(
                errors.iter().all(|&e| e <= IDENTITY),
                "case {taken}, count {count} of {}: ⟨a, H b⟩ {a:e}, ⟨b, H a⟩ {b:e}, \
                 (dᵀ d̄)^v {}",
                x.n(),
                errors[1]
            );
            worst[kind] = [worst[kind][0].max(errors[0]), worst[kind][1].max(errors[1])];
        }
        taken += 1;
    }
    println!(
        "symmetry, dᵀ d̄: every PNO {}, some dropped {}",
        show(&worst[0]),
        show(&worst[1])
    );
}
