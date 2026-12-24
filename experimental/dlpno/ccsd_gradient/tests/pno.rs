//! `pno::pair_adjoint` against four-point differences of `pair_at_count` at
//! both counts (#6205).
//!
//! The function differenced is `Σ_s ⟨A_s, d dᵀ⟩ + ⟨G_s, d f dᵀ⟩` over the
//! spaces s, seeded, d taken to the redundant PAOs (`Q = T_D d`), and the
//! pair's own energy: `ΔE_PNO`, or for a weak pair `ε_ij[PAO] +
//! ⟨B, Q t Qᵀ⟩`, t its amplitudes in the PNOs. No part tells apart two bases
//! of a kept space, as no energy does. It is moved in K, F̃, `T_D` and the
//! two Fock elements, each alone, with φ = `T_Dᵀ F̃ T_D` whole: the forward
//! runs in the basis that diagonalizes it.
//!
//! The draws: the amplitudes are block diagonal between the PNOs kept by
//! both cuts, by the singles' alone, and by neither, so the occupations have
//! gaps of at least [`GAP`] of the largest at both cuts.
//!
//! The bar, by the issue: [`BAR`], 1e-7 of the adjoint's largest element,
//! along unit directions. [`STEP`] and [`GAP`] are
//! `../../mp2_gradient/tests/pno_eigen.rs`'. A Fock element has its own step:
//! its adjoint can be a thousandth of the function where little is dropped,
//! so the stencil's error, of order x⁴ in `x = |dD| h / gap`, and rounding
//! over h both weigh more. `Case::fock_step` is the pair's own at x = 5e-3.

use fb_dlpno_ccsd::linalg::{add, eigh, matmul, transposed};
use fb_dlpno_ccsd_gradient::pno::{KeptSpace, Own, PairAdjoint, Point, Response, pair_adjoint};
use fb_dlpno_mp2::pno::{Pair, amplitudes, pair_at_count};
use fb_dlpno_mp2_gradient::pairs::PnoResponse;
use fb_dlpno_mp2_gradient::pno::Input;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-7;
const STEP: f64 = 1e-4;
const GAP: f64 = 1e-2;
const CASES: usize = 60;

/// `dᵀ d̄`'s antisymmetric part: rounding over the PAO energies' range.
const SYMMETRY_BAR: f64 = 1e-12;

fn random(rng: &mut XorShiftRng, len: usize, scale: f64) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-scale..scale)).collect()
}

fn symmetrized(a: &[f64], n: usize) -> Vec<f64> {
    let b = transposed(a, (n, n));
    a.iter().zip(&b).map(|(x, y)| 0.5 * (x + y)).collect()
}

fn symmetric(rng: &mut XorShiftRng, n: usize, scale: f64) -> Vec<f64> {
    symmetrized(&random(rng, n * n, scale), n)
}

fn orthogonal(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    eigh(&symmetric(rng, n, 1.0), n).unwrap().1
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = dot(&v, &v).sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn moved(x: &[f64], h: f64, v: &[f64]) -> Vec<f64> {
    let mut out = x.to_vec();
    add(&mut out, h, v);
    out
}

/// `a b`, `a` of `rows` rows.
fn times(a: &[f64], rows: usize, b: &[f64]) -> Vec<f64> {
    let inner = a.len() / rows;
    let columns = b.len().checked_div(inner).unwrap_or(0);
    matmul(a, (rows, inner), false, b, (inner, columns), false)
}

/// `xᵀ a x`, `a` square of `d` rows.
fn within(x: &[f64], a: &[f64], d: usize) -> Vec<f64> {
    let n = x.len() / d;
    matmul(x, (d, n), true, &times(a, d, x), (d, n), false)
}

/// The four-point central difference, exact but for `h⁴`.
fn central(step: f64, value: impl Fn(f64) -> f64) -> f64 {
    let odd = |h: f64| value(h) - value(-h);
    (8.0 * odd(step) - odd(2.0 * step)) / (12.0 * step)
}

/// What a pair's own energy is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Class {
    Strong,
    Weak,
}

/// The inputs that move, column-major: K and F̃ `d × d`, `T_D` `d × m`.
#[derive(Clone)]
struct Inputs {
    k: Vec<f64>,
    fock: Vec<f64>,
    transform: Vec<f64>,
    f: [f64; 2],
}

/// One pair, its counts and the seeded function's weights.
struct Case {
    diagonal: bool,
    class: Class,
    d: usize,
    at: Inputs,
    /// `[A, G]` per space.
    weights: [[Vec<f64>; 2]; 2],
    /// Of a weak pair's amplitudes.
    amplitudes: Vec<f64>,
    count: usize,
    single: Option<usize>,
}

/// A pair at one count, its PNOs taken to the redundant PAOs.
struct Cut {
    pair: Pair,
    q: Vec<f64>,
}

impl Case {
    /// Sizes `m`, `d ≥ m`; counts `count ≤ outer ≤ m`, the latter the
    /// singles' for a diagonal pair with `singles`.
    fn new(
        rng: &mut XorShiftRng,
        (diagonal, class): (bool, Class),
        (m, count, outer): (usize, usize, usize),
        singles: bool,
    ) -> Case {
        let d = m + rng.random_range(0..5);
        let energies: Vec<f64> = (0..m).map(|_| rng.random_range(0.05..3.0)).collect();
        let f_ii = rng.random_range(-2.0..-1.0);
        let f = [
            f_ii,
            if diagonal {
                f_ii
            } else {
                rng.random_range(-2.0..-1.0)
            },
        ];
        let k = loop {
            let t = planted(rng, diagonal, [count, outer, m]);
            let shift = f[0] + f[1];
            let k: Vec<f64> = (0..m * m)
                .map(|x| -t[x] * (energies[x % m] + energies[x / m] - shift))
                .collect();
            let pair = pair_at_count(&k, &energies, f[0], f[1], diagonal, m).unwrap();
            let n = pair.pnos.occupations;
            let open = |c: usize| c == 0 || c == m || n[c - 1] - n[c] >= GAP * n[0];
            if open(count) && open(outer) {
                break k;
            }
        };
        // T_D = U s, and K, F̃ whose blocks in it are k and diag(ε), the
        // rest of them random.
        let u = orthogonal(rng, d);
        let s: Vec<f64> = (0..d).map(|_| rng.random_range(0.7..1.5)).collect();
        let transform = (0..d * m).map(|x| u[x] * s[x / d]).collect();
        let outside = |rng: &mut XorShiftRng, inner: &dyn Fn(usize, usize) -> f64, sym: bool| {
            let mut x = random(rng, d * d, 0.5);
            if sym {
                x = symmetrized(&x, d);
            }
            for b in 0..m {
                for a in 0..m {
                    x[a + d * b] = inner(a, b) / (s[a] * s[b]);
                }
            }
            let ux = times(&u, d, &x);
            matmul(&ux, (d, d), false, &u, (d, d), true)
        };
        let fitted = outside(rng, &|a, b| k[a + m * b], diagonal);
        let fock = outside(rng, &|a, b| if a == b { energies[a] } else { 0.0 }, true);
        let mut weight = || symmetric(rng, d, 1.0);
        Case {
            diagonal,
            class,
            d,
            weights: [[weight(), weight()], [weight(), weight()]],
            amplitudes: random(rng, d * d, 1.0),
            at: Inputs {
                k: fitted,
                fock: symmetrized(&fock, d),
                transform,
                f,
            },
            count,
            single: singles.then_some(outer),
        }
    }

    /// The pair's exchange block and PAO energies in the basis W of its
    /// domain that diagonalizes φ, and `T_D W`.
    fn canonical(&self, at: &Inputs) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let m = at.transform.len() / self.d;
        let phi = symmetrized(&within(&at.transform, &at.fock, self.d), m);
        let (energies, w) = eigh(&phi, m).unwrap();
        let transform = times(&at.transform, self.d, &w);
        (within(&transform, &at.k, self.d), energies, transform)
    }

    fn cut(&self, at: &Inputs, count: usize) -> Cut {
        let (k, e, transform) = self.canonical(at);
        let pair = pair_at_count(&k, &e, at.f[0], at.f[1], self.diagonal, count).unwrap();
        let q = times(&transform, self.d, &pair.pnos.transform);
        Cut { pair, q }
    }

    fn counts(&self) -> Vec<usize> {
        [Some(self.count), self.single]
            .into_iter()
            .flatten()
            .collect()
    }

    /// A weak pair's amplitudes in its PNOs.
    fn weak(&self, at: &Inputs, cut: &Cut) -> Vec<f64> {
        let pnos = &cut.pair.pnos;
        amplitudes(&cut.pair.exchange, &pnos.energies, at.f[0], at.f[1])
    }

    fn value(&self, at: &Inputs) -> f64 {
        let d = self.d;
        let mut total = 0.0;
        for (s, (&count, [a, g])) in self.counts().iter().zip(&self.weights).enumerate() {
            let cut = self.cut(at, count);
            let n = count;
            // ⟨A, Q Qᵀ⟩ = tr Qᵀ A Q, and ⟨G, Q f Qᵀ⟩ = ⟨Qᵀ G Q, f⟩.
            total += (0..n)
                .map(|x| within(&cut.q, a, d)[x * (n + 1)])
                .sum::<f64>();
            total += dot(&within(&cut.q, g, d), &within(&cut.q, &at.fock, d));
            if s > 0 {
                continue;
            }
            total += match self.class {
                Class::Strong => cut.pair.correction,
                Class::Weak => {
                    let b = within(&cut.q, &self.amplitudes, d);
                    cut.pair.energy_pao + dot(&b, &self.weak(at, &cut))
                }
            };
        }
        total
    }

    /// `Q̄` of one space at the case's point, its Fock block folded in, and
    /// that block's `F̃̄`; `folded` false leaves the fold out.
    fn space_bar(&self, cut: &Cut, [a, g]: &[Vec<f64>; 2], folded: bool) -> (Vec<f64>, Vec<f64>) {
        let (d, q) = (self.d, &cut.q);
        let f_bar = within(q, g, d);
        let f = within(q, &self.at.fock, d);
        let qf_bar = times(q, d, &f_bar);
        let mut bar = times(a, d, q);
        add(&mut bar, 1.0, &times(&times(g, d, q), d, &f));
        if folded {
            add(&mut bar, 1.0, &times(&self.at.fock, d, &qf_bar));
        }
        bar.iter_mut().for_each(|x| *x *= 2.0);
        let n = q.len() / d;
        (bar, matmul(&qf_bar, (d, n), false, q, (d, n), true))
    }

    /// [`pair_adjoint`] at the case's point, and the `F̃̄` that the spaces'
    /// Fock blocks give beside it.
    fn adjoint(&self, response: Response, folded: bool) -> (PairAdjoint, Vec<f64>) {
        let (d, at) = (self.d, &self.at);
        // In the frame of the test's T_D, where φ is diag(ε) already.
        let m = at.transform.len() / d;
        let k = within(&at.transform, &at.k, d);
        let phi = within(&at.transform, &at.fock, d);
        let energies: Vec<f64> = (0..m).map(|a| phi[a + a * m]).collect();
        let cuts: Vec<Cut> = self
            .counts()
            .iter()
            .map(|&count| {
                let pair =
                    pair_at_count(&k, &energies, at.f[0], at.f[1], self.diagonal, count).unwrap();
                let q = times(&at.transform, d, &pair.pnos.transform);
                Cut { pair, q }
            })
            .collect();
        let mut fock_out = vec![0.0; d * d];
        let mut q_bars = Vec::new();
        for (cut, weights) in cuts.iter().zip(&self.weights) {
            let (bar, fock) = self.space_bar(cut, weights, folded);
            add(&mut fock_out, 1.0, &fock);
            q_bars.push(bar);
        }

        // The weak pair's function of t: B's share of Q̄, and the multiplier.
        let (mut lambda, mut f_bar) = (Vec::new(), Vec::new());
        let mut f_elements = 0.0;
        if self.class == Class::Weak {
            let (q, n) = (&cuts[0].q, self.count);
            let t = self.weak(at, &cuts[0]);
            let b_t = transposed(&self.amplitudes, (d, d));
            let tt = transposed(&t, (n, n));
            add(
                &mut q_bars[0],
                1.0,
                &times(&times(&self.amplitudes, d, q), d, &tt),
            );
            add(&mut q_bars[0], 1.0, &times(&times(&b_t, d, q), d, &t));
            let e = &cuts[0].pair.pnos.energies;
            lambda = within(q, &self.amplitudes, d);
            for (x, l) in lambda.iter_mut().enumerate() {
                *l /= -(e[x % n] + e[x / n] - at.f[0] - at.f[1]);
            }
            let mut whole = matmul(&lambda, (n, n), false, &t, (n, n), true);
            add(
                &mut whole,
                1.0,
                &matmul(&lambda, (n, n), true, &t, (n, n), false),
            );
            f_bar = symmetrized(&whole, n);
            f_elements = -dot(&lambda, &t);
        }
        let own = match self.class {
            Class::Strong => Own::Strong,
            Class::Weak => Own::Weak {
                exchange: &lambda,
                fock: &f_bar,
            },
        };
        let point = Point {
            input: Input {
                pair: [2, if self.diagonal { 2 } else { 5 }],
                exchange: &k,
                energies: &energies,
                f_ii: at.f[0],
                f_jj: at.f[1],
            },
            transform: &at.transform,
            fitted: &at.k,
        };
        let space = |s: usize| KeptSpace {
            pnos: &cuts[s].pair.pnos,
            q_bar: &q_bars[s],
        };
        let single = self.single.map(|_| space(1));
        let mut out = pair_adjoint(&point, space(0), single, own, response).unwrap();
        out.f_ii += f_elements;
        out.f_jj += f_elements;
        (out, fock_out)
    }

    /// The step of a Fock element at `x = |dD| h / gap = 5e-3`: with n the
    /// largest occupation, `T ≤ √n / 2` and `|dT| ≤ √2 T / Δ`, so
    /// `|dD| ≤ 8 T |dT| ≤ 2 √2 n / Δ`.
    fn fock_step(&self) -> f64 {
        let (_, energies, _) = self.canonical(&self.at);
        let n = self.cut(&self.at, energies.len()).pair.pnos.occupations;
        let gaps = self.counts().into_iter();
        let gaps = gaps.filter(|&c| c > 0 && c < n.len());
        let gap = gaps.map(|c| n[c - 1] - n[c]).fold(n[0], f64::min);
        let smallest = 2.0 * energies[0] - self.at.f[0] - self.at.f[1];
        5e-3 * gap * smallest / (2.0 * 2.0_f64.sqrt() * n[0])
    }

    /// The errors along a direction in K, F̃, `T_D` and `(F_ii, F_jj)`, each
    /// over its adjoint's largest element.
    fn errors(&self, rng: &mut XorShiftRng, out: &PairAdjoint, fock_out: &[f64]) -> [f64; 4] {
        let (d, at) = (self.d, &self.at);
        let t = &at.transform;
        let t_phi = times(t, d, &out.fock);
        let mut fock_bar = fock_out.to_vec();
        let m = t.len() / d;
        add(
            &mut fock_bar,
            1.0,
            &matmul(&t_phi, (d, m), false, t, (d, m), true),
        );
        let mut transform_bar = out.transform.clone();
        add(&mut transform_bar, 2.0, &times(&at.fock, d, &t_phi));

        // With nothing dropped a strong pair's function does not depend on K
        // or F at all: the weights' own size is the scale then.
        let constant = self.class == Class::Strong && self.counts().iter().all(|&c| c == m);
        let error = |step: f64, bar: &[f64], v: &[f64], at: &dyn Fn(f64) -> Inputs| {
            let along = central(step, |h| self.value(&at(h)));
            let scale = if constant { 1.0 } else { max_abs(bar) };
            (dot(bar, v) - along).abs() / scale
        };
        let v = unit(if self.diagonal {
            symmetric(rng, d, 1.0)
        } else {
            random(rng, d * d, 1.0)
        });
        let k = error(STEP, &out.exchange, &v, &|h| Inputs {
            k: moved(&at.k, h, &v),
            ..at.clone()
        });
        let v = unit(symmetric(rng, d, 1.0));
        let fock = error(STEP, &fock_bar, &v, &|h| Inputs {
            fock: moved(&at.fock, h, &v),
            ..at.clone()
        });
        let v = unit(random(rng, t.len(), 1.0));
        let transform = error(STEP, &transform_bar, &v, &|h| Inputs {
            transform: moved(t, h, &v),
            ..at.clone()
        });
        let v = unit(random(rng, 2, 1.0));
        let f = error(self.fock_step(), &[out.f_ii, out.f_jj], &v, &|h| Inputs {
            f: [at.f[0] + h * v[0], at.f[1] + h * v[1]],
            ..at.clone()
        });
        [k, fock, transform, f]
    }
}

/// Amplitudes `t`, `ends[2]` square, block diagonal in a random basis with
/// blocks ending at `ends`, of singular values up to 0.71 in the first,
/// 0.35 in the second and 0.1 in the third. Symmetric for a diagonal pair,
/// each block with a skew part a third its size for another.
fn planted(rng: &mut XorShiftRng, diagonal: bool, ends: [usize; 3]) -> Vec<f64> {
    let m = ends[2];
    let mut inner = vec![0.0; m * m];
    let mut start = 0;
    for (&end, (low, high)) in ends.iter().zip([(0.5, 0.65), (0.2, 0.32), (0.01, 0.1)]) {
        let n = end - start;
        let u = orthogonal(rng, n);
        let scaled: Vec<f64> = (0..n * n)
            .scan(0.0, |value, x| {
                if x % n == 0 {
                    let sign = if rng.random_range(0..2) == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    *value = sign * rng.random_range(low..high);
                }
                Some(u[x] * *value)
            })
            .collect();
        let mut block = symmetrized(&matmul(&scaled, (n, n), false, &u, (n, n), true), n);
        if !diagonal {
            let x = random(rng, n * n, low / (3.0 * n as f64).max(1.0));
            add(&mut block, 1.0, &x);
            add(&mut block, -1.0, &transposed(&x, (n, n)));
        }
        for b in 0..n {
            for a in 0..n {
                inner[start + a + m * (start + b)] = block[a + n * b];
            }
        }
        start = end;
    }
    let u = orthogonal(rng, m);
    let ut = times(&u, m, &inner);
    let t = matmul(&ut, (m, m), false, &u, (m, m), true);
    if diagonal { symmetrized(&t, m) } else { t }
}

/// `CASES` pairs of one kind, their counts from `counts`.
fn check(
    seed: u64,
    kind: (bool, Class),
    singles: bool,
    counts: impl Fn(&mut XorShiftRng, usize) -> (usize, usize),
) {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let mut worst = [0.0_f64; 4];
    let mut asymmetry = 0.0_f64;
    for number in 0..CASES {
        let m = rng.random_range(4..=14);
        let (count, outer) = counts(&mut rng, m);
        let case = Case::new(&mut rng, kind, (m, count, outer), singles);
        let (out, fock) = case.adjoint(Response::default(), true);
        let errors = case.errors(&mut rng, &out, &fock);
        for (worst, error) in worst.iter_mut().zip(errors) {
            *worst = worst.max(error);
        }
        assert_eq!(out.single.is_some(), singles);
        for space in [Some(out.pair), out.single].into_iter().flatten() {
            asymmetry = asymmetry.max(space.kept_asymmetry);
        }
        assert!(
            errors.iter().all(|&e| e <= BAR) && asymmetry <= SYMMETRY_BAR,
            "case {number}, m {m}, counts {count}, {outer}: K, F̃, T, F {errors:?}, asymmetry \
             {asymmetry:e}"
        );
        assert_eq!(out.pair.occupation_gap.is_finite(), 0 < count && count < m);
    }
    println!(
        "{kind:?}, singles {singles}: worst K {:.1e}, F̃ {:.1e}, T {:.1e}, F {:.1e}, dᵀ d̄ \
         {asymmetry:.1e}",
        worst[0], worst[1], worst[2], worst[3]
    );
}

#[test]
fn a_diagonal_pair_with_both_spaces() {
    check(62050, (true, Class::Strong), true, |rng, m| {
        let count = rng.random_range(1..m - 1);
        (count, rng.random_range(count + 1..m))
    });
}

#[test]
fn an_off_diagonal_pair_strong_and_weak() {
    for (seed, class) in [(62051, Class::Strong), (62052, Class::Weak)] {
        check(seed, (false, class), false, |rng, m| {
            let count = rng.random_range(1..m);
            (count, count)
        });
    }
}

#[test]
fn a_weak_pair_with_no_pno() {
    check(62053, (false, Class::Weak), false, |_, _| (0, 0));
}

/// A diagonal pair whose every PNO is the singles' alone.
#[test]
fn a_diagonal_pair_with_singles_and_no_pno() {
    check(62059, (true, Class::Strong), true, |rng, m| {
        (0, rng.random_range(1..m))
    });
}

/// Nothing dropped by either cut, then by the singles' alone.
#[test]
fn a_space_that_drops_nothing() {
    check(62054, (false, Class::Strong), false, |_, m| (m, m));
    check(62055, (true, Class::Strong), true, |_, m| (m, m));
    check(62056, (true, Class::Strong), true, |rng, m| {
        (rng.random_range(1..m), m)
    });
}

/// Two spaces at one count answer as one space with the two `Q̄` summed.
#[test]
fn two_equal_cuts_are_one() {
    let mut rng = XorShiftRng::seed_from_u64(62057);
    let mut worst = 0.0_f64;
    for _ in 0..CASES {
        let m = rng.random_range(4..=14);
        let count = rng.random_range(1..m);
        let kind = (true, Class::Strong);
        let mut case = Case::new(&mut rng, kind, (m, count, count), true);
        let (two, _) = case.adjoint(Response::default(), true);
        let [first, second] = &mut case.weights;
        for (x, y) in first.iter_mut().zip(second.iter()) {
            add(x, 1.0, y);
        }
        case.single = None;
        let (one, _) = case.adjoint(Response::default(), true);
        for (x, y) in [
            (&two.transform, &one.transform),
            (&two.fock, &one.fock),
            (&two.exchange, &one.exchange),
            (&vec![two.f_ii, two.f_jj], &vec![one.f_ii, one.f_jj]),
        ] {
            let mut difference = x.clone();
            add(&mut difference, -1.0, y);
            worst = worst.max(max_abs(&difference) / max_abs(y));
        }
    }
    println!("two equal cuts against one: {worst:.1e}");
    assert!(worst <= 1e-12);
}

/// Each switch turns off its own space's response and no other's, the
/// difference check then fails, and a `Q̄` without its Fock block's fold is
/// not symmetric.
#[test]
fn the_switches_and_the_asymmetry_see_what_is_missing() {
    let mut rng = XorShiftRng::seed_from_u64(62058);
    let case = Case::new(&mut rng, (true, Class::Strong), (10, 4, 7), true);
    let (relaxed, fixed) = (PnoResponse::Relaxed, PnoResponse::Unrelaxed);
    let half = |pair, single| Response { pair, single };
    let k = |response| case.adjoint(response, true).0.exchange;
    let (all, none) = (k(half(relaxed, relaxed)), k(half(fixed, fixed)));
    let pair = k(half(relaxed, fixed));
    let single = k(half(fixed, relaxed));
    // The responses add: all − none = (pair − none) + (single − none).
    let mut rest = all.clone();
    add(&mut rest, -1.0, &pair);
    add(&mut rest, -1.0, &single);
    add(&mut rest, 1.0, &none);
    assert!(max_abs(&rest) <= 1e-12 * max_abs(&all));
    for response in [
        half(fixed, fixed),
        half(fixed, relaxed),
        half(relaxed, fixed),
    ] {
        let (out, fock) = case.adjoint(response, true);
        let error = case.errors(&mut rng, &out, &fock)[0];
        assert!(error > 1e4 * BAR, "{response:?} is off by {error:e}");
    }
    let (out, _) = case.adjoint(Response::default(), false);
    for space in [out.pair, out.single.unwrap()] {
        assert!(space.kept_asymmetry > 1e-3, "{space:?}");
    }
}

/// A cut between two equal occupations is an error naming the pair, at
/// either space.
#[test]
fn a_degenerate_cut_is_an_error() {
    // Equal amplitudes on the diagonal: every occupation is the same.
    let m = 4;
    let energies = [1.0; 4];
    let mut k = vec![0.0; m * m];
    k.iter_mut().step_by(m + 1).for_each(|x| *x = -0.5);
    let mut one = vec![0.0; m * m];
    one.iter_mut().step_by(m + 1).for_each(|x| *x = 1.0);
    let at = |count: usize| pair_at_count(&k, &energies, -0.5, -0.5, true, count).unwrap();
    let (whole, cut) = (at(m), at(2));
    let bar = vec![1.0; m * m];
    let point = Point {
        input: Input {
            pair: [3, 3],
            exchange: &k,
            energies: &energies,
            f_ii: -0.5,
            f_jj: -0.5,
        },
        transform: &one,
        fitted: &k,
    };
    fn space<'a>(pair: &'a Pair, bar: &'a [f64]) -> KeptSpace<'a> {
        let pnos = &pair.pnos;
        let q_bar = &bar[..pnos.n * pnos.len()];
        KeptSpace { pnos, q_bar }
    }
    let run = |a: &Pair, b: &Pair| {
        let (a, b) = (space(a, &bar), space(b, &bar));
        pair_adjoint(&point, a, Some(b), Own::Strong, Response::default())
    };
    assert!(run(&whole, &whole).is_ok());
    for error in [run(&cut, &whole), run(&whole, &cut)] {
        let error = error.expect_err("the cut splits a degenerate set");
        assert!(error.to_string().contains("pair (3, 3)"), "{error}");
    }
}
