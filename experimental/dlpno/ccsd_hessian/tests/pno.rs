//! `pno`'s tangents against five-point differences of `pair_at_count` at both
//! counts and of `ccsd_gradient::pno::pair_adjoint` (#6581).
//!
//! **The draws** are `../ccsd_gradient/tests/pno.rs`'s: amplitudes block
//! diagonal between the PNOs kept by both cuts, by the singles' alone and by
//! neither, so that both cuts have gaps of at least [`GAP`] of the largest
//! occupation; K, F̃ and `T_D` over `d ≥ m` redundant PAOs, `T_D` free (no
//! overlap ties it).
//!
//! **What moves**: K, F̃, `T_D` and the two Fock elements, each alone along a
//! unit direction and then all at once. φ is `T_Dᵀ F̃ T_D` whole, so a
//! displaced point runs in the basis W that diagonalizes it and its results
//! are carried back.
//!
//! **Forwards**, what a rotation inside a space leaves alone: `d dᵀ`,
//! `d f dᵀ` and `d (dᵀ k d) dᵀ` over the PAOs, and `Q Qᵀ`. **Backwards**, the
//! adjoints of `T_D`, φ, K and the Fock elements, `Q̄` the gradient of
//! `Σ_s ⟨A_s, Q Qᵀ⟩ + ⟨G_s, Q f Qᵀ⟩`, and for a weak pair of `⟨B, Q t Qᵀ⟩`
//! with its multiplier, all remade at each displaced point.
//!
//! The bar, by the issue: [`BAR`], 1e-7 of the tangent's largest element. The
//! step is a pair's own, `Case::step`: a cut expands in
//! `x = |D^v| h / gap`, the stencil truncates at x⁴ and rounds at ε over the
//! gap and h. `notes/pno.md` has the scan.

use fb_dlpno_ccsd::linalg::{add, eigh, matmul, transposed};
use fb_dlpno_ccsd_gradient::pno::{KeptSpace, Own, PairAdjoint, Point, Response, pair_adjoint};
use fb_dlpno_ccsd_hessian::pno::{
    KeptSpaceTangent, PairAdjointTangent, PairTangent, PointTangent, input_tangent,
    pair_adjoint_tangent, pair_tangent,
};
use fb_dlpno_mp2::pno::{Pair, pair_at_count};
use fb_dlpno_mp2_gradient::pairs::PnoResponse;
use fb_dlpno_mp2_gradient::pno::Input;
use fb_dlpno_mp2_hessian::domain::DomainTangent;
use fb_dlpno_mp2_hessian::pno::{PnoInputTangent, amplitudes_tangent};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-7;
const GAP: f64 = 1e-2;
const CASES: usize = 60;

/// The antisymmetric part of `(dᵀ d̄)^v`: rounding over the PAO energies'
/// range.
const SYMMETRY_BAR: f64 = 1e-11;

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

/// The five-point central difference at `step` of a family of arrays.
fn central(step: f64, value: impl Fn(f64) -> Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let [a, b, c, d] = [-2.0, -1.0, 1.0, 2.0].map(|k| value(k * step));
    let one = |q: usize| {
        let at = |x: usize| (8.0 * (c[q][x] - b[q][x]) - (d[q][x] - a[q][x])) / (12.0 * step);
        (0..a[q].len()).map(at).collect()
    };
    (0..a.len()).map(one).collect()
}

/// `[x, x^v]` of a polynomial of degree four at most, by the stencil exact
/// for it at any step.
fn along(value: impl Fn(f64) -> Vec<f64>) -> [Vec<f64>; 2] {
    let [slope] = central(0.25, |h| vec![value(h)]).try_into().unwrap();
    [value(0.0), slope]
}

/// The largest element of `got − want` over `got`'s largest, or over 1 where
/// the function is `constant` or `got` zero throughout.
fn error(got: &[f64], want: &[f64], constant: bool) -> f64 {
    let mut apart = got.to_vec();
    add(&mut apart, -1.0, want);
    let largest = max_abs(got);
    let scale = if constant || largest == 0.0 {
        1.0
    } else {
        largest
    };
    match max_abs(&apart) {
        0.0 => 0.0,
        apart => apart / scale,
    }
}

/// What a pair's own energy is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Class {
    Strong,
    Weak,
}

/// The inputs that move, column-major: K and F̃ `d × d`, `T_D` `d × m`. A
/// direction in them, too.
#[derive(Clone)]
struct Inputs {
    k: Vec<f64>,
    fock: Vec<f64>,
    transform: Vec<f64>,
    f: [f64; 2],
}

impl Inputs {
    fn moved(&self, h: f64, v: &Inputs) -> Inputs {
        Inputs {
            k: moved(&self.k, h, &v.k),
            fock: moved(&self.fock, h, &v.fock),
            transform: moved(&self.transform, h, &v.transform),
            f: [self.f[0] + h * v.f[0], self.f[1] + h * v.f[1]],
        }
    }
}

/// One pair, its counts and the seeded function's weights.
struct Case {
    diagonal: bool,
    class: Class,
    d: usize,
    at: Inputs,
    /// `[A, G]` per space.
    weights: [[Vec<f64>; 2]; 2],
    /// B, of a weak pair's amplitudes.
    amplitudes: Vec<f64>,
    count: usize,
    single: Option<usize>,
}

/// The forward at some inputs: the basis W of the PAOs that diagonalizes φ,
/// the point in it, and each cut there.
struct Forward {
    w: Vec<f64>,
    k: Vec<f64>,
    energies: Vec<f64>,
    transform: Vec<f64>,
    cuts: Vec<(Pair, Vec<f64>)>,
}

/// A space's `Q̄` and, of a weak pair, its multiplier's `k̄` and `f̄`, each
/// with a tangent or alone.
struct Bars<const N: usize> {
    q_bar: Vec<[Vec<f64>; N]>,
    weak: Option<[[Vec<f64>; N]; 2]>,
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

    /// The pair's class and position in the pair list.
    fn pair(&self) -> [usize; 2] {
        [2, if self.diagonal { 2 } else { 5 }]
    }

    fn counts(&self) -> Vec<usize> {
        [Some(self.count), self.single]
            .into_iter()
            .flatten()
            .collect()
    }

    /// The forward at `at`; W is 1 at the case's own point, where φ is
    /// diagonal already.
    fn forward(&self, at: &Inputs, reference: bool) -> Forward {
        let m = at.transform.len() / self.d;
        let phi = symmetrized(&within(&at.transform, &at.fock, self.d), m);
        let (energies, w) = if reference {
            let mut one = vec![0.0; m * m];
            one.iter_mut().step_by(m + 1).for_each(|x| *x = 1.0);
            ((0..m).map(|a| phi[a * (m + 1)]).collect(), one)
        } else {
            eigh(&phi, m).unwrap()
        };
        let transform = times(&at.transform, self.d, &w);
        let k = within(&transform, &at.k, self.d);
        let [f_ii, f_jj] = at.f;
        let cut = |&count: &usize| {
            let pair = pair_at_count(&k, &energies, f_ii, f_jj, self.diagonal, count).unwrap();
            let q = times(&transform, self.d, &pair.pnos.transform);
            (pair, q)
        };
        Forward {
            cuts: self.counts().iter().map(cut).collect(),
            w,
            k,
            energies,
            transform,
        }
    }

    fn point<'a>(&self, at: &'a Inputs, of: &'a Forward) -> Point<'a> {
        Point {
            input: Input {
                pair: self.pair(),
                exchange: &of.k,
                energies: &of.energies,
                f_ii: at.f[0],
                f_jj: at.f[1],
            },
            transform: &of.transform,
            fitted: &at.k,
        }
    }

    /// Space s's `Q̄` of the weights: `2 (A Q + G Q f + F̃ Q f̄)`,
    /// `f = Qᵀ F̃ Q`, `f̄ = Qᵀ G Q`, and for a weak pair's own
    /// `B Q tᵀ + Bᵀ Q t`.
    fn q_bar(&self, s: usize, fock: &[f64], q: &[f64], t: Option<&[f64]>) -> Vec<f64> {
        let (d, [a, g]) = (self.d, &self.weights[s]);
        let mut bar = times(a, d, q);
        add(
            &mut bar,
            1.0,
            &times(&times(g, d, q), d, &within(q, fock, d)),
        );
        add(
            &mut bar,
            1.0,
            &times(&times(fock, d, q), d, &within(q, g, d)),
        );
        bar.iter_mut().for_each(|x| *x *= 2.0);
        if let Some(t) = t {
            let n = q.len() / d;
            let b = &self.amplitudes;
            let turned = transposed(t, (n, n));
            add(&mut bar, 1.0, &times(&times(b, d, q), d, &turned));
            let b = transposed(b, (d, d));
            add(&mut bar, 1.0, &times(&times(&b, d, q), d, t));
        }
        bar
    }

    /// The solution x of `s + f x + x f − (F_ii + F_jj) x = 0` in the pair's
    /// PNOs: its amplitudes for `s = dᵀ k d`, its multiplier for `s = t̄`.
    fn solution(&self, f: [f64; 2], energies: &[f64], source: &[f64]) -> Vec<f64> {
        let n = energies.len();
        let over = |(x, s): (usize, &f64)| -s / (energies[x % n] + energies[x / n] - f[0] - f[1]);
        source.iter().enumerate().map(over).collect()
    }

    /// `f̄ = sym(λ tᵀ + λᵀ t)`.
    fn weak_fock(&self, lambda: &[f64], t: &[f64]) -> Vec<f64> {
        let n = self.count;
        let mut out = matmul(lambda, (n, n), false, t, (n, n), true);
        let second = matmul(lambda, (n, n), true, t, (n, n), false);
        add(&mut out, 1.0, &second);
        symmetrized(&out, n)
    }

    /// What `pair_adjoint` is handed at `at`.
    fn bars(&self, at: &Inputs, of: &Forward) -> Bars<1> {
        let (pair, q) = &of.cuts[0];
        let e = &pair.pnos.energies;
        let weak = (self.class == Class::Weak).then(|| {
            let t = self.solution(at.f, e, &pair.exchange);
            let lambda = self.solution(at.f, e, &within(q, &self.amplitudes, self.d));
            (t, lambda)
        });
        let t = |s: usize| weak.as_ref().filter(|_| s == 0).map(|(t, _)| &t[..]);
        let q_bar = |(s, (_, q)): (usize, &(Pair, Vec<f64>))| [self.q_bar(s, &at.fock, q, t(s))];
        Bars {
            q_bar: of.cuts.iter().enumerate().map(q_bar).collect(),
            weak: weak.as_ref().map(|(t, lambda)| {
                let fock = self.weak_fock(lambda, t);
                [[lambda.clone()], [fock]]
            }),
        }
    }

    /// The same at the case's point with its tangents along `v`.
    fn bars_along(
        &self,
        of: &Forward,
        v: &Inputs,
        (input_v, of_v): (&PnoInputTangent, &PairTangent),
    ) -> Bars<2> {
        let d = self.d;
        let (pair, q) = &of.cuts[0];
        let q_v = &of_v.pair.q;
        let weak = (self.class == Class::Weak).then(|| {
            let pnos_v = &of_v.pair.pnos;
            let solved = |source: &[f64], source_v: &[f64]| {
                let input = Input {
                    pair: self.pair(),
                    exchange: source,
                    energies: &pair.pnos.energies,
                    f_ii: self.at.f[0],
                    f_jj: self.at.f[1],
                };
                let input_v = PnoInputTangent {
                    exchange: source_v.to_vec(),
                    fock: pnos_v.fock.clone(),
                    ..*input_v
                };
                let of = amplitudes_tangent(&input, &input_v);
                [of.amplitudes, of.amplitudes_v]
            };
            let [b, b_v] = along(|h| within(&moved(q, h, q_v), &self.amplitudes, d));
            (solved(&pair.exchange, &pnos_v.exchange), solved(&b, &b_v))
        });
        let cuts_v: Vec<_> = [Some(&of_v.pair), of_v.single.as_ref()]
            .into_iter()
            .flatten()
            .collect();
        let q_bar = |s: usize| {
            let (q, q_v) = (&of.cuts[s].1, &cuts_v[s].q);
            let t = weak.as_ref().filter(|_| s == 0).map(|(t, _)| t);
            along(|h| {
                let t = t.map(|[t, t_v]| moved(t, h, t_v));
                let fock = moved(&self.at.fock, h, &v.fock);
                self.q_bar(s, &fock, &moved(q, h, q_v), t.as_deref())
            })
        };
        Bars {
            q_bar: (0..cuts_v.len()).map(q_bar).collect(),
            weak: weak.map(|([t, t_v], [lambda, lambda_v])| {
                let fock =
                    along(|h| self.weak_fock(&moved(&lambda, h, &lambda_v), &moved(&t, h, &t_v)));
                [[lambda, lambda_v], fock]
            }),
        }
    }

    /// What is differenced: the forward's frame-free products, a cut's four
    /// after another, then the reverse's four adjoints, in the frame of the
    /// case's own PAOs.
    fn values(&self, at: &Inputs) -> Vec<Vec<f64>> {
        let of = self.forward(at, false);
        let m = of.energies.len();
        let mut out = Vec::new();
        for (pair, q) in &of.cuts {
            let (pnos, n) = (&pair.pnos, pair.pnos.len());
            let d = times(&of.w, m, &pnos.transform);
            let mut f = vec![0.0; n * n];
            (f.iter_mut().step_by(n + 1).zip(&pnos.energies)).for_each(|(f, e)| *f = *e);
            out.push(matmul(&d, (m, n), false, &d, (m, n), true));
            for x in [&f, &pair.exchange] {
                out.push(matmul(&times(&d, m, x), (m, n), false, &d, (m, n), true));
            }
            out.push(matmul(q, (self.d, n), false, q, (self.d, n), true));
        }
        let bars = self.bars(at, &of);
        let space = |s: usize| KeptSpace {
            pnos: &of.cuts[s].0.pnos,
            q_bar: &bars.q_bar[s][0],
        };
        let own = match &bars.weak {
            None => Own::Strong,
            Some([[exchange], [fock]]) => Own::Weak { exchange, fock },
        };
        let single = self.single.map(|_| space(1));
        let point = self.point(at, &of);
        let bar = pair_adjoint(&point, space(0), single, own, Response::default()).unwrap();
        out.extend(adjoints(&bar, &of.w));
        out
    }

    /// The step of a direction: `x = |D^v| h / gap` at 5e-3. With n the largest occupation, `T ≤ √n / 2`; `|T^v|` is at most
    /// `(|k^v| + 2 T |φ^v| + |F^v| T) / Δ`, and `|D^v| ≤ 8 T |T^v|`.
    fn step(&self, of: &Forward, input_v: &PnoInputTangent) -> f64 {
        let at = |count| {
            let [f_ii, f_jj] = self.at.f;
            pair_at_count(&of.k, &of.energies, f_ii, f_jj, self.diagonal, count).unwrap()
        };
        let n = at(of.energies.len()).pnos.occupations;
        let gaps = self.counts().into_iter();
        let gaps = gaps.filter(|&c| c > 0 && c < n.len());
        let gap = gaps.map(|c| n[c - 1] - n[c]).fold(n[0], f64::min);
        let lowest = of.energies.iter().fold(f64::INFINITY, |s, e| s.min(*e));
        let delta = 2.0 * lowest - self.at.f[0] - self.at.f[1];
        let norm = |x: &[f64]| dot(x, x).sqrt();
        let t = 0.5 * n[0].sqrt();
        let turned = t * (2.0 * norm(&input_v.fock) + (input_v.f_ii + input_v.f_jj).abs());
        let t_v = (norm(&input_v.exchange) + turned) / delta;
        5e-3 * gap / (8.0 * t * t_v)
    }

    /// Everything along `v`: the tangents of [`Case::values`], the reverse
    /// itself, and the step to difference at.
    fn tangents(&self, v: &Inputs, response: Response) -> (Vec<Vec<f64>>, PairAdjointTangent, f64) {
        let (at, d) = (&self.at, self.d);
        let of = self.forward(at, true);
        let m = of.energies.len();
        let point = self.point(at, &of);
        let phi = |h: f64| {
            within(
                &moved(&at.transform, h, &v.transform),
                &moved(&at.fock, h, &v.fock),
                d,
            )
        };
        let domain_v = DomainTangent {
            transform: v.transform.clone(),
            fock: symmetrized(&along(phi)[1], m),
            metric: Vec::new(),
            span: None,
        };
        let input_v = input_tangent(&point, &domain_v, &v.k, v.f);
        let point_v = PointTangent {
            input: &input_v,
            transform: &v.transform,
            fitted: &v.k,
        };
        let pnos = |s: usize| &of.cuts[s].0.pnos;
        let of_v = pair_tangent(&point, &point_v, pnos(0), self.single.map(|_| pnos(1))).unwrap();

        let mut out = Vec::new();
        let cuts_v = [Some(&of_v.pair), of_v.single.as_ref()];
        for ((pair, q), cut) in of.cuts.iter().zip(cuts_v.into_iter().flatten()) {
            let (kept, n) = (&pair.pnos, pair.pnos.len());
            // dᵀ d^v = 0: the frame.
            let turn = matmul(
                &kept.transform,
                (m, n),
                true,
                &cut.pnos.transform,
                (m, n),
                false,
            );
            assert!(max_abs(&turn) <= 1e-10 * max_abs(&cut.pnos.transform).max(1.0));
            let f = within(&kept.transform, &diagonal(&of.energies), m);
            let of_x = |x: &[f64], x_v: &[f64]| {
                let [_, slope] = along(|h| {
                    let d = moved(&kept.transform, h, &cut.pnos.transform);
                    let half = times(&d, m, &moved(x, h, x_v));
                    matmul(&half, (m, n), false, &d, (m, n), true)
                });
                slope
            };
            out.push(of_x(&diagonal(&vec![1.0; n]), &vec![0.0; n * n]));
            out.push(of_x(&f, &cut.pnos.fock));
            out.push(of_x(&pair.exchange, &cut.pnos.exchange));
            let [_, slope] = along(|h| {
                let q = moved(q, h, &cut.q);
                matmul(&q, (d, n), false, &q, (d, n), true)
            });
            out.push(slope);
        }

        let bars = self.bars_along(&of, v, (&input_v, &of_v));
        let space = |s: usize, cut| KeptSpaceTangent {
            space: KeptSpace {
                pnos: pnos(s),
                q_bar: &bars.q_bar[s][0],
            },
            cut,
            q_bar: &bars.q_bar[s][1],
        };
        let own = |which: usize| match &bars.weak {
            None => Own::Strong,
            Some([exchange, fock]) => Own::Weak {
                exchange: &exchange[which],
                fock: &fock[which],
            },
        };
        let bar = pair_adjoint_tangent(
            &point,
            &point_v,
            &of_v.amplitudes,
            space(0, &of_v.pair),
            of_v.single.as_ref().map(|cut| space(1, cut)),
            [own(0), own(1)],
            response,
        );
        out.extend(adjoints(&bar.along, &diagonal(&vec![1.0; m])));
        let step = self.step(&of, &input_v);
        (out, bar, step)
    }

    /// `pair_adjoint` at the case's own point.
    fn still(&self) -> PairAdjoint {
        let of = self.forward(&self.at, true);
        let bars = self.bars(&self.at, &of);
        let space = |s: usize| KeptSpace {
            pnos: &of.cuts[s].0.pnos,
            q_bar: &bars.q_bar[s][0],
        };
        let own = match &bars.weak {
            None => Own::Strong,
            Some([[exchange], [fock]]) => Own::Weak { exchange, fock },
        };
        let single = self.single.map(|_| space(1));
        let point = self.point(&self.at, &of);
        pair_adjoint(&point, space(0), single, own, Response::default()).unwrap()
    }

    /// Unit directions in K, F̃, `T_D` and `(F_ii, F_jj)`, each alone, then
    /// their sum.
    fn directions(&self, rng: &mut XorShiftRng) -> [Inputs; 5] {
        let (d, at) = (self.d, &self.at);
        let zero = Inputs {
            k: vec![0.0; d * d],
            fock: vec![0.0; d * d],
            transform: vec![0.0; at.transform.len()],
            f: [0.0; 2],
        };
        let k = Inputs {
            k: unit(if self.diagonal {
                symmetric(rng, d, 1.0)
            } else {
                random(rng, d * d, 1.0)
            }),
            ..zero.clone()
        };
        let fock = Inputs {
            fock: unit(symmetric(rng, d, 1.0)),
            ..zero.clone()
        };
        let transform = Inputs {
            transform: unit(random(rng, at.transform.len(), 1.0)),
            ..zero.clone()
        };
        let f = unit(random(rng, 2, 1.0));
        let f = Inputs {
            f: if self.diagonal {
                [f[0]; 2]
            } else {
                [f[0], f[1]]
            },
            ..zero.clone()
        };
        let all = [&k, &fock, &transform, &f]
            .into_iter()
            .fold(zero, |sum, v| sum.moved(1.0, v));
        [k, fock, transform, f, all]
    }
}

/// `diag(x)`.
fn diagonal(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![0.0; n * n];
    (out.iter_mut().step_by(n + 1).zip(x)).for_each(|(out, x)| *out = *x);
    out
}

/// `T̄_D`, `φ̄`, `K̄` and the two Fock elements', a point's carried back out of
/// its basis W.
fn adjoints(bar: &PairAdjoint, w: &[f64]) -> [Vec<f64>; 4] {
    let m = w.len().isqrt();
    let d = bar.transform.len() / m;
    let phi = matmul(&times(w, m, &bar.fock), (m, m), false, w, (m, m), true);
    [
        matmul(&bar.transform, (d, m), false, w, (m, m), true),
        phi,
        bar.exchange.clone(),
        vec![bar.f_ii, bar.f_jj],
    ]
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

/// [`Case::directions`], by what moves.
const MOVED: [&str; 5] = ["K", "F̃", "T_D", "F_ii, F_jj", "all"];

/// `CASES` pairs of one kind, their counts from `counts`.
fn check(
    seed: u64,
    kind: (bool, Class),
    singles: bool,
    counts: impl Fn(&mut XorShiftRng, usize) -> (usize, usize),
) {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    // Forwards and backwards, per direction.
    let mut worst = [[0.0_f64; 2]; 5];
    let (mut asymmetry, mut apart) = (0.0_f64, 0.0_f64);
    for number in 0..CASES {
        let m = rng.random_range(4..=14);
        let (count, outer) = counts(&mut rng, m);
        let case = Case::new(&mut rng, kind, (m, count, outer), singles);
        let still = case.still();
        // With nothing dropped a strong pair's function does not depend on K
        // or the Fock elements at all, and with nothing kept there is none.
        let constant = kind.1 == Class::Strong && case.counts().iter().all(|&c| c == m || c == 0);
        for ((v, worst), what) in case.directions(&mut rng).iter().zip(&mut worst).zip(MOVED) {
            let (got, bar, step) = case.tangents(v, Response::default());
            let want = central(step, |h| case.values(&case.at.moved(h, v)));
            assert_eq!(got.len(), want.len());
            let forward = 4 * case.counts().len();
            for (at, (got, want)) in got.iter().zip(&want).enumerate() {
                let error = error(got, want, constant);
                let side = usize::from(at >= forward);
                worst[side] = worst[side].max(error);
                assert!(
                    error <= BAR,
                    "case {number}, m {m}, counts {count}, {outer}, {what} moving, array {at} of \
                     {}: {error:e} at step {step:e}, largest {:e}",
                    got.len(),
                    max_abs(got)
                );
            }
            for (x, y) in [
                (&bar.still.transform, &still.transform),
                (&bar.still.fock, &still.fock),
                (&bar.still.exchange, &still.exchange),
            ] {
                apart = apart.max(error(y, x, false));
            }
            assert_eq!(bar.along.single.is_some(), singles);
            for space in [Some(bar.along.pair), bar.along.single]
                .into_iter()
                .flatten()
            {
                asymmetry = asymmetry.max(space.kept_asymmetry);
            }
        }
    }
    for (what, [forward, reverse]) in MOVED.iter().zip(worst) {
        println!("{kind:?}, singles {singles}, {what}: forwards {forward:.1e}, back {reverse:.1e}");
    }
    println!("  (dᵀ d̄)^v apart {asymmetry:.1e}, the gradient's own {apart:.1e}");
    assert!(asymmetry <= SYMMETRY_BAR && apart <= 1e-12);
}

#[test]
fn a_diagonal_pair_with_both_spaces() {
    check(65810, (true, Class::Strong), true, |rng, m| {
        let count = rng.random_range(1..m - 1);
        (count, rng.random_range(count + 1..m))
    });
}

#[test]
fn an_off_diagonal_pair_strong_and_weak() {
    for (seed, class) in [(65811, Class::Strong), (65812, Class::Weak)] {
        check(seed, (false, class), false, |rng, m| {
            let count = rng.random_range(1..m);
            (count, count)
        });
    }
}

#[test]
fn a_weak_pair_with_no_pno() {
    check(65813, (false, Class::Weak), false, |_, _| (0, 0));
}

/// Nothing dropped by either cut, then by the singles' alone; and a pair
/// whose every PNO is the singles' alone.
#[test]
fn a_space_that_drops_or_keeps_nothing() {
    check(65814, (false, Class::Strong), false, |_, m| (m, m));
    check(65815, (true, Class::Strong), true, |_, m| (m, m));
    check(65816, (true, Class::Strong), true, |rng, m| {
        (rng.random_range(1..m), m)
    });
    check(65817, (true, Class::Strong), true, |rng, m| {
        (0, rng.random_range(1..m))
    });
}

/// Two spaces at one count answer as one space with the two `Q̄` summed.
#[test]
fn two_equal_cuts_are_one() {
    let mut rng = XorShiftRng::seed_from_u64(65818);
    let mut worst = 0.0_f64;
    for _ in 0..CASES {
        let m = rng.random_range(4..=14);
        let count = rng.random_range(1..m);
        let kind = (true, Class::Strong);
        let mut case = Case::new(&mut rng, kind, (m, count, count), true);
        let [.., v] = case.directions(&mut rng);
        let (two, ..) = case.tangents(&v, Response::default());
        let [first, second] = &mut case.weights;
        for (x, y) in first.iter_mut().zip(second.iter()) {
            add(x, 1.0, y);
        }
        case.single = None;
        let (one, ..) = case.tangents(&v, Response::default());
        // Both cuts' products are the one's, and the adjoints'.
        for (x, y) in two[..4].iter().zip(&one).chain(two[4..].iter().zip(&one)) {
            worst = worst.max(error(y, x, false));
        }
    }
    println!("two equal cuts against one: {worst:.1e}");
    assert!(worst <= 1e-10);
}

/// The difference sees either space's response left out of the reverse's
/// tangent.
#[test]
fn a_response_left_out_is_seen() {
    let mut rng = XorShiftRng::seed_from_u64(65819);
    let case = Case::new(&mut rng, (true, Class::Strong), (10, 4, 7), true);
    let [.., v] = case.directions(&mut rng);
    let (relaxed, fixed) = (PnoResponse::Relaxed, PnoResponse::Unrelaxed);
    let (whole, _, step) = case.tangents(&v, Response::default());
    let want = central(step, |h| case.values(&case.at.moved(h, &v)));
    let k = whole.len() - 2;
    assert!(error(&whole[k], &want[k], false) <= BAR);
    for (pair, single) in [(fixed, relaxed), (relaxed, fixed)] {
        let (part, ..) = case.tangents(&v, Response { pair, single });
        let error = error(&part[k], &want[k], false);
        assert!(
            error > 1e4 * BAR,
            "{pair:?}, {single:?} is off by {error:e}"
        );
    }
}
