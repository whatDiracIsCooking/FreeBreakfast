//! `fb_mcscf::nevpt2::cubic::rotation::rotation_terms` (tier 4): eq. rot3
//! (`docs/nevpt2_cubic.md`, "The correlation energy's third derivative")
//! against the third derivative of the pairing it differentiates, check
//! (a) of the module.
//!
//! The point is seeded random (`TAKEN.seed`): `COUNTS`, h_MO symmetric
//! and each B_L symmetric over its orbital pair with elements of order
//! one, `DIM` determinants and one or two orthonormal CI vectors; N's
//! adjoint (h̄, Λ, y) symmetric and seeded; and over `K` coordinates
//! (`TAKEN.directions[0]`) the derivative integrals I^A symmetric, κ^A
//! antisymmetric of unit norm and a raw ċ^A whose Cᵀċ has a symmetric
//! part the generator's rule drops, and (`TAKEN.directions[1]`) each
//! coordinate's first-order adjoint (h̄^C, Λ^C, ẏ^C), symmetric. The
//! device takes t_A = I^A + O(I, κ^A).
//!
//! **The pairing** along s ∈ ℝ^K is
//!
//! ```text
//! f(s) = ⟨a + Σ_C s_C 𝔞^C, Σ_{j≤3} O^j(I + Σ_A s_A I^A, K(s)) / j!⟩
//!      + Σ_r ⟨y_r + Σ_C s_C ẏ_r^C, Σ_{j≤3} 𝒦(s)^j c_r / j!⟩
//! ```
//!
//! K(s) = Σ s_A κ^A and 𝒦(s) = Σ s_A 𝒦^A the roots' generator, the
//! forward one-index transforms and the exponential's series on the host:
//! a polynomial of degree five, whose ∂_A ∂_B ∂_C at 0 is R_ABC exactly.
//! **The difference** is the mixed third over s = α e_A + β e_B + γ e_C,
//! the eight corners (±h)³ at h and at 2h, Richardson's (4 D(h) −
//! D(2h)) / 3: the only odd monomials in each of α, β and γ the degree
//! leaves are αβγ and its h² partners, so it is exact and only its
//! rounding is left, ~1e-14 of f at h = 1/4, seven decades under the bar,
//! 1e-7 of R's largest element (`docs/nevpt2_hessian.md`, "The bars",
//! first row). The guard is f(0), within 1e-10.
//!
//! The symmetry under permutations of (A, B, C) is the device's by its
//! sum and the difference's by its stencil; the difference's is printed
//! and not gated.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::collections::BTreeMap;

use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part};
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::cubic::rotation::{rotation_scratch, rotation_terms};
use fb_mcscf::nevpt2::integrals::Counts;

use crate::common::fd;

const TEST: &str = "nevpt2_cubic_rotation_device";
/// The step, the point's seed, and the coordinates' and first-order
/// adjoints' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.25,
    seed: 5213,
    directions: [52_131, 52_132],
};
/// R against the difference, of R's largest element.
const DIFFERENCE: f64 = 1e-7;
/// f(0) against the stored one, absolute.
const GUARD: f64 = 1e-10;
/// The orbital spaces and the aux functions.
const COUNTS: Counts = Counts {
    aux: 5,
    core: 1,
    act: 2,
    virt: 3,
};
/// The coordinates and the determinants.
const K: usize = 3;
const DIM: usize = 7;
/// The cases: the roots.
const CASES: [(&str, usize); 2] = [("one_root", 1), ("two_roots", 2)];

fn functional() -> Functional {
    Functional {
        counts: COUNTS,
        frozen: 0,
        electrons: 2,
        tile_bytes: TILE_BYTES,
    }
}

/// `len` seeded values of order one, `seed`'s stream.
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let scale = (len as f64).sqrt();
    fd::direction(seed, len)
        .into_iter()
        .map(|x| x * scale)
        .collect()
}

/// `x` symmetrized over its leading pair of `m` orbitals, `rest` elements
/// a pair.
fn symmetric(x: &[f64], m: usize, rest: usize) -> Vec<f64> {
    (0..x.len())
        .map(|k| {
            let (p, r, l) = (k / (m * rest), (k / rest) % m, k % rest);
            0.5 * (x[k] + x[(r * m + p) * rest + l])
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `a + t b`.
fn axpy(a: &[f64], t: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + t * y).collect()
}

/// The seeded model: the point, N's adjoint, and a coordinate's I^A, κ^A,
/// ċ^A and first-order adjoint, stacked.
struct Model {
    roots: usize,
    h: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    y: Vec<f64>,
    i_h: Vec<f64>,
    i_b: Vec<f64>,
    kappa: Vec<f64>,
    c_dot: Vec<f64>,
    first_h: Vec<f64>,
    first_l: Vec<f64>,
    first_y: Vec<f64>,
}

impl Model {
    fn new(roots: usize) -> Model {
        let (m, q) = (functional().n_mo(), COUNTS.aux);
        let (m2, bq) = (m * m, q * m * m);
        let s = TAKEN.seed * 100;
        let mut c: Vec<f64> = Vec::new();
        for r in 0..roots {
            let mut x = fd::direction(s + 10 + r as u64, DIM);
            for t in 0..r {
                let d = dot(&x, &c[t * DIM..(t + 1) * DIM]);
                x = axpy(&x, -d, &c[t * DIM..(t + 1) * DIM]);
            }
            let norm = dot(&x, &x).sqrt();
            c.extend(x.iter().map(|a| a / norm));
        }
        let per = |seed: u64, len: usize, f: &dyn Fn(Vec<f64>) -> Vec<f64>| -> Vec<f64> {
            (0..K)
                .flat_map(|a| f(seeded(seed * 100 + a as u64, len)))
                .collect()
        };
        let sym_h = |x: Vec<f64>| symmetric(&x, m, 1);
        let sym_b = |x: Vec<f64>| symmetric(&x, m, q);
        let anti = |x: Vec<f64>| {
            let k: Vec<f64> = (0..m2)
                .map(|e| 0.5 * (x[e] - x[(e % m) * m + e / m]))
                .collect();
            let norm = dot(&k, &k).sqrt();
            k.into_iter().map(|v| v / norm).collect()
        };
        let same = |x: Vec<f64>| x;
        let [d0, d1] = TAKEN.directions;
        Model {
            roots,
            h: sym_h(seeded(s, m2)),
            b: sym_b(seeded(s + 1, bq)).iter().map(|x| 0.5 * x).collect(),
            c,
            h_bar: sym_h(seeded(s + 2, m2)),
            lambda: sym_b(seeded(s + 3, bq)),
            y: seeded(s + 4, roots * DIM),
            i_h: per(d0, m2, &sym_h),
            i_b: per(d0 + 1, bq, &sym_b),
            kappa: per(d0 + 2, m2, &anti),
            c_dot: per(d0 + 3, roots * DIM, &same),
            first_h: per(d1, m2, &sym_h),
            first_l: per(d1 + 1, bq, &sym_b),
            first_y: per(d1 + 2, roots * DIM, &same),
        }
    }

    /// O(M, κ) = κᵀ M + M κ on (M_h, M_B), κ column-major.
    fn o(&self, (mh, mb): (&[f64], &[f64]), kappa: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (m, q) = (functional().n_mo(), COUNTS.aux);
        let k = |s: usize, p: usize| kappa[s + m * p];
        let mut h = vec![0.0; m * m];
        for j in 0..m {
            for i in 0..m {
                h[i + m * j] = (0..m)
                    .map(|s| k(s, i) * mh[s + m * j] + mh[i + m * s] * k(s, j))
                    .sum();
            }
        }
        let at = |l: usize, p: usize, r: usize| l + q * (r + m * p);
        let mut b = vec![0.0; q * m * m];
        for p in 0..m {
            for r in 0..m {
                for l in 0..q {
                    b[at(l, p, r)] = (0..m)
                        .map(|s| k(s, p) * mb[at(l, s, r)] + mb[at(l, p, s)] * k(s, r))
                        .sum();
                }
            }
        }
        (h, b)
    }

    /// The tangents' (ḣ, Ḃ): t_A = I^A + O(I, κ^A).
    fn tangents(&self) -> (Vec<f64>, Vec<f64>) {
        let (m2, bq) = (self.h.len(), self.b.len());
        let (mut th, mut tb) = (Vec::new(), Vec::new());
        for a in 0..K {
            let (oh, ob) = self.o((&self.h, &self.b), &self.kappa[a * m2..(a + 1) * m2]);
            th.extend(axpy(&oh, 1.0, &self.i_h[a * m2..(a + 1) * m2]));
            tb.extend(axpy(&ob, 1.0, &self.i_b[a * bq..(a + 1) * bq]));
        }
        (th, tb)
    }

    /// 𝒦(s) v, the roots' generator from each raw ċ^A by the rule
    /// ξ_r = ċ_r − C (Cᵀ ċ_r), Θ = ½ (Cᵀċ − ċᵀC).
    fn generator(&self, s: &[f64], v: &[f64]) -> Vec<f64> {
        let (r, n) = (self.roots, DIM);
        let col = |x: &[f64], i: usize| x[i * n..(i + 1) * n].to_vec();
        let mut out = vec![0.0; n];
        for (a, &sa) in s.iter().enumerate() {
            if sa == 0.0 {
                continue;
            }
            // D_tu = c_t·ċ_u at t r + u.
            let d: Vec<f64> = (0..r * r)
                .map(|e| dot(&col(&self.c, e / r), &col(&self.c_dot, a * r + e % r)))
                .collect();
            let xi: Vec<Vec<f64>> = (0..r)
                .map(|u| {
                    let mut x = col(&self.c_dot, a * r + u);
                    for t in 0..r {
                        x = axpy(&x, -d[t * r + u], &col(&self.c, t));
                    }
                    x
                })
                .collect();
            let cv: Vec<f64> = (0..r).map(|t| dot(&col(&self.c, t), v)).collect();
            for u in 0..r {
                out = axpy(&out, sa * cv[u], &xi[u]);
                out = axpy(&out, -sa * dot(&xi[u], v), &col(&self.c, u));
                for t in 0..r {
                    let theta = 0.5 * (d[t * r + u] - d[u * r + t]);
                    out = axpy(&out, sa * theta * cv[u], &col(&self.c, t));
                }
            }
        }
        out
    }

    /// The pairing f(s) (the module's).
    fn pairing(&self, s: &[f64]) -> f64 {
        let (m2, bq) = (self.h.len(), self.b.len());
        let sum = |base: &[f64], stack: &[f64], len: usize| -> Vec<f64> {
            (0..K).fold(base.to_vec(), |acc, a| {
                axpy(&acc, s[a], &stack[a * len..(a + 1) * len])
            })
        };
        let kappa = sum(&vec![0.0; m2], &self.kappa, m2);
        let mut term = (sum(&self.h, &self.i_h, m2), sum(&self.b, &self.i_b, bq));
        let (mut th, mut tb) = term.clone();
        for j in 1..=3 {
            term = self.o((&term.0, &term.1), &kappa);
            let w = 1.0 / [1.0, 1.0, 2.0, 6.0][j];
            th = axpy(&th, w, &term.0);
            tb = axpy(&tb, w, &term.1);
        }
        let ah = sum(&self.h_bar, &self.first_h, m2);
        let al = sum(&self.lambda, &self.first_l, bq);
        let mut f = dot(&ah, &th) + dot(&al, &tb);
        let rd = self.roots * DIM;
        let y = sum(&self.y, &self.first_y, rd);
        for r in 0..self.roots {
            let mut v = self.c[r * DIM..(r + 1) * DIM].to_vec();
            let mut cr = v.clone();
            for j in 1..=3 {
                v = self.generator(s, &v);
                cr = axpy(&cr, 1.0 / [1.0, 1.0, 2.0, 6.0][j], &v);
            }
            f += dot(&y[r * DIM..(r + 1) * DIM], &cr);
        }
        f
    }
}

fn ledger() -> Ledger {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// `values` on GPU 0, synced; one element at least.
fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// `rotation_terms` over the model on GPU 0.
fn device(model: &Model) -> Vec<f64> {
    let heap = ledger();
    let budget = heap.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let f = functional();
    let (th, tb) = model.tangents();
    let fields = [
        &model.h,
        &model.b,
        &model.c,
        &model.h_bar,
        &model.lambda,
        &model.y,
        &model.first_h,
        &model.first_l,
        &model.first_y,
        &th,
        &tb,
        &model.c_dot,
        &model.kappa,
    ];
    let bufs: Vec<DeviceBuf<f64>> = fields.iter().map(|x| upload(&budget, stream, x)).collect();
    let p = |i: usize| part(&bufs[i], 0, fields[i].len());
    let (need, pinned) = rotation_scratch(&f, K, model.roots);
    let mut scratch = budget.device::<f64>(0, need);
    let mut host = Some(budget.pinned::<f64>(0, pinned));
    rotation_terms(
        &gpu,
        &f,
        model.roots,
        (p(0), p(1), p(2)),
        (p(3), p(4), p(5)),
        (p(6), p(7), p(8)),
        (p(9), p(10), p(11), p(12)),
        (&mut host, &mut scratch),
    )
    .unwrap()
}

fn check(case: &str, roots: usize) {
    let model = Model::new(roots);
    let reference = fd::read(TEST, &TAKEN, case);
    let moved = fd::guard(TEST, &reference, &[model.pairing(&[0.0; K])], GUARD);
    println!("{case}: f(0) moved by {moved:.1e} since the reference");
    let want = &reference.difference[0];
    let got = device(&model);
    assert_eq!(got.len(), want.len(), "{case}: k³ elements");
    let scale = want.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
    let off = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |a, (x, y)| a.max((x - y).abs()));
    let asymmetry = (0..K * K * K).fold(0.0_f64, |s, e| {
        let (a, b, c) = (e / (K * K), (e / K) % K, e % K);
        s.max((want[e] - want[(b * K + a) * K + c]).abs())
            .max((want[e] - want[(a * K + c) * K + b]).abs())
    });
    println!(
        "{case}: R off the difference by {off:.2e} of its largest {scale:.3e} ({:.1e}); the \
         difference's asymmetry {asymmetry:.1e} (not gated)",
        off / scale
    );
    assert!(
        off <= DIFFERENCE * scale,
        "{case}: R is {off:e} off the difference, past {:e}",
        DIFFERENCE * scale
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rotation_terms_at_one_root_are_the_pairings_third_derivative() {
    check(CASES[0].0, CASES[0].1);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rotation_terms_over_two_roots_are_the_pairings_third_derivative() {
    check(CASES[1].0, CASES[1].1);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let h = TAKEN.h;
    let mut cases = BTreeMap::new();
    for (case, roots) in CASES {
        let model = Model::new(roots);
        let mixed = |a: usize, b: usize, c: usize, step: f64| -> f64 {
            let mut total = 0.0;
            for corner in 0..8 {
                let sign = |bit: usize| match corner >> bit & 1 {
                    0 => 1.0,
                    _ => -1.0,
                };
                let mut s = [0.0; K];
                s[a] += sign(0) * step;
                s[b] += sign(1) * step;
                s[c] += sign(2) * step;
                total += sign(0) * sign(1) * sign(2) * model.pairing(&s);
            }
            total / (8.0 * step * step * step)
        };
        let difference = (0..K * K * K)
            .map(|e| {
                let (a, b, c) = (e / (K * K), (e / K) % K, e % K);
                (4.0 * mixed(a, b, c, h) - mixed(a, b, c, 2.0 * h)) / 3.0
            })
            .collect();
        cases.insert(
            case.to_owned(),
            fd::Case {
                value: vec![model.pairing(&[0.0; K])],
                difference: vec![difference],
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
