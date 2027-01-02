//! `fb_mrpt::nevpt2::hessian::rotation_x` and `rotation_terms` (tier 4):
//! a stack of X(t) filled a batch of directions at a time against the form
//! that took it from the whole Ḃ stack, which this keeps on the host as
//! the reference (`docs/nevpt2_hessian.md`, "The rotation cross terms and
//! the κ_oo rows").
//!
//! The point, the adjoint and `K` directions are seeded random (`SEED`),
//! one set for every batch width: h, each B_Q, h̄, each Λ_Q, ḣ and each
//! Ḃ_Q symmetric with elements of order one, κ_nr and κ_oo antisymmetric,
//! κ = κ_nr + κ_oo of unit norm. **The bar** is 1e-12 of the largest
//! ‖X(t)‖: each side sums the same products in another order, at most
//! n_aux n_mo of them an element, whose rounding is ~1e-15 of it, and the
//! Gram matrices pair them with a κ of norm one.

#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_core::testing::{Seeded, max_abs_diff};
use fb_core_gpu::budget::DeviceBuf;
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part, part_mut};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::functional::Functional;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::hessian::{rotation_scratch, rotation_terms, rotation_x};

const SEED: u64 = 5053;
/// X and the rotation terms against the host's, of the largest ‖X(t)‖.
const BAR: f64 = 1e-12;
const COUNTS: Counts = Counts {
    aux: 11,
    core: 2,
    act: 3,
    virt: 4,
};
/// The directions, and the widths they are taken at: one batch, three with
/// a short last, and one direction a batch.
const K: usize = 7;
const WIDTHS: [usize; 3] = [K, 3, 1];

/// The seeded inputs, a matrix column-major and a slab at
/// `Q + n_aux (r + n_mo p)`.
struct Model {
    h: Vec<f64>,
    b: Vec<f64>,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    h_dot: Vec<f64>,
    b_dot: Vec<f64>,
    kappa: Vec<f64>,
    kappa_nr: Vec<f64>,
}

fn functional() -> Functional {
    Functional {
        counts: COUNTS,
        frozen: 0,
        electrons: 4,
        tile_bytes: TILE_BYTES,
    }
}

/// `n` stacks of `q` seeded `m × m` matrices, each `sign`-symmetric.
fn paired(s: &mut Seeded, n: usize, m: usize, q: usize, sign: f64) -> Vec<f64> {
    let mut out = Vec::new();
    for _ in 0..n {
        let x = s.uniform(q * m * m);
        out.extend((0..q * m * m).map(|e| {
            let (l, r, p) = (e % q, (e / q) % m, e / (q * m));
            0.5 * (x[e] + sign * x[l + q * (p + m * r)])
        }));
    }
    out
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

impl Model {
    fn new() -> Self {
        let (m, q) = (functional().n_mo(), COUNTS.aux);
        let s = &mut Seeded::splitmix64(SEED);
        let (mut kappa, mut kappa_nr) = (Vec::new(), Vec::new());
        for _ in 0..K {
            let (nr, oo) = (paired(s, 1, m, 1, -1.0), paired(s, 1, m, 1, -1.0));
            let total: Vec<f64> = nr.iter().zip(&oo).map(|(a, b)| a + b).collect();
            let scale = 1.0 / norm(&total);
            kappa.extend(total.iter().map(|x| scale * x));
            kappa_nr.extend(nr.iter().map(|x| scale * x));
        }
        Self {
            h: paired(s, 1, m, 1, 1.0),
            b: paired(s, 1, m, q, 1.0),
            h_bar: paired(s, 1, m, 1, 1.0),
            lambda: paired(s, 1, m, q, 1.0),
            h_dot: paired(s, K, m, 1, 1.0),
            b_dot: paired(s, K, m, q, 1.0),
            kappa,
            kappa_nr,
        }
    }

    /// X(M) = 2 (M_h h̄ + Σ_Q M_Q Λ_Q), `m_b`'s (p, r) element of M_Q at
    /// `Q + n_aux (r + n_mo p)`.
    fn x(&self, m_h: &[f64], m_b: &[f64]) -> Vec<f64> {
        let (m, q) = (functional().n_mo(), COUNTS.aux);
        let qm = q * m;
        (0..m * m)
            .map(|e| {
                let (p, s) = (e % m, e / m);
                let one: f64 = (0..m).map(|r| m_h[p + m * r] * self.h_bar[r + m * s]).sum();
                let (a, b) = (&m_b[p * qm..][..qm], &self.lambda[s * qm..][..qm]);
                2.0 * (one + a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>())
            })
            .collect()
    }

    /// The form the stack replaced: every X(t_i) from the whole stacks,
    /// then τκ of X(I^i) = X(t_i) − Y_i, κκ and the κ_oo rows, each at
    /// `i + K j`.
    fn whole(&self) -> (Vec<f64>, [Vec<f64>; 3]) {
        let (m, q) = (functional().n_mo(), COUNTS.aux);
        let (m2, bq) = (m * m, q * m * m);
        let mul = |a: &[f64], b: &[f64]| -> Vec<f64> {
            (0..m2)
                .map(|e| (0..m).map(|r| a[e % m + m * r] * b[r + m * (e / m)]).sum())
                .collect()
        };
        let x_n = self.x(&self.h, &self.b);
        let (mut x_t, mut x_i, mut y, mut v, mut oo) = (vec![], vec![], vec![], vec![], vec![]);
        for i in 0..K {
            let (kappa, nr) = (&self.kappa[i * m2..][..m2], &self.kappa_nr[i * m2..][..m2]);
            let xt = self.x(&self.h_dot[i * m2..][..m2], &self.b_dot[i * bq..][..bq]);
            // Y = κᵀ X_N + X(h κ, B κ).
            let b_kappa: Vec<f64> = (0..bq)
                .map(|e| {
                    let (l, r, p) = (e % q, (e / q) % m, e / (q * m));
                    (0..m)
                        .map(|s| self.b[l + q * (s + m * p)] * kappa[s + m * r])
                        .sum()
                })
                .collect();
            let turned: Vec<f64> = (0..m2).map(|e| kappa[e / m + m * (e % m)]).collect();
            let yi: Vec<f64> = (mul(&turned, &x_n).iter())
                .zip(self.x(&mul(&self.h, kappa), &b_kappa))
                .map(|(a, b)| a + b)
                .collect();
            x_i.extend(xt.iter().zip(&yi).map(|(a, b)| a - b));
            v.extend((mul(&x_n, nr).iter().zip(mul(nr, &x_n))).map(|(a, b)| a - b));
            oo.extend(kappa.iter().zip(nr).map(|(a, b)| a - b));
            x_t.extend(xt);
            y.extend(yi);
        }
        let sym = |a: &[f64], b: &[f64], scale: f64| -> Vec<f64> {
            let pair = |i: usize, j: usize| -> f64 {
                let (a, b) = (&a[i * m2..][..m2], &b[j * m2..][..m2]);
                a.iter().zip(b).map(|(a, b)| a * b).sum()
            };
            (0..K * K)
                .map(|e| scale * (pair(e % K, e / K) + pair(e / K, e % K)))
                .collect()
        };
        let terms = [
            sym(&self.kappa, &x_i, 1.0),
            sym(&self.kappa, &y, 0.5),
            sym(&oo, &v, 0.5),
        ];
        (x_t, terms)
    }
}

/// The whole of `x`.
fn all(x: &DeviceBuf<f64>) -> Part<'_, f64> {
    part(x, 0, x.len())
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rotation_terms_over_a_batched_x_are_the_whole_stacks() {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let model = Model::new();
    let (x_want, want) = model.whole();
    let f = functional();
    let (m2, bq) = (model.h.len(), model.b.len());
    let largest = x_want.chunks_exact(m2).map(norm).fold(0.0, f64::max);

    let heap = fb_core_gpu::testing::ledger(&[0]).unwrap();
    let budget = heap.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let up = |x: &[f64]| upload(&budget, 0, stream, x).unwrap();
    let point = (up(&model.h), up(&model.b));
    let adjoint = (up(&model.h_bar), up(&model.lambda));
    let (h_dot, b_dot) = (up(&model.h_dot), up(&model.b_dot));
    let (kappa, kappa_nr) = (up(&model.kappa), up(&model.kappa_nr));
    let (need, pinned) = rotation_scratch(&f, K);
    let mut scratch = budget.device::<f64>(0, need);
    let mut host = Some(budget.pinned::<f64>(0, pinned));

    for width in WIDTHS {
        // NaN where a batch leaves a direction out.
        let mut x = up(&vec![f64::NAN; K * m2]);
        for first in (0..K).step_by(width) {
            let b = width.min(K - first);
            rotation_x(
                &gpu,
                &f,
                all(&adjoint.0),
                all(&adjoint.1),
                part(&h_dot, first * m2, b * m2),
                part(&b_dot, first * bq, b * bq),
                &mut part_mut(&mut x, first * m2, b * m2),
            )
            .unwrap();
        }
        let got = rotation_terms(
            &gpu,
            &f,
            (all(&point.0), all(&point.1)),
            (all(&adjoint.0), all(&adjoint.1)),
            (all(&x), all(&kappa), all(&kappa_nr)),
            &mut host,
            &mut scratch,
        )
        .unwrap();
        let x = download(&budget, 0, stream, &x).unwrap();
        for (what, got, want) in [
            ("X(t)", &x, &x_want),
            ("τκ", &got.tau, &want[0]),
            ("κκ", &got.kappa, &want[1]),
            ("the κ_oo rows", &got.kappa_oo, &want[2]),
        ] {
            assert!(got.iter().all(|v| v.is_finite()), "{what} at {width}");
            let off = max_abs_diff(got, want);
            println!(
                "{what}, {width} a batch: off by {:.1e} of ‖X(t)‖",
                off / largest
            );
            assert!(
                off <= BAR * largest,
                "{what}, {width} directions a batch: {off:e} off the whole stack's, past {:e}",
                BAR * largest
            );
        }
    }
}
