//! The kept span's turn at second order and the span bar's second
//! derivative at fixed R on GPU 0 (tier 4), check (a): `span_turn_second`
//! against the second difference of the solver's own eigendecomposition
//! along a seeded line of a seeded metric, and `span_bar_second` against
//! the first difference of the first order as it ships along that line.
//!
//! The case is the library's unit test, not one of `tests/device/`: the
//! forms are the module's own, not the crate's API.
//!
//! - **The point**: S = V diag(σ) Vᵀ at d = 12 under a seeded orthogonal
//!   V, its spectrum cut with `ND` = 4 dropped in [1e-4, 1e-3] of its
//!   largest, three of them equal (a structural null space's shape), and
//!   m = 8 kept in [1e-2, 1], two of them 1e-12 relative apart; Ṡ and S̈
//!   seeded symmetric of unit norm, along S(s) = S + s Ṡ + ½ s² S̈.
//! - **The check**: the second derivative of the projector onto U(s)'s
//!   span, formed on the host from U, Ẋ and Ẍ, at three gauges of U (V_k,
//!   V_k σ_k^{-1/2} and V_k times a seeded orthogonal), and of the
//!   projectors onto V(s)'s kept and dropped columns from V̈'s blocks,
//!   against the five-point second difference of the kept projector of
//!   `GpuResources::syevd` at S(±h), S(±2h); σ̈, each degenerate cluster by
//!   its trace and its side's first-order pairs added, against the same
//!   difference of the solver's eigenvalues. Each is within 1e-7 relative
//!   to the difference's largest element plus ε / Γ_min of it, Γ_min the
//!   cut's gap (`docs/nevpt2_cubic.md`, "The bars": a second tangent
//!   against the five-point difference).
//! - **The steps**: the difference's truncation goes as (h ‖Ṡ‖ / gap)⁴ and
//!   its rounding as ε / (gap h²) of the eigenvectors and ε / h² of the
//!   eigenvalues, so each quantity takes the step that balances the two
//!   at its own gap: the projectors `H_SPAN` at Γ_min ≈ 9e-3, σ̈ `H_SIGMA`,
//!   smaller, at the dropped side's 9e-4.
//! - **The span bar**: `span_turn` then `span_bar_dot` at the solver's V
//!   and σ of S(s) along Ṡ(s) = Ṡ + s S̈, a seeded Ū and U held (R
//!   fixed), at U seeded (R V_n ≠ 0) and at the three gauges above (R V_n
//!   = 0, as the reverse's R is); `span_bar_second` against its five-point
//!   first difference, and against itself at V turned within each
//!   degenerate cluster, each within the bar above. Ÿ depends on the
//!   blocks alone, so its difference's truncation goes as (h ‖Ṡ‖ / Γ_min)⁴
//!   and its rounding as ε / (Γ_min h): `H_BAR` balances the two.
//!
//! **Backend independence.** The inputs are built on the host from fixed
//! seeds; the solver's eigendecomposition and the gemms are the card's,
//! within the bar on any card.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_core_gpu::budget::{Backing, Budget, Caps, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part, syevd_lwork};

use super::{span_bar_second, span_turn_second};
use crate::nevpt2::pc_hvp::{put, span_bar_dot, span_turn, with_read};
use crate::nevpt2::sc::Class;

/// The metric's order.
const D: usize = 12;
/// The modes the cut drops.
const ND: usize = 4;
/// The modes it keeps.
const M: usize = D - ND;
/// The seed of V, Ṡ, S̈ and the gauges.
const SEED: u64 = 5356;
/// The step of the projectors' difference.
const H_SPAN: f64 = 1e-4;
/// The step of the eigenvalues' difference.
const H_SIGMA: f64 = 2e-5;
/// The step of the span bar's first difference.
const H_BAR: f64 = 3e-5;
/// The bar's relative part.
const BAR: f64 = 1e-7;

/// `n` draws from `seed`, uniform in [-1, 1) (splitmix64).
fn draws(seed: u64, n: usize) -> Vec<f64> {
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

/// `a b`, a `r × k` and b `k × c`, column-major.
fn mul(a: &[f64], b: &[f64], (r, k, c): (usize, usize, usize)) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for j in 0..c {
        for p in 0..k {
            let x = b[p + k * j];
            for i in 0..r {
                out[i + r * j] += a[i + r * p] * x;
            }
        }
    }
    out
}

/// `aᵀ`, a `r × c`.
fn tr(a: &[f64], (r, c): (usize, usize)) -> Vec<f64> {
    let mut out = vec![0.0; r * c];
    for j in 0..c {
        for i in 0..r {
            out[j + c * i] = a[i + r * j];
        }
    }
    out
}

/// `Σ_k c_k x_k`, each `x_k` of one length.
fn sum(terms: &[(f64, &[f64])]) -> Vec<f64> {
    let mut out = vec![0.0; terms[0].1.len()];
    for (c, x) in terms {
        for (o, v) in out.iter_mut().zip(*x) {
            *o += c * v;
        }
    }
    out
}

/// An `n × n` orthogonal matrix from `seed`, Gram–Schmidt twice over
/// seeded columns.
fn orthogonal(seed: u64, n: usize) -> Vec<f64> {
    let mut q = draws(seed, n * n);
    for j in 0..n {
        for _ in 0..2 {
            for p in 0..j {
                let dot: f64 = (0..n).map(|i| q[i + n * p] * q[i + n * j]).sum();
                for i in 0..n {
                    q[i + n * j] -= dot * q[i + n * p];
                }
            }
        }
        let norm = (0..n).map(|i| q[i + n * j].powi(2)).sum::<f64>().sqrt();
        for i in 0..n {
            q[i + n * j] /= norm;
        }
    }
    q
}

/// A symmetric `n × n` matrix of unit Frobenius norm from `seed`.
fn symmetric(seed: u64, n: usize) -> Vec<f64> {
    let a = draws(seed, n * n);
    let s = sum(&[(0.5, &a), (0.5, &tr(&a, (n, n)))]);
    let norm = s.iter().map(|x| x * x).sum::<f64>().sqrt();
    s.into_iter().map(|x| x / norm).collect()
}

/// `a⁻¹`, `n × n`, by Gauss–Jordan with partial pivoting.
fn inverse(a: &[f64], n: usize) -> Vec<f64> {
    let mut a = a.to_vec();
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i + n * i] = 1.0;
    }
    for c in 0..n {
        let p = (c..n)
            .max_by(|&x, &y| a[x + n * c].abs().total_cmp(&a[y + n * c].abs()))
            .unwrap();
        for j in 0..n {
            a.swap(c + n * j, p + n * j);
            inv.swap(c + n * j, p + n * j);
        }
        let pivot = a[c + n * c];
        for j in 0..n {
            a[c + n * j] /= pivot;
            inv[c + n * j] /= pivot;
        }
        for r in (0..n).filter(|&r| r != c) {
            let f = a[r + n * c];
            for j in 0..n {
                a[r + n * j] -= f * a[c + n * j];
                inv[r + n * j] -= f * inv[c + n * j];
            }
        }
    }
    inv
}

/// The five-point second difference of `f` at step `h`.
fn second(f: &[Vec<f64>; 5], h: f64) -> Vec<f64> {
    let hh = h * h;
    (0..f[0].len())
        .map(|i| {
            (-f[0][i] + 16.0 * f[1][i] - 30.0 * f[2][i] + 16.0 * f[3][i] - f[4][i]) / (12.0 * hh)
        })
        .collect()
}

/// The five-point first difference of `f` at step `h`.
fn first(f: &[Vec<f64>; 5], h: f64) -> Vec<f64> {
    (0..f[0].len())
        .map(|i| (f[0][i] - 8.0 * f[1][i] + 8.0 * f[3][i] - f[4][i]) / (12.0 * h))
        .collect()
}

/// The largest of `|a − b|` and of `|b|`.
fn gap_of(a: &[f64], b: &[f64]) -> (f64, f64) {
    a.iter().zip(b).fold((0.0_f64, 0.0_f64), |(e, s), (x, y)| {
        (e.max((x - y).abs()), s.max(y.abs()))
    })
}

/// The degenerate clusters of the point's spectrum, the dropped first.
const CLUSTERS: [&[usize]; 9] = [
    &[0, 1, 2],
    &[3],
    &[4],
    &[5],
    &[6],
    &[7, 8],
    &[9],
    &[10],
    &[11],
];

/// The point (the module's "The point"): S, Ṡ and S̈.
fn point() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // The spectrum, ascending, the dropped first.
    let jitter = draws(SEED, D);
    let kept_at = [0.01, 0.03, 0.08, 0.2, 0.2, 0.45, 0.7, 1.0];
    let mut sigma0 = vec![1e-4, 1e-4, 1e-4, 1e-3];
    for (k, &x) in kept_at.iter().enumerate() {
        let moved = if k == 0 || k == 4 || k == M - 1 {
            1.0
        } else {
            1.0 + 0.05 * jitter[k]
        };
        sigma0.push(x * moved);
    }
    sigma0[ND + 4] = sigma0[ND + 3] * (1.0 + 1e-12);
    let w = orthogonal(SEED + 1, D);
    let diag: Vec<f64> = (0..D * D)
        .map(|i| {
            if i % (D + 1) == 0 {
                sigma0[i / (D + 1)]
            } else {
                0.0
            }
        })
        .collect();
    let s0 = mul(&mul(&w, &diag, (D, D, D)), &tr(&w, (D, D)), (D, D, D));
    let s0 = sum(&[(0.5, &s0), (0.5, &tr(&s0, (D, D)))]);
    (s0, symmetric(SEED + 2, D), symmetric(SEED + 3, D))
}

/// `values` on GPU 0, at least `len` long.
fn on_card(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    host: &mut Option<
        impl fb_core_gpu::device::HostSliceMut<f64> + std::ops::DerefMut<Target = [f64]>,
    >,
    values: &[f64],
    len: usize,
) -> fb_core_gpu::budget::DeviceBuf<f64> {
    let mut buf = budget.device::<f64>(0, len.max(values.len()).max(1));
    put(gpu, host, &mut buf, values).unwrap();
    buf
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the one case: its point, its three gauges and its differences"
)]
fn the_second_order_turn_is_the_eigendecompositions_second_difference() {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream: &Stream = gpu.stream();
    let class = Class::Sr;
    let mut host = Some(budget.pinned::<f64>(0, D * D));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));

    let (s0, s_dot, s_ddot) = point();
    let clusters = CLUSTERS.map(<[usize]>::to_vec);
    let at = |s: f64| sum(&[(1.0, &s0), (s, &s_dot), (0.5 * s * s, &s_ddot)]);

    // The solver's eigendecomposition of S(s): σ and V on the host, V on
    // the card.
    let lw = syevd_lwork([D], |k| gpu.syevd_lwork(k)).unwrap();
    let mut work = budget.device::<f64>(0, lw);
    let mut w_dev = budget.device::<f64>(0, D);
    let mut info = budget.device::<i32>(0, 1);
    let mut eig = |s: f64| {
        let host = &mut host;
        let mut a = on_card(&budget, &gpu, host, &at(s), D * D);
        gpu.syevd(D, &mut a, &mut w_dev, &mut work, &mut info)
            .unwrap();
        let end = host_info.take().unwrap();
        let end = stream.download(end, &info).unwrap().sync().unwrap();
        assert_eq!(end[0], 0, "the solver converges at s = {s:e}");
        host_info = Some(end);
        let sigma = with_read(&gpu, host, &w_dev, <[f64]>::to_vec).unwrap();
        let v = with_read(&gpu, host, &a, <[f64]>::to_vec).unwrap();
        (sigma, v, a)
    };
    let kept_projector = |v: &[f64]| {
        let v_k = &v[D * ND..];
        mul(v_k, &tr(v_k, (D, M)), (D, M, D))
    };
    let ladder =
        |h: f64, eig: &mut dyn FnMut(f64) -> (Vec<f64>, Vec<f64>)| -> [(Vec<f64>, Vec<f64>); 5] {
            [-2.0, -1.0, 0.0, 1.0, 2.0].map(|k| eig(k * h))
        };
    let (sigma, v, v_dev) = eig(0.0);
    let gamma_min = sigma[ND] - sigma[ND - 1];
    let bar = BAR + f64::EPSILON / (gamma_min / sigma[D - 1]);

    let span_ref = {
        let rungs = ladder(H_SPAN, &mut |s| {
            let (_, v, _) = eig(s);
            (Vec::new(), kept_projector(&v))
        });
        second(&rungs.map(|r| r.1), H_SPAN)
    };
    let sigma_ref = {
        let rungs = ladder(H_SIGMA, &mut |s| {
            let (sigma, _, _) = eig(s);
            (sigma, Vec::new())
        });
        let d2 = second(&rungs.map(|r| r.0), H_SIGMA);
        clusters
            .iter()
            .map(|c| c.iter().map(|&i| d2[i]).sum())
            .collect::<Vec<f64>>()
    };

    // E on the host, for σ̈'s first-order pairs within a side.
    let e_host = mul(&tr(&v, (D, D)), &mul(&s_dot, &v, (D, D, D)), (D, D, D));
    let v_n = &v[..D * ND];
    let v_k = &v[D * ND..];
    let s_dot_dev = on_card(&budget, &gpu, &mut host, &s_dot, D * D);
    let s_ddot_dev = on_card(&budget, &gpu, &mut host, &s_ddot, D * D);
    let tile = || budget.device::<f64>(0, D * D);
    let (mut t1, mut t2, mut e, mut theta, mut theta_u, mut u_dot) =
        (tile(), tile(), tile(), tile(), tile(), tile());
    let (mut x_ddot, mut q_ddot) = (budget.device::<f64>(0, ND * M), tile());

    let gauge = orthogonal(SEED + 4, M);
    let scaled: Vec<f64> = (0..M * M)
        .map(|i| {
            if i % (M + 1) == 0 {
                sigma[ND + i / (M + 1)].powf(-0.5)
            } else {
                0.0
            }
        })
        .collect();
    let identity: Vec<f64> = (0..M * M)
        .map(|i| if i % (M + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    for (name, c0) in [
        ("V_k", &identity),
        ("V_k σ_k^-1/2", &scaled),
        ("V_k Q", &gauge),
    ] {
        let u = mul(v_k, c0, (D, M, M));
        let u_dev = on_card(&budget, &gpu, &mut host, &u, D * M);
        let (sp, x_dot) = span_turn(
            &gpu,
            class,
            &mut host,
            (&s_dot_dev, part(&v_dev, 0, D * D), part(&u_dev, 0, D * M)),
            &sigma,
            (&mut t1, &mut t2),
            (&mut e, &mut theta, &mut theta_u, &mut u_dot),
        )
        .unwrap();
        let sigma_ddot = span_turn_second(
            &gpu,
            class,
            &mut host,
            &sp,
            (&s_ddot_dev, part(&v_dev, 0, D * D), part(&u_dev, 0, D * M)),
            (part(&e, 0, D * D), part(&theta, 0, ND * M)),
            (&mut t1, &mut t2),
            (&mut x_ddot, &mut q_ddot),
        )
        .unwrap();
        let x_ddot_host = with_read(&gpu, &mut host, &x_ddot, <[f64]>::to_vec).unwrap();
        let theta_host =
            with_read(&gpu, &mut host, &part(&theta, 0, ND * M), <[f64]>::to_vec).unwrap();
        let q_ddot_host = with_read(&gpu, &mut host, &q_ddot, <[f64]>::to_vec).unwrap();

        // U(s) = U + s A + ½ s² B: P̈ of U (UᵀU)⁻¹ Uᵀ by the product rule.
        let a = mul(v_n, &x_dot, (D, ND, M));
        let b = mul(v_n, &x_ddot_host, (D, ND, M));
        let (u_t, a_t, b_t) = (tr(&u, (D, M)), tr(&a, (D, M)), tr(&b, (D, M)));
        let g = mul(&u_t, &u, (M, D, M));
        let g_dot = sum(&[
            (1.0, &mul(&a_t, &u, (M, D, M))),
            (1.0, &mul(&u_t, &a, (M, D, M))),
        ]);
        let g_ddot = sum(&[
            (1.0, &mul(&b_t, &u, (M, D, M))),
            (2.0, &mul(&a_t, &a, (M, D, M))),
            (1.0, &mul(&u_t, &b, (M, D, M))),
        ]);
        let hinv = inverse(&g, M);
        let hm = |x: &[f64], y: &[f64]| mul(x, y, (M, M, M));
        let h_dot = sum(&[(-1.0, &hm(&hm(&hinv, &g_dot), &hinv))]);
        let h_ddot = sum(&[
            (-1.0, &hm(&hm(&hinv, &g_ddot), &hinv)),
            (2.0, &hm(&hm(&hm(&hm(&hinv, &g_dot), &hinv), &g_dot), &hinv)),
        ]);
        let three = |x: &[f64], y: &[f64], z: &[f64]| mul(&mul(x, y, (D, M, M)), z, (D, M, D));
        let p_ddot = sum(&[
            (1.0, &three(&b, &hinv, &u_t)),
            (1.0, &three(&u, &h_ddot, &u_t)),
            (1.0, &three(&u, &hinv, &b_t)),
            (2.0, &three(&a, &h_dot, &u_t)),
            (2.0, &three(&a, &hinv, &a_t)),
            (2.0, &three(&u, &h_dot, &a_t)),
        ]);
        let (err, scale) = gap_of(&p_ddot, &span_ref);
        println!("{name}: U(s)'s projector {err:e} of {scale:e}");
        assert!(
            err <= bar * scale,
            "{name}: U(s)'s projector's second derivative is {err:e} off the difference's, past {:e}",
            bar * scale
        );

        // V(s) = V (1 + s Q̇ + ½ s² Q̈): each side's projector.
        let mut q_dot = vec![0.0; D * D];
        for l in 0..M {
            for n in 0..ND {
                q_dot[n + D * (ND + l)] = theta_host[n + ND * l];
                q_dot[ND + l + D * n] = -theta_host[n + ND * l];
            }
        }
        for (side, cols, sign) in [("kept", ND..D, 1.0), ("dropped", 0..ND, -1.0)] {
            let mut pq = vec![0.0; D * D];
            for c in cols.clone() {
                for i in 0..D {
                    for j in 0..D {
                        let one = |x: usize| if x == c { 1.0 } else { 0.0 };
                        pq[i + D * j] += q_ddot_host[i + D * c] * one(j)
                            + 2.0 * q_dot[i + D * c] * q_dot[j + D * c]
                            + one(i) * q_ddot_host[j + D * c];
                    }
                }
            }
            let p = mul(&mul(&v, &pq, (D, D, D)), &tr(&v, (D, D)), (D, D, D));
            let want: Vec<f64> = span_ref.iter().map(|x| sign * x).collect();
            let (err, scale) = gap_of(&p, &want);
            println!("{name}: V̈'s {side} projector {err:e} of {scale:e}");
            assert!(
                err <= bar * scale,
                "{name}: V̈'s {side} projector is {err:e} off the difference's, past {:e}",
                bar * scale
            );
        }

        // σ̈ by cluster, its side's first-order pairs added.
        let side = |i: usize| i < ND;
        let traces: Vec<f64> = clusters
            .iter()
            .map(|c| {
                c.iter()
                    .map(|&i| {
                        let pairs: f64 = (0..D)
                            .filter(|&j| side(j) == side(i) && !c.contains(&j))
                            .map(|j| {
                                let e_ij = 0.5 * (e_host[i + D * j] + e_host[j + D * i]);
                                2.0 * e_ij * e_ij / (sigma[i] - sigma[j])
                            })
                            .sum();
                        sigma_ddot[i] + pairs
                    })
                    .sum()
            })
            .collect();
        let (err, scale) = gap_of(&traces, &sigma_ref);
        println!("{name}: σ̈ {err:e} of {scale:e}");
        assert!(
            err <= bar * scale,
            "{name}: σ̈'s cluster traces are {err:e} off the difference's, past {:e}",
            bar * scale
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the one case: its point, its four Ū and U, its differences and the clusters' turn"
)]
fn the_span_bars_second_derivative_is_its_first_orders_difference() {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream: &Stream = gpu.stream();
    let class = Class::Sr;
    let mut host = Some(budget.pinned::<f64>(0, D * D));
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let (s0, s_dot, s_ddot) = point();
    let at = |s: f64| sum(&[(1.0, &s0), (s, &s_dot), (0.5 * s * s, &s_ddot)]);
    let u_bar = draws(SEED + 5, D * M);
    let identity = |n: usize| -> Vec<f64> {
        (0..n * n)
            .map(|i| if i % (n + 1) == 0 { 1.0 } else { 0.0 })
            .collect()
    };

    let lw = syevd_lwork([D], |k| gpu.syevd_lwork(k)).unwrap();
    let mut work = budget.device::<f64>(0, lw);
    let mut w_dev = budget.device::<f64>(0, D);
    let mut info = budget.device::<i32>(0, 1);
    let tile = || budget.device::<f64>(0, D * D);
    let mut tiles = [tile(), tile(), tile(), tile(), tile(), tile()];
    let (mut t1, mut t2, mut e, mut theta, mut theta_u, mut u_dot) =
        (tile(), tile(), tile(), tile(), tile(), tile());
    let (mut x_ddot, mut q_ddot, mut out) = (budget.device::<f64>(0, ND * M), tile(), tile());
    let s_ddot_dev = on_card(&budget, &gpu, &mut host, &s_ddot, D * D);

    // At S(s), V turned by `mix` (d × d, within the clusters): σ, V, and
    // the first order Ẏ along Ṡ(s) = Ṡ + s S̈ at U and Ū held, or at s = 0
    // with `second` Ÿ.
    let mut bar_at = |s: f64, u: &[f64], mix: &[f64], second: bool| -> [Vec<f64>; 3] {
        let host = &mut host;
        let mut a = on_card(&budget, &gpu, host, &at(s), D * D);
        gpu.syevd(D, &mut a, &mut w_dev, &mut work, &mut info)
            .unwrap();
        let end = host_info.take().unwrap();
        let end = stream.download(end, &info).unwrap().sync().unwrap();
        assert_eq!(end[0], 0, "the solver converges at s = {s:e}");
        host_info = Some(end);
        let sigma = with_read(&gpu, host, &w_dev, <[f64]>::to_vec).unwrap();
        let v = mul(
            &with_read(&gpu, host, &a, <[f64]>::to_vec).unwrap(),
            mix,
            (D, D, D),
        );
        let v_dev = on_card(&budget, &gpu, host, &v, D * D);
        let line = sum(&[(1.0, &s_dot), (s, &s_ddot)]);
        let line_dev = on_card(&budget, &gpu, host, &line, D * D);
        let u_dev = on_card(&budget, &gpu, host, u, D * M);
        let vu = mul(&tr(&v, (D, D)), &u_bar, (D, D, M));
        let vu_dev = on_card(&budget, &gpu, host, &vu, D * M);
        let (v_p, u_p, vu_p) = (
            part(&v_dev, 0, D * D),
            part(&u_dev, 0, D * M),
            part(&vu_dev, 0, D * M),
        );
        let (sp, _) = span_turn(
            &gpu,
            class,
            host,
            (&line_dev, v_p, u_p),
            &sigma,
            (&mut t1, &mut t2),
            (&mut e, &mut theta, &mut theta_u, &mut u_dot),
        )
        .unwrap();
        let (e_p, theta_p) = (part(&e, 0, D * D), part(&theta, 0, ND * M));
        if second {
            span_turn_second(
                &gpu,
                class,
                host,
                &sp,
                (&s_ddot_dev, v_p, u_p),
                (e_p, theta_p),
                (&mut t1, &mut t2),
                (&mut x_ddot, &mut q_ddot),
            )
            .unwrap();
            span_bar_second(
                &gpu,
                class,
                host,
                &sp,
                (&s_ddot_dev, v_p, u_p, vu_p),
                (e_p, theta_p, part(&q_ddot, 0, D * D)),
                tiles.each_mut(),
                &mut out,
            )
            .unwrap();
        } else {
            span_bar_dot(
                &gpu,
                class,
                host,
                &sp,
                (v_p, u_p, vu_p),
                (e_p, theta_p),
                tiles.each_mut(),
                &mut out,
            )
            .unwrap();
        }
        [
            sigma,
            v,
            with_read(&gpu, host, &out, <[f64]>::to_vec).unwrap(),
        ]
    };

    let [sigma, v, _] = bar_at(0.0, &vec![0.0; D * M], &identity(D), false);
    let gamma_min = sigma[ND] - sigma[ND - 1];
    let bar = BAR + f64::EPSILON / (gamma_min / sigma[D - 1]);
    let v_k = &v[D * ND..];
    let scaled: Vec<f64> = (0..M * M)
        .map(|i| {
            if i % (M + 1) == 0 {
                sigma[ND + i / (M + 1)].powf(-0.5)
            } else {
                0.0
            }
        })
        .collect();
    // V's turn within the dropped triple and the kept pair.
    let mut mix = identity(D);
    let triple = orthogonal(SEED + 6, 3);
    let pair = orthogonal(SEED + 7, 2);
    for (at, q, n) in [(0, &triple, 3), (ND + 3, &pair, 2)] {
        for j in 0..n {
            for i in 0..n {
                mix[at + i + D * (at + j)] = q[i + n * j];
            }
        }
    }
    for (name, u) in [
        ("U seeded, R V_n ≠ 0", draws(SEED + 8, D * M)),
        ("U = V_k", v_k.to_vec()),
        ("U = V_k σ_k^-1/2", mul(v_k, &scaled, (D, M, M))),
        ("U = V_k Q", mul(v_k, &orthogonal(SEED + 4, M), (D, M, M))),
    ] {
        let rungs = |h: f64, bar_at: &mut dyn FnMut(f64) -> Vec<f64>| {
            first(&[-2.0, -1.0, 0.0, 1.0, 2.0].map(|k| bar_at(k * h)), h)
        };
        let mut forward = |s: f64| bar_at(s, &u, &identity(D), false)[2].clone();
        let want = rungs(H_BAR, &mut forward);
        let coarse = rungs(2.0 * H_BAR, &mut forward);
        let [_, _, got] = bar_at(0.0, &u, &identity(D), true);
        let [_, _, turned] = bar_at(0.0, &u, &mix, true);
        let (spread, _) = gap_of(&coarse, &want);
        let (err, scale) = gap_of(&got, &want);
        let (gauge, _) = gap_of(&turned, &got);
        println!(
            "{name}: Ÿ {err:e} of {scale:e} (the ladder's spread {spread:e}), the clusters' turn \
             {gauge:e}"
        );
        assert!(
            err <= bar * scale,
            "{name}: Ÿ is {err:e} off the first order's difference, past {:e}",
            bar * scale
        );
        assert!(
            gauge <= bar * scale,
            "{name}: Ÿ moves by {gauge:e} under a turn within the clusters, past {:e}",
            bar * scale
        );
    }
}
