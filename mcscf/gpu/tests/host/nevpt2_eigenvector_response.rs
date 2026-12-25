//! `fb_mcscf::nevpt2::hessian::eigenvector_response`, term (ii)'s closed
//! forms (`docs/nevpt2_hessian.md`, "The QD Hessian"), on a model with no
//! device: H(q) = H0 + Σ_i q_i A_i, symmetric and linear in q, so R_Pᵀ
//! H^ij R_P is zero, the exact Hessian of its eigenvalue E_P is term (ii)
//! alone, and h_PQ,i = R_Pᵀ A_i R_Q. Each case is held to five-point
//! differences of a host Jacobi eigensolve at h = 1e-2, whose truncation
//! (h⁴ / 90 times a sixth derivative of order 6! max|A|⁶ / gap⁵, about
//! 1e-8 of the largest element here) and rounding (64 ε / 12 h², about
//! 1e-10 of it) sit under the bar, 1e-7 relative, the milestone's for a
//! five-point difference; the model's inputs are host constants, no
//! backend's eigensolver or RNG.

use fb_core::error_handling::ErrorKind;
use fb_core::primitives::max_abs;
use fb_mcscf::nevpt2::hessian::eigenvector_response;

/// States.
const N: usize = 3;
/// Coordinates.
const K: usize = 3;
/// The differences' step.
const H: f64 = 1e-2;

/// H0, with gaps of 0.4 and 0.5 Eh and couplings among the states.
const H0: [f64; N * N] = [-1.0, 0.03, 0.02, 0.03, -0.6, 0.04, 0.02, 0.04, -0.1];

/// A_i, symmetric, row-major (also column-major), each `N × N`.
const A: [[f64; N * N]; K] = [
    [0.10, 0.07, -0.03, 0.07, -0.05, 0.08, -0.03, 0.08, 0.02],
    [-0.04, 0.02, 0.09, 0.02, 0.06, -0.05, 0.09, -0.05, -0.08],
    [0.03, -0.06, 0.04, -0.06, 0.01, 0.03, 0.04, 0.03, 0.07],
];

/// H(q).
fn matrix(q: &[f64; K]) -> [f64; N * N] {
    let mut m = H0;
    for (a, &x) in A.iter().zip(q) {
        for (e, d) in m.iter_mut().zip(a) {
            *e += x * d;
        }
    }
    m
}

/// The eigenvalues ascending and the eigenvectors, column P at `P N`, by
/// cyclic Jacobi to round-off, each column signed by `signs`' (positive
/// overlap), or by its largest component when none.
fn eigen(m: [f64; N * N], signs: Option<&[f64; N * N]>) -> ([f64; N], [f64; N * N]) {
    let mut a = m;
    let mut v = [0.0; N * N];
    for i in 0..N {
        v[i + N * i] = 1.0;
    }
    for _ in 0..50 {
        let off: f64 = (0..N)
            .flat_map(|i| (0..N).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i + N * j].powi(2))
            .sum();
        if off < 1e-34 {
            break;
        }
        for p in 0..N {
            for q in p + 1..N {
                let apq = a[p + N * q];
                if apq == 0.0 {
                    continue;
                }
                // cot 2θ, no difference.
                let theta = 0.5 * (a[q + N * q] - a[p + N * p]) / apq;
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for r in 0..N {
                    let (arp, arq) = (a[r + N * p], a[r + N * q]);
                    a[r + N * p] = c * arp - s * arq;
                    a[r + N * q] = s * arp + c * arq;
                }
                for r in 0..N {
                    let (apr, aqr) = (a[p + N * r], a[q + N * r]);
                    a[p + N * r] = c * apr - s * aqr;
                    a[q + N * r] = s * apr + c * aqr;
                }
                for r in 0..N {
                    let (vrp, vrq) = (v[r + N * p], v[r + N * q]);
                    v[r + N * p] = c * vrp - s * vrq;
                    v[r + N * q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..N).collect();
    order.sort_by(|&x, &y| a[x + N * x].total_cmp(&a[y + N * y]));
    let mut e = [0.0; N];
    let mut r = [0.0; N * N];
    for (k, &o) in order.iter().enumerate() {
        e[k] = a[o + N * o];
        let col = &v[N * o..][..N];
        let sign = match signs {
            Some(s) => (0..N).map(|i| col[i] * s[i + N * k]).sum::<f64>().signum(),
            None => col
                .iter()
                .fold(0.0_f64, |b, &x| if x.abs() > b.abs() { x } else { b })
                .signum(),
        };
        for i in 0..N {
            r[i + N * k] = sign * col[i];
        }
    }
    (e, r)
}

/// The reference point's E and R, and every pair's h_PQ in row order.
fn point() -> ([f64; N], [f64; N * N], Vec<f64>) {
    let (e, r) = eigen(matrix(&[0.0; K]), None);
    let mut h = Vec::new();
    for p in 0..N {
        for q in p + 1..N {
            for a in &A {
                let mut x = 0.0;
                for i in 0..N {
                    for j in 0..N {
                        x += r[i + N * p] * a[i + N * j] * r[j + N * q];
                    }
                }
                h.push(x);
            }
        }
    }
    (e, r, h)
}

/// E_P at q = t d.
fn energy(p: usize, d: &[f64; K], t: f64) -> f64 {
    eigen(matrix(&d.map(|x| x * t)), None).0[p]
}

/// f′(0) and f″(0) by the five-point stencils at [`H`]: the model's
/// differences, all of them, taken each run (microseconds of host
/// arithmetic, no step's quantity differenced).
// Summed from +2h down, not fb_core::stencil's ascending offsets: kept.
fn five_point(f: impl Fn(f64) -> f64) -> (f64, f64) {
    let (a, b, c, d, e) = (f(2.0 * H), f(H), f(0.0), f(-H), f(-2.0 * H));
    let first = (-a + 8.0 * b - 8.0 * d + e) / (12.0 * H);
    let second = (-a + 16.0 * b - 30.0 * c + 16.0 * d - e) / (12.0 * H * H);
    (first, second)
}

/// dᵀ (d²E_P) d.
fn curvature(p: usize, d: &[f64; K]) -> f64 {
    five_point(|t| energy(p, d, t)).1
}

/// Every state's term (ii) is the five-point Hessian of its eigenvalue,
/// diagonal elements along e_i and mixed ones by polarization along
/// e_i ± e_j, every element within 1e-7 of the largest.
#[test]
fn term_ii_is_the_eigenvalues_second_difference() {
    let (e, r, h) = point();
    for p in 0..N {
        let got = eigenvector_response(&e, &r, (&h, K), p).unwrap();
        let unit = |i: usize, sign: f64, j: usize| {
            let mut d = [0.0; K];
            d[i] += 1.0;
            d[j] += sign;
            d
        };
        let mut want = [0.0; K * K];
        for i in 0..K {
            for j in 0..K {
                want[i + K * j] = match i == j {
                    true => curvature(p, &unit(i, 0.0, i)),
                    false => {
                        (curvature(p, &unit(i, 1.0, j)) - curvature(p, &unit(i, -1.0, j))) / 4.0
                    }
                };
            }
        }
        let scale = max_abs(&want);
        assert!(
            scale > 1e-3,
            "state {p}: the model's curvature is {scale:e}"
        );
        for (x, (g, w)) in got.term.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-7 * scale,
                "state {p}, element {x}: term (ii) {g:e}, the difference {w:e}, of {scale:e}"
            );
        }
        assert_eq!(got.largest, max_abs(&got.term));
        assert_eq!(got.qd_gap, (e[1] - e[0]).min(e[2] - e[1]));
    }
}

/// dR_P is the five-point difference of the signed eigenvector, within
/// 1e-7 of its largest element, and R_Pᵀ dR_P = 0 to round-off.
#[test]
fn dr_is_the_eigenvectors_difference_in_its_gauge() {
    let (e, r, h) = point();
    for p in 0..N {
        let got = eigenvector_response(&e, &r, (&h, K), p).unwrap();
        for i in 0..K {
            let at = |t: f64| {
                let mut q = [0.0; K];
                q[i] = t;
                eigen(matrix(&q), Some(&r)).1
            };
            let want: Vec<f64> = (0..N).map(|x| five_point(|t| at(t)[x + N * p]).0).collect();
            let column = &got.dr[N * i..][..N];
            let scale = max_abs(&want);
            assert!(scale > 1e-3, "state {p}, coordinate {i}: dR is {scale:e}");
            for (x, (g, w)) in column.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-7 * scale,
                    "state {p}, coordinate {i}, component {x}: dR {g:e}, the difference {w:e}"
                );
            }
            let gauge: f64 = (0..N).map(|x| r[x + N * p] * column[x]).sum();
            assert!(
                gauge.abs() <= 1e-14 * scale,
                "state {p}, coordinate {i}: R_Pᵀ dR_P = {gauge:e}"
            );
        }
    }
}

/// Σ_P term_P vanishes within 1e-12 of the largest term, and every
/// state's report says so.
#[test]
fn the_terms_sum_to_zero_over_the_states() {
    let (e, r, h) = point();
    let mut sum = [0.0; K * K];
    let mut scale = 0.0_f64;
    for p in 0..N {
        let got = eigenvector_response(&e, &r, (&h, K), p).unwrap();
        for (s, t) in sum.iter_mut().zip(&got.term) {
            *s += t;
        }
        scale = scale.max(got.largest);
        assert!(
            got.sum_rule <= 1e-12 * got.largest,
            "state {p}: sum rule {:e}",
            got.sum_rule
        );
    }
    assert!(
        max_abs(&sum) <= 1e-12 * scale,
        "Σ_P term_P is {:e} of {scale:e}",
        max_abs(&sum)
    );
}

/// Two QD states 5e-9 Eh apart are `Numerical`, naming both, whichever
/// state is asked for; 2e-8 apart are taken. A NaN energy is refused.
#[test]
fn qd_states_under_the_gap_floor_are_refused_naming_both() {
    let (_, r, h) = point();
    for p in 0..N {
        let e = eigenvector_response(&[-1.0, -0.5, -0.5 + 5e-9], &r, (&h, K), p).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(
            e.to_string().contains("QD states 1 and 2"),
            "{e} names both"
        );
    }
    let taken = eigenvector_response(&[-1.0, -0.5, -0.5 + 2e-8], &r, (&h, K), 0).unwrap();
    assert!((taken.qd_gap - 2e-8).abs() < 1e-15, "{}", taken.qd_gap);
    let e = eigenvector_response(&[-1.0, f64::NAN, 0.0], &r, (&h, K), 0).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
}
