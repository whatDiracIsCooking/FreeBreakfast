//! The rounding of one component of `ks_hessian::hessian_times`, and of one
//! element of `vxc_derivative`'s matrices contracted with a direction, which
//! a central difference of either divides by its step. A test takes this file by
//! path:
//!
//! ```ignore
//! #[path = "common/hessian_rounding.rs"]
//! mod hessian_rounding;
//! let delta = hessian_rounding::hessian_rounding(functional, &grid, &basis, &dm);
//! ```

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use fb_basis::BasisSet;
use fb_grid::ao::{Ao, components};
use fb_grid::ks::order;
use fb_grid::ks_density::{self, CHUNK};
use fb_grid::molecule::MolecularGrid;
use fb_grid::xc::Functional;

/// `|∇^kφ|²`'s weights over an AO block's components, order by order: each
/// derivative as often as its axes permute.
const WEIGHTS: [&[f64]; 4] = [
    &[1.0],
    &[1.0; 3],
    &[1.0, 2.0, 2.0, 1.0, 2.0, 1.0],
    &[1.0, 3.0, 3.0, 3.0, 6.0, 3.0, 1.0, 3.0, 3.0, 1.0],
];

/// `δH`, an estimate of one component of `functional`'s `H b`, b a unit
/// direction, on `grid` at `dm`, as `tests/ks_hessian.rs`'s
/// `gradient_rounding` is the gradient's, one derivative up.
///
/// With c the component's coordinate, the component sums over the points
/// `w (e[c,b] + e[c] + e[b] + e)`, the weight's derivatives taken of the
/// size of `w` over a bohr as `tests/response.rs` takes them, and rounds
///
/// - as a random walk over the points, `sqrt(n) ε` of their sizes' sum;
/// - at each point through ρ, ∇ρ and their derivatives, two nested sums of
///   nao terms each and so off by `sqrt(2 nao) ε` of their sizes
///   `S_k = Σ_μν |D_μν| |∇^k(φ_μ φ_ν)|` (`S_0` ρ's, `S_1` ∇ρ's and ρ[c]'s,
///   `S_{k+l}` of `∇^kρ` along l coordinates). That is one more derivative,
///   along a direction τ in which each quantity moves by its size, so
///   `sqrt(2 nao) ε Σ_g w (e[c,b,τ] + e[c,τ] + e[b,τ] + e[τ])`.
///
/// Each is the chain rule over ρ and `σ = |∇ρ|²` with every term's size
/// added, `Σ over the partitions of {c, b, τ}`, `|b_P − b_a(μ)| <= √2` in a
/// motion along b.
pub fn hessian_rounding(
    functional: Functional,
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
) -> f64 {
    let (mut value, mut nested) = (0.0, 0.0);
    let nao = each_point(functional, grid, basis, dm, |point| {
        let c = [point.s[1], point.s[2], point.s[3]];
        let e = sizes_of(functional, point, c);
        value += point.w * e[..4].iter().sum::<f64>();
        nested += point.w * e[4..].iter().sum::<f64>();
    });
    f64::EPSILON * ((grid.points.len() as f64).sqrt() * value + (2.0 * nao as f64).sqrt() * nested)
}

/// `δV'`, the same estimate of one element `μν`, the largest, of
/// `functional`'s `Σ_C b_C · dV/dR_C`. The element is `∂²E_xc/∂b ∂D_μν`, so
/// D_μν takes the place of the coordinate c: its ρ[c] is `φ_μ φ_ν` and its
/// ∇ρ[c] `∇(φ_μ φ_ν)`, and the derivatives along b and τ theirs. The
/// weight's derivative along b alone is taken.
pub fn matrix_rounding(
    functional: Functional,
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
) -> f64 {
    let size = dm.len();
    let (mut value, mut nested) = (vec![0.0; size], vec![0.0; size]);
    let nao = each_point(functional, grid, basis, dm, |point| {
        // Linear in the sizes of φ_μ φ_ν and its first two derivatives.
        let of = [0, 1, 2].map(|k| {
            let mut c = [0.0; 3];
            c[k] = 1.0;
            let e = sizes_of(functional, point, c);
            [e[1] + e[3], e[5] + e[7]].map(|x| point.w * x)
        });
        let nao = point.phi.len();
        for (nu, y) in point.phi.iter().enumerate() {
            for (mu, x) in point.phi.iter().enumerate().skip(nu) {
                let products = [
                    x[0] * y[0],
                    x[1] * y[0] + x[0] * y[1],
                    x[2] * y[0] + 2.0 * x[1] * y[1] + x[0] * y[2],
                ];
                for (c, of) in products.iter().zip(of) {
                    value[mu + nao * nu] += c * of[0];
                    nested[mu + nao * nu] += c * of[1];
                }
            }
        }
    });
    let (points, nested_ops) = ((grid.points.len() as f64).sqrt(), (2.0 * nao as f64).sqrt());
    (value.iter().zip(&nested))
        .map(|(v, n)| f64::EPSILON * (points * v + nested_ops * n))
        .fold(0.0, f64::max)
}

/// One point as the estimates take it.
struct Point {
    w: f64,
    rho: f64,
    sigma: f64,
    /// `S_k` ([`hessian_rounding`]), `S_3` a GGA's.
    s: [f64; 4],
    /// `|φ_μ|`, `|∇φ_μ|` and `|∇∇φ_μ|` of each AO.
    phi: Vec<[f64; 3]>,
}

/// `take` at each point of `grid`; the AO count.
fn each_point(
    functional: Functional,
    grid: &MolecularGrid,
    basis: &BasisSet,
    dm: &[f64],
    mut take: impl FnMut(&Point),
) -> usize {
    let ao = Ao::new(basis);
    let nao = ao.nao();
    let gga = order(functional) > 0;
    let top = 2 + order(functional);
    let abs_dm: Vec<f64> = dm.iter().map(|d| d.abs()).collect();
    for (points, weights) in (grid.points.chunks(CHUNK)).zip(grid.weights.chunks(CHUNK)) {
        let n = points.len();
        let phi = ao.eval(points, top);
        let mut phi_d = vec![0.0; n * nao];
        let density = ks_density::chunk(&phi, n, nao, order(functional), dm, &mut phi_d);
        // |∇^kφ|, and Σ_μ |∇^jφ_μ| |D_μν|.
        let sizes: Vec<Vec<f64>> = (0..=top)
            .map(|k| {
                let first = if k == 0 { 0 } else { components(k - 1) };
                (0..n * nao)
                    .map(|i| {
                        (WEIGHTS[k].iter().enumerate())
                            .map(|(c, w)| w * phi[i + n * nao * (first + c)].powi(2))
                            .sum::<f64>()
                            .sqrt()
                    })
                    .collect()
            })
            .collect();
        let half: Vec<Vec<f64>> = (0..2)
            .map(|j| {
                let _ = ks_density::chunk(&sizes[j], n, nao, 0, &abs_dm, &mut phi_d);
                phi_d.clone()
            })
            .collect();
        for (p, w) in weights.iter().enumerate() {
            let pair = |j: usize, k: usize| -> f64 {
                (0..nao)
                    .map(|mu| half[j][p + n * mu] * sizes[k][p + n * mu])
                    .sum()
            };
            let mut s = [0.0; 4];
            s[0] = pair(0, 0);
            s[1] = 2.0 * pair(0, 1);
            s[2] = 2.0 * (pair(0, 2) + pair(1, 1));
            if gga {
                s[3] = 2.0 * (pair(0, 3) + 3.0 * pair(1, 2));
            }
            let sigma = density.sigma.get(p).copied().unwrap_or(0.0);
            take(&Point {
                w: w.abs(),
                rho: density.rho[p],
                sigma,
                s,
                phi: (0..nao)
                    .map(|mu| [0, 1, 2].map(|k| sizes[k][p + n * mu]))
                    .collect(),
            });
        }
    }
    nao
}

/// The sizes of e and of its derivatives along each subset of {c, b, τ}, the
/// bits 1, 2 and 4 of the index, at `point`; `c` the sizes of ρ[c] and of
/// its first two derivatives in space.
fn sizes_of(functional: Functional, point: &Point, c: [f64; 3]) -> [f64; 8] {
    let (x, x2, x3) = functional.eval3(point.rho, point.sigma);
    let [r, g] = [0, 1].map(|up: usize| {
        let mut size = [0.0; 8];
        for (set, size) in size.iter_mut().enumerate().skip(1) {
            let (b, factor) = if set & 2 > 0 {
                (1, 2f64.sqrt())
            } else {
                (0, 1.0)
            };
            *size = factor
                * if set & 1 > 0 {
                    c[up + b]
                } else {
                    point.s[up + b]
                };
        }
        size
    });
    let mut g = g;
    g[0] = point.sigma.sqrt();
    // σ = ∇ρ·∇ρ along each set, over its splits in two.
    let mut q = [0.0; 8];
    for (set, q) in q.iter_mut().enumerate().skip(1) {
        *q = (0..8)
            .filter(|part| part & !set == 0)
            .map(|part| g[part] * g[set ^ part])
            .sum();
    }
    let [f_r, f_q, f_rr, f_rq, f_qq, f_rrr, f_rrq, f_rqq, f_qqq] = [
        x.vrho,
        x.vsigma,
        x2.v2rho2,
        x2.v2rhosigma,
        x2.v2sigma2,
        x3.v3rho3,
        x3.v3rho2sigma,
        x3.v3rhosigma2,
        x3.v3sigma3,
    ]
    .map(f64::abs);
    let mut e = [0.0; 8];
    e[0] = x.e.abs();
    for (set, e) in e.iter_mut().enumerate().skip(1) {
        *e = f_r * r[set] + f_q * q[set];
        // Each split in two once, by its smaller half.
        for i in (1..set).filter(|i| i & !set == 0 && *i < set ^ *i) {
            let j = set ^ i;
            *e += f_rr * r[i] * r[j] + f_rq * (r[i] * q[j] + q[i] * r[j]) + f_qq * q[i] * q[j];
        }
        if set == 7 {
            let ([r1, r2, r4], [q1, q2, q4]) = ([1, 2, 4].map(|i| r[i]), [1, 2, 4].map(|i| q[i]));
            *e += f_rrr * r1 * r2 * r4
                + f_rrq * (r1 * r2 * q4 + r1 * q2 * r4 + q1 * r2 * r4)
                + f_rqq * (r1 * q2 * q4 + q1 * r2 * q4 + q1 * q2 * r4)
                + f_qqq * q1 * q2 * q4;
        }
    }
    e
}
