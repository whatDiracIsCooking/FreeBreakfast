//! What an AO cutoff can change, bounded point by point: the bars of the
//! masked paths against their dense ones. A test takes this file by path,
//! beside `common/fixed_density.rs`:
//!
//! ```ignore
//! #[path = "common/mask_bar.rs"]
//! mod mask_bar;
//! let reach = mask_bar::reach(&grid, &ao, &dm, functional, 1e-10);
//! ```
//!
//! **What a mask leaves out.** At cutoff b, in every chunk, the AOs of
//! which no value (nor, for a GGA, first derivative) reaches b at any of
//! its points (`tests/ao.rs` holds that to no violation). Every term lost
//! has such an AO as a factor. With `R_ν = Σ_μ |D_μν|`, at a point,
//!
//! ```text
//! |δρ|     <= 2 b Σ_ν R_ν |φ_ν|,
//! |δ∂_kρ|  <= 2 b Σ_ν R_ν (|φ_ν| + |∂_kφ_ν|),
//! ```
//!
//! either factor of `D_μν φ_μ φ_ν` or of `2 D_μν ∂_kφ_μ φ_ν` the lost one.
//! The functional's own changes, `δe`, `δvrho` and `δu` (`u = 2 vsigma
//! ∇ρ`), are its largest differences over the four corners of the box
//! `ρ ± |δρ|`, `|∇ρ| ± |δ∇ρ|`, exact to first order, twice for what is past
//! it. Where ρ itself is not far above δρ the box is not small, but there
//! every AO is of the size of `sqrt(ρ / λ_min(D))`, and the products below
//! vanish with it.

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use fb_grid::ao::{Ao, components};
use fb_grid::becke_d1::{Riding, weight_d1};
use fb_grid::ks::{chunk, order};
use fb_grid::ks_density::{self, CHUNK};
use fb_grid::molecule::MolecularGrid;
use fb_grid::xc::Functional;

/// One point's bounds (module doc).
pub struct Reach {
    /// The point's weight.
    pub w: f64,
    /// `|vrho|` and `|u|` at the dense density.
    pub vrho: f64,
    pub u: f64,
    /// The largest `|φ_μ|` and `|∇φ_μ|` (0 for an LDA) over the AOs.
    pub phi: f64,
    pub grad_phi: f64,
    /// The bounds on the changes.
    pub d_rho: f64,
    pub d_grad: f64,
    pub d_e: f64,
    pub d_vrho: f64,
    pub d_u: f64,
}

/// Every point's bounds at `cutoff`, `dm` and `functional`.
pub fn reach(
    grid: &MolecularGrid,
    ao: &Ao<'_>,
    dm: &[f64],
    functional: Functional,
    cutoff: f64,
) -> Vec<Reach> {
    let nao = ao.nao();
    let gga = order(functional) > 0;
    let row: Vec<f64> = dm
        .chunks_exact(nao)
        .map(|column| column.iter().map(|d| d.abs()).sum())
        .collect();
    let mut out = Vec::with_capacity(grid.points.len());
    let mut phi_d = Vec::new();
    for (points, weights) in grid.points.chunks(CHUNK).zip(grid.weights.chunks(CHUNK)) {
        let n = points.len();
        let values = ao.eval(points, order(functional));
        phi_d.resize(n * nao, 0.0);
        let (density, xc) = chunk(&values, n, nao, dm, functional, &mut phi_d);
        for p in 0..n {
            // Per component, Σ_ν R_ν |·| and the largest |·|.
            let mut sums = [0.0_f64; 4];
            let mut tops = [0.0_f64; 4];
            for k in 0..components(order(functional)) {
                for (nu, r) in row.iter().enumerate() {
                    let v = values[p + n * (nu + nao * k)].abs();
                    sums[k] += r * v;
                    tops[k] = tops[k].max(v);
                }
            }
            let d_rho = 2.0 * cutoff * sums[0];
            let norm = |f: &dyn Fn(usize) -> f64| -> f64 {
                (1..4).map(|k| f(k).powi(2)).sum::<f64>().sqrt()
            };
            let (g, d_grad) = if gga {
                (
                    density.sigma[p].sqrt(),
                    2.0 * cutoff * norm(&|k| sums[0] + sums[k]),
                )
            } else {
                (0.0, 0.0)
            };
            let x = xc[p];
            let u = 2.0 * x.vsigma.abs() * g;
            let (mut d_e, mut d_vrho, mut d_u) = (0.0_f64, 0.0_f64, 0.0_f64);
            for (s, t) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                let (rho, g_at) = (
                    (density.rho[p] + s * d_rho).max(0.0),
                    (g + t * d_grad).max(0.0),
                );
                let y = functional.eval(rho, g_at * g_at);
                d_e = d_e.max((y.e - x.e).abs());
                d_vrho = d_vrho.max((y.vrho - x.vrho).abs());
                d_u = d_u.max((2.0 * y.vsigma * g_at - 2.0 * x.vsigma * g).abs());
            }
            out.push(Reach {
                w: weights[p],
                vrho: x.vrho.abs(),
                u,
                phi: tops[0],
                grad_phi: norm(&|k| tops[k]),
                d_rho,
                d_grad,
                d_e: 2.0 * d_e,
                d_vrho: 2.0 * d_vrho,
                // The magnitude's change and the direction's.
                d_u: 2.0 * d_u + 2.0 * x.vsigma.abs() * d_grad,
            });
        }
    }
    out
}

/// The bars on N, on E_xc and on any one element of V: `Σ_g w_g` of `δρ`,
/// of `δe`, and of
///
/// ```text
/// δvrho φ² + 2 δu |∇φ| φ + b [ |vrho| φ + |u| (√3 φ + |∇φ|) ],
/// ```
///
/// φ and `|∇φ|` the largest at the point: the kept terms' change, and an
/// element's term lost with one of its AOs below b.
pub fn energy_and_matrix(reach: &[Reach], cutoff: f64) -> [f64; 3] {
    let mut bars = [0.0; 3];
    for r in reach {
        let lost = cutoff * (r.vrho * r.phi + r.u * (3.0_f64.sqrt() * r.phi + r.grad_phi));
        let moved = r.d_vrho * r.phi * r.phi + 2.0 * r.d_u * r.grad_phi * r.phi;
        bars[0] += r.w * r.d_rho;
        bars[1] += r.w * r.d_e;
        bars[2] += r.w * (moved + lost);
    }
    bars
}

/// Chunks of [`CHUNK`] points of `grid`, one in `stride` of them from the
/// first, each as the whole grid walks it: a subset on which a chunk's mask
/// is the whole grid's.
pub fn one_chunk_in(stride: usize, grid: &MolecularGrid) -> MolecularGrid {
    grid.restricted(&in_one_chunk_in(stride, grid.points.len()))
}

/// Which of `points` points [`one_chunk_in`] keeps.
pub fn in_one_chunk_in(stride: usize, points: usize) -> Vec<bool> {
    (0..points)
        .map(|i| (i / CHUNK).is_multiple_of(stride))
        .collect()
}

/// The bar on any one component of [`ks_gradient`](fb_grid::ks_gradient)'s
/// explicit term and of its riding term, `reach` taken at the same
/// arguments. Both are sums of `2 w_g t_μk` over points and AOs (the
/// module's doc), so the bar is `Σ_g 2 w_g Σ_μ |δt_μ|` over all of both,
/// with `P_μ = Σ_ν |φ_ν| |D_νμ|`, `Q_μ` the same of `|∇φ|` and `R_μ = Σ_ν
/// |D_νμ|`:
///
/// ```text
/// |δt_μ| <= b [ |vrho| P_μ + |u| √3 (P_μ + Q_μ) ]                  μ lost
///         + b R_μ [ |vrho| |∇φ_μ| + |u| (|∇∇φ_μ| + √3 |∇φ_μ|) ]      ν lost
///         + δvrho |∇φ_μ| P_μ + δu (|∇∇φ_μ| P_μ + |∇φ_μ| Q_μ),
/// ```
///
/// the matrix norm of `∇∇φ` taken as its nine entries' and b on each
/// component of a lost AO's derivatives.
pub fn gradient(
    grid: &MolecularGrid,
    ao: &Ao<'_>,
    dm: &[f64],
    functional: Functional,
    cutoff: f64,
    reach: &[Reach],
) -> f64 {
    let nao = ao.nao();
    let gga = order(functional) > 0;
    let abs_dm: Vec<f64> = dm.iter().map(|d| d.abs()).collect();
    let row: Vec<f64> = abs_dm.chunks_exact(nao).map(|c| c.iter().sum()).collect();
    let sqrt3 = 3.0_f64.sqrt();
    let mut bar = 0.0;
    for (points, reach) in grid.points.chunks(CHUNK).zip(reach.chunks(CHUNK)) {
        let n = points.len();
        let values = ao.eval(points, order(functional) + 1);
        // |φ|, |∇φ| and |∇∇φ| of every AO, n × nao each.
        let norm = |components: &[(usize, f64)]| -> Vec<f64> {
            (0..n * nao)
                .map(|i| {
                    let square =
                        |&(k, times): &(usize, f64)| times * values[i + n * nao * k].powi(2);
                    components.iter().map(square).sum::<f64>().sqrt()
                })
                .collect()
        };
        let phi = norm(&[(0, 1.0)]);
        let first = norm(&[(1, 1.0), (2, 1.0), (3, 1.0)]);
        let second = if gga {
            norm(&[(4, 1.0), (5, 2.0), (6, 2.0), (7, 1.0), (8, 2.0), (9, 1.0)])
        } else {
            vec![0.0; n * nao]
        };
        let (mut p_mu, mut q_mu) = (vec![0.0; n * nao], vec![0.0; n * nao]);
        let _ = ks_density::chunk(&phi, n, nao, 0, &abs_dm, &mut p_mu);
        let _ = ks_density::chunk(&first, n, nao, 0, &abs_dm, &mut q_mu);
        for (mu, row) in row.iter().enumerate() {
            for (p, r) in reach.iter().enumerate() {
                let i = p + n * mu;
                let (pm, qm, d1, d2) = (p_mu[i], q_mu[i], first[i], second[i]);
                let lost = r.vrho * pm + r.u * sqrt3 * (pm + qm);
                let partner = row * (r.vrho * d1 + r.u * (d2 + sqrt3 * d1));
                let moved = r.d_vrho * d1 * pm + r.d_u * (d2 * pm + d1 * qm);
                bar += 2.0 * r.w * (cutoff * (lost + partner) + moved);
            }
        }
    }
    bar
}

/// The bar on each component of the weight term, `Σ_g v_g δe_g |dW_g|`, on
/// the points of `full` that `keep` flags, `reach` taken on those.
pub fn weight_term(full: &MolecularGrid, keep: &[bool], reach: &[Reach]) -> Vec<f64> {
    let mut points = Vec::new();
    let mut volumes = Vec::new();
    for (parent, range) in full.ranges.iter().enumerate() {
        let stamp = full.stamp(parent);
        for (j, _) in range.clone().enumerate().filter(|(_, i)| keep[*i]) {
            points.push(Riding {
                parent,
                offset: stamp.points[j],
            });
            volumes.push(stamp.weights[j]);
        }
    }
    assert_eq!(points.len(), reach.len(), "reach is on the kept points");
    let n3 = 3 * full.nuclei.len();
    let mut bar = vec![0.0; n3];
    for ((points, volumes), reach) in points
        .chunks(CHUNK)
        .zip(volumes.chunks(CHUNK))
        .zip(reach.chunks(CHUNK))
    {
        let d1 = weight_d1(&full.charges, &full.nuclei, full.scheme, points).expect("H, C, O, S");
        for ((row, v), r) in d1.chunks_exact(n3).zip(volumes).zip(reach) {
            for (bar, d) in bar.iter_mut().zip(row) {
                *bar += v * r.d_e * d.abs();
            }
        }
    }
    bar
}
