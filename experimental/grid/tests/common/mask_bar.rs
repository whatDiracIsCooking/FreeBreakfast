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
//! either factor of `D_μν φ_μ φ_ν` or of `2 D_μν ∂_kφ_μ φ_ν` the lost one,
//! and for a meta-GGA `|δτ| <= b Σ_k Σ_ν R_ν |∂_kφ_ν|`.
//! The functional's own changes, `δe`, `δvrho`, `δu` (`u = 2 vsigma
//! ∇ρ`) and `δvtau`, are its largest differences over the corners of the box
//! `ρ ± |δρ|`, `|∇ρ| ± |δ∇ρ|`, `τ ± |δτ|`, exact to first order, twice for what is past
//! it. Where ρ itself is not far above δρ the box is not small, but there
//! every AO is of the size of `sqrt(ρ / λ_min(D))`, and the products below
//! vanish with it.

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use fb_grid::ao::{Ao, components};
use fb_grid::becke_d1::{Riding, weight_d1};
use fb_grid::ks::{chunk, order, products};
use fb_grid::ks_density::{self, CHUNK, density};
use fb_grid::molecule::MolecularGrid;
use fb_grid::xc::Functional;

/// One point's bounds (module doc).
pub struct Reach {
    /// The point's weight.
    pub w: f64,
    /// `|vrho|` and `|u|` at the dense density.
    pub vrho: f64,
    pub u: f64,
    /// `|vtau|`, 0 but for a meta-GGA, and its change's bound.
    pub vtau: f64,
    pub d_vtau: f64,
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
        phi_d.resize(n * nao * products(functional), 0.0);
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
            let (tau, d_tau) = if functional.needs_tau() {
                (density.tau[p], cutoff * (sums[1] + sums[2] + sums[3]))
            } else {
                (0.0, 0.0)
            };
            let (mut d_e, mut d_vrho, mut d_u) = (0.0_f64, 0.0_f64, 0.0_f64);
            let mut d_vtau = 0.0_f64;
            let signs = [1.0, -1.0];
            let corners = signs.iter().flat_map(|s| signs.map(|t| (*s, t)));
            for ((s, t), r) in corners.flat_map(|st| signs.map(|r| (st, r))) {
                let (rho, g_at) = (
                    (density.rho[p] + s * d_rho).max(0.0),
                    (g + t * d_grad).max(0.0),
                );
                let y = functional.eval_tau(rho, g_at * g_at, (tau + r * d_tau).max(0.0));
                d_vtau = d_vtau.max((y.vtau - x.vtau).abs());
                d_e = d_e.max((y.e - x.e).abs());
                d_vrho = d_vrho.max((y.vrho - x.vrho).abs());
                d_u = d_u.max((2.0 * y.vsigma * g_at - 2.0 * x.vsigma * g).abs());
            }
            out.push(Reach {
                w: weights[p],
                vrho: x.vrho.abs(),
                u,
                vtau: x.vtau.abs(),
                d_vtau: 2.0 * d_vtau,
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
/// δvrho φ² + 2 δu |∇φ| φ + b [ |vrho| φ + |u| (√3 φ + |∇φ|) ]
///     + ½ δvtau |∇φ|² + b ½ |vtau| √3 |∇φ|,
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
        let tau = 0.5 * r.grad_phi * (r.d_vtau * r.grad_phi + cutoff * 3.0_f64.sqrt() * r.vtau);
        bars[2] += r.w * (moved + lost + tau);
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
///         + δvrho |∇φ_μ| P_μ + δu (|∇∇φ_μ| P_μ + |∇φ_μ| Q_μ)
///         + ½ |vtau| √3 b (Q_μ + R_μ |∇∇φ_μ|) + ½ δvtau |∇∇φ_μ| Q_μ,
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
                let tau = 0.5 * (cutoff * sqrt3 * r.vtau * (qm + row * d2) + r.d_vtau * d2 * qm);
                bar += 2.0 * r.w * (cutoff * (lost + partner) + moved + tau);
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

/// [`reach`] for the matrix the kernel makes of the trial density `dd`
/// ([`KsKernel`](fb_grid::ks_kernel::KsKernel)'s module doc): `vrho` and
/// `u` hold `|δvrho|` and `|δu|` there and `d_vrho` and `d_u` bounds on
/// what a mask changes in them, so [`energy_and_matrix`]'s last bar is
/// `f[δD]`'s. With x and `∇x` the trial density's, `s = 2 ∇ρ · ∇x` and
/// `t = v2rhosigma x + v2sigma2 s`,
///
/// ```text
/// δvrho = v2rho2 x + v2rhosigma s,   δu = 2 (t ∇ρ + vsigma ∇x),
/// ```
///
/// each product's change at most `Δa |b| + (|a| + Δa) Δb`, the ground
/// state's and x's own changes [`reach`]'s and a partial's twice its first
/// order's, by the partials one order up (`δσ = 2 |∇ρ| |δ∇ρ|`).
///
/// That holds where δρ is small beside ρ. Where `ρ < 4 δρ` the ground state
/// is itself within the mask's reach, `ρ ~ (b R)²` or below 1e-16; there
/// δvrho and δu are taken to change by four times themselves: `δvrho φ²` and
/// `δu ∇(φ²)` scale as `ρ^{4/3}`, 1e-21 a point, at the dense density and,
/// D's submatrix being as positive definite as D, at the masked one.
pub fn kernel(
    grid: &MolecularGrid,
    ao: &Ao<'_>,
    dm: &[f64],
    dd: &[f64],
    functional: Functional,
    cutoff: f64,
) -> Vec<Reach> {
    let gga = order(functional) > 0;
    let ground = density(ao, dm, &grid.points, order(functional));
    let trial = density(ao, dd, &grid.points, order(functional));
    // |a b| and the bound on its change, from those of a and b.
    let product = |(a, da): (f64, f64), (b, db): (f64, f64)| (a * b, da * b + (a + da) * db);
    let sum = |(a, da): (f64, f64), (b, db): (f64, f64)| (a + b, da + db);
    let twice = |(a, da): (f64, f64)| (2.0 * a, 2.0 * da);
    let mut out = reach(grid, ao, dm, functional, cutoff);
    for (p, (r, x)) in out
        .iter_mut()
        .zip(reach(grid, ao, dd, functional, cutoff))
        .enumerate()
    {
        let rho = ground.rho[p];
        let g = if gga { ground.sigma[p].sqrt() } else { 0.0 };
        let (xc, second, third) = functional.eval3(rho, g * g);
        let d_sigma = 2.0 * g * r.d_grad;
        let partial = |f: f64, by_rho: f64, by_sigma: f64| {
            let change = 2.0 * (by_rho.abs() * r.d_rho + by_sigma.abs() * d_sigma);
            (f.abs(), change)
        };
        let vsigma = partial(xc.vsigma, second.v2rhosigma, second.v2sigma2);
        let f_rr = partial(second.v2rho2, third.v3rho3, third.v3rho2sigma);
        let f_rs = partial(second.v2rhosigma, third.v3rho2sigma, third.v3rhosigma2);
        let f_ss = partial(second.v2sigma2, third.v3rhosigma2, third.v3sigma3);
        let slope = if gga { trial.sigma[p].sqrt() } else { 0.0 };
        let (x, dx) = ((trial.rho[p].abs(), x.d_rho), (slope, x.d_grad));
        let g = (g, r.d_grad);
        let s = twice(product(g, dx));
        let t = sum(product(f_rs, x), product(f_ss, s));
        (r.vrho, r.d_vrho) = sum(product(f_rr, x), product(f_rs, s));
        (r.u, r.d_u) = twice(sum(product(t, g), product(vsigma, dx)));
        if rho < 4.0 * r.d_rho {
            (r.d_vrho, r.d_u) = (4.0 * r.vrho, 4.0 * r.u);
        }
    }
    out
}
