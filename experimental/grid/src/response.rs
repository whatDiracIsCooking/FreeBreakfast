//! The grid response of a model functional, the end-to-end check that the
//! grid's nuclear derivatives are right: a functional simple enough to
//! differentiate in closed form, integrated on
//! [`MolecularGrid`](crate::molecule::MolecularGrid).
//!
//! **The model.** Each atom B carries one normalised s Gaussian,
//! `g_B(r) = (α_B/π)^{3/2} exp(−α_B |r − R_B|²)` with `α_B` fixed by its
//! element ([`EXPONENTS`](crate::response::EXPONENTS)), the density is
//! `ρ = Σ_B g_B`, and the functional is its integral on the grid,
//!
//! `F(R) = Σ_i w_i(R) f(ρ(r_i; R))`, `f(ρ) = ρ^{4/3}`,
//!
//! over every point i, which rides on its parent P: `r_i = R_P + s_i`, the
//! offset fixed ([`Riding`](crate::becke_d1::Riding)), and
//! `w_i = v_i W_P(r_i; R)`, its stamp volume `v_i` times its parent's Becke
//! weight. Integrated exactly, `ρ^{4/3}` of overlapping Gaussians still
//! varies with the geometry, as an exchange energy does.
//!
//! **The gradient** has the three terms of a real one. With
//! `x_B = r_i − R_B`, the density's explicit dependence on nucleus C,
//! `∂ρ/∂R_C = 2 α_C x_C g_C`, and its gradient along r,
//! `∇ρ = −Σ_B ∂ρ/∂R_B`,
//!
//! `dF/dR_C = Σ_i w_i f'(ρ_i) ∂ρ_i/∂R_C`  (explicit)
//! `       + Σ_{i on C} w_i f'(ρ_i) ∇ρ(r_i)`  (the points riding on C)
//! `       + Σ_i v_i (dW_P/dR_C)(r_i) f(ρ_i)`  (the weight derivatives,
//! [`weight_d1`](crate::becke_d1::weight_d1), riding included).
//!
//! The first two sum to zero over C point by point, and so does the third
//! (translation invariance); the explicit term alone does not, and its
//! distance from the full gradient is the error of a gradient that ignores
//! the grid.
//!
//! The per-point pieces, `ρ`, `∂ρ/∂R_B` and `f`'s derivatives
//! ([`functional_d`](crate::response::functional_d)), are what the
//! Hessian-vector product and the cubic contraction take further, with the
//! weights' higher derivatives.
//!
//! Parallel over fixed chunks of points on the caller's rayon pool; each
//! chunk accumulates its own sums, and the chunks are added in point order,
//! so a result does not depend on the thread count.

use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use crate::becke_d1::{Riding, weight_d1};
use crate::molecule::MolecularGrid;

/// Each element's Gaussian exponent `α_Z` in bohr⁻², H to Ne at
/// `EXPONENTS[Z − 1]`: about the inverse square of the Bragg radius,
/// rounded, so that neighbours' Gaussians overlap at bond lengths. A
/// model's choice, fitted to nothing.
pub const EXPONENTS: [f64; 10] = [1.0, 1.5, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];

/// The points one parallel task takes.
const CHUNK: usize = 1024;

/// `z`'s exponent, [`EXPONENTS`]'s entry.
///
/// # Errors
///
/// `Unsupported` for a charge past Ne.
pub fn exponent(z: u32) -> Result<f64> {
    match z {
        1..=10 => Ok(EXPONENTS[z as usize - 1]),
        _ => Err(Error::unsupported(format!(
            "fb_grid::response: no model exponent for Z = {z} (H to Ne, Z = 1..=10)"
        ))),
    }
}

/// `[f, f', f'', f''']` of `f(ρ) = ρ^{4/3}` at `rho`; all zero at
/// `ρ <= 0`, where every term they enter carries a power of `ρ` that
/// vanishes.
pub fn functional_d(rho: f64) -> [f64; 4] {
    if rho <= 0.0 {
        return [0.0; 4];
    }
    let c = rho.cbrt();
    [
        rho * c,
        4.0 / 3.0 * c,
        4.0 / 9.0 / (c * c),
        -8.0 / 27.0 / (rho * c * c),
    ]
}

/// The gradient of `F` (module doc) along each nuclear coordinate,
/// `3 C + k` for coordinate k of nucleus C, split by term.
#[derive(Clone, Debug, PartialEq)]
pub struct Gradient {
    /// The density's explicit dependence on the nuclei: the gradient of a
    /// fixed grid.
    pub explicit: Vec<f64>,
    /// The points riding on their atoms.
    pub riding: Vec<f64>,
    /// The Becke weights' derivatives.
    pub weight: Vec<f64>,
}

impl Gradient {
    /// The full gradient, the three terms summed.
    pub fn total(&self) -> Vec<f64> {
        (0..self.explicit.len())
            .map(|c| self.explicit[c] + self.riding[c] + self.weight[c])
            .collect()
    }
}

/// `F` on `grid`.
///
/// # Errors
///
/// [`exponent`]'s for the first charge past Ne.
pub fn energy(grid: &MolecularGrid) -> Result<f64> {
    let model = Model::new(grid)?;
    let natm = grid.nuclei.len();
    let sums: Vec<f64> = chunks(grid.points.len())
        .into_par_iter()
        .map_init(
            || vec![0.0; natm],
            |g, range| {
                range
                    .map(|i| {
                        let rho = model.gaussians(grid.points[i], g);
                        grid.weights[i] * functional_d(rho)[0]
                    })
                    .sum::<f64>()
            },
        )
        .collect();
    Ok(sums.iter().sum())
}

/// `F`'s gradient on `grid`, by term.
///
/// # Errors
///
/// [`exponent`]'s for the first charge past Ne.
pub fn gradient(grid: &MolecularGrid) -> Result<Gradient> {
    let model = Model::new(grid)?;
    let natm = grid.nuclei.len();
    let n3 = 3 * natm;
    let (riding, volumes) = riding_points(grid);
    let d1 = weight_d1(&grid.charges, &grid.nuclei, &riding)?;

    let parts: Vec<Gradient> = chunks(grid.points.len())
        .into_par_iter()
        .map_init(
            || vec![0.0; natm],
            |g, range| {
                let mut part = Gradient {
                    explicit: vec![0.0; n3],
                    riding: vec![0.0; n3],
                    weight: vec![0.0; n3],
                };
                for i in range {
                    let r = grid.points[i];
                    let rho = model.gaussians(r, g);
                    let [f, f1, ..] = functional_d(rho);
                    let wf1 = grid.weights[i] * f1;
                    let p = riding[i].parent;
                    for (c, (nucleus, (alpha, g_c))) in grid
                        .nuclei
                        .iter()
                        .zip(model.alpha.iter().zip(g.iter()))
                        .enumerate()
                    {
                        let scale = 2.0 * alpha * g_c * wf1;
                        for (k, (r_k, n_k)) in r.iter().zip(nucleus).enumerate() {
                            // w f' ∂ρ/∂R_C, and its negative into the
                            // parent's column, w f' ∇ρ.
                            let d = scale * (r_k - n_k);
                            part.explicit[3 * c + k] += d;
                            part.riding[3 * p + k] -= d;
                        }
                    }
                    let vf = volumes[i] * f;
                    for (out, dw) in part.weight.iter_mut().zip(&d1[i * n3..(i + 1) * n3]) {
                        *out += vf * dw;
                    }
                }
                part
            },
        )
        .collect();

    let mut sum = Gradient {
        explicit: vec![0.0; n3],
        riding: vec![0.0; n3],
        weight: vec![0.0; n3],
    };
    for part in &parts {
        for (s, p) in [
            (&mut sum.explicit, &part.explicit),
            (&mut sum.riding, &part.riding),
            (&mut sum.weight, &part.weight),
        ] {
            s.iter_mut().zip(p).for_each(|(s, p)| *s += p);
        }
    }
    Ok(sum)
}

/// Every point of `grid` as it rides on its parent, and its stamp volume
/// `v_i`, in the grid's order.
fn riding_points(grid: &MolecularGrid) -> (Vec<Riding>, Vec<f64>) {
    let mut riding = Vec::with_capacity(grid.points.len());
    let mut volumes = Vec::with_capacity(grid.points.len());
    for parent in 0..grid.ranges.len() {
        let stamp = grid.stamp(parent);
        for (offset, &v) in stamp.points.iter().zip(&stamp.weights) {
            riding.push(Riding {
                parent,
                offset: *offset,
            });
            volumes.push(v);
        }
    }
    (riding, volumes)
}

/// The points `0..n` in consecutive chunks of [`CHUNK`].
fn chunks(n: usize) -> Vec<std::ops::Range<usize>> {
    (0..n)
        .step_by(CHUNK)
        .map(|start| start..(start + CHUNK).min(n))
        .collect()
}

/// Each nucleus's Gaussian: its position, exponent and normalisation.
struct Model<'a> {
    nuclei: &'a [[f64; 3]],
    alpha: Vec<f64>,
    norm: Vec<f64>,
}

impl<'a> Model<'a> {
    fn new(grid: &'a MolecularGrid) -> Result<Self> {
        let alpha = grid
            .charges
            .iter()
            .map(|&z| exponent(z))
            .collect::<Result<Vec<f64>>>()?;
        let norm = alpha
            .iter()
            .map(|a| (a / std::f64::consts::PI).powf(1.5))
            .collect();
        Ok(Self {
            nuclei: &grid.nuclei,
            alpha,
            norm,
        })
    }

    /// Each `g_B(r)` into `out`, and their sum `ρ(r)`.
    fn gaussians(&self, r: [f64; 3], out: &mut [f64]) -> f64 {
        let mut rho = 0.0;
        for (b, g) in out.iter_mut().enumerate() {
            let d2: f64 = (0..3).map(|k| (r[k] - self.nuclei[b][k]).powi(2)).sum();
            *g = self.norm[b] * (-self.alpha[b] * d2).exp();
            rho += *g;
        }
        rho
    }
}
