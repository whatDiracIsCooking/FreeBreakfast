//! Nuclear derivatives of the surface and of its matrices, contracted
//! (#5671): `Σ a_P b_Q ∂S_PQ`, `Σ a_P b_Q ∂D_PQ`, `Σ a_P ∂A_P`, and through
//! them `aᵀ ∂K b` and `aᵀ ∂R b` of each method. `pyscf.solvent.grad.pcm`'s
//! `get_dF_dA`, `get_dD_dS` and `grad_solver`, never the derivative arrays.
//!
//! Every result is `3 natoms` values, `3 A + k`. A point moves rigidly with
//! its atom, so a pair's term lands on the two owners, equal and opposite;
//! a normal does not turn. The switching function moves the areas and, as
//! `1/F`, S's diagonal; D's diagonal and the widths do not move. The kept
//! points are taken as fixed.

use std::f64::consts::{FRAC_2_SQRT_PI, PI};

use contracts::debug_requires;
use faer::MatRef;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_core::error_handling::Result;

use crate::matrices::{Matrices, Method, Pair};
use crate::surface::{Options, Surface, log_switching_gradient};

/// The derivatives of one surface's S, D and A.
#[derive(Clone, Debug)]
pub struct SurfaceGradient<'a> {
    surface: &'a Surface,
    /// `∂ ln F_P/∂R`, `3 natoms` values per point.
    switching: Vec<f64>,
    size: usize,
}

impl<'a> SurfaceGradient<'a> {
    /// The derivatives of `surface`, which is `Surface::new(molecule,
    /// options)`.
    ///
    /// # Errors
    ///
    /// [`Surface::new`]'s.
    pub fn new(
        molecule: &Molecule,
        surface: &'a Surface,
        options: &Options,
    ) -> Result<SurfaceGradient<'a>> {
        Ok(SurfaceGradient {
            surface,
            switching: log_switching_gradient(molecule, surface, options)?,
            size: 3 * molecule.atoms().len(),
        })
    }

    /// `Σ_PQ a_P b_Q ∂S_PQ`.
    #[debug_requires(eq!(a.len(), self.surface.len()), "one value per point")]
    #[debug_requires(eq!(b.len(), self.surface.len()), "one value per point")]
    #[must_use]
    pub fn s(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut out = self.pairs(a, b, |pair, _| {
            let g = pair.field();
            pair.d.map(|d| -g * d)
        });
        // S_PP = c/F_P, so ∂S_PP = −S_PP ∂ ln F_P.
        let diagonal: Vec<f64> = (0..self.surface.len())
            .map(|p| -a[p] * b[p] * self.surface.self_interaction(p))
            .collect();
        add(&mut out, 1.0, &self.switched(&diagonal));
        out
    }

    /// `Σ_PQ a_P b_Q ∂D_PQ`.
    #[debug_requires(eq!(a.len(), self.surface.len()), "one value per point")]
    #[debug_requires(eq!(b.len(), self.surface.len()), "one value per point")]
    #[must_use]
    pub fn d(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        self.pairs(a, b, |pair, q| {
            double_layer_slope(pair, self.surface.normals[q])
        })
    }

    /// `Σ_P a_P ∂A_P`.
    #[debug_requires(eq!(a.len(), self.surface.len()), "one value per point")]
    #[must_use]
    pub fn area(&self, a: &[f64]) -> Vec<f64> {
        self.switched(&times(a, &self.surface.areas))
    }

    /// `aᵀ ∂K b` of `method` at `epsilon`, `matrices` this surface's.
    #[must_use]
    pub fn k(
        &self,
        matrices: &Matrices,
        method: Method,
        epsilon: f64,
        a: &[f64],
        b: &[f64],
    ) -> Vec<f64> {
        let mut out = self.s(a, b);
        let c = method.scaling(epsilon) / (2.0 * PI);
        match method {
            Method::CPcm | Method::Cosmo => {}
            Method::IefPcm => add(&mut out, -c, &self.das(matrices, a, b)),
            Method::SsVPe => {
                add(&mut out, -0.5 * c, &self.das(matrices, a, b));
                add(&mut out, -0.5 * c, &self.das(matrices, b, a));
            }
        }
        out
    }

    /// `aᵀ ∂R b` of `method` at `epsilon`, `matrices` this surface's: zero
    /// without a double layer.
    #[must_use]
    pub fn r(
        &self,
        matrices: &Matrices,
        method: Method,
        epsilon: f64,
        a: &[f64],
        b: &[f64],
    ) -> Vec<f64> {
        if !method.has_double_layer() {
            return vec![0.0; self.size];
        }
        let mut out = self.d(a, &times(&matrices.a, b));
        let left = apply(matrices.d.transpose(), a);
        add(&mut out, 1.0, &self.area(&times(&left, b)));
        let c = method.scaling(epsilon) / (2.0 * PI);
        out.iter_mut().for_each(|x| *x *= c);
        out
    }

    /// `aᵀ ∂(D A S) b`.
    fn das(&self, m: &Matrices, a: &[f64], b: &[f64]) -> Vec<f64> {
        let left = apply(m.d.transpose(), a);
        let right = apply(m.s.as_ref(), b);
        let mut out = self.d(a, &times(&m.a, &right));
        add(&mut out, 1.0, &self.area(&times(&left, &right)));
        add(&mut out, 1.0, &self.s(&times(&m.a, &left), b));
        out
    }

    /// `Σ_{P≠Q} a_P b_Q (∂/∂r_P)`, `gradient(pair, Q)` the element's
    /// derivative by `r_P`; its derivative by `r_Q` is the negative.
    fn pairs(&self, a: &[f64], b: &[f64], gradient: impl Fn(&Pair, usize) -> [f64; 3]) -> Vec<f64> {
        let surface = self.surface;
        let mut out = vec![0.0; self.size];
        for (p, a) in a.iter().enumerate() {
            for (q, b) in b.iter().enumerate() {
                let (i, j) = (surface.owners[p], surface.owners[q]);
                // One sphere's points keep their distances.
                if i == j {
                    continue;
                }
                let weight = a * b;
                let element = gradient(&Pair::new(surface, p, q), q);
                for k in 0..3 {
                    out[3 * i + k] += weight * element[k];
                    out[3 * j + k] -= weight * element[k];
                }
            }
        }
        out
    }

    /// `Σ_P a_P ∂ ln F_P`.
    fn switched(&self, a: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.size];
        for (a, row) in a.iter().zip(self.switching.chunks_exact(self.size)) {
            add(&mut out, *a, row);
        }
        out
    }
}

/// `g'(r)/r` of [`Pair::field`]'s `g`: `(4ζ³ exp(−ζ²r²)/√π − 3g)/r²`, so
/// `∇g` is this times `r_P − r_Q`.
pub(crate) fn field_slope(pair: &Pair) -> f64 {
    let zeta = pair.x / pair.r;
    let gauss = 2.0 * FRAC_2_SQRT_PI * zeta.powi(3) * (-pair.x * pair.x).exp();
    (gauss - 3.0 * pair.field()) / (pair.r * pair.r)
}

/// `∂D_PQ/∂r_P` of `D = g d·n`, `n` Q's normal.
pub(crate) fn double_layer_slope(pair: &Pair, n: [f64; 3]) -> [f64; 3] {
    let (g, slope) = (pair.field(), field_slope(pair) * pair.along(n));
    [0, 1, 2].map(|k| g * n[k] + slope * pair.d[k])
}

/// `out += scale x`.
pub(crate) fn add(out: &mut [f64], scale: f64, x: &[f64]) {
    out.iter_mut().zip(x).for_each(|(o, x)| *o += scale * x);
}

/// The elementwise product.
pub(crate) fn times(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a * b).collect()
}

/// `m x`.
pub(crate) fn apply(m: MatRef<'_, f64>, x: &[f64]) -> Vec<f64> {
    let y = m * MatRef::from_column_major_slice(x, x.len(), 1);
    y.col(0).iter().copied().collect()
}
