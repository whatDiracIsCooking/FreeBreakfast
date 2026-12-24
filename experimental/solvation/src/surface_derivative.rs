//! The nuclear derivatives of S, D, A, K and R applied to a vector (#5911):
//! `surface_gradient` with its left side open, which a second derivative of
//! `G` contracts later. `pyscf.solvent.hessian.pcm`'s `get_dS_dot_q`,
//! `get_dD_dot_q`, `get_dDT_dot_q` and `get_dA_dot_q`, without its
//! derivative arrays.
//!
//! Every result is `3 natoms` vectors of one value per point, one after the
//! other: element `c n + P` for the coordinate `c = 3 A + k`. So
//! `chunks_exact(n)` is one vector a coordinate, and the whole is a
//! column-major `n × 3 natoms` matrix. What moves is `surface_gradient`'s.

use std::f64::consts::PI;

use contracts::debug_requires;
use faer::MatRef;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_core::error_handling::Result;

use crate::matrices::{Matrices, Method, Pair};
use crate::surface::{Options, Surface, log_switching_gradient};
use crate::surface_gradient::{add, apply, double_layer_slope, times};

/// The derivatives of one surface's matrices, applied to vectors.
#[derive(Clone, Debug)]
pub struct SurfaceDerivative<'a> {
    surface: &'a Surface,
    /// `∂ ln F_P/∂R`, laid out as every result is.
    switching: Vec<f64>,
}

impl<'a> SurfaceDerivative<'a> {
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
    ) -> Result<SurfaceDerivative<'a>> {
        let by_point = log_switching_gradient(molecule, surface, options)?;
        let (n, size) = (surface.len(), 3 * molecule.atoms().len());
        let mut switching = vec![0.0; by_point.len()];
        for (p, row) in by_point.chunks_exact(size).enumerate() {
            for (c, value) in row.iter().enumerate() {
                switching[c * n + p] = *value;
            }
        }
        Ok(SurfaceDerivative { surface, switching })
    }

    /// `(∂S) b`; S is symmetric, so also `(∂S)ᵀ b`.
    #[debug_requires(eq!(b.len(), self.surface.len()), "one value per point")]
    #[must_use]
    pub fn s(&self, b: &[f64]) -> Vec<f64> {
        let mut out = self.pairs(b, |p, q| {
            let pair = Pair::new(self.surface, p, q);
            let g = pair.field();
            pair.d.map(|d| -g * d)
        });
        // S_PP = c/F_P, so ∂S_PP = −S_PP ∂ ln F_P.
        let diagonal: Vec<f64> = (0..self.surface.len())
            .map(|p| -b[p] * self.surface.self_interaction(p))
            .collect();
        add(&mut out, 1.0, &scaled(&self.switching, &diagonal));
        out
    }

    /// `(∂D) b`.
    #[debug_requires(eq!(b.len(), self.surface.len()), "one value per point")]
    #[must_use]
    pub fn d(&self, b: &[f64]) -> Vec<f64> {
        self.pairs(b, |p, q| {
            double_layer_slope(&Pair::new(self.surface, p, q), self.surface.normals[q])
        })
    }

    /// `(∂D)ᵀ b`.
    #[debug_requires(eq!(b.len(), self.surface.len()), "one value per point")]
    #[must_use]
    pub fn d_transpose(&self, b: &[f64]) -> Vec<f64> {
        // Row P of Dᵀ is D_QP, and its derivative by r_P is minus r_Q's.
        self.pairs(b, |p, q| {
            double_layer_slope(&Pair::new(self.surface, q, p), self.surface.normals[p]).map(|x| -x)
        })
    }

    /// `∂A`, the diagonal.
    #[must_use]
    pub fn area(&self) -> Vec<f64> {
        scaled(&self.switching, &self.surface.areas)
    }

    /// `(∂K) b` of `method` at `epsilon`, `matrices` this surface's.
    #[must_use]
    pub fn k(&self, matrices: &Matrices, method: Method, epsilon: f64, b: &[f64]) -> Vec<f64> {
        let mut out = self.s(b);
        let c = method.scaling(epsilon) / (2.0 * PI);
        match method {
            Method::CPcm | Method::Cosmo => {}
            Method::IefPcm => add(&mut out, -c, &self.das(matrices, b)),
            Method::SsVPe => {
                add(&mut out, -0.5 * c, &self.das(matrices, b));
                add(&mut out, -0.5 * c, &self.das_transpose(matrices, b));
            }
        }
        out
    }

    /// `(∂K)ᵀ b`: [`SurfaceDerivative::k`] but for IEF-PCM, whose K alone is
    /// not symmetric.
    #[must_use]
    pub fn k_transpose(
        &self,
        matrices: &Matrices,
        method: Method,
        epsilon: f64,
        b: &[f64],
    ) -> Vec<f64> {
        if method != Method::IefPcm {
            return self.k(matrices, method, epsilon, b);
        }
        let mut out = self.s(b);
        let c = method.scaling(epsilon) / (2.0 * PI);
        add(&mut out, -c, &self.das_transpose(matrices, b));
        out
    }

    /// `(∂R) b` of `method` at `epsilon`, `matrices` this surface's: zero
    /// without a double layer.
    #[must_use]
    pub fn r(&self, matrices: &Matrices, method: Method, epsilon: f64, b: &[f64]) -> Vec<f64> {
        if !method.has_double_layer() {
            return vec![0.0; self.switching.len()];
        }
        let mut out = self.d(&times(&matrices.a, b));
        add(
            &mut out,
            1.0,
            &product(matrices.d.as_ref(), &scaled(&self.area(), b)),
        );
        let c = method.scaling(epsilon) / (2.0 * PI);
        out.iter_mut().for_each(|x| *x *= c);
        out
    }

    /// `(∂R)ᵀ b`, as [`SurfaceDerivative::r`].
    #[must_use]
    pub fn r_transpose(
        &self,
        matrices: &Matrices,
        method: Method,
        epsilon: f64,
        b: &[f64],
    ) -> Vec<f64> {
        if !method.has_double_layer() {
            return vec![0.0; self.switching.len()];
        }
        let mut out = self.area_times_d_transpose(matrices, b);
        let c = method.scaling(epsilon) / (2.0 * PI);
        out.iter_mut().for_each(|x| *x *= c);
        out
    }

    /// `∂(D A S) b`.
    fn das(&self, m: &Matrices, b: &[f64]) -> Vec<f64> {
        let right = apply(m.s.as_ref(), b);
        let mut inner = scaled(&self.s(b), &m.a);
        add(&mut inner, 1.0, &scaled(&self.area(), &right));
        let mut out = self.d(&times(&m.a, &right));
        add(&mut out, 1.0, &product(m.d.as_ref(), &inner));
        out
    }

    /// `∂(S A Dᵀ) b`.
    fn das_transpose(&self, m: &Matrices, b: &[f64]) -> Vec<f64> {
        let left = apply(m.d.transpose(), b);
        let mut out = self.s(&times(&m.a, &left));
        let inner = self.area_times_d_transpose(m, b);
        add(&mut out, 1.0, &product(m.s.as_ref(), &inner));
        out
    }

    /// `∂(A Dᵀ) b`.
    fn area_times_d_transpose(&self, m: &Matrices, b: &[f64]) -> Vec<f64> {
        let mut out = scaled(&self.d_transpose(b), &m.a);
        add(
            &mut out,
            1.0,
            &scaled(&self.area(), &apply(m.d.transpose(), b)),
        );
        out
    }

    /// `Σ_{Q≠P} b_Q (∂M_PQ)`, `gradient(P, Q)` the element's derivative by
    /// `r_P`; its derivative by `r_Q` is the negative.
    fn pairs(&self, b: &[f64], gradient: impl Fn(usize, usize) -> [f64; 3]) -> Vec<f64> {
        let (surface, n) = (self.surface, self.surface.len());
        let mut out = vec![0.0; self.switching.len()];
        for p in 0..n {
            for (q, b) in b.iter().enumerate() {
                let (i, j) = (surface.owners[p], surface.owners[q]);
                // One sphere's points keep their distances.
                if i == j {
                    continue;
                }
                let element = gradient(p, q);
                for k in 0..3 {
                    out[(3 * i + k) * n + p] += b * element[k];
                    out[(3 * j + k) * n + p] -= b * element[k];
                }
            }
        }
        out
    }
}

/// Each coordinate's vector of `x` times `weights`, elementwise.
pub(crate) fn scaled(x: &[f64], weights: &[f64]) -> Vec<f64> {
    let vectors = x.chunks_exact(weights.len());
    vectors.flat_map(|x| times(x, weights)).collect()
}

/// `m` applied to each coordinate's vector of `x`.
fn product(m: MatRef<'_, f64>, x: &[f64]) -> Vec<f64> {
    let n = m.ncols();
    let y = m * MatRef::from_column_major_slice(x, n, x.len() / n);
    y.col_iter().flat_map(|y| y.iter().copied()).collect()
}
