//! S, D, K and R applied to a vector with nothing stored (#5905): the
//! elements of [`Matrices`](crate::matrices::Matrices), each computed from
//! the points' arrays where it is used. Every product is one or two passes
//! over the `n²` pairs on the rayon pool and holds a few vectors of length
//! `n`.
//!
//! With `X = c D A`, `c = f/(2π)`, the README's `K` and `R` factor, and it
//! is the factors that are applied:
//!
//! ```text
//! IEF-PCM   K = (1 − X) S              Kᵀ = S (1 − Xᵀ)
//! SS(V)PE   K = ½ [(1 − X) S + S (1 − Xᵀ)]
//! both      R = f/(2π) D A − f         Rᵀ = f/(2π) A Dᵀ − f
//! ```
//!
//! A row is summed by one thread, so a product does not depend on how many
//! there are.

use std::f64::consts::{FRAC_2_PI, PI};

use contracts::debug_requires;
use fb_core::{eq, lt};
use libm::erf;
use rayon::prelude::*;

use crate::matrices::{Method, Pair};
use crate::surface::Surface;

/// The equations `K q = R v` of one surface, method and dielectric
/// constant, as products with vectors.
#[derive(Clone, Copy, Debug)]
pub struct Operator<'a> {
    surface: &'a Surface,
    method: Method,
    /// `f(ε)`.
    scaling: f64,
}

impl<'a> Operator<'a> {
    /// The operator of `method` on `surface` at the dielectric constant
    /// `epsilon`; computes nothing.
    #[debug_requires(lt!(0.0, epsilon), "the dielectric constant is positive")]
    #[must_use]
    pub fn new(surface: &'a Surface, method: Method, epsilon: f64) -> Operator<'a> {
        Operator {
            surface,
            method,
            scaling: method.scaling(epsilon),
        }
    }

    /// The surface's point count, every vector's length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.surface.len()
    }

    /// Whether the surface has no point.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.surface.is_empty()
    }

    /// Whether `K` is symmetric positive definite whatever the surface: it
    /// is `S`, C-PCM's and COSMO's. SS(V)PE's is symmetric, but `D A S`
    /// carries no sign.
    #[must_use]
    pub fn is_positive_definite(&self) -> bool {
        !self.method.has_double_layer()
    }

    /// `S x`.
    #[debug_requires(eq!(x.len(), self.len()), "one value per surface point")]
    #[must_use]
    pub fn s(&self, x: &[f64]) -> Vec<f64> {
        self.rows(
            |p| self.surface.self_interaction(p) * x[p],
            |pair, _, q| coulomb(pair) * x[q],
        )
    }

    /// `D x`.
    #[debug_requires(eq!(x.len(), self.len()), "one value per surface point")]
    #[must_use]
    pub fn d(&self, x: &[f64]) -> Vec<f64> {
        self.rows(
            |p| self.double_layer_self(p) * x[p],
            |pair, _, q| self.double_layer(pair, q) * x[q],
        )
    }

    /// `Dᵀ x`.
    #[debug_requires(eq!(x.len(), self.len()), "one value per surface point")]
    #[must_use]
    pub fn d_transpose(&self, x: &[f64]) -> Vec<f64> {
        self.rows(
            |p| self.double_layer_self(p) * x[p],
            |pair, p, q| self.double_layer_transposed(pair, p) * x[q],
        )
    }

    /// `K x`.
    #[debug_requires(eq!(x.len(), self.len()), "one value per surface point")]
    #[must_use]
    pub fn k(&self, x: &[f64]) -> Vec<f64> {
        match self.method {
            Method::CPcm | Method::Cosmo => self.s(x),
            Method::IefPcm => {
                let sx = self.s(x);
                let dasx = self.d(&self.weighted(&sx));
                add_scaled(sx, -self.scaling / (2.0 * PI), &dasx)
            }
            Method::SsVPe => {
                // S (x − c A Dᵀ x) − c D (A S x), c = f/(4π): S x and Dᵀ x in
                // one pass, the two products of them in a second.
                let c = self.scaling / (4.0 * PI);
                let s = |p| self.surface.self_interaction(p);
                let d = |p| self.double_layer_self(p);
                let first = self.rows(
                    |p| [s(p) * x[p], d(p) * x[p]],
                    |pair, p, q| {
                        [
                            coulomb(pair) * x[q],
                            self.double_layer_transposed(pair, p) * x[q],
                        ]
                    },
                );
                let (sx, dtx): (Vec<f64>, Vec<f64>) = first.iter().map(|[s, d]| (*s, *d)).unzip();
                let a = add_scaled(x.to_vec(), -c, &self.weighted(&dtx));
                let b: Vec<f64> = self.weighted(&sx).iter().map(|b| -c * b).collect();
                self.rows(
                    |p| s(p) * a[p] + d(p) * b[p],
                    |pair, _, q| coulomb(pair) * a[q] + self.double_layer(pair, q) * b[q],
                )
            }
        }
    }

    /// `Kᵀ x`; `K x` but for IEF-PCM.
    #[debug_requires(eq!(x.len(), self.len()), "one value per surface point")]
    #[must_use]
    pub fn k_transpose(&self, x: &[f64]) -> Vec<f64> {
        if self.method != Method::IefPcm {
            return self.k(x);
        }
        let adx = self.weighted(&self.d_transpose(x));
        self.s(&add_scaled(x.to_vec(), -self.scaling / (2.0 * PI), &adx))
    }

    /// `R x`.
    #[debug_requires(eq!(x.len(), self.len()), "one value per surface point")]
    #[must_use]
    pub fn r(&self, x: &[f64]) -> Vec<f64> {
        let fx = x.iter().map(|x| -self.scaling * x).collect();
        if !self.method.has_double_layer() {
            return fx;
        }
        let dax = self.d(&self.weighted(x));
        add_scaled(fx, self.scaling / (2.0 * PI), &dax)
    }

    /// `Rᵀ x`.
    #[debug_requires(eq!(x.len(), self.len()), "one value per surface point")]
    #[must_use]
    pub fn r_transpose(&self, x: &[f64]) -> Vec<f64> {
        let fx = x.iter().map(|x| -self.scaling * x).collect();
        if !self.method.has_double_layer() {
            return fx;
        }
        let adx = self.weighted(&self.d_transpose(x));
        add_scaled(fx, self.scaling / (2.0 * PI), &adx)
    }

    /// `K`'s diagonal, `S_PP − f/(2π) Σ_Q D_PQ A_Q S_QP` where there is a
    /// double layer: SS(V)PE's symmetrization leaves it IEF-PCM's.
    #[must_use]
    pub fn k_diagonal(&self) -> Vec<f64> {
        let s = |p| self.surface.self_interaction(p);
        if !self.method.has_double_layer() {
            return (0..self.len()).map(s).collect();
        }
        let areas = &self.surface.areas;
        let das = self.rows(
            |p| self.double_layer_self(p) * areas[p] * s(p),
            |pair, _, q| self.double_layer(pair, q) * areas[q] * coulomb(pair),
        );
        let diagonal = (0..self.len()).map(s).collect();
        add_scaled(diagonal, -self.scaling / (2.0 * PI), &das)
    }

    /// The row sums of a matrix's terms: `own(p)` the diagonal's,
    /// `term(pair, p, q)` the others'.
    fn rows<T: Terms>(
        &self,
        own: impl Fn(usize) -> T + Sync,
        term: impl Fn(&Pair, usize, usize) -> T + Sync,
    ) -> Vec<T> {
        let n = self.len();
        (0..n)
            .into_par_iter()
            .map(|p| {
                let mut sum = T::ZERO;
                for q in 0..n {
                    sum.add(if p == q {
                        own(p)
                    } else {
                        term(&Pair::new(self.surface, p, q), p, q)
                    });
                }
                sum
            })
            .collect()
    }

    /// `D_PP`.
    fn double_layer_self(&self, p: usize) -> f64 {
        -self.surface.zetas[p] * FRAC_2_PI.sqrt() / (2.0 * self.surface.radii[p])
    }

    /// `D_PQ` off the diagonal.
    fn double_layer(&self, pair: &Pair, q: usize) -> f64 {
        pair.field() * pair.along(self.surface.normals[q])
    }

    /// `D_QP` off the diagonal, from the pair `(P, Q)`.
    fn double_layer_transposed(&self, pair: &Pair, p: usize) -> f64 {
        -pair.field() * pair.along(self.surface.normals[p])
    }

    /// `A x`.
    fn weighted(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .zip(&self.surface.areas)
            .map(|(x, a)| x * a)
            .collect()
    }
}

/// What a pass over the pairs sums: one matrix's terms, or two's at once.
trait Terms: Send {
    const ZERO: Self;
    fn add(&mut self, term: Self);
}

impl Terms for f64 {
    const ZERO: f64 = 0.0;
    fn add(&mut self, term: f64) {
        *self += term;
    }
}

impl Terms for [f64; 2] {
    const ZERO: [f64; 2] = [0.0; 2];
    fn add(&mut self, term: [f64; 2]) {
        self[0] += term[0];
        self[1] += term[1];
    }
}

/// `S_PQ` off the diagonal.
fn coulomb(pair: &Pair) -> f64 {
    erf(pair.x) / pair.r
}

/// `x + c y`.
fn add_scaled(mut x: Vec<f64>, c: f64, y: &[f64]) -> Vec<f64> {
    for (x, y) in x.iter_mut().zip(y) {
        *x += c * y;
    }
    x
}
