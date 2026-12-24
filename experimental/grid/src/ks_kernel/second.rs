//! The kernel's derivative by the density, the third functional derivative of
//! the quadrature's E_xc along two symmetric trial densities:
//!
//! ```text
//! g[X, Y]_μν = d/dt f_{D + t X}[Y]_μν |_0 = Σ_g w_g v3rho3_g ρ_X ρ_Y φ_μ φ_ν
//! ```
//!
//! for an LDA, ρ_X and ρ_Y the densities of X and Y. For a GGA it is
//! [`crate::ks_kernel`]'s contraction, `δvrho φ_μ φ_ν + δu · ∇(φ_μ φ_ν)`, of the
//! second changes, `vrho`'s and `u = 2 vsigma ∇ρ`'s own product rule: with
//! `σ_X = 2 ∇ρ · ∇ρ_X` and `σ_XY = 2 ∇ρ_X · ∇ρ_Y`, the change of `σ_Y`,
//!
//! ```text
//! vrho[X, Y]   = v3rho3 ρ_X ρ_Y + v3rho2sigma (ρ_X σ_Y + σ_X ρ_Y) + v3rhosigma2 σ_X σ_Y
//!              + v2rhosigma σ_XY,
//! vsigma[X, Y] = v3rho2sigma ρ_X ρ_Y + v3rhosigma2 (ρ_X σ_Y + σ_X ρ_Y) + v3sigma3 σ_X σ_Y
//!              + v2sigma2 σ_XY,
//! u[X, Y]      = 2 ( vsigma[X, Y] ∇ρ + vsigma[X] ∇ρ_Y + vsigma[Y] ∇ρ_X ).
//! ```
//!
//! It is symmetric in X and Y. The grid and the AOs are fixed, as
//! [`KsKernel::apply`]'s, and so are the chunks, their order and the AOs
//! [`KsKernel::masked`] keeps in each, which do not depend on D: under a
//! cutoff this is the masked kernel's derivative. The third partials are
//! evaluated at each call from the ground state's density, which the kernel holds: a few
//! logarithms and exponentials a point beside `nao²` products.

use std::ops::Range;

use rayon::prelude::*;

use super::{GROUP, Gga, KsKernel, add_potential};
use crate::ks;
use crate::ks_density::{self, Blocks, CHUNK, Density, Kept};
use crate::xc::Xc3;

impl KsKernel<'_> {
    /// `g[X, Y]` at `x` and `y` (each `nao × nao`, symmetric, either index
    /// order), `nao × nao`, symmetric exactly: the change of
    /// [`KsKernel::apply`]`(y)` as D changes along `x`.
    ///
    /// # Panics
    ///
    /// If `x` or `y` is not `nao × nao`.
    #[must_use]
    pub fn apply2(&self, x: &[f64], y: &[f64]) -> Vec<f64> {
        let nao = self.ao.nao();
        assert_eq!(x.len(), nao * nao, "x is nao × nao");
        assert_eq!(y.len(), nao * nao, "y is nao × nao");
        let points = self.grid.points.len();
        let ranges: Vec<Range<usize>> = (0..points)
            .step_by(CHUNK)
            .map(|start| start..(start + CHUNK).min(points))
            .collect();
        // A GGA's arms by what is held, not by the functional
        // (`ks_kernel/tests.rs` takes an LDA through them).
        let blocks = Blocks::new(self.ao, usize::from(!self.gga.is_empty()), self.cutoff);
        let mut out = vec![0.0; nao * nao];
        for group in ranges.chunks(GROUP) {
            let parts: Vec<(Kept, Vec<f64>)> = group
                .par_iter()
                .map_init(
                    || (Vec::new(), Vec::new(), Vec::new()),
                    |(values, phi_d, sub), range| {
                        self.chunk2(&blocks, range.clone(), [x, y], values, phi_d, sub)
                    },
                )
                .collect();
            for (kept, part) in &parts {
                kept.scatter_lower(part, &mut out);
            }
        }
        ks::mirror(&mut out, nao);
        out
    }

    /// The points `range`'s contribution to `g[x, y]`'s lower triangle, as
    /// [`KsKernel::apply`]'s chunk.
    fn chunk2(
        &self,
        blocks: &Blocks<'_>,
        range: Range<usize>,
        xy: [&[f64]; 2],
        values: &mut Vec<f64>,
        phi_d: &mut Vec<f64>,
        sub: &mut Vec<f64>,
    ) -> (Kept, Vec<f64>) {
        let kept = blocks.eval(&self.grid.points[range.clone()], values);
        let (n, nao) = (range.len(), kept.len());
        let order = usize::from(!self.gga.is_empty());
        phi_d.resize(n * nao, 0.0);
        let changes =
            xy.map(|d| ks_density::chunk(values, n, nao, order, kept.restrict(d, sub), phi_d));
        let (wv, wu) = self.potential2(range, &changes);
        let mut v = vec![0.0; nao * nao];
        add_potential(values, n, nao, &wv, &wu, phi_d, &mut v);
        (kept, v)
    }

    /// `w` times the second changes of `vrho` and of `u` (empty for an LDA)
    /// along the two density changes, at the points `range`. The weight
    /// multiplies last, as in [`KsKernel::apply`]: a third partial near the
    /// largest f64 meets two changes as small, and each of them a factor of it
    /// in turn.
    fn potential2(&self, range: Range<usize>, [x, y]: &[Density; 2]) -> (Vec<f64>, Vec<[f64; 3]>) {
        let (mut wv, mut wu) = (Vec::with_capacity(x.rho.len()), Vec::new());
        for (p, g) in range.enumerate() {
            let w = self.grid.weights[g];
            if let Some(q) = self.gga.get(g) {
                let third = self.functional.eval3(self.rho[g], dot(q.grad, q.grad)).2;
                let (v, u) = q.change2(&third, (x.rho[p], x.grad[p]), (y.rho[p], y.grad[p]));
                wv.push(w * v);
                wu.push(u.map(|u| w * u));
            } else {
                let third = self.functional.eval3(self.rho[g], 0.0).2;
                wv.push(w * (third.v3rho3 * x.rho[p] * y.rho[p]));
            }
        }
        (wv, wu)
    }
}

fn dot(x: [f64; 3], y: [f64; 3]) -> f64 {
    x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
}

impl Gga {
    /// The second changes of `vrho` and of `u` along two changes `(δρ, δ∇ρ)`
    /// (module doc), `third` the point's third partials.
    pub(crate) fn change2(
        &self,
        third: &Xc3,
        (x, grad_x): (f64, [f64; 3]),
        (y, grad_y): (f64, [f64; 3]),
    ) -> (f64, [f64; 3]) {
        let (sx, sy) = (2.0 * dot(self.grad, grad_x), 2.0 * dot(self.grad, grad_y));
        let sxy = 2.0 * dot(grad_x, grad_y);
        // A third partial's two factors in turn, never their product.
        let v = third.v3rho3 * x * y
            + (third.v3rho2sigma * x * sy + third.v3rho2sigma * y * sx)
            + third.v3rhosigma2 * sx * sy
            + self.v2rhosigma * sxy;
        let s = third.v3rho2sigma * x * y
            + (third.v3rhosigma2 * x * sy + third.v3rhosigma2 * y * sx)
            + third.v3sigma3 * sx * sy
            + self.v2sigma2 * sxy;
        let along = |r: f64, s: f64| self.v2rhosigma * r + self.v2sigma2 * s;
        let (vx, vy) = (along(x, sx), along(y, sy));
        let u = [0, 1, 2].map(|k| 2.0 * (s * self.grad[k] + (vx * grad_y[k] + vy * grad_x[k])));
        (v, u)
    }
}
