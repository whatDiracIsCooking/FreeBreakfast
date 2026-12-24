//! The kernel's derivative by the density, the third functional derivative of
//! the quadrature's E_xc along two symmetric trial densities:
//!
//! ```text
//! g[X, Y]_μν = d/dt f_{D + t X}[Y]_μν |_0 = Σ_g w_g v3rho3_g ρ_X ρ_Y φ_μ φ_ν
//! ```
//!
//! for an LDA, ρ_X and ρ_Y the densities of X and Y. It is symmetric in X and Y. The grid and the AOs are fixed, as [`KsKernel::apply`]'s, and so
//! are the chunks and their order. The third partials are evaluated at each
//! call from the ground state's density, which the kernel holds: a few
//! logarithms and exponentials a point beside `nao²` products.

use std::ops::Range;

use rayon::prelude::*;

use super::{GROUP, KsKernel, add_potential};
use crate::ao::components;
use crate::ks::{self, order};
use crate::ks_density::{self, CHUNK, Density};

impl KsKernel<'_> {
    /// `g[X, Y]` at `x` and `y` (each `nao × nao`, symmetric, either index
    /// order), `nao × nao`, symmetric exactly: the change of
    /// [`KsKernel::apply`]`(y)` as D changes along `x`.
    ///
    /// # Panics
    ///
    /// If the functional is not an LDA, or `x` or `y` is not `nao × nao`.
    #[must_use]
    pub fn apply2(&self, x: &[f64], y: &[f64]) -> Vec<f64> {
        let nao = self.ao.nao();
        assert_eq!(
            order(self.functional),
            0,
            "KsKernel::apply2 takes an LDA, not {:?}",
            self.functional
        );
        assert_eq!(x.len(), nao * nao, "x is nao × nao");
        assert_eq!(y.len(), nao * nao, "y is nao × nao");
        let points = self.grid.points.len();
        let ranges: Vec<Range<usize>> = (0..points)
            .step_by(CHUNK)
            .map(|start| start..(start + CHUNK).min(points))
            .collect();
        let mut out = vec![0.0; nao * nao];
        for group in ranges.chunks(GROUP) {
            let parts: Vec<Vec<f64>> = group
                .par_iter()
                .map_init(
                    || (Vec::new(), Vec::new()),
                    |(values, phi_d), range| self.chunk2(range.clone(), [x, y], values, phi_d),
                )
                .collect();
            for part in &parts {
                out.iter_mut().zip(part).for_each(|(s, p)| *s += p);
            }
        }
        ks::mirror(&mut out, nao);
        out
    }

    /// The points `range`'s contribution to `g[x, y]`'s lower triangle, as
    /// [`KsKernel::apply`]'s chunk.
    fn chunk2(
        &self,
        range: Range<usize>,
        xy: [&[f64]; 2],
        values: &mut Vec<f64>,
        phi_d: &mut Vec<f64>,
    ) -> Vec<f64> {
        let (n, nao, order) = (range.len(), self.ao.nao(), order(self.functional));
        values.resize(n * nao * components(order), 0.0);
        phi_d.resize(n * nao, 0.0);
        self.ao
            .eval_chunk(&self.grid.points[range.clone()], order, values);
        let changes = xy.map(|d| ks_density::chunk(values, n, nao, order, d, phi_d));
        let wv = self.potential2(range, &changes);
        let mut v = vec![0.0; nao * nao];
        add_potential(values, n, nao, &wv, &[], phi_d, &mut v);
        v
    }

    /// `w` times the second change of `vrho` along the two density changes, at
    /// the points `range`. The weight multiplies last, as in
    /// [`KsKernel::apply`]: a third partial near the largest f64 meets two
    /// changes as small, and each of them a factor of it in turn.
    fn potential2(&self, range: Range<usize>, [x, y]: &[Density; 2]) -> Vec<f64> {
        (range.zip(x.rho.iter().zip(&y.rho)))
            .map(|(g, (x, y))| {
                let third = self.functional.eval3(self.rho[g], 0.0).2;
                self.grid.weights[g] * (third.v3rho3 * x * y)
            })
            .collect()
    }
}
