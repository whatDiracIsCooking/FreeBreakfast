//! The exchange-correlation response matrix of a trial density: at a fixed,
//! closed-shell ground-state D, the linear change of [`ks::vxc`](crate::ks::vxc)'s
//! matrix along a symmetric δD, PySCF's `numint.nr_rks_fxc_st` for a singlet,
//!
//! ```text
//! f[δD]_μν = d/dt V_μν[D + t δD] |_0
//!          = Σ_g w_g v2rho2_g δρ_g φ_μ φ_ν,      δρ_g = Σ_μν δD_μν φ_μ φ_ν,
//! ```
//!
//! for an LDA: `V_μν = Σ_g w_g vrho(ρ_g) φ_μ φ_ν`, and `ρ_g` is linear in D
//! ([`crate::ks`], [`crate::xc`]). The grid and the AOs are fixed: this is
//! the response of the density alone. It is the second derivative of the
//! quadrature's `E_xc`, so `⟨A, f[B]⟩ = ⟨B, f[A]⟩` to rounding.
//!
//! **What is held and what is evaluated again.**
//! [`KsKernel::new`](crate::ks_kernel::KsKernel::new) walks the grid once and
//! keeps the second partials at each point.
//! [`KsKernel::apply`](crate::ks_kernel::KsKernel::apply) evaluates each
//! chunk's AO block anew, as `ks::vxc` does at every build, so nothing held
//! grows with the points times `nao`; δρ and the contraction are `ks::vxc`'s
//! two products at δD.
//!
//! **Order and threads** are [`crate::ks`]'s: chunks of
//! [`CHUNK`](crate::ks_density::CHUNK) in parallel on the caller's rayon pool
//! a fixed group at a time, added in point order, so the result does not
//! depend on the thread count; the lower triangle alone is summed and
//! mirrored, so it is symmetric exactly.
//!
//! **As a CPHF kernel**, `δD -> δF` of [`fb_host_scf::cphf::Kernel`]:
//!
//! ```ignore
//! let kernel = KsKernel::new(&grid, &ao, &scf.density, functional)?;
//! let mut apply = |d: &[f64]| kernel.apply(d);
//! polarizability(&scf, &basis, Some(&mut apply), &options)?;
//! ```

use std::ops::Range;

use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use crate::ao::{Ao, components};
use crate::ks::{self, add_lower, order};
use crate::ks_density::{self, CHUNK, Density};
use crate::molecule::MolecularGrid;
use crate::xc::Functional;

/// The chunks [`KsKernel::apply`] runs in parallel before adding their
/// sums, so that it holds at most this many partial matrices.
const GROUP: usize = 64;

/// The exchange-correlation kernel of one functional at one ground-state
/// density, on one grid (module doc).
pub struct KsKernel<'a> {
    grid: &'a MolecularGrid,
    ao: &'a Ao<'a>,
    functional: Functional,
    /// `v2rho2` at each point.
    rho2: Vec<f64>,
}

impl<'a> KsKernel<'a> {
    /// The kernel of `functional` at `dm` (`nao × nao`, symmetric, either
    /// index order) on `grid`, `ao` the AOs of the basis `dm` is in.
    ///
    /// # Errors
    ///
    /// A GGA's or a hybrid's `functional` is unsupported, by name.
    ///
    /// # Panics
    ///
    /// If `dm` is not `nao × nao`.
    pub fn new(
        grid: &'a MolecularGrid,
        ao: &'a Ao<'a>,
        dm: &[f64],
        functional: Functional,
    ) -> Result<Self> {
        if order(functional) > 0 {
            return Err(Error::unsupported(format!(
                "fb_grid::ks_kernel: {functional:?} is a GGA, and only an LDA's kernel is written"
            )));
        }
        let density = ks_density::density(ao, dm, &grid.points, order(functional));
        let rho2 = (density.rho.par_iter())
            .map(|&rho| functional.eval2(rho, 0.0).1.v2rho2)
            .collect();
        Ok(Self {
            grid,
            ao,
            functional,
            rho2,
        })
    }

    /// `f[δD]` at `dd` (`nao × nao`, symmetric, either index order),
    /// `nao × nao`, symmetric exactly.
    ///
    /// # Panics
    ///
    /// If `dd` is not `nao × nao`.
    #[must_use]
    pub fn apply(&self, dd: &[f64]) -> Vec<f64> {
        let nao = self.ao.nao();
        assert_eq!(dd.len(), nao * nao, "dd is nao × nao");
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
                    |(values, phi_d), range| self.chunk(range.clone(), dd, values, phi_d),
                )
                .collect();
            for part in &parts {
                out.iter_mut().zip(part).for_each(|(s, p)| *s += p);
            }
        }
        ks::mirror(&mut out, nao);
        out
    }

    /// The points `range`'s contribution to `f[dd]`'s lower triangle,
    /// `values` and `phi_d` the worker's buffers, resized here.
    fn chunk(
        &self,
        range: Range<usize>,
        dd: &[f64],
        values: &mut Vec<f64>,
        phi_d: &mut Vec<f64>,
    ) -> Vec<f64> {
        let (n, nao, order) = (range.len(), self.ao.nao(), order(self.functional));
        values.resize(n * nao * components(order), 0.0);
        phi_d.resize(n * nao, 0.0);
        self.ao
            .eval_chunk(&self.grid.points[range.clone()], order, values);
        let change = ks_density::chunk(values, n, nao, order, dd, phi_d);
        let wv = self.potential(range, &change);
        // B into φ δD's buffer, which δρ no longer needs.
        let b = phi_d;
        let phi = &values[..n * nao];
        for (b, phi) in b.chunks_exact_mut(n).zip(phi.chunks_exact(n)) {
            for ((b, phi), wv) in b.iter_mut().zip(phi).zip(&wv) {
                *b = wv * phi;
            }
        }
        let mut v = vec![0.0; nao * nao];
        add_lower(phi, b, n, nao, &mut v);
        v
    }

    /// The change of `w vrho` at the points `range`, from `change`, theirs
    /// of the density.
    fn potential(&self, range: Range<usize>, change: &Density) -> Vec<f64> {
        (range.zip(&change.rho))
            .map(|(g, d)| self.grid.weights[g] * (self.rho2[g] * d))
            .collect()
    }
}
