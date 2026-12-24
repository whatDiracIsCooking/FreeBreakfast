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
//! ([`crate::ks`], [`crate::xc`]). A GGA's V, with `u = 2 vsigma ∇ρ`, is
//! `Σ_g w_g [ vrho φ_μ φ_ν + u · ∇(φ_μ φ_ν) ]`, so
//!
//! ```text
//! f[δD]_μν = Σ_g w_g [ δvrho φ_μ φ_ν + δu · (∇φ_μ φ_ν + φ_μ ∇φ_ν) ],
//! δσ      = 2 ∇ρ · δ∇ρ,
//! δvrho   = v2rho2 δρ + v2rhosigma δσ,
//! δvsigma = v2rhosigma δρ + v2sigma2 δσ,
//! δu      = 2 δvsigma ∇ρ + 2 vsigma δ∇ρ,
//! ```
//!
//! `δ∇ρ` that of δD, as ∇ρ is linear in D too; δσ is the linear change
//! alone. It is contracted as `ks::vxc` contracts V, `φᵀB + Bᵀφ` with
//! `B_pν = ½ w δvrho φ_ν + w δu · ∇φ_ν`. A hybrid's is its semilocal part's;
//! its exact exchange is the caller's.
//!
//! The grid and the AOs are fixed: this is
//! the response of the density alone. It is the second derivative of the
//! quadrature's `E_xc`, so `⟨A, f[B]⟩ = ⟨B, f[A]⟩` to rounding.
//!
//! **What is held and what is evaluated again.**
//! [`KsKernel::new`](crate::ks_kernel::KsKernel::new) walks the grid once and
//! keeps the second partials at each point, and for a GGA `vsigma` and ∇ρ:
//! ρ with them, two values a point for an LDA and eight for a GGA.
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
//! **Over the surviving AOs.** [`KsKernel::masked`](crate::ks_kernel::KsKernel::masked)
//! takes `ks::vxc_masked`'s cutoff: the ground state's density and both of
//! `apply`'s products run over each chunk's surviving AOs
//! ([`crate::ks_density`], "The surviving AOs"). The same AOs make δρ and
//! take the contraction, so the masked f is a symmetric form as the dense
//! one is.
//!
//! **Its derivative by the density**, `d/dt f_{D + t X}[Y]`, is
//! [`KsKernel::apply2`](crate::ks_kernel::KsKernel::apply2), in
//! `ks_kernel/second.rs`.
//!
//! **Its nuclear derivatives**, the grid and the AOs moving, are in
//! `ks_kernel/nuclear.rs`: [`gradient`](crate::ks_kernel::gradient), of
//! `⟨X, f[Y]⟩`, and in `ks_kernel/derivative.rs`:
//! [`derivative`](crate::ks_kernel::derivative), of the matrix `f[X]` along one
//! direction.
//!
//! **As a CPHF kernel**, `δD -> δF` of [`fb_host_scf::cphf::Kernel`]:
//!
//! ```ignore
//! let kernel = KsKernel::new(&grid, &ao, &scf.density, functional);
//! let mut apply = |d: &[f64]| kernel.apply(d);
//! polarizability(&scf, &basis, Some(&mut apply), &options)?;
//! ```

use std::ops::Range;

use rayon::prelude::*;

use crate::ao::Ao;
use crate::ks::{self, add_lower, order};
use crate::ks_density::{self, Blocks, CHUNK, Density, Kept};
use crate::molecule::MolecularGrid;
use crate::xc::{Functional, Xc2};

mod derivative;
mod nuclear;
mod second;
#[cfg(test)]
mod tests;

pub use derivative::derivative;
pub use nuclear::{gradient, gradient_terms};

/// The chunks [`KsKernel::apply`] runs in parallel before adding their
/// sums, so that it holds at most this many partial matrices.
const GROUP: usize = 64;

/// The exchange-correlation kernel of one functional at one ground-state
/// density, on one grid (module doc).
pub struct KsKernel<'a> {
    grid: &'a MolecularGrid,
    ao: &'a Ao<'a>,
    /// [`KsKernel::masked`]'s.
    cutoff: Option<f64>,
    functional: Functional,
    /// ρ at each point, for the third partials.
    rho: Vec<f64>,
    /// `v2rho2` at each point.
    rho2: Vec<f64>,
    /// What a GGA takes beside it at each point; empty for an LDA.
    gga: Vec<Gga>,
}

/// One point's ground state, as a GGA's kernel takes it beside `v2rho2`.
pub(crate) struct Gga {
    pub(crate) vsigma: f64,
    pub(crate) v2rhosigma: f64,
    pub(crate) v2sigma2: f64,
    pub(crate) grad: [f64; 3],
}

impl Gga {
    /// The changes of `vrho` and of `u = 2 vsigma ∇ρ` that those of ρ and
    /// ∇ρ make (module doc), `v2rho2` the point's.
    pub(crate) fn change(&self, v2rho2: f64, d_rho: f64, d_grad: [f64; 3]) -> (f64, [f64; 3]) {
        let d_sigma = 2.0 * (0..3).map(|k| self.grad[k] * d_grad[k]).sum::<f64>();
        let d_vrho = v2rho2 * d_rho + self.v2rhosigma * d_sigma;
        let d_vsigma = self.v2rhosigma * d_rho + self.v2sigma2 * d_sigma;
        let d_u = [0, 1, 2].map(|k| 2.0 * (d_vsigma * self.grad[k] + self.vsigma * d_grad[k]));
        (d_vrho, d_u)
    }
}

impl<'a> KsKernel<'a> {
    /// The kernel of `functional` at `dm` (`nao × nao`, symmetric, either
    /// index order) on `grid`, `ao` the AOs of the basis `dm` is in.
    ///
    /// # Panics
    ///
    /// If `dm` is not `nao × nao`.
    pub fn new(
        grid: &'a MolecularGrid,
        ao: &'a Ao<'a>,
        dm: &[f64],
        functional: Functional,
    ) -> Self {
        Self::masked(grid, ao, dm, functional, None)
    }

    /// [`new`](Self::new) with each chunk's work, here and in every
    /// [`apply`](Self::apply) and [`apply2`](Self::apply2), over the AOs whose values, and for a GGA
    /// first derivatives, can exceed `cutoff` in it ([`Ao::screen`]); at
    /// `None` over every AO, [`new`](Self::new) itself.
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new), or if `cutoff` is not positive.
    pub fn masked(
        grid: &'a MolecularGrid,
        ao: &'a Ao<'a>,
        dm: &[f64],
        functional: Functional,
        cutoff: Option<f64>,
    ) -> Self {
        let order = order(functional);
        let gga = order > 0;
        let density = ks_density::density_masked(ao, dm, &grid.points, order, cutoff);
        let point = |p: usize| -> (f64, Option<Gga>) {
            let sigma = if gga { density.sigma[p] } else { 0.0 };
            let (xc, second) = functional.eval2(density.rho[p], sigma);
            let Xc2 {
                v2rho2,
                v2rhosigma,
                v2sigma2,
            } = second;
            let rest = gga.then(|| Gga {
                vsigma: xc.vsigma,
                v2rhosigma,
                v2sigma2,
                grad: density.grad[p],
            });
            (v2rho2, rest)
        };
        let points: Vec<_> = (0..grid.points.len()).into_par_iter().map(point).collect();
        let (rho2, gga): (Vec<f64>, Vec<Option<Gga>>) = points.into_iter().unzip();
        Self {
            grid,
            ao,
            cutoff,
            functional,
            rho: density.rho,
            rho2,
            gga: gga.into_iter().flatten().collect(),
        }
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
        let blocks = Blocks::new(self.ao, order(self.functional), self.cutoff);
        let mut out = vec![0.0; nao * nao];
        for group in ranges.chunks(GROUP) {
            let parts: Vec<(Kept, Vec<f64>)> = group
                .par_iter()
                .map_init(
                    || (Vec::new(), Vec::new(), Vec::new()),
                    |(values, phi_d, sub), range| {
                        self.chunk(&blocks, range.clone(), dd, values, phi_d, sub)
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

    /// The points `range`'s contribution to `f[dd]`'s lower triangle over
    /// the AOs of the chunk's block, and those AOs; `values`, `phi_d` and
    /// `sub` the worker's buffers, resized here.
    fn chunk(
        &self,
        blocks: &Blocks<'_>,
        range: Range<usize>,
        dd: &[f64],
        values: &mut Vec<f64>,
        phi_d: &mut Vec<f64>,
        sub: &mut Vec<f64>,
    ) -> (Kept, Vec<f64>) {
        let kept = blocks.eval(&self.grid.points[range.clone()], values);
        let (n, nao, order) = (range.len(), kept.len(), order(self.functional));
        phi_d.resize(n * nao, 0.0);
        let dd = kept.restrict(dd, sub);
        let change = ks_density::chunk(values, n, nao, order, dd, phi_d);
        let (wv, wu) = self.potential(range, &change);
        let mut v = vec![0.0; nao * nao];
        // φ δD's buffer, which δρ no longer needs, takes B.
        add_potential(values, n, nao, &wv, &wu, phi_d, &mut v);
        (kept, v)
    }

    /// `w δvrho`, and `w δu` (empty for an LDA), at the points `range`, from
    /// `change`, theirs of the density. The weight multiplies last: far out a
    /// second partial near the largest f64 meets a change as small.
    fn potential(&self, range: Range<usize>, change: &Density) -> (Vec<f64>, Vec<[f64; 3]>) {
        let weights = &self.grid.weights;
        if self.gga.is_empty() {
            let wv = (range.zip(&change.rho))
                .map(|(g, d)| weights[g] * (self.rho2[g] * d))
                .collect();
            return (wv, Vec::new());
        }
        (range.zip(change.rho.iter().zip(&change.grad)))
            .map(|(g, (d_rho, d_grad))| {
                let (w, q) = (weights[g], &self.gga[g]);
                let (d_vrho, d_u) = q.change(self.rho2[g], *d_rho, *d_grad);
                (w * d_vrho, d_u.map(|u| w * u))
            })
            .unzip()
    }
}

/// `Σ_p [ wv φ_μ φ_ν + wu · ∇(φ_μ φ_ν) ]` over a chunk's `n` points added to
/// `v`'s lower triangle, [`ks::vxc`]'s contraction: `φᵀB` for an LDA, whose
/// `wu` is empty, with `B = wv φ`, and `φᵀB + Bᵀφ` for a GGA with
/// `B = ½ wv φ + wu · ∇φ`. `values` is the chunk's AO block, through first
/// derivatives at least for a GGA; `b` (`n × nao`) takes B.
pub(crate) fn add_potential(
    values: &[f64],
    n: usize,
    nao: usize,
    wv: &[f64],
    wu: &[[f64; 3]],
    b: &mut [f64],
    v: &mut [f64],
) {
    let (gga, block) = (!wu.is_empty(), n * nao);
    let phi = &values[..block];
    let scale = if gga { 0.5 } else { 1.0 };
    for (nu, b) in b.chunks_exact_mut(n).enumerate() {
        for ((b, phi), wv) in b.iter_mut().zip(&phi[n * nu..]).zip(wv) {
            *b = scale * wv * phi;
        }
        for k in 0..if gga { 3 } else { 0 } {
            let d = &values[block * (k + 1) + n * nu..][..n];
            for ((b, d), wu) in b.iter_mut().zip(d).zip(wu) {
                *b += wu[k] * d;
            }
        }
    }
    add_lower(phi, b, n, nao, v);
    if gga {
        add_lower(b, phi, n, nao, v);
    }
}
