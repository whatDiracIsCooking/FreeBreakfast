//! The nuclear Hessian of [`uks::vxc`](crate::uks::vxc)'s E_xc times a
//! direction, at fixed AO spin-density matrices `D_a`, `D_b`, every
//! grid-response term included: the derivative of
//! [`uks_gradient::gradient`](crate::uks_gradient::gradient)'s total along a
//! nuclear displacement `b`, the elements of both D held fixed (what they add
//! is the response's, [`crate::uks_kernel`]). [`crate::ks_hessian`] for two
//! spins, and its value at `D_a + D_b` when they are equal.
//!
//! **The gradient, again**, in [`crate::ks_hessian`]'s notation: `b_μ = b_P −
//! b_a(μ)` the motion of AO μ against a point of parent P, `x[b]` the
//! derivative of x along `b`, `J_μ x` the 3N-vector with `+x` at P and `−x`
//! at `a(μ)`. With `vrho_s = ∂e/∂ρ_s`, `y_s,ν = u_s · ∇φ_ν` and
//! `u_s = ∂e/∂∇ρ_s = 2 vsigma_ss ∇ρ_s + vsigma_ab ∇ρ_s'`, `s'` the other
//! spin,
//!
//! ```text
//! dE     = Σ_g v e dW + w Σ_s (vrho_s dρ_s + u_s · d∇ρ_s)
//!        = Σ_g v e dW + w Σ_s Σ_μ J_μ 2 t_s,μ,
//! t_s,μ  = ∇φ_μ [ vrho_s (φD_s)_μ + (y_s D_s)_μ ] + (φD_s)_μ ∇∇φ_μ u_s,
//! ```
//!
//! [`crate::ks_hessian`]'s at each spin's `D_s`, `vrho_s` and `u_s`.
//!
//! **Its derivative along b** is therefore that module's too, a sum over the
//! spins with the weight term's `e` and `e[b]` the totals:
//!
//! ```text
//! H b = Σ_g v ( dW[b] e + dW e[b] )
//!     + Σ_g Σ_s Σ_μ J_μ 2 ( v W[b] t_s,μ + w t_s,μ[b] ),
//!
//! ρ_s[b]    = 2 Σ_μ φ_μ[b] (φD_s)_μ,
//! ∇ρ_s[b]   = 2 Σ_μ ( ∇φ_μ[b] (φD_s)_μ + ∇φ_μ (φ[b] D_s)_μ ),
//! e[b]      = Σ_s ( vrho_s ρ_s[b] + u_s · ∇ρ_s[b] ),
//! t_s,μ[b]  = ∇φ_μ[b] [ vrho_s (φD_s)_μ + (y_s D_s)_μ ]
//!           + ∇φ_μ [ vrho_s[b] (φD_s)_μ + vrho_s (φ[b] D_s)_μ + (y_s[b] D_s)_μ ]
//!           + (φ[b] D_s)_μ ∇∇φ_μ u_s + (φD_s)_μ ( ∇∇φ_μ u_s[b] + ∇∇∇φ_μ[u_s, b_μ] ).
//! ```
//!
//! The spins meet in `vrho_s[b]` and `u_s[b]` alone, the first-order change
//! of the functional's partials along both spins' `ρ[b]` and `∇ρ[b]`:
//!
//! ```text
//! σ_ss[b]     = 2 ∇ρ_s · ∇ρ_s[b],      σ_ab[b] = ∇ρ_a · ∇ρ_b[b] + ∇ρ_b · ∇ρ_a[b],
//! vrho_s[b]   = Σ_t v2rho2_st ρ_t[b] + Σ_x v2rhosigma_s,x σ_x[b],
//! vsigma_x[b] = Σ_t v2rhosigma_t,x ρ_t[b] + Σ_y v2sigma2_xy σ_y[b],
//! u_s[b]      = 2 vsigma_ss[b] ∇ρ_s + vsigma_ab[b] ∇ρ_s'
//!             + 2 vsigma_ss ∇ρ_s[b] + vsigma_ab ∇ρ_s'[b],
//! ```
//!
//! t over the spins and x, y over `aa, ab, bb`: [`crate::uks_kernel`]'s
//! change along `(δD_a, δD_b)`, with the nuclei's in its place. An LDA's `u_s`
//! and `u_s[b]` are 0.
//!
//! **By term**, the split into the gradient's three fields, **a fixed grid**
//! ([`GridResponse::Fixed`](crate::ks_hessian::GridResponse)), and **chunk by
//! chunk**, many directions over one evaluation of a chunk's AOs, densities,
//! functional and weights (`dW` and each `dW[b]` over the chunk's neighbour
//! lists), are [`crate::ks_hessian`]'s, whose sums these are. A direction
//! costs its products with D twice, once a spin; `φ[b]` and `dW[b]` are
//! shared. The independence of the thread count and the absence of a
//! threshold are its too.

use fb_basis::BasisSet;
use fb_core::error_handling::Result;

use crate::ks_density::Density;
use crate::ks_hessian::{Channels, GridResponse, Potential, products};
use crate::molecule::MolecularGrid;
use crate::response::Gradient;
use crate::uks::potential;
use crate::uks_kernel::Partials;
use crate::xc::{Functional, XcSpin};

/// `H b` for each direction `b` of `directions`, split by term (module
/// doc): `H` the second derivative of `functional`'s E_xc at `dms = [D_a,
/// D_b]` (each `nao × nao`, symmetric, either index order, its elements
/// fixed) on `grid`, `basis` the placed basis the AOs are, on `grid`'s nuclei
/// in their order. Under [`GridResponse::Fixed`] the riding and weight terms
/// are zeros. The partial sums held are at most a fixed count times `3N` per
/// direction.
///
/// # Errors
///
/// [`Neighbours::new`](crate::neighbours::Neighbours::new)'s.
///
/// # Panics
///
/// If `basis` does not group its shells by `grid`'s atoms, either of `dms`
/// is not `nao × nao`, or a direction is not one value per nuclear
/// coordinate.
pub fn hessian_products<B: AsRef<[f64]> + Sync>(
    grid: &MolecularGrid,
    basis: &BasisSet,
    dms: [&[f64]; 2],
    functional: Functional,
    response: GridResponse,
    directions: &[B],
) -> Result<Vec<Gradient>> {
    products::<2, Spins, B>(grid, basis, dms, functional, response, directions)
}

/// The two spins' densities at a chunk's points.
struct Spins {
    xc: Vec<XcSpin>,
    second: Partials,
    potential: [Potential; 2],
    /// The weights of an unweighted [`potential`] and [`Partials::change`].
    ones: Vec<f64>,
}

impl Channels<2> for Spins {
    fn new(density: [Density; 2], functional: Functional) -> Self {
        let (xc, second) = Partials::new(&density, functional);
        let ones = vec![1.0; xc.len()];
        Self {
            potential: potential(&ones, &density, &xc),
            xc,
            second,
            ones,
        }
    }

    fn energy(&self) -> Vec<f64> {
        self.xc.iter().map(|x| x.e).collect()
    }

    fn potential(&self) -> &[Potential; 2] {
        &self.potential
    }

    fn along(
        &self,
        rho_b: &[Vec<f64>; 2],
        grad_b: &[Vec<[f64; 3]>; 2],
    ) -> (Vec<f64>, [Potential; 2]) {
        let mut e_b = vec![0.0; self.ones.len()];
        for (s, (vrho, u)) in self.potential.iter().enumerate() {
            for ((e_b, v), r) in e_b.iter_mut().zip(vrho).zip(&rho_b[s]) {
                *e_b += v * r;
            }
            for ((e_b, u), g) in e_b.iter_mut().zip(u).zip(&grad_b[s]) {
                *e_b += (0..3).map(|k| u[k] * g[k]).sum::<f64>();
            }
        }
        let along = self.second.change(
            &self.ones,
            rho_b.each_ref().map(Vec::as_slice),
            grad_b.each_ref().map(Vec::as_slice),
        );
        (e_b, along)
    }
}
