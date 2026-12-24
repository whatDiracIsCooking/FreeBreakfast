//! The nuclear derivative of the solvent's Fock term at a fixed density
//! (#5918): `∂F[D]`, the solvent's term of a nuclear coupled-perturbed
//! right-hand side. `pyscf.solvent.hessian.pcm`'s `analytical_grad_vmat`.
//!
//! With `q = K⁻¹ R v` and `p = K⁻ᵀ v`,
//!
//! ```text
//! ∂q      = K⁻¹ (∂R v − ∂K q) + K⁻¹ R ∂v
//! ∂p      = K⁻ᵀ (∂v − ∂Kᵀ p)
//! ∂q_sym  = ½ (∂q + ∂Rᵀ p + Rᵀ ∂p)
//! ∂F_μν   = −∂(μν|P) q_sym,P − (μν|P) ∂q_sym,P
//! ```

use fb_core::error_handling::Result;

use crate::energy::{Pcm, symmetric_charges};
use crate::matrices::Matrices;
use crate::surface_derivative::SurfaceDerivative;
use crate::surface_gradient::add;
use crate::{esp_derivative, matrices::Solver};

/// `∂F_μν` of [`Pcm::term`]'s Fock matrix at the symmetric density `d` held
/// fixed: `3 natoms` symmetric `nao × nao` matrices, one after the other.
///
/// # Errors
///
/// [`SurfaceDerivative::new`]'s.
pub fn fock_derivative(pcm: &Pcm, d: &[f64]) -> Result<Vec<f64>> {
    let matrices = Matrices::new(&pcm.surface);
    let surface = SurfaceDerivative::new(&pcm.molecule, &pcm.surface, &pcm.options)?;
    let response = Response::new(pcm, &matrices, &surface, d);
    let q = symmetric_charges(&pcm.solver, &response.v);
    let mut out = esp_derivative::fock(&pcm.basis, &pcm.surface, &q);
    let symmetric = response.symmetric(&pcm.solver);
    let coordinates = symmetric.chunks_exact(pcm.surface.len());
    for (out, q) in out.chunks_exact_mut(d.len()).zip(coordinates) {
        add(out, 1.0, &pcm.fock(q));
    }
    Ok(out)
}

/// What the potential and the charges of a fixed density become as the
/// nuclei move. Every derivative is `3 natoms` vectors of one value per
/// point, `surface_derivative`'s layout.
pub(crate) struct Response {
    pub(crate) v: Vec<f64>,
    /// `K⁻¹ R v`.
    pub(crate) q: Vec<f64>,
    /// `K⁻ᵀ v`.
    pub(crate) p: Vec<f64>,
    pub(crate) dv: Vec<f64>,
    /// `∂R v − ∂K q`.
    pub(crate) right: Vec<f64>,
    /// `∂Rᵀ p`.
    pub(crate) r_p: Vec<f64>,
    /// `∂Kᵀ p`.
    pub(crate) k_p: Vec<f64>,
    pub(crate) dq: Vec<f64>,
}

impl Response {
    /// At the symmetric density `d`, `matrices` and `surface` of `pcm`'s
    /// surface.
    pub(crate) fn new(
        pcm: &Pcm,
        matrices: &Matrices,
        surface: &SurfaceDerivative<'_>,
        d: &[f64],
    ) -> Response {
        let (method, epsilon, solver) = (pcm.method, pcm.epsilon, &pcm.solver);
        let v = pcm.potential(d);
        let (q, p) = (solver.solve(&v), solver.adjoint(&v));
        let dv = esp_derivative::potential(&pcm.molecule, &pcm.basis, &pcm.surface, d);
        let mut right = surface.r(matrices, method, epsilon, &v);
        add(&mut right, -1.0, &surface.k(matrices, method, epsilon, &q));
        let mut dq = each(&right, v.len(), |x| solver.inverse(x));
        add(&mut dq, 1.0, &each(&dv, v.len(), |x| solver.solve(x)));
        Response {
            r_p: surface.r_transpose(matrices, method, epsilon, &p),
            k_p: surface.k_transpose(matrices, method, epsilon, &p),
            v,
            q,
            p,
            dv,
            right,
            dq,
        }
    }

    /// `∂v − ∂Kᵀ p`, what `∂p` is `K⁻ᵀ` of.
    pub(crate) fn adjoint_right(&self) -> Vec<f64> {
        let mut out = self.dv.clone();
        add(&mut out, -1.0, &self.k_p);
        out
    }

    /// `∂q_sym` of `energy::symmetric_charges`.
    pub(crate) fn symmetric(&self, solver: &Solver) -> Vec<f64> {
        let mut out = each(&self.adjoint_right(), self.v.len(), |x| {
            solver.solve_transpose(x)
        });
        add(&mut out, 1.0, &self.r_p);
        add(&mut out, 1.0, &self.dq);
        out.iter_mut().for_each(|x| *x *= 0.5);
        out
    }
}

/// `f` of each vector of `n` values of `x`.
pub(crate) fn each(x: &[f64], n: usize, f: impl Fn(&[f64]) -> Vec<f64>) -> Vec<f64> {
    x.chunks_exact(n).flat_map(f).collect()
}
