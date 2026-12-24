//! The second nuclear derivative of the solvation free energy at a fixed
//! density (#5916): the explicit solvent term of a nuclear Hessian.
//! `pyscf.solvent.hessian.pcm`'s `analytical_hess_nuc`, `analytical_hess_qv`
//! and `analytical_hess_solver`.
//!
//! [`gradient`]'s `∂_x G = q_sym · ∂_x v + ½ (pᵀ ∂_x R v − pᵀ ∂_x K q)` once
//! more, `q = K⁻¹ R v` and `p = K⁻ᵀ v` moving:
//!
//! ```text
//! ∂_y ∂_x G = ∂_y q_sym · ∂_x v + q_sym · ∂² v
//!           + ½ [∂_y p · (∂_x R v − ∂_x K q) + ∂_x Rᵀ p · ∂_y v
//!                − ∂_x Kᵀ p · ∂_y q + pᵀ ∂²R v − pᵀ ∂²K q]
//! ```
//!
//! The coupled term through the density's own response is not here: it is
//! `fock_derivative`'s right-hand side and `response::kernel` in a nuclear
//! coupled-perturbed solve.
//!
//! [`gradient`]: crate::gradient

use std::f64::consts::PI;

use fb_core::error_handling::Result;

use crate::double_layer_hessian;
use crate::energy::{Pcm, dot, symmetric_charges};
use crate::esp_hessian::potential_hessian;
use crate::fock_derivative::{Response, each};
use crate::matrices::{Matrices, Method};
use crate::surface_derivative::{SurfaceDerivative, scaled};
use crate::surface_gradient::{add, apply, times};
use crate::surface_hessian::SurfaceHessian;

/// `∂²G/∂R∂R` at the symmetric density `d` held fixed, hartree/bohr²: a
/// symmetric `3 natoms × 3 natoms` matrix, element
/// `(3 A + k) 3 natoms + (3 B + l)`.
///
/// # Errors
///
/// [`SurfaceHessian::new`]'s.
pub fn solvent_hessian(pcm: &Pcm, d: &[f64]) -> Result<Vec<f64>> {
    let (molecule, surface) = (&pcm.molecule, &pcm.surface);
    let matrices = Matrices::new(surface);
    let second = Second {
        pcm,
        first: SurfaceDerivative::new(molecule, surface, &pcm.options)?,
        second: SurfaceHessian::new(molecule, surface, &pcm.options)?,
        matrices,
    };
    let response = Response::new(pcm, &second.matrices, &second.first, d);
    let Response { v, q, p, dv, .. } = &response;
    let n = surface.len();
    let dp = each(&response.adjoint_right(), n, |x| pcm.solver.adjoint(x));

    let mut half = products(&response.right, &dp, n);
    add(&mut half, 1.0, &products(&response.r_p, dv, n));
    add(&mut half, -1.0, &products(&response.k_p, &response.dq, n));
    add(&mut half, 1.0, &second.r(p, v));
    add(&mut half, -1.0, &second.k(p, q));

    let charges = symmetric_charges(&pcm.solver, v);
    let mut out = potential_hessian(molecule, &pcm.basis, surface, d, &charges);
    add(
        &mut out,
        1.0,
        &products(dv, &response.symmetric(&pcm.solver), n),
    );
    add(&mut out, 0.5, &half);
    Ok(out)
}

/// The second derivatives of one cavity's K and R, contracted.
struct Second<'a> {
    pcm: &'a Pcm,
    matrices: Matrices,
    first: SurfaceDerivative<'a>,
    second: SurfaceHessian<'a>,
}

impl Second<'_> {
    /// `aᵀ ∂²K b`.
    fn k(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut out = self.second.s(a, b);
        let c = self.scale();
        match self.pcm.method {
            Method::CPcm | Method::Cosmo => {}
            Method::IefPcm => add(&mut out, -c, &self.das(a, b)),
            Method::SsVPe => {
                add(&mut out, -0.5 * c, &self.das(a, b));
                add(&mut out, -0.5 * c, &self.das(b, a));
            }
        }
        out
    }

    /// `aᵀ ∂²R b`: zero without a double layer.
    fn r(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        if !self.pcm.method.has_double_layer() {
            return vec![0.0; (3 * self.pcm.molecule.atoms().len()).pow(2)];
        }
        let left = apply(self.matrices.d.transpose(), a);
        let (d_left, area) = (self.first.d_transpose(a), self.first.area());
        let mut out = self.d(a, &times(&self.matrices.a, b));
        add(&mut out, 1.0, &self.second.area(&times(&left, b)));
        add_both(&mut out, &products(&d_left, &scaled(&area, b), b.len()));
        out.iter_mut().for_each(|x| *x *= self.scale());
        out
    }

    /// `aᵀ ∂²(D A S) b`: each factor twice, then each pair of factors once.
    fn das(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        let (m, n) = (&self.matrices, b.len());
        let (left, right) = (apply(m.d.transpose(), a), apply(m.s.as_ref(), b));
        let mut out = self.d(a, &times(&m.a, &right));
        add(&mut out, 1.0, &self.second.area(&times(&left, &right)));
        add(&mut out, 1.0, &self.second.s(&times(&m.a, &left), b));
        let (d_left, d_right) = (self.first.d_transpose(a), self.first.s(b));
        let area = self.first.area();
        // ∂D ∂A S + ∂D A ∂S + D ∂A ∂S.
        let mut inner = scaled(&area, &right);
        add(&mut inner, 1.0, &scaled(&d_right, &m.a));
        add_both(&mut out, &products(&d_left, &inner, n));
        add_both(&mut out, &products(&scaled(&area, &left), &d_right, n));
        out
    }

    /// `aᵀ ∂²D b`.
    fn d(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        double_layer_hessian::d(&self.pcm.molecule, &self.pcm.surface, a, b)
    }

    /// `f(ε)/2π`.
    fn scale(&self) -> f64 {
        self.pcm.method.scaling(self.pcm.epsilon) / (2.0 * PI)
    }
}

/// `x_i · y_j` of the vectors of `n` values of `x` and `y`, row by row.
fn products(x: &[f64], y: &[f64], n: usize) -> Vec<f64> {
    let rows = x.chunks_exact(n);
    rows.flat_map(|x| y.chunks_exact(n).map(move |y| dot(x, y)))
        .collect()
}

/// `out += x + xᵀ`.
fn add_both(out: &mut [f64], x: &[f64]) {
    let size = x.len().isqrt();
    for (i, out) in out.iter_mut().enumerate() {
        *out += x[i] + x[i % size * size + i / size];
    }
}
