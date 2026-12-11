//! A state average's root's field block in `casscf_hessian_response`
//! (`docs/casscf_hessian.md`, "The dipole derivative"): Λ's columns on the
//! host ([`Columns`]), and the five terms at y = F_c, three read out of
//! the terms over every column ([`split`]), each the coordinates' term by
//! name, summed into the field block. In a module of its own beside the
//! step, which would pass its length's cap with it.

use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core_gpu::flow::Held;
use fb_mcscf::derivative::Point;
use fb_mcscf::root_rotation;

use super::files::{CasscfHessianResponseOutput, FIELD_TERMS};
use super::sa_response::Sa;
use crate::steps::hessian_response::DIPOLE;

/// Λ on the host: λ_o (`count` a column), λ_c (`R L` a column) and Θ (a
/// rotating pair a column), and their parts' lengths a column.
pub(super) struct Columns<'s> {
    pub(super) orbital: &'s [f64],
    pub(super) ci: &'s [f64],
    pub(super) theta: &'s [f64],
    pub(super) count: usize,
    pub(super) rows: usize,
    pub(super) pairs: usize,
}

impl<'s> Columns<'s> {
    /// Λ's `(λ_o, λ_c, Θ)` over `nx` columns, `(count, R L)` its orbital
    /// and CI parts' lengths a column.
    pub(super) fn new(
        (orbital, ci, theta): (&'s [f64], &'s [f64], &'s [f64]),
        (count, rows): (usize, usize),
        nx: usize,
    ) -> Columns<'s> {
        Columns {
            orbital,
            ci,
            theta,
            count,
            rows,
            pairs: theta.len() / nx,
        }
    }
}

impl Columns<'_> {
    /// A column's doubles in the operator's layout.
    pub(super) fn size(&self) -> usize {
        self.count + self.rows + self.pairs
    }

    /// Column `x` into `to` in the operator's layout.
    pub(super) fn pack(&self, x: usize, to: &mut [f64]) {
        let (o, c) = (self.count, self.rows);
        to[..o].copy_from_slice(&self.orbital[x * o..][..o]);
        to[o..o + c].copy_from_slice(&self.ci[x * c..][..c]);
        to[o + c..self.size()].copy_from_slice(&self.theta[x * self.pairs..][..self.pairs]);
    }

    /// Column `x` against the covector `y` in the operator's layout.
    pub(super) fn dot(&self, x: usize, y: &[f64]) -> f64 {
        let (o, c, p) = (self.count, self.rows, self.pairs);
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
        dot(&self.orbital[x * o..][..o], &y[..o])
            + dot(&self.ci[x * c..][..c], &y[o..o + c])
            + dot(&self.theta[x * p..][..p], &y[o + c..o + c + p])
    }
}

/// A state average's terms over Λ's `nx` columns, the field's three past
/// the `n3` coordinates', into `out`: from `squares`, λ^x · ∇²E_I λ^y
/// (`nx × nx`), then L_xλ λ^y and λ^x · T(·, λ^y, z) (`n3 × nx` each), the
/// coordinates' blocks into [`CasscfHessianResponseOutput::terms`]'
/// `lxlambda_lambda`, `root_hessian` and `third`, and the field's columns
/// into [`CasscfHessianResponseOutput::field_terms`]' beside `lambda_lxf`,
/// λ^xᵀ L_λF, `rotation`, the eliminated pairs', and with dynamic weights
/// `dynamic_first` and `dynamic_second`, already there; the field block
/// their sum.
pub(super) fn split(
    out: &mut CasscfHessianResponseOutput,
    squares: &[f64],
    (n3, nx): (usize, usize),
) {
    let (x2, f2) = (n3 * n3, n3 * DIPOLE);
    let (root, rest) = squares.split_at(nx * nx);
    let (lxl, third) = rest.split_at(n3 * nx);
    // The coordinates' order: lxlambda_lambda, root_hessian, third.
    for (term, from) in [lxl, root, third].into_iter().enumerate() {
        for x in 0..n3 {
            let to = &mut out.terms[term * x2 + x * n3..][..n3];
            to.copy_from_slice(&from[x * nx..][..n3]);
        }
    }
    // The field's order (FIELD_TERMS): lxlambda_lambda, lambda_lxf,
    // root_hessian, third, rotation.
    for (term, from) in [(0, lxl), (2, root), (3, third)] {
        for x in 0..n3 {
            let to = &mut out.field_terms[term * f2 + x * DIPOLE..][..DIPOLE];
            to.copy_from_slice(&from[x * nx + n3..][..DIPOLE]);
        }
    }
    for (at, e) in out.field.iter_mut().enumerate() {
        *e = (out.field_terms.chunks_exact(f2))
            .map(|term| term[at])
            .sum();
    }
}

/// The field's eliminated pairs' term (`docs/casscf_hessian.md`, "The
/// dipole derivative", "Root rotations") into `out`'s
/// [`CasscfHessianResponseOutput::field_terms`]' `rotation`, after the
/// coordinates' ℋ^x in `sa`'s coupling: ℋ^F by
/// [`root_rotation::Tenants::coupling`] at `point`, from the stacks' H̃^F
/// (`hamiltonian`'s columns past the coordinates') and λ^F's orbital
/// part, then root `root`'s 2 Σ_s ℋ^x_Is ℋ^F_Is / (E_I − E_s) by
/// [`root_rotation::term`] at the roots' `energies`, the field second.
///
/// # Errors
/// The coupling's and the term's.
pub(super) fn rotation_field(
    sa: &mut Sa<'_>,
    held: &mut Held<'_>,
    (sets, point): ((&DeviceStringSet<'_>, &DeviceStringSet<'_>), &Point<'_>),
    (energies, root, hamiltonian): (&[f64], usize, &[f64]),
    out: &mut CasscfHessianResponseOutput,
) -> Status {
    let (r, f2) = (point.weights.len(), out.field.len());
    let (rr, n3) = (r * r, f2 / DIPOLE);
    let (nx, count) = (n3 + DIPOLE, out.lambda_orbital.len() / (n3 + DIPOLE));
    let (h_x, h_f) = sa.h_coupling.split_at_mut(n3 * rr);
    let h_f = &mut h_f[..DIPOLE * rr];
    let field = (
        &hamiltonian[n3 * rr..nx * rr],
        &out.lambda_orbital[n3 * count..nx * count],
    );
    sa.rotation.coupling(held, sets, point, field, h_f)?;
    let into = &mut sa.h_term[..f2 * r];
    root_rotation::term(point.weights, energies, (&h_x[..n3 * rr], h_f), into)?;
    let last = FIELD_TERMS.len() - 1;
    let to = &mut out.field_terms[last * f2..(last + 1) * f2];
    for (at, e) in to.iter_mut().enumerate() {
        let (x, c) = (at / DIPOLE, at % DIPOLE);
        *e = into[x + n3 * (c + DIPOLE * root)];
    }
    Ok(())
}
