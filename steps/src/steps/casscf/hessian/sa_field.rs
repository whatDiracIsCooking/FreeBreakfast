//! A state average's root's field block in `casscf_hessian_response`
//! (`docs/casscf_hessian.md`, "The dipole derivative"): Λ's columns on the
//! host ([`Columns`]), and the four terms at y = F_c read out of the
//! terms over every column ([`split`]), each the coordinates' term by
//! name, summed into the field block. In a module of its own beside the
//! step, which would pass its length's cap with it.

use super::files::{CasscfHessianResponseOutput, FIELD_TERMS};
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
/// λ^xᵀ L_λF, already there; the field block their sum.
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
    // root_hessian, third.
    for (term, from) in [(0, lxl), (2, root), (3, third)] {
        for x in 0..n3 {
            let to = &mut out.field_terms[term * f2 + x * DIPOLE..][..DIPOLE];
            to.copy_from_slice(&from[x * nx + n3..][..DIPOLE]);
        }
    }
    for (at, e) in out.field.iter_mut().enumerate() {
        *e = (0..FIELD_TERMS.len())
            .map(|term| out.field_terms[term * f2 + at])
            .sum();
    }
}
