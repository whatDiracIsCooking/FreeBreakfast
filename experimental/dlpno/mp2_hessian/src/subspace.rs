//! The tangent of the PNO space's response adjoint (#6107; `../README.md`,
//! "The Hessian", "The reverse tangents"): the derivative along v of
//! `fb_dlpno_mp2_gradient::pno::subspace`.
//!
//! At one geometry `D̄ = sym(X Y Uᵀ)`, U the kept and X the dropped
//! eigenvectors of the pair density D, and Y solves the Sylvester equation
//!
//! `Y N_k − N_x Y = Xᵀ d̄ Wᵀ`, `N_k = Uᵀ D U`, `N_x = Xᵀ D X`.
//!
//! Its derivative, U and X turning into one another alone, is the same
//! equation with another right-hand side, so `Y^v` divides by the same
//! `n_a − n_x` once more: a cut's gap enters squared. No `1 / (n_a − n_b)`
//! inside either set appears.
//!
//! `notes/subspace.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::pno::Pnos;

use crate::pno::{Cut, add, over_gaps, symmetrized};

/// The PNO space's response adjoint and its derivative along v.
#[derive(Clone, Debug)]
pub struct SubspaceTangent {
    /// `D̄`, what `fb_dlpno_mp2_gradient::pno::subspace` returns, symmetric
    /// `n × n`.
    pub density: Vec<f64>,
    /// `D̄^v`, symmetric to the bit.
    pub density_v: Vec<f64>,
    /// The largest `|Y^v|`; zero when nothing is dropped, or nothing kept.
    pub largest: f64,
    /// The smallest kept occupation less the largest dropped; infinite when
    /// nothing is dropped, or nothing kept.
    pub gap: f64,
}

/// `D̄` and `D̄^v` of the kept space's response to D at a fixed count, from
/// `cut` (`pnos_tangent`'s, of the same `density_v`, `D^v`), `d̄` and
/// `d̄^v`:
///
/// `Y^v N_k − N_x Y^v = Xᵀ d̄^v Wᵀ − θ Uᵀ d̄ Wᵀ − Y N_k^v + N_x^v Y`,
/// `D̄^v = sym(X Y^v Uᵀ + X^v Y Uᵀ + X Y U^vᵀ)`.
///
/// `transform_bar_v` is `d̄`'s derivative in the frame `d^v` is in. Both are
/// zero without a cut.
#[debug_requires(eq!(density_v.len(), pnos.n * pnos.n), "density_v is n × n")]
#[debug_requires(eq!(transform_bar.len(), pnos.n * pnos.len()), "transform_bar is n × m")]
#[debug_requires(eq!(transform_bar_v.len(), pnos.n * pnos.len()), "transform_bar_v is n × m")]
#[debug_requires(
    cut.is_none_or(|cut| eq!(cut.canonical.len(), pnos.len() * pnos.len())),
    "the cut is these PNOs'"
)]
#[must_use]
pub fn subspace_tangent(
    pnos: &Pnos,
    cut: Option<&Cut>,
    density_v: &[f64],
    transform_bar: &[f64],
    transform_bar_v: &[f64],
) -> SubspaceTangent {
    let (n, m) = (pnos.n, pnos.len());
    let Some(cut) = cut else {
        return SubspaceTangent {
            density: vec![0.0; n * n],
            density_v: vec![0.0; n * n],
            largest: 0.0,
            gap: f64::INFINITY,
        };
    };
    let dropped = cut.dropped();
    let (x, u) = cut.split();
    let (theta, w) = (&cut.turn, &cut.canonical);

    // d̄ Wᵀ along each set, and Y.
    let bar = matmul(transform_bar, (n, m), false, w, (m, m), true);
    let bar_v = matmul(transform_bar_v, (n, m), false, w, (m, m), true);
    let mut y = matmul(x, (n, dropped), true, &bar, (n, m), false);
    over_gaps(&cut.occupations, dropped, &mut y);

    // The right-hand side, and Y^v.
    let along_u = matmul(u, (n, m), true, &bar, (n, m), false);
    let n_k = matmul(density_v, (n, n), false, u, (n, m), false);
    let n_k = matmul(u, (n, m), true, &n_k, (n, m), false);
    let n_x = matmul(density_v, (n, n), false, x, (n, dropped), false);
    let n_x = matmul(x, (n, dropped), true, &n_x, (n, dropped), false);
    let mut y_v = matmul(x, (n, dropped), true, &bar_v, (n, m), false);
    let turned = matmul(theta, (dropped, m), false, &along_u, (m, m), false);
    add(&mut y_v, -1.0, &turned);
    let kept = matmul(&y, (dropped, m), false, &n_k, (m, m), false);
    add(&mut y_v, -1.0, &kept);
    let lost = matmul(&n_x, (dropped, dropped), false, &y, (dropped, m), false);
    add(&mut y_v, 1.0, &lost);
    over_gaps(&cut.occupations, dropped, &mut y_v);

    // X Y^v Uᵀ − U θᵀ Y Uᵀ + X Y θᵀ Xᵀ.
    let theta_y = matmul(theta, (dropped, m), true, &y, (dropped, m), false);
    let y_theta = matmul(&y, (dropped, m), false, theta, (dropped, m), true);
    let mut half_v = matmul(x, (n, dropped), false, &y_v, (dropped, m), false);
    let turned = matmul(u, (n, m), false, &theta_y, (m, m), false);
    add(&mut half_v, -1.0, &turned);
    let mut density_bar_v = matmul(&half_v, (n, m), false, u, (n, m), true);
    let inside = matmul(x, (n, dropped), false, &y_theta, (dropped, dropped), false);
    let inside = matmul(&inside, (n, dropped), false, x, (n, dropped), true);
    add(&mut density_bar_v, 1.0, &inside);
    let half = matmul(x, (n, dropped), false, &y, (dropped, m), false);
    let density_bar = matmul(&half, (n, m), false, u, (n, m), true);
    SubspaceTangent {
        density: symmetrized(&density_bar, n),
        density_v: symmetrized(&density_bar_v, n),
        largest: y_v.iter().fold(0.0, |s, y| s.max(y.abs())),
        gap: cut.gap(),
    }
}
