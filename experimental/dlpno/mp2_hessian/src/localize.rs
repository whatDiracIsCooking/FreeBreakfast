//! The Foster–Boys orbitals to first order (#6103; `../README.md`, "The
//! Hessian", "The forward tangents"): the tangent of
//! `fb_dlpno_mp2::localize::localize_from_fock` along one direction v,
//! `(C_val^v, M^{x,v}, F_ao^v) → (C_loc^v, F_ij^v, D^{x,v})`, `D^x = C_locᵀ
//! M^x C_loc` the LMOs' dipoles.
//!
//! At fixed U the condition `4 Q_ij = 0` moves by `4 Q^v`; the turn κ that
//! restores it, `H κ = −4 Q^v`, is one solve with the functional's Hessian
//! (`fb_dlpno_mp2_gradient::boys::solve`), and the rest is products. It is
//! the derivative at a **converged** maximum and nowhere else.
//!
//! `notes/localize.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::localize::Localized;
use fb_dlpno_mp2_gradient::boys;

use crate::pno::{add, symmetrized};

/// The turn's solve, relative to its right-hand side: `../mp2_gradient`'s
/// `localize`'s, for the multipliers.
pub(crate) const SOLVE_TOLERANCE: f64 = 1e-11;

/// The largest `|Q_ij|`, relative to the largest squared distance between
/// two centroids, that is a converged maximum: the same module's.
const STATIONARY: f64 = 1e-8;

/// The derivatives along v of `localize_from_fock`'s three arguments, each
/// in that argument's own layout. The start and the dipoles' origin have
/// none.
#[derive(Clone, Copy, Debug)]
pub struct LocalizeInputTangent<'a> {
    /// `C_val^v`, `nao × n`.
    pub c_val: &'a [f64],
    /// The AO dipoles' `M^{x,v}`, three symmetric `nao × nao`.
    pub dipoles: &'a [f64],
    /// `F_ao^v`, `nao × nao`, symmetric.
    pub f_ao: &'a [f64],
}

/// A [`Localized`]'s derivative along v, with what its adjoint's tangent
/// reads.
#[derive(Clone, Debug)]
pub struct LocalizedTangent {
    /// `C_loc^v`, `nao × n`.
    pub coefficients: Vec<f64>,
    /// `F_ij^v`, `n × n`, symmetric to the bit.
    pub fock: Vec<f64>,
    /// `D^{x,v}` of the LMOs' dipoles `C_locᵀ M^x C_loc`, three symmetric
    /// `n × n`, component x at `x n²`.
    pub dipoles: Vec<f64>,
    /// κ, a number per rotation i < j at `boys::pair_index(i, j)`: orbital i
    /// gains `κ_ij` of j, so `U^v = U A`, `A_ji = κ_ij = −A_ij`.
    pub turn: Vec<f64>,
}

/// The derivative of `localize_from_fock(dipoles, nao, c_val, f_ao, ..)`,
/// whose result `localized` is, converged, along `inputs_v`.
///
/// # Errors
///
/// [`boys::solve`]'s: the orbitals are not at an isolated maximum.
#[debug_requires(eq!(dipoles.len(), 3 * nao * nao), "dipoles are three nao × nao")]
#[debug_requires(eq!(f_ao.len(), nao * nao), "f_ao is nao × nao")]
#[debug_requires(eq!(inputs_v.c_val.len(), localized.coefficients.len()), "C_val^v is C_val's")]
#[debug_requires(eq!(inputs_v.dipoles.len(), dipoles.len()), "M^v is the dipoles'")]
#[debug_requires(eq!(inputs_v.f_ao.len(), f_ao.len()), "F_ao^v is F_ao's")]
#[debug_requires(
    is_stationary(localized, dipoles, nao),
    "the localization is converged"
)]
pub fn localize_tangent(
    localized: &Localized,
    dipoles: &[f64],
    nao: usize,
    f_ao: &[f64],
    inputs_v: &LocalizeInputTangent<'_>,
) -> Result<LocalizedTangent> {
    let n = localized.n;
    let (aa, an, nn) = ((nao, nao), (nao, n), (n, n));
    let c = &localized.coefficients;

    // The LMOs' matrices and their derivatives at fixed U.
    let c_fixed = matmul(inputs_v.c_val, an, false, &localized.unitary, nn, false);
    let in_lmos = |m: &[f64], m_v: &[f64]| -> [Vec<f64>; 2] {
        let m_c = matmul(m, aa, false, c, an, false);
        let mut moved = matmul(&c_fixed, an, true, &m_c, an, false);
        moved.iter_mut().for_each(|x| *x *= 2.0);
        let m_v_c = matmul(m_v, aa, false, c, an, false);
        add(&mut moved, 1.0, &matmul(c, an, true, &m_v_c, an, false));
        [matmul(c, an, true, &m_c, an, false), moved].map(|m| symmetrized(&m, n))
    };
    let [mut d, mut d_v] = [Vec::with_capacity(3 * n * n), Vec::with_capacity(3 * n * n)];
    let ao = (nao * nao).max(1);
    for (m, m_v) in dipoles
        .chunks_exact(ao)
        .zip(inputs_v.dipoles.chunks_exact(ao))
    {
        let [dx, dx_v] = in_lmos(m, m_v);
        d.extend(dx);
        d_v.extend(dx_v);
    }
    let [fock, mut fock_v] = in_lmos(f_ao, inputs_v.f_ao);

    // H κ = −4 Q^v, Q_ij = Σ_x D_ij (D_ii − D_jj).
    let mut condition = vec![0.0; boys::pair_count(n)];
    let lmo = (n * n).max(1);
    for (dx, dx_v) in d.chunks_exact(lmo).zip(d_v.chunks_exact(lmo)) {
        for j in 1..n {
            for i in 0..j {
                let apart = |m: &[f64]| m[i * (n + 1)] - m[j * (n + 1)];
                condition[boys::pair_index(i, j)] -=
                    4.0 * (dx_v[i + j * n] * apart(dx) + dx[i + j * n] * apart(dx_v));
            }
        }
    }
    let turn = boys::solve(&d, n, &condition, SOLVE_TOLERANCE)?;

    // The turn's own part: C A, and [X, A] of each matrix over the LMOs.
    let a = rotation(&turn, n);
    let mut coefficients = c_fixed;
    add(&mut coefficients, 1.0, &matmul(c, an, false, &a, nn, false));
    let turned = |x: &[f64]| {
        let mut x_a = matmul(x, nn, false, &a, nn, false);
        x_a.iter_mut().for_each(|x| *x *= 2.0);
        symmetrized(&x_a, n)
    };
    for (dx, dx_v) in d.chunks_exact(lmo).zip(d_v.chunks_exact_mut(lmo)) {
        add(dx_v, 1.0, &turned(dx));
    }
    add(&mut fock_v, 1.0, &turned(&fock));
    Ok(LocalizedTangent {
        coefficients,
        fock: fock_v,
        dipoles: d_v,
        turn,
    })
}

/// `A(κ)`, `n × n`: `A_ji = κ_ij = −A_ij`, i < j.
pub(crate) fn rotation(turn: &[f64], n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for j in 1..n {
        for i in 0..j {
            let kappa = turn[boys::pair_index(i, j)];
            a[j + i * n] = kappa;
            a[i + j * n] = -kappa;
        }
    }
    a
}

/// The LMOs' dipoles `D^x = C_locᵀ M^x C_loc`, three symmetric `n × n`.
pub(crate) fn lmo_dipoles(localized: &Localized, dipoles: &[f64], nao: usize) -> Vec<f64> {
    let (n, c) = (localized.n, &localized.coefficients);
    dipoles
        .chunks_exact((nao * nao).max(1))
        .flat_map(|m| {
            let m_c = matmul(m, (nao, nao), false, c, (nao, n), false);
            symmetrized(&matmul(c, (nao, n), true, &m_c, (nao, n), false), n)
        })
        .collect()
}

/// The largest `|Q_ij|` of `localized` is at most [`STATIONARY`] of its
/// largest squared centroid distance.
pub(crate) fn is_stationary(localized: &Localized, dipoles: &[f64], nao: usize) -> bool {
    let r = &localized.centroids;
    let mut furthest = 0.0_f64;
    for (j, b) in r.iter().enumerate() {
        for a in &r[..j] {
            furthest = furthest.max((0..3).map(|x| (a[x] - b[x]).powi(2)).sum());
        }
    }
    boys::gradient(&lmo_dipoles(localized, dipoles, nao), localized.n)
        .iter()
        .all(|q| q.abs() <= STATIONARY * furthest)
}
