//! The tangent of the localization's adjoint (#6110; `../README.md`, "The
//! Hessian", "The reverse tangents"): the derivative along v of
//! `fb_dlpno_mp2_gradient::localize::localize_adjoint`, with the first-order
//! Foster–Boys multipliers.
//!
//! Its one solve, `H z = −(Λ_ji − Λ_ij)`, is differentiated,
//!
//! `H z^v = −(Λ_ji − Λ_ij)^v − H^v z`,
//!
//! H the Boys Hessian, quadratic in the LMOs' dipoles D, so that `H^v z` is
//! a polarization of `boys::hessian_vector` at D and `D^v`
//! ([`hessian_vector_tangent`]). The rest is the product rule over the
//! adjoint's closed-form lines.
//!
//! [`localize_adjoint_right_hand_side`] stops before that solve, for
//! `interchange`. `notes/localize_adjoint.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::localize::Localized;
use fb_dlpno_mp2_gradient::boys;
use fb_dlpno_mp2_gradient::localize::LocalizeAdjoint;

use crate::localize::{
    LocalizeInputTangent, LocalizedTangent, SOLVE_TOLERANCE, is_stationary, lmo_dipoles, rotation,
};
use crate::pno::{add, dot, symmetrized};

/// The adjoints of [`Localized`]'s orbitals and Fock matrix, or their
/// derivatives along v.
#[derive(Clone, Copy, Debug)]
pub struct LocalizedAdjoint<'a> {
    /// `C̄_loc`, `nao × n`.
    pub c_loc: &'a [f64],
    /// `F̄_ij`, `n × n`; need not be symmetric.
    pub fock: &'a [f64],
}

/// `H^v z`, the derivative of `boys::hessian_vector(d, n, z)` along `d_v` at
/// fixed z: H is quadratic in d, so it is
/// `(H[d + s d_v] z − H[d − s d_v] z) / 2s` exactly, taken at the s that
/// makes the two parts of one size.
#[debug_requires(eq!(d.len(), 3 * n * n), "d is three n × n")]
#[debug_requires(eq!(d_v.len(), d.len()), "d_v is d's")]
#[debug_requires(eq!(z.len(), boys::pair_count(n)), "z is over the rotations")]
#[must_use]
pub fn hessian_vector_tangent(d: &[f64], d_v: &[f64], n: usize, z: &[f64]) -> Vec<f64> {
    let (size, size_v) = (dot(d, d).sqrt(), dot(d_v, d_v).sqrt());
    if size == 0.0 || size_v == 0.0 {
        return vec![0.0; z.len()];
    }
    let s = size / size_v;
    let at = |s: f64| {
        let mut moved = d.to_vec();
        add(&mut moved, s, d_v);
        boys::hessian_vector(&moved, n, z)
    };
    at(s)
        .iter()
        .zip(at(-s))
        .map(|(up, down)| (up - down) / (2.0 * s))
        .collect()
}

/// Whether an adjoint's tangent solves for its first-order multipliers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Multipliers {
    /// Solved for, and their share in the result.
    Solved,
    /// Left at zero: the right-hand side alone is wanted.
    LeftOut,
}

/// The derivative along v of
/// `localize_adjoint(localized, dipoles, nao, f_ao, bar.c_loc, bar.fock, out)`:
/// the arguments move by `inputs_v`, `localized` with them by `localized_v`,
/// [`crate::localize::localize_tangent`]'s of the same `inputs_v`, and `bar`
/// by `bar_v`. What the adjoint's three targets gain along v accumulates
/// into `out_v`; to the dipoles and `F_ao` that is symmetric.
///
/// # Errors
///
/// [`boys::solve`]'s, `out_v` untouched: the orbitals are not at an isolated
/// maximum.
#[expect(
    clippy::too_many_arguments,
    reason = "localize_adjoint's arguments, each with its tangent"
)]
#[debug_requires(eq!(dipoles.len(), 3 * nao * nao), "dipoles are three nao × nao")]
#[debug_requires(eq!(f_ao.len(), nao * nao), "f_ao is nao × nao")]
#[debug_requires(eq!(inputs_v.dipoles.len(), dipoles.len()), "M^v is the dipoles'")]
#[debug_requires(eq!(inputs_v.f_ao.len(), f_ao.len()), "F_ao^v is F_ao's")]
#[debug_requires(
    eq!(localized_v.coefficients.len(), localized.coefficients.len()),
    "localized_v is localized's"
)]
#[debug_requires(eq!(bar.c_loc.len(), localized.coefficients.len()), "C̄_loc is C_loc's")]
#[debug_requires(eq!(bar.fock.len(), localized.fock.len()), "F̄_ij is F_ij's")]
#[debug_requires(eq!(bar_v.c_loc.len(), bar.c_loc.len()), "C̄_loc^v is C̄_loc's")]
#[debug_requires(eq!(bar_v.fock.len(), bar.fock.len()), "F̄_ij^v is F̄_ij's")]
#[debug_requires(eq!(out_v.c_val.len(), bar.c_loc.len()), "out_v.c_val is nao × n")]
#[debug_requires(eq!(out_v.dipoles.len(), dipoles.len()), "out_v.dipoles is the dipoles'")]
#[debug_requires(eq!(out_v.f_ao.len(), f_ao.len()), "out_v.f_ao is F_ao's")]
#[debug_requires(
    is_stationary(localized, dipoles, nao),
    "the localization is converged"
)]
pub fn localize_adjoint_tangent(
    localized: &Localized,
    dipoles: &[f64],
    nao: usize,
    f_ao: &[f64],
    inputs_v: &LocalizeInputTangent<'_>,
    localized_v: &LocalizedTangent,
    bar: &LocalizedAdjoint<'_>,
    bar_v: &LocalizedAdjoint<'_>,
    out_v: &mut LocalizeAdjoint<'_>,
) -> Result<()> {
    accumulate(
        Multipliers::Solved,
        localized,
        dipoles,
        nao,
        f_ao,
        inputs_v,
        localized_v,
        bar,
        bar_v,
        out_v,
    )
    .map(|_| ())
}

/// [`localize_adjoint_tangent`] stopped before its solve: `out_v` gains the
/// same with `z^v` left out, and what is returned is the right-hand side
/// `r^v = −(Λ_ji − Λ_ij)^v − H^v z`, a number per rotation.
///
/// `z^v = H⁻¹ r^v` enters the energy's second derivative along x and v as
/// `⟨z^v, 4 Q^x⟩`, `4 Q^x` the condition's derivative along x at fixed U,
/// and `H κ^x = −4 Q^x`: so as `−⟨r^v, κ^x⟩`, κ^x being
/// `LocalizedTangent::turn`.
///
/// # Errors
///
/// As [`localize_adjoint_tangent`]: z itself is still solved for.
#[expect(
    clippy::too_many_arguments,
    reason = "localize_adjoint's arguments, each with its tangent"
)]
#[debug_requires(eq!(dipoles.len(), 3 * nao * nao), "dipoles are three nao × nao")]
#[debug_requires(eq!(f_ao.len(), nao * nao), "f_ao is nao × nao")]
#[debug_requires(eq!(inputs_v.dipoles.len(), dipoles.len()), "M^v is the dipoles'")]
#[debug_requires(eq!(inputs_v.f_ao.len(), f_ao.len()), "F_ao^v is F_ao's")]
#[debug_requires(
    eq!(localized_v.coefficients.len(), localized.coefficients.len()),
    "localized_v is localized's"
)]
#[debug_requires(eq!(bar.c_loc.len(), localized.coefficients.len()), "C̄_loc is C_loc's")]
#[debug_requires(eq!(bar.fock.len(), localized.fock.len()), "F̄_ij is F_ij's")]
#[debug_requires(eq!(bar_v.c_loc.len(), bar.c_loc.len()), "C̄_loc^v is C̄_loc's")]
#[debug_requires(eq!(bar_v.fock.len(), bar.fock.len()), "F̄_ij^v is F̄_ij's")]
#[debug_requires(eq!(out_v.c_val.len(), bar.c_loc.len()), "out_v.c_val is nao × n")]
#[debug_requires(eq!(out_v.dipoles.len(), dipoles.len()), "out_v.dipoles is the dipoles'")]
#[debug_requires(eq!(out_v.f_ao.len(), f_ao.len()), "out_v.f_ao is F_ao's")]
#[debug_requires(
    is_stationary(localized, dipoles, nao),
    "the localization is converged"
)]
pub fn localize_adjoint_right_hand_side(
    localized: &Localized,
    dipoles: &[f64],
    nao: usize,
    f_ao: &[f64],
    inputs_v: &LocalizeInputTangent<'_>,
    localized_v: &LocalizedTangent,
    bar: &LocalizedAdjoint<'_>,
    bar_v: &LocalizedAdjoint<'_>,
    out_v: &mut LocalizeAdjoint<'_>,
) -> Result<Vec<f64>> {
    accumulate(
        Multipliers::LeftOut,
        localized,
        dipoles,
        nao,
        f_ao,
        inputs_v,
        localized_v,
        bar,
        bar_v,
        out_v,
    )
}

/// Both of the above: `out_v` gains the tangent, with `z^v`'s share or
/// without, and `z^v`'s right-hand side is returned.
#[expect(
    clippy::too_many_arguments,
    reason = "localize_adjoint's arguments, each with its tangent"
)]
pub(crate) fn accumulate(
    multipliers: Multipliers,
    localized: &Localized,
    dipoles: &[f64],
    nao: usize,
    f_ao: &[f64],
    inputs_v: &LocalizeInputTangent<'_>,
    localized_v: &LocalizedTangent,
    bar: &LocalizedAdjoint<'_>,
    bar_v: &LocalizedAdjoint<'_>,
    out_v: &mut LocalizeAdjoint<'_>,
) -> Result<Vec<f64>> {
    let n = localized.n;
    let (aa, an, nn) = ((nao, nao), (nao, n), (n, n));
    let (c, c_v) = (&localized.coefficients, &localized_v.coefficients);

    // F_ij = C_locᵀ F_ao C_loc: C̄ += 2 F_ao C F̄.
    let [fock_bar, fock_bar_v] = [bar.fock, bar_v.fock].map(|f| symmetrized(f, n));
    let c_fock = matmul(c, an, false, &fock_bar, nn, false);
    let mut c_fock_v = matmul(c_v, an, false, &fock_bar, nn, false);
    add(
        &mut c_fock_v,
        1.0,
        &matmul(c, an, false, &fock_bar_v, nn, false),
    );
    let [mut c_bar, mut c_bar_v] = [bar.c_loc, bar_v.c_loc].map(<[f64]>::to_vec);
    add(
        &mut c_bar,
        2.0,
        &matmul(f_ao, aa, false, &c_fock, an, false),
    );
    for (f, c_fock) in [(inputs_v.f_ao, &c_fock), (f_ao, &c_fock_v)] {
        add(&mut c_bar_v, 2.0, &matmul(f, aa, false, c_fock, an, false));
    }

    // H z = −(Λ_ji − Λ_ij), Λ = Cᵀ C̄, and its derivative.
    let d = lmo_dipoles(localized, dipoles, nao);
    let d_v = &localized_v.dipoles;
    let lambda = matmul(c, an, true, &c_bar, an, false);
    let mut lambda_v = matmul(c_v, an, true, &c_bar, an, false);
    add(
        &mut lambda_v,
        1.0,
        &matmul(c, an, true, &c_bar_v, an, false),
    );
    let z = boys::solve(&d, n, &unbalanced(&lambda, n), SOLVE_TOLERANCE)?;
    let mut right = unbalanced(&lambda_v, n);
    add(&mut right, -1.0, &hessian_vector_tangent(&d, d_v, n, &z));
    let z_v = match multipliers {
        Multipliers::Solved => boys::solve(&d, n, &right, SOLVE_TOLERANCE)?,
        Multipliers::LeftOut => vec![0.0; right.len()],
    };

    // C̄ += 2 M^x C D̄^x and M̄^x += C D̄^x Cᵀ, D̄ linear in z and in D.
    let d_bar = dipoles_adjoint(&z, &d, n);
    let mut d_bar_v = dipoles_adjoint(&z_v, &d, n);
    add(&mut d_bar_v, 1.0, &dipoles_adjoint(&z, d_v, n));
    let (ao, lmo) = ((nao * nao).max(1), (n * n).max(1));
    let mut dipole_bars_v = Vec::with_capacity(3);
    for (((m, m_v), d_bar), d_bar_v) in dipoles
        .chunks_exact(ao)
        .zip(inputs_v.dipoles.chunks_exact(ao))
        .zip(d_bar.chunks_exact(lmo))
        .zip(d_bar_v.chunks_exact(lmo))
    {
        let c_d = matmul(c, an, false, d_bar, nn, false);
        let mut c_d_v = matmul(c_v, an, false, d_bar, nn, false);
        add(&mut c_d_v, 1.0, &matmul(c, an, false, d_bar_v, nn, false));
        add(&mut c_bar, 2.0, &matmul(m, aa, false, &c_d, an, false));
        for (m, c_d) in [(m_v, &c_d), (m, &c_d_v)] {
            add(&mut c_bar_v, 2.0, &matmul(m, aa, false, c_d, an, false));
        }
        dipole_bars_v.push(outer_tangent([&c_d, &c_d_v], [c, c_v], nao, n));
    }

    // Only now the targets. C_loc = C_val U, U^v = U A: C̄_val = C̄ Uᵀ.
    for (target, m_bar_v) in out_v.dipoles.chunks_exact_mut(ao).zip(&dipole_bars_v) {
        add(target, 1.0, m_bar_v);
    }
    let f_bar_v = outer_tangent([&c_fock, &c_fock_v], [c, c_v], nao, n);
    add(out_v.f_ao, 1.0, &f_bar_v);
    let turned = matmul(&c_bar, an, false, &rotation(&localized_v.turn, n), nn, true);
    add(&mut c_bar_v, 1.0, &turned);
    let c_val_bar_v = matmul(&c_bar_v, an, false, &localized.unitary, nn, true);
    add(out_v.c_val, 1.0, &c_val_bar_v);
    Ok(right)
}

/// `Λ_ij − Λ_ji` per rotation i < j: minus what the turn
/// `i → i + κ j, j → j − κ i` does to the energy.
fn unbalanced(lambda: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; boys::pair_count(n)];
    for j in 1..n {
        for i in 0..j {
            out[boys::pair_index(i, j)] = lambda[i + j * n] - lambda[j + i * n];
        }
    }
    out
}

/// `D̄^x` of `Σ_{i<j} z_ij 4 Q_ij`, three symmetric `n × n`: linear in z and
/// in D.
fn dipoles_adjoint(z: &[f64], d: &[f64], n: usize) -> Vec<f64> {
    let nn = n * n;
    let mut out = vec![0.0; d.len()];
    for (dx, d_bar) in d
        .chunks_exact(nn.max(1))
        .zip(out.chunks_exact_mut(nn.max(1)))
    {
        for j in 1..n {
            for i in 0..j {
                let z = 4.0 * z[boys::pair_index(i, j)];
                let off = 0.5 * z * (dx[i * (n + 1)] - dx[j * (n + 1)]);
                d_bar[i + j * n] = off;
                d_bar[j + i * n] = off;
                d_bar[i * (n + 1)] += z * dx[i + j * n];
                d_bar[j * (n + 1)] -= z * dx[i + j * n];
            }
        }
    }
    out
}

/// `sym(X^v Cᵀ + X C^vᵀ)`, `nao × nao`, of the `nao × n` `[X, X^v]` and
/// `[C, C^v]`.
fn outer_tangent(x: [&[f64]; 2], c: [&[f64]; 2], nao: usize, n: usize) -> Vec<f64> {
    let an = (nao, n);
    let mut out = matmul(x[1], an, false, c[0], an, true);
    add(&mut out, 1.0, &matmul(x[0], an, false, c[1], an, true));
    symmetrized(&out, nao)
}
