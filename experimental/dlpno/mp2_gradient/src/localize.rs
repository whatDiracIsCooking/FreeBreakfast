//! The adjoint through the Foster–Boys maximum (#5761):
//! `fb_dlpno_mp2::localize::localize_from_fock` in reverse, the map
//! `(C_val, dipoles, F_ao) → (C_loc, F_ij)`.
//!
//! `C_loc = C_val U`, and U is held at the maximum by `Q_ij = 0`: one
//! linear solve with the functional's Hessian ([`crate::boys::solve`])
//! gives a multiplier per rotation, and the rest is products. It is the
//! derivative at a **converged** maximum and nowhere else.
//! `notes/localize.md` has the formulas.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::localize::Localized;

use crate::boys;

/// The multipliers' solve, relative to its right-hand side: a tenth of the
/// orbitals' own stationarity, 1e-10 rad at `localize`'s default tolerance.
const SOLVE_TOLERANCE: f64 = 1e-11;

/// The largest `|Q_ij|`, relative to the largest squared distance between
/// two centroids, that is a converged maximum: `localize` leaves about its
/// angle tolerance, 1e-10 by default.
const STATIONARY: f64 = 1e-8;

/// Where [`localize_adjoint`] accumulates: the adjoints of
/// `localize_from_fock`'s three arguments, each a caller's buffer in that
/// argument's own layout, so that the valence columns of a whole `C̄_occ`
/// and an `F̄_ao` other stages add to can be passed as they are.
#[derive(Debug)]
pub struct LocalizeAdjoint<'a> {
    /// `C̄_val`, `nao × n`.
    pub c_val: &'a mut [f64],
    /// The AO dipoles', three `nao × nao`; what is added is symmetric.
    pub dipoles: &'a mut [f64],
    /// `F̄_ao`, `nao × nao`; what is added is symmetric.
    pub f_ao: &'a mut [f64],
}

/// The adjoint of `localize_from_fock(dipoles, nao, c_val, f_ao, ..)`, whose
/// result `localized` is, converged: from `C̄_loc` (`c_loc_bar`, `nao × n`)
/// and `F̄_ij` (`fock_bar`, `n × n`, symmetrized here) to its arguments',
/// accumulated into `out`. The dipoles' origin does not move, and the
/// centroids have no adjoint: only the frozen maps read them.
///
/// # Errors
///
/// [`boys::solve`]'s, `out` untouched: the orbitals are not at an isolated
/// maximum.
#[debug_requires(eq!(dipoles.len(), 3 * nao * nao), "dipoles are three nao × nao")]
#[debug_requires(eq!(f_ao.len(), nao * nao), "f_ao is nao × nao")]
#[debug_requires(eq!(c_loc_bar.len(), localized.coefficients.len()), "c_loc_bar is C_loc's")]
#[debug_requires(eq!(fock_bar.len(), localized.fock.len()), "fock_bar is F_ij's")]
#[debug_requires(eq!(out.c_val.len(), c_loc_bar.len()), "out.c_val is nao × n")]
#[debug_requires(eq!(out.dipoles.len(), dipoles.len()), "out.dipoles is the dipoles'")]
#[debug_requires(eq!(out.f_ao.len(), f_ao.len()), "out.f_ao is F_ao's")]
#[debug_requires(
    is_stationary(localized, dipoles, nao),
    "the localization is converged"
)]
pub fn localize_adjoint(
    localized: &Localized,
    dipoles: &[f64],
    nao: usize,
    f_ao: &[f64],
    c_loc_bar: &[f64],
    fock_bar: &[f64],
    out: &mut LocalizeAdjoint,
) -> Result<()> {
    let n = localized.n;
    let (aa, an, nn) = ((nao, nao), (nao, n), (n, n));
    let c = &localized.coefficients;

    // F_ij = C_locᵀ F_ao C_loc.
    let fock_bar = symmetrized(fock_bar, n);
    let mut c_bar = c_loc_bar.to_vec();
    let c_fock = matmul(c, an, false, &fock_bar, nn, false);
    add(
        &mut c_bar,
        2.0,
        &matmul(f_ao, aa, false, &c_fock, an, false),
    );

    // H z = −(Λ_ji − Λ_ij), Λ = C_locᵀ C̄_loc: what a turn i → i + κ j,
    // j → j − κ i does to the energy.
    let lambda = matmul(c, an, true, &c_bar, an, false);
    let mut turn = vec![0.0; boys::pair_count(n)];
    for j in 1..n {
        for i in 0..j {
            turn[boys::pair_index(i, j)] = lambda[i + j * n] - lambda[j + i * n];
        }
    }
    let m_c: Vec<Vec<f64>> = dipoles
        .chunks_exact((nao * nao).max(1))
        .map(|m| matmul(m, aa, false, c, an, false))
        .collect();
    let d = in_lmos(c, &m_c, nao, n);
    let z = boys::solve(&d, n, &turn, SOLVE_TOLERANCE)?;

    // Σ_{i<j} z_ij d(4 Q_ij) at fixed U, through D^x = C_locᵀ M^x C_loc.
    let mut dipole_bars = Vec::with_capacity(3);
    for (dx, m_c) in d.chunks_exact((n * n).max(1)).zip(&m_c) {
        let mut d_bar = vec![0.0; n * n];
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
        add(&mut c_bar, 2.0, &matmul(m_c, an, false, &d_bar, nn, false));
        dipole_bars.push(matmul(c, an, false, &d_bar, nn, false));
    }

    // Only now the targets.
    for (target, c_d) in out
        .dipoles
        .chunks_exact_mut((nao * nao).max(1))
        .zip(&dipole_bars)
    {
        let m_bar = matmul(c_d, an, false, c, an, true);
        add(target, 1.0, &symmetrized(&m_bar, nao));
    }
    let f_bar = matmul(&c_fock, an, false, c, an, true);
    add(out.f_ao, 1.0, &symmetrized(&f_bar, nao));
    let c_val_bar = matmul(&c_bar, an, false, &localized.unitary, nn, true);
    add(out.c_val, 1.0, &c_val_bar);
    Ok(())
}

/// The largest `|Q_ij|` of `localized` is at most [`STATIONARY`] of its
/// largest squared centroid distance.
fn is_stationary(localized: &Localized, dipoles: &[f64], nao: usize) -> bool {
    let (n, c) = (localized.n, &localized.coefficients);
    let m_c: Vec<Vec<f64>> = dipoles
        .chunks_exact((nao * nao).max(1))
        .map(|m| matmul(m, (nao, nao), false, c, (nao, n), false))
        .collect();
    let q = boys::gradient(&in_lmos(c, &m_c, nao, n), n);
    let r = &localized.centroids;
    let mut furthest = 0.0_f64;
    for (j, b) in r.iter().enumerate() {
        for a in &r[..j] {
            furthest = furthest.max((0..3).map(|x| (a[x] - b[x]).powi(2)).sum());
        }
    }
    q.iter().all(|q| q.abs() <= STATIONARY * furthest)
}

/// `D^x = C_locᵀ (M^x C_loc)`, three symmetric `n × n`.
fn in_lmos(c: &[f64], m_c: &[Vec<f64>], nao: usize, n: usize) -> Vec<f64> {
    m_c.iter()
        .flat_map(|m_c| symmetrized(&matmul(c, (nao, n), true, m_c, (nao, n), false), n))
        .collect()
}

/// `(A + Aᵀ) / 2` of the `n × n` `a`.
fn symmetrized(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|k| 0.5 * (a[k] + a[k / n + (k % n) * n]))
        .collect()
}

/// `y += factor x`.
fn add(y: &mut [f64], factor: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += factor * x);
}
