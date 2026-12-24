//! A pair's PNO stage to first order at a fixed count (#6097;
//! `../README.md`, "The Hessian", "The frames" and "The forward tangents"),
//! the tangent of `fb_dlpno_mp2::pno`'s functions along one direction v.
//!
//! The stage's [`Input`] (k, ε, `F_ii`, `F_jj`, in the domain's PAOs) moves
//! by a [`PnoInputTangent`], whose `φ^v` is a whole symmetric matrix:
//! `φ = diag(ε)` holds at the reference alone. In order:
//!
//! - [`amplitudes_tangent`]: the semicanonical amplitudes' `t^v` and the
//!   pair density's `D^v`;
//! - [`pnos_tangent`]: the PNOs' `d^v`, `f^v` and `(dᵀ k d)^v`;
//! - [`correction_tangent`]: `ΔE_PNO`'s derivative.
//!
//! **The frame.** The kept space turns into the dropped one and does nothing
//! else: `dᵀ d^v = 0`, so f does not stay diagonal and no `1 / (e_a − e_b)`
//! or `1 / (n_a − n_b)` inside a set appears. Only what a rotation of the
//! PNOs leaves alone (`d dᵀ`, `d f dᵀ`) is `Pnos::at_count`'s derivative.
//!
//! `notes/pno.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::pno::{Pnos, amplitudes, contravariant, pair_density};
use fb_dlpno_mp2_gradient::pno::{Input, InputAdjoint, PnoAdjoint, correction};

/// An [`Input`]'s derivative along v.
#[derive(Clone, Debug)]
pub struct PnoInputTangent {
    /// `k^v`, column-major `n × n`.
    pub exchange: Vec<f64>,
    /// `φ^v` of the whole PAO Fock block, column-major `n × n`, symmetric.
    pub fock: Vec<f64>,
    /// `F_ii^v`.
    pub f_ii: f64,
    /// `F_jj^v`; `F_ii^v` again for i = j.
    pub f_jj: f64,
}

/// The semicanonical amplitudes and pair density of an [`Input`], and their
/// derivatives along v, each column-major `n × n`.
#[derive(Clone, Debug)]
pub struct AmplitudesTangent {
    /// t, `fb_dlpno_mp2::pno::amplitudes`.
    pub amplitudes: Vec<f64>,
    /// `t^v`.
    pub amplitudes_v: Vec<f64>,
    /// D, `fb_dlpno_mp2::pno::pair_density`.
    pub density: Vec<f64>,
    /// `D^v`, symmetric to the bit.
    pub density_v: Vec<f64>,
}

/// A pair's PNOs' derivatives along v, `m` of them over `n` PAOs.
#[derive(Clone, Debug)]
pub struct PnosTangent {
    /// `d^v`, laid out as `Pnos::transform`, `n × m`; `dᵀ d^v = 0`.
    pub transform: Vec<f64>,
    /// `f^v` of the whole `f = dᵀ φ d`, column-major `m × m`, symmetric to
    /// the bit. f itself is `diag(Pnos::energies)`.
    pub fock: Vec<f64>,
    /// `(dᵀ k d)^v`, column-major `m × m`.
    pub exchange: Vec<f64>,
    /// The density's eigenvectors at the cut and their turn across it, for
    /// `subspace`; none when nothing is dropped, or nothing kept.
    pub cut: Option<Cut>,
}

/// A pair density's eigendecomposition at the frozen count, and the kept
/// space's turn along v.
#[derive(Clone, Debug)]
pub struct Cut {
    /// All `n` occupations, ascending: the `n − m` dropped `n_x`, then the
    /// `m` kept `n_a`.
    pub occupations: Vec<f64>,
    /// Their eigenvectors, column-major `n × n`: X, then U.
    pub vectors: Vec<f64>,
    /// `W = Uᵀ d`, the recanonicalization, `m × m`; held, `W^v = 0`.
    pub canonical: Vec<f64>,
    /// `θ_xa = (Xᵀ D^v U)_xa / (n_a − n_x)`, `(n − m) × m`: `U^v = X θ`,
    /// `X^v = −U θᵀ`.
    pub turn: Vec<f64>,
}

impl Cut {
    /// The number of occupations dropped, `n − m`.
    #[must_use]
    pub fn dropped(&self) -> usize {
        self.occupations.len() - self.canonical.len().isqrt()
    }

    /// The dropped eigenvectors X, `n × (n − m)`, and the kept U, `n × m`.
    #[must_use]
    pub fn split(&self) -> (&[f64], &[f64]) {
        self.vectors
            .split_at(self.occupations.len() * self.dropped())
    }

    /// The smallest kept occupation less the largest dropped, positive.
    #[must_use]
    pub fn gap(&self) -> f64 {
        let dropped = self.dropped();
        self.occupations[dropped] - self.occupations[dropped - 1]
    }
}

/// The smallest gap across the cut divided by, relative to the largest
/// occupation: `../mp2_gradient`'s `pno::subspace`'s.
const GAP: f64 = 1e-10;

/// The semicanonical amplitudes and the pair density to first order:
/// `φ t + t φ − (F_ii + F_jj) t = −k` differentiated at a diagonal φ,
///
/// `t^v = −[k^v + φ^v t + t φ^v − (F_ii^v + F_jj^v) t] / Δ`,
///
/// and `D^v` by the product rule.
#[debug_requires(
    eq!(input.exchange.len(), input.energies.len() * input.energies.len()),
    "the exchange block is n × n"
)]
#[debug_requires(eq!(input_v.exchange.len(), input.exchange.len()), "k^v is n × n")]
#[debug_requires(eq!(input_v.fock.len(), input.exchange.len()), "φ^v is n × n")]
#[must_use]
pub fn amplitudes_tangent(input: &Input<'_>, input_v: &PnoInputTangent) -> AmplitudesTangent {
    let n = input.energies.len();
    let diagonal = input.pair[0] == input.pair[1];
    let t = amplitudes(input.exchange, input.energies, input.f_ii, input.f_jj);
    let mut source = input_v.exchange.clone();
    let phi_t = matmul(&input_v.fock, (n, n), false, &t, (n, n), false);
    let t_phi = matmul(&t, (n, n), false, &input_v.fock, (n, n), false);
    add(&mut source, 1.0, &phi_t);
    add(&mut source, 1.0, &t_phi);
    add(&mut source, -(input_v.f_ii + input_v.f_jj), &t);
    let t_v = amplitudes(&source, input.energies, input.f_ii, input.f_jj);

    // D = T̃ᵀ t + T̃ tᵀ, and t → T̃ is linear.
    let tilde = contravariant(&t, n, diagonal);
    let tilde_v = contravariant(&t_v, n, diagonal);
    let mut product = matmul(&tilde_v, (n, n), true, &t, (n, n), false);
    for (a, b, inner) in [
        (&tilde, &t_v, true),
        (&tilde_v, &t, false),
        (&tilde, &t_v, false),
    ] {
        add(
            &mut product,
            1.0,
            &matmul(a, (n, n), inner, b, (n, n), !inner),
        );
    }
    AmplitudesTangent {
        density: pair_density(&t, n, diagonal),
        density_v: symmetrized(&product, n),
        amplitudes: t,
        amplitudes_v: t_v,
    }
}

/// The PNOs to first order at a fixed count, from `density_v`, D's
/// derivative, and the input's: `d^v = X θ W`,
/// `θ_xa = u_xᵀ D^v u_a / (n_a − n_x)`, the rotation among the kept PNOs
/// zero; `f^v` and `(dᵀ k d)^v` by the product rule. `pnos` is
/// [`Pnos::at_count`]'s of `density`, whose eigendecomposition this redoes
/// and returns in [`PnosTangent::cut`].
///
/// # Errors
///
/// [`Error::numerical`], naming the pair and the two occupations, if the
/// smallest kept and the largest dropped are within `1e-10` of the largest
/// occupation; and if the eigendecomposition does not converge.
#[debug_requires(eq!(input.energies.len(), pnos.n), "one energy per PAO")]
#[debug_requires(eq!(input.exchange.len(), pnos.n * pnos.n), "the exchange block is n × n")]
#[debug_requires(eq!(input_v.exchange.len(), pnos.n * pnos.n), "k^v is n × n")]
#[debug_requires(eq!(input_v.fock.len(), pnos.n * pnos.n), "φ^v is n × n")]
#[debug_requires(eq!(density.len(), pnos.n * pnos.n), "density is n × n")]
#[debug_requires(eq!(density_v.len(), pnos.n * pnos.n), "density_v is n × n")]
pub fn pnos_tangent(
    input: &Input<'_>,
    input_v: &PnoInputTangent,
    pnos: &Pnos,
    density: &[f64],
    density_v: &[f64],
) -> Result<PnosTangent> {
    let (n, m) = (pnos.n, pnos.len());
    let d = &pnos.transform;
    let cut = cut(input.pair, density, pnos, density_v)?;
    let d_v = cut.as_ref().map_or_else(
        || vec![0.0; n * m],
        |cut| {
            let turned = matmul(&cut.turn, (n - m, m), false, &cut.canonical, (m, m), false);
            matmul(cut.split().0, (n, n - m), false, &turned, (n - m, m), false)
        },
    );

    // f^v = dᵀ φ^v d + d^vᵀ φ d + its transpose, φ = diag(ε).
    let phi_d: Vec<f64> = (0..n * m).map(|x| input.energies[x % n] * d[x]).collect();
    let mut f_v = matmul(&d_v, (n, m), true, &phi_d, (n, m), false);
    f_v.iter_mut().for_each(|x| *x *= 2.0);
    let phi_v_d = matmul(&input_v.fock, (n, n), false, d, (n, m), false);
    add(
        &mut f_v,
        1.0,
        &matmul(d, (n, m), true, &phi_v_d, (n, m), false),
    );

    // (dᵀ k d)^v = dᵀ (k^v d + k d^v) + d^vᵀ k d.
    let mut right = matmul(&input_v.exchange, (n, n), false, d, (n, m), false);
    add(
        &mut right,
        1.0,
        &matmul(input.exchange, (n, n), false, &d_v, (n, m), false),
    );
    let k_d = matmul(input.exchange, (n, n), false, d, (n, m), false);
    let mut k_v = matmul(d, (n, m), true, &right, (n, m), false);
    add(
        &mut k_v,
        1.0,
        &matmul(&d_v, (n, m), true, &k_d, (n, m), false),
    );
    Ok(PnosTangent {
        transform: d_v,
        fock: symmetrized(&f_v, m),
        exchange: k_v,
        cut,
    })
}

/// The cut of `density` at `pnos`' count, and its turn along `density_v`.
fn cut(pair: [usize; 2], density: &[f64], pnos: &Pnos, density_v: &[f64]) -> Result<Option<Cut>> {
    let (n, m) = (pnos.n, pnos.len());
    let dropped = n - m;
    if m == 0 || dropped == 0 {
        return Ok(None);
    }
    // Ascending: the dropped eigenvectors X first, then the kept U.
    let (values, vectors) = eigh(density, n)?;
    let (n_kept, n_dropped, n_max) = (values[dropped], values[dropped - 1], values[n - 1]);
    if n_kept - n_dropped <= GAP * n_max.abs() {
        return Err(Error::numerical(format!(
            "pair ({}, {}): the smallest kept occupation {n_kept:e} and the largest dropped \
             {n_dropped:e} are within {GAP:e} of the largest, {n_max:e}: the PNOs have no \
             derivative at this count",
            pair[0], pair[1]
        )));
    }
    let (x, u) = vectors.split_at(n * dropped);
    let canonical = matmul(u, (n, m), true, &pnos.transform, (n, m), false);
    let along = matmul(density_v, (n, n), false, u, (n, m), false);
    let mut turn = matmul(x, (n, dropped), true, &along, (n, m), false);
    over_gaps(&values, dropped, &mut turn);
    Ok(Some(Cut {
        occupations: values,
        vectors,
        canonical,
        turn,
    }))
}

/// The derivative of `ΔE_PNO(ij) = ε_ij[PAO] − ε_ij[PNO]` along v: its
/// partials, `fb_dlpno_mp2_gradient::pno::correction`'s, paired with the
/// input's tangent and `pnos_v`, `f̄` with the whole `f^v`. Both
/// semicanonical energies are stationary in their amplitudes, so no `t^v`
/// enters.
#[debug_requires(eq!(input.exchange.len(), pnos.n * pnos.n), "the exchange block is n × n")]
#[debug_requires(eq!(input_v.exchange.len(), pnos.n * pnos.n), "k^v is n × n")]
#[debug_requires(eq!(input_v.fock.len(), pnos.n * pnos.n), "φ^v is n × n")]
#[debug_requires(eq!(pnos_v.transform.len(), pnos.transform.len()), "d^v is n × m")]
#[must_use]
pub fn correction_tangent(
    input: &Input<'_>,
    input_v: &PnoInputTangent,
    pnos: &Pnos,
    pnos_v: &PnosTangent,
) -> f64 {
    let mut bar = InputAdjoint::zeros(pnos.n);
    let mut pno_bar = PnoAdjoint::zeros(pnos);
    correction(input, pnos, &mut bar, &mut pno_bar);
    dot(&bar.exchange, &input_v.exchange)
        + dot(&bar.fock, &input_v.fock)
        + bar.f_ii * input_v.f_ii
        + bar.f_jj * input_v.f_jj
        + dot(&pno_bar.transform, &pnos_v.transform)
        + dot(&pno_bar.fock, &pnos_v.fock)
}

/// Divides the `dropped × m` `rotation` by `n_a − n_x`, `occupations` the
/// `dropped` `n_x` and then the `m` `n_a`.
pub(crate) fn over_gaps(occupations: &[f64], dropped: usize, rotation: &mut [f64]) {
    let (n_x, n_a) = occupations.split_at(dropped);
    for (column, n_a) in rotation.chunks_exact_mut(dropped).zip(n_a) {
        column
            .iter_mut()
            .zip(n_x)
            .for_each(|(value, n_x)| *value /= n_a - n_x);
    }
}

/// `y += a x`.
pub(crate) fn add(y: &mut [f64], a: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
}

/// `(A + Aᵀ) / 2` of the column-major `n × n` `a`, symmetric to the bit.
pub(crate) fn symmetrized(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|x| 0.5 * (a[x] + a[x / n + (x % n) * n]))
        .collect()
}

/// `⟨A, B⟩ = Σ_ab A_ab B_ab`.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
