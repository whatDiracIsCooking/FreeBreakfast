//! Holds XDW and RMS, the dynamically weighted multistate forms
//! (`docs/caspt2.md`, "The multistate forms").
//!
//! The module holds the dynamic weights ω over XMS's rotated states
//! ([`weights`]), from which each rotated state takes its own Fock, its
//! own canonical core and virtuals and its own E0, the rest XMS's
//! machinery ([`super::rotation`] to [`super::effective_hamiltonian`])
//! state by state.
//!
//! ```text
//! ω_IJ = exp(−ζ (H_ĨĨ − H_J̃J̃)²) / Σ_K exp(−ζ (H_ĨĨ − H_K̃K̃)²)
//! D_I  = Σ_J ω_IJ γ_J̃          E0_Ĩ = ⟨Ĩ|F̂_I|Ĩ⟩
//! ```
//!
//! H_ĨĨ = ⟨Ĩ|H|Ĩ⟩ is the diagonal of Uᵀ R U ([`super::rotation`]'s U).
//! **RMS is ζ = ∞**: ω the identity, each state's Fock that of its own
//! γ_Ĩ; it reads no ζ of its own. **At ζ = 0** every row is the equal
//! average, so every D_I is XMS's density when the reference's weights are
//! equal, and only then.
//!
//! **Each state's frame**: D_I is [`super::average_dm1`] at ω's row I over
//! the rotated states' [`super::model_dm1`], its Fock [`super::fock`], the
//! core and the virtuals canonical over it by [`super::canonicalize`], B's
//! MO blocks and F^I turned with them, and E0_Ĩ [`super::Canonical::e0`]
//! at γ_Ĩ, over a RAS reference its F̂′'s ([`super::block_diagonal`]), U
//! XMS's over f_tu whole; the state is solved there ([`super::solve()`]).
//! A core or virtual rotation leaves a CAS or RAS state unchanged, so C_IJ = ⟨Ĩ|H|Ψ1_J̃⟩ is
//! [`super::couplings`] over J̃'s frame, the ket's, and H_eff
//! [`super::effective_hamiltonian`]'s, C not symmetric and symmetrized as
//! XMS's is.

use contracts::debug_requires;
use fb_core::{eq, le};

/// Returns the dynamic weights ω, row-major `n²`, over the `n` rotated
/// states' H_ĨĨ `h` at the exponent `zeta`, each row summing to 1.
///
/// `f64::INFINITY` is RMS, the identity at distinct H_ĨĨ (the module's ω,
/// its `0 · ∞` on the diagonal read as the limit's 1).
///
/// ```
/// use fb_mrpt::caspt2::xdw::weights;
///
/// // ζ = 0: each row the equal average; ζ = ∞ (RMS): the identity.
/// assert_eq!(weights(&[-76.0, -75.7], 0.0), [0.5; 4]);
/// assert_eq!(weights(&[-76.0, -75.7], f64::INFINITY), [1.0, 0.0, 0.0, 1.0]);
/// ```
#[debug_requires(le!(1, h.len()), "at least one state")]
#[debug_requires(le!(0.0, zeta), "ζ is not negative")]
#[must_use]
pub fn weights(h: &[f64], zeta: f64) -> Vec<f64> {
    let n = h.len();
    let gauss = |i: usize, j: usize| {
        let d = h[i] - h[j];
        if d == 0.0 { 1.0 } else { (-zeta * d * d).exp() }
    };
    (0..n)
        .flat_map(|i| {
            // The row's own term is 1, so its sum is at least 1.
            let sum: f64 = (0..n).map(|k| gauss(i, k)).sum();
            (0..n).map(move |j| gauss(i, j) / sum)
        })
        .collect()
}

/// ω's adjoint: the bar on H_ĨĨ of the bar `omega_bar` on
/// [`weights`]`(h, zeta)`, row-major `n²`.
///
/// ```text
/// q_IJ = ω_IJ (ω̄_IJ − Σ_K ω_IK ω̄_IK)           d_IJ = H_ĨĨ − H_J̃J̃
/// H̄_I  = −2 ζ Σ_J d_IJ (q_IJ + q_JI)            Σ_I H̄_I = 0
/// ```
///
/// RMS's ω is constant, so its bar is 0.
///
/// ```
/// use fb_mrpt::caspt2::xdw::weights_adjoint;
///
/// // A bar constant along each row meets rows that sum to 1.
/// assert_eq!(weights_adjoint(&[-76.0, -75.7], 5.0, &[2.0, 2.0, 1.0, 1.0]), [0.0; 2]);
/// assert_eq!(weights_adjoint(&[-76.0, -75.7], f64::INFINITY, &[1.0, 2.0, 3.0, 4.0]), [0.0; 2]);
/// ```
#[debug_requires(le!(1, h.len()), "at least one state")]
#[debug_requires(le!(0.0, zeta), "ζ is not negative")]
#[debug_requires(eq!(omega_bar.len(), h.len().pow(2)), "ω̄ is n × n")]
#[must_use]
pub fn weights_adjoint(h: &[f64], zeta: f64, omega_bar: &[f64]) -> Vec<f64> {
    let n = h.len();
    if zeta.is_infinite() {
        return std::iter::repeat_n(0.0, n).collect();
    }
    let omega = weights(h, zeta);
    let q: Vec<f64> = (0..n * n)
        .map(|ij| {
            let row = ij / n * n..(ij / n + 1) * n;
            let mean: f64 = (omega[row.clone()].iter().zip(&omega_bar[row]))
                .map(|(w, bar)| w * bar)
                .sum();
            omega[ij] * (omega_bar[ij] - mean)
        })
        .collect();
    (0..n)
        .map(|i| {
            let share = |j: usize| (h[i] - h[j]) * (q[i * n + j] + q[j * n + i]);
            -2.0 * zeta * (0..n).map(share).sum::<f64>()
        })
        .collect()
}
