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
use fb_core::le;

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
