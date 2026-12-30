//! Builds b^A at a QD state (`docs/nevpt2_cubic.md`, "The 2n+1 form", eqs.
//! bx and zetax, "A QD state").
//!
//! It is D_A L[W^P]_x at the QD state's multipliers over a run of
//! coordinates, in the fixture's own frame, as the sum of L's shares.
//!
//! - **N's**, [`super::qd_n_share`], and **E_ρ's** at ρ = W^P,
//!   [`super::rho_share`]: the (κ_nr, {ξ_r}, Θ) rows and the κ_oo rows.
//! - **Z's**, [`super::qd_z_share`]: its joint part and its frame part on
//!   the (κ_nr, {ξ_r}, Θ) rows; its κ_oo rows are zero.
//! - **The pairs'**, [`super::qd_pairs_share`], at p_sr = 2 (w_r − w_s)
//!   Θ_sr + ζ_sr: both kinds of row.
//!
//! At equal weights the pair rows are the rotations θ_sr, whose block
//! ζ^A reads (eq. zetax), p_sr = ζ_sr.

use contracts::debug_requires;
use fb_core::eq;

use super::qd_n_share::QdNShare;
use super::qd_pairs_share::QdPairsShare;
use super::rho_share::QdRhoShare;
use super::source::Source;
use super::z_share::ZShare;

/// b^A over the coordinates of the shares, each at the same point along
/// the same x^A, in [`QdNShare`]'s layout.
#[debug_requires(
    eq!(rho.rows.len(), n.rows.len())
        && eq!(z.joint.len(), n.rows.len())
        && eq!(z.frame.len(), n.rows.len())
        && eq!(pairs.rows.len(), n.rows.len()),
    "the shares are over the same coordinates and rows"
)]
#[debug_requires(
    eq!(rho.koo.len(), n.koo.len()) && eq!(pairs.koo.len(), n.koo.len()),
    "the shares' κ_oo rows are over the same coordinates"
)]
pub fn qd_source(n: QdNShare, rho: &QdRhoShare, z: &ZShare, pairs: &QdPairsShare) -> Source {
    let QdNShare { mut rows, mut koo } = n;
    let others = rho.rows.iter().zip(&z.joint).zip(&z.frame).zip(&pairs.rows);
    for (b, (((e, joint), frame), t)) in rows.iter_mut().zip(others) {
        *b += e + joint + frame + t;
    }
    for (b, (e, t)) in koo.iter_mut().zip(rho.koo.iter().zip(&pairs.koo)) {
        *b += e + t;
    }
    Source { rows, koo }
}
