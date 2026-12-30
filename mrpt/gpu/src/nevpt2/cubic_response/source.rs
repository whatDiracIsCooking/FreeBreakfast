//! Builds b^A at one root (`docs/nevpt2_cubic.md`, "The 2n+1 form", eq.
//! bx), the multiplier response's right-hand side.
//!
//! It is D_A L_x at the gradient's multipliers over a run of coordinates,
//! in the gradient's own frame, as the sum of L's shares.
//!
//! - **N's**, [`super::n_share`]: the (κ_nr, c) rows and the κ_oo rows.
//! - **Z·g's**, [`super::z_share`]: its joint part and its frame part on
//!   the (κ_nr, c) rows; its κ_oo rows are zero.
//! - **E_cas's** is the CP-CASSCF's own residual at one root, G^A + 𝒜 x^A
//!   on the (κ_nr, c) rows and zero on the κ_oo rows, so it is stated zero
//!   and not formed.

use contracts::debug_requires;
use fb_core::eq;

use super::n_share::NShare;
use super::z_share::ZShare;

/// What [`source`] returns, in [`NShare`]'s layout, and
/// [`super::qd_source::qd_source`], in its shares'.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Source {
    /// The (κ_nr, c) rows, a coordinate's column after another.
    pub rows: Vec<f64>,
    /// The κ_oo rows, `n_mo²` a coordinate, as
    /// [`super::zc_response::zc_response`] takes them.
    pub koo: Vec<f64>,
}

/// b^A over the coordinates of `n` and `z`, the shares at the same point
/// along the same x^A.
#[debug_requires(
    eq!(z.joint.len(), n.rows.len()) && eq!(z.frame.len(), n.rows.len()),
    "the shares are over the same coordinates and rows"
)]
pub fn source(n: NShare, z: &ZShare) -> Source {
    let NShare { mut rows, koo } = n;
    for ((b, joint), frame) in rows.iter_mut().zip(&z.joint).zip(&z.frame) {
        *b += joint + frame;
    }
    Source { rows, koo }
}
