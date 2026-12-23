//! The term `ladder` of the doubles residual, `Σ_cd t_ij^cd (ac|bd)~`
//! (#5739; `notes/equations.md`), entirely inside the pair's PNOs and never
//! through the four-index integral. `notes/r2_ladder.md` has the costs.

use contracts::debug_requires;
use fb_core::eq;

use crate::dress::swapped;
use crate::linalg::matmul;
use crate::pno_integrals::PairBlocks;

/// The term of the pair of the dressed `blocks` with amplitudes `t`
/// (`t_ij^ab` at `a + n b`), in the same layout.
#[debug_requires(eq!(t.len(), blocks.n * blocks.n), "t is over the pair's orbitals")]
#[must_use]
pub fn ladder_term(blocks: &PairBlocks, t: &[f64]) -> Vec<f64> {
    let (naux, n) = (blocks.naux(), blocks.n);
    let d = (naux * n, n);
    // Y^K_ad = Σ_c B̃^K_ac t_ij^cd, then Σ_Kd Y^K_ad B̃^K_bd.
    let y = swapped(&matmul(&blocks.vv, d, false, t, (n, n), false), naux, n);
    matmul(&y, d, true, &swapped(&blocks.vv, naux, n), d, false)
}
