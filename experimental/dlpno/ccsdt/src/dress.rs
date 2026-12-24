//! A triple's blocks and Fock matrix dressed by the singles (#6244).
//!
//! [`dress()`] is `../ccsd`'s dressing over three ends: the singles of the
//! triple's list in its TNOs, and the Coulomb vector over the molecule's
//! whole fitting set, which is a pair's. `notes/dress.md` is the account.

use contracts::debug_requires;
use fb_core::{eq, lt};
use fb_dlpno_ccsd::dress::{self, FockBlocks};

use crate::blocks::TripleBlocks;
use crate::overlaps::{Overlaps, Target};

/// Triple `t`'s undressed `blocks` and `fock` with the singles folded in.
///
/// `to` is [`Overlaps::target`]`(t)`, `t1` holds each LMO's singles in its
/// own space, and `x` is `fb_dlpno_ccsd::dress::coulomb`'s vector of them,
/// made once for every triple. Zero singles return both unchanged, to the
/// bit.
#[debug_requires(lt!(t, overlaps.occ.len()), "t is a triple")]
#[debug_requires(eq!(blocks.pair, overlaps.triples.triples[t].lmos), "the blocks are t's")]
#[debug_requires(eq!(to.len(), blocks.n), "to is t's space")]
#[must_use]
pub fn dress(
    overlaps: &Overlaps<'_>,
    t: usize,
    to: &Target,
    blocks: &TripleBlocks,
    fock: &FockBlocks,
    t1: &[Vec<f64>],
    x: &[f64],
) -> (TripleBlocks, FockBlocks) {
    dress::dress(blocks, fock, &overlaps.singles_in(t, to, t1), x)
}
