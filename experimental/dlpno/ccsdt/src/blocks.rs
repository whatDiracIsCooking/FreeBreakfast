//! A triple's fitted three-index integrals in its TNOs (#6241).
//!
//! [`TripleBlocks`] is `../ccsd`'s `Blocks` with three ends, and [`blocks`]
//! makes it, with the SCF's Fock blocks, from the same transformed integrals
//! as a pair's. `notes/blocks.md` is the account.

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, lt};
use fb_dlpno_ccsd::dress::FockBlocks;
use fb_dlpno_ccsd::pno_integrals::{Blocks, Source};

use crate::overlaps::Overlaps;

/// The blocks of one triple ijk: `pair` holds i, j and k, an end e is 0, 1 or
/// 2, and a k of `occ` is one of `Overlaps::occ`'s list.
pub type TripleBlocks = Blocks<3>;

/// Triple `t`'s undressed blocks and Fock blocks in its space of `overlaps`,
/// over its occupied list and its fitting domain. `lmo_fock` is the LMOs'
/// Fock matrix, `n_lmo × n_lmo`, hartree.
///
/// # Errors
///
/// A metric block that is not positive definite.
#[debug_requires(lt!(t, overlaps.spaces.len()), "t is a triple")]
#[debug_requires(eq!(lmo_fock.len(), overlaps.bases.n_lmo.pow(2)), "lmo_fock is n_lmo × n_lmo")]
pub fn blocks(
    source: &Source<'_>,
    overlaps: &Overlaps<'_>,
    t: usize,
    lmo_fock: &[f64],
) -> Result<(TripleBlocks, FockBlocks)> {
    let (triple, space) = (&overlaps.triples.triples[t], &overlaps.spaces[t]);
    let blocks = source.blocks(triple.lmos, space, &overlaps.occ[t], &triple.aux)?;
    let fock = FockBlocks::scf(&blocks, space, lmo_fock);
    Ok((blocks, fock))
}
