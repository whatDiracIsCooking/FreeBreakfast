//! The DIIS wiring of the loop: the history's ceilings, which the step's
//! table is checked against, the ring's size and half, and the cursor's
//! one departure from `fb_recipes::diis`' plain turn, the guess's pair dropped
//! under EDIIS.

use fb_recipes::diis::{Diis, FB_DIIS_SOLVE_MAX_DIM, FB_EDIIS_SOLVE_MAX_HISTORY};

use crate::{Accelerator, Options};

/// `[scf] diis_history`'s ceiling: the bordered solve's largest order less
/// its border.
pub const DIIS_HISTORY_MAX: usize = FB_DIIS_SOLVE_MAX_DIM as usize - 1;

/// `[scf] diis_history`'s ceiling with `accelerator = "ediis+cdiis"`: the
/// EDIIS solve's, whose faces double with each pair.
pub const EDIIS_HISTORY_MAX: usize = FB_EDIIS_SOLVE_MAX_HISTORY as usize;

/// The DIIS ring's size and whether it holds the energy half.
pub(crate) fn ring(options: &Options) -> (usize, bool) {
    (
        options.diis_history,
        options.accelerator == Accelerator::EdiisCdiis,
    )
}

/// The cursor after turn `iteration` (counted from one): with EDIIS
/// (`ediis`), on a fresh run from the guess's factor (`from_factor`), the
/// first turn's pair, the guess's, leaves the history, which starts again
/// at the first Roothaan density. The SAD density is not idempotent and
/// its energy no upper bound (the crate doc's
/// `[scf] accelerator = "ediis+cdiis"`).
pub(crate) fn drop_the_guess(diis: &mut Diis, ediis: bool, from_factor: bool, iteration: usize) {
    if ediis && from_factor && iteration == 1 {
        diis.reset(1.0);
    }
}

#[cfg(test)]
mod tests {
    use fb_recipes::diis::Diis;

    use super::drop_the_guess;

    /// With EDIIS on a fresh run from the guess's factor, the second turn
    /// is a new ring's first (column 0, one pair held, unit scale): the
    /// guess's pair is gone, and the turns after it are the new ring's.
    /// Without EDIIS, or from orbitals or a replay, every turn is the
    /// unbroken ring's.
    #[test]
    fn the_guess_pair_leaves_the_ediis_history_after_the_first_turn() {
        let cap = 8;
        let unbroken = |turns: usize| {
            let mut diis = Diis::new(cap);
            (0..turns).map(|_| diis.advance()).collect::<Vec<_>>()
        };
        for (ediis, from_factor) in [(true, true), (true, false), (false, true), (false, false)] {
            let mut diis = Diis::new(cap);
            let turns: Vec<_> = (1..=cap + 2)
                .map(|iteration| {
                    let turn = diis.advance();
                    drop_the_guess(&mut diis, ediis, from_factor, iteration);
                    turn
                })
                .collect();
            let expected = if ediis && from_factor {
                [&unbroken(1)[..], &unbroken(cap + 1)[..]].concat()
            } else {
                unbroken(cap + 2)
            };
            assert_eq!(
                turns, expected,
                "ediis {ediis}, from the factor {from_factor}"
            );
        }
    }
}
