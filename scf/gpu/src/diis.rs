//! The DIIS wiring of the loop: the history's ceilings, which the step's
//! table is checked against, the ring's size and half, the cursor's
//! one departure from `fb-diis`' plain turn, the guess's pair dropped
//! under EDIIS, and the stall that hands `"diis+gdm"` and `"diis+trah"`
//! over.

use fb_diis::{Diis, FB_DIIS_SOLVE_MAX_DIM, FB_EDIIS_SOLVE_MAX_HISTORY};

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

/// A DIIS turn progresses when its residual `‖e‖` is under this fraction
/// of the least before it. In the default loop's runs of the hard cases
/// (`tools/scf_hard_cases.py`; `docs/programming_model.md`, "The MainBus
/// and its steps") a healthy
/// turn cuts the least by a factor of 1.1 to 10 or more, and the few that
/// do not (F2's turns 3 and 6, N2's turn 8) are lone, followed by a cut;
/// on ethylene at the MECI the residual sits within 5% of 1.27e-6 from
/// turn 12 on.
pub(crate) const STALL_PROGRESS: f64 = 0.9;

/// The DIIS turns in a row without progress that are a stall. The
/// healthy runs' longest lapse is one turn; three leaves a margin of two
/// and still ends ethylene's DIIS at turn 14, on its plateau, before its
/// subspace turns singular at turn 15 and the extrapolation wanders 30 to
/// 40 turns with `‖e‖` up to 4e-3.
pub(crate) const STALL_TURNS: usize = 3;

/// The DIIS residual's stall: the least `‖e‖` since the count started
/// and the turns since it was last cut by [`STALL_PROGRESS`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stall {
    least: f64,
    lapse: usize,
}

impl Stall {
    /// A count with nothing seen: the next turn's residual is its least.
    pub(crate) fn new() -> Self {
        Self {
            least: f64::INFINITY,
            lapse: 0,
        }
    }

    /// Whether the turn whose residual is `norm` ends a stall: the
    /// [`STALL_TURNS`]th in a row not under [`STALL_PROGRESS`] of the
    /// least before it.
    pub(crate) fn stalled(&mut self, norm: f64) -> bool {
        if norm < STALL_PROGRESS * self.least {
            self.lapse = 0;
        } else {
            self.lapse += 1;
        }
        self.least = self.least.min(norm);
        self.lapse >= STALL_TURNS
    }
}

#[cfg(test)]
mod tests {
    use fb_diis::Diis;

    use super::{Stall, drop_the_guess};

    /// The residuals of the default loop's DIIS turns after the guess's,
    /// cc-pVDZ over cc-pVDZ-JKFIT from SAD (GH200, CUDA): no healthy run
    /// stalls, F2's and N2's rises and slow steps included, and ethylene
    /// at the MECI stalls at turn 14, on its plateau, before the singular
    /// restart at turn 15.
    #[test]
    fn a_stall_is_ethylenes_plateau_and_no_healthy_runs_lapse() {
        let first_stall = |norms: &[f64]| {
            let mut stall = Stall::new();
            norms.iter().position(|&e| stall.stalled(e)).map(|i| i + 1)
        };
        let healthy: [(&str, &[f64]); 6] = [
            (
                "water",
                &[
                    7.762e-1, 3.965e-1, 3.492e-2, 7.820e-3, 1.556e-3, 2.453e-4, 2.774e-5, 7.127e-6,
                    1.070e-6, 9.111e-8,
                ],
            ),
            (
                "benzene",
                &[
                    7.884e-1, 2.739e-1, 9.374e-2, 5.486e-3, 8.631e-4, 1.479e-4, 1.559e-5, 1.701e-6,
                    2.613e-7, 2.906e-8,
                ],
            ),
            (
                "gly10",
                &[
                    3.166, 2.095, 3.279e-1, 1.216e-1, 3.266e-2, 1.579e-2, 6.811e-3, 2.221e-3,
                    6.145e-4, 2.008e-4, 7.293e-5, 1.751e-5, 6.014e-6, 2.715e-6, 9.070e-7, 3.862e-7,
                    1.453e-7, 8.279e-8,
                ],
            ),
            (
                "f2",
                &[
                    2.681e-1, 2.396e-1, 2.387e-1, 1.833e-1, 1.352e-1, 1.423e-1, 6.330e-2, 4.759e-3,
                    2.517e-3, 4.586e-5, 3.395e-6, 1.014e-6, 2.946e-7, 9.275e-8,
                ],
            ),
            (
                "n2",
                &[
                    9.270e-2, 7.466e-2, 2.485e-2, 1.082e-3, 6.181e-5, 9.931e-6, 4.341e-6, 1.529e-5,
                    1.222e-7, 6.280e-9,
                ],
            ),
            (
                "c2",
                &[
                    1.293e-1, 9.639e-2, 3.809e-2, 1.839e-3, 1.474e-4, 1.373e-5, 2.586e-6, 6.823e-7,
                    4.216e-8,
                ],
            ),
        ];
        for (case, norms) in healthy {
            assert_eq!(first_stall(norms), None, "{case}");
        }
        let ethylene = [
            4.640e-1, 1.458e-1, 4.832e-2, 8.534e-3, 2.806e-3, 5.841e-4, 8.324e-5, 2.120e-5,
            5.314e-6, 1.918e-6, 1.338e-6, 1.269e-6, 1.265e-6, 1.265e-6, 1.265e-6,
        ];
        assert_eq!(first_stall(&ethylene), Some(14));
    }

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
