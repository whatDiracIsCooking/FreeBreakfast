//! The SCF's orbital signs on a card (tier 4): two SCFs of one input give
//! one C, each orbital's sign by `fb_recipes::orient_columns`, not
//! syevd's, which followed round-off from run to run (#1144).
//!
//! **The bar, by analysis, one run of each.** Two runs of one input differ
//! by the J/K pass's unordered sums, and each stops within its own
//! residual `r` of the same stationary point, so their Fock matrices in
//! the orbitals differ by at most `r_a + r_b`, and orbital `p` of one is
//! that of the other rotated by `κ_qp`, `|κ_qp| ≤ (r_a + r_b) / |ε_p −
//! ε_q|` at first order, toward every other orbital `q`. An element
//! moves by `Σ_q C_μq κ_qp`, at most `(r_a + r_b) / Δ · max_μ Σ_q
//! |C_μq|`, `Δ` the smallest gap between orbital energies: the bar on
//! `max |C_a − C_b|`. A column of opposite sign misses it by twice its
//! largest element, so every element larger than the bar has one sign in
//! both. Beside it, each run's C holds the convention itself: each
//! column's sign element (its first row within `10⁻⁶` of its largest
//! magnitude) positive. Water is C₂ᵥ: its b₂ orbitals hold the two
//! hydrogens' coefficients at magnitudes equal but for round-off and of
//! opposite signs, the tie the convention resolves to the earlier row.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;

use fb_steps::ScfStep;

/// Water's closed shell, cc-pVDZ over cc-pVDZ-JKFIT, run twice: C within
/// the bar of the module doc, so one sign pattern, and the convention in
/// each.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_scfs_of_water_give_one_c() {
    let (a, b) = (
        common::converged(common::chain("h2o.xyz")),
        common::converged(common::chain("h2o.xyz")),
    );
    let (a, b) = (a.plan.output(ScfStep), b.plan.output(ScfStep));
    let n = a.epsilon().len();
    let gap = a
        .epsilon()
        .windows(2)
        .map(|p| p[1] - p[0])
        .fold(f64::MAX, f64::min);
    let reach = (0..n)
        .map(|mu| (0..n).map(|q| a.c()[mu + n * q].abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let bar = (a.residual() + b.residual()) / gap * reach;
    let off = common::max_abs_difference(a.c(), b.c());
    println!(
        "water: max |C_a − C_b| = {off:.2e} (bar {bar:.2e}: residuals {:.1e} and {:.1e}, \
         smallest gap {gap:.2e})",
        a.residual(),
        b.residual()
    );
    assert!(!off.is_nan() && off <= bar, "{off:e} past {bar:e}");
    for (run, c) in [("first", a.c()), ("second", b.c())] {
        for (p, column) in c.chunks(n).enumerate() {
            let largest = column.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
            let at = column
                .iter()
                .position(|x| x.abs() >= largest * (1.0 - 1e-6))
                .unwrap();
            assert!(
                column[at] > 0.0,
                "{run} run, orbital {p}: its sign element, row {at}, is {}",
                column[at]
            );
        }
    }
}
