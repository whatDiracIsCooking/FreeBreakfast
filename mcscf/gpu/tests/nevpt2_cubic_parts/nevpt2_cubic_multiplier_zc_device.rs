//! `fb_mcscf::nevpt2::cubic::phi_parts`, through `multiplier_z` and with
//! `skeleton_second` at Φ's adjoint (tier 4; `docs/nevpt2_cubic.md`, "The
//! 2n+1 form"; `docs/nevpt2_hessian.md`, "The Hessian-vector product",
//! "The skeleton and its gauge", "The rotation cross terms and the κ_oo
//! rows"), SC and PC, at the harness's one-root point, in one plan there:
//! the skeleton's tenants at the region's start, then the CASCI.
//!
//! - **The tensor**: Σ_(AB|C) ⟨z^c,C, D_AB f⟩ over every coordinate, a run
//!   of one C at a time: `multiplier_z` over `phi_parts` at the committed
//!   z^c,C (`zcx_<scheme>.npy`), then `skeleton_second` at the Φ adjoint it
//!   leaves, with no κ. The tangents are each Cartesian's
//!   (`Point::along` at a unit direction: ḣ, Ḃ, ċ off the root, κ the total
//!   and κ_nr).
//! - **Check (a)**: the tensor along the straight set's triples against
//!   the multiplier set's f share (`multiplier_<scheme>.npy`'s `f`), within
//!   twice its recorded bar (`f_error`); the miss is printed against the
//!   sum's own difference bar too, since both sides take the same
//!   committed z^c,C.
//! - **Check (b)**: at a seeded z, each part against the Hessian's Φ parts
//!   at that z, as `nevpt2_cubic_multiplier_f_device` takes them: the
//!   product's share (the Hessian's product at z less at zero, paired) with
//!   τκ and κκ (`rotation_terms` at `zc::adjoint`'s adjoint) against
//!   `phi_parts`' block, and the skeleton (`adjoint_xy`'s build at X^Φ =
//!   2 h h̄^Φ + 2 Σ_Q B_Q Λ^Φ_Q and the host's Hessians, over the splits)
//!   against `skeleton_second`'s, within [`SAME`] of each one's largest.
//!
//! Slow: `nevpt2_cubic_multiplier_device`'s fast case is the harness's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common;

use common::nevpt2_cubic::assembly::zc_probe::probe_at;
use common::nevpt2_cubic::multiplier::bilinear;
use common::nevpt2_cubic::point::Point;
use common::nevpt2_cubic::read;
use common::nevpt2_cubic::straight::{TRIPLES, directions};
use common::nevpt2_water::Contraction;

/// Check (b)'s bar, of each part's largest: the same terms in another
/// order.
const SAME: f64 = 1e-10;
/// The multiplier set's row: its f share, that share's bar, the sum's own
/// difference bar, and the row's length.
const F: (usize, usize, usize, usize) = (5, 6, 2, 11);

/// The largest |a − b| over two arrays, and the largest |b|.
fn miss(a: &[f64], b: &[f64]) -> (f64, f64) {
    (a.iter().zip(b)).fold((0.0_f64, 0.0_f64), |(d, l), (u, v)| {
        (d.max((u - v).abs()), l.max(v.abs()))
    })
}

/// Checks (a) and (b) (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_phi_parts_are_the_fixtures_f_share_and_the_hessians_phi_parts_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for (contraction, tag) in [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")] {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let (_, zcx) = read(&format!("zcx_{tag}.npy"));
        let got = probe_at(p, &zcx);
        let n = p.coordinates();
        println!(
            "{contraction:?}: the point and the probe, {:.1} s",
            start.elapsed().as_secs_f64()
        );

        // Check (b).
        let want: Vec<f64> = (0..n * n)
            .map(|i| got.products[0][i] - got.products[1][i] + got.rotation[i])
            .collect();
        let product: Vec<f64> = (0..n * n)
            .map(|i| got.products[0][i] - got.products[1][i])
            .collect();
        let block_less: Vec<f64> = (0..n * n).map(|i| got.block[i] - got.rotation[i]).collect();
        let (d, l) = miss(&block_less, &product);
        println!("{contraction:?} (b): the product's share alone: off by {d:.3e} of {l:.3e}");
        for (what, (d, l)) in [
            ("the product's share, τκ and κκ", miss(&got.block, &want)),
            ("the skeleton", miss(&got.skeleton, &got.skeleton_want)),
        ] {
            println!("{contraction:?} (b): {what}: off by {d:.3e} of the largest {l:.3e}");
            assert!(
                l > 0.0 && d <= SAME * l,
                "{contraction:?} (b): {what} off by {d:e}, past {SAME:e} of {l:e}"
            );
        }

        // Check (a).
        let (shape, rows) = read(&format!("multiplier_{tag}.npy"));
        assert_eq!(shape, [TRIPLES.len(), F.3], "{tag}'s multiplier rows");
        let dirs = directions(p);
        for (row, [i, j, k]) in TRIPLES.iter().enumerate() {
            let at = |c: usize| rows[row * F.3 + c];
            let (share, bar, own) = (at(F.0), at(F.1), at(F.2));
            let (da, db, dc) = (&dirs[*i], &dirs[*j], &dirs[*k]);
            let mut tensor = 0.0;
            for (c, wc) in dc.iter().enumerate() {
                let slice: Vec<f64> = (0..n * n).map(|ab| got.a[ab * n + c]).collect();
                tensor += wc * bilinear(&slice, (da, db));
            }
            let allowance = 2.0 * bar;
            let miss = (tensor - share).abs();
            println!(
                "{contraction:?} (a) ({i}, {j}, {k}): share {share:.10e} ± {bar:.2e}; tensor \
                 {tensor:.10e}; miss {miss:.3e}, {:.3} of the allowance {allowance:.3e}, {:.3e} \
                 of the sum's own difference bar {own:.2e}",
                miss / allowance,
                miss / own
            );
            assert!(
                miss <= allowance,
                "{contraction:?} (a) ({i}, {j}, {k}): the tensor {tensor:e} against the share \
                 {share:e}, past {allowance:e}"
            );
        }
        println!(
            "{contraction:?}: done in {:.1} s",
            start.elapsed().as_secs_f64()
        );
    }
}
