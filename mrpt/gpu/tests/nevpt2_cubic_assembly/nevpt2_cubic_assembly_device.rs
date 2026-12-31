//! The one-root assembly (tier 4; `docs/nevpt2_cubic.md`, "One root,
//! assembled", "The bars"), SC and PC, at the harness's one-root point:
//! the parts the probes already produce, summed by `cubic::accumulate`,
//! against the one-root directional reference.
//!
//! - **The parts** (`common::nevpt2_cubic::assembly`), each `(3 n_atom)³`, every one from its
//!   own plan at the point:
//!   - k = 3, the committed `k3_relaxed_<scheme>.npy` (E_cas's and Z's,
//!     `e3`) and `k3_adjoint_<scheme>.npy` (N's, `skeleton`);
//!   - `cas` and `z_terms`, `nevpt2_cubic_cas_parts_device`'s probe;
//!   - `skeleton_second`, `rotation` and `product`, `nevpt2_cubic_n_parts_device`'s probe;
//!   - `koo_rows`, `cas_parts::rows` by eq. wsh, and `multiplier_z` at
//!     λ̃^C = λ^C + `frame_multipliers` at κ_oo^C + ½ κ_nr^C, as
//!     `nevpt2_cubic_cas_parts_device`'s whole sum takes them;
//!   - `multiplier_zc`, `nevpt2_cubic_multiplier_zc_device`'s probe at
//!     the committed z^c,C (`zcx_<scheme>.npy`).
//! - **The coordinates under SC**: N's parts are over the unit Cartesians
//!   projected into the molecule's plane, the rest over the unit
//!   Cartesians, so the rest are projected on every index (the parts are
//!   multilinear) before the sum; PC's are all over the unit Cartesians.
//! - **Check (a)**: aᵀ T b along v, a and b the straight set's directions
//!   over `straight::PAIRS` and v the reference's (`total::in_plane` of
//!   it under SC), against aᵀ R(v) b
//!   of `directional_<scheme>.npy`, within twice the reference's bar and
//!   the k = 3 arrays' (their bars through |a| |b| |v|) plus S
//!   (`total::residual_estimate`), under PC plus ε / kept of R(v)'s
//!   largest. The sum's asymmetry and its sum over the atoms on each index
//!   are printed, not gated.
//! - **The committed parts** (`assembly::stored`, the set `assembly`,
//!   which the one-root body's cases compare against): the point is the
//!   one stored with them, and each part computed here is the committed
//!   one within `Parts::bar`, the guard that fails when what a probe
//!   computes moves. [`writes_the_difference_references`] writes them.
//!
//! Slow (`docs/testing.md`, "Slow cases"): the four probes' plans;
//! [`the_committed_parts_hold_and_the_guard_fails_on_a_changed_part`] is
//! the fast representative.

use std::time::Instant;

use common::fd;
use common::nevpt2_cubic::Manifest;
use common::nevpt2_cubic::assembly::stored::{self, stored};
use common::nevpt2_cubic::assembly::{PARTS, assembly};
use common::nevpt2_cubic::straight::{PAIRS, directions};
use common::nevpt2_cubic::total::{self, Reference};
use common::nevpt2_water::Contraction;

use crate::common;

/// Σ_ABC a_A b_B c_C t_ABC.
fn along(t: &[f64], (a, b, c): (&[f64], &[f64], &[f64])) -> f64 {
    let n = a.len();
    let mut sum = 0.0;
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            for (k, z) in c.iter().enumerate() {
                sum += x * y * z * t[(i * n + j) * n + k];
            }
        }
    }
    sum
}

/// The set is the files it was written with, and its guard fails on a
/// changed input, point or part.
#[test]
fn the_committed_parts_hold_and_the_guard_fails_on_a_changed_part() {
    stored::the_guard_fails_on_a_changed_part();
}

/// The generator: the point, the parts at it and the manifest
/// (`assembly::stored`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    stored::write();
}

/// Check (a) and the committed parts' (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_assembled_parts_are_the_directional_reference_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let responses = Manifest::read("responses").doc;
    for (contraction, tag) in [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")] {
        let start = Instant::now();
        let committed = stored(contraction);
        let p = &committed.point;
        let got = assembly(p);
        let n = p.coordinates();
        let largest = got.total.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        println!(
            "{contraction:?}: the parts in {:.1} s; the sum's asymmetry {:.3e} and sum rule \
             {:.3e} of its largest {largest:.3e}",
            start.elapsed().as_secs_f64(),
            got.asymmetry,
            got.sum_rule
        );

        let reference = Reference::read(contraction);
        let v = match contraction {
            Contraction::Sc => total::in_plane(p, &reference.direction),
            Contraction::Pc => reference.direction.clone(),
        };
        let inverse_norm = responses["record"][tag]["inverse_norm"]
            .as_f64()
            .expect("responses.json's ‖A⁻¹‖");
        let s = total::residual_estimate(p, inverse_norm, reference.max_hessian);
        let kept = (reference.least_kept).map_or(0.0, |k| f64::EPSILON / k * reference.largest());
        let dirs = directions(p);
        let abs = |d: &[f64]| d.iter().map(|x| x.abs()).collect::<Vec<f64>>();
        for (i, j) in PAIRS {
            let d = (&dirs[i][..], &dirs[j][..], &v[..]);
            let value = along(&got.total, d);
            let (want, want_bar) = reference.contract(&dirs[i], &dirs[j]);
            let (aa, ab, av) = (abs(d.0), abs(d.1), abs(d.2));
            let k3_bar: f64 = got.bars.iter().map(|b| along(b, (&aa, &ab, &av))).sum();
            let allowance = 2.0 * (want_bar + k3_bar) + s + kept;
            let miss = (value - want).abs();
            let shares: Vec<String> = (PARTS.iter().zip(&got.parts))
                .map(|(name, t)| format!("{name} {:+.6e}", along(t, d)))
                .collect();
            println!(
                "{contraction:?} ({i}, {j}): {value:+.10e} against {want:+.10e} ± {want_bar:.2e}, \
                 miss {miss:.3e}, {:.3} of the allowance {allowance:.3e} (k = 3's bars \
                 {k3_bar:.2e}, S {s:.2e}, kept {kept:.2e}); {}",
                miss / allowance,
                shares.join(", ")
            );
            assert!(
                miss <= allowance,
                "{contraction:?} ({i}, {j}): the assembly {value:e} against the reference \
                 {want:e}, off {miss:e}, past {allowance:e}"
            );
        }
        // Every part's miss printed before the first past its bar fails.
        let misses: Vec<Result<f64, String>> = (stored::NAMES.iter())
            .map(|name| {
                let at = PARTS.iter().position(|part| part == name);
                let part = &got.parts[at.expect("a part of the assembly")];
                let miss = committed.parts.miss(name, part);
                println!(
                    "{contraction:?} {name}: the committed part, off {miss:?}, bar {:.3e}",
                    committed.parts.bar(name)
                );
                miss
            })
            .collect();
        for miss in misses {
            miss.unwrap_or_else(|e| panic!("{e}"));
        }
        println!(
            "{contraction:?}: done in {:.1} s over {n} coordinates",
            start.elapsed().as_secs_f64()
        );
    }
}
