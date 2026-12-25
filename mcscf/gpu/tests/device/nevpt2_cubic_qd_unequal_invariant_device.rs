//! `fb_mcscf::nevpt2::cubic::qd_body` whole (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", "One root, assembled", "The
//! bars"): term (i)'s third at the unequal-weight QD point, SC and PC,
//! against the energies alone, the check no parametrization of the
//! wavefunction enters.
//!
//! - **The library's side**, along `qd_unequal_total`'s rows (a, b, v):
//!   (a, b) `PAIRS` over the straight set's directions and v
//!   `directional.json`'s `qd_unequal_<sc|pc>` direction. It is
//!   `qd_body::casscf`'s seven parts (`nevpt2_cubic_qd_body_casscf_device`'s
//!   probe) and `qd_body::functional`'s four
//!   (`nevpt2_cubic_qd_body_functional_device`'s), each contracted, plus
//!   k = 3: `qd::skeleton`'s relaxed functional and N's adjoint along the
//!   rows, at `qd_unequal_skeleton`'s steps.
//! - **The reference**: aᵀ R(v) b less eq. qd3's eigenvalue terms, both
//!   `qd_unequal_total_<sc|pc>.npy`'s row. R(v) is the energies' own
//!   difference and eq. qd3's terms are H_eff's couplings', so neither
//!   takes the harness's path.
//! - **The bar**: twice R(v)'s bar plus the pair bound, and the library
//!   side's: the committed multipliers' bars through |R_ab g| (the row's
//!   `multiplier_error`, the same λ^d), k = 3's ladders' bars, b^A's
//!   shares' bars through `qd::rows_bar`, the stencil's relative miss of
//!   the rotation part, and the row's S and kept-span terms (`extra`),
//!   under PC plus ε / kept of the parts' largest through ‖a‖₁ ‖b‖₁ ‖v‖₁.
//!   Each row prints its miss relative to its value, and the miss against
//!   the bar less the multipliers' share.
//!
//! Slow (`docs/testing.md`, "Slow cases"): the harness's fixtures' fast
//! cases are this set's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use serde_json::Value;

use crate::common;
use crate::nevpt2_cubic_qd_body_casscf_device::{along, probe_at};
use crate::nevpt2_cubic_qd_body_functional_device::{probe, stacks};
use crate::nevpt2_cubic_qd_unequal_skeleton_device::H as SKELETON_H;
use crate::nevpt2_cubic_qd_unequal_straight_device::directions;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::qd::rows_bar::rows_bar;
use common::nevpt2_cubic::qd::skeleton::{Functionals, Grid};
use common::nevpt2_cubic::straight::PAIRS;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_cubic::{Manifest, read_in};
use common::water::Contraction;

/// The rows' set, the point's prefix.
const SET: &str = "qd_unequal_total";
const PREFIX: &str = "qd_unequal_";
/// `qd_unequal_total`'s row: aᵀ R(v) b, its bar, eq. qd3's terms, the
/// pair bound, and the multiplier part's bar.
const REFERENCE: (usize, usize) = (8, 9);
const EIGENVALUE: (usize, usize) = (6, 7);
const MULTIPLIER_ERROR: usize = 5;
/// The row's L part and multiplier part, the harness's own.
const HARNESS: (usize, usize) = (2, 4);
const COLUMNS: usize = 10;

fn floats(v: &Value) -> Vec<f64> {
    (v.as_array().expect("an array").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

fn tag(c: Contraction) -> &'static str {
    match c {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    }
}

/// Check (a) (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the sides' plans, then each row's sum, reference and bar"
)]
fn the_qd_body_meets_the_energies_at_unequal_weights_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    let dirs = directions(&p);
    let v = Reference::read_case(PREFIX, Contraction::Sc).direction;
    let record = Manifest::read(SET).doc["record"].clone();
    for c in CONTRACTIONS {
        let at = &record[tag(c)];
        let committed: Vec<Vec<f64>> = (at["directions"].as_array().unwrap().iter())
            .map(floats)
            .collect();
        let off = (committed.iter().flatten().zip(dirs.iter().flatten()))
            .chain(floats(&at["v"]).iter().zip(&v))
            .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
        assert!(
            off <= 1e-15,
            "{c:?}: the rows' directions are off the set's by {off:e}"
        );
    }
    let rows: Vec<[&[f64]; 3]> = (PAIRS.iter())
        .map(|&(i, j)| [&dirs[i][..], &dirs[j][..], &v[..]])
        .collect();

    let casscf = probe_at(&p, "qd_unequal", false);
    println!("the CASSCF side: {:.1} s", start.elapsed().as_secs_f64());
    let tangents = stacks(&p);
    let functional: Vec<([Vec<f64>; 4], f64)> = (p.qd.iter())
        .map(|qd| probe(&p, qd, PREFIX, &tangents))
        .collect();
    println!(
        "the functional side: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let f = Functionals::new(&p);
    let mut grid = Grid::new(&f);
    let k3: Vec<[(Vec<f64>, Vec<f64>); 2]> = (0..CONTRACTIONS.len())
        .map(|k| {
            let ladders = grid.along(k, &rows, SKELETON_H);
            [ladders[0].richardson(), ladders[1].richardson()]
        })
        .collect();
    println!(
        "k = 3, {} geometries: {:.1} s",
        grid.evaluations,
        start.elapsed().as_secs_f64()
    );

    let one = |x: &[f64]| x.iter().map(|v| v.abs()).sum::<f64>();
    let largest = |t: &[f64]| t.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let mut past = Vec::new();
    for (k, c) in CONTRACTIONS.into_iter().enumerate() {
        let t = tag(c);
        let (shape, committed) = read_in(SET, &format!("{SET}_{t}.npy"));
        assert_eq!(shape, [PAIRS.len(), COLUMNS], "{t}'s rows");
        let extra = record[t]["extra"]
            .as_f64()
            .expect("the row's S and kept terms");
        let shares_bar = rows_bar(&format!("{PREFIX}b_shares"), &p, k, 1..4);
        let ([skeleton, rotation, product, multiplier_zc], stencil) = &functional[k];
        let [(adjoint, adjoint_bar), (relaxed, relaxed_bar)] = &k3[k];
        let kept = match c {
            Contraction::Sc => 0.0,
            Contraction::Pc => {
                let least = Reference::read_case(PREFIX, c)
                    .least_kept
                    .expect("PC's kept span");
                let parts = (casscf.parts[k].iter())
                    .chain(&functional[k].0)
                    .map(|part| largest(part))
                    .sum::<f64>();
                f64::EPSILON / least * parts
            }
        };
        for (row, (d, line)) in rows.iter().zip(committed.chunks(COLUMNS)).enumerate() {
            let abs_d: [Vec<f64>; 3] = d.map(|x| x.iter().map(|v| v.abs()).collect());
            let abs_d = [&abs_d[0][..], &abs_d[1][..], &abs_d[2][..]];
            let cas: Vec<f64> = casscf.parts[k].iter().map(|part| along(part, *d)).collect();
            let fun = [skeleton, rotation, product, multiplier_zc].map(|part| along(part, *d));
            let mine =
                cas.iter().sum::<f64>() + fun.iter().sum::<f64>() + relaxed[row] + adjoint[row];
            let want = line[REFERENCE.0] - line[EIGENVALUE.0];
            let harness = line[HARNESS.0] + line[HARNESS.1];
            let through = one(d[0]) * one(d[1]) * one(d[2]);
            let own = 2.0 * (line[REFERENCE.1] + line[EIGENVALUE.1])
                + relaxed_bar[row]
                + adjoint_bar[row]
                + along(&shares_bar, abs_d)
                + stencil * fun[1].abs()
                + extra
                + kept * through;
            let bar = own + line[MULTIPLIER_ERROR];
            let miss = (mine - want).abs();
            println!(
                "{c:?} row {row}: the library's term (i) {mine:+.10e} against the energies' \
                 {want:+.10e} (aᵀ R(v) b {:+.8e} less eq. qd3 {:+.4e}); miss {miss:.3e}, \
                 {:.2e} of its value, {:.3} of the bar {bar:.3e} and {:.3} of it less the \
                 multipliers' {:.3e}; the harness's own term (i) {harness:+.10e}, off the \
                 energies by {:.3e}",
                line[REFERENCE.0],
                line[EIGENVALUE.0],
                miss / want.abs(),
                miss / bar,
                miss / own,
                line[MULTIPLIER_ERROR],
                (harness - want).abs(),
            );
            println!(
                "{c:?} row {row}: casscf e_rho {:+.6e} {:+.6e} {:+.6e}, z_terms {:+.6e}, \
                 koo_rows {:+.6e}, multiplier_z {:+.6e}, zeta_hessian {:+.6e}; relaxed k3 \
                 {:+.6e} ± {:.1e}; functional skeleton_second {:+.6e}, rotation {:+.6e}, \
                 product {:+.6e}, multiplier_zc {:+.6e}; adjoint k3 {:+.6e} ± {:.1e}",
                cas[0],
                cas[1],
                cas[2],
                cas[3],
                cas[4],
                cas[5],
                cas[6],
                relaxed[row],
                relaxed_bar[row],
                fun[0],
                fun[1],
                fun[2],
                fun[3],
                adjoint[row],
                adjoint_bar[row],
            );
            if miss > bar {
                past.push(format!(
                    "{c:?} row {row}: term (i) {mine:e} against the energies' {want:e}, off \
                     {miss:e}, past {bar:e}"
                ));
            }
        }
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(past.is_empty(), "past their bars: {past:#?}");
}
