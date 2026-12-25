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
//! **By group** (the second case), along the same rows: the CASSCF side
//! in three groups (`nevpt2_cubic_qd_body_casscf_parts_device`'s
//! "E_ρ alone", "The rest splits at (Z, {z_r}, Θ)^C") against the
//! harness's own terms along the rows, `qd_unequal_total.json`'s ladders,
//! and the multiplier term's cas share against λ^d·D g_cas
//! (`qd::multiplier::second`'s, the share apart, at the committed λ^d both
//! sides take, so no bar of theirs is propagated). Each group's bar is
//! twice its rows' bars plus its k = 3 rows' bars and b^A's shares' bars
//! through `qd::rows_bar`, the cas share's twice its difference's bar plus
//! S = ‖A⁻¹‖ τ of its larger side, and under PC ε / kept of the parts'
//! largest through ‖a‖₁ ‖b‖₁ ‖v‖₁. Each group prints its miss and how
//! much of its value it is.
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
use common::nevpt2_cubic::assembly::split;
use common::nevpt2_cubic::multiplier::{Second, Term};
use common::nevpt2_cubic::qd::multiplier as qd_multiplier;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::qd::rows_bar::rows_bar;
use common::nevpt2_cubic::qd::skeleton::{Functionals, Grid};
use common::nevpt2_cubic::qd::{b_shares, body_probe, responses};
use common::nevpt2_cubic::skeleton::Ladder;
use common::nevpt2_cubic::straight::PAIRS;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_cubic::{Manifest, read_in};
use common::water::{Contraction, Multipliers};
use fb_mcscf::nevpt2::cubic::cas_parts;
use fb_mcscf::orbital_pairs::Pairs;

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
/// The multiplier term's step, bohr: 2⁻⁹, `qd_unequal_total`'s.
const H_MULTIPLIER: f64 = 1.0 / 512.0;
/// b^A's E_ρ part (`b_shares::PARTS`' index).
const RHO: usize = 1;
/// The response's residual τ, every column's.
const TAU: f64 = 1e-10;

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

/// λ^d = Σ_C d_C λ^C over the committed (Z, {z_r}, Θ)^C and z^c,C under
/// `t`, the values alone: both sides of the per-group check take it.
fn lambda_along(p: &Point, t: &str, d: &[f64]) -> [Vec<f64>; 3] {
    let zx = read_in(SET, &format!("{PREFIX}responses_zx_{t}.npy")).1;
    let zcx = read_in(SET, &format!("{PREFIX}zcx_{t}.npy")).1;
    let [count, len, pairs] = responses::cas_rows(p);
    let combine = |from: &[f64], rows: usize| {
        let mut out = vec![0.0; rows];
        for (x, w) in d.iter().enumerate() {
            (out.iter_mut())
                .zip(&from[x * rows..(x + 1) * rows])
                .for_each(|(o, v)| *o += w * v);
        }
        out
    };
    let cas = combine(&zx, count + len + pairs);
    [
        cas[..count].to_vec(),
        cas[count..].to_vec(),
        combine(&zcx, p.h_mo.len()),
    ]
}

/// The harness's term `name` along row `row` under `t`, R(h) and its bar,
/// from `qd_unequal_total`'s record (`skeleton::Ladder`'s).
fn harness_term(record: &Value, t: &str, row: usize, name: &str) -> (f64, f64) {
    let ladder = (record[t]["rows"][row]["ladders"].as_array())
        .expect("the row's ladders")
        .iter()
        .find(|l| l["term"] == name)
        .unwrap_or_else(|| panic!("{t} row {row}: no {name} ladder"));
    let d = floats(&ladder["d"]);
    let (r, e) = Ladder {
        h: ladder["h"].as_f64().expect("h"),
        d: [0, 1, 2].map(|k| vec![d[k]]),
        sigma: ladder["sigma"].as_f64().expect("σ"),
    }
    .richardson();
    (r[0], e[0])
}

/// The CASSCF side by group along the total's rows (the module's "By
/// group"), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the plans, then each row's four comparisons"
)]
fn the_casscf_side_and_its_cas_share_close_by_group_along_the_totals_rows_sc_and_pc() {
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
    let rows: Vec<[&[f64]; 3]> = (PAIRS.iter())
        .map(|&(i, j)| [&dirs[i][..], &dirs[j][..], &v[..]])
        .collect();

    // The CASSCF side at λ^C and at none, a contraction each.
    let sides = body_probe::sides(&p, "qd_unequal");
    let calls: Vec<body_probe::Side> = (sides.iter())
        .flat_map(|side| {
            let mut bare = side.clone();
            bare.lambdas.iter_mut().for_each(|l| *l = 0.0);
            [side.clone(), bare]
        })
        .collect();
    let got = body_probe::run(&p, calls, Vec::new());
    println!("the CASSCF side: {:.1} s", start.elapsed().as_secs_f64());
    let dim = p.roots.len() / p.weights.len();
    for (k, (mine, theirs)) in got.roots.chunks(dim).zip(p.roots.chunks(dim)).enumerate() {
        let overlap: f64 = mine.iter().zip(theirs).map(|(u, v)| u * v).sum();
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "root {k}: the plan's is not the point's, overlap {overlap}"
        );
    }
    // D_xy g, D_yv g and D_xv g of each row (x, y, v), λ^v, λ^x, λ^y's.
    let seconds: Vec<[Second; 3]> = (rows.iter())
        .map(|&[x, y, v]| {
            [(x, y), (y, v), (x, v)].map(|pair| qd_multiplier::second(&p, pair, H_MULTIPLIER))
        })
        .collect();
    println!("the seconds of g: {:.1} s", start.elapsed().as_secs_f64());
    let f = Functionals::new(&p);
    let mut grid = Grid::new(&f);
    let k3: Vec<[(Vec<f64>, Vec<f64>); 2]> = (0..CONTRACTIONS.len())
        .map(|k| {
            let ladders = grid.along(k, &rows, SKELETON_H);
            [ladders[1].richardson(), ladders[3].richardson()]
        })
        .collect();
    println!(
        "k = 3, {} geometries: {:.1} s",
        grid.evaluations,
        start.elapsed().as_secs_f64()
    );

    let w = &p.water;
    let m = w.n_mo;
    let pairs = Pairs::new(m, w.n_core, w.n_act).expect("the pairs");
    let kappa = split(&p.tangents.kappa, &pairs, m);
    let n = p.coordinates();
    let zero = vec![0.0; n * pairs.count()];
    let inverse_norm =
        Manifest::read(&format!("{PREFIX}responses")).doc["record"]["operator"]["inverse_norm"]
            .as_f64()
            .expect("‖A⁻¹‖");
    let largest = |t: &[f64]| t.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let mut past = Vec::new();
    for (k, c) in CONTRACTIONS.into_iter().enumerate() {
        let t = tag(c);
        let qd = &p.qd[k];
        let shares = b_shares::read(&format!("{PREFIX}b_shares"), c);
        let rho_share: Vec<f64> = (0..n * pairs.count())
            .map(|e| shares.value[RHO][(e % pairs.count()) * n + e / pairs.count()])
            .collect();
        let minus: Vec<f64> = x_rho(&got.focks, &qd.w).iter().map(|v| -v).collect();
        let rho_rows =
            cas_parts::rows(&pairs, m, &minus, (&kappa.0, &kappa.1), (&rho_share, &zero));
        let rho_bar = rows_bar(&format!("{PREFIX}b_shares"), &p, k, RHO..RHO + 1);
        let rest_bar = rows_bar(&format!("{PREFIX}b_shares"), &p, k, RHO + 1..4);
        let (whole, bare) = (&got.parts[2 * k], &got.parts[2 * k + 1]);
        let [(relaxed, relaxed_bar), (root, root_bar)] = &k3[k];
        let kept = match c {
            Contraction::Sc => 0.0,
            Contraction::Pc => {
                let least = Reference::read_case(PREFIX, c)
                    .least_kept
                    .expect("PC's kept span");
                f64::EPSILON / least * whole.iter().map(|t| largest(t)).sum::<f64>()
            }
        };
        for (row, d) in rows.iter().enumerate() {
            let abs_d: [Vec<f64>; 3] = d.map(|x| x.iter().map(|v| v.abs()).collect());
            let abs_d = [&abs_d[0][..], &abs_d[1][..], &abs_d[2][..]];
            let through = d
                .iter()
                .map(|x| x.iter().map(|v| v.abs()).sum::<f64>())
                .product::<f64>();
            let [e2, e1, e0, z_terms, koo, mz, _] = std::array::from_fn(|i| along(&whole[i], *d));
            let [koo_bare, mz_bare] = [4, 5].map(|i| along(&bare[i], *d));
            let harness = |name: &str| harness_term(&record, t, row, name);
            let (k3, k3_bar, r3, r3_bar) =
                (relaxed[row], relaxed_bar[row], root[row], root_bar[row]);
            // The multiplier term's shares at the same λ^d, no bar propagated.
            let lambdas = [d[2], d[0], d[1]].map(|x| lambda_along(&p, t, x));
            let term = (seconds[row].iter().zip(&lambdas))
                .map(|(s, l)| {
                    s.term(
                        &Multipliers {
                            z_o: &l[0],
                            z_c: &l[1],
                            zc: &l[2],
                        },
                        None,
                    )
                })
                .fold(Term::default(), |s, x| s.plus(&x));
            let (cas, cas_error) = term.richardson(0);
            let (f_share, f_error) = term.richardson(1);
            let mut hold = |group: &str, (mine, want, bar): (f64, f64, f64)| {
                let miss = mine - want;
                println!(
                    "{c:?} row {row}: {group}: {mine:+.10e} against {want:+.10e}, off \
                     {miss:+.3e} ({:.2e} of it), {:.3} of the bar {bar:.3e}",
                    (miss / want).abs(),
                    miss.abs() / bar
                );
                if miss.abs() > bar {
                    past.push(format!(
                        "{c:?} row {row} {group}: off {miss:e}, past {bar:e}"
                    ));
                }
            };
            // E_ρ.
            let (e_rho, e_rho_bar) = harness("e_rho");
            let koo_rho = along(&rho_rows, *d);
            hold(
                "E_ρ",
                (
                    e2 + e1 + e0 + r3 + koo_rho,
                    e_rho,
                    2.0 * (e_rho_bar + r3_bar) + along(&rho_bar, abs_d) + kept * through,
                ),
            );
            // The multiplier term's cas share: what λ^C moves.
            let (koo_c, mz_c) = (koo - koo_bare, mz - mz_bare);
            let s = inverse_norm * TAU * mz_c.abs().max(cas.abs());
            hold(
                "the cas share",
                (koo_c + mz_c, cas, 2.0 * cas_error + s + kept * through),
            );
            // The Lagrangian's multipliers.
            let rest = ["orbital", "ci", "pairs"].map(harness);
            let koo_l = koo_bare - koo_rho;
            let want = rest.iter().map(|r| r.0).sum::<f64>();
            let bar = 2.0 * rest.iter().map(|r| r.1).sum::<f64>()
                + k3_bar
                + r3_bar
                + along(&rest_bar, abs_d)
                + kept * through;
            println!(
                "{c:?} row {row}: the Lagrangian's: z_terms {z_terms:+.6e}, κ_oo rows \
                 {koo_l:+.6e}, multiplier_z at the frame {mz_bare:+.6e}, k3 {:+.6e} ± {:.1e}; \
                 orbital {:+.6e} ± {:.1e}, ci {:+.6e} ± {:.1e}, pairs {:+.6e} ± {:.1e}; f share \
                 {f_share:+.6e} ± {f_error:.1e}",
                k3 - r3,
                k3_bar + r3_bar,
                rest[0].0,
                rest[0].1,
                rest[1].0,
                rest[1].1,
                rest[2].0,
                rest[2].1
            );
            hold(
                "the Lagrangian's",
                (z_terms + koo_l + mz_bare + (k3 - r3), want, bar),
            );
            // The side whole.
            let mine = e2 + e1 + e0 + z_terms + koo + mz + k3;
            hold(
                "the CASSCF side",
                (
                    mine,
                    e_rho + want + cas,
                    2.0 * (e_rho_bar + rest.iter().map(|r| r.1).sum::<f64>() + cas_error)
                        + k3_bar
                        + along(&shares_bar(&p, k), abs_d)
                        + s
                        + kept * through,
                ),
            );
        }
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(past.is_empty(), "past their bars: {past:#?}");
}

/// b^A's E_ρ, Z and pairs shares' bars through `rows`, contraction `k`.
fn shares_bar(p: &Point, k: usize) -> Vec<f64> {
    rows_bar(&format!("{PREFIX}b_shares"), p, k, RHO..4)
}

/// X_ρ = 2 Σ_s ρ_s F_s, ρ = diag W, F_s root s's generalized Fock at its
/// one-hot weights (`nevpt2_cubic_qd_body_casscf_parts_device`'s "G_ρ's
/// sign").
fn x_rho(focks: &[Vec<f64>], w: &[f64]) -> Vec<f64> {
    let r = focks.len();
    let mut x = vec![0.0; focks[0].len()];
    for (s, f) in focks.iter().enumerate() {
        let rho = w[s * r + s];
        for (x, f) in x.iter_mut().zip(f) {
            *x += 2.0 * rho * f;
        }
    }
    x
}
