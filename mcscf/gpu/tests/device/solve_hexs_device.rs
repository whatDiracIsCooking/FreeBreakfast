//! `fb_mcscf` over a lower limit on RAS1's holes with RAS1 held (tier 4),
//! on `caspt2/hexs/`'s water and stretched ammonia
//! (`tools/emit/hexs_reference.py`), 6-31G over cc-pVDZ-JKFIT, two core
//! orbitals, six electrons in `ras = [1, 4, 0]`, the heavy atom's 1s in
//! RAS1, the core hole `min_holes = max_holes = 1`:
//!
//! - **The loop** ([`Spans::restricted`](fb_mcscf::solve::Spans::restricted),
//!   `docs/rasscf.md`, "The bars") at `conv_tol_grad` 1e-9 by
//!   `solve_device.rs`' [`check_case`]: each root within 1e-8 hartree of
//!   the reference's minimum, ‖g‖ over the held pairs rebuilt under
//!   `conv_tol_grad`, the 1s the start's within 1e-10. The ground partners
//!   (`<m>_ground`, no lower limit) start at the SCF's orbitals
//!   `rasscf_df.json` carries, the core-excited minima at the ground
//!   partner's. `h2o_631g_hexs114_sa4` fails its reference's uniqueness
//!   check, its route from there stopping at a symmetric saddle, so it is
//!   started at its own minimum alone.
//! - **g over the held pairs** at the four HEXS roots' equal average at the
//!   ground partner's orbitals, where it is not zero, against the central
//!   difference of the average energy with the CI re-solved at `C exp(±h
//!   κ)` along every pair, h = 1e-3, within 1e-6 (the prototype's bar and
//!   step, `experimental/ras/hexs/test_rasscf.py`), committed by
//!   `writes_the_difference_references`.
//! - **g, H's diagonal and H̃ over the held pairs are those over every
//!   pair**, the held ones' rows and columns taken out: g and the diagonal
//!   within rounding, H̃ within its responses' 1e-8, relative to each.
//!
//! `mo` is over PySCF's AOs, each a unit function in PySCF's order: its
//! rows are taken to the tree's order and normalization, and each start is
//! held orthonormal in the tree's S at 1e-9.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own fixture reads; the harness waits"
)]

use fb_basis::molecule::Molecule;
use fb_core::primitives::{lower_index, max_abs};
use fb_core::testing::max_abs_diff;
use fb_mcscf::ras::Spec;

use crate::common::{fd, pyscf_rows};
use crate::relaxed_hessian_device::{self as relaxed, Displace, Probe, Reference};
use crate::solve_device::{Case, check_case, data, fast_tests, floats};
use crate::solve_ras_device;

/// This file's references, and what they were taken at: every pair, so no
/// direction is seeded.
const TEST: &str = "solve_hexs_device";
const TAKEN: fd::Taken = fd::Taken {
    h: 1e-3,
    seed: 0,
    directions: [0, 0],
};
/// g against the difference.
const SLOPE_BAR: f64 = 1e-6;
/// g and H's diagonal against every pair's, relative: F's rounding.
const ROUNDING: f64 = 1e-11;
/// The roots at the reference's orbitals, hartree: the CI's
/// (`docs/rasscf.md`, "The bars").
const ROOT_BAR: f64 = 1e-10;
/// H̃ against every pair's, relative: two runs' responses at 1e-8 each.
const RESPONSE: f64 = 1e-7;
/// C's columns against orthonormal in the tree's S.
const ORTHONORMAL: f64 = 1e-9;

/// The molecule of case `name` and its SCF's orbitals, in the tree's AO
/// order and the SCF's own, from a case of `rasscf_df.json` on it.
pub(crate) fn scf(name: &str) -> (Molecule, Vec<f64>) {
    let of = match name.starts_with("h2o") {
        true => "h2o_631g_ras222",
        false => "nh3_str2_631g_ras121",
    };
    solve_ras_device::start(of)
}

/// The array `file` of case `name`, column-major.
pub(crate) fn array(name: &str, file: &str) -> Vec<f64> {
    let path = data().join("caspt2/hexs").join(name).join(file);
    fb_io::npy::read_npy(&path).expect(name).data
}

/// The manifest's record of case `name`.
pub(crate) fn record(name: &str) -> serde_json::Value {
    let path = data().join("caspt2/hexs/hexs.json");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("the manifest"))
            .expect("the manifest");
    doc["cases"][name].clone()
}

/// Case `name`'s orbitals in the tree's AO order and normalization.
pub(crate) fn orbitals(name: &str) -> Vec<f64> {
    let (molecule, _) = scf(name);
    let basis = fb_io::basis::resolve_basis("6-31g")
        .unwrap()
        .primitive_normalized()
        .place(&molecule)
        .unwrap();
    let order = pyscf_rows(&basis);
    let s = fb_integrals_host::s_overlap::overlap(&basis);
    let n = order.len();
    let mo = array(name, "mo.npy");
    let m = mo.len() / n;
    let c: Vec<f64> = (0..n * m)
        .map(|at| {
            let (row, column) = (at % n, at / n);
            mo[order[row] + n * column] / s[lower_index(row, row)].sqrt()
        })
        .collect();
    let overlap = |p: usize, q: usize| s[lower_index(p.max(q), p.min(q))];
    for i in 0..m {
        for j in 0..=i {
            let sum: f64 = (0..n * n)
                .map(|at| c[at % n + n * i] * overlap(at % n, at / n) * c[at / n + n * j])
                .sum();
            let off = (sum - f64::from(u8::from(i == j))).abs();
            assert!(
                off <= ORTHONORMAL,
                "{name}: orbitals {i} and {j} off by {off:e}"
            );
        }
    }
    c
}

/// Case `name` of the manifest from the orbitals `c`, RAS1 held.
fn case(name: &str, c: Vec<f64>) -> Case {
    let r = &record(name);
    let size = |key: &str| r[key].as_u64().expect(key) as usize;
    let at = |key: &str, k: usize| r[key][k].as_u64().expect(key) as usize;
    let electrons = (at("nelecas", 0), at("nelecas", 1));
    let ras = [0, 1, 2].map(|k| at("ras", k));
    assert_eq!((ras[2], size("max_electrons")), (0, 0), "{name}: no RAS3");
    let holes = (size("min_holes"), Some(size("max_holes")));
    let spec = Spec::new(ras, electrons, holes, None).expect("the spec");
    let (weights, energies) = (floats(&r["weights"]), floats(&r["energies"]));
    let average = weights.iter().zip(&energies).map(|(w, e)| w * e).sum();
    let (n_core, n_act) = (size("ncore"), size("nact"));
    Case {
        molecule: scf(name).0,
        basis: "6-31g".to_owned(),
        weights,
        dynamic: None,
        energies: Some((average, energies)),
        c,
        n_mo: n_core + n_act + size("nvirt"),
        n_core,
        n_act,
        electrons,
        ras: Some(spec),
        hold_ras1: true,
    }
}

/// `<m>_ground` from the SCF's orbitals, the case's active ones moved
/// after its core.
fn ground_from_the_scf(name: &str) {
    let (_, c) = scf(name);
    let r = &record(name);
    let active: Vec<usize> = (r["active"].as_array().expect("the active orbitals").iter())
        .map(|k| k.as_u64().expect("an orbital") as usize)
        .collect();
    let mut start = case(name, Vec::new());
    let (n_mo, nocc) = (start.n_mo, start.n_core + start.n_act);
    let core = (0..nocc).filter(|k| !active.contains(k));
    let n = c.len() / n_mo;
    start.c = core
        .chain(active.iter().copied())
        .chain(nocc..n_mo)
        .flat_map(|k| c[n * k..n * (k + 1)].to_vec())
        .collect();
    check_case(name, start, None);
}

/// Water's ground partner, from the SCF's orbitals.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_ground_partner_reaches_its_minimum() {
    ground_from_the_scf("h2o_631g_hexs114_ground");
}

/// Stretched ammonia's ground partner, from the SCF's orbitals.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonias_ground_partner_reaches_its_minimum() {
    ground_from_the_scf("nh3_str2_631g_hexs114_ground");
}

/// Water's lowest core-excited root, from the ground partner's orbitals.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_core_hole_reaches_its_minimum() {
    let name = "h2o_631g_hexs114_ss";
    check_case(name, case(name, orbitals("h2o_631g_hexs114_ground")), None);
}

/// Stretched ammonia's lowest core-excited root, from the ground
/// partner's orbitals.
///
/// Slow (`docs/testing.md`, "Slow cases"): 13 macro iterations;
/// `waters_core_hole_reaches_its_minimum` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonias_core_hole_reaches_its_minimum() {
    if fast_tests() {
        return;
    }
    let name = "nh3_str2_631g_hexs114_ss";
    let start = orbitals("nh3_str2_631g_hexs114_ground");
    check_case(name, case(name, start), None);
}

/// Stretched ammonia's four core-excited roots at equal weights, from the
/// ground partner's orbitals.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonias_four_core_holes_reach_their_minimum() {
    let name = "nh3_str2_631g_hexs114_sa4";
    let start = orbitals("nh3_str2_631g_hexs114_ground");
    check_case(name, case(name, start), None);
}

/// Water's four core-excited roots stay at their minimum, started there.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_four_core_holes_hold_their_minimum() {
    let name = "h2o_631g_hexs114_sa4";
    check_case(name, case(name, orbitals(name)), None);
}

/// The cases of g and H̃: the four HEXS roots at the ground partner's
/// orbitals.
const POINTS: [&str; 2] = ["h2o_631g_hexs114", "nh3_str2_631g_hexs114"];

/// The roots of case `name` at equal weights, at its orbitals.
fn point(name: &str, hold_ras1: bool) -> Reference {
    let r = &record(name);
    let energies = floats(&r["energies"]);
    let roots = energies.len();
    let at = |key: &str, k: usize| r[key][k].as_u64().expect(key) as usize;
    let size = |key: &str| r[key].as_u64().expect(key) as usize;
    let (n_core, n_act) = (size("ncore"), size("nact"));
    // n_roots × the space, column-major: the roots side by side.
    let ci = array(name, "ci_ras.npy");
    let dim = ci.len() / roots;
    let ci = (0..ci.len())
        .map(|k| ci[k / dim + roots * (k % dim)])
        .collect();
    let mut reference = Reference {
        molecule: scf(name).0,
        n_mo: n_core + n_act + size("nvirt"),
        n_core,
        n_act,
        active: (0..3).map(|k| at("ras", k)).collect(),
        limits: Some((size("min_holes"), size("max_holes"), 0)),
        hold_ras1,
        n_alpha: at("nelecas", 0),
        n_beta: at("nelecas", 1),
        cases: Vec::new(),
    };
    let count = reference.pairs().count();
    reference.cases = vec![relaxed::Case {
        name: name.to_owned(),
        weights: vec![1.0 / roots as f64; roots],
        energies,
        c: orbitals(name),
        ci,
        next_gap: f64::INFINITY,
        directions: (1..=2).map(|seed| fd::direction(seed, count)).collect(),
    }];
    reference
}

/// Water's g and H̃ over the held pairs ([`held_against_every_pair`]).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_held_gradient_is_the_energys_and_its_hessian_every_pairs() {
    held_against_every_pair(POINTS[0]);
}

/// Stretched ammonia's g and H̃ over the held pairs
/// ([`held_against_every_pair`]).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonias_held_gradient_is_the_energys_and_its_hessian_every_pairs() {
    held_against_every_pair(POINTS[1]);
}

/// Water's lowest root with two holes in the 1s at the ground partner's
/// orbitals, the reference's within [`ROOT_BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_double_core_hole_is_the_references() {
    let name = "h2o_631g_hexs114_dexs";
    let run = relaxed::run(point(name, true), Displace::No);
    let want = &run.bus().shared.reference.cases[0].energies;
    let off = max_abs_diff(&run.output(Probe).got[0].energies, want);
    println!("{name}: the root off the reference by {off:.2e}");
    assert!(off <= ROOT_BAR, "{name}: the root off by {off:e}");
}

/// At the point of case `name`: the roots the reference's within 1e-10
/// hartree, g over the held pairs the energy's difference, and g, H's
/// diagonal and H̃ those over every pair with RAS1's taken out.
fn held_against_every_pair(name: &str) {
    let held = relaxed::run(point(name, true), Displace::No);
    let all = relaxed::run(point(name, false), Displace::No);
    let r = &held.bus().shared.reference;
    let (got, every) = (&held.output(Probe).got[0], &all.output(Probe).got[0]);
    let off = max_abs_diff(&got.energies, &r.cases[0].energies);
    println!("{name}: the roots off the reference by {off:.2e}");
    assert!(off <= ROOT_BAR, "{name}: the roots off by {off:e}");

    let reference = fd::read(TEST, &TAKEN, name);
    fd::guard(TEST, &reference, &got.gradient, SLOPE_BAR);
    let off = max_abs_diff(&got.gradient, &reference.difference[0]);
    println!(
        "{name}: max |g| {:.3e} over {} pairs, off the energy's difference {off:.2e}",
        max_abs(&got.gradient),
        got.gradient.len()
    );
    assert!(off <= SLOPE_BAR, "{name}: g is off by {off:e}");

    // Each held pair's position among every pair.
    let (pairs, whole) = (r.pairs(), all.bus().shared.reference.pairs());
    let mut at = vec![0; pairs.count()];
    for q in 0..r.n_mo {
        for p in 0..r.n_mo {
            if let Some(k) = pairs.position(p, q) {
                at[k] = whole.position(p, q).expect("a held pair is a pair");
            }
        }
    }
    let near = |what: &str, got: &[f64], want: Vec<f64>, bar: f64| {
        let (off, scale) = (max_abs_diff(got, &want), max_abs(&want));
        println!("{name}: {what} off every pair's by {off:.2e}, largest {scale:.2e}");
        assert!(off <= bar * scale, "{name}: {what} is off by {off:e}");
    };
    let of = |v: &[f64]| at.iter().map(|&k| v[k]).collect::<Vec<_>>();
    near("g", &got.gradient, of(&every.gradient), ROUNDING);
    near("diag H", &got.diagonal, of(&every.diagonal), ROUNDING);
    let columns = (at.iter())
        .flat_map(|&j| of(&every.full[whole.count() * j..][..whole.count()]))
        .collect();
    near("H̃", &got.full, columns, RESPONSE);
}

/// The central difference of the average energy along every held pair, the
/// CI re-solved at each point, committed with g there: under
/// `FB_WRITE_FD_REFERENCES=1` alone, by `fd::command`'s line.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let cases = POINTS.map(|name| {
        let plan = relaxed::run(point(name, true), Displace::Pairs(1));
        let got = &plan.output(Probe).got[0];
        let reference = fd::Case {
            value: got.gradient.clone(),
            difference: vec![got.slopes.clone()],
        };
        (name.to_owned(), reference)
    });
    fd::write(TEST, &TAKEN, &cases.into_iter().collect());
}
