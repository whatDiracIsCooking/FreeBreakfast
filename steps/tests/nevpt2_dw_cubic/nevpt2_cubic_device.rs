//! `cubic` beside `[nevpt2]` on a card (tier 4, `docs/nevpt2_cubic.md`,
//! "Steps", "The bars", "Where there is no cubic"): the SC-NEVPT2 cubic
//! of one root, the chain from the config, at `fb-mrpt`'s cubic harness
//! point, and PC's refusals. PC's cubic there is
//! `nevpt2_pc_cubic_device.rs`'.
//!
//! - **Check (a)**, `common/nevpt2_cubic.rs`' `the_one_root_total`: the
//!   cubic's total against the harness's directional one along the
//!   water's six in-plane coordinates (`[hessian] coordinates`, two
//!   orthonormal in-plane directions an atom, the rows the harness's SC
//!   arrays hold, its directions and v all in the plane, so the total's
//!   projection onto it is no change).
//! - **The Hessian's refusals stand**: PC's in a cubic's run, each on the
//!   Hessian's own fixture with `[cubic]` beside, `[hessian] pc_floor = 0`:
//!   the class kept under 1e-10 by `nevpt2_response`'s walk, before its
//!   Lagrangian, and the Schur lift within a millibohr by
//!   `nevpt2_hessian_response`, every coordinate named.
//!
//! The plan's budget holds at its peak: the ledger's own check, on every
//! run.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own configs and host checks, outside any step's body"
)]

use fb_core_gpu::budget::Backing;
use fb_steps::Config;

use crate::common;
use crate::common::nevpt2_cubic::{CASE, the_one_root_total};

/// The water's atoms, from the run's geometry.
fn atoms() -> Vec<[f64; 3]> {
    let xyz = std::fs::read_to_string(common::runs().join(format!("{CASE}.xyz"))).unwrap();
    (xyz.lines().skip(2))
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Vec<f64> = (l.split_whitespace().skip(1))
                .map(|t| t.parse().unwrap())
                .collect();
            [v[0], v[1], v[2]]
        })
        .collect()
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let norm = a.iter().map(|v| v * v).sum::<f64>().sqrt();
    a.map(|v| v / norm)
}

/// The water's in-plane rows, two orthonormal directions an atom.
fn plane() -> Vec<Vec<f64>> {
    let at = atoms();
    let e1 = unit(sub(at[1], at[0]));
    let normal = unit(cross(e1, sub(at[2], at[0])));
    let e2 = unit(cross(normal, e1));
    let x = 3 * at.len();
    let mut rows = Vec::new();
    for atom in 0..at.len() {
        for e in [e1, e2] {
            let mut row = vec![0.0; x];
            row[3 * atom..3 * atom + 3].copy_from_slice(&e);
            rows.push(row);
        }
    }
    rows
}

/// Check (a) (the module's doc) under SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_sc_cubic_at_the_harness_point_is_its_directional_total() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    the_one_root_total(Some(&plane()), "sc");
}

/// The error of `[cubic]` beside PC-NEVPT2 at `[hessian] pc_floor = 0` on
/// the Hessian's fragment `text` (over `tests/data/nevpt2_hessian/`), into
/// `output`: refused `Numerical`, its message printed.
// FULL CHAIN: the Hessian's refusal fixtures, `[cubic]` beside, each its
// own fragment.
fn pc_refused(text: &str, output: &str) -> fb_core::error_handling::Error {
    let dir = common::data("nevpt2_hessian");
    let text = format!("{text}[hessian]\npc_floor = 0.0\n[cubic]\n");
    let mut config = Config::parse(&text, &dir).unwrap();
    config.output = Some(common::fresh_output(output));
    let Err(error) = fb_steps::run(config, Backing::Real) else {
        panic!("{output}: the PC cubic is refused");
    };
    println!("{output}: {error}");
    assert_eq!(
        error.kind,
        fb_core::error_handling::ErrorKind::Numerical,
        "{error}"
    );
    error
}

/// The kept refusal in a cubic's run (the module's second item):
/// `h2co_c2v_sto3g`, whose Sr keeps under 1e-10 at `pc_floor = 0`, refused
/// by `nevpt2_response`'s walk naming Sr and the `pc_floor` that cuts it.
/// Slow: the Hessian's `a_class_kept_under_1e_10_is_refused_before_the_lagrangian`
/// is its fast representative, the same walk.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_class_kept_under_1e_10_is_refused_in_a_cubics_run() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("h2co_c2v_sto3g.toml")).unwrap();
    let error = pc_refused(&text, "nevpt2_cubic_pc_kept");
    let m = &error.message;
    assert!(m.contains("nevpt2_response: "), "{m}");
    let origin = error.origin.file();
    assert!(origin.ends_with("walks.rs"), "the walk's: {origin}");
    assert!(
        m.contains("Sr keeps ") && m.contains("pc_floor of 1e-10 cuts it"),
        "{m}"
    );
}

/// The Schur-lift refusal in a cubic's run (the module's second item):
/// `hcn_sto3g` at CAS(6,6) over orbitals 4 to 9, whose x and y coordinates
/// lift Sir's null modes within a millibohr at `pc_floor = 0`, refused by
/// `nevpt2_hessian_response` naming each, and no z coordinate.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_schur_lift_within_a_millibohr_is_refused_in_a_cubics_run() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("hcn_sto3g.toml")).unwrap();
    let text = (text.replace("ncas = 4", "ncas = 6"))
        .replace("nelecas = 4", "nelecas = 6")
        .replace("active = [5, 6, 7, 8]", "active = [4, 5, 6, 7, 8, 9]")
        .replace("contraction = \"sc\"", "contraction = \"pc\"");
    let error = pc_refused(&text, "nevpt2_cubic_pc_lift");
    let m = &error.message;
    assert!(
        m.contains("nevpt2_hessian_response: ") && m.contains("within 1e-3 bohr"),
        "{m}"
    );
    for x in 0..9 {
        let named = format!(
            "atom {}'s {}, class Sir, t* ",
            x / 3,
            ["x", "y", "z"][x % 3]
        );
        assert_eq!(m.contains(&named), x % 3 != 2, "{named}: {m}");
    }
}
