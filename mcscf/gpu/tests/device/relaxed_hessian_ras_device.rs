//! `fb_mcscf::relaxed_hessian::RelaxedHessian` (tier 4) over a restricted
//! space ([`Response::restricted`](fb_mcscf::relaxed_hessian::Response::restricted)),
//! on `rasscf_df.json`'s RASSCF minima of ammonia, 6-31G /
//! cc-pVDZ-JKFIT, three core orbitals and `ras = [1, 2, 1]` at one hole
//! and one electron, 73 pairs with the active–active ones across the
//! subspaces among them: `nh3_631g_ras121`, state-specific, and
//! `nh3_631g_ras121_sa2`, two singlets at equal weights
//! (`tools/emit/rasscf_reference.py`). The space is five blocks, so the CI
//! runs in the full layout.
//!
//! The plan and the checks are `relaxed_hessian_device.rs`'s over the
//! space (`docs/rasscf.md`, "The bars": the CASSCF's): the roots at the
//! fixture's orbitals within 1e-8 hartree of its committed ones; H̃ over
//! every unit vector positive definite, each case a minimum of the relaxed
//! energy (the fixture's guard: its least eigenvalue past 1e-3 Eh); and H̃
//! x against the central difference of the corrected gradient with the CI
//! re-solved at `C exp(±h κ(x))`, h = 1e-4, along two unit directions, the
//! first over the active–active pairs alone and the second over every
//! pair, committed once to `tests/data/relaxed_hessian_ras_device_fd.json`
//! by `writes_the_difference_references` with g at the minimum, its
//! guard, to the difference's truncation, F's rounding, the CI's residual
//! over its gap (the averaged roots', and the fixture's `ci_gap` to the
//! first root past them) and the response's 1e-8.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common::fd;
use crate::relaxed_hessian_device::{Case, Reference, STEP, check, data, references, run};

/// This file's references, and what they were taken at.
const TEST: &str = "relaxed_hessian_ras_device";
/// The seeds of the two directions: over the active–active pairs, then
/// over every pair.
const DIRECTIONS: [u64; 2] = [0x3474_0001, 0x3474_0002];
const TAKEN: fd::Taken = fd::Taken {
    h: STEP,
    seed: 0,
    directions: DIRECTIONS,
};
/// The cases: state-specific, then the two-root average.
const CASES: [&str; 2] = ["nh3_631g_ras121", "nh3_631g_ras121_sa2"];

/// A row-major `{shape, values}` matrix of the fixture, column-major.
fn column_major(v: &serde_json::Value) -> Vec<f64> {
    let shape: Vec<usize> = (v["shape"].as_array().expect("a shape").iter())
        .map(|d| d.as_u64().expect("an extent") as usize)
        .collect();
    let values = numbers(&v["values"]);
    let (rows, columns) = (shape[0], shape[1]);
    let mut out = vec![0.0; rows * columns];
    for i in 0..rows {
        for j in 0..columns {
            out[i + rows * j] = values[i * columns + j];
        }
    }
    out
}

fn numbers(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().expect("numbers").iter())
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

/// The two cases' minima: their orbitals, in the tree's AO order, and
/// roots; the directions over their pairs.
fn reference() -> Reference {
    let doc: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("rasscf_df.json")).expect("the fixture"),
    )
    .expect("the fixture");
    let all = doc["cases"].as_array().expect("cases");
    let find = |name: &str| all.iter().find(|c| c["name"] == name).expect("the case");
    let first = find(CASES[0]);
    let size = |key: &str| first[key].as_u64().expect("a size") as usize;
    let sizes = |key: &str| -> Vec<usize> {
        (first[key].as_array().expect("sizes").iter())
            .map(|s| s.as_u64().expect("a size") as usize)
            .collect()
    };
    let rows: Vec<String> = (first["atoms"].as_array().expect("atoms").iter())
        .map(|a| {
            let a = a.as_array().expect("an atom");
            let at = |k: usize| a[k].as_f64().expect("a coordinate");
            format!(
                "{} {} {} {}",
                a[0].as_str().expect("a symbol"),
                at(1),
                at(2),
                at(3)
            )
        })
        .collect();
    let xyz = format!("{}\n{}\n{}\n", rows.len(), CASES[0], rows.join("\n"));
    let molecule = fb_io::xyz::parse_xyz(&xyz, 0, 1).expect("the molecule");
    let nelec = sizes("nelec");
    let mut reference = Reference {
        molecule,
        n_mo: size("nmo"),
        n_core: size("ncore"),
        n_act: size("ncas"),
        active: sizes("ras"),
        limits: Some((size("max_holes"), size("max_electrons"))),
        n_alpha: nelec[0],
        n_beta: nelec[1],
        cases: Vec::new(),
    };
    let pairs = reference.pairs();
    let (nc, no) = (reference.n_core, reference.n_core + reference.n_act);
    let crossing: Vec<usize> = (nc..no)
        .flat_map(|q| (q + 1..no).filter_map(move |p| pairs.position(p, q)))
        .collect();
    assert!(!crossing.is_empty(), "the space has active–active pairs");
    let mut over_crossing = vec![0.0; pairs.count()];
    for (&at, v) in crossing
        .iter()
        .zip(fd::direction(DIRECTIONS[0], crossing.len()))
    {
        over_crossing[at] = v;
    }
    let directions = vec![over_crossing, fd::direction(DIRECTIONS[1], pairs.count())];
    reference.cases = CASES
        .iter()
        .map(|name| {
            let case = find(name);
            assert_eq!(case["basis"], "6-31g");
            assert_eq!(case["aux_basis"], "cc-pvdz-jkfit");
            assert_eq!(case["ras"], first["ras"], "{name}: one space");
            let minimum = &case["minimum"];
            let roots = minimum["roots"].as_array().expect("roots");
            assert_eq!(
                minimum["pairs"].as_array().expect("pairs").len(),
                pairs.count(),
                "{name}: the fixture's pairs are the tree's"
            );
            Case {
                name: (*name).to_owned(),
                weights: numbers(&case["weights"]),
                energies: roots
                    .iter()
                    .map(|r| r["energy"].as_f64().expect("an energy"))
                    .collect(),
                c: column_major(&minimum["c"]),
                ci: roots
                    .iter()
                    .flat_map(|r| numbers(&r["ci"]["values"]))
                    .collect(),
                next_gap: minimum["ci_gap"].as_f64().expect("the gap"),
                directions: directions.clone(),
            }
        })
        .collect();
    reference
}

/// Every check, over one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ras_relaxed_hessian_is_positive_and_the_relaxed_gradients_derivative() {
    check(&run(reference(), false), TEST, |name| {
        fd::read(TEST, &TAKEN, name)
    });
}

/// The central difference of the corrected gradient along each direction,
/// the CI re-solved over the space at each point, committed with g at the
/// minimum: under `FB_WRITE_FD_REFERENCES=1` alone, by `fd::command`'s
/// line.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let started = std::time::Instant::now();
    let plan = run(reference(), true);
    println!("the run took {:.1} s", started.elapsed().as_secs_f64());
    fd::write(
        TEST,
        &TAKEN,
        &references(&plan, |p, m| (p - m) / (2.0 * STEP)),
    );
}
