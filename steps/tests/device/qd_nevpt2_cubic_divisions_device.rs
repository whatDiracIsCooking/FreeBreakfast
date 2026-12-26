//! The QD cubic's table of divisions on a card (tier 4,
//! `docs/nevpt2_cubic.md`, "The divisions"): each quantity the cubic
//! divides by, planted past its bound, refused `Numerical` by the step that
//! first forms it, by its message, no later step run; and an accepted
//! point's `gaps`, the Hessian's.
//!
//! The gaps are planted in `h2co_c2v_sto3g`'s CASSCF energies, SC-QD over
//! two roots at weights (0.6, 0.4), one written `casscf.json` edited and
//! loaded by each run. The rates are formed past the Lagrangian's symmetry
//! gate, which refuses edited energies, so each is at a stationary point:
//! φ over a written `nevpt2_response.json` whose H_eff eigenvalues are
//! brought together, θ beside an equilateral H₃⁺'s degenerate roots.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs and host checks, outside any step's body"
)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use fb_core::error_handling::{Error, ErrorKind};
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, run};

use crate::common;
use crate::nevpt2_hessian_device::{qd_c2v_text, refused_with};

/// The steps a refusal after H_eff leaves run: the CASSCF and those before
/// it, and `hessian_shell`, the geometry's one-electron derivatives, which
/// reads no other step.
const BEFORE: [&str; 10] = [
    "overlap",
    "core_hamiltonian",
    "nuclear_repulsion",
    "metric",
    "orthogonalizer",
    "guess",
    "eri",
    "scf",
    "casscf",
    "hessian_shell",
];
/// The apex's displacement from the equilateral H₃⁺, Å.
const OFF: f64 = 0.1;
/// The later steps that write files, each its table's `write`.
const WRITERS: [&str; 5] = [
    "nevpt2_eigenvector_response",
    "casscf_hessian_response",
    "nevpt2_hessian_response",
    "nevpt2_hessian_skeleton",
    "nevpt2_cubic_response",
];

/// The case at its unequal weights.
fn text() -> String {
    qd_c2v_text().replace("nroots = 2\n", "nroots = 2\nweights = [0.6, 0.4]\n")
}

/// The light QD fixture, skew H₃⁺ in 6-31G, as SC-QD over two roots at
/// (0.6, 0.4).
fn h3_text() -> String {
    let dir = common::data("nevpt2_hessian_light");
    std::fs::read_to_string(dir.join("h3p_skew_631g_sa2.toml"))
        .unwrap()
        .replace("nroots = 2\n", "nroots = 2\nweights = [0.6, 0.4]\n")
        .replace("[nevpt2]\n", "[nevpt2]\ncontraction = \"sc\"\n")
        .replace(
            "xyz = \"h3p_skew_631g_sa2.xyz\"",
            &format!("xyz = \"{}\"", dir.join("h3p_skew_631g_sa2.xyz").display()),
        )
}

/// H₃⁺ over CAS(2,3) and three roots at (0.5, 0.3, 0.2), its apex
/// [`OFF`] from the equilateral triangle's, where roots 1 and 2 are the
/// degenerate E′ pair: they turn into each other at about a quarter over
/// that displacement per Å, 2.5 per bohr here.
fn near_equilateral_text(dir: &Path) -> String {
    let xyz = dir.join("h3p_near_equilateral.xyz");
    let (x, y) = (0.45 + 0.6 * OFF, 0.45 * 3.0_f64.sqrt() + 0.8 * OFF);
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        &xyz,
        format!("3\nH3+\nH 0.0 0.0 0.0\nH 0.9 0.0 0.0\nH {x} {y} 0.0\n"),
    )
    .unwrap();
    format!(
        "[molecule]\nxyz = \"{}\"\ncharge = 1\nmultiplicity = 1\n[basis]\n\
         name = \"6-31g\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n\
         energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n[casscf]\nncas = 3\n\
         nelecas = 2\nnroots = 3\nweights = [0.5, 0.3, 0.2]\nconv_tol_grad = 1e-10\n\
         [nevpt2]\nquasi_degenerate = true\ncontraction = \"sc\"\n",
        xyz.display()
    )
}

/// The cubic of state 0 of `case`, every later writer's files asked for.
fn cubic_text(case: &str) -> String {
    let writes: String = (WRITERS.iter())
        .map(|s| format!("[{s}]\nwrite = true\n"))
        .collect();
    format!("{case}[cubic]\nroot = 0\n{writes}")
}

/// The JSON file `at`.
fn json(at: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(at).unwrap()).unwrap()
}

/// The run of `text`, its directory, `input` loaded where given.
fn ran(text: &str, name: &str, input: Option<&Path>) -> PathBuf {
    let mut config = Config::parse(text, &common::data("nevpt2_hessian")).unwrap();
    let output = common::fresh_output(name);
    config.input = input.map(Path::to_path_buf);
    config.output = Some(output.clone());
    run(config, Backing::Real).expect(name);
    output
}

/// The refusal of the cubic `text` run into `name`, printed.
fn refused_cubic(text: &str, name: &str, input: Option<&Path>) -> Error {
    let mut config = Config::parse(text, &common::data("nevpt2_hessian")).unwrap();
    config.input = input.map(Path::to_path_buf);
    config.output = Some(common::fresh_output(name));
    let Err(error) = run(config, Backing::Real) else {
        panic!("{name}: the cubic is refused");
    };
    println!("{name}: {error}");
    assert_eq!(error.kind, ErrorKind::Numerical, "{error}");
    error
}

/// The cubic's plan: its steps and what each reads.
fn edges() -> Vec<(&'static str, Vec<&'static str>)> {
    let mut config = Config::parse(&cubic_text(&text()), &common::data("nevpt2_hessian")).unwrap();
    config.output = None;
    run(config, Backing::Dry).expect("the plan").plan.edges()
}

/// The plan's steps.
fn steps() -> BTreeSet<&'static str> {
    edges().into_iter().map(|(name, _)| name).collect()
}

/// The steps of the cubic's plan that `step` runs before: its descendants.
fn after(step: &str) -> BTreeSet<&'static str> {
    let edges = edges();
    let mut after = BTreeSet::new();
    loop {
        let next: BTreeSet<_> = (edges.iter())
            .filter(|(_, reads)| reads.iter().any(|r| *r == step || after.contains(r)))
            .map(|(name, _)| *name)
            .collect();
        if next == after {
            return after;
        }
        after = next;
    }
}

/// `e` is `step`'s alone, by `names`, and no file of a step after it is in
/// the run's directory.
fn is_the_steps(e: &Error, step: &str, names: &[&str], run: &str) {
    let text = e.to_string();
    for name in names {
        assert!(e.message.contains(name), "names {name}: {text}");
    }
    assert!(text.contains(&format!("[step '{step}']")), "{text}");
    assert!(!text.contains("[and also:"), "one step refused: {text}");
    let after = after(step);
    for entry in std::fs::read_dir(Path::new(env!("CARGO_TARGET_TMPDIR")).join(run)).unwrap() {
        let file = entry.unwrap().file_name().into_string().unwrap();
        let of = after.iter().find(|s| file.starts_with(**s));
        assert!(of.is_none(), "{of:?} ran: {file}");
    }
}

/// Each bound of the table that a QD state's run first forms, planted
/// past it (the module's doc). `nevpt2_response` refuses two roots 5e-9 Eh
/// apart, root 1 at 5e-9 under the ensemble's edge E_2 (a three-root
/// CASCI's), and two QD states meeting, the roots' coupling zero by
/// symmetry; `nevpt2_eigenvector_response` φ past 0.5 per bohr at two
/// states 1e-3 Eh apart; and `nevpt2_hessian_response` θ past the cubic's
/// 1 per bohr, under the Hessian's 10. The first four run no CP solve:
/// every step of the plan past [`BEFORE`] is after `nevpt2_response`, and
/// the CP columns' after `nevpt2_eigenvector_response`. θ is itself the CP
/// columns', and its refusal runs no product and none of the cubic's steps.
/// Slow: `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative, the chain whose divisions it reads.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case's first run writes the SC-QD energy and the CASSCF
// that its CASCI and its edited runs load.
fn each_division_past_the_cubics_bound_is_refused_and_no_later_step_runs() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (first, pairs, columns) = (
        "nevpt2_response",
        "nevpt2_eigenvector_response",
        "nevpt2_hessian_response",
    );
    let (steps, later) = (steps(), after(first));
    let before: Vec<_> = (steps.iter().filter(|s| !later.contains(*s))).collect();
    assert!(
        before.iter().all(|s| BEFORE.contains(s) || **s == first),
        "a step past the CASSCF that no refusal stops: {before:?}"
    );
    assert!(WRITERS.iter().all(|s| later.contains(s)), "{later:?}");
    assert!(after(pairs).contains("casscf_hessian_response"));
    assert!(after(columns).contains("nevpt2_cubic_response"));

    let written = ran(&text(), "qd_cubic_divisions_casscf", None);
    let energy = json(&written.join("nevpt2.json"));
    let qd = &energy["quasi_degenerate"]["effective_hamiltonian"];
    let h = |i: usize, j: usize| qd[i][j].as_f64().unwrap();
    assert!(h(0, 1).abs() <= 1e-10, "the roots' coupling {}", h(0, 1));
    let text = text();
    let (casscf, _) = text.split_once("[casscf]\n").expect("a CASSCF");
    let casci = format!(
        "{casscf}[casci]\nncas = 6\nnelecas = 6\nactive = [5, 6, 7, 8, 9, 10]\n\
         nroots = 3\nstart = \"input\"\n"
    );
    let casci = ran(&casci, "qd_cubic_divisions_casci", Some(&written));
    let edge = json(&casci.join("casci.json"))["energies"][2]
        .as_f64()
        .unwrap();

    let meet = h(0, 0) - h(1, 1);
    let refused = |run: &str, step: &str, names: &[&str], edit: &dyn Fn(&mut [f64])| {
        let e = refused_with(&cubic_text(&text), &written, run, edit);
        is_the_steps(&e, step, names, run);
    };
    let roots = ["QD cubic", "CASSCF roots 0 and 1", "three times"];
    refused("qd_cubic_divisions_roots", first, &roots, &|e| {
        e[1] = e[0] + 5e-9;
    });
    let names = ["QD cubic", "the ensemble's edge, roots 1 and 2"];
    refused("qd_cubic_divisions_edge", first, &names, &|e| {
        e[1] = edge - 5e-9;
    });
    let names = ["states 0 and 1 of H_eff"];
    refused("qd_cubic_divisions_qd", first, &names, &|e| e[1] += meet);

    // φ over the stationary point's own couplings: `nevpt2_response`
    // loaded, H_eff's eigenvalues in its record 1e-3 Eh apart.
    let response = "[nevpt2_response]\nwrite = true\n";
    let written = ran(
        &format!("{}[hessian]\nroot = 0\n{response}", h3_text()),
        "qd_cubic_divisions_response",
        None,
    );
    let at = written.join("nevpt2_response.json");
    let mut record = json(&at);
    let eigenvalues = &mut record["quasi_degenerate"]["eigenvalues"];
    eigenvalues[1] = serde_json::json!(eigenvalues[0].as_f64().unwrap() + 1e-3);
    std::fs::write(&at, record.to_string()).unwrap();
    let run = "qd_cubic_divisions_phi";
    let text = h3_text().replace("[casscf]\n", "[casscf]\nload = true\n");
    let text = format!("{}[nevpt2_response]\nload = true\n", cubic_text(&text));
    let e = refused_cubic(&text, run, Some(&written));
    let names = ["QD state 0 mixes into state 1", "coordinate", "past 0.5"];
    is_the_steps(&e, pairs, &names, run);

    let run = "qd_cubic_divisions_theta";
    let dir = common::fresh_output("qd_cubic_divisions_geometry");
    let e = refused_cubic(&cubic_text(&near_equilateral_text(&dir)), run, None);
    let names = [
        "CASSCF roots 1 and 2 rotate into each other",
        "coordinate",
        "past 1:",
    ];
    is_the_steps(&e, columns, &names, run);
}

/// An accepted point's `gaps`, `h3p_skew_631g_sa2` as SC-QD over two roots
/// at (0.6, 0.4): a run of `[cubic]` alone and a run of `[hessian]` alone
/// over one written CASSCF, every gap of the table finite, positive and
/// the same within 1e-10 Eh, the edge's Davidson and H_eff's rounding all
/// that differ; `max_theta` and `phi` under their bounds.
/// Slow: `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the two derivatives load the case's own CASSCF.
fn an_accepted_cubics_gaps_are_the_hessians() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let text = h3_text();
    let written = ran(&text, "qd_cubic_gaps_casscf", None);
    let loaded = text.replace("[casscf]\n", "[casscf]\nload = true\n");
    let record = |table: &str, name: &str, file: &str| {
        let started = std::time::Instant::now();
        let out = ran(&format!("{loaded}{table}"), name, Some(&written));
        println!("{name}: {:.1} s", started.elapsed().as_secs_f64());
        json(&out.join(file))
    };
    let cubic = record("[cubic]\n", "qd_cubic_gaps_cubic", "cubic.json");
    let hessian = record("[hessian]\n", "qd_cubic_gaps_hessian", "hessian.json");
    println!(
        "gaps {} and {}, max_theta {}, phi {}",
        cubic["gaps"], hessian["gaps"], cubic["max_theta"], cubic["phi"]
    );
    let gaps = |r: &serde_json::Value| r["gaps"].as_object().expect("the gaps").clone();
    let (got, want) = (gaps(&cubic), gaps(&hessian));
    assert!(got.keys().eq(want.keys()) && !got.is_empty());
    for (key, value) in &want {
        let (g, w) = (got[key].as_f64().unwrap(), value.as_f64().unwrap());
        assert!(w > 1e-8 && (g - w).abs() <= 1e-10, "{key}: {g} and {w}");
    }
    let rate = |key: &str| cubic[key].as_f64().expect(key);
    assert!(rate("max_theta") > 0.0 && rate("max_theta") <= 1.0);
    assert!(rate("phi") > 0.0 && rate("phi") <= 0.5);
}
