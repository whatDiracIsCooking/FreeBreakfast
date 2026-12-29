//! **A module's header fits a screen**, as a ratchet (`docs/style.md`, "A
//! module's header"): the `//!` lines a workspace member's `.rs` opens
//! with are at most [`CAP`]. A file whose header is longer today is in
//! [`CEILINGS`] with its length then as its ceiling, and the list may only
//! shrink.
//!
//! A ceiling is a maximum: a listed file whose header is longer than its
//! ceiling fails, and so does an unlisted one over the cap. A listed file
//! at or under the cap, or gone, fails too, so its entry is dropped in the
//! PR that shortens or moves it; one shorter than its ceiling and still
//! over the cap passes, and its ceiling may be lowered by anyone and need
//! not be. The header is every `//!` line before the first line that is
//! neither one nor blank. Tier 3: it reads files and nothing else.

#![forbid(unsafe_code)]

use fb_doc_check::workspace_sources;

/// The most `//!` lines a file opens with.
const CAP: usize = 60;

/// The files whose header is over [`CAP`] today, one a line in path order:
/// the path from the repository root, a space, and the header's length
/// then as its ceiling. It may only shrink.
const CEILINGS: &str = "\
ci/gpu/src/rdm.rs 107
ci/gpu/src/rdm/rdm3.rs 136
ci/gpu/src/sigma.rs 109
ci/gpu/src/solver.rs 75
ci/gpu/tests/rdm3_device.rs 61
core/gpu/src/device.rs 61
core/gpu/src/flow.rs 120
core/host/src/log.rs 74
doc_check/src/lib.rs 100
doc_check/tests/contracts.rs 80
doc_check/tests/source_rules.rs 62
integrals/gpu/src/df_eri/mod.rs 138
integrals/gpu/src/df_eri/rhf_cubic.rs 72
integrals/gpu/src/df_eri/rhf_cubic_response.rs 93
integrals/gpu/tests/device/cubic_explicit_device.rs 118
integrals/gpu/tests/device/cubic_first_order_device.rs 72
integrals/gpu/tests/device/df_hessian_device.rs 95
integrals/gpu/tests/device/jk_derivative_device.rs 70
integrals/gpu/tests/device/three_center_cubic.rs 105
integrals/host/src/df_metric.rs 64
integrals/host/src/hessian_store.rs 100
integrals/host/src/lib.rs 70
integrals/host/src/s_overlap.rs 70
integrals/host/src/t_kinetic.rs 64
integrals/host/src/v_potential_en.rs 78
integrals/host/tests/host/df_metric_cubic.rs 72
integrals/host/tests/host/one_electron_cubic.rs 65
io/src/basis/mod.rs 66
mcscf/gpu/src/adjoint_xy.rs 67
mcscf/gpu/src/cubic/explicit.rs 67
mcscf/gpu/src/cubic/exyz.rs 64
mcscf/gpu/src/fourth_derivative.rs 64
mcscf/gpu/src/gradient.rs 101
mcscf/gpu/src/hessian.rs 89
mcscf/gpu/src/relaxed_hessian.rs 134
mcscf/gpu/src/root_rotation.rs 69
mcscf/gpu/src/sa_terms.rs 114
mcscf/gpu/src/solve.rs 92
mcscf/gpu/src/third_derivative.rs 117
mcscf/gpu/src/zeta_terms.rs 83
mcscf/gpu/src/zeta_terms/xx.rs 61
mcscf/gpu/src/zvector.rs 228
mcscf/gpu/tests/device/cubic_explicit_device.rs 78
mcscf/gpu/tests/device/nac_device.rs 75
mcscf/gpu/tests/device/rotation_device.rs 65
mcscf/gpu/tests/device/zvectors_device.rs 67
mp2/gpu/src/lib.rs 104
mp2/gpu/tests/mp2_density_device.rs 102
mrpt/gpu/src/caspt2/classes.rs 119
mrpt/gpu/src/caspt2/mod.rs 90
mrpt/gpu/src/caspt2/sigma_ta.rs 68
mrpt/gpu/src/integrals.rs 159
mrpt/gpu/src/intermediates.rs 93
mrpt/gpu/src/nevpt2/adjoint.rs 145
mrpt/gpu/src/nevpt2/cubic_product.rs 172
mrpt/gpu/src/nevpt2/hessian.rs 165
mrpt/gpu/src/nevpt2/hessian_product.rs 322
mrpt/gpu/src/nevpt2/hessian_tangents.rs 120
mrpt/gpu/src/nevpt2/lagrangian.rs 191
mrpt/gpu/src/nevpt2/mod.rs 122
mrpt/gpu/src/nevpt2/nac.rs 140
mrpt/gpu/src/nevpt2/pc.rs 148
mrpt/gpu/src/nevpt2/pc_adjoint.rs 220
mrpt/gpu/src/nevpt2/pc_hvp.rs 291
mrpt/gpu/src/nevpt2/pc_lift.rs 86
mrpt/gpu/src/nevpt2/pc_second.rs 203
mrpt/gpu/src/nevpt2/qd.rs 61
mrpt/gpu/src/nevpt2/qd_adjoint.rs 105
mrpt/gpu/src/nevpt2/qd_hvp.rs 225
mrpt/gpu/src/nevpt2/qd_second.rs 98
mrpt/gpu/src/nevpt2/sc.rs 69
mrpt/gpu/src/nevpt2/sc_adjoint.rs 96
mrpt/gpu/src/nevpt2/sc_hvp.rs 163
mrpt/gpu/src/nevpt2/sc_second.rs 97
mrpt/gpu/src/nevpt2/tangent.rs 149
mrpt/gpu/src/nevpt2/zc.rs 74
mrpt/gpu/tests/common/nevpt2_cubic/qd/point.rs 62
mrpt/gpu/tests/device/caspt2_ras_device.rs 64
mrpt/gpu/tests/device/nevpt2_adjoint_device.rs 73
mrpt/gpu/tests/device/nevpt2_coupling_device.rs 94
mrpt/gpu/tests/device/nevpt2_cubic_qd_body_functional_device.rs 61
mrpt/gpu/tests/device/nevpt2_hessian_product_device.rs 72
mrpt/gpu/tests/device/nevpt2_nac_device.rs 74
mrpt/gpu/tests/device/nevpt2_pc_adjoint_device.rs 70
mrpt/gpu/tests/device/nevpt2_pc_hvp_walk_device.rs 62
mrpt/gpu/tests/device/nevpt2_qd_adjoint_device.rs 107
mrpt/gpu/tests/device/nevpt2_qd_coupling_device.rs 73
mrpt/gpu/tests/device/nevpt2_qd_device.rs 173
mrpt/gpu/tests/device/nevpt2_qd_functional_device.rs 65
mrpt/gpu/tests/device/nevpt2_qd_hessian_product_device.rs 110
mrpt/gpu/tests/device/nevpt2_qd_hessian_tangents_device.rs 76
mrpt/gpu/tests/device/nevpt2_qd_lagrangian_device.rs 78
mrpt/gpu/tests/device/nevpt2_qd_lagrangian_dynamic_device.rs 64
mrpt/gpu/tests/device/nevpt2_qd_lagrangian_stationarity_device.rs 66
mrpt/gpu/tests/device/nevpt2_reference/gradient.rs 99
mrpt/gpu/tests/device/nevpt2_tangent_device.rs 75
mrpt/gpu/tests/nevpt2_cubic_qd_body_casscf/nevpt2_cubic_qd_body_casscf_device.rs 66
orbital_opt/gpu/src/trah.rs 71
recipes/gpu/src/davidson.rs 108
recipes/gpu/src/pcg.rs 110
scf/gpu/src/cubic.rs 86
scf/gpu/src/lib.rs 246
scf/gpu/tests/cphf_device.rs 118
stamps/src/accd.rs 81
stamps/src/lib.rs 83
steps/src/lib.rs 65
steps/src/steps/scf/localization.rs 88
steps/src/write.rs 134
steps/tests/device/casscf_dw_hessian_device.rs 81
steps/tests/device/casscf_hessian_device.rs 80
steps/tests/device/ccsd_hessian_amplitudes_device.rs 62
steps/tests/device/cubic_device.rs 97
steps/tests/device/hessian_device.rs 115
steps/tests/device/mp2_hessian_device.rs 88
steps/tests/device/nevpt2_dw_hessian_device.rs 71
steps/tests/device/open_localization_device.rs 71
steps/tests/device/qd_nevpt2_dw_coupling_hessian_device.rs 96
";

/// The entries of [`CEILINGS`], each a path and its ceiling.
fn ceilings() -> Vec<(&'static str, usize)> {
    let entry = |line: &'static str| {
        let (path, ceiling) = line.split_once(' ').expect("a path, a space, a ceiling");
        (path, ceiling.parse().expect("a ceiling in lines"))
    };
    CEILINGS.lines().map(entry).collect()
}

/// The `//!` lines `text` opens with: those before its first line that is
/// neither a `//!` line nor blank.
fn header(text: &str) -> usize {
    text.lines()
        .map(str::trim_start)
        .take_while(|l| l.is_empty() || l.starts_with("//!"))
        .filter(|l| !l.is_empty())
        .count()
}

/// Each departure of `files` (a path from the root and its text) from the
/// cap or `ceilings`.
fn failures(files: &[(String, String)], ceilings: &[(&str, usize)]) -> Vec<String> {
    let mut out = Vec::new();
    for (path, text) in files {
        let n = header(text);
        match ceilings.iter().find(|(p, _)| p == path) {
            None if n > CAP => out.push(format!(
                "{path} opens with {n} `//!` lines, over the cap of {CAP}: a header says what \
                 its own file holds, and the rest is its items' or its page's"
            )),
            Some(&(_, ceiling)) if n > ceiling => out.push(format!(
                "{path} opens with {n} `//!` lines, over its ceiling of {ceiling} in CEILINGS, \
                 which only shrinks"
            )),
            Some(_) if n <= CAP => out.push(format!(
                "{path} opens with {n} `//!` lines, within the cap of {CAP}: drop its entry \
                 from CEILINGS"
            )),
            _ => {}
        }
    }
    for (p, _) in ceilings {
        if !files.iter().any(|(f, _)| f == p) {
            out.push(format!("{p} is in CEILINGS but is gone: drop its entry"));
        }
    }
    out
}

#[test]
fn a_header_is_within_the_cap_or_its_ceiling() {
    let files = workspace_sources();
    assert!(!files.is_empty(), "no source to scan");
    let departures = failures(&files, &ceilings()).join("\n");
    assert!(departures.is_empty(), "{departures}");
}

#[test]
fn the_ceilings_are_in_path_order_and_over_the_cap() {
    let ceilings = ceilings();
    assert!(ceilings.is_sorted_by(|a, b| a.0 < b.0), "CEILINGS' order");
    let low: Vec<_> = ceilings.iter().filter(|(_, c)| *c <= CAP).collect();
    assert!(low.is_empty(), "ceilings within the cap: {low:?}");
}

/// A source whose header is `n` lines, a blank `//!` among them, then code.
fn source(path: &str, n: usize) -> (String, String) {
    let text = "//! A line.\n".repeat(n - 1) + "//!\n\nuse std::fmt;\n//! No header.\n";
    (path.to_owned(), text)
}

#[test]
fn a_header_ends_at_the_first_line_of_code() {
    assert_eq!(header(&source("a.rs", 7).1), 7);
    assert_eq!(
        header("//! One.\n\n//! Two.\n#![forbid(unsafe_code)]\n//! No.\n"),
        2
    );
    assert_eq!(header("/// An item's.\nfn f() {}\n"), 0);
}

#[test]
fn a_listed_header_over_its_ceiling_fails() {
    let files = [source("a.rs", 81), source("b.rs", 80)];
    let found = failures(&files, &[("a.rs", 80), ("b.rs", 80)]);
    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(found[0].starts_with("a.rs opens with 81"), "{found:#?}");
    assert!(found[0].contains("its ceiling of 80"), "{found:#?}");
}

#[test]
fn a_listed_header_within_the_cap_or_gone_fails() {
    let files = [source("a.rs", CAP), source("b.rs", CAP + 1)];
    let found = failures(&files, &[("a.rs", 80), ("b.rs", 80), ("gone.rs", 80)]);
    assert_eq!(found.len(), 2, "{found:#?}");
    assert!(found[0].contains("a.rs") && found[0].contains("drop its entry"));
    assert!(found[1].starts_with("gone.rs is in CEILINGS but is gone"));
}

#[test]
fn an_unlisted_header_over_the_cap_fails() {
    let files = [source("a.rs", CAP + 1), source("b.rs", CAP)];
    let found = failures(&files, &[]);
    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(found[0].starts_with("a.rs opens with 61"), "{found:#?}");
    assert!(found[0].contains("over the cap of 60"), "{found:#?}");
}
