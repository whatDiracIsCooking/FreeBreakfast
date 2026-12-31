//! A committed finite-difference reference names its generator and is
//! guarded (`docs/testing.md`, "Finite-difference references are
//! generated, not recomputed").
//!
//! Every `tests/data/<test>_fd.json` in the workspace's members carries a
//! `provenance` with its `command`, its `revision` and its `card`. The
//! command runs `--test <test>` and `--exact <case>`, and the crate's
//! `tests/<test>.rs` defines that case (or, where the binary is a
//! directory holding a module a former file, `--exact <module>::<case>`
//! and `tests/<test>/<module>.rs`), which writes only under
//! `FB_WRITE_FD_REFERENCES` (it calls `fd::writing()`), and reads the
//! reference elsewhere (`fd::read(`), where the guard is.
//!
//! And no source takes a difference outside a generator case: the tree's
//! stencils, a parenthesised difference over `2.0 * h` or `12.0 * h`, the
//! step `h` named anything, appear only in a generator case's body or a
//! function exempt with its reason. It is a text scan of that shape, so a
//! difference spelled another way is not seen.
//!
//! And no source names a card by running a vendor's tool (`nvidia-smi`,
//! `rocm-smi`): a reference's `card` is the runtime's name of the card the
//! run used.
//!
//! And a second analytic path that is committed ([`SECOND_PATHS`]) is
//! computed only where it is defined, written and guarded.
//!
//! A reference carried from the retired C++ tree, whose generator is no
//! test case, is listed with that generator cited at the tag instead, and
//! every file beside it is listed too.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::Path;

use fb_doc_check::{code_only, fn_items, line_of, words, workspace_root};

/// The string value of `key` in `json`'s text, the first one.
fn string_value<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let at = json.find(&format!("\"{key}\""))?;
    let rest = &json[at + key.len() + 2..];
    let open = rest.find('"')?;
    let rest = &rest[open + 1..];
    Some(&rest[..rest.find('"')?])
}

/// The word after `flag` in `command`.
fn after<'a>(command: &'a str, flag: &str) -> Option<&'a str> {
    let mut words = command.split_whitespace();
    words.find(|w| *w == flag)?;
    words.next()
}

/// The test file a command's `--test` and `--exact` name, from the
/// crate's `tests/`, and its case: `<test>.rs`, or `<test>/<module>.rs`
/// where the case is `<module>::<case>`.
fn target(command: &str) -> Option<(String, &str)> {
    let (test, exact) = (after(command, "--test")?, after(command, "--exact")?);
    Some(match exact.split_once("::") {
        Some((module, case)) => (format!("{test}/{module}.rs"), case),
        None => (format!("{test}.rs"), exact),
    })
}

/// What is wrong with the reference `name` whose text is `json`, `source`
/// the text of the test file its command names (`None` when the crate has
/// no such file).
fn problems(name: &str, json: &str, source: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    if !json.contains("\"provenance\"") {
        out.push(format!("{name}: no provenance"));
    }
    for key in ["revision", "card"] {
        if string_value(json, key).is_none_or(str::is_empty) {
            out.push(format!("{name}: no provenance {key}"));
        }
    }
    let Some(command) = string_value(json, "command") else {
        out.push(format!("{name}: no command that writes it"));
        return out;
    };
    let Some((file, case)) = target(command) else {
        out.push(format!(
            "{name}: its command `{command}` names no --test and --exact case"
        ));
        return out;
    };
    let Some(source) = source else {
        out.push(format!("{name}: its command's test has no tests/{file}"));
        return out;
    };
    let code = code_only(source);
    let generator = fn_items(&code).into_iter().find(|f| f.name == case);
    match generator.and_then(|f| f.body) {
        None => out.push(format!(
            "{name}: tests/{file} defines no generator case `{case}`"
        )),
        Some((open, close)) => {
            if !code[open..close].contains("fd::writing()") {
                out.push(format!(
                    "{name}: `{case}` writes without asking fd::writing(), so a gate would \
                     take the difference"
                ));
            }
            let outside = format!("{}{}", &code[..open], &code[close..]);
            if !outside.contains("fd::read(") {
                out.push(format!(
                    "{name}: tests/{file} reads the reference nowhere outside its \
                     generator, so no check or guard holds it"
                ));
            }
        }
    }
    out
}

#[test]
fn every_fd_reference_names_its_generator_and_is_guarded() {
    let root = workspace_root();
    let mut found = BTreeSet::new();
    fb_doc_check::files_under(&root, &["json"], &mut found);
    let references: Vec<_> = found
        .into_iter()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with("_fd.json"))
                && p.parent().is_some_and(|d| d.ends_with("tests/data"))
        })
        .collect();
    assert!(
        references
            .iter()
            .any(|p| p.ends_with("integrals/gpu/tests/data/three_center_hessian_fd.json")),
        "the scan finds the kernel tests' references: {references:?}"
    );
    let mut failures = Vec::new();
    for path in &references {
        let json = std::fs::read_to_string(path).unwrap();
        let name = path.strip_prefix(&root).unwrap().display().to_string();
        let tests = path.parent().and_then(Path::parent).unwrap();
        let source = string_value(&json, "command")
            .and_then(target)
            .and_then(|(file, _)| std::fs::read_to_string(tests.join(file)).ok());
        failures.extend(problems(&name, &json, source.as_deref()));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The fixture: a reference with everything passes, and each missing part
/// fails, named.
#[test]
fn a_reference_without_its_generator_or_guard_fails() {
    let json = r#"{"provenance": {"command": "FB_WRITE_FD_REFERENCES=1 cargo test --test t -- --exact gen", "revision": "abc", "card": "X"}}"#;
    let good = "fn check() { let r = fd::read(TEST); }\n\
                fn gen() { if !fd::writing() { return; } fd::write(); }\n";
    assert_eq!(problems("r", json, Some(good)), [] as [String; 0]);

    let no_card = json.replace(r#""card": "X""#, r#""card": """#);
    assert!(problems("r", &no_card, Some(good))[0].contains("no provenance card"));
    let no_command = r#"{"provenance": {"revision": "abc", "card": "X"}}"#;
    assert!(problems("r", no_command, Some(good))[0].contains("no command"));
    assert!(problems("r", json, None)[0].contains("has no tests/t.rs"));
    let no_generator = "fn check() { let r = fd::read(TEST); }\n";
    assert!(problems("r", json, Some(no_generator))[0].contains("no generator case `gen`"));
    let always = "fn check() { let r = fd::read(TEST); }\nfn gen() { fd::write(); }\n";
    assert!(problems("r", json, Some(always))[0].contains("fd::writing()"));
    let unguarded = "fn gen() { if !fd::writing() { return; } fd::write(); }\n";
    assert!(problems("r", json, Some(unguarded))[0].contains("reads the reference nowhere"));

    // A binary that is a directory: the case's module is its former file.
    let folded = json.replace("--test t -- --exact gen", "--test d -- --exact m::gen");
    assert_eq!(problems("r", &folded, Some(good)), [] as [String; 0]);
    assert!(problems("r", &folded, None)[0].contains("has no tests/d/m.rs"));
}

/// The tag every carried reference's generator is cited at.
const TAG: &str = "cpp-final:";

/// The references carried from the retired C++ tree, by path from the
/// repository root, each with the generator that wrote it there, cited at
/// [`TAG`] and not ported (the data is frozen): whole-calculation
/// differences of re-converged energies, and the energies a frozen-core
/// gradient case reads beside them; the NEVPT2 Hessian's semi-numerical
/// ladders, differences of re-converged gradients; and the QD-NEVPT2
/// coupling's differences of re-converged overlaps and H_eff, with the
/// brute-force PT2 transition densities beside them. No test case
/// writes them, so the scan above does not see them; this list does. The
/// data README beside them names each generator, and a pytest guard holds
/// each file to its schema and its pinned bytes. A generator ported into the tree since writes a
/// file of its own beside them, listed with the port's path, and
/// so does a whole-calculation generator new to the tree whose references
/// are no test's `_fd.json` (the dynamically weighted NEVPT2 Hessian's,
/// the doublet's, and the uniform space's; and the CASPT2 gradient's at
/// dynamic weights, of XDW and RMS and of a doublet).
const CARRIED: &[(&str, &str)] = &[
    (
        "mrpt/gpu/tests/data/nevpt2_gradient/nevpt2_gradient.json",
        "cpp-final:tools/emit/nevpt2_gradient_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/nevpt2_gradient/nevpt2_gradient_frozen_core.json",
        "tools/emit/nevpt2_gradient_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_gradient/h2co_ccpvdz_sa2.json",
        "cpp-final:tools/qd_nevpt2_gradient",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_gradient/h2co_ccpvdz_sa2_weighted.json",
        "cpp-final:tools/qd_nevpt2_gradient",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3.json",
        "cpp-final:tools/qd_nevpt2_gradient",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3_frozen_core.json",
        "tools/emit/dw_qd_nevpt2_derivative_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3_weighted.json",
        "cpp-final:tools/qd_nevpt2_gradient",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_gradient/h6_631g_sa2.json",
        "cpp-final:tools/qd_nevpt2_gradient",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_gradient/h8_ring12_ccpvdz_cas66_sa2.json",
        "cpp-final:tools/qd_nevpt2_gradient",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_gradient/h8_ring_sto3g_sa3.json",
        "cpp-final:tools/qd_nevpt2_gradient",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_gradient/h8_sto3g_sa3.json",
        "cpp-final:tools/qd_nevpt2_gradient",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_gradient/qd_nevpt2_frozen_core.json",
        "cpp-final:tools/emit/qd_nevpt2_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_gradient/single_state_h2o_skew_ccpvdz.json",
        "cpp-final:tools/qd_nevpt2_gradient",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_nac/brute_force/h6_631g_sa2.json",
        "cpp-final:tools/emit/qd_nevpt2_nac_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_nac/brute_force/h6_631g_sa2/pc_pt2_density.npy",
        "cpp-final:tools/emit/qd_nevpt2_nac_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_nac/brute_force/h6_631g_sa2/sc_pt2_density.npy",
        "cpp-final:tools/emit/qd_nevpt2_nac_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_nac/brute_force/h8_ring_sto3g_sa3.json",
        "cpp-final:tools/emit/qd_nevpt2_nac_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_nac/brute_force/h8_ring_sto3g_sa3/pc_pt2_density.npy",
        "cpp-final:tools/emit/qd_nevpt2_nac_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_nac/brute_force/h8_ring_sto3g_sa3/sc_pt2_density.npy",
        "cpp-final:tools/emit/qd_nevpt2_nac_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_nac/brute_force/h8_sto3g_sa3.json",
        "cpp-final:tools/emit/qd_nevpt2_nac_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_nac/brute_force/h8_sto3g_sa3/pc_pt2_density.npy",
        "cpp-final:tools/emit/qd_nevpt2_nac_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_nac/brute_force/h8_sto3g_sa3/sc_pt2_density.npy",
        "cpp-final:tools/emit/qd_nevpt2_nac_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_nac/coupling/h2co_skew_ccpvdz_sa3.json",
        "cpp-final:tools/qd_nevpt2_gradient",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_nac/coupling/h2co_skew_ccpvdz_sa3_weighted.json",
        "cpp-final:tools/qd_nevpt2_gradient",
    ),
    (
        "mrpt/gpu/tests/data/qd_nevpt2_nac/coupling/h8_ring_sto3g_sa3.json",
        "cpp-final:tools/qd_nevpt2_gradient",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/ch4_split_631g.json",
        "cpp-final:tools/nevpt2_hessian/degenerate_pair_ladder.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/ch4_td_631g.json",
        "cpp-final:tools/nevpt2_hessian/degenerate_pair_ladder.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/h2co_neardeg_sto3g.json",
        "cpp-final:tools/nevpt2_hessian/nevpt2_hessian.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/h2co_skew_ccpvdz_sa3.json",
        "cpp-final:tools/nevpt2_hessian/qd_nevpt2_hessian.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/h2co_skew_ccpvdz_sa3_w424.json",
        "cpp-final:tools/nevpt2_hessian/qd_nevpt2_hessian.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/h2co_skew_ccpvdz_sa3_weighted.json",
        "cpp-final:tools/nevpt2_hessian/qd_nevpt2_hessian.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/h2co_skew_sto3g.json",
        "cpp-final:tools/nevpt2_hessian/nevpt2_hessian.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/h2nb_sto3g_sa2.json",
        "cpp-final:tools/nevpt2_hessian/qd_nevpt2_hessian.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/h2nb_sto3g_sa2_hessian.json",
        "cpp-final:tools/nevpt2_hessian/qd_nevpt2_hessian.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/h4_631g_sa2.json",
        "cpp-final:tools/nevpt2_hessian/qd_nevpt2_hessian.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/hcn_sto3g.json",
        "cpp-final:tools/nevpt2_hessian/nevpt2_hessian.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/hexatriene_sto3g.json",
        "cpp-final:tools/nevpt2_hessian/degenerate_pair_ladder.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/nh3_c3v_631g.json",
        "cpp-final:tools/nevpt2_hessian/degenerate_pair_ladder.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/nh3_c3v_631g_sa2_degenerate.json",
        "cpp-final:tools/nevpt2_hessian/qd_nevpt2_hessian.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/nh3_cs_sto3g.json",
        "cpp-final:tools/nevpt2_hessian/nevpt2_hessian.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/nh3_near_631g.json",
        "cpp-final:tools/nevpt2_hessian/degenerate_pair_ladder.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/nh3_split_631g.json",
        "cpp-final:tools/nevpt2_hessian/degenerate_pair_ladder.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/qd_nh3_c3v_631g_sa2.json",
        "cpp-final:tools/nevpt2_hessian/degenerate_pair_ladder.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian/qd_nh3_near_631g_sa2.json",
        "cpp-final:tools/nevpt2_hessian/degenerate_pair_ladder.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian_dw/h2co_skew_ccpvdz_sa3_dw.json",
        "tools/emit/dw_qd_nevpt2_hessian_reference.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian_open_shell/h2o_skew_cation_sto3g.json",
        "tools/emit/open_shell_nevpt2_hessian_reference.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian_uniform/h2co_skew_ccpvdz_sa3.json",
        "tools/emit/dw_qd_nevpt2_hessian_reference.py",
    ),
    (
        "mcscf/gpu/tests/data/nevpt2_hessian_uniform/h2o_skew_cation_sto3g_sa3.json",
        "tools/emit/open_shell_nevpt2_hessian_reference.py",
    ),
    (
        "mrpt/gpu/tests/data/caspt2_gradient_dw/h2co_skew_ccpvdz_sa3.json",
        "tools/emit/caspt2_gradient_reference_dw.py",
    ),
    (
        "mrpt/gpu/tests/data/caspt2_gradient_dw/h2co_skew_ccpvdz_sa3_dw.json",
        "tools/emit/caspt2_gradient_reference_dw.py",
    ),
    (
        "mrpt/gpu/tests/data/caspt2_gradient_dw/h2o_skew_cation_sto3g.json",
        "tools/emit/caspt2_gradient_reference_dw.py",
    ),
    (
        "mrpt/gpu/tests/data/caspt2_gradient_dw/h2o_skew_cation_sto3g_sa3.json",
        "tools/emit/caspt2_gradient_reference_dw.py",
    ),
];

/// What is wrong with `carried` under `root`: a listed file that is not
/// there, a generator neither cited at [`TAG`] nor a file in the tree, or
/// not named by the data README
/// of the file's crate (`<crate>/tests/data/README.md`), and a `.json`
/// beside a listed file that the list does not hold.
fn carried_problems(root: &Path, carried: &[(&str, &str)]) -> Vec<String> {
    let mut out = Vec::new();
    let mut dirs = BTreeSet::new();
    for &(path, generator) in carried {
        let file = root.join(path);
        dirs.extend(file.parent().map(Path::to_owned));
        if !file.is_file() {
            out.push(format!("{path}: listed as carried, but not there"));
            continue;
        }
        if !generator.starts_with(TAG) && !root.join(generator).is_file() {
            out.push(format!(
                "{path}: its generator `{generator}` is not cited at {TAG} nor a file in the tree"
            ));
        }
        let data = path
            .find("/tests/data/")
            .map(|at| &path[..at + "/tests/data/".len()]);
        let readme =
            data.and_then(|d| std::fs::read_to_string(root.join(d).join("README.md")).ok());
        if !readme.is_some_and(|r| r.contains(&format!("`{generator}"))) {
            out.push(format!(
                "{path}: its crate's tests/data/README.md does not name `{generator}`"
            ));
        }
    }
    for dir in dirs {
        let mut found = BTreeSet::new();
        fb_doc_check::files_under(&dir, &["json"], &mut found);
        for file in found {
            let name = file.strip_prefix(root).unwrap().display().to_string();
            if !carried.iter().any(|&(path, _)| path == name) {
                out.push(format!(
                    "{name}: beside the carried references, but not listed with its generator"
                ));
            }
        }
    }
    out
}

#[test]
fn every_carried_reference_names_its_generator() {
    let problems = carried_problems(&workspace_root(), CARRIED);
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// The fixture: the list passes, and a missing file, a generator not at
/// the tag and a file left off the list each fail, named.
#[test]
fn a_carried_reference_without_its_generator_fails() {
    let root = workspace_root();
    assert_eq!(carried_problems(&root, CARRIED), [] as [String; 0]);
    let mut missing = CARRIED.to_vec();
    missing[0].0 = "mrpt/gpu/tests/data/nevpt2_gradient/absent.json";
    let problems = carried_problems(&root, &missing);
    assert!(
        problems
            .iter()
            .any(|p| p.contains("absent.json: listed as carried"))
    );
    assert!(
        problems
            .iter()
            .any(|p| p.contains("nevpt2_gradient.json: beside"))
    );
    let mut untagged = CARRIED.to_vec();
    untagged[1].1 = "tools/qd_nevpt2_gradient";
    assert!(carried_problems(&root, &untagged)[0].contains("not cited at cpp-final:"));
    let unnamed = [(CARRIED[0].0, "cpp-final:tools/emit/no_such_reference.py")];
    assert!(carried_problems(&root, &unnamed)[0].contains("does not name"));
    let unlisted: Vec<_> = CARRIED
        .iter()
        .copied()
        .filter(|&(p, _)| !p.ends_with("_weighted.json"))
        .collect();
    let problems = carried_problems(&root, &unlisted);
    assert!(
        problems
            .iter()
            .any(|p| p.contains("h2co_ccpvdz_sa2_weighted.json: beside"))
    );
}

/// The divisors of a finite difference as the tree writes them, rustfmt's
/// spacing: the central one over twice the step and the fourth-order one
/// over twelve times it, each followed by the step's name, whatever it is.
const STENCILS: [&str; 2] = ["/ (2.0 * ", "/ (12.0 * "];

/// The divisions shaped like a difference that are taken each run, by file
/// and function, each with its reason: by decision, a difference too cheap
/// to commit, and the divisions of that shape that are no difference.
const EXEMPT: &[(&str, &str, &str)] = &[
    (
        "mcscf/gpu/tests/device/zeta_terms_xx_r_device.rs",
        "the_blocks_at_the_derivative_integrals_are_the_five_point_difference_of_xx",
        "a difference at one point at seeded inputs: ζ's xx blocks at four Löwdin-carried \
         geometries along one seeded direction on the stretched water, seconds (#5382)",
    ),
    (
        "mcscf/gpu/tests/device/zeta_terms_k0_device.rs",
        "lll_is_the_third_difference_of_t_along_its_lines",
        "a difference at one point at seeded inputs: T by the active space at twelve points \
         along each of seven lines of seeded columns on the stretched water, seconds (#5383)",
    ),
    (
        "mcscf/gpu/tests/device/zeta_terms_xyz_device.rs",
        "lxyz_is_the_five_point_difference_of_lxy_on_the_lowdin_path",
        "a difference at one point at seeded inputs: ζ's lxy at four Löwdin-carried geometries \
         along each of three seeded directions on the stretched water, seconds (#5380)",
    ),
    (
        "mrpt/gpu/tests/device/nevpt2_cubic_skeleton_second_device.rs",
        "against_the_builds_and_the_difference",
        "the skeleton at N's adjoint turned by e^{±hκ^C}, a linear functional of the adjoint, \
         two builds a coordinate on the skew water; a parameter difference at one point, \
         nothing displaced (#5215)",
    ),
    (
        "mrpt/gpu/tests/device/nevpt2_qd_uniform_tangent_device.rs",
        "the_uniform_qd_body_is_the_difference_of_the_uniform_adjoint",
        "the uniform E[W]'s adjoint at four points of each of two seeded lines of (h, B, c) on the \
         STO-3G cation SA-3, and h's off-diagonal at four points of seven lines, seconds; a \
         parameter difference at one point, nothing displaced (#4883)",
    ),
    (
        "mrpt/gpu/tests/device/nevpt2_qd_pc_uniform_hessian_product_device.rs",
        "symmetric_and_the_difference_of_its_gradient",
        "the directions' construction, no reference: h's off-diagonal at four points of nine \
         lines of (h, B, c, w) on the STO-3G cation SA-3, seconds; a parameter difference at \
         one point, nothing displaced (#5368)",
    ),
    (
        "mrpt/gpu/tests/device/nevpt2_uniform_adjoint_device.rs",
        "at_one_root_make_and_make_transition_move_alike_along_h",
        "every intermediate of one root at h ± step along h1e and h2e, each affine in them, \
         milliseconds; a parameter difference at one point, nothing displaced (#5128)",
    ),
    (
        "mrpt/gpu/tests/device/nevpt2_uniform_hvp_device.rs",
        "symmetric_and_the_second_difference",
        "the uniform couplings at ten points of two seeded lines on a three-root CAS(4,4), at \
         floor 0 and at a raised floor, seconds; a parameter difference at one point, nothing \
         displaced (#4877, #5136, #5147)",
    ),
    (
        "mrpt/gpu/tests/device/nevpt2_qd_uniform_adjoint_device.rs",
        "uniform_e_w_bars_are_the_five_point_difference_and_its_eigenvalues_turn_with_the_roots",
        "the uniform E[W] at eight points of (h, B, c) on three three-root goldens, \
         seconds; a parameter difference at one point, nothing displaced (#4876, #5150, #5159)",
    ),
    (
        "mrpt/gpu/tests/device/nevpt2_uniform_adjoint_device.rs",
        "every_classs_uniform_bars_are_the_five_point_difference_of_its_couplings",
        "the uniform couplings at eight points of an active rotation and raw inputs on a \
         three-root CAS(4,4), seconds; a parameter difference at one point, nothing \
         displaced (#4872)",
    ),
    (
        "cc/gpu/tests/hessian_g1_tangent_device.rs",
        "central",
        "the density phase's Λ1 at t ± h t^x and t ± 2h t^x on seeded blocks, runs in \
         milliseconds; a parameter difference at one point, nothing displaced (#5085)",
    ),
    (
        "cc/gpu/tests/hessian_store_device.rs",
        "ccsd_store_densities_are_the_central_differences_of_the_densities",
        "the gradient's densities at t ± h t^x, t ± 2h t^x and B ± h X on seeded blocks, six \
         runs in milliseconds; a parameter difference at one point, nothing displaced (#5092)",
    ),
    (
        "cc/gpu/tests/hessian_lambda_device.rs",
        "the_whole_gs_tangent_is_the_second_difference_of_l_omega",
        "the left sigma, the Λ phase and the density phase's Λ1, at t1 ± h t1^x and t1 ± 2h \
         t1^x on seeded blocks, four evaluations in milliseconds; a parameter difference at \
         one point, nothing displaced (#4994)",
    ),
    (
        "cc/gpu/tests/hessian_density_device.rs",
        "the_tangent_is_richardsons_central_difference_of_the_densities",
        "the density phase at t ± h t^x and t ± 2h t^x on seeded blocks, four runs in \
         milliseconds; a parameter difference at one point, nothing displaced (#4905)",
    ),
    (
        "cc/gpu/tests/hessian_density_device.rs",
        "the_blocks_family_is_the_central_difference_in_b",
        "the density phase at B ± h X on seeded blocks, two runs in milliseconds; a \
         parameter difference at one point, nothing displaced (#4905)",
    ),
    (
        "basis/src/molecule/tests.rs",
        "the_repulsion_hessian_is_its_gradients_central_difference",
        "V_nn's Hessian, a closed form over three atoms in microseconds (#2506)",
    ),
    (
        "cc/gpu/tests/eom_sigma_device.rs",
        "the_sigma_is_the_residual_turns_central_difference",
        "the CCSD iteration's residual turn at t ± hR on the water fixture, two turns in \
         milliseconds; the tree against itself at one point, nothing displaced (#3489)",
    ),
    (
        "mcscf/gpu/src/dynamic_weights.rs",
        "jacobian_matches_the_central_difference",
        "the sech² weights' closed form at a few energies in microseconds; no step's \
         quantity is differenced (#3086)",
    ),
    (
        "mcscf/gpu/src/dynamic_weights.rs",
        "hessian_matches_the_central_difference_of_the_jacobian",
        "W″ against the difference of W′, the same closed form at a few energies in \
         microseconds; no step's quantity is differenced (#3102)",
    ),
    (
        "mcscf/gpu/tests/host/dynamic_weights_third.rs",
        "the_third_derivative_matches_the_difference_of_the_hessian",
        "W‴ against the difference of W″, the sech² closed form at a few energies on a \
         three-step ladder in microseconds; no step's quantity is differenced (#4730)",
    ),
    (
        "mcscf/gpu/tests/host/dynamic_weights_third.rs",
        "the_jets_match_the_differences_of_the_weights_along_a_path",
        "the weights' jets against their mixed differences along a polynomial path in the \
         energies, the sech² closed form in microseconds; no step's quantity is differenced \
         (#4730)",
    ),
    (
        "mrpt/gpu/tests/host/nevpt2_cubic_koo.rs",
        "richardson",
        "eq. koo3's six-orbital invariant model of the page, its third and second \
         differences along seeded lines in microseconds; no step's quantity is differenced \
         (#5214)",
    ),
    (
        "mrpt/gpu/tests/host/nevpt2_cubic_koo.rs",
        "first_of",
        "the same model's gradients, CP directions and mixed tangents, the rows' inputs, \
         in microseconds; no step's quantity is differenced (#5214)",
    ),
    (
        "mrpt/gpu/tests/host/nevpt2_cubic_eigenvalue.rs",
        "richardson",
        "eq. qd3's seeded 4 × 4 matrix cubic in three coordinates, a host Jacobi eigensolve \
         at four steps a direction in microseconds; no step's quantity is differenced (#5216)",
    ),
    (
        "mrpt/gpu/src/nevpt2/pc_second/tests.rs",
        "second",
        "syevd of a seeded d = 12 metric at S(±h), S(±2h) along a seeded line, ten solves \
         in milliseconds; a parameter difference at one point, nothing displaced (#5356)",
    ),
    (
        "mrpt/gpu/tests/host/nevpt2_cubic_dynamic.rs",
        "richardson",
        "eq. dw3's three-root weighted quartic model of the page, a Newton solve of its four \
         parameters at eight steps a direction in milliseconds; no step's quantity is \
         differenced (#5217)",
    ),
    (
        "mrpt/gpu/src/nevpt2/pc_second/tests.rs",
        "first",
        "syevd and the first order's d × d gemms of a seeded d = 12 metric at S(±h), S(±2h) \
         along a seeded line in milliseconds; a parameter difference at one point, nothing \
         displaced (#5357)",
    ),
    (
        "mrpt/gpu/tests/host/nevpt2_eigenvector_response.rs",
        "five_point",
        "term (ii)'s model H(q) = H0 + Σ q_i A_i, a 3 × 3 host Jacobi eigensolve at four \
         steps in microseconds; no step's quantity is differenced (#3366)",
    ),
    (
        "mcscf/gpu/tests/device/nac_device.rs",
        "formaldehyde_sa2_combination_rhs_is_its_tangent",
        "the combination's right-hand side and basis motion at (T, D^X) ± h (δT, δD^X), \
         two calls at the plan's point; both are linear, so the stencil is exact; a \
         parameter difference at one point, nothing displaced (#5028)",
    ),
    (
        "mcscf/gpu/tests/device/state_overlap_device.rs",
        "the_overlaps_difference_is_pyscfs_coupling_along_three_coordinates",
        "the overlaps of committed solutions at R0 and R0 ± h along three coordinates, six \
         calls in milliseconds; the displaced CASSCFs are the generator's, none is solved here, \
         and the overlaps are what the case tests (#6760)",
    ),
    (
        "mcscf/gpu/tests/device/followed_device.rs",
        "the_term_is_the_followed_overlaps_difference",
        "the followed overlap at R ± h v and R ± 2h v of seeded orbitals and vectors on \
         water, four calls a direction in milliseconds; no CASSCF is solved, and the \
         overlap is what the case tests (#6761)",
    ),
    (
        "mrpt/gpu/tests/device/nevpt2_dyall_offroot_derivatives_device.rs",
        "every_class_tangent_is_the_difference_and_its_adjoint_the_transpose",
        "make_transition's off-root chains at x ± s v on seeded active arrays over four \
         orbitals, milliseconds; each block is of degree two along a line, so the stencil is \
         exact; a parameter difference at one point, nothing displaced (#4869)",
    ),
    (
        "mrpt/gpu/tests/device/nevpt2_qd_tangent_uniform_device.rs",
        "the_uniform_tangent_is_the_central_difference",
        "the uniform QD builders at x ± s v on a seeded CAS(4,4) point, four calls in \
         seconds; every output is of degree two along either part of the direction, so the \
         stencil is exact; a parameter difference at one point, nothing displaced (#4873)",
    ),
    (
        "mrpt/gpu/tests/device/nevpt2_reversed_f3_device.rs",
        "the_tangent_is_the_central_difference_and_the_adjoint_its_transpose",
        "reversed_f3 at x ± h v on seeded n_act = 3 tensors, two calls in milliseconds; the \
         map is quadratic, so the stencil is exact; a parameter difference at one point, \
         nothing displaced (#4868)",
    ),
    (
        "mrpt/gpu/tests/device/nevpt2_uniform_pair_fold_device.rs",
        "the_uniform_pair_folds_tangent_is_the_five_point_stencil",
        "uniform_pair_fold at x ± h v, x ± 2h v on seeded n_act = 4 inputs, four calls in \
         milliseconds; the fold is cubic along the line, so the five-point stencil is exact; a \
         parameter difference at one point, nothing displaced (#5295)",
    ),
    (
        "mcscf/gpu/tests/device/rotation_device.rs",
        "central",
        "a parameter difference at one geometry, C exp(±ε K), seconds on the water fixture; \
         no geometry is displaced (#3106)",
    ),
    (
        "mcscf/gpu/tests/device/rotation_device.rs",
        "five_point",
        "the explicit pieces' parameter difference at one geometry, C exp(±h K) and \
         exp(±2 h K), seconds on the water fixture; no geometry is displaced (#3266)",
    ),
    (
        "orbital_opt/gpu/src/gdm.rs",
        "the_gradient_is_the_energys_derivative_along_a_rotation",
        "a 12-orbital model energy at four rotations, milliseconds; no step's \
         quantity is differenced (#2643)",
    ),
    (
        "core/host/src/dense.rs",
        "jacobi",
        "a Jacobi rotation's angle, cot 2θ = (a_qq − a_pp) / (2 a_pq), no difference",
    ),
    (
        "scf/gpu/tests/orthogonalizer_device.rs",
        "jacobi",
        "a Jacobi rotation's angle, cot 2θ = (a_qq − a_pp) / (2 a_pq), no difference",
    ),
    (
        "stamps/src/atomic_scf/eigen.rs",
        "jacobi_eigen",
        "a Jacobi rotation's angle, cot 2θ = (a_qq − a_pp) / (2 a_pq), no difference",
    ),
    (
        "stamps/src/atomic_scf/svd.rs",
        "jacobi_svd",
        "a one-sided Jacobi rotation's angle, ζ = (β − α) / (2γ), no difference",
    ),
    (
        "steps/tests/device/steps_device.rs",
        "jacobi",
        "a Jacobi rotation's angle, cot 2θ = (a_qq − a_pp) / (2 a_pq), no difference",
    ),
    (
        "steps/tests/device/hessian_device.rs",
        "eigenvalues",
        "a Jacobi rotation's angle, cot 2θ = (a_qq − a_pp) / (2 a_pq), no difference",
    ),
    (
        "mrpt/gpu/tests/device/nevpt2_cubic_frame_multipliers_device.rs",
        "over_a_state_average_the_frame_is_the_difference_of_e_sa",
        "a difference at one point at seeded inputs: E_SA at seeded roots along two orbital \
         lines, eight evaluations in one plan at the unequal QD point, seconds (#6905)",
    ),
];

/// Each division of `code` ([`code_only`]) shaped like a difference, by
/// byte and its text: a parenthesised dividend, then a [`STENCILS`] divisor
/// whose step is one identifier, closed and not the receiver of a method,
/// so `(f(h) - f(-h)) / (2.0 * h)` is one and `x / (2.0 * p)` and
/// `/ (2.0 * p).powi(l)` are not.
fn stencils(code: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    for stencil in STENCILS {
        for (at, _) in code.match_indices(stencil) {
            let rest = &code[at + stencil.len()..];
            let step = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(rest.len());
            let named = rest
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
            let closed = rest[step..].starts_with(')') && !rest[step + 1..].starts_with('.');
            let dividend = code[..at].trim_end().ends_with(')');
            if named && closed && dividend {
                out.push((at, &code[at..=(at + stencil.len() + step)]));
            }
        }
    }
    out.sort_unstable();
    out
}

/// Each difference in `code` ([`code_only`] of the file `name`) outside a
/// generator case's body and an exempt function, by line.
fn differences_outside(name: &str, code: &str) -> Vec<String> {
    let fns = fn_items(code);
    let mut out = Vec::new();
    for (at, shape) in stencils(code) {
        let allowed = fns
            .iter()
            .filter(|f| f.body.is_some_and(|(open, close)| open < at && at < close))
            .any(|f| {
                f.name == "writes_the_difference_references"
                    || EXEMPT
                        .iter()
                        .any(|&(file, exempt, _)| file == name && exempt == f.name)
            });
        if !allowed {
            out.push(format!(
                "{name}:{}: `{shape}` takes a difference outside a generator case",
                line_of(code, at)
            ));
        }
    }
    out
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn no_test_takes_a_difference_outside_its_generator() {
    let mut failures = Vec::new();
    let mut seen = 0;
    for (name, text) in fb_doc_check::workspace_sources() {
        let code = code_only(&text);
        seen += stencils(&code).len();
        failures.extend(differences_outside(&name, &code));
    }
    assert!(seen > 0, "the scan finds the generators' differences");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The fixture: a difference in a generator or an exempt function passes,
/// and one in a check fails, named.
#[test]
fn a_difference_outside_its_generator_fails() {
    let generator = "fn writes_the_difference_references() { let d = (a - b) / (2.0 * H); }\n";
    assert_eq!(differences_outside("t.rs", generator), [] as [String; 0]);
    let exempt = "fn the_repulsion_hessian_is_its_gradients_central_difference() \
                  { let d = (8.0 * a - b) / (12.0 * H); }\n";
    assert_eq!(
        differences_outside("basis/src/molecule/tests.rs", exempt),
        [] as [String; 0]
    );
    assert_eq!(differences_outside("t.rs", exempt).len(), 1);
    let check = "fn check() { let d = (a - b) / (2.0 * STEP); }\n";
    assert!(differences_outside("t.rs", check)[0].contains("t.rs:1: `/ (2.0 * STEP)`"));
    // A step named anything: GDM's `t`, caught outside its exemption.
    let gdm = "fn the_gradient_is_the_energys_derivative_along_a_rotation() \
               { let d = |t: f64| (at(t).0 - at(-t).0) / (2.0 * t); }\n";
    assert_eq!(
        differences_outside("orbital_opt/gpu/src/gdm.rs", gdm),
        [] as [String; 0]
    );
    assert!(differences_outside("t.rs", gdm)[0].contains("t.rs:1: `/ (2.0 * t)`"));
    let near_far = "fn check() { let d = (8.0 * a - b)\n    / (12.0 * step_size); }\n";
    assert!(differences_outside("t.rs", near_far)[0].contains("t.rs:2: `/ (12.0 * step_size)`"));
    // No difference: a dividend not parenthesised, a power of the divisor,
    // a divisor that is no one name.
    let others = "fn f() { let a = x / (2.0 * p); let b = (u * v) / (2.0 * p).powi(l); \
                  let c = (u - v) / (2.0 * (r - s)); }\n";
    assert_eq!(differences_outside("t.rs", others), [] as [String; 0]);
}

/// The one file that runs a vendor's tool, and names no card with it: the
/// leak cases read this process's own device memory there, its row of
/// NVML's compute processes, which the runtime has no call for.
const PROCESS_READING: &str = "steps/tests/leak_device.rs";

/// Each place in `text` that runs a vendor's tool to name a card, as
/// `name:line`: a string literal naming `nvidia-smi` or `rocm-smi`. A
/// reference's `card` is the runtime's name of the card the run used
/// (`fb_core_gpu::device::name`), never the first vendor tool to answer,
/// which on a host with both vendors' cards names the other one. The
/// leak cases' file ([`PROCESS_READING`]) is exempt.
fn vendor_tools(name: &str, text: &str) -> Vec<String> {
    let needles = ["nvidia", "rocm"].map(|vendor| format!("\"{vendor}-smi\""));
    text.lines()
        .enumerate()
        .filter(|_| name != PROCESS_READING)
        .filter(|(_, l)| needles.iter().any(|n| l.contains(n.as_str())))
        .map(|(i, _)| format!("{name}:{}", i + 1))
        .collect()
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn a_reference_names_the_card_the_runtime_ran_on() {
    let failures: Vec<String> = fb_doc_check::workspace_sources()
        .iter()
        .flat_map(|(name, text)| vendor_tools(name, text))
        .collect();
    assert!(
        failures.is_empty(),
        "a card named by a vendor's tool, not `fb_core_gpu::device::name`:\n{}",
        failures.join("\n")
    );
}

/// The fixture: a vendor's tool run is found, the runtime's name is not.
#[test]
fn a_card_named_by_a_vendor_tool_fails() {
    let tool = format!("let out = Command::new(\"{}-smi\").output();\n", "rocm");
    assert_eq!(vendor_tools("t.rs", &format!("\n{tool}")), ["t.rs:2"]);
    let runtime = "\"card\": fb_core_gpu::device::name(0).unwrap(),\n";
    assert_eq!(vendor_tools("t.rs", runtime), [] as [String; 0]);
    assert_eq!(vendor_tools(PROCESS_READING, &tool), [] as [String; 0]);
}

/// The second analytic paths that are committed references: the functions
/// that compute each, and the files that may call them, its definition, its
/// generator and its guard's case.
const SECOND_PATHS: &[(&[&str], &[&str])] = &[(
    &["assembly", "assembly_parts"],
    &[
        "mrpt/gpu/tests/common/nevpt2_cubic/assembly/mod.rs",
        "mrpt/gpu/tests/common/nevpt2_cubic/assembly/stored.rs",
        "mrpt/gpu/tests/nevpt2_cubic_assembly/nevpt2_cubic_assembly_device.rs",
    ],
)];

/// Each call in `text` of a [`SECOND_PATHS`] function outside its files,
/// as `name:line: function`.
fn second_paths_run(name: &str, text: &str) -> Vec<String> {
    let code = code_only(text);
    let banned: Vec<&str> = (SECOND_PATHS.iter())
        .filter(|(_, files)| !files.contains(&name))
        .flat_map(|(functions, _)| functions.iter().copied())
        .collect();
    (words(&code).into_iter())
        .filter(|(at, w)| banned.contains(w) && code[at + w.len()..].starts_with('('))
        .map(|(at, w)| format!("{name}:{}: {w}", line_of(&code, at)))
        .collect()
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn a_committed_second_path_runs_only_where_it_is_guarded() {
    let sources = fb_doc_check::workspace_sources();
    for file in SECOND_PATHS.iter().flat_map(|(_, files)| *files) {
        assert!(
            sources.iter().any(|(n, _)| n == file),
            "{file} is not there"
        );
    }
    let failures: Vec<String> = (sources.iter())
        .filter(|(name, _)| name.starts_with("mrpt/"))
        .flat_map(|(name, text)| second_paths_run(name, text))
        .collect();
    assert!(
        failures.is_empty(),
        "a committed second path computed again, not read:\n{}",
        failures.join("\n")
    );
    let call = "// assembly(p)\nlet want = assembly(p);\n";
    assert_eq!(second_paths_run("t.rs", call), ["t.rs:2: assembly"]);
    assert_eq!(
        second_paths_run(SECOND_PATHS[0].1[2], call),
        [] as [String; 0]
    );
}
