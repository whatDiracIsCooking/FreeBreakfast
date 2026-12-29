//! Two rules of the register (`docs/rules.md`) that a scan of the
//! workspace's sources holds (`docs/style.md`, "A source file's length";
//! `docs/step.md`, "The step's side and the method crate's"):
//!
//! - **A source file stays short**, as a ratchet: a `.rs` of a workspace
//!   member is at most [`CAP`] lines, its `#[cfg(test)]` modules
//!   (`test_modules`) not counted; a file of tests (`is_test_path`) at
//!   most [`TEST_CAP`], the whole file; one under `steps/src/steps/` at
//!   most [`STEP_CAP`], its test modules not counted. A generated
//!   `bindings.rs` has no cap. A file over its cap today is in
//!   [`CEILINGS`] with its length then as its ceiling, and the list may
//!   only shrink.
//! - **One step per file**: a file under `steps/src/steps/` holds at most
//!   one `impl Step<MainBus> for` outside its test modules, so a test's
//!   probe step beside the step it tests is no second one.
//!
//! A ceiling is a maximum: a listed file longer than its ceiling fails,
//! and so does an unlisted file over its cap. A listed file at or under
//! its cap, or gone, fails too, so its entry is dropped in the PR that
//! shortens or moves it; one shorter than its ceiling and still over its
//! cap passes, and its ceiling may be lowered by anyone and need not be.
//! A line is a line of the file's text, blank and comment lines counted.
//! Tier 3: it reads files and nothing else.

#![forbid(unsafe_code)]

use fb_doc_check::{code_only, is_test_path, line_of, test_modules, workspace_sources};

/// The directory of the steps' sources, from the repository root.
const STEPS: &str = "steps/src/steps";

/// The most lines a source file holds, its test modules not counted.
const CAP: usize = 1000;

/// The most lines a file of tests holds, all counted.
const TEST_CAP: usize = 1500;

/// The most lines a step's file holds, its test modules not counted.
const STEP_CAP: usize = 400;

/// The files over their cap today, one a line in path order: the path
/// from the repository root, a space, and the file's length then as its
/// ceiling. It may only shrink.
const CEILINGS: &str = "\
cc/gpu/src/ccsd/density.rs 2274
cc/gpu/src/ccsd/dress.rs 1129
cc/gpu/src/ccsd/ladder.rs 1098
cc/gpu/src/ccsd/lambda.rs 1092
cc/gpu/src/ccsd/residual.rs 1118
ci/gpu/src/launch/rdm.rs 1312
ci/gpu/src/rdm/rdm3.rs 1985
ci/gpu/src/strings.rs 1103
ci/gpu/tests/rdm3_device.rs 2331
core/gpu/src/budget/tests.rs 1715
core/gpu/src/device/gpu/blas.rs 1023
core/gpu/src/device/stream.rs 1004
doc_check/tests/source_rules.rs 1772
integrals/gpu/src/conventional/build_tests.rs 1568
integrals/gpu/src/conventional/manager.rs 1027
integrals/gpu/src/df_eri/gradient.rs 3955
integrals/gpu/src/df_eri/hessian.rs 2928
integrals/gpu/src/df_eri/jk_derivative.rs 3223
integrals/gpu/src/df_eri/manager.rs 1483
integrals/gpu/src/df_eri/transform_derivative.rs 1299
integrals/gpu/tests/device/df_gradient_device.rs 2633
integrals/gpu/tests/device/df_hessian_device.rs 2292
integrals/host/src/boys/boys_series.rs 1183
integrals/host/src/hessian_store.rs 1065
mcscf/gpu/src/adjoint_xyz.rs 1276
mcscf/gpu/src/cubic/explicit.rs 1543
mcscf/gpu/src/cubic/exyz.rs 1169
mcscf/gpu/src/derivative.rs 2123
mcscf/gpu/src/df_cubic/k2.rs 1604
mcscf/gpu/src/df_cubic/k3.rs 1241
mcscf/gpu/src/df_hessian/body.rs 1068
mcscf/gpu/src/df_hessian/cp.rs 1217
mcscf/gpu/src/exy.rs 1324
mcscf/gpu/src/gradient.rs 3443
mcscf/gpu/src/hessian.rs 1213
mcscf/gpu/src/hessian_explicit.rs 2007
mcscf/gpu/src/nac.rs 1118
mcscf/gpu/src/relaxed_hessian.rs 2335
mcscf/gpu/src/sa_terms.rs 1804
mcscf/gpu/src/solve.rs 1666
mcscf/gpu/src/testing/water.rs 1630
mcscf/gpu/src/third_derivative.rs 1897
mcscf/gpu/src/zvector.rs 1732
mcscf/gpu/tests/device/casscf_dw_plan.rs 3633
mcscf/gpu/tests/device/df_cubic_k3_sa_harness_device.rs 1553
mcscf/gpu/tests/device/gradient_device.rs 2001
mcscf/gpu/tests/device/nac_device.rs 2144
mp2/gpu/src/hessian.rs 1170
mrpt/gpu/src/caspt2/classes.rs 2057
mrpt/gpu/src/integrals.rs 2217
mrpt/gpu/src/intermediates.rs 1859
mrpt/gpu/src/nevpt2/adjoint.rs 3745
mrpt/gpu/src/nevpt2/cubic/qd_body/casscf.rs 1160
mrpt/gpu/src/nevpt2/cubic_product.rs 2766
mrpt/gpu/src/nevpt2/hessian.rs 1827
mrpt/gpu/src/nevpt2/hessian_product.rs 7073
mrpt/gpu/src/nevpt2/hessian_tangents.rs 1299
mrpt/gpu/src/nevpt2/lagrangian.rs 3898
mrpt/gpu/src/nevpt2/nac.rs 1656
mrpt/gpu/src/nevpt2/pc.rs 2990
mrpt/gpu/src/nevpt2/pc_adjoint.rs 5537
mrpt/gpu/src/nevpt2/pc_hvp.rs 3338
mrpt/gpu/src/nevpt2/pc_lift.rs 1213
mrpt/gpu/src/nevpt2/pc_second.rs 2155
mrpt/gpu/src/nevpt2/qd.rs 1048
mrpt/gpu/src/nevpt2/qd_adjoint.rs 3527
mrpt/gpu/src/nevpt2/qd_hvp.rs 3288
mrpt/gpu/src/nevpt2/qd_second.rs 1254
mrpt/gpu/src/nevpt2/sc.rs 1420
mrpt/gpu/src/nevpt2/sc_adjoint.rs 3373
mrpt/gpu/src/nevpt2/sc_hvp.rs 1961
mrpt/gpu/src/nevpt2/sc_second.rs 1185
mrpt/gpu/src/nevpt2/state.rs 1387
mrpt/gpu/src/nevpt2/tangent.rs 2360
mrpt/gpu/src/nevpt2/zc.rs 1066
mrpt/gpu/tests/device/casscf_hessian_roots_device.rs 1878
mrpt/gpu/tests/device/nevpt2_adjoint_device.rs 2152
mrpt/gpu/tests/device/nevpt2_cubic_total_device.rs 1561
mrpt/gpu/tests/device/nevpt2_hessian_product_device.rs 1888
mrpt/gpu/tests/device/nevpt2_qd_adjoint_device.rs 1604
mrpt/gpu/tests/device/nevpt2_qd_device.rs 2068
mrpt/gpu/tests/device/nevpt2_qd_functional_device.rs 2088
mrpt/gpu/tests/device/nevpt2_qd_hessian_product_device.rs 1729
mrpt/gpu/tests/device/nevpt2_qd_lagrangian_device.rs 1550
mrpt/gpu/tests/device/nevpt2_reference/gradient.rs 2890
mrpt/gpu/tests/device/nevpt2_tangent_device.rs 1582
mrpt/gpu/tests/device/nevpt2_zc_device.rs 1702
orbital_opt/gpu/src/gdm.rs 1388
recipes/gpu/src/davidson.rs 1323
recipes/gpu/src/pcg.rs 1449
scf/gpu/src/driver.rs 1283
scf/gpu/tests/cphf_device.rs 2616
steps/src/bus.rs 1425
steps/src/steps/casscf/gradient/response.rs 401
steps/src/steps/casscf/rasscf.rs 402
steps/src/steps/gradient/df.rs 401
steps/src/steps/hessian/df.rs 401
steps/src/steps/hessian/mod.rs 401
steps/src/steps/hessian_response.rs 1059
steps/src/steps/mp2/gradient/response.rs 470
steps/src/steps/mp2/hessian/amplitudes.rs 487
steps/src/steps/mp2/hessian/response.rs 413
steps/src/steps/nevpt2.rs 401
steps/src/steps/nevpt2/hessian/files.rs 402
steps/src/steps/nevpt2/hessian/response.rs 401
steps/src/steps/nevpt2/response.rs 405
steps/src/steps/scf/mod.rs 686
steps/src/steps/scf/stability.rs 461
steps/tests/device/examples.rs 4519
steps/tests/device/nevpt2_hessian_device.rs 2715
steps/tests/host/steps_host.rs 2321
";

/// The entries of [`CEILINGS`], each a path and its ceiling.
fn ceilings() -> Vec<(&'static str, usize)> {
    let entry = |line: &'static str| {
        let (path, ceiling) = line.split_once(' ').expect("a path, a space, a ceiling");
        (path, ceiling.parse().expect("a ceiling in lines"))
    };
    CEILINGS.lines().map(entry).collect()
}

/// Whether `path` is a step's file, one under [`STEPS`].
fn is_step(path: &str) -> bool {
    path.strip_prefix(STEPS).is_some_and(|r| r.starts_with('/'))
}

/// The cap of the file at `path`, or `None` for generated bindings.
fn cap(path: &str) -> Option<usize> {
    match path {
        p if p.rsplit('/').next() == Some("bindings.rs") => None,
        p if is_step(p) => Some(STEP_CAP),
        p if is_test_path(p) => Some(TEST_CAP),
        _ => Some(CAP),
    }
}

/// The lines of the file at `path` that count against its cap: all of
/// `text` in a file of tests, else those outside its test modules.
fn length(path: &str, text: &str) -> usize {
    let lines = text.lines().count();
    if is_test_path(path) {
        return lines;
    }
    let code = code_only(text);
    let tests: usize = test_modules(&code)
        .iter()
        .map(|&(s, e)| line_of(&code, e.saturating_sub(1)) - line_of(&code, s) + 1)
        .sum();
    lines.saturating_sub(tests)
}

/// Each departure of `files` (a path from the root and its text) from
/// its cap or `ceilings`.
fn failures(files: &[(String, String)], ceilings: &[(&str, usize)]) -> Vec<String> {
    let mut out = Vec::new();
    for (path, text) in files {
        let Some(cap) = cap(path) else { continue };
        let n = length(path, text);
        match ceilings.iter().find(|(p, _)| p == path) {
            None if n > cap => out.push(format!(
                "{path} is {n} lines, over the cap of {cap}: split it, one job a file"
            )),
            Some(&(_, ceiling)) if n > ceiling => out.push(format!(
                "{path} is {n} lines, over its ceiling of {ceiling} in CEILINGS, which only shrinks"
            )),
            Some(_) if n <= cap => out.push(format!(
                "{path} is {n} lines, within the cap of {cap}: drop its entry from CEILINGS"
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

/// The members' sources that are a step's file (`steps`) or are not, each
/// a path from the root and its text.
fn sources(steps: bool) -> Vec<(String, String)> {
    let mut files = workspace_sources();
    files.retain(|(p, _)| is_step(p) == steps);
    assert!(!files.is_empty(), "no source to scan");
    files
}

/// Each departure of [`sources`] from its cap or its entry of
/// [`CEILINGS`], one a line.
fn departures(steps: bool) -> String {
    let mut ceilings = ceilings();
    ceilings.retain(|(p, _)| is_step(p) == steps);
    failures(&sources(steps), &ceilings).join("\n")
}

#[test]
fn a_source_file_is_within_its_cap_or_its_ceiling() {
    let departures = departures(false);
    assert!(departures.is_empty(), "{departures}");
}

#[test]
fn a_step_file_is_within_the_cap_or_its_ceiling() {
    let departures = departures(true);
    assert!(departures.is_empty(), "{departures}");
}

#[test]
fn the_ceilings_are_in_path_order_one_entry_a_file() {
    assert!(ceilings().windows(2).all(|w| w[0].0 < w[1].0));
}

/// The `impl Step<MainBus> for` items of `text` outside its test modules.
fn steps_in(text: &str) -> usize {
    let code = code_only(text);
    let tests = test_modules(&code);
    code.match_indices("impl Step<MainBus> for ")
        .filter(|&(at, _)| !tests.iter().any(|&(s, e)| (s..e).contains(&at)))
        .count()
}

#[test]
fn a_step_file_holds_one_step() {
    let two: Vec<String> = sources(true)
        .iter()
        .filter(|(_, text)| steps_in(text) > 1)
        .map(|(path, text)| format!("{path} holds {} steps: one a file", steps_in(text)))
        .collect();
    assert!(two.is_empty(), "{}", two.join("\n"));
    // A planted file: two steps fail, a probe in its test module does not.
    let step = "impl Step<MainBus> for A {}\n";
    let probe = format!("#[cfg(test)]\nmod tests {{\n    {step}}}\n");
    assert_eq!(steps_in(&format!("{step}{probe}")), 1);
    assert_eq!(steps_in(&format!("{step}{step}{probe}")), 2);
}

/// No departure.
const NONE: [String; 0] = [];

/// A planted file at `path` of `lines` lines and a test module of 13
/// more.
fn planted(path: &str, lines: usize) -> Vec<(String, String)> {
    let text = format!(
        "{}#[cfg(test)]\nmod tests {{\n{}}}\n",
        "// x\n".repeat(lines),
        "    // t\n".repeat(10)
    );
    vec![(path.to_owned(), text)]
}

#[test]
fn a_file_one_line_over_its_ceiling_fails() {
    // A step's file and a source file leave the test module out; a file
    // under `tests` counts its 13 lines.
    let cases = [
        ("steps/src/steps/x.rs", STEP_CAP, 0),
        ("a/gpu/src/x.rs", CAP, 0),
        ("a/gpu/tests/device/x.rs", TEST_CAP, 13),
    ];
    for (path, cap, counted) in cases {
        let at = |n: usize| planted(path, n - counted);
        assert_eq!(length(path, &at(cap)[0].1), cap);
        assert_eq!(failures(&at(cap), &[]), NONE);
        let over = failures(&at(cap + 1), &[]);
        assert!(over[0].contains("over the cap"), "{over:?}");
        let listed = [(path, cap + 100)];
        assert_eq!(failures(&at(cap + 100), &listed), NONE);
        assert_eq!(failures(&at(cap + 50), &listed), NONE);
        let grown = failures(&at(cap + 101), &listed);
        assert!(grown[0].contains("over its ceiling"), "{grown:?}");
        let shrunk = failures(&at(cap), &listed);
        assert!(shrunk[0].contains("drop its entry"), "{shrunk:?}");
        let gone = failures(&[], &listed);
        assert!(gone[0].contains("is gone"), "{gone:?}");
    }
    // Generated bindings have no cap, and a test module's own file has
    // the tests' one.
    assert_eq!(
        failures(&planted("a/kernels/src/bindings.rs", 9 * CAP), &[]),
        NONE
    );
    assert_eq!(cap("a/gpu/src/x/tests.rs"), Some(TEST_CAP));
    assert_eq!(cap("a/gpu/src/x_tests.rs"), Some(TEST_CAP));
    assert_eq!(cap("a/gpu/src/contests.rs"), Some(CAP));
}
