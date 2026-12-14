//! A downstream step's device case loads its upstream from a committed run
//! directory, or says why it runs the chain (`docs/testing.md`, "The
//! steps' tests").
//!
//! In `fb-steps`' test sources that hold a device case (an `#[ignore]`
//! whose reason starts `tier 4` or `tier 5`) and in their shared
//! `tests/common/`, every `fn` whose body plans a step downstream of the
//! SCF, the one step whose files the run directories under
//! `steps/tests/data/runs` hold, either builds its config through
//! `common::loaded` (a call of `loaded` in the body) or carries a
//! `// FULL CHAIN: <reason>` comment, in its body or among the comment and
//! attribute lines directly above it, the reason not empty. A spelling
//! outside every `fn` (a config's text in a `const`) is held the same way
//! by the comment lines directly above its line. The marker is the shape of
//! `// SAFETY:` and `// RELEASE:`. `common::loaded` itself, which takes the
//! tables its caller names, is the one body passed by name.
//!
//! A body plans a downstream step when it spells one of [`MARKERS`]: a
//! config's text with a table that requests one, `[scf.localization]`,
//! `[gradient]`, `[hessian]`, `[mp2]` or `[cubic]`, each closed by its
//! line's end, or `[casci]` or `[casscf]`; one of those tables set in
//! code (`set_table("gradient", …)`) or built (`GradientTable::default()`,
//! `…Table {`); or a downstream step added to a `Dag`
//! (`.add(GradientStep)`, a property step's instantiation
//! `.add(OneElectronGradient::<`). It is a text scan, and sees only those
//! spellings: a config built by a helper of another file, a table parsed
//! from a string that names none, or a table in a raw string, is not seen;
//! and a body that calls `loaded` on one path and
//! runs the chain on another passes, so its `FULL CHAIN` comment is the
//! reader's, not this check's.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use fb_doc_check::{code_only, files_under, fn_items, line_of, without_comments, workspace_root};

/// The marker comment, followed by the reason.
const FULL_CHAIN: &str = "// FULL CHAIN:";

/// What spells a step downstream of the SCF.
const MARKERS: [&str; 47] = [
    "[scf.localization]\\n",
    "[gradient]\\n",
    "[hessian]\\n",
    "[mp2]\\n",
    "set_table(\"scf.localization\"",
    "set_table(\"gradient\"",
    "set_table(\"hessian\"",
    "set_table(\"mp2\"",
    "GradientTable::",
    "HessianTable::",
    "Mp2Table::",
    ".add(LocalizationStep)",
    ".add(Densities::<",
    ".add(OneElectronGradient::<",
    ".add(DfGradientStep)",
    ".add(GradientStep)",
    ".add(OneElectronHessianStep)",
    ".add(DfHessianStep)",
    ".add(HessianResponseStep)",
    ".add(HessianStep)",
    ".add(Mp2PairsStep)",
    ".add(Mp2Step)",
    ".add(Mp2DensityStep)",
    ".add(Mp2LagrangianStep)",
    ".add(Mp2ResponseStep)",
    ".add(Mp2DfGradientStep)",
    ".add(Mp2GradientStep)",
    ".add(MoStoreStep)",
    ".add(MultipolesStep)",
    ".add(Mp2MultipolesStep)",
    ".add(Mp2DfHessianStep)",
    ".add(Mp2HessianAmplitudesStep)",
    ".add(Mp2HessianResponseStep)",
    ".add(Mp2HessianStep)",
    "[cubic]\\n",
    "set_table(\"cubic\"",
    "CubicTable::",
    ".add(OneElectronCubicStep)",
    ".add(DfCubicStep)",
    ".add(CubicResponseStep)",
    ".add(CubicStep)",
    "[casci]\\n",
    "[casscf]\\n",
    "set_table(\"casci\"",
    "set_table(\"casscf\"",
    ".add(CasciStep)",
    ".add(CasscfStep)",
];

/// The downstream property steps [`MARKERS`] names, each a generic
/// struct over the method `fb-steps` declares, added as
/// `.add(Densities::<Scf>(PhantomData))` (`docs/derivatives.md`, "The
/// property steps").
const PROPERTY_STEPS: [&str; 2] = ["Densities", "OneElectronGradient"];

/// The downstream steps [`MARKERS`] names, each a type `fb-steps` declares.
const STEPS: [&str; 27] = [
    "LocalizationStep",
    "DfGradientStep",
    "GradientStep",
    "OneElectronHessianStep",
    "DfHessianStep",
    "HessianResponseStep",
    "HessianStep",
    "Mp2PairsStep",
    "Mp2Step",
    "Mp2DensityStep",
    "Mp2LagrangianStep",
    "Mp2ResponseStep",
    "Mp2DfGradientStep",
    "Mp2GradientStep",
    "MoStoreStep",
    "MultipolesStep",
    "Mp2MultipolesStep",
    "Mp2DfHessianStep",
    "Mp2HessianAmplitudesStep",
    "Mp2HessianResponseStep",
    "Mp2HessianStep",
    "OneElectronCubicStep",
    "DfCubicStep",
    "CubicResponseStep",
    "CubicStep",
    "CasciStep",
    "CasscfStep",
];

/// Whether `lines` (an item's, or a line's leading block) hold the marker
/// with a reason.
fn marked<'a>(lines: impl IntoIterator<Item = &'a str>) -> bool {
    lines.into_iter().any(|l| {
        l.trim_start()
            .strip_prefix(FULL_CHAIN)
            .is_some_and(|reason| !reason.trim().is_empty())
    })
}

/// The comment and attribute lines directly above line `first` (from 0).
fn leading<'a>(lines: &[&'a str], first: usize) -> Vec<&'a str> {
    lines[..first]
        .iter()
        .rev()
        .take_while(|l| {
            let l = l.trim_start();
            l.starts_with("//") || l.starts_with("#[")
        })
        .copied()
        .collect()
}

/// The spellings of a downstream step in `source` with neither a `loaded`
/// call nor a `FULL CHAIN` reason, each as `path:line: …`.
fn unmarked(path: &str, source: &str) -> Vec<String> {
    let lines: Vec<&str> = source.lines().collect();
    let code = code_only(source);
    let text = without_comments(source);
    let fns = fn_items(&code);
    let mut failures = Vec::new();
    let mut seen = BTreeSet::new();
    for marker in MARKERS {
        for (at, _) in text.match_indices(marker) {
            // A whole name: `HessianTable::` is not `Mp2HessianTable::`; a
            // table's line ends in its escaped `\n`, whatever follows.
            let end = at + marker.len();
            if marker.ends_with(|c: char| c.is_ascii_alphanumeric())
                && !marker.ends_with("\\n")
                && text[end..].starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
            {
                continue;
            }
            let holder = fns
                .iter()
                .filter(|f| f.body.is_some_and(|(open, close)| open < at && at < close))
                .max_by_key(|f| f.at);
            let line = line_of(source, at);
            // The helper itself takes the tables its caller names.
            if holder.is_some_and(|f| f.name == "loaded") && path.contains("/common/") {
                continue;
            }
            let ok = match holder {
                Some(f) => {
                    let (open, close) = f.body.unwrap();
                    let first = line_of(source, f.at) - 1;
                    let last = line_of(source, close);
                    let calls = code[open..close].match_indices("loaded").any(|(i, _)| {
                        let after = code[open + i + 6..].trim_start();
                        let before = code[..open + i].chars().next_back();
                        !before.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
                            && (after.starts_with('(') || after.starts_with("::<"))
                    });
                    calls
                        || marked(lines[first..last].iter().copied())
                        || marked(leading(&lines, first))
                }
                None => marked(leading(&lines, line - 1)),
            };
            if !ok && seen.insert(line) {
                let within = holder.map_or_else(String::new, |f| format!(" in fn {}", f.name));
                failures.push(format!(
                    "{path}:{line}: `{marker}`{within} plans a step downstream of the SCF with \
                     neither common::loaded nor a `{FULL_CHAIN} <reason>` comment"
                ));
            }
        }
    }
    failures.sort_by_key(|f| {
        f.split(':')
            .nth(1)
            .and_then(|l| l.parse::<usize>().ok())
            .unwrap_or(0)
    });
    failures
}

/// `fb-steps`' test sources the rule reads: each that holds a device case,
/// and `tests/common/`.
fn sources() -> Vec<(String, String)> {
    let root = workspace_root();
    let mut files = BTreeSet::new();
    files_under(&root.join("steps/tests"), &["rs"], &mut files);
    files
        .into_iter()
        .map(|p| {
            let rel = p.strip_prefix(&root).unwrap().display().to_string();
            (rel, std::fs::read_to_string(&p).unwrap())
        })
        .filter(|(rel, text)| {
            rel.starts_with("steps/tests/common/")
                || text.contains("#[ignore = \"tier 4")
                || text.contains("#[ignore = \"tier 5")
        })
        .collect()
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn a_downstream_steps_device_case_loads_or_says_why_it_runs_the_chain() {
    let sources = sources();
    let mut failures = Vec::new();
    let mut spelled = 0;
    for (path, text) in &sources {
        failures.extend(unmarked(path, text));
        let plain = without_comments(text);
        spelled += MARKERS
            .iter()
            .map(|m| plain.matches(m).count())
            .sum::<usize>();
    }
    assert!(
        sources.len() > 10 && spelled > 10,
        "the scan reads the device cases: {} files, {spelled} spellings",
        sources.len()
    );
    assert!(
        failures.is_empty(),
        "build the config with common::loaded, or say why the case runs the chain \
         (docs/testing.md, \"The steps' tests\"):\n{}",
        failures.join("\n")
    );
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn every_downstream_step_named_is_one_of_fb_steps() {
    let mut files = BTreeSet::new();
    files_under(&workspace_root().join("steps/src"), &["rs"], &mut files);
    let source: String = files
        .iter()
        .map(|p| std::fs::read_to_string(p).unwrap())
        .collect();
    for step in STEPS {
        assert!(
            source.contains(&format!("pub struct {step};")),
            "{step} is no step of fb-steps"
        );
        assert!(
            MARKERS.contains(&format!(".add({step})").as_str()),
            "{step} is a marker"
        );
    }
    for step in PROPERTY_STEPS {
        assert!(
            source.contains(&format!("pub struct {step}<M>(")),
            "{step} is no property step of fb-steps"
        );
        assert!(
            MARKERS.contains(&format!(".add({step}::<").as_str()),
            "{step} is a marker"
        );
    }
}

/// Every run directory's config under `steps/tests/data/runs`, `<case>.toml`,
/// has its directory and its guard, a `holds("<case>")` of
/// `steps/tests/device/runs_device.rs`, and every guard its config.
#[test]
fn every_run_directory_has_its_guard() {
    let root = workspace_root();
    let runs = root.join("steps/tests/data/runs");
    let guards = std::fs::read_to_string(root.join("steps/tests/device/runs_device.rs")).unwrap();
    let guarded: BTreeSet<String> = guards
        .match_indices("holds(\"")
        .map(|(i, m)| {
            let from = i + m.len();
            guards[from..from + guards[from..].find('"').unwrap()].to_owned()
        })
        .collect();
    let mut configs = BTreeSet::new();
    files_under(&runs, &["toml"], &mut configs);
    let cases: BTreeSet<String> = configs
        .iter()
        .filter(|p| p.parent() == Some(runs.as_path()))
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    assert!(!cases.is_empty(), "the run directories' configs are read");
    for case in &cases {
        assert!(
            runs.join(case).join("scf.json").is_file(),
            "{case}.toml's run directory is committed"
        );
    }
    assert_eq!(
        cases, guarded,
        "each run directory has a guard and each guard a directory"
    );
}

/// A source of one `fn` whose body is `body`, with `above` over it.
fn fixture(above: &str, body: &str) -> String {
    format!("{above}\n#[test]\n#[ignore = \"tier 4: needs a GPU\"]\nfn case() {{\n{body}\n}}\n")
}

#[test]
fn a_planted_case_running_the_chain_unmarked_fails() {
    let chain = "    let mut config = common::reference_config(&case, \"x_\");\n    \
                 config.set_table(\"hessian\", \"\").unwrap();";
    let f = unmarked("a.rs", &fixture("/// A case.", chain));
    assert_eq!(f.len(), 1, "{f:#?}");
    assert!(
        f[0].starts_with("a.rs:6:") && f[0].contains("in fn case"),
        "{f:#?}"
    );

    // A marker with no reason is none.
    let empty = fixture("// FULL CHAIN:", chain);
    assert_eq!(unmarked("a.rs", &empty).len(), 1);

    // A custom plan, and a config's text outside any fn.
    let dag = fixture(
        "",
        "    let mut dag = Dag::new();\n    dag.add(ScfStep).add(HessianResponseStep);",
    );
    assert_eq!(unmarked("a.rs", &dag).len(), 1);
    let text = "const WATER: &str = \"[scf]\\n[gradient]\\n\";\n";
    assert_eq!(unmarked("a.rs", text).len(), 1);
}

#[test]
fn a_loaded_or_marked_case_passes() {
    let cases = [
        fixture(
            "",
            "    let config = common::loaded(\"h2o_skew_ccpvdz\", \"[hessian]\\n\");",
        ),
        fixture(
            "/// A case.\n// FULL CHAIN: displaced geometries.",
            "    config.set_table(\"gradient\", \"\").unwrap();",
        ),
        fixture(
            "",
            "    // FULL CHAIN: the round trip.\n    config.set_table(\"gradient\", \"\").unwrap();",
        ),
        "// FULL CHAIN: the round trip.\nconst WATER: &str = \"[scf]\\n[hessian]\\n\";\n"
            .to_owned(),
        // Neither a downstream step nor a request, and one in a comment.
        fixture(
            "// config.set_table(\"hessian\", \"\").unwrap();",
            "    let s = run.plan.output(GradientStep);\n    config.set_table(\"scf\", \"\").unwrap();",
        ),
    ];
    for c in &cases {
        assert_eq!(unmarked("a.rs", c), Vec::<String>::new(), "{c}");
    }
}
