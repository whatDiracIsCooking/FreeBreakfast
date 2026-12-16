//! A downstream step's device case loads its upstream from a committed run
//! directory, or says why it runs the chain (`docs/testing.md`, "The
//! steps' tests").
//!
//! In `fb-steps`' test sources that hold a device case (an `#[ignore]`
//! whose reason starts `tier 4` or `tier 5`) and in their shared
//! `tests/common/`, every `fn` whose body plans a step downstream of the
//! SCF either builds its config through `common::loaded` (a call of
//! `loaded` in the body) or carries a `// FULL CHAIN: <reason>` comment,
//! in its body or among the comment and attribute lines directly above it,
//! the reason not empty. A spelling outside every `fn` (a config's text in
//! a `const`) is held the same way by the comment lines directly above its
//! line. The marker is the shape of `// SAFETY:` and `// RELEASE:`.
//! `common::loaded` itself, which takes the tables its caller names, is
//! the one body passed by name.
//!
//! **Step by step.** The run directories under `steps/tests/data/runs`
//! hold the SCF's files, and some a downstream step's too, each spelled
//! as a table of the fixture's config past the SCF's (`[ccsd]`,
//! `[casscf]`). For each such step [`HELD`] names its type, and the check
//! holds: the directory
//! of every fixture that spells it has its files
//! (`every_run_directory_has_its_guard`), and `common::loaded` sets its
//! `load` (`loaded_loads_every_step_a_run_directory_holds`), so a case
//! built through `loaded` that plans a reader of it loads it; `loaded`
//! itself refuses, at run time, a reader asked at a shape the directory
//! does not hold.
//!
//! A body plans a downstream step when it spells one of [`MARKERS`]: a
//! config's text with a table that requests one, `[scf.localization]`,
//! `[gradient]`, `[hessian]`, `[mp2]`, `[cubic]`, `[ccsd]` or `[eom]`,
//! each closed by its line's end, or `[casci]` or `[casscf]`; one of those
//! tables set in code (`set_table("gradient", …)`) or built
//! (`GradientTable::default()`, `…Table {`); or a downstream step added to
//! a `Dag` (`.add(HessianResponseStep)`, a property step's instantiation
//! `.add(OneElectronGradient::<`). It is a text scan, and sees only those
//! spellings: a config built by a helper of another file, a table parsed
//! from a string that names none, or a table in a raw string, is not seen;
//! and a body that calls `loaded` on one path and
//! runs the chain on another passes, so its `FULL CHAIN` comment is the
//! reader's, not this check's.
//!
//! **No missing directory as a reason.** A `FULL CHAIN` reason that says a
//! geometry, fixture or case has no run directory ([`MISSING`]) fails
//! (`no_full_chain_reason_says_a_run_directory_is_missing`, held by the
//! planted reason of `a_planted_missing_directory_reason_is_refused`):
//! the case gets a directory and loads, or names its real reason.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use fb_doc_check::{code_only, files_under, fn_items, line_of, without_comments, workspace_root};

/// The marker comment, followed by the reason.
const FULL_CHAIN: &str = "// FULL CHAIN:";

/// What spells a step downstream of the SCF.
const MARKERS: [&str; 46] = [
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
    ".add(DfGradient::<",
    ".add(Gradient::<",
    ".add(OneElectronHessian::<",
    ".add(DfHessian::<",
    ".add(HessianResponseStep)",
    ".add(Hessian::<",
    ".add(Mp2PairsStep)",
    ".add(Mp2Step)",
    ".add(Mp2DensityStep)",
    ".add(Mp2LagrangianStep)",
    ".add(Mp2ResponseStep)",
    ".add(MoStoreStep)",
    ".add(Multipoles::<",
    ".add(Mp2HessianAmplitudesStep)",
    ".add(Mp2HessianResponseStep)",
    "[cubic]\\n",
    "set_table(\"cubic\"",
    "CubicTable::",
    ".add(OneElectronCubicStep)",
    ".add(DfCubicStep)",
    ".add(CubicResponseStep)",
    ".add(Cubic::<",
    "[casci]\\n",
    "[casscf]\\n",
    "set_table(\"casci\"",
    "set_table(\"casscf\"",
    ".add(CasciStep)",
    ".add(CasscfStep)",
    "[ccsd]\\n",
    "[eom]\\n",
    "set_table(\"ccsd\"",
    "set_table(\"eom\"",
];

/// What a `FULL CHAIN` reason may not say, lowercased: that the case's
/// geometry, fixture or case has no run directory. That is a missing
/// directory, not a reason: the case gets one under
/// `steps/tests/data/runs/` and loads through `common::loaded`, or says
/// what it really is (a warm start, a round trip, a scan, a finite
/// difference, the upstream step as the subject, or a cost a guard would
/// not repay).
const MISSING: [&str; 4] = [
    "no committed run directory",
    "has no run directory",
    "have no run directory",
    "hold the scf alone",
];

/// The downstream property steps [`MARKERS`] names, each a generic
/// struct over the method `fb-steps` declares, added as
/// `.add(Densities::<Scf>(PhantomData))` (`docs/derivatives.md`, "The
/// property steps").
const PROPERTY_STEPS: [&str; 9] = [
    "Densities",
    "OneElectronGradient",
    "DfGradient",
    "Gradient",
    "Multipoles",
    "OneElectronHessian",
    "DfHessian",
    "Hessian",
    "Cubic",
];

/// The downstream steps [`MARKERS`] names, each a type `fb-steps` declares.
const STEPS: [&str; 15] = [
    "LocalizationStep",
    "HessianResponseStep",
    "Mp2PairsStep",
    "Mp2Step",
    "Mp2DensityStep",
    "Mp2LagrangianStep",
    "Mp2ResponseStep",
    "MoStoreStep",
    "Mp2HessianAmplitudesStep",
    "Mp2HessianResponseStep",
    "OneElectronCubicStep",
    "DfCubicStep",
    "CubicResponseStep",
    "CasciStep",
    "CasscfStep",
];

/// The downstream steps a run directory may hold the files of, each its
/// fixture config's table, the files its directory then holds, and the
/// type `common::loaded` sets the `load` of.
const HELD: [(&str, &[&str], &str); 2] = [
    (
        "ccsd",
        &["ccsd.json", "ccsd_t1.npy", "ccsd_t2.npy"],
        "CcsdStep",
    ),
    (
        "casscf",
        &[
            "casscf.json",
            "casscf_orbitals.npy",
            "casscf_orbital_energies.npy",
            "casscf_ci.npy",
            "casscf_rdm1.npy",
        ],
        "CasscfStep",
    ),
];

/// The tables of a fixture's config, `[<name>]` or `[<name>.…]` at a
/// line's start.
fn tables(config: &str) -> BTreeSet<String> {
    config
        .lines()
        .filter_map(|l| l.trim_start().strip_prefix('['))
        .filter_map(|rest| rest.split([']', '.']).next())
        .map(str::to_owned)
        .collect()
}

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

/// The `FULL CHAIN` reasons of `source` that say a run directory is
/// missing ([`MISSING`]), each as `path:line: …`: a reason is the
/// marker's line and the `//` lines that continue it.
fn missing_directory(path: &str, source: &str) -> Vec<String> {
    let lines: Vec<&str> = source.lines().collect();
    let mut failures = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let Some(first) = line.trim_start().strip_prefix(FULL_CHAIN) else {
            continue;
        };
        let rest = lines[i + 1..]
            .iter()
            .map(|l| l.trim_start())
            .take_while(|l| l.starts_with("//") && !l.starts_with(FULL_CHAIN))
            .map(|l| l.trim_start_matches('/').trim());
        let reason = std::iter::once(first.trim())
            .chain(rest)
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        if let Some(said) = MISSING.iter().find(|m| reason.contains(*m)) {
            failures.push(format!(
                "{path}:{}: the reason says \"{said}\": give the case a run directory \
                 under steps/tests/data/runs/ and load it with common::loaded, or name what \
                 it really is",
                i + 1
            ));
        }
    }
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
fn no_full_chain_reason_says_a_run_directory_is_missing() {
    let failures: Vec<String> = sources()
        .iter()
        .flat_map(|(path, text)| missing_directory(path, text))
        .collect();
    assert!(
        failures.is_empty(),
        "a missing run directory is no FULL CHAIN reason (docs/testing.md, \"The steps' \
         tests\"):\n{}",
        failures.join("\n")
    );
}

/// A planted reason that says its geometry has no run directory, over two
/// lines, is refused; a real reason that names a run directory is not.
#[test]
fn a_planted_missing_directory_reason_is_refused() {
    let planted = "// FULL CHAIN: the case's geometry has no committed run\n\
                   // directory, and the CASSCF it reads is the reference's.\n\
                   fn config() {}\n";
    assert_eq!(missing_directory("planted.rs", planted).len(), 1);
    let real = "// FULL CHAIN: a displaced geometry, which no run directory holds.\n\
                fn config() {}\n";
    assert!(missing_directory("real.rs", real).is_empty());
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
        let config = std::fs::read_to_string(runs.join(format!("{case}.toml"))).unwrap();
        let spelled = tables(&config);
        for (table, files, _) in HELD {
            if spelled.contains(table) {
                for file in files {
                    assert!(
                        runs.join(case).join(file).is_file(),
                        "{case}.toml spells [{table}]: its run directory holds {file}"
                    );
                }
            }
        }
    }
    assert_eq!(
        cases, guarded,
        "each run directory has a guard and each guard a directory"
    );
}

/// Every downstream step a fixture's config spells is one [`HELD`] names,
/// and `common::loaded` sets its `load`: a case built through it that
/// plans a reader of the step loads the step from the directory.
#[test]
fn loaded_loads_every_step_a_run_directory_holds() {
    let root = workspace_root();
    let runs = root.join("steps/tests/data/runs");
    let common = std::fs::read_to_string(root.join("steps/tests/common/mod.rs")).unwrap();
    let mut configs = BTreeSet::new();
    files_under(&runs, &["toml"], &mut configs);
    let upstream = ["molecule", "basis", "eri", "scf", "guess", "resources"];
    let mut held = 0;
    for path in configs
        .iter()
        .filter(|p| p.parent() == Some(runs.as_path()))
    {
        let config = std::fs::read_to_string(path).unwrap();
        for table in tables(&config) {
            if upstream.contains(&table.as_str()) {
                continue;
            }
            let (_, _, step) = HELD
                .iter()
                .find(|(t, _, _)| *t == table)
                .unwrap_or_else(|| {
                    panic!(
                        "{}: [{table}] is a downstream step HELD does not name",
                        path.display()
                    )
                });
            assert!(
                common.contains(&format!("options_mut::<{step}>().load = true")),
                "common::loaded sets {step}'s load"
            );
            held += 1;
        }
    }
    assert!(held > 0, "the fixtures hold a downstream step's files");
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
