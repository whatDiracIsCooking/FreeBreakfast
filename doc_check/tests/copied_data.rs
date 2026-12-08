//! One rule of the register (`docs/rules.md`) that a read of the data
//! READMEs and the files they name holds:
//!
//! - **Copied reference data stays its source's bytes** (`docs/testing.md`,
//!   "Reference data"): a reference that a test of a second crate reads
//!   lives beside that crate too, as a copy, and a regenerated source
//!   would leave the copy's tests on the old data. So each copy is
//!   declared, and compared.
//!
//! A copy is declared by a row of a member's `tests/data/README.md`
//! whose last cell, the one naming what writes the data, begins
//! ``a copy of `<source>` ``, the source a path from the repository root:
//! a file, when the row's first cell names one file, or a directory
//! ending in `/`, whose files of the same names the row's first cell
//! names. Those names are the first cell's backticked entries, each a file
//! name or a pattern of them, `{a,b}` one of its alternatives and `<case>`
//! any run of characters but `/`; a pattern stands for the files of the
//! README's directory it matches, and must match one. Each copy and its
//! source are then the same bytes, or the case fails naming both paths. A
//! last cell that speaks of a copy in any other form fails too, so a
//! reworded row is not silently dropped from the scan.
//!
//! A row that says its data has a copy elsewhere, the source's side, is
//! not read: the copy's own row names the pair. Tier 3: it reads files and
//! nothing else.

#![forbid(unsafe_code)]

use std::path::Path;

use fb_doc_check::{workspace_members, workspace_root};

/// What declares a copy, at the start of a row's last cell.
const DECLARES: &str = "a copy of `";

/// `pattern`'s alternatives: each `{a,b}` group expanded, one at a time,
/// with no nesting.
fn alternatives(pattern: &str) -> Vec<String> {
    let Some(open) = pattern.find('{') else {
        return Vec::from([pattern.to_owned()]);
    };
    let Some(close) = pattern[open..].find('}').map(|c| open + c) else {
        return Vec::from([pattern.to_owned()]);
    };
    pattern[open + 1..close]
        .split(',')
        .flat_map(|choice| {
            alternatives(&format!(
                "{}{choice}{}",
                &pattern[..open],
                &pattern[close + 1..]
            ))
        })
        .collect()
}

/// Whether `name` matches one alternative of a pattern, each `<…>` in it
/// standing for one or more characters other than `/`.
fn matches(alternative: &str, name: &str) -> bool {
    let Some(open) = alternative.find('<') else {
        return alternative == name;
    };
    let Some(close) = alternative[open..].find('>').map(|c| open + c) else {
        return alternative == name;
    };
    let (head, tail) = (&alternative[..open], &alternative[close + 1..]);
    let Some(rest) = name.strip_prefix(head) else {
        return false;
    };
    (1..=rest.len()).any(|cut| {
        rest.is_char_boundary(cut) && !rest[..cut].contains('/') && matches(tail, &rest[cut..])
    })
}

/// The backticked entries of a cell.
fn backticked(cell: &str) -> Vec<&str> {
    cell.split('`').skip(1).step_by(2).collect()
}

/// The problems with the copies `readme`, the text of `dir/README.md`,
/// declares, each naming both paths, and the pairs compared. `root` is
/// what a row's source is a path from; `name` is how a problem names the
/// README.
fn problems(root: &Path, dir: &Path, name: &str, readme: &str) -> (Vec<String>, usize) {
    let mut out = Vec::new();
    let mut compared = 0;
    let shown = |p: &Path| p.strip_prefix(root).unwrap_or(p).display().to_string();
    for (n, line) in readme.lines().enumerate() {
        let cells: Vec<&str> = line
            .trim()
            .trim_matches('|')
            .split('|')
            .map(str::trim)
            .collect();
        if !line.trim_start().starts_with('|') || cells.len() < 2 {
            continue;
        }
        let last = cells[cells.len() - 1];
        let Some(rest) = last.strip_prefix(DECLARES) else {
            let lower = last.to_lowercase();
            if ["copy", "copied", "copies"]
                .iter()
                .any(|w| lower.contains(w))
            {
                out.push(format!(
                    "{name}:{}: a row's last cell speaks of a copy but does not begin \
                     \"{DECLARES}<source>`\"",
                    n + 1
                ));
            }
            continue;
        };
        let source = &rest[..rest.find('`').unwrap_or(rest.len())];
        let names = backticked(cells[0]);
        let pairs: Vec<(String, std::path::PathBuf)> = if let Some(from) = source.strip_suffix('/')
        {
            let mut files: Vec<String> = std::fs::read_dir(dir)
                .map(|entries| {
                    entries
                        .filter_map(|e| e.ok()?.file_name().into_string().ok())
                        .collect()
                })
                .unwrap_or_default();
            files.sort();
            let mut pairs = Vec::new();
            for pattern in &names {
                let matched: Vec<&String> = files
                    .iter()
                    .filter(|f| alternatives(pattern).iter().any(|a| matches(a, f)))
                    .collect();
                if matched.is_empty() {
                    out.push(format!(
                        "{name}:{}: `{pattern}` matches no file of {}",
                        n + 1,
                        shown(dir)
                    ));
                }
                pairs.extend(
                    matched
                        .into_iter()
                        .map(|f| (f.clone(), root.join(from).join(f))),
                );
            }
            pairs
        } else if let [one] = names[..] {
            Vec::from([(one.to_owned(), root.join(source))])
        } else {
            out.push(format!(
                "{name}:{}: a copy of the file `{source}` names {} files, not one",
                n + 1,
                names.len()
            ));
            Vec::new()
        };
        for (file, from) in pairs {
            let copy = dir.join(&file);
            match (std::fs::read(&copy), std::fs::read(&from)) {
                (Ok(a), Ok(b)) if a == b => compared += 1,
                (Ok(_), Ok(_)) => out.push(format!(
                    "{} differs from its source {}",
                    shown(&copy),
                    shown(&from)
                )),
                (Err(_), _) => out.push(format!(
                    "{} is declared a copy of {} but cannot be read",
                    shown(&copy),
                    shown(&from)
                )),
                (_, Err(_)) => out.push(format!(
                    "{} is declared a copy of {}, which cannot be read",
                    shown(&copy),
                    shown(&from)
                )),
            }
        }
    }
    (out, compared)
}

#[test]
fn every_declared_copy_is_its_source_byte_for_byte() {
    let root = workspace_root();
    let mut failures = Vec::new();
    let mut compared = 0;
    for member in workspace_members() {
        let dir = member.join("tests/data");
        let Ok(readme) = std::fs::read_to_string(dir.join("README.md")) else {
            continue;
        };
        let name = dir
            .join("README.md")
            .strip_prefix(&root)
            .unwrap()
            .display()
            .to_string();
        let (out, n) = problems(&root, &dir, &name, &readme);
        failures.extend(out);
        compared += n;
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // `recipes/gpu`'s frequencies.json and `mp2/gpu`'s eight
    // mp2_gradient files, so a scan that reads no row does not pass.
    assert!(
        compared >= 9,
        "the scan compares the tree's copies: {compared}"
    );
}

/// The fixture: a file copy and a directory copy that are their sources'
/// bytes pass, and one byte changed in either fails naming both paths;
/// a pattern that matches nothing and a reworded copy row fail.
#[test]
fn a_copy_one_byte_off_its_source_fails() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("copied_data_synthetic");
    let (source, copy) = (root.join("src/tests/data"), root.join("dst/tests/data"));
    std::fs::create_dir_all(&source).unwrap();
    std::fs::create_dir_all(&copy).unwrap();
    for (file, bytes) in [
        ("f.json", "{\"a\": 1}"),
        ("g_x_r.npy", "xy"),
        ("g_y_r.npy", "zw"),
    ] {
        std::fs::write(source.join(file), bytes).unwrap();
        std::fs::write(copy.join(file), bytes).unwrap();
    }
    let readme = "| Data | Read by | Written by |\n|---|---|---|\n\
                  | `f.json` | a test | a copy of `src/tests/data/f.json`, then copied |\n\
                  | `g_<case>_{r,s}.npy` | a test | a copy of `src/tests/data/`'s files |\n";
    let check = |text: &str| problems(&root, &copy, "README.md", text);
    assert_eq!(check(readme), (Vec::new(), 3));

    std::fs::write(copy.join("f.json"), "{\"a\": 2}").unwrap();
    let (out, _) = check(readme);
    assert_eq!(
        out,
        ["dst/tests/data/f.json differs from its source src/tests/data/f.json"]
    );
    std::fs::write(copy.join("f.json"), "{\"a\": 1}").unwrap();

    std::fs::write(source.join("g_y_r.npy"), "zW").unwrap();
    let (out, _) = check(readme);
    assert_eq!(
        out,
        ["dst/tests/data/g_y_r.npy differs from its source src/tests/data/g_y_r.npy"]
    );
    std::fs::write(source.join("g_y_r.npy"), "zw").unwrap();

    let stale = readme.replace("`g_<case>", "`h_<case>");
    assert!(check(&stale).0[0].contains("`h_<case>_{r,s}.npy` matches no file"));
    let reworded = readme.replace(
        "a copy of `src/tests/data/f.json`",
        "copied from `src/tests/data/f.json`",
    );
    assert!(check(&reworded).0[0].contains("speaks of a copy"));
}
