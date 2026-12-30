//! A page has a word budget (`docs/documentation.md`, "What a comment and a
//! page hold"): each `.md` under `docs/` but `docs/measured/` has a line in
//! [`BUDGETS`], its count of words, edited by hand. A page fails when it is
//! over its budget, when it is far enough under it that the budget can come
//! down (at least [`STEP`] words and more than 5% under), when it has no line,
//! and a line fails when its page is gone.
//!
//! A word is a run of non-whitespace in the raw file, so `wc -w` gives the
//! same count under a UTF-8 locale (`LC_ALL=C.UTF-8 wc -w`; the C locale
//! drops a lone dash or arrow). Tier 3: it reads files and nothing else.

#![expect(
    clippy::unwrap_used,
    clippy::let_underscore_must_use,
    reason = "a test binary"
)]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::Path;

use fb_doc_check::{files_under, workspace_root};

/// The budgets' file, from `docs/`.
const BUDGETS: &str = "word_budget.toml";

/// The exempt directory, from `docs/`: append-only records.
const EXEMPT: &str = "measured/";

/// The rounding of a budget: a page's count rounded up to a multiple of it.
const STEP: u64 = 100;

/// The words of `text`, as `wc -w` counts them.
fn words(text: &str) -> u64 {
    text.split_whitespace().count() as u64
}

/// Each departure of the pages under `docs` from its budgets' file.
fn failures(docs: &Path) -> Vec<String> {
    let table: toml::Table = std::fs::read_to_string(docs.join(BUDGETS))
        .unwrap_or_else(|e| panic!("docs/{BUDGETS} cannot be read: {e}"))
        .parse()
        .unwrap_or_else(|e| panic!("docs/{BUDGETS} does not parse: {e}"));
    let mut budgets = std::collections::BTreeMap::new();
    let mut out = Vec::new();
    for (page, value) in &table {
        match value.as_integer().and_then(|n| u64::try_from(n).ok()) {
            Some(n) => {
                budgets.insert(page.clone(), n);
            }
            None => out.push(format!("docs/{BUDGETS}: {page}'s budget is no count")),
        }
    }
    let mut files = BTreeSet::new();
    files_under(docs, &["md"], &mut files);
    let mut seen = BTreeSet::new();
    for path in &files {
        let rel = path
            .strip_prefix(docs)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if rel.starts_with(EXEMPT) {
            continue;
        }
        let n = words(&String::from_utf8_lossy(&std::fs::read(path).unwrap()));
        match budgets.get(&rel) {
            None => out.push(format!(
                "docs/{rel} is {n} words and has no line in docs/{BUDGETS}: give it a budget"
            )),
            Some(&b) if n > b => out.push(format!(
                "docs/{rel} is {n} words, over its budget of {b}: cut it, or raise its line in docs/{BUDGETS}"
            )),
            Some(&b) if b - n >= STEP && (b - n) * 20 > b => out.push(format!(
                "docs/{rel} is {n} words, more than 5% under its budget of {b}: lower the budget"
            )),
            Some(_) => {}
        }
        seen.insert(rel);
    }
    for page in budgets.keys().filter(|p| !seen.contains(*p)) {
        out.push(format!(
            "docs/{BUDGETS} has a line for docs/{page}, which is gone or exempt: drop it"
        ));
    }
    out
}

#[test]
fn every_page_is_within_its_word_budget() {
    let failures = failures(&workspace_root().join("docs"));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A fresh, empty directory under the system's temporary one.
fn temp_docs(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("fb-word-budget-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(EXEMPT)).unwrap();
    dir
}

#[test]
fn a_planted_page_over_under_or_unlisted_fails() {
    let dir = temp_docs("planted");
    let page = |n: usize| "word ".repeat(n);
    let write = |p: &str, t: &str| std::fs::write(dir.join(p), t).unwrap();
    write(
        BUDGETS,
        "\"over.md\" = 100\n\"under.md\" = 2000\n\"near.md\" = 2000\n\"small.md\" = 100\n\"gone.md\" = 100\n",
    );
    write("over.md", &page(101));
    write("under.md", &page(1899));
    write("near.md", &page(1901));
    write("small.md", &page(1));
    write("unlisted.md", &page(5));
    write(&format!("{EXEMPT}record.md"), &page(10_000));
    let got = failures(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    let fails = |page: &str, says: &str| {
        got.iter()
            .any(|f| f.contains(&format!("docs/{page} ")) && f.contains(says))
    };
    assert!(fails("over.md", "over its budget of 100"), "{got:?}");
    assert!(fails("under.md", "lower the budget"), "{got:?}");
    assert!(fails("unlisted.md", "give it a budget"), "{got:?}");
    assert!(
        got.iter()
            .any(|f| f.contains("docs/gone.md, which is gone")),
        "{got:?}"
    );
    assert_eq!(
        got.len(),
        4,
        "near.md, small.md and the record pass: {got:?}"
    );
}
