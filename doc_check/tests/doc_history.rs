//! **A comment holds no history** (`docs/documentation.md`, "What a
//! comment and a page hold"): no issue number, no date, no past run's
//! timing, no account of what the code was. Git and the issues hold
//! those, and a ported module's one `cpp-final:<path>` line is the only
//! home of a port citation.
//!
//! What is read ([`KINDS`]): every comment ([`comment_lines`]: fenced code
//! skipped, so a `#[requires]` or a hex colour in an example is no match)
//! of the Rust and kernel sources, of the Python and shell sources, a
//! docstring among them, of the CMake files, the Dockerfiles, the
//! manifests and the CI configs; and in Rust and TOML an `ignore = "…"` or
//! a `reason = "…"` string. Not read: [`NOT_SCANNED`], and a generator
//! whose bytes a committed reference hashes as its input
//! ([`hashed_generators`]), since a comment's edit there would invalidate
//! the reference.
//!
//! Lines of one comment are joined, so a phrase or a sentence broken
//! across two lines is found. [`PATTERNS`] fail, each at its line:
//!
//! - **an issue number**: `#` and three to five digits with no letter, digit
//!   or `_` after them, this repository's or another's (`FelizJueves#` and
//!   a number); an HTML entity's `&#` is none;
//! - **a move**: "moved" or "ported", then " from", unless the sentence
//!   holds a `cpp-final:` citation;
//! - **a date**: a day of this century as ISO writes it;
//! - **what the code was**, each phrase but the last two, a passive and a
//!   comparison:
//!   ```text
//!   used to, no longer, as before, previously; is used to, no longer than
//!   ```
//! - **a measurement told as a story**: a number of `s`, `ms` or `GiB`, or
//!   a factor `×`, in a sentence that also holds "took", "ran", "was" or
//!   "against", but for a bar ("over 60 s") and a default ("2 GiB default").
//!
//! A line a human judged no history, a measured number that is the reason
//! for a constant among them, is listed in [`EXEMPT`] with why, and an
//! entry that matches no line fails, so the list only shrinks. Tier 3: it
//! reads files and nothing else.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::PathBuf;

use fb_doc_check::{
    Comments, closing, comment_lines, files_under, is_ident, line_of, string_literals,
    without_comments, word_at, workspace_root,
};

/// The top-level directories not scanned, beside the hidden ones and the
/// build trees: the prototypes, the vendored sources and the submodules,
/// none of them the workspace's, and the data.
const NOT_SCANNED: [&str; 4] = ["experimental", "vendor", "deps", "data"];

/// The hidden paths scanned all the same: the CI and hook configs and the
/// containers' scripts.
const HIDDEN_SCANNED: [&str; 3] = [
    ".github/workflows",
    ".devcontainer",
    ".pre-commit-config.yaml",
];

/// The files read, as the end of a path, and how each spells a comment.
/// The first that fits is the file's.
const KINDS: &[(&str, Comments)] = &[
    (".rs", Comments::Slashes),
    (".cu", Comments::Slashes),
    (".cuh", Comments::Slashes),
    (".h", Comments::Slashes),
    (".py", Comments::Python),
    (".sh", Comments::Hashes),
    (".cmake", Comments::Hashes),
    ("/CMakeLists.txt", Comments::Hashes),
    ("/Dockerfile.base", Comments::Hashes),
    ("/Dockerfile.cuda", Comments::Hashes),
    ("/Dockerfile.hip", Comments::Hashes),
    ("/Dockerfile.combined", Comments::Hashes),
    ("/Cargo.toml", Comments::Hashes),
    ("/clippy.toml", Comments::Hashes),
    ("/rustfmt.toml", Comments::Hashes),
    ("/pyproject.toml", Comments::Hashes),
    (".yml", Comments::Hashes),
    (".yaml", Comments::Hashes),
];

/// The lines a human judged no history, as `(file, a phrase of the line,
/// why)`.
const EXEMPT: &[(&str, &str, &str)] = &[(
    "integrals/host/src/s_overlap_cubic.rs",
    "derivative moved from the bra's center to the ket's",
    "the mathematics: a derivative's center, not code's origin",
)];

/// A pattern of history: its name, and the offsets of its matches in a
/// sentence.
type Pattern = (&'static str, fn(&str) -> Vec<usize>);

const PATTERNS: [Pattern; 5] = [
    ("issue number", issue_numbers),
    ("move", moves),
    ("date", dates),
    ("what it was", former_states),
    ("measurement", measurements),
];

/// Each `#` and three to five digits, ended by no identifier character,
/// not an HTML entity's `&#`.
fn issue_numbers(text: &str) -> Vec<usize> {
    let b = text.as_bytes();
    let is_issue = |at: usize| {
        let digits = digits(&b[at + 1..]);
        (3..=5).contains(&digits)
            && (at == 0 || b[at - 1] != b'&')
            && !b.get(at + 1 + digits).is_some_and(|&c| is_ident(c))
    };
    let hashes = text.match_indices('#').map(|(at, _)| at);
    hashes.filter(|&at| is_issue(at)).collect()
}

/// How many ASCII digits `b` starts with.
fn digits(b: &[u8]) -> usize {
    b.iter().take_while(|c| c.is_ascii_digit()).count()
}

/// Each place `text` holds one of `phrases` as whole words, case ignored.
fn phrases(text: &str, phrases: &[&str]) -> Vec<usize> {
    let low = text.to_ascii_lowercase();
    let b = low.as_bytes();
    let mut out = Vec::new();
    for p in phrases {
        out.extend(low.match_indices(p).map(|(at, _)| at).filter(|&at| {
            (at == 0 || !is_ident(b[at - 1])) && !b.get(at + p.len()).is_some_and(|&c| is_ident(c))
        }));
    }
    out
}

/// Each place `text` says where code came from.
fn moves(text: &str) -> Vec<usize> {
    if text.contains("cpp-final:") {
        return Vec::new();
    }
    phrases(text, &["moved from", "ported from"])
}

/// Each `20yy-mm-dd`.
fn dates(text: &str) -> Vec<usize> {
    let b = text.as_bytes();
    let is_date = |at: usize| {
        digits(&b[at..]) == 4
            && (at == 0 || !b[at - 1].is_ascii_digit())
            && b.get(at + 4) == Some(&b'-')
            && digits(&b[at + 5..]) == 2
            && b.get(at + 7) == Some(&b'-')
            && digits(&b[at + 8..]) == 2
    };
    let years = text.match_indices("20").map(|(at, _)| at);
    years.filter(|&at| is_date(at)).collect()
}

/// Each place `text` says what was so before.
fn former_states(text: &str) -> Vec<usize> {
    let mut out = phrases(text, &["no longer", "as before", "previously"]);
    out.retain(|&at| {
        !text[at..]
            .to_ascii_lowercase()
            .starts_with("no longer than")
    });
    let passive = ["is", "are", "be", "was", "were", "been", "being"];
    out.extend(phrases(text, &["used to"]).into_iter().filter(|&at| {
        let before = text[..at].split_whitespace().next_back().unwrap_or("");
        !passive.contains(&before.to_ascii_lowercase().as_str())
    }));
    out
}

/// Each number of seconds, milliseconds or GiB and each factor (`2.4×`) of
/// a sentence that tells what a run did. The space of `2 s` is asked for: `2s`
/// is an orbital.
fn measurements(text: &str) -> Vec<usize> {
    if phrases(text, &["took", "ran", "was", "against"]).is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for unit in [" s", " ms", " GiB", "GiB", "×"] {
        out.extend(text.match_indices(unit).filter_map(|(at, _)| {
            let after = &text[at + unit.len()..];
            // `3×3` and `2× (a + b)` are products; `2.4×` alone is a factor.
            let product = unit == "×" && after.trim_start().starts_with(is_operand);
            // "the 2 GiB default" is a setting.
            let setting = after.starts_with(" default");
            // `3 s` in backticks is a product with a variable.
            let whole = !after.starts_with(|c: char| c.is_alphanumeric() || "_`".contains(c));
            let is_number = |c: char| c.is_ascii_digit() || c == '.';
            let number = text[..at].trim_end_matches(is_number).len();
            // `f3 s` ends a name, not a number.
            let named = text[..number].ends_with(|c: char| c.is_alphanumeric() || c == '_');
            // "over 60 s" is a bar, which no run measured.
            let before = text[..number].split_whitespace().next_back().unwrap_or("");
            let bar = ["over", "under", "within", "most", "least"]
                .contains(&before.trim_start_matches(|c: char| !c.is_alphanumeric()));
            (number < at && whole && !product && !named && !bar && !setting).then_some(number)
        }));
    }
    out
}

/// Whether `c` can start what a product's right side is.
fn is_operand(c: char) -> bool {
    c.is_ascii_digit() || c == '`' || c == '('
}

/// A comment's sentence: its text on one line, and the parts of lines it
/// was joined from, each its offset in the text, its line's number and the
/// whole line.
#[derive(Default)]
struct Sentence<'t> {
    text: String,
    parts: Vec<(usize, usize, &'t str)>,
}

/// A comment's sentences. One ends at `.`, `!` or `?` before a
/// space, at a blank line and before a list's item.
fn sentences<'t>(lines: &[(usize, &'t str)]) -> Vec<Sentence<'t>> {
    let mut out: Vec<Sentence> = Vec::new();
    let (mut last, mut ended) = (0, true);
    for &(n, line) in lines {
        let t = line.trim();
        let item = t.starts_with("- ") || t.starts_with("* ");
        ended |= n > last + 1 || t.is_empty() || item;
        last = n;
        let mut rest = t;
        while !rest.is_empty() {
            let stop = rest
                .match_indices(['.', '!', '?'])
                .map(|(at, _)| at + 1)
                .find(|&e| rest[e..].is_empty() || rest[e..].starts_with(' '));
            let (now, next) = rest.split_at(stop.unwrap_or(rest.len()));
            if ended {
                out.push(Sentence::default());
            }
            if let Some(Sentence { text, parts }) = out.last_mut() {
                if !text.is_empty() {
                    text.push(' ');
                }
                parts.push((text.len(), n, line));
                text.push_str(now.trim());
            }
            ended = stop.is_some();
            rest = next.trim_start();
        }
    }
    out
}

/// The `ignore = "…"` and `reason = "…"` strings of a Rust or TOML
/// source, each its lines.
fn reasons(source: &str, syntax: Comments) -> Vec<Vec<(usize, String)>> {
    let code = match syntax {
        Comments::Slashes => without_comments(source),
        _ => source.to_owned(),
    };
    let mut out = Vec::new();
    for key in ["ignore", "reason"] {
        for (at, _) in code.match_indices(key) {
            let after = &code[at + key.len()..];
            let Some(value) = after.trim_start().strip_prefix('=') else {
                continue;
            };
            let value = value.trim_start();
            if word_at(code.as_bytes(), at) != key || !value.starts_with('"') {
                continue;
            }
            let from = code.len() - value.len();
            let text = string_literals(value).swap_remove(0);
            let first = line_of(&code, from);
            let lines = text.lines().enumerate();
            out.push(lines.map(|(k, l)| (first + k, l.to_owned())).collect());
        }
    }
    out
}

/// The offences of one source before [`EXEMPT`], each its line, its
/// pattern's name and the line's text, a line once a pattern.
fn offences(path: &str, source: &str) -> BTreeSet<(usize, &'static str, String)> {
    let slashed = format!("/{path}");
    let Some(&(end, syntax)) = KINDS.iter().find(|(end, _)| slashed.ends_with(end)) else {
        return BTreeSet::new();
    };
    let mut blocks = vec![
        comment_lines(source, syntax)
            .into_iter()
            .map(|(n, l)| (n, l.to_owned()))
            .collect::<Vec<_>>(),
    ];
    if end == ".rs" || end.ends_with(".toml") {
        blocks.extend(reasons(source, syntax));
    }
    let mut out = BTreeSet::new();
    for block in &blocks {
        let lines: Vec<_> = block.iter().map(|(n, l)| (*n, l.as_str())).collect();
        for Sentence { text, parts } in sentences(&lines) {
            for (name, pattern) in PATTERNS {
                for at in pattern(&text) {
                    let line = parts.iter().rev().find(|(start, ..)| *start <= at);
                    if let Some(&(_, n, line)) = line {
                        out.insert((n, name, line.trim().to_owned()));
                    }
                }
            }
        }
    }
    out
}

/// The Python generators whose bytes a committed reference hashes as its
/// inputs: every `.py` a `tests/data/` JSON's `inputs.files` lists beside
/// its `inputs.hash`. `tests/pytest/test_ruff_config.py` derives the same
/// set.
fn hashed_generators() -> BTreeSet<String> {
    let root = workspace_root();
    let mut references = BTreeSet::new();
    files_under(&root, &["json"], &mut references);
    let mut out = BTreeSet::new();
    for f in references {
        if !f.display().to_string().contains("/tests/data/") {
            continue;
        }
        let text = std::fs::read_to_string(&f).unwrap();
        let Some((_, inputs)) = text.split_once("\"inputs\": {") else {
            continue;
        };
        let inputs = &inputs[..closing(inputs, 0).unwrap_or(inputs.len())];
        let Some((_, files)) = inputs.split_once("\"files\": [") else {
            continue;
        };
        if inputs.contains("\"hash\"") {
            let files = string_literals(files.split(']').next().unwrap_or(""));
            out.extend(files.into_iter().filter(|f| f.ends_with(".py")));
        }
    }
    out
}

/// Every file of [`KINDS`] scanned, its path from the root and its text.
fn sources() -> Vec<(String, String)> {
    let root = workspace_root();
    let extensions = ["rs", "cu", "cuh", "h", "py", "sh", "cmake", "txt", "toml"];
    let extensions = [
        &extensions[..],
        &["yml", "yaml", "base", "cuda", "hip", "combined"],
    ]
    .concat();
    let mut roots: Vec<PathBuf> = HIDDEN_SCANNED.iter().map(|p| root.join(p)).collect();
    for e in std::fs::read_dir(&root).unwrap() {
        let p = e.unwrap().path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let built = name == "target" || name.starts_with("build-") || name.starts_with('.');
        if !NOT_SCANNED.contains(&name) && !built {
            roots.push(p);
        }
    }
    let mut files = BTreeSet::new();
    for p in &roots {
        files_under(p, &extensions, &mut files);
    }
    let hashed = hashed_generators();
    files
        .into_iter()
        .map(|f| (f.strip_prefix(&root).unwrap().display().to_string(), f))
        .filter(|(path, _)| !hashed.contains(path))
        .filter(|(path, _)| {
            KINDS
                .iter()
                .any(|(end, _)| format!("/{path}").ends_with(end))
        })
        .map(|(path, f)| (path, std::fs::read_to_string(f).unwrap()))
        .collect()
}

/// The offences of `files` (a path and its text) that `exempt` does not
/// list, and the entries of `exempt` that match none.
fn judged(files: &[(String, String)], exempt: &[(&str, &str, &str)]) -> (Vec<String>, Vec<String>) {
    let mut found = Vec::new();
    let mut used = vec![false; exempt.len()];
    for (path, source) in files {
        for (n, name, line) in offences(path, source) {
            let hit = exempt
                .iter()
                .position(|(file, phrase, _)| file == path && line.contains(phrase));
            match hit {
                Some(i) => used[i] = true,
                None => found.push(format!("{path}:{n}: {name}: {line}")),
            }
        }
    }
    let unused = exempt.iter().zip(&used).filter(|(_, used)| !**used);
    let stale = unused.map(|((file, phrase, _), _)| format!("{file}: \"{phrase}\""));
    (found, stale.collect())
}

#[test]
fn each_pattern_fails_in_each_file_kind() {
    let histories = [
        ("issue number", "Bars from the analysis (#1234)."),
        (
            "issue number",
            "The packed order, as FelizJueves#768 fixed it.",
        ),
        ("move", "Moved from `fb-steps`' `casscf/hessian.rs`."),
        ("date", "The ladder of 2026-12-03."),
        ("what it was", "The file used to hold both."),
        ("what it was", "The buffer is no longer zeroed."),
        ("what it was", "One lane a column, as before."),
        ("measurement", "B took 5.7 s so."),
        ("measurement", "The pass ran 12 ms."),
        ("measurement", "It was a 7.27 GiB buffer."),
        ("measurement", "2.4× against the plain loop."),
    ];
    let kinds = [
        ("a/src/x.rs", "// {}\n"),
        ("a/src/x.rs", "/// {}\nfn f() {}\n"),
        ("a/src/x.rs", "//! {}\n"),
        ("a/src/x.rs", "fn f() {} // {}\n"),
        ("a/src/x.rs", "/* A block.\n * {}\n */\n"),
        ("a/src/x.rs", "#[ignore = \"{}\"]\nfn f() {}\n"),
        (
            "a/src/x.rs",
            "#[expect(\n    dead_code,\n    reason = \"{}\"\n)]\nfn f() {}\n",
        ),
        ("k/x.cu", "// {}\n"),
        ("k/x.cuh", "/* {} */\n"),
        ("k/x.h", "/* The header.\n * {} */\n"),
        ("tools/x.py", "x = 1  # {}\n"),
        ("tools/x.py", "\"\"\"A module.\n\n{}\n\"\"\"\n"),
        ("tools/x.py", "def f() -> int:\n    r\"\"\"{}\"\"\"\n"),
        ("devtools/x.sh", "run  # {}\n"),
        ("CMakeLists.txt", "# {}\n"),
        ("docker/Dockerfile.cuda", "# {}\n"),
        ("a/Cargo.toml", "x = \"y\" # {}\n"),
        ("clippy.toml", "x = [{ path = \"y\", reason = \"{}\" }]\n"),
        ("pyproject.toml", "# {}\n"),
        (".pre-commit-config.yaml", "# {}\n"),
        (".github/workflows/ci.yml", "  # {}\n"),
    ];
    for (path, form) in kinds {
        for (name, history) in histories {
            let source = form.replace("{}", history);
            let got: Vec<_> = offences(path, &source).into_iter().map(|o| o.1).collect();
            assert_eq!(got, [name], "{path}: {source}");
        }
    }
}

#[test]
fn a_phrase_broken_across_lines_is_found_at_its_first() {
    let source =
        "// The buffer is no\n// longer zeroed. The first pass\n// took, on a card, 3 s.\n";
    let got: Vec<_> = offences("x.rs", source)
        .into_iter()
        .map(|(n, name, _)| (n, name))
        .collect();
    assert_eq!(got, [(1, "what it was"), (3, "measurement")]);
}

#[test]
fn what_is_no_history_passes() {
    let passes = [
        (
            "x.rs",
            "/// ```\n/// #[requires(le!(n, 4096))]\n/// ```\nfn f() {}\n",
        ),
        (
            "x.rs",
            "/// ```text\n/// #12345 moved from here\n/// ```\nfn f() {}\n",
        ),
        (
            "x.rs",
            "//! `cpp-final:src/core/log`, ported from the C++ tree.\n",
        ),
        (
            "x.rs",
            "/// The colour #4d4d4d, entity &#8212;, issue-like #12 and #123456.\n",
        ),
        ("x.rs", "//! The macros imported from `fb_core`.\n"),
        (
            "x.rs",
            "// A scale is used to weigh it, no longer than the row.\n",
        ),
        (
            "x.rs",
            "// Each run was held to 60, over 60 s of it refused.\n",
        ),
        (
            "x.rs",
            "// Water's 1s was frozen, and the 3×3 block against `2 s`.\n",
        ),
        ("x.rs", "// Against the 2 GiB default.\n"),
        ("x.rs", "// It takes 3 s. The row was read.\n"),
        ("x.rs", "let s = \"#1234 took 3 s on 2026-12-03\";\n"),
        (
            "x.rs",
            "#[should_panic(expected = \"no longer #1234\")]\nfn f() {}\n",
        ),
        ("x.py", "s = \"# no longer\"\nt = [\n    \"#1234\",\n]\n"),
        ("x.sh", "echo \"a # no longer\" ${x#1234}\n"),
        ("x.md", "No longer read: #1234.\n"),
    ];
    for (path, source) in passes {
        assert_eq!(offences(path, source), BTreeSet::new(), "{path}: {source}");
    }
}

#[test]
fn an_exempt_line_passes_and_a_stale_entry_fails() {
    let files = [(
        "x.rs".to_owned(),
        "// It took 3 s.\n// See #1234.\n".to_owned(),
    )];
    let all = [("x.rs", "took 3 s", "why"), ("x.rs", "#1234", "why")];
    assert_eq!(judged(&files, &all), (Vec::new(), Vec::new()));
    let (found, stale) = judged(&files, &[all[0], ("x.rs", "#12345", "why")]);
    assert_eq!(found, ["x.rs:2: issue number: See #1234."]);
    assert_eq!(stale, ["x.rs: \"#12345\""]);
}

#[test]
fn the_hashed_generators_are_found_and_not_read() {
    let hashed = hashed_generators();
    assert!(
        hashed.contains("tools/emit/rhf_cubic_reference.py"),
        "{hashed:?}"
    );
    assert!(sources().iter().all(|(path, _)| !hashed.contains(path)));
}

#[test]
fn no_comment_holds_history() {
    let (found, stale) = judged(&sources(), EXEMPT);
    assert!(
        found.is_empty(),
        "a comment or a reason holds history (docs/documentation.md, \"What \
         a comment and a page hold\"); git and the issues hold it, so cut it \
         and keep the mechanism, what is true now:\n{}",
        found.join("\n")
    );
    assert!(
        stale.is_empty(),
        "an EXEMPT entry matches no line; drop it:\n{}",
        stale.join("\n")
    );
}
