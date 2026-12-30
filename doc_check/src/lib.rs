//! The checks of the tree that need nothing of it but its text and its
//! package graph. Each is a test file, whose own header has the whole of
//! what it checks and what it misses; the rules it holds are rows of the
//! register, `docs/rules.md` and its area files under `docs/rules/`, which
//! name it:
//!
//! - `tests/section_citations.rs`: every section the workspace's documents
//!   and comments cite by name is a heading of the file cited.
//! - `tests/rules.rs`: every lint, type, test file and test the register
//!   names exists, every document beside it is cited by a row, and each
//!   split document's index lists its every area file.
//! - `tests/unsafe_code.rs`: every crate root forbids `unsafe_code` unless
//!   `docs/programming_model.md` lists its crate as allowed it, or every
//!   other top-level module does when it lists a module of the crate.
//! - `tests/unsafe_contracts.rs`: no `unsafe` block rests on a debug-only
//!   contract on an extent unless a `// RELEASE:` comment says what holds
//!   it in release.
//! - `tests/contracts.rs`: no doc comment restates a contract rustdoc
//!   already renders, every `debug_assert!` is an internal invariant that
//!   says so, a leading precondition (an `assert!` whatever its message, an
//!   `assert_eq!` or `assert_ne!`, or an `if … { panic!() }` guard) is a
//!   `#[requires]`, and `fb_core`'s value checks are written only in a
//!   contract's condition, each a whole `&&` term of it.
//! - `tests/source_rules.rs`: scans of the sources for eight rules: every
//!   `#[ignore]` is a device case's, no Markdown sits beside a module, doc
//!   examples carry their markers, nothing is exported to C, the library's
//!   triangular solves are not called, the safe wrappers link down to
//!   their bindings, a GPU's handles take their stream once before the
//!   workspace, and a test that trips a contract is debug-only exactly
//!   when the contract is.
//! - `tests/code_rules.rs`: only the boundary logs an error, no Rust source
//!   names a warp width or a launch shape, and an `Allocation` error is
//!   made only at admission.
//! - `tests/device_calls.rs`: every device call of `fb_core_gpu::device`'s
//!   `Stream`, `Event` and `GpuResources` holds a `ScopedDevice`, and every
//!   solver call repeats its size query.
//! - `tests/lint_config.rs`: the clippy bans the rules lean on are
//!   configured, in `clippy.toml`, `steps/clippy.toml` and
//!   `integrals/gpu/clippy.toml`, and every one states the same shape
//!   thresholds.
//! - `tests/panic_profile.rs`: the release profile alone aborts on a panic.
//! - `tests/doc_lists.rs`: the docs' lists of what the tree holds are the
//!   tree's: the kernel libraries' ABI versions and functions in
//!   `docs/gpu_layer.md`, the slow cases in `docs/testing.md`, which
//!   members link the library in `docs/build.md`, and that every member has
//!   a row in an area file of `docs/crates.md`.
//! - `tests/figures.rs`: every `.svg` under a member's `src/` is a doc
//!   comment's figure: included on a page, one HTML block with no blank
//!   line, balanced, labelled, inked by the theme, with ids of its own.
//! - `tests/umbrella.rs`: the package graph (`cargo metadata`, over the
//!   manifests' text) keeps the reverse-dependents bar, holds no umbrella,
//!   and lets no crate that only logs reach a handle crate.
//! - `tests/path_rules.rs`: the path rules of `devtools/test.py` match
//!   the workspace's layout, and no kernel library reaches another's.
//! - `tests/unused_dependencies.rs`: every direct dependency is named in
//!   its crate's sources.
//! - `tests/thread_pools.rs`: no member reaches a thread-pool crate but
//!   through its one listed member.
//! - `tests/workspace_graph.rs`: every member states the reason its crate
//!   boundary exists, and the graph, the `unsafe` list and the path rules
//!   bear it out.
//! - `tests/core_self_contained.rs`: no member under `core/` depends on a
//!   member outside it.
//! - `tests/crate_names.rs`: every member is named for its directory, a
//!   suffix matching its link footprint.
//! - `tests/git_dependencies.rs`: a git dependency is pinned by a full
//!   commit in `[workspace.dependencies]` alone, and a prototype under
//!   `experimental/` names the same commit.
//! - `tests/test_contracts.rs`: a library's `#[test_ensures]` does not
//!   fire from an integration test, where its `#[debug_ensures]` does.
//! - `tests/full_chain.rs`: a downstream step's device case builds its
//!   config through `common::loaded` or says why it runs the chain, and
//!   every committed run directory has its guard.
//! - `tests/write_address.rs`: no source but the one that defines it
//!   takes a device end's write address but through `write_address`.
//! - `tests/source_length.rs`: a `.rs` is at most 1,000 lines outside
//!   its test modules (a file of tests 1,500, a step's 400) or within its
//!   listed ceiling, a list that only shrinks; a step's file holds one step.
//! - `tests/shape_ceilings.rs`: each member's suppressions of the three
//!   shape lints and its tuple-packed parameters are at their listed
//!   counts, a table that only shrinks.
//! - `tests/copied_helpers.rs`: no free function of the non-test code has
//!   the name and signature of one in another file, but today's listed
//!   copies, a list that only shrinks.
//! - `tests/copied_data.rs`: every copy of reference data a data README
//!   declares is its source's bytes.
//! - `tests/step_tests.rs`: no file of `steps/tests/` calls a method
//!   crate's API or runs the chain twice for one target, but today's
//!   listed offenders, a list that only shrinks.
//! - `tests/doc_history.rs`: no comment, in any language of the tree, and
//!   no lint's or ignored test's reason holds an issue number, a date, a
//!   past measurement or what the code was, but a `cpp-final:` citation.
//!
//! A crate of its own so that it builds and runs without the wwr library:
//! `cargo test -p fb-doc-check` needs neither card nor library. It finds the
//! members from the workspace manifest, so a new crate is scanned without
//! being named here. The checks are its tests; the library holds only what
//! more than one of them reads: the text scans below (comments and
//! literals blanked, words, attributes, a file's comments
//! [`comment_lines`], the bracket matcher [`closing`],
//! the `fn` items, what is test code), the walk of the workspace's files,
//! `items`, the walk of a crate's modules and exports, and `graph`, the
//! package graph and the path rules the graph checks read. And
//! `contract_modes`, the probes `tests/test_contracts.rs` calls, which only
//! a library can hold: the experiment is about a library's contracts.

#![forbid(unsafe_code)]

pub mod contract_modes;
pub mod graph;
pub mod items;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// `source` with every comment and every string and character literal
/// blanked to spaces, newlines kept.
///
/// A byte offset or a line number in
/// the result is therefore the same in `source`. What is left is the code
/// a keyword search should see.
///
/// A raw string's hashes are honoured; a lifetime is code, since it has no
/// closing quote.
#[must_use]
pub fn code_only(source: &str) -> String {
    blank(source, false)
}

/// `source` with every comment blanked to spaces, newlines kept, and its
/// string and character literals kept: what a search for a name the code
/// spells, in an identifier or a string it passes on, should see.
#[must_use]
pub fn without_comments(source: &str) -> String {
    blank(source, true)
}

/// [`code_only`], keeping the literals when `keep_literals`.
fn blank(source: &str, keep_literals: bool) -> String {
    let mut out = source.as_bytes().to_vec();
    for_each_span(source, |from, to, comment| {
        if comment || !keep_literals {
            for c in &mut out[from..to] {
                if *c != b'\n' {
                    *c = b' ';
                }
            }
        }
    });
    // Only ASCII delimiters bound a blanked span, and every byte inside one
    // became a space, so the bytes are still UTF-8.
    String::from_utf8(out).unwrap_or_default()
}

/// Calls `f` with the start and end of each comment and each literal of
/// `source` in order, and whether it is a comment.
fn for_each_span(source: &str, mut f: impl FnMut(usize, usize, bool)) {
    let b = source.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let end = match b[i] {
            b'/' if b.get(i + 1) == Some(&b'/') => {
                source[i..].find('\n').map_or(b.len(), |e| i + e)
            }
            b'/' if b.get(i + 1) == Some(&b'*') => source[i + 2..]
                .find("*/")
                .map_or(b.len(), |e| i + 2 + e + 2),
            b'r' if matches!(b.get(i + 1), Some(b'"' | b'#'))
                && (i == 0 || !is_ident(b[i - 1])) =>
            {
                let hashes = b[i + 1..].iter().take_while(|&&c| c == b'#').count();
                if b.get(i + 1 + hashes) != Some(&b'"') {
                    i += 1;
                    continue;
                }
                let close = format!("\"{}", "#".repeat(hashes));
                let start = i + 2 + hashes;
                source[start..]
                    .find(&close)
                    .map_or(b.len(), |e| start + e + close.len())
            }
            b'"' => {
                let mut j = i + 1;
                while j < b.len() && b[j] != b'"' {
                    j += if b[j] == b'\\' { 2 } else { 1 };
                }
                j + 1
            }
            // A character literal; a lifetime has no closing quote.
            b'\'' if b.get(i + 1) == Some(&b'\\') => source[i + 2..]
                .find('\'')
                .map_or(b.len(), |e| i + 2 + e + 1),
            b'\'' if b.get(i + 2) == Some(&b'\'') => i + 3,
            c if is_ident(c) => {
                while i < b.len() && is_ident(b[i]) {
                    i += 1;
                }
                continue;
            }
            _ => {
                i += 1;
                continue;
            }
        };
        f(i, end.min(b.len()), b[i] == b'/');
        i = end;
    }
}

/// Whether `c` can be part of an identifier.
#[must_use]
pub fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// How a file kind spells its comments, for [`comment_lines`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Comments {
    /// `//` to the line's end and `/* */`: Rust and the kernel sources.
    Slashes,
    /// `#` to the line's end, at a line's start or after a space and
    /// outside a one-line string: TOML, YAML, shell, CMake.
    Hashes,
    /// `#` to the line's end outside a string, and docstrings.
    Python,
}

/// The lines of `source`'s comments, each with its line number from 1.
///
/// A line's text is what follows the marker (`//`, `///`, `//!`, `#`, a
/// block comment's leading `*`), a comment behind code among them. A
/// fenced block is code and not returned: a line opening with ```` ``` ````
/// or `~~~` opens or closes one, and it also ends at the first line that is
/// no comment, as rustdoc's does.
#[must_use]
pub fn comment_lines(source: &str, syntax: Comments) -> Vec<(usize, &str)> {
    let spans = match syntax {
        Comments::Slashes => slash_comments(source),
        Comments::Hashes => hash_comments(source),
        Comments::Python => python_comments(source),
    };
    let mut out: Vec<(usize, &str)> = Vec::new();
    let (mut fenced, mut last, mut line, mut counted) = (false, 0, 1, 0);
    for (from, to) in spans {
        line += source[counted..from].matches('\n').count();
        counted = from;
        for (k, text) in source[from..to].lines().enumerate() {
            let n = line + k;
            let text = comment_text(text, syntax);
            fenced = fenced && n <= last + 1;
            last = n;
            let body = text.trim_start();
            if body.starts_with("```") || body.starts_with("~~~") {
                fenced = !fenced;
            } else if !fenced {
                out.push((n, text));
            }
        }
    }
    out
}

/// One comment line's text without its marker.
fn comment_text(line: &str, syntax: Comments) -> &str {
    let t = line.trim_start();
    match syntax {
        Comments::Slashes => ["//!", "///", "//", "/**", "/*", "*/", "* ", "*"]
            .iter()
            .find_map(|m| t.strip_prefix(m))
            .unwrap_or(t),
        Comments::Hashes => t.strip_prefix('#').unwrap_or(t),
        Comments::Python => {
            (t.strip_prefix('#')).unwrap_or_else(|| t.trim_start_matches(['"', '\'']))
        }
    }
}

/// The spans of a Rust or C++ source's comments.
fn slash_comments(source: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for_each_span(source, |from, to, comment| {
        if comment {
            out.push((from, to));
        }
    });
    out
}

/// The spans of a `#` comment in TOML, YAML, shell or CMake: a `#` in a
/// string is told by the odd count of `"` before it on its line.
fn hash_comments(source: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0;
    for line in source.split_inclusive('\n') {
        let text = line.trim_end();
        let at = text.match_indices('#').map(|(at, _)| at).find(|&at| {
            let before = &text[..at];
            (before.is_empty() || before.ends_with([' ', '\t']))
                && before.matches('"').count() % 2 == 0
        });
        if let Some(at) = at {
            out.push((start + at, start + text.len()));
        }
        start += line.len();
    }
    out
}

/// The spans of a Python source's `#` comments and docstrings: a string
/// that opens its line where a statement starts, first in the file or
/// after a line that ends in `:`.
fn python_comments(source: &str) -> Vec<(usize, usize)> {
    let b = source.as_bytes();
    let mut out = Vec::new();
    // The last byte of code before `i`, and whether `i` has only space
    // before it on its line.
    let (mut last, mut opens, mut i) = (b':', true, 0);
    while i < b.len() {
        let rest = &source[i..];
        match b[i] {
            b'#' => {
                let end = rest.find('\n').map_or(b.len(), |e| i + e);
                out.push((i, end));
                i = end;
            }
            q @ (b'"' | b'\'') => {
                let triple = b[i..].starts_with(&[q; 3]);
                let width = if triple { 3 } else { 1 };
                let mut j = i + width;
                while j < b.len() && !b[j..].starts_with(&[q; 3][..width]) {
                    j += if b[j] == b'\\' { 2 } else { 1 };
                }
                let end = (j + width).min(b.len());
                if opens && last == b':' {
                    out.push((i, end));
                }
                (last, opens, i) = (q, false, end);
            }
            b'\n' => (opens, i) = (true, i + 1),
            c if c.is_ascii_whitespace() => i += 1,
            // A docstring's prefix leaves the line open.
            b'r' if opens && matches!(b.get(i + 1), Some(b'"' | b'\'')) => i += 1,
            c => (last, opens, i) = (c, false, i + 1),
        }
    }
    out
}

/// One attribute of a source, outer or inner.
pub struct Attr {
    /// The line it opens on, from 1.
    pub line: usize,
    /// Where its byte span in the source starts, at the `#`.
    pub start: usize,
    /// Where its byte span ends, one past the closing `]`.
    pub end: usize,
    /// Its first word: `cfg`, `ignore`, `should_panic`, `unsafe`, ….
    pub name: String,
    /// `#![…]`.
    pub inner: bool,
}

/// The line of byte `at` in `text`, from 1.
#[must_use]
pub fn line_of(text: &str, at: usize) -> usize {
    text[..at].matches('\n').count() + 1
}

/// The identifier starting at `at` in `b`, or "".
#[must_use]
pub fn word_at(b: &[u8], at: usize) -> &str {
    let end = (at..b.len()).find(|&j| !is_ident(b[j])).unwrap_or(b.len());
    std::str::from_utf8(&b[at..end]).unwrap_or("")
}

/// Every identifier of `code` with its byte offset.
#[must_use]
pub fn words(code: &str) -> Vec<(usize, &str)> {
    let b = code.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if is_ident(b[i]) {
            let w = word_at(b, i);
            out.push((i, w));
            i += w.len();
        } else {
            i += 1;
        }
    }
    out
}

/// Every attribute of a source, read from its code (`code_only` of it), so
/// one in a comment or a string is not one.
#[must_use]
pub fn attributes(code: &str) -> Vec<Attr> {
    let b = code.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] != b'#' || (i > 0 && is_ident(b[i - 1])) {
            i += 1;
            continue;
        }
        let inner = b.get(i + 1) == Some(&b'!');
        let open = i + 1 + usize::from(inner);
        if b.get(open) != Some(&b'[') {
            i += 1;
            continue;
        }
        let end = closing(code, open + 1).map_or(b.len(), |k| k + 1);
        let first = (open + 1..end).find(|&j| !b[j].is_ascii_whitespace());
        let name = first.map_or("", |j| word_at(b, j)).to_owned();
        out.push(Attr {
            line: line_of(code, i),
            start: i,
            end,
            name,
            inner,
        });
        i = end;
    }
    out
}

/// The string literals in `text`, in order, each backslash taken as
/// escaping the character after it and dropped (so `\"` is a quote, and
/// `\n` an `n`).
#[must_use]
pub fn string_literals(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '"' {
            continue;
        }
        let mut s = String::new();
        while let Some(c) = chars.next() {
            match c {
                '\\' => s.extend(chars.next()),
                '"' => break,
                c => s.push(c),
            }
        }
        out.push(s);
    }
    out
}

/// The line of `docs/programming_model.md` ("Capabilities are enforced by
/// lints") that the list of what may hold `unsafe` follows.
pub const UNSAFE_ANCHOR: &str = "**`unsafe`.**";

/// The entries of the list after [`UNSAFE_ANCHOR`] in `doc`, in order:
/// every backticked name in its bullets, a package name or
/// `package::module`.
///
/// # Panics
///
/// If no line of `doc` starts with [`UNSAFE_ANCHOR`].
#[must_use]
pub fn unsafe_list(doc: &str) -> Vec<String> {
    let mut lines = doc.lines().skip_while(|l| !l.starts_with(UNSAFE_ANCHOR));
    assert!(lines.next().is_some(), "no line starting {UNSAFE_ANCHOR}");
    let list: Vec<&str> = lines
        .skip_while(|l| !l.starts_with("- "))
        .take_while(|l| l.starts_with("- ") || l.starts_with("  "))
        .collect();
    let mut names = Vec::new();
    for line in list {
        let mut parts = line.split('`');
        parts.next();
        while let Some(name) = parts.next() {
            names.push(name.to_owned());
            parts.next();
        }
    }
    names
}

/// Whether `source` holds the keyword `unsafe` in code: comments, string and
/// character literals are skipped ([`code_only`]).
#[must_use]
pub fn holds_unsafe(source: &str) -> bool {
    code_only(source)
        .split(|c: char| !is_ident(c as u8) || !c.is_ascii())
        .any(|word| word == "unsafe")
}

/// The text of the file at `path`; a file that cannot be read fails the
/// test that asked, naming it.
fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The workspace root: the repository's, where the workspace manifest is.
#[must_use]
pub fn workspace_root() -> PathBuf {
    let root = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
    root.canonicalize().unwrap_or(root)
}

/// The workspace's members (the `members` of `Cargo.toml`), each a
/// directory under [`workspace_root`], in the manifest's order, so a new crate
/// is checked without being named in a check.
///
/// # Panics
///
/// If the manifest cannot be read or parsed, has no `members` list, or
/// names a member with no `Cargo.toml`.
#[must_use]
pub fn workspace_members() -> Vec<PathBuf> {
    let root = workspace_root();
    let manifest: toml::Table = std::fs::read_to_string(root.join("Cargo.toml"))
        .unwrap_or_else(|e| panic!("Cargo.toml: {e}"))
        .parse()
        .unwrap_or_else(|e| panic!("Cargo.toml: {e}"));
    let members: Vec<PathBuf> = manifest
        .get("workspace")
        .and_then(|w| w.get("members"))
        .and_then(toml::Value::as_array)
        .expect("the workspace manifest's members list")
        .iter()
        .filter_map(toml::Value::as_str)
        .map(|m| root.join(m))
        .collect();
    assert!(
        members.iter().all(|m| m.join("Cargo.toml").is_file()),
        "a workspace member without a manifest: {members:?}"
    );
    members
}

/// The top-level directories the workspace shares with the Python tooling.
///
/// A member under one owns its own directory alone, not the whole of it.
/// `devtools/test.py`'s `workspace_dirs` reads the members the same way.
pub const SHARED_TOP_DIRS: [&str; 1] = ["tools"];

/// The workspace's own directories under [`workspace_root`], sorted.
///
/// They are each
/// member's module directory, the first component of its path (a module's
/// kernels and its `-sys` crate sit side by side under it), or the member's
/// own directory under one of [`SHARED_TOP_DIRS`]. The root also holds the
/// submodules, the experiments and the Python tooling, which are not the
/// workspace's.
///
/// # Panics
///
/// As [`workspace_members`] does.
#[must_use]
pub fn workspace_dirs() -> Vec<PathBuf> {
    let root = workspace_root();
    let dirs: BTreeSet<PathBuf> = workspace_members()
        .iter()
        .map(|m| {
            let rel = m.strip_prefix(&root).unwrap_or(m);
            let top = rel.components().next().map(|c| c.as_os_str().to_owned());
            match top {
                Some(t) if !SHARED_TOP_DIRS.iter().any(|s| t == *s) => root.join(t),
                _ => m.clone(),
            }
        })
        .collect();
    dirs.into_iter().collect()
}

/// Every `.rs` of every workspace member ([`workspace_members`]),
/// `target/` excluded, as its path from the root and its text, in path
/// order.
///
/// # Panics
///
/// If a source cannot be read, or as [`workspace_members`] does.
#[must_use]
pub fn workspace_sources() -> Vec<(String, String)> {
    let root = workspace_root();
    let mut files = BTreeSet::new();
    for m in workspace_members() {
        files_under(&m, &["rs"], &mut files);
    }
    files
        .into_iter()
        .map(|f| {
            let text = read(&f);
            let name = f.strip_prefix(&root).unwrap_or(&f).display().to_string();
            (name, text)
        })
        .collect()
}

/// One source with its stripped forms and its attributes, each made on
/// first use and held: a binary whose cases all scan the workspace strips
/// a file once.
pub struct Source {
    path: String,
    text: String,
    code: OnceLock<String>,
    uncommented: OnceLock<String>,
    attributes: OnceLock<Vec<Attr>>,
}

impl Source {
    /// The source `text` at `path`, nothing stripped yet.
    #[must_use]
    pub fn new(path: &str, text: &str) -> Self {
        Self {
            path: path.to_owned(),
            text: text.to_owned(),
            code: OnceLock::new(),
            uncommented: OnceLock::new(),
            attributes: OnceLock::new(),
        }
    }

    /// Its path, from the workspace root for a file of the workspace.
    #[must_use]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Its text as read.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// [`code_only`] of its text.
    #[must_use]
    pub fn code(&self) -> &str {
        self.code.get_or_init(|| code_only(&self.text))
    }

    /// [`without_comments`] of its text.
    #[must_use]
    pub fn uncommented(&self) -> &str {
        self.uncommented
            .get_or_init(|| without_comments(&self.text))
    }

    /// [`attributes`] of its code.
    #[must_use]
    pub fn attributes(&self) -> &[Attr] {
        self.attributes.get_or_init(|| attributes(self.code()))
    }
}

/// [`workspace_sources`], read once in the process, each as a [`Source`].
///
/// # Panics
///
/// As [`workspace_sources`] does.
#[must_use]
pub fn stripped_sources() -> &'static [Source] {
    static SOURCES: OnceLock<Vec<Source>> = OnceLock::new();
    SOURCES.get_or_init(|| {
        workspace_sources()
            .into_iter()
            .map(|(path, text)| Source {
                path,
                text,
                code: OnceLock::new(),
                uncommented: OnceLock::new(),
                attributes: OnceLock::new(),
            })
            .collect()
    })
}

/// A document split by area (`docs/rules.md`, "The areas"): its index,
/// `docs/<name>.md`, then each `.md` of `docs/<name>/` in path order, as
/// its path from the root and its text.
///
/// # Panics
///
/// If the index or an area file cannot be read.
#[must_use]
pub fn split_doc(name: &str) -> Vec<(String, String)> {
    let root = workspace_root();
    let mut areas = BTreeSet::new();
    files_under(&root.join("docs").join(name), &["md"], &mut areas);
    std::iter::once(root.join(format!("docs/{name}.md")))
        .chain(areas)
        .map(|f| {
            let text = read(&f);
            let path = f.strip_prefix(&root).unwrap_or(&f).display().to_string();
            (path, text)
        })
        .collect()
}

/// Every file at or under `path` whose extension is one of `extensions`,
/// ASCII case ignored, into `out`.
///
/// That is `path` itself when it is such a file,
/// else each one in the directories below it, with `target/`, the CMake
/// build trees (`build-*/`) and hidden directories excluded. A `path` that
/// does not exist adds nothing.
///
/// # Panics
///
/// If a directory entry under `path` cannot be read.
pub fn files_under(path: &Path, extensions: &[&str], out: &mut BTreeSet<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(path) else {
        let wanted = path.extension().is_some_and(|x| {
            extensions
                .iter()
                .any(|e| x.to_str().is_some_and(|x| x.eq_ignore_ascii_case(e)))
        });
        if wanted && path.is_file() {
            out.insert(path.to_owned());
        }
        return;
    };
    for e in entries {
        let p = e
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let skipped = name == "target" || name.starts_with("build-") || name.starts_with('.');
        if !p.is_dir() || !skipped {
            files_under(&p, extensions, out);
        }
    }
}

/// The offset in `code` of the bracket that closes one opened before
/// `from`.
///
/// It is the first `)`, `]` or `}` at or after `from` that no bracket
/// opened at or after `from` closes, the three kinds counted alike. With
/// `from` just past an opening bracket, it is that bracket's match; with
/// `from` inside a block, the end of the innermost bracket around it.
/// `None` when nothing closes.
///
/// Read `code` with its comments and literals blanked ([`code_only`]), so
/// a bracket in a string is not counted.
#[must_use]
pub fn closing(code: &str, from: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (i, &c) in code.as_bytes().iter().enumerate().skip(from) {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' if depth == 0 => return Some(i),
            b')' | b']' | b'}' => depth -= 1,
            _ => {}
        }
    }
    None
}

/// The offset in `code` of the `}` closing the innermost `{…}` block
/// around `at`: [`closing`] from `at`, past each `)` or `]` that closes
/// first. `None` when no block holds `at`.
#[must_use]
pub fn block_end(code: &str, at: usize) -> Option<usize> {
    let mut from = at;
    while let Some(c) = closing(code, from) {
        if code.as_bytes()[c] == b'}' {
            return Some(c);
        }
        from = c + 1;
    }
    None
}

/// Whether `path`, `/`-separated, is test code as a whole, by the tree's
/// layout: under a `tests/`, `benches/` or `examples/` directory, or a
/// `tests.rs` or `*_tests.rs` module.
#[must_use]
pub fn is_test_path(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    path.split('/')
        .any(|d| matches!(d, "tests" | "benches" | "examples"))
        || name == "tests.rs"
        || name.ends_with("_tests.rs")
}

/// The byte spans of the test modules of one source's code
/// ([`code_only`]).
///
/// A test module is each `mod` with a body under a `cfg` that names `test`
/// and does not negate it, from that attribute's `#` to one past the
/// module's `}`; or the whole of `code` under an inner `#![cfg(test)]`.
#[must_use]
pub fn test_modules(code: &str) -> Vec<(usize, usize)> {
    let b = code.as_bytes();
    let attrs = attributes(code);
    let mut out = Vec::new();
    for (k, a) in attrs.iter().enumerate() {
        let names = words(&code[a.start..a.end]);
        let names_test = names.iter().any(|(_, w)| *w == "test");
        if a.name != "cfg" || !names_test || names.iter().any(|(_, w)| *w == "not") {
            continue;
        }
        if a.inner {
            return vec![(0, b.len())];
        }
        // The item after this attribute and any that follow it.
        let mut rest = a.end;
        for next in &attrs[k + 1..] {
            if code[rest..next.start].trim().is_empty() {
                rest = next.end;
            } else {
                break;
            }
        }
        let is_mod = words(&code[rest..])
            .iter()
            .take(3)
            .any(|(_, w)| *w == "mod");
        let Some(brace) = code[rest..].find(['{', ';']).map(|j| rest + j) else {
            continue;
        };
        if is_mod && b[brace] == b'{' {
            let close = closing(code, brace + 1).map_or(b.len(), |c| c + 1);
            out.push((a.start, close));
        }
    }
    out
}

/// One `fn` item of a source's code ([`code_only`]), by byte offsets into
/// it.
pub struct FnItem<'c> {
    /// The byte of its `fn`.
    pub at: usize,
    /// Its name, the identifier after `fn`.
    pub name: &'c str,
    /// Its parameter list, from just past its `(` to its `)`.
    pub params: (usize, usize),
    /// Its body, from its `{` to its `}`, or `None` when a `;` comes first
    /// after the parameters: a declaration.
    pub body: Option<(usize, usize)>,
}

/// Every `fn` item of `code` ([`code_only`]) in order, nested ones
/// included: a `fn` followed by a name and, past its generics if it has
/// any, a parameter list. A `fn` pointer type has no name and is none.
#[must_use]
pub fn fn_items(code: &str) -> Vec<FnItem<'_>> {
    let b = code.as_bytes();
    let mut out = Vec::new();
    for (at, w) in words(code) {
        if w != "fn" {
            continue;
        }
        let name_at = at + 2 + (code[at + 2..].len() - code[at + 2..].trim_start().len());
        let name = word_at(b, name_at);
        if name.is_empty() || name.as_bytes()[0].is_ascii_digit() {
            continue;
        }
        // The parameter list, past any generics.
        let skip_space = |mut j: usize| {
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
            j
        };
        let mut paren = skip_space(name_at + name.len());
        if b.get(paren) == Some(&b'<') {
            let mut depth = 0i32;
            while paren < b.len() {
                match b[paren] {
                    b'<' => depth += 1,
                    b'>' if b[paren - 1] != b'-' => depth -= 1,
                    _ => {}
                }
                paren += 1;
                if depth == 0 {
                    break;
                }
            }
            paren = skip_space(paren);
        }
        if b.get(paren) != Some(&b'(') {
            continue;
        }
        let close = closing(code, paren + 1).unwrap_or(b.len());
        let body = code[close..]
            .find(['{', ';'])
            .map(|j| close + j)
            .filter(|&open| b[open] == b'{')
            .map(|open| (open, closing(code, open + 1).unwrap_or(b.len())));
        out.push(FnItem {
            at,
            name,
            params: (paren + 1, close),
            body,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{
        block_end, closing, code_only, files_under, fn_items, is_test_path, string_literals,
        test_modules, without_comments,
    };

    /// The walk skips `target/`, the CMake build trees and hidden
    /// directories, and reads an extension whatever its ASCII case.
    #[test]
    fn files_under_skips_build_trees_and_hidden_directories() {
        let dir = std::env::temp_dir().join(format!("fb-doc-check-walk-{}", std::process::id()));
        for d in ["a", "target", "build-cuda", ".git"] {
            std::fs::create_dir_all(dir.join(d)).unwrap();
            std::fs::write(dir.join(d).join("x.md"), "").unwrap();
        }
        std::fs::write(dir.join("a/Y.MD"), "").unwrap();
        std::fs::write(dir.join("a/z.rs"), "").unwrap();
        let mut found = BTreeSet::new();
        files_under(&dir, &["md"], &mut found);
        let names: Vec<String> = found
            .iter()
            .map(|p| p.strip_prefix(&dir).unwrap().display().to_string())
            .collect();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(names, ["a/Y.MD", "a/x.md"]);
    }

    #[test]
    fn comments_and_literals_are_blanked_and_lines_kept() {
        let src = "a // x\n/* y\n z */ b \"s\\\"t\" r#\"q\"# 'c' '\\n' &'a x\n";
        let got = code_only(src);
        assert_eq!(got.len(), src.len());
        assert_eq!(got.lines().count(), src.lines().count());
        assert_eq!(
            got.split_whitespace().collect::<Vec<_>>(),
            ["a", "b", "&'a", "x"]
        );
    }

    #[test]
    fn string_literals_are_read_in_order_with_escaped_quotes() {
        assert_eq!(
            string_literals(r#"debug_requires(n > 0, "a \"b\" c")"#),
            ["a \"b\" c"]
        );
    }

    #[test]
    fn without_comments_keeps_the_literals() {
        let src = "a // x \"q\"\n/* y */ b \"s // t\" r#\"q\"# 'c'\n";
        let got = without_comments(src);
        assert_eq!(got.len(), src.len());
        assert_eq!(
            got.split_whitespace().collect::<Vec<_>>(),
            ["a", "b", "\"s", "//", "t\"", "r#\"q\"#", "'c'"]
        );
    }

    #[test]
    fn closing_matches_any_bracket_and_ends_a_block() {
        let code = "f(a[1], { b }) { g(c); x }";
        assert_eq!(closing(code, 2), Some(13));
        assert_eq!(closing(code, 4), Some(5));
        assert_eq!(closing(code, 9), Some(12));
        assert_eq!(closing(code, 0), None);
        let at = code.find('c').unwrap();
        assert_eq!(closing(code, at), Some(at + 1));
        assert_eq!(block_end(code, at), Some(code.len() - 1));
        assert_eq!(block_end(code, 0), None);
    }

    #[test]
    fn test_code_is_read_from_the_path_and_the_cfg() {
        for path in [
            "a/tests/b.rs",
            "a/benches/b.rs",
            "a/examples/b.rs",
            "a/src/tests.rs",
            "a/src/x_tests.rs",
        ] {
            assert!(is_test_path(path), "{path}");
        }
        for path in ["a/src/lib.rs", "a/src/testsuite.rs", "a/src/contests.rs"] {
            assert!(!is_test_path(path), "{path}");
        }
        let code = "fn a() {}\n#[cfg(test)]\n#[expect(x)]\nmod t { fn b() {} }\n\
                    #[cfg(not(test))]\nmod u {}\n#[cfg(test)]\nfn c() {}\n#[cfg(test)]\nmod v;\n";
        let start = code.find("#[cfg(test)]").unwrap();
        let end = code.find("}\n#[cfg(not").unwrap() + 1;
        assert_eq!(test_modules(code), [(start, end)]);
        assert_eq!(test_modules("#![cfg(test)]\nfn a() {}"), [(0, 23)]);
    }

    #[test]
    fn fn_items_read_names_parameters_and_bodies() {
        let code = "pub fn a<F: Fn(u8)>(x: u8, f: F) -> u8 { f(x) }\n\
                    fn b(y: [u8; 2]);\n\
                    struct S { f: fn(u8) -> u8 }\n";
        let items = fn_items(code);
        let got: Vec<_> = items
            .iter()
            .map(|f| {
                (
                    f.name,
                    &code[f.params.0..f.params.1],
                    f.body.map(|(o, c)| &code[o..=c]),
                )
            })
            .collect();
        assert_eq!(
            got,
            [
                ("a", "x: u8, f: F", Some("{ f(x) }")),
                ("b", "y: [u8; 2]", None)
            ]
        );
        assert_eq!(items[0].at, 4);
    }
}
