//! Three rules of the register (`docs/rules.md`) that a scan of the Rust
//! sources holds, each failing with the file and line of every departure:
//! what `core/` holds is not copied outside it (`docs/crates/core.md`,
//! "What is here").
//!
//! - **The BLAS mode constants are `fb_core_gpu::device`'s**: no `const`
//!   outside `core/` is typed as one of the C ABI's BLAS enums
//!   (`wwr_blas_operation` and its kin).
//! - **A packed triangle's index and length are `fb_core::primitives`'**:
//!   no code outside `core/` spells `x * (x + 1) / 2`, one name `x` on both
//!   sides, which is `triangle_len(x)`, and `lower_index(x, 0)`.
//! - **A test's seeded stream and comparer are `fb_core::testing`'s**: no
//!   test code outside `core/` writes a literal of splitmix64's three
//!   constants or of the MMIX congruential multiplier, the generators
//!   `fb_core::testing::Seeded` holds, nor defines a `fn max_abs_diff…`.
//!
//! A copy that differs from the shared item on purpose is kept by a
//! one-line comment, `// Not <item>: <why>` or `// Stays: <why>`, that
//! names the shared item ([`KEEPS`]), above the line or above the `fn`
//! holding it, among the comments and attributes right above. Test code is
//! a test path's file (`is_test_path`) and a `#[cfg(test)]` module
//! (`test_modules`). A text scan, it sees only the spelling it looks for: a
//! triangle written `(x + 1) * x / 2`, or a generator whose constants are
//! computed, passes.
//! Tier 3: it reads files and nothing else.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![forbid(unsafe_code)]

use fb_doc_check::{code_only, fn_items, is_test_path, line_of, test_modules, workspace_sources};

/// The scans: their name, and the names a keeping comment must hold one of.
const KEEPS: [(&str, &[&str]); 3] = [
    ("blas", &["fb_core_gpu::device"]),
    ("triangle", &["triangle_len", "lower_index"]),
    ("testing", &["fb_core::testing", "Seeded", "max_abs_diff"]),
];

/// Files whose copies wait on a change that holds them while the scan
/// lands: each a scan and the file it skips, kept only while the file
/// still holds such a copy. The list only shrinks.
const WAITING: &[(&str, &str)] = &[("triangle", "cc/gpu/src/ccsd/dress/run.rs")];

/// The constants of `fb_core::testing::Seeded`'s generators, lower-case
/// with no `_`: splitmix64's increment and two multipliers, the MMIX one.
const GENERATOR_LITERALS: [&str; 4] = [
    "0x9e3779b97f4a7c15",
    "0xbf58476d1ce4e5b9",
    "0x94d049bb133111eb",
    "6364136223846793005",
];

/// Whether the line `at` (0-based) of `lines` is kept: a `// Not ` or
/// `// Stays` comment naming one of `names` is in the run of comment and
/// attribute lines right above it.
fn kept_above(lines: &[&str], at: usize, names: &[&str]) -> bool {
    for line in lines[..at].iter().rev().map(|l| l.trim()) {
        let attr = line.starts_with("#[") || line.starts_with(")]") || line.starts_with("reason");
        if !(line.starts_with("//") || attr) {
            return false;
        }
        let keeps = line.starts_with("// Not ") || line.starts_with("// Stays");
        if keeps && names.iter().any(|n| line.contains(n)) {
            return true;
        }
    }
    false
}

/// Whether the site at byte `at` of `code` is kept ([`kept_above`]), above
/// its own line or above any `fn` whose body holds it.
fn kept(text: &str, code: &str, at: usize, names: &[&str]) -> bool {
    let lines: Vec<&str> = text.lines().collect();
    let own = line_of(code, at) - 1;
    kept_above(&lines, own, names)
        || fn_items(code)
            .iter()
            .filter(|f| f.body.is_some_and(|(o, c)| o < at && at < c))
            .any(|f| kept_above(&lines, line_of(code, f.at) - 1, names))
}

/// The identifier or field path ending just before byte `end` of `code`,
/// with a call's empty `()` after it, as in `self.n_occ()`.
fn name_before(code: &str, end: usize) -> &str {
    let stem = end - usize::from(code[..end].ends_with("()")) * 2;
    let start = code[..stem]
        .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
        .map_or(0, |i| i + 1);
    if start == stem { "" } else { &code[start..end] }
}

/// The sites of one file that `scan` finds, each its byte offset in the
/// file's code ([`code_only`]) and what it is.
fn sites(scan: &str, path: &str, code: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    match scan {
        "blas" => {
            for (at, _) in code.match_indices("const ") {
                let rest = &code[at + 6..];
                let Some(colon) = rest.find(':') else {
                    continue;
                };
                let ty = rest[colon + 1..].trim_start();
                let ty = ty.strip_prefix("wwr_sys::").unwrap_or(ty);
                if rest[..colon]
                    .trim()
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    && ty.starts_with("wwr_blas_")
                {
                    out.push((at, format!("`const {}`", rest[..colon].trim())));
                }
            }
        }
        "triangle" => {
            for (at, _) in code.match_indices(" * (") {
                let x = name_before(code, at);
                let tail = format!(" * ({x} + 1) / 2");
                if !x.is_empty() && !x.starts_with('.') && code[at..].starts_with(&tail) {
                    out.push((at - x.len(), format!("`{x}{tail}`")));
                }
            }
        }
        _ => {
            let tests = test_modules(code);
            let in_test =
                |at: usize| is_test_path(path) || tests.iter().any(|&(s, e)| s <= at && at < e);
            for f in fn_items(code) {
                if f.name.starts_with("max_abs_diff") && in_test(f.at) {
                    out.push((f.at, format!("`fn {}`", f.name)));
                }
            }
            let b = code.as_bytes();
            let mut i = 0;
            while i < b.len() {
                let starts = b[i].is_ascii_digit()
                    && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_'));
                if !starts {
                    i += 1;
                    continue;
                }
                let end = (i..b.len())
                    .find(|&j| !(b[j].is_ascii_alphanumeric() || b[j] == b'_'))
                    .unwrap_or(b.len());
                let literal: String = code[i..end]
                    .chars()
                    .filter(|&c| c != '_')
                    .collect::<String>()
                    .to_ascii_lowercase();
                let literal = literal.trim_end_matches("u64");
                if GENERATOR_LITERALS.contains(&literal) && in_test(i) {
                    out.push((i, format!("the generator constant `{}`", &code[i..end])));
                }
                i = end;
            }
        }
    }
    out
}

/// Each site of `files` outside `core/` that `scan` finds and no comment
/// keeps, as `path:line: what`.
fn failures(scan: &str, files: &[(String, String)]) -> Vec<String> {
    let names = KEEPS.iter().find(|(s, _)| *s == scan).unwrap().1;
    let mut out = Vec::new();
    for (path, text) in files.iter().filter(|(p, _)| !p.starts_with("core/")) {
        let code = code_only(text);
        let found = sites(scan, path, &code);
        if WAITING.contains(&(scan, path.as_str())) {
            if found.is_empty() {
                out.push(format!("{path} holds no copy now: drop its WAITING entry"));
            }
            continue;
        }
        for (at, what) in found {
            if !kept(text, &code, at, names) {
                out.push(format!(
                    "{path}:{}: {what}, a copy of `{}`'s",
                    line_of(&code, at),
                    names[0]
                ));
            }
        }
    }
    out
}

/// The scan `scan` over the tree, failing with its departures.
fn holds(scan: &str) {
    let failures = failures(scan, &workspace_sources());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn the_blas_mode_constants_are_core_gpus() {
    holds("blas");
}

#[test]
fn a_packed_triangle_is_core_primitives() {
    holds("triangle");
}

#[test]
fn a_tests_seeded_stream_and_comparer_are_core_testings() {
    holds("testing");
}

/// One planted file at `path`.
fn planted(path: &str, text: &str) -> Vec<(String, String)> {
    vec![(path.to_owned(), text.to_owned())]
}

#[test]
fn a_local_blas_constant_fails() {
    let copy = "const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;\n\
                const SIDE: wwr_sys::wwr_blas_side_mode = X;\n";
    let got = failures("blas", &planted("a/src/a.rs", copy));
    assert_eq!(got.len(), 2, "{got:?}");
    assert!(got[0].starts_with("a/src/a.rs:1: `const OP_N`"), "{got:?}");
    // Under core/, or kept by its comment, it passes; another type is none.
    assert_eq!(
        failures("blas", &planted("core/gpu/src/a.rs", copy)),
        [] as [String; 0]
    );
    let kept = "// Not fb_core_gpu::device::OP_N: a test of the enum itself.\n\
                const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;\n\
                const N: usize = 3;\n";
    assert_eq!(
        failures("blas", &planted("a/src/a.rs", kept)),
        [] as [String; 0]
    );
}

#[test]
fn an_inline_triangle_fails() {
    let copy = "fn f(p: usize, q: usize, s: S) -> usize {\n    \
                p * (p + 1) / 2 + q + s.n * (s.n + 1) / 2 + s.m() * (s.m() + 1) / 2\n}\n";
    let got = failures("triangle", &planted("a/tests/a.rs", copy));
    assert_eq!(got.len(), 3, "{got:?}");
    assert!(got[0].contains("`p * (p + 1) / 2`"), "{got:?}");
    assert!(got[1].contains("`s.n * (s.n + 1) / 2`"), "{got:?}");
    assert!(got[2].contains("`s.m() * (s.m() + 1) / 2`"), "{got:?}");
    // Two names, a comment or a string is none; a keeping comment above
    // the line or the function passes.
    let other = "fn f(p: usize, q: usize) -> usize {\n    \
                 // p * (p + 1) / 2\n    p * (q + 1) / 2 + \"p * (p + 1) / 2\".len()\n}\n";
    assert_eq!(
        failures("triangle", &planted("a/src/a.rs", other)),
        [] as [String; 0]
    );
    let kept = "// Not `triangle_len`: an i32 count.\nfn f(p: i32) -> i32 {\n    \
                p * (p + 1) / 2\n}\n";
    assert_eq!(
        failures("triangle", &planted("a/src/a.rs", kept)),
        [] as [String; 0]
    );
    let unnamed = "// Not this one: no name.\nfn f(p: i32) -> i32 {\n    p * (p + 1) / 2\n}\n";
    assert_eq!(
        failures("triangle", &planted("a/src/a.rs", unnamed)).len(),
        1
    );
    // A waiting file is skipped while it holds a copy, and fails once it
    // holds none.
    let path = WAITING[0].1;
    let waiting = "fn f(p: usize) -> usize {\n    p * (p + 1) / 2\n}\n";
    assert_eq!(
        failures("triangle", &planted(path, waiting)),
        [] as [String; 0]
    );
    let stale = failures("triangle", &planted(path, ""));
    assert!(stale[0].contains("drop its WAITING entry"), "{stale:?}");
}

#[test]
fn a_tests_own_generator_or_comparer_fails() {
    let copy = "fn uniform(state: &mut u64) -> f64 {\n    \
                *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);\n    0.0\n}\n\
                fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {\n    0.0\n}\n\
                fn lcg(s: u64) -> u64 {\n    s.wrapping_mul(6_364_136_223_846_793_005)\n}\n";
    let got = failures("testing", &planted("a/tests/a.rs", copy));
    assert_eq!(got.len(), 3, "{got:?}");
    assert!(
        got.iter().any(|g| g.contains("`fn max_abs_diff`")),
        "{got:?}"
    );
    // In a unit test module it fails too; in non-test code, or kept by
    // its comment, it passes.
    let module = format!("#[cfg(test)]\nmod tests {{\n{copy}}}\n");
    assert_eq!(
        failures("testing", &planted("a/src/a.rs", &module)).len(),
        3
    );
    assert_eq!(
        failures("testing", &planted("a/src/a.rs", copy)),
        [] as [String; 0]
    );
    let kept = "// Stays: xorshift64*, not `fb_core::testing::Seeded`'s.\n\
                fn next(s: &mut u64) -> u64 {\n    s.wrapping_mul(0x9e3779b97f4a7c15)\n}\n";
    assert_eq!(
        failures("testing", &planted("a/tests/a.rs", kept)),
        [] as [String; 0]
    );
}
