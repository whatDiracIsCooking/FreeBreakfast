//! Six rules of the design docs that a scan of the Rust sources holds,
//! each failing with the file and line of what breaks it:
//!
//! - **Nothing between the detection site and `main` logs an error**
//!   (`docs/diagnostics.md`, "The one boundary", "`Drop` cannot fail"):
//!   every line logged at error or critical is in [`ERROR_LOGS`], which
//!   names the boundary, the destroys that cannot fail, and the abort tier,
//!   each with its count and its reason.
//! - **Rust never learns the warp width** (`docs/gpu_layer.md`, "Launch
//!   shape and dispatch"): no Rust source names it or a launch shape, in an
//!   identifier or in a string it passes on ([`LAUNCH_SHAPE`]).
//! - **`Allocation` is a value only at admission** (`docs/diagnostics.md`,
//!   "Allocation is a planning-time error"): an `Allocation` error is made
//!   only where [`ALLOCATIONS`] says.
//! - **A scope is bound to a name** (`docs/diagnostics.md`, "Scopes"):
//!   no `let _ = scope!(…)`, which drops the guard at once and times
//!   nothing; the guard's `#[must_use]` sees a bare `scope!(…);` but not
//!   this ([`wildcard_scopes`]).
//! - **Only `scope!` opens a scope or a range** (`docs/diagnostics.md`,
//!   "Scopes"): `Scope::new` and `Range::push` are named only in the two
//!   files that define them ([`GUARD_FILES`]), the macro's body included;
//!   a direct call gets past the wildcard scan ([`guard_constructors`]).
//! - **Ranges are push/pop only** (`docs/diagnostics.md`, "Scopes"): no
//!   source names the id form, `wwr_tx_range_start` or `wwr_tx_range_stop`.
//!
//! Every member's `.rs` is read, and the two at the workspace's top that the
//! `build.rs` files include. Tier 3: it reads files and nothing else.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![forbid(unsafe_code)]

use std::sync::OnceLock;

use fb_doc_check::{
    Source, code_only, is_ident, is_test_path, line_of, test_modules, without_comments, words,
    workspace_root, workspace_sources,
};

/// The places a line is logged at error or critical, as `(file, how many,
/// why)`. A file not listed may log none, and a listed one exactly its
/// count, so a second line in an allowed file is a new site to justify, and
/// an entry that matches nothing fails, so the list only shrinks.
const ERROR_LOGS: &[(&str, usize, &str)] = &[
    (
        "steps/src/main.rs",
        1,
        "the binary's `main`, the one boundary (docs/diagnostics.md, \"The one boundary\")",
    ),
    (
        "core/gpu/src/budget/raw.rs",
        1,
        "a budget buffer's `Drop`, whose free failed (docs/diagnostics.md, \"`Drop` cannot fail\")",
    ),
    (
        "core/gpu/src/device.rs",
        1,
        "`log_destroy`, what a stream's or an event's `Drop` does with a failed destroy (docs/diagnostics.md, \"`Drop` cannot fail\")",
    ),
    (
        "core/host/src/error_handling.rs",
        1,
        "`check_or_abort`, the abort tier, where detection and the process boundary are one call (docs/diagnostics.md, \"Levels\")",
    ),
    (
        "core/host/src/log.rs",
        2,
        "the logger itself: the `critical!` macro and the panic hook (docs/diagnostics.md, \"Panics and profiles\")",
    ),
    (
        "core/host/tests/log.rs",
        4,
        "the logger's own test of each level",
    ),
];

/// Where an `Allocation` error may be made, as `(file, how many, why)`,
/// counted as [`ERROR_LOGS`] is. Test code ([`is_test_path`]'s files and
/// [`test_modules`]) is not read: a test may make one to assert on.
const ALLOCATIONS: &[(&str, usize, &str)] = &[
    (
        "core/gpu/src/budget/ledger.rs",
        1,
        "finish refusing a plan over its caps, the step layer's admission (docs/memory.md, \"Finish\")",
    ),
    (
        "core/host/src/error_handling.rs",
        1,
        "`Error::allocation`, the constructor admission calls",
    ),
    (
        "steps/src/lib.rs",
        1,
        "`run`'s one reading of finish's refusal: under \"mp2_hessian\" a device cap's, to plan again with an unset `[mp2] mem_per_gpu`'s grant lowered; the host cap's refusal of a plan with the MO store is returned with `[scf.response] mo_store_product`, the store's bytes and the cap on its context; under \"ccsd\" a device cap's with `[ccsd] diis_space` and its ring's bytes on its context (docs/diagnostics.md, \"Allocation is a planning-time error\")",
    ),
];

/// The names of a warp width or a launch shape, lowercased with `_`
/// removed, as a substring of an identifier or a word in a string. The
/// width is a configure-time define on the device side (`WWR_WARP_SIZE`,
/// `FJ_WAVEFRONT`, `kWarpSize`, `kFourWarps`), and the block and grid are
/// the wrapper's (CUDA's `blockDim`, `gridDim`, `dim3`, a block's
/// `threads_per_block`, `__launch_bounds__`).
const LAUNCH_SHAPE: &[&str] = &[
    "warpsize",
    "warpwidth",
    "wavefront",
    "fourwarps",
    "blockdim",
    "griddim",
    "dim3",
    "threadsperblock",
    "launchbounds",
];

/// The files that may name `Scope::new` and `Range::push`: the scope,
/// whose `scope!` expands to the one and whose `Scope::new` calls the
/// other, and the range.
const GUARD_FILES: &[&str] = &["core/gpu/src/flow/scope.rs", "core/gpu/src/device/range.rs"];

/// The checks that name what they forbid: this file, and
/// `fb-device-check`'s scan of the C headers for a launch shape.
const CHECKS: &[&str] = &[
    "doc_check/tests/code_rules.rs",
    "device_check/tests/kernel_sources.rs",
];

/// Every member's `.rs`, and the ones at the workspace's top that every
/// `build.rs` includes (`capi_dir.rs`, `kernel_lib.rs`), read once in the
/// process.
fn sources() -> &'static [Source] {
    static SOURCES: OnceLock<Vec<Source>> = OnceLock::new();
    SOURCES.get_or_init(|| {
        let mut out: Vec<Source> = workspace_sources()
            .iter()
            .map(|(p, text)| Source::new(p, text))
            .collect();
        let root = workspace_root();
        for entry in std::fs::read_dir(&root).unwrap() {
            let path = entry.unwrap().path();
            if path.is_file() && path.extension().is_some_and(|x| x == "rs") {
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                out.push(Source::new(&name, &std::fs::read_to_string(&path).unwrap()));
            }
        }
        // At least the budget's ledger, so a walk that found nothing fails.
        assert!(
            out.iter()
                .any(|f| f.path() == "core/gpu/src/budget/ledger.rs"),
            "no sources under {}",
            root.display()
        );
        out
    })
}

/// The first byte after `offset` that is not whitespace.
fn next_char(text: &str, offset: usize) -> Option<(usize, u8)> {
    text.bytes()
        .enumerate()
        .skip(offset)
        .find(|(_, c)| !c.is_ascii_whitespace())
}

/// Whether the identifier before `offset` is `word`.
fn preceded_by(text: &str, offset: usize, word: &str) -> bool {
    text[..offset].trim_end().ends_with(word)
}

/// Each line `code` (from [`code_only`]) logs at error or critical, with
/// its line and the form it takes: `error!`, `critical!`, `log!` at either
/// level, `log_at` at either level, or `gpu_log_error_at`.
fn error_logs(code: &str) -> Vec<(usize, String)> {
    let mut found = Vec::new();
    for (at, word) in words(code) {
        let end = at + word.len();
        let Some((q, next)) = next_char(code, end) else {
            continue;
        };
        let call = next == b'(' && !preceded_by(code, at, "fn");
        // The statement from the call on, for the level it names.
        let rest = &code[q..code[q..].find(';').map_or(code.len(), |e| q + e)];
        let first_arg = rest.split(',').next().unwrap_or("");
        let at_level = |text: &str| {
            words(text)
                .iter()
                .any(|&(_, w)| w == "Error" || w == "Critical")
                && text.contains("Level")
        };
        let form = match word {
            "error" | "critical" if next == b'!' => Some(format!("{word}!")),
            "log" if next == b'!' && at_level(rest) => Some("log! at error".to_owned()),
            "log_at" if call && at_level(first_arg) => Some("log_at at error".to_owned()),
            "gpu_log_error_at" if call => Some("gpu_log_error_at".to_owned()),
            _ => None,
        };
        if let Some(form) = form {
            found.push((line_of(code, at), form));
        }
    }
    found
}

/// Each name of a warp width or a launch shape in `text` (from
/// [`without_comments`]), with its line.
fn launch_shape_names(text: &str) -> Vec<(usize, String)> {
    words(text)
        .into_iter()
        .filter(|(_, w)| {
            let key = w.to_ascii_lowercase().replace('_', "");
            LAUNCH_SHAPE.iter().any(|n| key.contains(n))
        })
        .map(|(at, w)| (line_of(text, at), w.to_owned()))
        .collect()
}

/// `code` with every test module ([`test_modules`]) blanked, newlines kept.
fn without_test_modules(code: &str) -> String {
    let mut out = code.to_owned().into_bytes();
    for (from, to) in test_modules(code) {
        for c in &mut out[from..to] {
            if *c != b'\n' {
                *c = b' ';
            }
        }
    }
    String::from_utf8(out).unwrap_or_default()
}

/// Each `Allocation` error `code` (from [`code_only`], test modules removed)
/// makes, as `(offset, line)`: `Error::allocation` or `ErrorKind::Allocation`.
fn allocations(code: &str) -> Vec<(usize, usize)> {
    let mut found = Vec::new();
    for pattern in ["ErrorKind::Allocation", "Error::allocation"] {
        let mut from = 0;
        while let Some(at) = code[from..].find(pattern).map(|e| from + e) {
            from = at + pattern.len();
            let bounded = (at == 0 || !is_ident(code.as_bytes()[at - 1]))
                && code.as_bytes().get(from).is_none_or(|&c| !is_ident(c));
            if bounded {
                found.push((at, line_of(code, at)));
            }
        }
    }
    found.sort_unstable();
    found
}

/// The failures of `hits`, a file's count of something, against `allowed`,
/// each `(file, count, why)`: a file not listed with any hit, a listed one
/// whose count differs, and an entry whose file has none.
fn against(
    rule: &str,
    hits: &[(String, usize, String)],
    allowed: &[(&str, usize, &str)],
) -> Vec<String> {
    let mut failures = Vec::new();
    let mut files: Vec<&str> = hits.iter().map(|(f, _, _)| f.as_str()).collect();
    files.dedup();
    for file in &files {
        let here: Vec<&(String, usize, String)> =
            hits.iter().filter(|(f, _, _)| f == file).collect();
        let lines = here
            .iter()
            .map(|(f, l, what)| format!("  {f}:{l}: {what}"))
            .collect::<Vec<_>>()
            .join("\n");
        match allowed.iter().find(|(f, _, _)| f == file) {
            None => failures.push(format!("{rule}, and {file} is not allowed any:\n{lines}")),
            Some((_, n, why)) if *n != here.len() => failures.push(format!(
                "{rule}; {file} is allowed {n} ({why}) and has {}:\n{lines}",
                here.len()
            )),
            Some(_) => {}
        }
    }
    for (file, n, _) in allowed {
        if !files.contains(file) {
            failures.push(format!(
                "{file}: allowed {n} but has none; drop its entry ({rule})"
            ));
        }
    }
    failures
}

/// The line of each `let _ = scope!(…)` in `code` (from [`code_only`]),
/// the macro reached by any path (`scope!`, `fb_core_gpu::scope!`,
/// `crate::scope!`).
fn wildcard_scopes(code: &str) -> Vec<usize> {
    let mut found = Vec::new();
    for (at, word) in words(code) {
        if word != "let" {
            continue;
        }
        let rest = code[at + word.len()..].trim_start();
        let Some(rest) = rest.strip_prefix('_') else {
            continue;
        };
        if rest.bytes().next().is_some_and(is_ident) {
            continue;
        }
        let Some(rest) = rest.trim_start().strip_prefix('=') else {
            continue;
        };
        if rest.starts_with('=') {
            continue;
        }
        let rest = rest.trim_start();
        let path = rest
            .bytes()
            .take_while(|&c| is_ident(c) || c == b':' || c == b'$')
            .count();
        let (path, after) = rest.split_at(path);
        if (path == "scope" || path.ends_with("::scope")) && after.trim_start().starts_with('!') {
            found.push(line_of(code, at));
        }
    }
    found
}

/// Each `Scope::new` and `Range::push` in `code` (from [`code_only`]), as
/// its line and the name, by any path and spacing around the `::`, called
/// or not.
fn guard_constructors(code: &str) -> Vec<(usize, &'static str)> {
    let mut found = Vec::new();
    for (at, word) in words(code) {
        let name = match word {
            "Scope" => "Scope::new",
            "Range" => "Range::push",
            _ => continue,
        };
        let rest = code[at + word.len()..].trim_start();
        let Some(rest) = rest.strip_prefix("::") else {
            continue;
        };
        let rest = rest.trim_start();
        let method = rest.bytes().take_while(|&c| is_ident(c)).count();
        if name.ends_with(&format!("::{}", &rest[..method])) {
            found.push((line_of(code, at), name));
        }
    }
    found
}

fn guard_constructor_failures(files: &[Source]) -> Vec<String> {
    let mut failures = Vec::new();
    for f in files
        .iter()
        .filter(|f| !CHECKS.contains(&f.path()) && !GUARD_FILES.contains(&f.path()))
    {
        let path = f.path();
        for (line, name) in guard_constructors(f.code()) {
            failures.push(format!(
                "{path}:{line}: `{name}`: only `scope!` opens a scope or a range, so its \
                 binding is the one the wildcard scan reads; open one with \
                 `let _scope = scope!(…)` (docs/diagnostics.md, \"Scopes\")"
            ));
        }
    }
    failures
}

fn wildcard_scope_failures(files: &[Source]) -> Vec<String> {
    let mut failures = Vec::new();
    for f in files.iter().filter(|f| !CHECKS.contains(&f.path())) {
        let path = f.path();
        for line in wildcard_scopes(f.code()) {
            failures.push(format!(
                "{path}:{line}: `let _ = scope!(…)` drops the guard at once and times nothing: \
                 bind it to a name, `let _scope = scope!(…)` (docs/diagnostics.md, \"Scopes\")"
            ));
        }
    }
    failures
}

fn error_log_failures(files: &[Source]) -> Vec<String> {
    let hits: Vec<(String, usize, String)> = files
        .iter()
        .filter(|f| !CHECKS.contains(&f.path()))
        .flat_map(|f| {
            error_logs(f.code())
                .into_iter()
                .map(move |(l, what)| (f.path().to_owned(), l, what))
        })
        .collect();
    against(
        "an error is logged once, at the boundary: propagate it as a value and \
         let `main` log it (docs/diagnostics.md, \"The one boundary\")",
        &hits,
        ERROR_LOGS,
    )
}

fn launch_shape_failures(files: &[Source]) -> Vec<String> {
    let mut failures = Vec::new();
    for f in files.iter().filter(|f| !CHECKS.contains(&f.path())) {
        let path = f.path();
        for (line, name) in launch_shape_names(f.uncommented()) {
            failures.push(format!(
                "{path}:{line}: `{name}`: Rust passes dimensions, never a block size, and \
                 never learns the warp width; the wrapper picks the launch shape \
                 (docs/gpu_layer.md, \"Launch shape and dispatch\")"
            ));
        }
    }
    failures
}

fn allocation_failures(files: &[Source]) -> Vec<String> {
    let mut hits = Vec::new();
    for f in files
        .iter()
        .filter(|f| !is_test_path(f.path()) && !CHECKS.contains(&f.path()))
    {
        let code = without_test_modules(f.code());
        for (_, line) in allocations(&code) {
            hits.push((
                f.path().to_owned(),
                line,
                "an `Allocation` error".to_owned(),
            ));
        }
    }
    against(
        "`Allocation` is a value only at admission (docs/diagnostics.md, \
         \"Allocation is a planning-time error\")",
        &hits,
        ALLOCATIONS,
    )
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn nothing_but_the_boundary_logs_an_error() {
    let failures = error_log_failures(sources());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn no_rust_source_names_a_warp_width_or_a_launch_shape() {
    let failures = launch_shape_failures(sources());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn allocation_is_a_value_only_at_admission() {
    let failures = allocation_failures(sources());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn ranges_are_push_and_pop_only() {
    let mut failures = Vec::new();
    for f in sources().iter().filter(|f| !CHECKS.contains(&f.path())) {
        let (path, code) = (f.path(), f.uncommented());
        for (at, word) in words(code) {
            if word == "wwr_tx_range_start" || word == "wwr_tx_range_stop" {
                failures.push(format!(
                    "{path}:{}: `{word}`: a range is push/pop only, wwr_tx_range_push and \
                     wwr_tx_range_pop on one thread (docs/diagnostics.md, \"Scopes\")",
                    line_of(code, at)
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn no_scope_is_bound_to_the_wildcard() {
    let failures = wildcard_scope_failures(sources());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `let _ = scope!` is seen by any path and spacing; a named binding, a
/// `_`-prefixed name, a comparison, another macro, a comment and a string
/// are not.
#[test]
fn the_wildcard_scope_scan_sees_each_form() {
    let src = "\
        let _ = scope!(\"a\");\n\
        let _scope = scope!(\"b\");\n\
        let _=fb_core_gpu::scope!(trace, \"c\");\n\
        let _ = crate::scope! (\"d\");\n\
        let _ = other!(\"e\");\n\
        // let _ = scope!(\"f\");\n\
        let s = \"let _ = scope!(g)\";\n\
        let _ = $crate::scope!(\"h\");\n\
        let _ = telescope!(\"i\");\n";
    assert_eq!(wildcard_scopes(&code_only(src)), [1, 3, 4, 8]);
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn only_scope_opens_a_scope_or_a_range() {
    let failures = guard_constructor_failures(sources());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `Scope::new` and `Range::push` are seen by any path and spacing, called
/// or named; another type's `new` or `push`, another method of theirs, a
/// longer name, a comment and a string are not.
#[test]
fn the_guard_constructor_scan_sees_each_form() {
    let src = "\
        let _ = Scope::new(Level::Debug, \"a\", c\"a\");\n\
        let _ = fb_core_gpu::flow::Scope :: new(level, name, range);\n\
        let _r = fb_core_gpu::device::Range::push(c\"b\");\n\
        let open = Range::push;\n\
        let v = Vec::new();\n\
        stack.push(1);\n\
        let _ = MyScope::new();\n\
        let _ = Scope::newer();\n\
        let d = Range::depth();\n\
        // let _ = Range::push(c\"c\");\n\
        let s = \"Scope::new\";\n\
        $crate::flow::Scope::new(::log::Level::Trace, $name, range)\n";
    assert_eq!(
        guard_constructors(&code_only(src)),
        [
            (1, "Scope::new"),
            (2, "Scope::new"),
            (3, "Range::push"),
            (4, "Range::push"),
            (12, "Scope::new"),
        ]
    );
}

/// The files the guard scan allows exist, so a moved one fails rather
/// than letting every name through.
#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn the_guard_files_exist() {
    let files = sources();
    for file in GUARD_FILES {
        assert!(
            files.iter().any(|f| f.path() == *file),
            "{file}: not a source; GUARD_FILES names it"
        );
    }
}

/// The scan sees every form of an error line, and not a `use`, a comment,
/// a string, a definition, or a lower level.
#[test]
fn the_error_scan_sees_each_form() {
    let src = "\
        use log::error;\n\
        log::error!(\"x\");\n\
        .inspect_err(|e| error!(\"{e}\"))\n\
        critical!(\"y\");\n\
        log::log!(log::Level::Error, \"z\");\n\
        log_at(LogLevel::Error, here, args);\n\
        log::log_at(LogLevel::Critical, here, args);\n\
        gpu_log_error_at(status, here);\n\
        pub fn gpu_log_error_at(code: E) {}\n\
        pub fn log_at(level: LogLevel) {}\n\
        log_at(LogLevel::Warn, here, format_args!(\"Error\"));\n\
        log::warn!(\"error!(no)\");\n\
        // error!(\"in a comment\")\n";
    let got: Vec<(usize, String)> = error_logs(&code_only(src));
    let want: Vec<(usize, String)> = [
        (2, "error!"),
        (3, "error!"),
        (4, "critical!"),
        (5, "log! at error"),
        (6, "log_at at error"),
        (7, "log_at at error"),
        (8, "gpu_log_error_at"),
    ]
    .into_iter()
    .map(|(l, w)| (l, w.to_owned()))
    .collect();
    assert_eq!(got, want);
}

/// A site in an unlisted file, one too many in a listed file, and an entry
/// with nothing left each fail, naming the file and line.
#[test]
fn error_logs_are_held_to_their_counts() {
    let files = vec![
        Source::new("steps/src/main.rs", "log::log_at(LogLevel::Error, o, a);"),
        Source::new(
            "core/gpu/src/budget/raw.rs",
            "error!(\"a\");\nerror!(\"b\");",
        ),
        Source::new(
            "recipes/sys/src/lib.rs",
            "fn f() {\n    log::error!(\"x\");\n}",
        ),
    ];
    let failures = error_log_failures(&files);
    let all = failures.join("\n");
    assert!(
        all.contains(
            "recipes/sys/src/lib.rs is not allowed any:\n  recipes/sys/src/lib.rs:2: error!"
        ),
        "{all}"
    );
    assert!(
        all.contains("core/gpu/src/budget/raw.rs is allowed 1") && all.contains("has 2"),
        "{all}"
    );
    assert!(
        all.contains("core/host/src/log.rs: allowed 2 but has none"),
        "{all}"
    );
    assert!(!all.contains("main.rs"), "{all}");
}

/// The width in an identifier or a string is seen; `WarpWraps`, a
/// `Block` and a comment are not.
#[test]
fn the_launch_shape_scan_sees_names_and_strings() {
    let src = "\
        let n = wwr_sys::WWR_DEV_ATTR_WARP_SIZE;\n\
        cmd.arg(\"-DFJ_WAVEFRONT=64\");\n\
        fn launch(block_dim: u32, threads_per_block: u32) {}\n\
        const K_FOUR_WARPS: u32 = 128;\n\
        // the warp_size is the wrapper's\n\
        let p = \"deps/WarpWraps/src/capi\";\n\
        let b = Block::new(0, table);\n";
    let got: Vec<(usize, String)> = launch_shape_names(&without_comments(src));
    let want: Vec<(usize, String)> = [
        (1, "WWR_DEV_ATTR_WARP_SIZE"),
        (2, "DFJ_WAVEFRONT"),
        (3, "block_dim"),
        (3, "threads_per_block"),
        (4, "K_FOUR_WARPS"),
    ]
    .into_iter()
    .map(|(l, w)| (l, w.to_owned()))
    .collect();
    assert_eq!(got, want);
}

/// An `Allocation` made outside admission fails, one in a test item, a
/// test file or a comparison of a kind read elsewhere does not.
#[test]
fn allocations_outside_admission_fail() {
    let files = vec![
        Source::new(
            "core/host/src/error_handling.rs",
            "Self::at_caller(ErrorKind::Allocation, m)\n\
             #[cfg(test)]\nmod tests {\n    fn t() { Error::allocation(\"m\"); }\n}",
        ),
        Source::new(
            "core/gpu/src/budget/ledger.rs",
            "return Err(Error::allocation(table));",
        ),
        Source::new(
            "steps/src/lib.rs",
            "let refused = error.kind == ErrorKind::Allocation;",
        ),
        Source::new(
            "core/gpu/src/flow/dag.rs",
            "fn f() -> Status {\n    Err(Error::allocation(\"late\"))\n}",
        ),
        Source::new("core/gpu/tests/t.rs", "Err(Error::allocation(\"a test\"))"),
    ];
    let failures = allocation_failures(&files);
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert!(
        failures[0].contains(
            "core/gpu/src/flow/dag.rs is not allowed any:\n  core/gpu/src/flow/dag.rs:2:"
        ),
        "{failures:#?}"
    );
}
