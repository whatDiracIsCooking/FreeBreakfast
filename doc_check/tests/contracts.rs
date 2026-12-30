//! Contracts are written once, and only as contracts (`docs/testing.md`,
//! "Contracts are part of the spec").
//!
//! - **No doc comment restates a contract.** rustdoc renders every
//!   contract, debug (`#[debug_requires]`, `#[debug_ensures]`,
//!   `#[debug_invariant]`) or always-on (`#[requires]`, `#[ensures]`,
//!   `#[invariant]`), as the item's `§ Contracts` section, its message and
//!   its expression
//!   (`docs/documentation.md`, "Code: rustdoc"), so a sentence in the doc
//!   comment saying the same is a second copy that drifts. Two shapes are
//!   refused: the old restating phrase, anywhere in a doc comment, and a doc
//!   comment that holds the message of a contract on its own item.
//! - **A `debug_assert!` is an internal invariant, and says so.** A caller's
//!   precondition is a contract, where rustdoc shows it: a
//!   `#[debug_requires]`, or a `#[requires]` when soundness rests on it; a
//!   safety check on a computed value is an `assert!`, named in `# Panics`.
//!   What is left
//!   for `debug_assert!` (and its `_eq` and `_ne` forms) is a fact of the
//!   function's own making that no caller can break, and each one carries a
//!   `// INVARIANT:` comment directly above it saying why.
//!
//! - **A leading precondition is a `#[requires]`.** In a `pub fn`, an
//!   `assert!`, `assert_eq!`, `assert_ne!` or `if … { panic!(…) }` before
//!   any other statement but a `let` of the parameters, whose condition
//!   names only the parameters and what those `let`s bound, is a plain
//!   condition on the arguments, so it is written where rustdoc shows it,
//!   whatever its message prints: the value checks carry the values. A
//!   `pub fn` whose body is one call to a private function of its file is
//!   followed into it, since that body's checks are the public function's.
//!   A site kept on purpose is listed in `KEPT`, with why.
//!
//! - **A value check is a whole `&&` term of a contract's condition.**
//!   `fb_core`'s `le!`, `lt!`, `eq!` and `fits_i32!` store their
//!   operands when false, for the panic hook to print, so a false one must
//!   end in its contract's panic. Each appears only inside a contract
//!   attribute (any of the six), and there only as the whole condition or a
//!   whole term of a top-level `&&` chain of it, parentheses aside: never
//!   negated (`!le!(…)` stores exactly when the check passes), never under
//!   `||`, in a closure or as an operand, any of which can leave a false
//!   check's values for the thread's next panic.
//!
//! - **A postcondition or an invariant is debug-only, and none is
//!   test-only.** `#[ensures]` and `#[invariant]`, the always-on forms,
//!   are not written: a failure is the function's own bug, and a bound an
//!   `unsafe` block trusts is a `#[requires]` where it is trusted. Nor are
//!   `#[test_requires]`, `#[test_ensures]` or `#[test_invariant]`, which
//!   fire only in their own crate's unit tests (`tests/test_contracts.rs`);
//!   the experiment's probe, `doc_check/src/contract_modes.rs`, is the one
//!   file that writes one (`docs/testing.md`, "Postconditions and
//!   invariants").
//!
//! - **A trait's contract is on a required method, over no tracked
//!   caller.** `#[contract_trait]` renames each method of the trait and
//!   of every `impl` under it to a hidden name, and calls that through a provided wrapper carrying the
//!   contract. An `impl` written without the attribute then lacks the
//!   hidden name of a required method and does not compile (`E0046`), but
//!   one that overrides a provided method's wrapper compiles, skipping its
//!   contract. So in a `#[contract_trait]` trait no method with a contract
//!   has a default body. The wrapper keeps only the method's doc and
//!   contracts, so an implementor's `#[track_caller]` stops at it and its
//!   panic is located at the trait: no method of an `impl` under the
//!   attribute is `#[track_caller]` (`docs/testing.md`, "Postconditions
//!   and invariants").
//!
//! - **A function with a contract is counted by coverage.** The
//!   workspace builds `contracts` from `vendor/contracts/`, a
//!   `[patch.crates-io]` of the root `Cargo.toml`, whose expansion keeps
//!   the original body's braces (published 0.6.11 spans them at the
//!   attribute, and rustc's coverage then counts none of the function) and
//!   spans each check in the expansion's context (`docs/testing.md`,
//!   "Coverage"; `vendor/contracts/README.md`). The patch, the lock's
//!   entry and the two spans are checked here; the count itself is the
//!   coverage run's.
//!
//! clippy's `disallowed_macros` cannot hold the second rule: a
//! `#[debug_requires]` expands to a `debug_assert!` spanned at the
//! contract, so the lint flags every contract in the tree.
//!
//! Every `.rs` under every workspace member (the `members` of
//! `Cargo.toml`) is read, `target/` excluded.

#![forbid(unsafe_code)]

use fb_doc_check::{
    Source, closing, fn_items, is_ident, is_test_path, line_of, string_literals, stripped_sources,
    test_modules, words,
};

/// The phrase every hand-written restatement used, matched
/// case-insensitively.
const RESTATED: &str = "checked in debug build";
/// The comment that marks a `debug_assert!` as an internal invariant.
const INVARIANT: &str = "// INVARIANT:";
/// The attributes rustdoc renders as `§ Contracts`.
const CONTRACTS: [&str; 6] = [
    "debug_requires",
    "debug_ensures",
    "debug_invariant",
    "requires",
    "ensures",
    "invariant",
];
/// `fb_core`'s value checks, which store their operands when false.
const VALUE_CHECKS: [&str; 4] = ["le", "lt", "eq", "fits_i32"];
/// The macros only an internal invariant may use.
const DEBUG_ASSERTS: [&str; 3] = ["debug_assert", "debug_assert_eq", "debug_assert_ne"];

/// Whether a line is a doc comment, outer or inner.
fn doc_line(line: &str) -> Option<&str> {
    let t = line.trim_start();
    t.strip_prefix("///").or_else(|| t.strip_prefix("//!"))
}

/// Lowercase, with every run of whitespace one space.
fn normal(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// The restatements in one file: a doc line with the old phrase, and an
/// item whose doc comment holds one of its own contracts' messages.
fn restated(file: &Source) -> Vec<String> {
    let (path, source) = (file.path(), file.text());
    let lines: Vec<&str> = source.lines().collect();
    let blanked = file.code();
    let code: Vec<&str> = blanked.lines().collect();
    // Where each line starts in `blanked`.
    let starts: Vec<usize> = std::iter::once(0)
        .chain(blanked.match_indices('\n').map(|(j, _)| j + 1))
        .collect();
    let mut failures = Vec::new();
    // The current item's doc text, and its contracts' messages.
    let mut doc = String::new();
    let mut messages: Vec<String> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if let Some(text) = doc_line(line) {
            if text.to_lowercase().contains(RESTATED) {
                failures.push(format!(
                    "{path}:{}: restates a contract (\"{RESTATED}\"); rustdoc renders it",
                    i + 1
                ));
            }
            doc.push(' ');
            doc.push_str(text);
            i += 1;
            continue;
        }
        let t = code.get(i).copied().unwrap_or("").trim_start();
        if let Some(after) = t.strip_prefix("#[") {
            // One attribute, to its closing bracket, which may be lines on.
            let start = i;
            let open = starts[i] + code[i].find('[').unwrap_or(0);
            i = closing(blanked, open + 1).map_or(lines.len(), |close| line_of(blanked, close));
            let attr = lines[start..i].join("\n");
            let name: String = after
                .bytes()
                .take_while(|&c| is_ident(c))
                .map(char::from)
                .collect();
            if CONTRACTS.contains(&name.as_str()) {
                messages.extend(string_literals(&attr).last().cloned());
            }
            continue;
        }
        // A plain comment between attributes (a `// RELEASE:`) is inside
        // the run.
        if line.trim_start().starts_with("//") {
            i += 1;
            continue;
        }
        // The item, or anything else: the run ends here.
        let text = normal(&doc);
        for m in &messages {
            let m = normal(m);
            if !m.is_empty() && text.contains(&m) {
                failures.push(format!(
                    "{path}:{}: the doc comment restates its contract \"{m}\"; rustdoc renders it",
                    i + 1
                ));
            }
        }
        doc.clear();
        messages.clear();
        i += 1;
    }
    failures
}

/// The `debug_assert!`s in one file with no `// INVARIANT:` comment
/// directly above them.
fn unmarked(file: &Source) -> Vec<String> {
    let (path, source) = (file.path(), file.text());
    let lines: Vec<&str> = source.lines().collect();
    let code = file.code();
    let mut failures = Vec::new();
    for (n, line) in code.lines().enumerate() {
        let b = line.as_bytes();
        let mut j = 0;
        while j < b.len() {
            if !is_ident(b[j]) {
                j += 1;
                continue;
            }
            let start = j;
            while j < b.len() && is_ident(b[j]) {
                j += 1;
            }
            let word = &line[start..j];
            let bang = line[j..].trim_start().starts_with('!');
            if !(bang && DEBUG_ASSERTS.contains(&word)) {
                continue;
            }
            let marked = lines[..n]
                .iter()
                .rev()
                .map(|l| l.trim_start())
                .take_while(|l| l.starts_with("//") && doc_line(l).is_none())
                .any(|l| l.starts_with(INVARIANT));
            if !marked {
                failures.push(format!(
                    "{path}:{}: {word}! with no {INVARIANT} comment above it; a caller's \
                     precondition is a #[debug_requires] or, when soundness rests on it, a \
                     #[requires]",
                    n + 1
                ));
            }
        }
    }
    failures
}

/// The byte spans of `code`'s top-level comma-separated parts, each
/// trimmed as `text` reads, an empty part (a trailing comma) dropped. The
/// commas are read from `code` (`code_only`), so one in a string splits
/// nothing, and the trimming from `text`, the same span with its literals
/// kept (`without_comments`), so a part that is all string is not empty.
fn top_level_args(code: &str, text: &str) -> Vec<(usize, usize)> {
    let b = code.as_bytes();
    let mut out = Vec::new();
    let (mut depth, mut from) = (0i32, 0);
    let mut push = |from: usize, to: usize| {
        let part = &text[from..to];
        let lead = part.len() - part.trim_start().len();
        let len = part.trim().len();
        if len > 0 {
            out.push((from + lead, from + lead + len));
        }
    };
    for (j, &c) in b.iter().enumerate() {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            // A closure's `|a, b|` and a generic's `<A, B>` are rare in a
            // condition; a split inside one only makes it unseen.
            b',' if depth == 0 => {
                push(from, j);
                from = j + 1;
            }
            _ => {}
        }
    }
    push(from, b.len());
    out
}

/// The words a condition may hold that are no parameter: keywords and
/// literals.
const CONDITION_WORDS: [&str; 6] = ["as", "true", "false", "self", "Self", "crate"];

/// The leading preconditions the tree keeps as body checks, each
/// `path:function` with why. An entry whose site is gone fails
/// [`a_leading_precondition_is_a_requires`], so the list only shrinks.
const KEPT: &[(&str, &str)] = &[];

/// One leading check at the head of a public function's body that could
/// be a `#[requires]`: `path:function`, and the line it is on.
struct Leading {
    key: String,
    line: usize,
}

/// Whether `cond` names nothing lower-case but `params`: a name after `.`
/// or `::`, a call, a macro, a type, a keyword and an upper-case constant
/// aside.
fn only_params(cond: &str, params: &[&str]) -> bool {
    let cb = cond.as_bytes();
    words(cond).iter().all(|&(j, w)| {
        let before = cond[..j].trim_end();
        let after = cond[j + w.len()..].trim_start();
        params.contains(&w)
            || CONDITION_WORDS.contains(&w)
            || cb[j].is_ascii_uppercase()
            || before.ends_with('.')
            || before.ends_with("::")
            || after.starts_with('(')
            || after.starts_with("::")
            || after.starts_with('!')
            || is_primitive(w)
            || cb[j].is_ascii_digit()
    })
}

/// Whether `body`, a block's inside (`code_only`), is one `panic!` call and
/// nothing else, a trailing `;` aside.
fn only_a_panic(body: &str) -> bool {
    let t = body.trim();
    let Some(after) = t.strip_prefix("panic") else {
        return false;
    };
    let Some(after) = after.trim_start().strip_prefix('!') else {
        return false;
    };
    let after = after.trim_start();
    if !after.starts_with(['(', '[', '{']) {
        return false;
    }
    let open = t.len() - after.len();
    let close = closing(t, open + 1).unwrap_or(t.len());
    matches!(t[close + 1..].trim(), "" | ";")
}

/// One function of a file: its name, whether it is checked as a public
/// function (`pub`, not `pub(crate)`, not `const`), its parameters, and its
/// body's braces, or `None` when it has none.
struct Function<'a> {
    name: &'a str,
    public: bool,
    params: Vec<&'a str>,
    body: Option<(usize, usize)>,
}

/// The functions of one file (`code_only`) outside `skipped`.
fn functions<'a>(code: &'a str, skipped: &[(usize, usize)]) -> Vec<Function<'a>> {
    fn_items(code)
        .into_iter()
        .filter(|f| !skipped.iter().any(|&(s, e)| s <= f.at && f.at < e))
        .map(|f| {
            // `pub fn`, `pub unsafe fn`, …, not `pub(crate)` nor `const`.
            let head = code[..f.at]
                .rfind(['\n', ';', '{', '}', ']'])
                .map_or(0, |p| p + 1);
            let vis: Vec<&str> = code[head..f.at].split_whitespace().collect();
            let list = &code[f.params.0..f.params.1];
            let params = top_level_args(list, list)
                .iter()
                .filter_map(|&(s, e)| {
                    let pat = list[s..e].split(':').next().unwrap_or("");
                    words(pat)
                        .into_iter()
                        .map(|(_, w)| w)
                        .rfind(|w| *w != "mut")
                })
                .collect();
            Function {
                name: f.name,
                public: vis.first() == Some(&"pub") && !vis.contains(&"const"),
                params,
                body: f.body,
            }
        })
        .collect()
}

/// The function a body (`code_only`, inside its braces) delegates to when
/// it is one call and nothing else, `f(…)` or `Self::f(…)`, a trailing `;`
/// aside.
fn sole_call(body: &str) -> Option<&str> {
    let t = body.trim();
    let t = t.strip_prefix("Self::").unwrap_or(t);
    let name_len = t.bytes().take_while(|&c| is_ident(c)).count();
    let (name, rest) = t.split_at(name_len);
    if name.is_empty() || !rest.starts_with('(') {
        return None;
    }
    let close = closing(rest, 1).unwrap_or(rest.len());
    matches!(rest[close + 1..].trim(), "" | ";").then_some(name)
}

/// The name a leading `let` at the head of `rest` binds and the byte length
/// of the statement, its `;` included, when it binds one plain name
/// (`let n`, `let mut n`, `let n: T`) to an expression that names nothing
/// lower-case but `params`, `unsafe` aside ([`only_params`]); not a
/// `let … else`.
fn leading_let<'a>(rest: &'a str, params: &[&str]) -> Option<(&'a str, usize)> {
    let b = rest.as_bytes();
    let (mut depth, mut eq, mut semi) = (0i32, None, None);
    for (j, &c) in b.iter().enumerate() {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'=' if depth == 0
                && eq.is_none()
                && !matches!(b.get(j + 1), Some(b'=' | b'>'))
                && !matches!(b.get(j.wrapping_sub(1)), Some(b'=' | b'!' | b'<' | b'>')) =>
            {
                eq = Some(j);
            }
            b';' if depth == 0 => {
                semi = Some(j);
                break;
            }
            _ => {}
        }
    }
    let (eq, semi) = (eq?, semi?);
    let pat = rest[3..eq].split(':').next().unwrap_or("");
    let pat: Vec<&str> = pat.split_whitespace().filter(|w| *w != "mut").collect();
    let [name] = pat[..] else {
        return None;
    };
    let expr = &rest[eq + 1..semi];
    let has_else = words(expr).iter().any(|(_, w)| *w == "else");
    let mut names = params.to_vec();
    names.push("unsafe");
    let ok = name.bytes().all(is_ident) && !has_else && only_params(expr, &names);
    ok.then_some((name, semi + 1))
}

/// The leading preconditions of one file's public functions: each check in
/// the run that opens a `pub fn`'s body whose condition names nothing
/// lower-case but the function's parameters ([`only_params`]), and the
/// names the run has bound. A check is an `assert!`, `assert_eq!` or
/// `assert_ne!`, whatever its message, or an `if <condition> { panic!(…) }`
/// with no `else`; a `let` of one name to an expression of those names
/// ([`leading_let`]) is passed over, its name joining them; the run ends at
/// the first statement that is none of these. A `pub fn` whose body is one
/// call to another function of the file ([`sole_call`]) is followed into
/// it: that body's run is the public function's, under the callee's name,
/// so a private helper two public functions share holds their contracts no
/// less. Test files and `#[cfg(test)]` modules are skipped, and so is a
/// `const fn`, which `#[requires]` cannot carry.
#[expect(
    clippy::too_many_lines,
    reason = "one scan of a body's opening run, whose every arm advances the same position"
)]
fn leading_preconditions(file: &Source) -> Vec<Leading> {
    let path = file.path();
    if is_test_path(path) {
        return Vec::new();
    }
    let code = file.code();
    let b = code.as_bytes();
    let skipped = test_modules(code);
    let fns = functions(code, &skipped);
    let mut scanned: Vec<usize> = Vec::new();
    for (k, f) in fns.iter().enumerate() {
        if !f.public {
            continue;
        }
        scanned.push(k);
        let Some((open, end)) = f.body else {
            continue;
        };
        if let Some(callee) = sole_call(&code[open + 1..end])
            && let Some(c) = fns.iter().position(|g| g.name == callee && !g.public)
        {
            scanned.push(c);
        }
    }
    scanned.sort_unstable();
    scanned.dedup();
    let mut out = Vec::new();
    for k in scanned {
        let f = &fns[k];
        let Some((open, end)) = f.body else {
            continue;
        };
        let name = f.name;
        let mut params = f.params.clone();
        // The run of checks that opens the body.
        let mut i = open + 1;
        loop {
            let t = &code[i..end];
            i += t.len() - t.trim_start().len();
            let rest = &code[i..end];
            let line = code[..i].matches('\n').count() + 1;
            let starts_word = |w: &str| {
                rest.starts_with(w)
                    && !rest[w.len()..].starts_with(|c: char| c.is_alphanumeric() || c == '_')
            };
            if starts_word("let") {
                let Some((bound, len)) = leading_let(rest, &params) else {
                    break;
                };
                params.push(bound);
                i += len;
                continue;
            }
            if starts_word("if") {
                // `if <cond> { panic!(…) }`, the condition up to the first
                // brace outside brackets.
                let mut depth = 0i32;
                let mut brace = None;
                for (j, &c) in b.iter().enumerate().take(end).skip(i + 2) {
                    match c {
                        b'(' | b'[' => depth += 1,
                        b')' | b']' => depth -= 1,
                        b'{' if depth == 0 => {
                            brace = Some(j);
                            break;
                        }
                        _ => {}
                    }
                }
                let Some(brace) = brace else {
                    break;
                };
                let cond = &code[i + 2..brace];
                let shut = closing(code, brace + 1).unwrap_or(b.len());
                let tail = code[shut + 1..end].trim_start();
                let guard = !cond.trim_start().starts_with("let ")
                    && only_a_panic(&code[brace + 1..shut])
                    && !(tail.starts_with("else")
                        && !tail[4..].starts_with(|c: char| c.is_alphanumeric() || c == '_'));
                if !guard {
                    break;
                }
                if only_params(cond, &params) {
                    out.push(Leading {
                        key: format!("{path}:{name}"),
                        line,
                    });
                }
                i = shut + 1;
                continue;
            }
            let mac = ["assert_eq", "assert_ne", "assert"]
                .into_iter()
                .find(|m| rest.starts_with(m) && rest[m.len()..].trim_start().starts_with('!'));
            let Some(mac) = mac else {
                break;
            };
            let bang = i + rest.find('!').unwrap_or(0);
            let Some(p) = code[bang..end].find(['(', '[', '{']).map(|j| bang + j) else {
                break;
            };
            let q = closing(code, p + 1).unwrap_or(b.len());
            let n_cond = if mac == "assert" { 1 } else { 2 };
            let inside = &code[p + 1..q];
            let cond = top_level_args(inside, inside)
                .iter()
                .take(n_cond)
                .map(|&(s, e)| &inside[s..e])
                .collect::<Vec<_>>()
                .join(" ");
            if only_params(&cond, &params) {
                out.push(Leading {
                    key: format!("{path}:{name}"),
                    line,
                });
            }
            i = q + 1;
            if code[i..end].trim_start().starts_with(';') {
                i += code[i..end].find(';').unwrap_or(0) + 1;
            } else {
                break;
            }
        }
    }
    out
}

/// Whether `w` is a primitive type's name, as in `u32::MAX` or `as usize`.
fn is_primitive(w: &str) -> bool {
    matches!(
        w,
        "u8" | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "f32"
            | "f64"
            | "bool"
            | "char"
    )
}

/// The failures of the leading-precondition rule over `found`: every
/// leading precondition not `kept`, and every `kept` entry with no site.
fn leading_failures(found: &[Leading], kept: &[(&str, &str)]) -> Vec<String> {
    let mut failures: Vec<String> = found
        .iter()
        .filter(|l| !kept.iter().any(|&(k, _)| k == l.key))
        .map(|l| {
            let (path, name) = l.key.rsplit_once(':').unwrap_or((&l.key, ""));
            format!(
                "{path}:{}: {name} opens with a check on its arguments; write it as #[requires]",
                l.line
            )
        })
        .collect();
    failures.extend(
        kept.iter()
            .filter(|&&(k, _)| !found.iter().any(|l| l.key == k))
            .map(|(k, _)| format!("{k}: kept, but no leading precondition is there; drop it")),
    );
    failures
}

/// The byte spans of the value-check calls in `code` (`code_only`), each
/// from its name to its closing bracket: a [`VALUE_CHECKS`] name, not after
/// `.`, then `!` (not `!=`), then a bracket.
fn value_checks(code: &str) -> Vec<(usize, usize)> {
    let b = code.as_bytes();
    let mut out = Vec::new();
    for (at, w) in words(code) {
        if !VALUE_CHECKS.contains(&w) || code[..at].trim_end().ends_with('.') {
            continue;
        }
        let rest = &code[at + w.len()..];
        let Some(after) = rest.trim_start().strip_prefix('!') else {
            continue;
        };
        if !after.trim_start().starts_with(['(', '[', '{']) {
            continue;
        }
        let open = code.len() - after.trim_start().len();
        out.push((at, closing(code, open + 1).unwrap_or(b.len()) + 1));
    }
    out
}

/// The contract attributes of `file`, each as the byte span of its
/// argument list in its code, inside the parentheses.
fn contract_args(file: &Source) -> Vec<(usize, usize)> {
    let code = file.code();
    let b = code.as_bytes();
    file.attributes()
        .iter()
        .filter(|a| CONTRACTS.contains(&a.name.as_str()))
        .filter_map(|a| {
            let open = a.start + code[a.start..a.end].find('(')?;
            Some((open + 1, closing(code, open + 1).unwrap_or(b.len())))
        })
        .collect()
}

/// The value checks of one file outside every contract attribute.
fn misplaced_value_checks(file: &Source) -> Vec<String> {
    let (path, code) = (file.path(), file.code());
    let contracts = contract_args(file);
    value_checks(code)
        .into_iter()
        .filter(|&(s, e)| !contracts.iter().any(|&(cs, ce)| cs <= s && e <= ce))
        .map(|(s, e)| {
            format!(
                "{path}:{}: {} outside a contract attribute; a false check stores its values \
                 for this thread's next panic, so it is written only in a contract's condition",
                line_of(code, s),
                &code[s..e]
            )
        })
        .collect()
}

/// `(from, to)` with whitespace and every pair of parentheses enclosing the
/// whole of it trimmed off, in `code`.
fn bare(code: &str, (mut from, mut to): (usize, usize)) -> (usize, usize) {
    loop {
        let part = &code[from..to];
        from += part.len() - part.trim_start().len();
        to = from + part.trim().len();
        if to > from && code.as_bytes()[from] == b'(' && closing(code, from + 1) == Some(to - 1) {
            from += 1;
            to -= 1;
        } else {
            return (from, to);
        }
    }
}

/// The top-level `&&` terms of `code[from..to]`, as byte spans of `code`,
/// each [`bare`].
fn and_terms(code: &str, from: usize, to: usize) -> Vec<(usize, usize)> {
    let b = code.as_bytes();
    let mut out = Vec::new();
    let (mut depth, mut start) = (0i32, from);
    let mut j = from;
    while j < to {
        match b[j] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'&' if depth == 0 && b.get(j + 1) == Some(&b'&') => {
                out.push(bare(code, (start, j)));
                start = j + 2;
                j += 1;
            }
            _ => {}
        }
        j += 1;
    }
    out.push(bare(code, (start, to)));
    out
}

/// The value checks of one file's contracts that are not a whole `&&` term
/// of their condition: negated, under `||`, in a closure, an operand.
fn buried_value_checks(file: &Source) -> Vec<String> {
    let (path, code) = (file.path(), file.code());
    let checks = value_checks(code);
    let mut failures = Vec::new();
    for (from, to) in contract_args(file) {
        let inside = &code[from..to];
        for (s, e) in top_level_args(inside, inside) {
            let (s, e) = (from + s, from + e);
            // A nested term may be a parenthesised chain of its own.
            let mut terms = and_terms(code, s, e);
            let mut k = 0;
            while k < terms.len() {
                let (ts, te) = terms[k];
                let inner = and_terms(code, ts, te);
                if inner.len() > 1 {
                    terms.extend(inner);
                }
                k += 1;
            }
            for &(cs, ce) in checks.iter().filter(|&&(cs, ce)| s <= cs && ce <= e) {
                if !terms.contains(&(cs, ce)) {
                    failures.push(format!(
                        "{path}:{}: {} is not a whole && term of its condition; negated, under \
                         ||, in a closure or as an operand, a false check can leave its values \
                         for this thread's next panic",
                        line_of(code, cs),
                        &code[cs..ce]
                    ));
                }
            }
        }
    }
    failures
}

// ------------------------------------------- postconditions and invariants

/// The `contracts` crate's test-only attributes, which the tree does not
/// write.
const TEST_ONLY: [&str; 3] = ["test_requires", "test_ensures", "test_invariant"];
/// The always-on postcondition and invariant, which the tree does not write.
const ALWAYS_ON_PROMISES: [&str; 2] = ["ensures", "invariant"];
/// The one file that writes a test-only contract: the experiment's probe.
const PROBE: &str = "doc_check/src/contract_modes.rs";

/// The last segment of an attribute's path, `test_ensures` for
/// `#[contracts::test_ensures(…)]`, read from the code of `[start, end)`.
fn leaf(code: &str, start: usize, end: usize) -> String {
    let text = &code[start..end];
    let open = text.find('[').map_or(0, |j| j + 1);
    let path: String = text[open..]
        .chars()
        .take_while(|&c| c != '(' && c != ']' && c != '=')
        .filter(|c| !c.is_whitespace())
        .collect();
    path.rsplit("::").next().unwrap_or("").to_owned()
}

/// Every attribute of one file whose path ends in one of `names`, as a
/// failure saying `why`.
fn attributes_named(file: &Source, names: &[&str], why: &str) -> Vec<String> {
    let (path, code) = (file.path(), file.code());
    file.attributes()
        .iter()
        .filter_map(|a| {
            let name = leaf(code, a.start, a.end);
            names
                .contains(&name.as_str())
                .then(|| format!("{path}:{}: #[{name}]: {why}", a.line))
        })
        .collect()
}

/// Why a `test_*` contract is refused.
const TEST_ONLY_WHY: &str = "a test-only contract fires only in its own crate's unit tests \
                             (tests/test_contracts.rs); write a debug_* one";
/// Why an always-on postcondition or invariant is refused.
const ALWAYS_ON_WHY: &str = "a postcondition or an invariant is debug-only; a bound an unsafe \
                             block trusts is a #[requires] where it is trusted";

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn no_contract_is_test_only() {
    let sources = stripped_sources();
    let probe = sources.iter().find(|f| f.path() == PROBE);
    assert!(
        probe.is_some_and(|f| !attributes_named(f, &TEST_ONLY, "").is_empty()),
        "{PROBE} no longer holds the experiment's #[test_ensures]; drop PROBE"
    );
    let failures: Vec<String> = sources
        .iter()
        .filter(|f| f.path() != PROBE)
        .flat_map(|f| attributes_named(f, &TEST_ONLY, TEST_ONLY_WHY))
        .collect();
    assert!(
        failures.is_empty(),
        "{} test-only contract(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn no_postcondition_or_invariant_is_always_on() {
    let failures: Vec<String> = stripped_sources()
        .iter()
        .flat_map(|f| attributes_named(f, &ALWAYS_ON_PROMISES, ALWAYS_ON_WHY))
        .collect();
    assert!(
        failures.is_empty(),
        "{} always-on postcondition(s) or invariant(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_test_only_or_always_on_promise_is_found_by_its_path() {
    let src = concat!(
        "#[test_ensures(ret > 0, \"a\")]\nfn a() -> u32 { 1 }\n",
        "#[contracts::test_requires(n > 0)]\nfn b(n: u32) {}\n",
        "#[ensures(ret > 0)]\nfn c() -> u32 { 1 }\n",
        "#[contracts :: invariant(self.n > 0)]\nimpl S {}\n",
        "#[debug_ensures(ret > 0, \"ensures\")]\nfn d() -> u32 { 1 }\n",
        "#[debug_invariant(self.n > 0)]\nimpl T {}\n",
        "// #[ensures(x)]\nconst S: &str = \"#[test_invariant(x)]\";\n",
    );
    let test_only = attributes_named(&Source::new("a.rs", src), &TEST_ONLY, "");
    assert_eq!(test_only.len(), 2, "{test_only:#?}");
    assert!(
        test_only[1].starts_with("a.rs:3: #[test_requires]"),
        "{test_only:#?}"
    );
    let always = attributes_named(&Source::new("a.rs", src), &ALWAYS_ON_PROMISES, "");
    assert_eq!(always.len(), 2, "{always:#?}");
    assert!(always[1].starts_with("a.rs:7: #[invariant]"), "{always:#?}");
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn a_value_check_is_only_in_a_contract() {
    let failures: Vec<String> = stripped_sources()
        .iter()
        .flat_map(misplaced_value_checks)
        .collect();
    assert!(
        failures.is_empty(),
        "{} value check(s) outside a contract:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_value_check_outside_a_contract_is_found() {
    let src = concat!(
        "#[requires(le!(count, data.len()), \"count is within data\")]\n",
        "#[debug_ensures(fb_core::lt!(ret, n) && eq ! (a, b))]\n",
        "fn f(count: usize, data: &[f64]) {\n",
        "    let ok = le!(count, data.len());\n",
        "    assert!(fits_i32![count.checked_mul(count)], \"fits\");\n",
        "    if a.le != b || x.eq(y) || lt!{a, b} {}\n",
        "    // le!(a, b)\n",
        "    let s = \"eq!(a, b)\";\n",
        "}\n",
        "macro_rules! le { ($a:expr) => {}; }\n",
    );
    let f = misplaced_value_checks(&Source::new("a.rs", src));
    assert_eq!(f.len(), 3, "{f:#?}");
    assert!(
        f[0].starts_with("a.rs:4: le!(count, data.len()) outside"),
        "{f:#?}"
    );
    assert!(f[1].starts_with("a.rs:5: fits_i32!"), "{f:#?}");
    assert!(f[2].starts_with("a.rs:6: lt!{a, b}"), "{f:#?}");
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn a_value_check_is_a_whole_term_of_its_condition() {
    let sources = stripped_sources();
    // `core/host/tests/panic_hook.rs` trips one of each, so the scan sees some.
    let seen: usize = sources.iter().map(|f| value_checks(f.code()).len()).sum();
    assert!(seen >= 4, "only {seen} value checks found");
    let failures: Vec<String> = sources.iter().flat_map(buried_value_checks).collect();
    assert!(
        failures.is_empty(),
        "{} value check(s) not a whole && term:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_negated_or_buried_value_check_is_found() {
    let src = concat!(
        "#[requires(le!(a, b), \"whole\")]\n",
        "#[requires(n > 0 && (lt!(i, n)) && (eq!(a, b) && fits_i32!(n.checked_mul(n))))]\n",
        "#[requires(n > 0, eq!(a, b), \"one assertion each\")]\n",
        "#[requires(le!(a, if x && y { 1 } else { 2 }))]\n",
        "#[requires(!le!(a, b), \"negated\")]\n",
        "#[requires(! (lt!(a, b)), \"negated in parentheses\")]\n",
        "#[debug_requires(le!(a, b) || c, \"or\")]\n",
        "#[ensures(xs.iter().all(|x| eq!(*x, ret)), \"in a closure\")]\n",
        "#[invariant(lt!(a, b) == c, \"an operand\")]\n",
        "fn f() {}\n",
    );
    let f = buried_value_checks(&Source::new("a.rs", src));
    let lines: Vec<&str> = f.iter().map(|m| m.split(':').nth(1).unwrap()).collect();
    assert_eq!(lines, ["5", "6", "7", "8", "9"], "{f:#?}");
    assert!(
        f[0].starts_with("a.rs:5: le!(a, b) is not a whole && term"),
        "{f:#?}"
    );
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn a_leading_precondition_is_a_requires() {
    let found: Vec<Leading> = stripped_sources()
        .iter()
        .flat_map(leading_preconditions)
        .collect();
    let failures = leading_failures(&found, KEPT);
    assert!(
        failures.is_empty(),
        "{} leading precondition(s) to write as #[requires]:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_leading_precondition_is_judged_by_its_place_and_its_names() {
    let src = concat!(
        "pub fn a(n: usize, x: &[f64]) {\n",
        "    assert!(x.len() >= n, \"x holds n\");\n",
        "    assert_eq!(n % 2, 0);\n",
        "    let m = n;\n",
        "    assert!(m > 0, \"a let of the arguments is passed over\");\n",
        "}\n",
        "pub fn b(count: usize, data: &[f64]) {\n",
        "    assert!(count <= data.len(), \"count is {count}, data {}\", data.len());\n",
        "    assert!(count < u32::MAX as usize && count < LIMIT && ok(count), \"fits, {{}}\");\n",
        "}\n",
        "fn private(n: usize) { assert!(n > 0, \"n\"); }\n",
        "pub(crate) fn scoped(n: usize) { assert!(n > 0, \"n\"); }\n",
        "pub fn c(&self, n: usize) { assert!(self.len > n && local > 0, \"names a local\"); }\n",
        "pub fn d(mut n: usize) { assert!(n > 0, \"n\") }\n",
        "pub fn e(n: usize, m: usize) {\n",
        "    if n > i32::MAX as usize {\n        panic!(\"n is {n}\");\n    }\n",
        "    assert_ne!(m, 0, \"m\");\n",
        "    if m > n { panic!(\"m\") } else { return; }\n",
        "    assert!(n > 0);\n",
        "}\n",
        "pub fn g(n: usize) {\n",
        "    if n > 0 { log(n); }\n",
        "    assert!(n > 0);\n",
        "}\n",
        "pub fn h(n: usize) {\n",
        "    if let Some(k) = n.checked_mul(n) { panic!(\"k\") }\n",
        "    if local > n { panic!(\"names a local\") }\n",
        "    assert!(n > 0);\n",
        "}\n",
        "pub const fn k(n: usize) { assert!(n > 0, \"const\"); }\n",
        "#[cfg(test)]\nmod tests {\n    pub fn t(n: usize) { assert!(n > 0, \"n\"); }\n}\n",
    );
    let found = leading_preconditions(&Source::new("a/src/lib.rs", src));
    let got: Vec<(String, usize)> = found.iter().map(|l| (l.key.clone(), l.line)).collect();
    let key = |f: &str| format!("a/src/lib.rs:{f}");
    let want = [
        (key("a"), 2),
        (key("a"), 3),
        (key("a"), 5),
        (key("b"), 8),
        (key("b"), 9),
        (key("d"), 14),
        (key("e"), 16),
        (key("e"), 19),
    ];
    assert_eq!(got, want);
    assert!(leading_preconditions(&Source::new("a/tests/t.rs", src)).is_empty());
    assert!(
        leading_preconditions(&Source::new("a/src/x.rs", &format!("#![cfg(test)]\n{src}")))
            .is_empty()
    );
}

#[test]
fn a_public_function_is_followed_into_the_private_body_it_calls() {
    let src = concat!(
        "pub fn a(n: usize, w: &[u8]) -> u32 { body(n, w) }\n",
        "pub fn b(n: usize, w: &[u8]) -> u32 { Self::body(n, w); }\n",
        "fn body(n: usize, w: &[u8]) -> u32 {\n",
        "    let m = count(n);\n",
        "    let need = unsafe { query(m) };\n",
        "    assert!(w.len() >= need, \"short\");\n",
        "    let Ok(k) = u32::try_from(n) else { panic!(\"k\") };\n",
        "    assert!(k > 0);\n",
        "}\n",
        "pub fn c(n: usize) { log(n); helper(n) }\n",
        "fn helper(n: usize) { assert!(n > 0); }\n",
        "fn unused(n: usize) { assert!(n > 0); }\n",
        "pub fn d(n: usize) { let x = local + n; assert!(x > 0); }\n",
    );
    let found = leading_preconditions(&Source::new("a/src/lib.rs", src));
    let got: Vec<(String, usize)> = found.iter().map(|l| (l.key.clone(), l.line)).collect();
    // `body` once, though two public functions call it; past the `let … else`
    // the run has ended; `helper` is called after a statement, `unused` by
    // none, and `x` is bound from a local.
    assert_eq!(got, [("a/src/lib.rs:body".to_owned(), 6)]);
}

#[test]
fn each_shape_of_leading_precondition_fails() {
    // One function per shape the check widened to: an interpolated
    // message, `assert_eq!`, and an `if … { panic!() }` guard.
    let shapes = [
        (
            "interpolated",
            "pub fn f(n: usize, x: &[f64]) { assert!(n <= x.len(), \"n is {n}\"); }\n",
        ),
        (
            "assert_eq",
            "pub fn f(n: usize, x: &[f64]) { assert_eq!(x.len(), n); }\n",
        ),
        (
            "panic guard",
            "pub fn f(n: usize) { if n > LIMIT { panic!(\"n is {}\", n); } }\n",
        ),
    ];
    for (shape, src) in shapes {
        let f = leading_failures(
            &leading_preconditions(&Source::new("a/src/lib.rs", src)),
            &[],
        );
        assert_eq!(f.len(), 1, "{shape}: {f:#?}");
        assert_eq!(
            f[0], "a/src/lib.rs:1: f opens with a check on its arguments; write it as #[requires]",
            "{shape}"
        );
    }
}

#[test]
fn a_kept_entry_silences_its_site_and_fails_without_one() {
    let src = "pub fn f(n: usize) { assert_eq!(n, 1); }\n";
    let found = leading_preconditions(&Source::new("a/src/lib.rs", src));
    let kept = [("a/src/lib.rs:f", "a reason")];
    assert_eq!(leading_failures(&found, &kept), Vec::<String>::new());
    let stale = [
        ("a/src/lib.rs:f", "a reason"),
        ("a/src/lib.rs:gone", "a reason"),
    ];
    assert_eq!(
        leading_failures(&found, &stale),
        ["a/src/lib.rs:gone: kept, but no leading precondition is there; drop it"]
    );
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn no_doc_comment_restates_a_contract() {
    let sources = stripped_sources();
    assert!(sources.len() > 50, "only {} sources found", sources.len());
    let failures: Vec<String> = sources.iter().flat_map(restated).collect();
    assert!(
        failures.is_empty(),
        "{} restated contract(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn every_debug_assert_is_a_marked_invariant() {
    let failures: Vec<String> = stripped_sources().iter().flat_map(unmarked).collect();
    assert!(
        failures.is_empty(),
        "{} debug_assert(s) not marked as invariants:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_restatement_is_found_by_its_phrase_or_its_message() {
    let phrase = format!("/// Requires, {RESTATED}s: n is at least 1.\nfn f() {{}}\n");
    assert_eq!(restated(&Source::new("a.rs", &phrase)).len(), 1);

    let message = "/// Lay out a matrix of\n/// at least one row.\n#[must_use]\n\
                   #[debug_requires(\n    n > 0,\n    \"a matrix of at least one row\"\n)]\n\
                   pub fn f(n: usize) {}\n";
    let f = restated(&Source::new("a.rs", message));
    assert_eq!(f.len(), 1, "{f:#?}");
    assert!(f[0].starts_with("a.rs:8:"), "{f:#?}");

    // A plain comment between the contracts does not end the run.
    let commented = "/// Needs one row.\n#[debug_requires(m > 0, \"one column\")]\n\
                     // RELEASE: the launcher refuses it.\n#[debug_requires(n > 0, \"one row\")]\n\
                     pub fn f(m: usize, n: usize) {}\n";
    assert_eq!(restated(&Source::new("a.rs", commented)).len(), 1);

    // Another item's message, and a contract with no doc, are not restated.
    let clean = "/// A matrix of at least one row.\nfn g() {}\n\n/// Other.\n\
                 #[debug_requires(n > 0, \"a matrix of at least one row\")]\nfn f(n: usize) {}\n\
                 #[debug_requires(n > 0, \"other\")]\nfn h(n: usize) {}\n";
    assert_eq!(restated(&Source::new("a.rs", clean)), Vec::<String>::new());
}

#[test]
fn a_restated_postcondition_is_found() {
    // A postcondition is rendered as a precondition is, so its doc comment
    // restating it fails the same way, `old(…)` and `ret` aside.
    let ensures = "/// Stage the records; the runs tile\n/// the records.\n\
                   #[debug_ensures(\n    tiles(&ret, old(records.len())),\n    \
                   \"the runs tile the records\"\n)]\npub fn stage(records: &[u32]) -> Runs {}\n";
    let f = restated(&Source::new("a.rs", ensures));
    assert_eq!(f.len(), 1, "{f:#?}");
    assert!(f[0].starts_with("a.rs:7:"), "{f:#?}");
    assert!(f[0].contains("the runs tile the records"), "{f:#?}");

    let invariant = "/// Every tenant is inside the charge.\n\
                     #[debug_invariant(self.inside(), \"every tenant is inside the charge\")]\n\
                     impl Ledger {}\n";
    assert_eq!(restated(&Source::new("a.rs", invariant)).len(), 1);

    let clean = "/// Stage the records.\n\
                 #[debug_ensures(tiles(&ret), \"the runs tile the records\")]\n\
                 pub fn stage(records: &[u32]) -> Runs {}\n";
    assert_eq!(restated(&Source::new("a.rs", clean)), Vec::<String>::new());
}

#[test]
fn a_debug_assert_needs_the_marker_directly_above() {
    let marked = "fn f() {\n    // INVARIANT: ranks only grow.\n    // More.\n    debug_assert!(a < b);\n}\n";
    assert_eq!(unmarked(&Source::new("a.rs", marked)), Vec::<String>::new());
    let bare = "fn f() {\n    debug_assert_eq!(a, b);\n    debug_assert_ne !(a, b);\n}\n";
    assert_eq!(unmarked(&Source::new("a.rs", bare)).len(), 2);
    let gap = "// INVARIANT: too far.\nlet x = 1;\ndebug_assert!(x == 1);\n";
    assert_eq!(unmarked(&Source::new("a.rs", gap)).len(), 1);
    // In a comment, a string, or as a cfg name, it is no call.
    let not_calls =
        "// debug_assert!(x)\nlet s = \"debug_assert!(x)\";\n#[cfg(debug_assertions)]\nfn f() {}\n";
    assert_eq!(
        unmarked(&Source::new("a.rs", not_calls)),
        Vec::<String>::new()
    );
}

/// The body of each item under a `#[contract_trait]` in `code`
/// ([`code_only`]), from its `{` to its `}`, and whether the item is the
/// trait (not an `impl` of it).
fn contract_trait_items(code: &str, attrs: &[fb_doc_check::Attr]) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::new();
    for a in attrs
        .iter()
        .filter(|a| leaf(code, a.start, a.end) == "contract_trait")
    {
        // The item under it, past any further attributes.
        let mut rest = a.end;
        for b in attrs.iter().filter(|b| b.start >= a.end) {
            if !code[rest..b.start].trim().is_empty() {
                break;
            }
            rest = b.end;
        }
        let Some(open) = code[rest..].find('{').map(|j| rest + j) else {
            continue;
        };
        let head = words(&code[rest..open]);
        let is_trait = !head.iter().any(|(_, w)| *w == "impl");
        if is_trait && !head.iter().any(|(_, w)| *w == "trait") {
            continue;
        }
        let close = closing(code, open + 1).unwrap_or(code.len());
        out.push((open, close, is_trait));
    }
    out
}

/// Each method of a `#[contract_trait]` trait in one file that carries a
/// contract and a default body, and each `#[track_caller]` in an `impl`
/// under the attribute, as a failure.
fn trait_contract_failures(file: &Source) -> Vec<String> {
    let (path, code) = (file.path(), file.code());
    let attrs = file.attributes();
    let fns = fn_items(code);
    let mut out = Vec::new();
    for (open, close, is_trait) in contract_trait_items(code, attrs) {
        let inside = attrs.iter().filter(|c| c.start > open && c.end < close);
        for c in inside {
            let name = leaf(code, c.start, c.end);
            let next = fns.iter().find(|f| f.at > c.end && f.at < close);
            if is_trait && CONTRACTS.contains(&name.as_str()) {
                if let Some(f) = next.filter(|f| f.body.is_some()) {
                    out.push(format!(
                        "{path}:{}: fn {}: a #[contract_trait] trait's contract is on a \
                         provided method, which an impl without the attribute overrides \
                         unchecked; make it required",
                        line_of(code, f.at),
                        f.name
                    ));
                }
            } else if !is_trait && name == "track_caller" {
                out.push(format!(
                    "{path}:{}: fn {}: #[track_caller] in a #[contract_trait] impl stops at \
                     the trait's wrapper, which drops it, so its panic is located at the \
                     trait; leave the relation off the trait",
                    c.line,
                    next.map_or("?", |f| f.name)
                ));
            }
        }
    }
    out
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn every_trait_contract_reaches_its_implementors() {
    let failures: Vec<String> = stripped_sources()
        .iter()
        .flat_map(trait_contract_failures)
        .collect();
    assert!(
        failures.is_empty(),
        "{} trait contract(s) on a provided method or over a #[track_caller]:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_provided_trait_contract_or_a_tracked_impl_is_found() {
    let src = concat!(
        "#[contract_trait]\n#[expect(x)]\npub unsafe trait A<T>: B<T> {\n",
        "    #[debug_ensures(ret > 0, \"a\")]\n    fn f(&self) -> u32;\n",
        "    #[contracts::debug_requires(n > 0, \"b\")]\n    fn g(&self, n: u32) {}\n",
        "    #[track_caller]\n    fn h(&self) {}\n}\n",
        "#[contract_trait]\nunsafe impl A<u8> for C {\n",
        "    #[debug_ensures(true)]\n    fn f(&self) -> u32 { 1 }\n",
        "    #[track_caller]\n    fn g(&self, n: u32) {}\n}\n",
        "trait D {\n    #[debug_ensures(true)]\n    fn k(&self) {}\n}\n",
        "impl D for C {\n    #[track_caller]\n    fn k(&self) {}\n}\n",
        "// #[contract_trait]\nconst S: &str = \"#[contract_trait] trait E { fn x() {} }\";\n",
    );
    let found = trait_contract_failures(&Source::new("a.rs", src));
    assert_eq!(found.len(), 2, "{found:#?}");
    assert!(
        found[0].starts_with("a.rs:7: fn g: a #[contract_trait] trait's"),
        "{found:#?}"
    );
    assert!(
        found[1].starts_with("a.rs:15: fn g: #[track_caller]"),
        "{found:#?}"
    );
}

/// The vendored expansion's two changes, each a line of its codegen.
const PATCHED_SPANS: [&str; 2] = [
    "new_block.set_span(func.function.block.brace_token.span.join());",
    "let span = Span::call_site().located_at(display.span());",
];

#[test]
fn the_contracts_crate_is_the_patched_copy() {
    let root = fb_doc_check::workspace_root();
    let read = |rel: &str| {
        std::fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"))
    };
    let manifest: toml::Table = toml::from_str(&read("Cargo.toml")).expect("Cargo.toml parses");
    let patch = manifest
        .get("patch")
        .and_then(|p| p.get("crates-io"))
        .and_then(|p| p.get("contracts"))
        .and_then(|c| c.get("path"))
        .and_then(toml::Value::as_str);
    assert_eq!(
        patch,
        Some("vendor/contracts"),
        "Cargo.toml's [patch.crates-io] builds contracts from vendor/contracts"
    );
    let lock = read("Cargo.lock");
    let entries: Vec<&str> = lock
        .split("[[package]]")
        .filter(|p| p.lines().any(|l| l == "name = \"contracts\""))
        .collect();
    assert_eq!(
        entries.len(),
        1,
        "one contracts in Cargo.lock: {entries:#?}"
    );
    assert!(
        !entries[0].lines().any(|l| l.starts_with("source = ")),
        "Cargo.lock's contracts is the registry's, not vendor/contracts:{}",
        entries[0]
    );
    let codegen = read("vendor/contracts/src/implementation/codegen.rs");
    for line in PATCHED_SPANS {
        assert!(
            codegen.lines().any(|l| l.trim() == line),
            "vendor/contracts' codegen.rs lost its patch line `{line}`"
        );
    }
}
