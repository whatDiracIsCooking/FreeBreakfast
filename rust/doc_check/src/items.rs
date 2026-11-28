//! The items a crate's sources declare, found by walking its modules from
//! its root, through their `pub use`s (groups, globs, renames) and their
//! `impl`s: what a path in a `clippy.toml` names (`tests/lint_config.rs`)
//! and what a module of `README.md`, "What is here", exports
//! (`tests/doc_lists.rs`). It reads text, never `rustc`, so a macro that
//! declares an item hides it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use crate::{code_only, is_ident, rust_files, rust_root, word_at, words, workspace_members};

/// The crates a path may start with, by name: each workspace member's
/// library and each path dependency of `[workspace.dependencies]`
/// (`wwr_sys`), as its crate root.
pub type Crates = BTreeMap<String, PathBuf>;

/// [`Crates`], read from the manifests.
///
/// # Panics
///
/// If the workspace manifest cannot be read or parsed, or as
/// [`workspace_members`] does.
#[must_use]
pub fn crates() -> Crates {
    let root = rust_root();
    let deps: toml::Table = std::fs::read_to_string(root.join("Cargo.toml"))
        .unwrap()
        .parse()
        .unwrap();
    let paths = deps
        .get("workspace")
        .and_then(|w| w.get("dependencies"))
        .and_then(toml::Value::as_table)
        .into_iter()
        .flat_map(|t| t.values())
        .filter_map(|d| d.get("path").and_then(toml::Value::as_str))
        .map(|p| root.join(p));
    workspace_members()
        .into_iter()
        .chain(paths)
        .filter_map(|dir| {
            let text = std::fs::read_to_string(dir.join("Cargo.toml")).ok()?;
            let manifest: toml::Table = text.parse().ok()?;
            let lib = manifest.get("lib");
            let field = |k| lib.and_then(|l| l.get(k)).and_then(toml::Value::as_str);
            let name = field("name").map_or_else(
                || {
                    manifest["package"]["name"]
                        .as_str()
                        .unwrap()
                        .replace('-', "_")
                },
                str::to_owned,
            );
            let file = dir.join(field("path").unwrap_or("src/lib.rs"));
            file.is_file().then_some((name, file))
        })
        .collect()
}

/// Whether `path`, a crate of `crates` and the segments below it, names an
/// item found in its sources: a function, a type, a macro or a constant,
/// through its modules and their `pub use`s, or a type's method
/// (`Type::method`, in any `impl` of a type by that name in the crate).
#[must_use]
pub fn resolves(path: &[&str], crates: &Crates) -> bool {
    path.split_first().is_some_and(|(krate, rest)| {
        module_at(krate, &[], crates).is_some_and(|root| find(&root, rest, crates, 0))
    })
}

/// What the module at `path` (a crate of `crates`, then modules) exports by
/// name: every function, type, trait, constant and static it declares
/// `pub` (not `pub(…)`), unless `#[doc(hidden)]`, and every name its plain
/// `pub use`s bring in, a glob's taken from the module it names; or `None`
/// when no such module is found. A child module is no export of its own: a
/// module is a row of its own, or its parent's prose. A macro is none
/// either, since `#[macro_export]` puts it at the crate root wherever it is
/// written.
#[must_use]
pub fn exports(path: &[&str], crates: &Crates) -> Option<BTreeSet<String>> {
    let (krate, rest) = path.split_first()?;
    let rest: Vec<String> = rest.iter().map(|&s| s.to_owned()).collect();
    let module = module_at(krate, &rest, crates)?;
    let mut out = BTreeSet::new();
    exports_of(&module, crates, 0, &mut out);
    Some(out)
}

/// [`exports`] of `module`, into `out`.
fn exports_of(module: &Module, crates: &Crates, depth: usize, out: &mut BTreeSet<String>) {
    if depth > 16 {
        return;
    }
    let code = &module.code;
    // An `impl`'s or a trait's items are not reached: `top_level` sees no
    // brace's inside but an `extern` block's.
    let top = top_level(code);
    for (i, &(_, kind)) in top.iter().enumerate() {
        let item = matches!(
            kind,
            "fn" | "struct" | "enum" | "union" | "trait" | "type" | "const" | "static"
        );
        let Some(&(_, name)) = top.get(i + 1) else {
            continue;
        };
        // `const fn`, `const unsafe fn`: a qualifier, not a constant.
        if !item || (kind == "const" && matches!(name, "fn" | "unsafe" | "async" | "extern")) {
            continue;
        }
        let name = if kind == "static" && name == "mut" {
            top.get(i + 2).map_or("", |w| w.1)
        } else {
            name
        };
        let mut j = i;
        while j > 0 && matches!(top[j - 1].1, "const" | "unsafe" | "async" | "extern") {
            j -= 1;
        }
        let Some(&(pub_at, word)) = j.checked_sub(1).map(|k| &top[k]) else {
            continue;
        };
        let after = code[pub_at + 3..top[j].0].trim_start();
        if word != "pub" || after.starts_with('(') || hidden(code, pub_at) {
            continue;
        }
        out.insert(name.to_owned());
    }
    for (target, alias, plain) in uses(code) {
        if !plain {
            continue;
        }
        let (prefix, leaf) = target.split_at(target.len() - 1);
        match leaf[0].as_str() {
            "*" => {
                if let Some(m) = use_target(module, prefix, crates) {
                    exports_of(&m, crates, depth + 1, out);
                }
            }
            leaf => {
                let name = alias.unwrap_or_else(|| leaf.to_owned());
                if name != "_" {
                    out.insert(name);
                }
            }
        }
    }
}

/// Whether the item whose `pub` is at `at` in `code` carries
/// `#[doc(hidden)]`: in the attributes between it and the item before.
fn hidden(code: &str, at: usize) -> bool {
    let before = &code[..at];
    let from = before.rfind([';', '}']).map_or(0, |e| e + 1);
    before[from..]
        .split_whitespace()
        .collect::<String>()
        .contains("#[doc(hidden)]")
}

/// A module of a crate: its path from the crate root, its code
/// ([`code_only`]), and the directory its child modules' files are in.
struct Module {
    krate: String,
    path: Vec<String>,
    code: String,
    dir: PathBuf,
}

/// The child module `name` of `module`, declared by `mod name;` (a file)
/// or `mod name { … }` (inline) at its top level.
fn child(module: &Module, name: &str) -> Option<Module> {
    let top = top_level(&module.code);
    let at = top.windows(2).find(|w| w[0].1 == "mod" && w[1].1 == name)?[1].0 + name.len();
    let rest = module.code[at..].trim_start();
    let dir = module.dir.join(name);
    let mut path = module.path.clone();
    path.push(name.to_owned());
    let code = if rest.starts_with(';') {
        let file = [module.dir.join(format!("{name}.rs")), dir.join("mod.rs")]
            .into_iter()
            .find(|f| f.is_file())?;
        code_only(&std::fs::read_to_string(file).unwrap())
    } else {
        let open = module.code.len() - rest.len();
        module.code[open + 1..matching(&module.code, open)?].to_owned()
    };
    Some(Module {
        krate: module.krate.clone(),
        path,
        code,
        dir,
    })
}

/// The module of `krate` at `path`, walked from its root.
fn module_at(krate: &str, path: &[String], crates: &Crates) -> Option<Module> {
    let file = crates.get(krate)?;
    let mut module = Module {
        krate: krate.to_owned(),
        path: Vec::new(),
        code: code_only(&std::fs::read_to_string(file).unwrap()),
        dir: file.parent().unwrap().to_owned(),
    };
    for seg in path {
        module = child(&module, seg)?;
    }
    Some(module)
}

/// Whether `rest` names an item of `module` ([`resolves`]).
fn find(module: &Module, rest: &[&str], crates: &Crates, depth: usize) -> bool {
    let Some(&name) = rest.first() else {
        return true;
    };
    if depth > 16 {
        return false;
    }
    if child(module, name).is_some_and(|c| find(&c, &rest[1..], crates, depth + 1)) {
        return true;
    }
    let top = top_level(&module.code);
    let defines = |kinds: &[&str]| {
        top.windows(2)
            .any(|w| kinds.contains(&w[0].1) && w[1].1 == name)
    };
    match rest.len() {
        1 if defines(&[
            "fn",
            "struct",
            "enum",
            "union",
            "trait",
            "type",
            "const",
            "static",
            "macro_rules",
        ]) =>
        {
            return true;
        }
        2 if defines(&["struct", "enum", "union", "trait", "type"])
            && has_method(&module.krate, name, rest[1], crates) =>
        {
            return true;
        }
        _ => {}
    }
    for (target, alias, _) in uses(&module.code) {
        let (prefix, leaf) = target.split_at(target.len() - 1);
        let leaf = leaf[0].as_str();
        let (next, rest) = if leaf == "*" {
            (prefix, rest.to_vec())
        } else if alias.as_deref().unwrap_or(leaf) == name {
            let mut renamed = vec![leaf];
            renamed.extend(&rest[1..]);
            (prefix, renamed)
        } else {
            continue;
        };
        if let Some(m) = use_target(module, next, crates)
            && find(&m, &rest, crates, depth + 1)
        {
            return true;
        }
    }
    false
}

/// The module a `use` path's `prefix` names from `module`: through
/// `crate`, `self`, `super`, another crate of `crates`, or a child module.
fn use_target(module: &Module, prefix: &[String], crates: &Crates) -> Option<Module> {
    let mut krate = module.krate.as_str();
    let mut path = module.path.clone();
    for (i, seg) in prefix.iter().map(String::as_str).enumerate() {
        match seg {
            "crate" if i == 0 => path.clear(),
            "self" if i == 0 => {}
            "super" => {
                path.pop()?;
            }
            s if i == 0 && crates.contains_key(s) && child(module, s).is_none() => {
                krate = s;
                path.clear();
            }
            s => path.push(s.to_owned()),
        }
    }
    module_at(krate, &path, crates)
}

/// Every `pub use` of `code` at its top level (any `pub(…)` too), each
/// imported path with its `as` name and whether it is a plain `pub`: a
/// group is one entry per leaf, and a glob's leaf is `*`.
fn uses(code: &str) -> Vec<(Vec<String>, Option<String>, bool)> {
    let top = top_level(code);
    let (mut out, mut leaves) = (Vec::new(), Vec::new());
    for &(at, word) in &top {
        let before = code[..at].trim_end();
        let restricted = before
            .strip_suffix(')')
            .and_then(|b| b.rsplit_once('('))
            .is_some_and(|(b, _)| b.trim_end().ends_with("pub"));
        if word != "use" || !(before.ends_with("pub") || restricted) {
            continue;
        }
        let Some(end) = code[at..].find(';') else {
            continue;
        };
        let tree: String = code[at + 3..at + end]
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        use_tree(
            &[],
            &tree.replace(" ::", "::").replace(":: ", "::"),
            &mut leaves,
        );
        out.extend(leaves.drain(..).map(|(t, a)| (t, a, !restricted)));
    }
    out
}

/// The leaves of the use tree `tree` under `prefix`, into `out`.
fn use_tree(prefix: &[String], tree: &str, out: &mut Vec<(Vec<String>, Option<String>)>) {
    let tree = tree.trim().trim_start_matches("::");
    if let Some(open) = tree.find('{') {
        let mut path = prefix.to_vec();
        path.extend(
            tree[..open]
                .split("::")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        );
        let Some(close) = matching(tree, open) else {
            return;
        };
        let inner = &tree[open + 1..close];
        let (mut level, mut from) = (0, 0);
        for (i, c) in inner.char_indices().chain([(inner.len(), ',')]) {
            match c {
                '{' => level += 1,
                '}' => level -= 1,
                ',' if level == 0 => {
                    if !inner[from..i].trim().is_empty() {
                        use_tree(&path, &inner[from..i], out);
                    }
                    from = i + 1;
                }
                _ => {}
            }
        }
        return;
    }
    let (target, alias) = match tree.split_once(" as ") {
        Some((t, a)) => (t, Some(a.trim().to_owned())),
        None => (tree, None),
    };
    let mut path = prefix.to_vec();
    path.extend(target.split("::").map(|s| s.trim().to_owned()));
    if path.last().is_some_and(|s| s == "self") {
        path.pop();
    }
    if !path.is_empty() {
        out.push((path, alias));
    }
}

/// Every identifier of `code` outside any brace but an `extern` block's
/// (where a `-sys` crate's functions are), with its byte offset: what a
/// module declares.
fn top_level(code: &str) -> Vec<(usize, &str)> {
    let b = code.as_bytes();
    let (mut opaque, mut statement, mut out) = (Vec::new(), 0, Vec::new());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'{' => {
                let head = words(&code[statement..i]);
                opaque.push(!head.iter().any(|&(_, w)| w == "extern"));
                statement = i + 1;
            }
            b'}' => {
                opaque.pop();
                statement = i + 1;
            }
            b';' => statement = i + 1,
            c if is_ident(c) => {
                let w = word_at(b, i);
                if !opaque.contains(&true) {
                    out.push((i, w));
                }
                i += w.len();
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    out
}

/// The offset of the `}` closing the `{` at `open` in `code`.
fn matching(code: &str, open: usize) -> Option<usize> {
    let mut level = 0usize;
    for (i, c) in code.char_indices().skip_while(|&(i, _)| i < open) {
        match c {
            '{' => level += 1,
            '}' => {
                level -= 1;
                if level == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Whether some `impl` of a type named `ty` in `krate`'s sources holds a
/// `fn method`.
fn has_method(krate: &str, ty: &str, method: &str, crates: &Crates) -> bool {
    let mut files = BTreeSet::new();
    rust_files(crates[krate].parent().unwrap(), &mut files);
    files.iter().any(|file| {
        let code = code_only(&std::fs::read_to_string(file).unwrap());
        words(&code)
            .into_iter()
            .filter(|&(_, w)| w == "impl")
            .any(|(at, _)| {
                let Some(open) = code[at..].find('{').map(|o| at + o) else {
                    return false;
                };
                if self_type(&code[at + 4..open]) != Some(ty) {
                    return false;
                }
                matching(&code, open).is_some_and(|close| {
                    words(&code[open..close])
                        .windows(2)
                        .any(|w| w[0].1 == "fn" && w[1].1 == method)
                })
            })
    })
}

/// The name of the type an `impl` header (what follows `impl`, up to its
/// `{`) implements for: the last segment of its self type.
fn self_type(header: &str) -> Option<&str> {
    let b = header.as_bytes();
    let mut level = 0usize;
    let mut start = 0;
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'<' => level += 1,
            b'>' if i > 0 && b[i - 1] == b'-' => {}
            b'>' => {
                level = level.saturating_sub(1);
                if level == 0 && start == 0 && header[..i].trim_start().starts_with('<') {
                    start = i + 1;
                }
            }
            _ if level == 0 && is_ident(c) && (i == 0 || !is_ident(b[i - 1])) => {
                if word_at(b, i) == "for" {
                    start = i + 3;
                }
                if word_at(b, i) == "where" {
                    return last_segment(&header[start..i]);
                }
            }
            _ => {}
        }
    }
    last_segment(&header[start..])
}

/// The last path segment of a type's text, before its generics.
fn last_segment(ty: &str) -> Option<&str> {
    let ty = ty.split('<').next()?.trim();
    ty.rsplit("::")
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}
