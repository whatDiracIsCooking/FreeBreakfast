//! The clippy bans the rules lean on are configured, so a gate's clippy
//! `-D warnings` fails the code they name:
//!
//! - **Nothing large is allocated on the plain heap in a step's `run`**
//!   (`docs/memory.md`, "The budget"): `steps/clippy.toml`, which clippy
//!   reads for `fb-steps` in place of `rust/clippy.toml`, bans `vec!` and
//!   the presized and growing `Vec` and `String` calls ([`HEAP_GROWERS`]),
//!   and holds every entry of `rust/clippy.toml` besides, so the
//!   workspace's bans reach `fb-steps` too; `disallowed_macros` and
//!   `disallowed_methods` are denied workspace-wide, and `fb-steps` takes
//!   the workspace's lints. `integrals/gpu/clippy.toml` is held the
//!   same way for `fb-integrals`, whose ERI manager a step's `run` calls
//!   into ([`STEP_CRATES`]).
//! - **Device, pinned and budgeted heap memory are allocated only in
//!   `mem_budget`** (`docs/memory.md`, "The budget"), and **a task has no
//!   internal host sync** (`docs/programming_model.md`, "Granularity"):
//!   `rust/clippy.toml` bans the raw `wwr-sys` allocators and the v0.0.4
//!   layer's syncs ([`WORKSPACE_BANS`]), each allowed site an `allow` with
//!   its reason.
//! - **Every banned path names an item**, since clippy drops an entry
//!   whose path resolves to nothing without a word, so a crate renamed
//!   under a ban switches it off (`docs/programming_model.md`,
//!   "Capabilities are enforced by lints"): each path of every
//!   `clippy.toml`'s `disallowed-*` lists is found in its crate's sources,
//!   a workspace member's or a path dependency's ([`resolves`]), or is a
//!   std item `rustc` resolves ([`std_item`]).
//!
//! Tier 3: it reads files and nothing else. That a banned call fails
//! clippy is clippy's; this holds the lists and the lint levels.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use fb_doc_check::{code_only, is_ident, rust_files, rust_root, word_at, words, workspace_members};

/// The crates whose code runs inside a step's `run`, each with a
/// `clippy.toml` of its own: its directory and its package.
const STEP_CRATES: &[(&str, &str)] = &[("steps", "fb-steps"), ("integrals/gpu", "fb-integrals")];

/// What a step crate's `clippy.toml` bans beyond the workspace's: macros,
/// then methods.
const HEAP_GROWERS: (&[&str], &[&str]) = (
    &["std::vec"],
    &[
        "std::vec::Vec::with_capacity",
        "std::vec::Vec::reserve",
        "std::vec::Vec::reserve_exact",
        "std::vec::Vec::resize",
        "std::vec::Vec::extend_from_slice",
        "std::string::String::with_capacity",
    ],
);

/// What `rust/clippy.toml` must ban, beside its older entries.
const WORKSPACE_BANS: &[&str] = &[
    "fb_core_gpu::device::Stream::sync",
    "fb_core_gpu::device::Pending::sync",
    "fb_core_gpu::device::Event::sync",
    "wwr_sys::wwr_malloc",
    "wwr_sys::wwr_malloc_async",
    "wwr_sys::wwr_malloc_from_pool_async",
    "wwr_sys::wwr_malloc_pitch",
    "wwr_sys::wwr_malloc_array",
    "wwr_sys::wwr_host_alloc",
    "wwr_sys::wwr_host_register",
];

fn toml_at(path: &str) -> toml::Table {
    let text =
        std::fs::read_to_string(rust_root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.parse().unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// The `path` of every entry of `key` in `config`, each with a reason.
fn banned(config: &toml::Table, key: &str, file: &str) -> BTreeSet<String> {
    let Some(entries) = config.get(key).and_then(toml::Value::as_array) else {
        return BTreeSet::new();
    };
    entries
        .iter()
        .map(|entry| {
            let path = entry.get("path").and_then(toml::Value::as_str);
            let reason = entry.get("reason").and_then(toml::Value::as_str);
            match (path, reason) {
                (Some(path), Some(reason)) if !reason.is_empty() => path.to_owned(),
                _ => panic!("{file}: an entry of {key} without a path and a reason: {entry}"),
            }
        })
        .collect()
}

#[test]
fn the_steps_ban_the_plain_heap_and_keep_every_workspace_ban() {
    let workspace = toml_at("clippy.toml");
    for &(dir, package) in STEP_CRATES {
        let file = format!("{dir}/clippy.toml");
        let own = toml_at(&file);
        let methods = banned(&own, "disallowed-methods", &file);
        let missing: Vec<_> = banned(&workspace, "disallowed-methods", "clippy.toml")
            .into_iter()
            .chain(HEAP_GROWERS.1.iter().map(|&m| m.to_owned()))
            .filter(|m| !methods.contains(m))
            .collect();
        assert!(
            missing.is_empty(),
            "{file} does not ban {missing:?}: it replaces rust/clippy.toml for {package}"
        );
        let macros = banned(&own, "disallowed-macros", &file);
        for &m in HEAP_GROWERS.0 {
            assert!(macros.contains(m), "{file} does not ban {m}!");
        }
        let lints = toml_at(&format!("{dir}/Cargo.toml"))
            .get("lints")
            .and_then(|l| l.get("workspace"))
            .and_then(toml::Value::as_bool);
        assert_eq!(lints, Some(true), "{package} takes the workspace's lints");
    }

    let manifest = toml_at("Cargo.toml");
    for lint in ["disallowed_macros", "disallowed_methods"] {
        let level = manifest
            .get("workspace")
            .and_then(|w| w.get("lints"))
            .and_then(|l| l.get("clippy"))
            .and_then(|c| c.get(lint))
            .and_then(toml::Value::as_str);
        assert_eq!(level, Some("deny"), "the workspace's clippy::{lint}");
    }
}

#[test]
fn the_workspace_bans_the_raw_allocators_and_the_v004_syncs() {
    let methods = banned(&toml_at("clippy.toml"), "disallowed-methods", "clippy.toml");
    let missing: Vec<_> = WORKSPACE_BANS
        .iter()
        .filter(|m| !methods.contains(**m))
        .collect();
    assert!(
        missing.is_empty(),
        "rust/clippy.toml does not ban {missing:?}"
    );
}

/// The `disallowed-*` lists whose entries are paths.
const PATH_LISTS: &[&str] = &[
    "disallowed-macros",
    "disallowed-methods",
    "disallowed-types",
];

/// Every `clippy.toml` (or `.clippy.toml`) of the workspace: its root's and
/// its members', as a path from `rust/`.
fn clippy_tomls() -> Vec<String> {
    let root = rust_root();
    std::iter::once(root.clone())
        .chain(workspace_members())
        .flat_map(|dir| ["clippy.toml", ".clippy.toml"].map(|f| dir.join(f)))
        .filter(|f| f.is_file())
        .map(|f| f.strip_prefix(&root).unwrap().display().to_string())
        .collect()
}

/// Every path of `config`'s [`PATH_LISTS`] that [`resolves`] finds
/// nothing at, as `file: list path`.
fn unresolved(config: &toml::Table, file: &str, crates: &Crates) -> Vec<String> {
    PATH_LISTS
        .iter()
        .flat_map(|&key| banned(config, key, file).into_iter().map(move |p| (key, p)))
        .filter(|(_, path)| !resolves(path, crates))
        .map(|(key, path)| format!("{file}: {key} {path}"))
        .collect()
}

/// Clippy drops a `disallowed-*` entry whose path names nothing, silently:
/// a crate renamed under a ban switches it off with no warning (#1964).
#[test]
fn every_banned_path_names_an_item() {
    let crates = crates();
    let files = clippy_tomls();
    assert!(files.len() >= 3, "the clippy.toml files: {files:?}");
    let missing: Vec<_> = files
        .iter()
        .flat_map(|f| unresolved(&toml_at(f), f, &crates))
        .collect();
    assert!(
        missing.is_empty(),
        "paths naming nothing, which clippy ignores: {missing:#?}"
    );
}

/// The negative control: a `clippy.toml` naming what does not exist, a
/// renamed crate, module, type, method, function or std item, fails.
#[test]
fn a_banned_path_naming_nothing_is_found() {
    let fake: toml::Table = r#"
        disallowed-methods = [
          { path = "fb_core_device::Stream::sync", reason = "the crate's old name" },
          { path = "fb_core_gpu::devices::Stream::sync", reason = "no such module" },
          { path = "fb_core_gpu::device::Streams::sync", reason = "no such type" },
          { path = "fb_core_gpu::device::Stream::synchronize", reason = "no such method" },
          { path = "fb_core_gpu::device::sync", reason = "a method is not a function" },
          { path = "wwr_sys::wwr_stream_sync", reason = "no such binding" },
          { path = "std::thread::spawned", reason = "no such std item" },
          { path = "fb_core_gpu::device::Stream::sync", reason = "this one exists" },
        ]
        disallowed-types = [{ path = "fb_core_gpu::device::Steam", reason = "a typo" }]
    "#
    .parse()
    .unwrap();
    let missing = unresolved(&fake, "fake/clippy.toml", &crates());
    assert_eq!(missing.len(), 8, "{missing:#?}");
    assert!(
        missing
            .iter()
            .all(|m| !m.ends_with(" fb_core_gpu::device::Stream::sync"))
    );
}

/// The std items a `clippy.toml` may name. Each is written as a path the
/// compiler resolves, coerced to a function pointer or invoked for a macro,
/// so a std path is checked by `rustc` rather than by a list beside it; its
/// name is that path's text. A source walk of the sysroot's std would break
/// at a toolchain bump for reasons of std's own layout.
macro_rules! std_items {
    ($(fn $($f:ident)::+ : $t:ty;)* $(macro $($m:ident)::+ : $mt:ty;)*) => {{
        #[allow(
            clippy::disallowed_methods,
            clippy::type_complexity,
            reason = "named to be resolved, never called, each at its own signature"
        )]
        fn named() {
            $(let _: $t = $($f)::+;)*
            $(let _: $mt = $($m)::+![];)*
        }
        named();
        [$(stringify!($($f)::+),)* $(stringify!($($m)::+),)*]
            .map(|p: &str| p.replace(' ', ""))
    }};
}

/// Whether `path` names a std item of [`std_items!`].
fn std_item(path: &str) -> bool {
    std_items! {
        fn std::thread::spawn: fn(fn()) -> std::thread::JoinHandle<()>;
        fn std::thread::scope: fn(for<'s> fn(&'s std::thread::Scope<'s, 'static>));
        fn std::thread::Builder::spawn:
            fn(std::thread::Builder, fn()) -> std::io::Result<std::thread::JoinHandle<()>>;
        fn std::thread::Builder::spawn_scoped: fn(
            std::thread::Builder,
            &'static std::thread::Scope<'static, 'static>,
            fn(),
        ) -> std::io::Result<std::thread::ScopedJoinHandle<'static, ()>>;
        fn std::vec::Vec::with_capacity: fn(usize) -> Vec<u8>;
        fn std::vec::Vec::reserve: fn(&mut Vec<u8>, usize);
        fn std::vec::Vec::reserve_exact: fn(&mut Vec<u8>, usize);
        fn std::vec::Vec::resize: fn(&mut Vec<u8>, usize, u8);
        fn std::vec::Vec::extend_from_slice: fn(&mut Vec<u8>, &[u8]);
        fn std::string::String::with_capacity: fn(usize) -> String;
        macro std::vec: Vec<u8>;
    }
    .iter()
    .any(|p| p == path)
}

/// The crates a path may start with, by name: each workspace member's
/// library and each path dependency of `[workspace.dependencies]`
/// (`wwr_sys`), as its crate root.
type Crates = BTreeMap<String, PathBuf>;

/// [`Crates`], read from the manifests.
fn crates() -> Crates {
    let root = rust_root();
    let deps = toml_at("Cargo.toml");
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

/// Whether `path` names an item: a std item of [`std_item`], or one of a
/// crate of `crates` found in its sources, through its modules and their
/// `pub use`s, as a function, a type, a macro or a constant, or a type's
/// method (`Type::method`, in any `impl` of a type by that name in the
/// crate).
fn resolves(path: &str, crates: &Crates) -> bool {
    let segs: Vec<&str> = path.split("::").collect();
    if matches!(segs[0], "std" | "core" | "alloc") {
        return std_item(path);
    }
    module_at(segs[0], &[], crates).is_some_and(|root| find(&root, &segs[1..], crates, 0))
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
    for (target, alias) in pub_uses(&module.code) {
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
/// imported path with its `as` name: a group is one entry per leaf, and
/// a glob's leaf is `*`.
fn pub_uses(code: &str) -> Vec<(Vec<String>, Option<String>)> {
    let top = top_level(code);
    let mut out = Vec::new();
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
            &mut out,
        );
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
