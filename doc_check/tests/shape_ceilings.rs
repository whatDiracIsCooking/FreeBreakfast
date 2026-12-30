//! The ratchet on a function's shape (`docs/style.md`, "A function's
//! shape"): what each workspace member holds past the rule today is in
//! [`CEILINGS`], and the table only shrinks.
//!
//! Four counts per member, its code and its test code apart
//! (`is_test_path`, `test_modules`), [`COUNTS`] in order:
//!
//! - **The suppressions of the three shape lints**, `too_many_lines`,
//!   `too_many_arguments` and `type_complexity`: the attributes that hold
//!   an `expect` or an `allow` and name the lint, inside a `cfg_attr` and
//!   in a macro's body too. An attribute counts once for each lint it
//!   names, however many functions stand under it.
//! - **Tuple-packed parameters**, which no lint sees: a `fn` parameter
//!   whose pattern destructures a tuple, or whose type is a tuple of two or
//!   more elements or a reference to one. A tuple inside another type (a
//!   slice's or an `Option`'s element, a closure's argument) is none, and
//!   an alias of a tuple type is seen only where the pattern takes it
//!   apart.
//!
//! A closure's parameters are not counted, nor a trait impl's own methods,
//! whose signatures the trait fixes: a trait of the workspace is counted
//! once, at its declaration. A function written inside a macro, its
//! definition or its call (a `name! { … }`), is not seen.
//!
//! A count over its ceiling fails, and one under it fails until its entry
//! is lowered ([`EXACT`]), so a new long function cannot be bought with an
//! old one's removal. The failure's `now:` line is the entry to paste.
//! Tier 3: it reads files and nothing else.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use fb_doc_check::{
    attributes, block_end, closing, code_only, fn_items, is_test_path, line_of, test_modules,
    word_at, words, workspace_members, workspace_root, workspace_sources,
};

/// Whether a count under its ceiling fails until its entry is lowered;
/// `false` makes each ceiling a maximum.
const EXACT: bool = true;

/// What an entry of [`CEILINGS`] counts, in order: the three lints'
/// suppressions, then the tuple-packed parameters.
const COUNTS: [&str; 4] = [
    "too_many_lines",
    "too_many_arguments",
    "type_complexity",
    "tuple-packed parameters",
];

/// Today's counts, one entry a line in order: the member's directory,
/// `code` or `tests`, and its four [`COUNTS`]. A member's side with none
/// has no entry. It may only shrink.
const CEILINGS: &str = "\
cc/gpu code 18 39 0 218
cc/gpu tests 12 2 0 31
ci/gpu code 4 25 3 125
ci/gpu tests 3 3 1 55
core/gpu code 2 13 1 16
core/gpu tests 0 0 0 1
core/host code 0 0 0 2
core/host tests 0 0 0 1
core/kernel_abi code 0 0 0 2
doc_check tests 5 0 1 1
integrals/gpu code 33 40 22 411
integrals/gpu tests 18 1 1 46
integrals/host code 4 1 0 43
integrals/host tests 0 0 0 6
integrals/sys code 0 8 0 50
integrals/sys tests 2 0 0 5
localization/gpu code 3 3 0 15
localization/sys code 0 2 0 2
mcscf/gpu code 51 84 11 887
mcscf/gpu tests 80 2 1 112
mp2/gpu code 6 15 1 62
mp2/gpu tests 1 0 0 1
mrpt/gpu code 108 247 84 1344
mrpt/gpu tests 184 35 29 583
orbital_opt/gpu code 2 1 0 22
orbital_opt/gpu tests 1 0 0 0
recipes/gpu code 5 15 0 65
recipes/gpu tests 5 1 0 11
scf/gpu code 9 14 1 139
scf/gpu tests 2 0 0 7
stamps tests 1 0 0 0
steps code 38 24 29 430
steps tests 26 0 0 71
";

/// One side of one member, read.
#[derive(Default)]
struct Shape {
    /// The four [`COUNTS`].
    counts: [usize; 4],
    /// Each function with a tuple-packed parameter: its place, its name
    /// and its parameters as written and with their tuples flattened.
    packed: Vec<String>,
}

/// The entries of `table`, each its member and side, and its counts.
fn ceilings(table: &str) -> Vec<(String, [usize; 4])> {
    let entry = |line: &str| {
        let fields: Vec<&str> = line.split(' ').collect();
        let [member, side, counts @ ..] = fields.as_slice() else {
            panic!("no entry: {line}");
        };
        let counts: Vec<usize> = counts.iter().map(|n| n.parse().expect("a count")).collect();
        let counts = counts.try_into().expect("four counts");
        (format!("{member} {side}"), counts)
    };
    table.lines().map(entry).collect()
}

/// The pieces of `list` between its top-level commas, trimmed, an empty
/// last one dropped.
fn split_commas(list: &str) -> Vec<&str> {
    let b = list.as_bytes();
    let (mut out, mut from, mut i, mut angles) = (Vec::new(), 0, 0, 0usize);
    while i < b.len() {
        match b[i] {
            b'(' | b'[' | b'{' => i = closing(list, i + 1).unwrap_or(b.len()),
            b'<' => angles += 1,
            // Not the `>` of a `->`.
            b'>' if i > 0 && b[i - 1] != b'-' => angles = angles.saturating_sub(1),
            b',' if angles == 0 => {
                out.push(list[from..i].trim());
                from = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    out.push(list[from..].trim());
    out.retain(|p| !p.is_empty());
    out
}

/// The elements of the tuple that `text`, a type or a pattern, is or is a
/// reference to, or `None` when it is no tuple of two or more.
fn tuple_elements(text: &str) -> Option<Vec<&str>> {
    let mut t = text.trim();
    loop {
        let b = t.as_bytes();
        let skip = match b.first()? {
            b'&' => 1,
            // A reference's lifetime.
            b'\'' => 1 + word_at(b, 1).len(),
            _ if matches!(word_at(b, 0), "mut" | "ref") => 3,
            b'(' => break,
            _ => return None,
        };
        t = t[skip..].trim_start();
    }
    let close = closing(t, 1)?;
    let elements = split_commas(&t[1..close]);
    (close + 1 == t.len() && elements.len() > 1).then_some(elements)
}

/// The values a type or a pattern holds with its tuples flattened.
fn arity(text: &str) -> usize {
    tuple_elements(text).map_or(1, |e| e.into_iter().map(arity).sum())
}

/// A parameter's pattern and its type, its attributes left out; `self`
/// alone is a pattern of no type.
fn pattern_and_type(param: &str) -> (&str, &str) {
    let mut p = param.trim();
    while p.starts_with('#') {
        let end = p.find('[').and_then(|open| closing(p, open + 1));
        p = end.map_or("", |e| p[e + 1..].trim_start());
    }
    let b = p.as_bytes();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'(' | b'[' | b'{' => i = closing(p, i + 1).unwrap_or(b.len()),
            // A path's `::` in a pattern.
            b':' if b.get(i + 1) == Some(&b':') => i += 1,
            b':' => return (&p[..i], &p[i + 1..]),
            _ => {}
        }
        i += 1;
    }
    (p, "")
}

/// The byte spans of `code`'s macros, each the brackets after a `name!`
/// or after `macro_rules! name`.
fn macros(code: &str) -> Vec<(usize, usize)> {
    let b = code.as_bytes();
    let past_space = |mut j: usize| {
        while j < b.len() && b[j].is_ascii_whitespace() {
            j += 1;
        }
        j
    };
    words(code)
        .into_iter()
        .filter_map(|(at, w)| {
            let bang = at + w.len();
            if b.get(bang) != Some(&b'!') {
                return None;
            }
            let mut open = past_space(bang + 1);
            if w == "macro_rules" {
                open = past_space(open + word_at(b, open).len());
            }
            let opens = matches!(b.get(open), Some(b'(' | b'[' | b'{'));
            opens.then(|| (open, closing(code, open + 1).unwrap_or(b.len())))
        })
        .collect()
}

/// The closing brace of every `impl Trait for Type` block of `code`: an
/// `impl` whose header, up to its `{`, holds a `for` that opens no
/// `for<'a>`.
fn trait_impls(code: &str) -> BTreeSet<usize> {
    let header = |at: usize| {
        let open = at + code[at..].find(['{', ';'])?;
        let text = &code[at..open];
        let names_type = |&(i, w): &(usize, &str)| w == "for" && !text[i + 3..].starts_with('<');
        let is_impl = code.as_bytes()[open] == b'{' && words(text).iter().any(names_type);
        is_impl.then(|| closing(code, open + 1)).flatten()
    };
    let impls = words(code).into_iter().filter(|(_, w)| *w == "impl");
    impls.filter_map(|(at, _)| header(at)).collect()
}

/// Each function of `code` with a tuple-packed parameter: where it is, how
/// many of its parameters are, and its line of [`Shape::packed`] without
/// the place.
fn packed_functions(code: &str) -> Vec<(usize, usize, String)> {
    let (macros, impls) = (macros(code), trait_impls(code));
    let mut out = Vec::new();
    for f in fn_items(code) {
        let params = split_commas(&code[f.params.0..f.params.1]);
        let values: Vec<usize> = params
            .iter()
            .map(|p| pattern_and_type(p))
            .map(|(pattern, ty)| arity(pattern).max(arity(ty)))
            .collect();
        let packed = values.iter().filter(|&&n| n > 1).count();
        let excluded = |at: usize| {
            macros.iter().any(|&(s, e)| (s..e).contains(&at))
                || block_end(code, at).is_some_and(|close| impls.contains(&close))
        };
        if packed > 0 && !excluded(f.at) {
            let flat: usize = values.iter().sum();
            let line = format!(
                "{}: {} parameters, {flat} with the tuples flattened",
                f.name,
                params.len()
            );
            out.push((f.at, packed, line));
        }
    }
    out
}

/// Adds the file at `path`, a source of `member`, to `found`.
fn read(path: &str, text: &str, member: &str, found: &mut BTreeMap<String, Shape>) {
    let code = code_only(text);
    let tests = test_modules(&code);
    let side = |at: usize| {
        let test = is_test_path(path) || tests.iter().any(|&(s, e)| (s..e).contains(&at));
        format!("{member} {}", if test { "tests" } else { "code" })
    };
    for a in attributes(&code) {
        let names = words(&code[a.start..a.end]);
        let holds = |name: &str| names.iter().any(|&(_, w)| w == name);
        if holds("expect") || holds("allow") {
            for (k, lint) in COUNTS[..3].iter().enumerate() {
                if holds(lint) {
                    found.entry(side(a.start)).or_default().counts[k] += 1;
                }
            }
        }
    }
    for (at, packed, line) in packed_functions(&code) {
        let shape = found.entry(side(at)).or_default();
        shape.counts[3] += packed;
        shape
            .packed
            .push(format!("  {path}:{} {line}", line_of(&code, at)));
    }
}

/// Each side of a member whose counts depart from `ceilings`: what
/// departs, and the entry as it is `now:`. A tuple count over its ceiling
/// lists the side's functions first.
fn failures(
    found: &BTreeMap<String, Shape>,
    ceilings: &[(String, [usize; 4])],
    exact: bool,
) -> Vec<String> {
    let none = Shape::default();
    let keys: BTreeSet<&String> = found
        .keys()
        .chain(ceilings.iter().map(|(k, _)| k))
        .collect();
    let mut out = Vec::new();
    for key in keys {
        let shape = found.get(key).unwrap_or(&none);
        let ceiling = ceilings.iter().find(|(k, _)| k == key);
        let ceiling = ceiling.map_or([0; 4], |&(_, c)| c);
        let mut lines = Vec::new();
        for (k, (&n, &c)) in shape.counts.iter().zip(&ceiling).enumerate() {
            let what = COUNTS[k];
            if n > c {
                if k == 3 {
                    lines.extend(shape.packed.iter().cloned());
                }
                lines.push(format!(
                    "{key}: {n} {what}, over its ceiling of {c}, which only shrinks: \
                     split the function, or name the inputs in a struct"
                ));
            } else if n < c && exact {
                lines.push(format!(
                    "{key}: {n} {what}, under its ceiling of {c}: lower its entry"
                ));
            }
        }
        if !lines.is_empty() {
            let [a, b, c, d] = shape.counts;
            lines.push(if shape.counts == none.counts {
                format!("now: no entry for {key}")
            } else {
                format!("now: {key} {a} {b} {c} {d}")
            });
            out.push(lines.join("\n"));
        }
    }
    out
}

/// Every member's shape, from its sources: a file is the deepest member's
/// whose directory holds it.
fn workspace_shapes() -> BTreeMap<String, Shape> {
    let root = workspace_root();
    let members: Vec<String> = workspace_members()
        .iter()
        .map(|m| m.strip_prefix(&root).unwrap_or(m).display().to_string())
        .collect();
    let mut found = BTreeMap::new();
    for (path, text) in workspace_sources() {
        let holds = |m: &&String| {
            path.strip_prefix(m.as_str())
                .is_some_and(|r| r.starts_with('/'))
        };
        let member = members.iter().filter(holds).max_by_key(|m| m.len());
        read(&path, &text, member.expect("a member's file"), &mut found);
    }
    found
}

#[test]
fn every_member_is_within_its_shape_ceilings() {
    let failures = failures(&workspace_shapes(), &ceilings(CEILINGS), EXACT);
    assert!(
        failures.is_empty(),
        "CEILINGS of doc_check/tests/shape_ceilings.rs:\n{}",
        failures.join("\n\n")
    );
}

#[test]
fn the_ceilings_are_in_order_one_entry_a_side() {
    let table = ceilings(CEILINGS);
    assert!(table.windows(2).all(|w| w[0].0 < w[1].0));
    let sides = |k: &String| k.ends_with(" code") || k.ends_with(" tests");
    assert!(table.iter().all(|(k, c)| sides(k) && *c != [0; 4]));
}

/// The shapes of one planted source of member `a`.
fn planted(path: &str, text: &str) -> BTreeMap<String, Shape> {
    let mut found = BTreeMap::new();
    read(path, text, "a", &mut found);
    found
}

/// The counts of `text` as code of member `a`.
fn counts(text: &str) -> [usize; 4] {
    let found = planted("a/src/x.rs", text);
    found.get("a code").map_or([0; 4], |s| s.counts)
}

#[test]
fn a_count_off_its_ceiling_fails_with_the_entry_to_paste() {
    let found = planted(
        "a/src/x.rs",
        "#[expect(clippy::too_many_lines, reason = \"r\")]\nfn f((x, y): (u8, u8), z: u8) {}\n",
    );
    let at = |table: &str, exact: bool| failures(&found, &ceilings(table), exact).join("\n");
    assert_eq!(at("a code 1 0 0 1", true), "");
    // Over: the tuple count's message shows the arity the tuple hides.
    let over = at("a code 1 0 0 0", true);
    assert!(over.contains("over its ceiling of 0"), "{over}");
    assert!(
        over.contains("a/src/x.rs:2 f: 2 parameters, 3 with"),
        "{over}"
    );
    // Under: exact fails with the entry, a maximum passes.
    let under = at("a code 3 0 0 1", true);
    assert!(under.contains("lower its entry"), "{under}");
    assert!(under.ends_with("\nnow: a code 1 0 0 1"), "{under}");
    assert_eq!(at("a code 3 0 0 1", false), "");
    // An unlisted member fails, and so does an entry with nothing left.
    let unlisted = at("", true);
    assert!(
        unlisted.contains("1 too_many_lines, over its ceiling of 0"),
        "{unlisted}"
    );
    let gone = at("a code 1 0 0 1\nb tests 0 1 0 0", true);
    assert!(gone.ends_with("now: no entry for b tests"), "{gone}");
}

#[test]
fn a_suppression_counts_once_for_each_shape_lint_it_names() {
    let both = "#[expect(\n    clippy::too_many_arguments,\n    clippy::type_complexity,\n    \
                reason = \"not too_many_lines\"\n)]\nfn f() {}\n";
    assert_eq!(counts(both), [0, 1, 1, 0]);
    let inner = "#![cfg_attr(x, expect(clippy::too_many_lines, reason = \"r\"))]\n";
    assert_eq!(counts(inner), [1, 0, 0, 0]);
    let allow = "#[allow(clippy::too_many_lines, reason = \"r\")]\nfn f() {}\n";
    assert_eq!(counts(allow), [1, 0, 0, 0]);
    assert_eq!(
        counts("#[deny(clippy::too_many_lines)]\nfn f() {}\n"),
        [0; 4]
    );
    assert_eq!(counts("// #[expect(clippy::too_many_lines)]\n"), [0; 4]);
}

#[test]
fn a_tuple_packed_parameter_counts_and_a_closure_s_does_not() {
    let packed = |text: &str| counts(text)[3];
    for one in [
        "fn f(p: (u8, u8)) {}",
        "fn f((a, b): Pair) {}",
        "fn f(&self, p: &'a mut (Vec<u8>, HashMap<u8, u8>),) {}",
        "fn f<F: Fn(u8) -> u8>(#[cfg(x)] &(a, b): &(u8, u8), g: F) {}",
        "trait T { fn f(p: (u8, u8)); }",
        "impl X { fn f(p: (u8, u8)) {} }",
        "impl T for X { fn g() { fn f(p: (u8, u8)) {} } }",
    ] {
        assert_eq!(packed(one), 1, "{one}");
    }
    for none in [
        "fn f() { let g = |(a, b): (u8, u8), c: (u8, u8)| a; }",
        "fn f(p: (u8), q: (u8,), g: &(dyn Fn(u8, u8) + Sync), h: HashMap<u8, u8>) {}",
        "fn f(p: &[(u8, u8)], g: impl Fn((u8, u8)), P(a, b): P, X::Q { a, b }: Q) {}",
        "impl<F: for<'a> G<'a>> T for X<F> { fn f(p: (u8, u8)) {} }",
        "macro_rules! m { () => { fn f(p: (u8, u8)) {} }; }",
        "cases! { fn f(p: (u8, u8)) {} }",
    ] {
        assert_eq!(packed(none), 0, "{none}");
    }
    assert_eq!(
        arity("((&[f64], &[f64]), [&mut [f64]; 8], (H, &mut [f64]))"),
        5
    );
}

#[test]
fn test_code_has_an_entry_of_its_own() {
    let f = "fn f(p: (u8, u8)) {}\n";
    let mixed = format!("{f}#[cfg(test)]\nmod tests {{\n{f}{f}}}\n");
    let found = planted("a/src/x.rs", &mixed);
    assert_eq!(found["a code"].counts, [0, 0, 0, 1]);
    assert_eq!(found["a tests"].counts, [0, 0, 0, 2]);
    assert_eq!(planted("a/tests/x.rs", f)["a tests"].counts, [0, 0, 0, 1]);
}
