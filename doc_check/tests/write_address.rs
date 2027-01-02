//! One rule of the register (`docs/rules.md`) that a scan of the Rust
//! sources holds, failing with the file and line of every departure:
//!
//! - **A call takes a device end's address through `write_address`**
//!   (`docs/testing.md`, "Postconditions and invariants"):
//!   `DeviceSliceMut::as_mut_ptr` is reached through the wrapper of the
//!   trait's contract, which drops `#[track_caller]`, so a `DeviceBuf`
//!   reached whole while a tenant is carved would refuse at the trait and
//!   not at the caller's line. `fb_core_gpu::device::write_address` asks
//!   `as_ptr` first and keeps the refusal at the caller's line, so no source
//!   but the one that defines it ([`DEFINES`]) calls `.as_mut_ptr()` on a
//!   device end.
//!
//! A device end is a parameter of a `fn` whose type names `DeviceSliceMut`
//! (`&mut impl DeviceSliceMut<f64>`, `Angles<'_, impl DeviceSliceMut<f64>,
//! …>`) or a generic the `fn` bounds by it, in its generics or its `where`
//! clause (`D: DeviceSliceMut<i32>`, then `&mut D` or `Schedule<D>`); a
//! tuple pattern over a tuple type is read element by element. A call is
//! `<receiver>.as_mut_ptr(` whose receiver is a path of fields rooted at
//! such a parameter (`eri`, `angles.cos`, `schedule.dev`), anywhere in that
//! `fn`'s body.
//!
//! It is a text scan, so it misses a device end that is no parameter (a
//! local bound to `part_mut(…)`, a `DeviceBuf` field of `self`), a trait
//! bound spelled through an alias or a supertrait, a receiver that is not a
//! plain path (`(*x).as_mut_ptr()`, `v[0].as_mut_ptr()`), and a call
//! through the trait's path (`DeviceSliceMut::as_mut_ptr(x)`). A struct
//! parameter with a device type argument counts every field as a device
//! end. Tier 3: it reads files and nothing else.

#![forbid(unsafe_code)]

use fb_doc_check::{code_only, fn_items, is_ident, line_of, words, workspace_sources};

/// The source that defines `write_address` and the trait, the one that
/// may reach `as_mut_ptr` directly.
const DEFINES: &str = "core/gpu/src/device/slice.rs";

/// The trait whose implementors are device ends.
const TRAIT: &str = "DeviceSliceMut";

/// The call the rule routes through `write_address`.
const CALL: &str = ".as_mut_ptr";

/// `text` cut at each comma outside every `()`, `[]`, `{}` and `<>`, each
/// piece trimmed and the empty ones dropped. A `->` is no bracket.
fn top_level_split(text: &str) -> Vec<&str> {
    let b = text.as_bytes();
    let (mut depth, mut from, mut out) = (0i32, 0, Vec::new());
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'(' | b'[' | b'{' | b'<' => depth += 1,
            b'>' if i > 0 && b[i - 1] == b'-' => {}
            b')' | b']' | b'}' | b'>' => depth -= 1,
            b',' if depth == 0 => {
                out.push(text[from..i].trim());
                from = i + 1;
            }
            _ => {}
        }
    }
    out.push(text[from..].trim());
    out.retain(|p| !p.is_empty());
    out
}

/// Whether `text` names any of `names` as a whole identifier.
fn names_any(text: &str, names: &[&str]) -> bool {
    words(text).iter().any(|(_, w)| names.contains(w))
}

/// The generics a `fn` bounds by [`TRAIT`]: each clause `Name: bounds` of
/// its generic list or its `where` clause whose bounds name it.
fn device_generics(clauses: &str) -> Vec<&str> {
    top_level_split(clauses)
        .into_iter()
        .filter_map(|c| {
            let (name, bounds) = c.split_once(':')?;
            let name = name.trim();
            let plain = !name.is_empty() && name.bytes().all(is_ident);
            (plain && !bounds.starts_with(':') && names_any(bounds, &[TRAIT])).then_some(name)
        })
        .collect()
}

/// The `:` that separates a parameter's pattern from its type: the first
/// outside every bracket that is not half of a `::`.
fn type_colon(param: &str) -> Option<usize> {
    let b = param.as_bytes();
    let mut depth = 0i32;
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'(' | b'[' | b'{' | b'<' => depth += 1,
            b')' | b']' | b'}' | b'>' => depth -= 1,
            b':' if depth == 0 => {
                let paired = b.get(i + 1) == Some(&b':') || (i > 0 && b[i - 1] == b':');
                if !paired {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// The inside of `text` when the whole of it is one parenthesized tuple.
fn tuple_inside(text: &str) -> Option<&str> {
    let t = text.trim();
    let inner = t.strip_prefix('(')?.strip_suffix(')')?;
    // `(a)(b)` is no single tuple: the first `(` must close at the end.
    let mut depth = 0i32;
    for c in inner.bytes() {
        match c {
            b'(' => depth += 1,
            b')' if depth == 0 => return None,
            b')' => depth -= 1,
            _ => {}
        }
    }
    Some(inner)
}

/// The identifiers `pattern` binds whose part of `ty` names a device type
/// (`device`: [`TRAIT`] and the generics it bounds), into `out`. A tuple
/// pattern over a tuple type of the same arity is read element by element;
/// any other pattern binds a device end in each of its identifiers when its
/// type names one.
fn device_bindings<'c>(pattern: &'c str, ty: &str, device: &[&str], out: &mut Vec<&'c str>) {
    if let (Some(p), Some(t)) = (tuple_inside(pattern), tuple_inside(ty)) {
        let (ps, ts) = (top_level_split(p), top_level_split(t));
        if ps.len() == ts.len() {
            for (p, t) in ps.into_iter().zip(ts) {
                device_bindings(p, t, device, out);
            }
            return;
        }
    }
    if names_any(ty, device) {
        out.extend(
            words(pattern)
                .into_iter()
                .map(|(_, w)| w)
                .filter(|w| !matches!(*w, "mut" | "ref" | "_")),
        );
    }
}

/// The root of the receiver of the call whose `.` is at `dot`: the first
/// identifier of the path of fields that ends there, or `None` when the
/// receiver is no plain path.
fn receiver_root(code: &str, dot: usize) -> Option<&str> {
    let b = code.as_bytes();
    let mut start = dot;
    while start > 0 && (is_ident(b[start - 1]) || b[start - 1] == b'.') {
        start -= 1;
    }
    let path = &code[start..dot];
    let root = path.split('.').next()?;
    let plain = !root.is_empty() && !root.as_bytes()[0].is_ascii_digit();
    plain.then_some(root)
}

/// Each direct `.as_mut_ptr(` on a device end in `code` ([`code_only`]),
/// as the byte of its `.` and the receiver's root.
fn direct_calls(code: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for f in fn_items(code) {
        let Some((open, close)) = f.body else {
            continue;
        };
        let generics = &code[f.at..f.params.0];
        let generics = generics.find('<').map_or("", |g| &generics[g + 1..]);
        let generics = generics.rfind('>').map_or("", |g| &generics[..g]);
        let signature_tail = &code[f.params.1..open];
        let where_clause = signature_tail
            .find("where")
            .map_or("", |w| &signature_tail[w + "where".len()..]);
        let mut device = vec![TRAIT];
        device.extend(device_generics(generics));
        device.extend(device_generics(where_clause));
        let mut ends = Vec::new();
        for param in top_level_split(&code[f.params.0..f.params.1]) {
            if let Some(colon) = type_colon(param) {
                device_bindings(&param[..colon], &param[colon + 1..], &device, &mut ends);
            }
        }
        let body = &code[open..close];
        for (k, _) in body.match_indices(CALL) {
            let after = body[k + CALL.len()..].trim_start();
            let ends_word = !body
                .as_bytes()
                .get(k + CALL.len())
                .is_some_and(|&c| is_ident(c));
            if !ends_word || !after.starts_with('(') {
                continue;
            }
            if let Some(root) = receiver_root(body, k).filter(|r| ends.contains(r)) {
                out.push((open + k, root.to_owned()));
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Every direct call in `files`, as `file:line` and what to write instead.
fn failures(files: &[(String, String)]) -> Vec<String> {
    let mut out = Vec::new();
    for (path, text) in files {
        if path == DEFINES {
            continue;
        }
        let code = code_only(text);
        for (at, root) in direct_calls(&code) {
            out.push(format!(
                "{path}:{}: `{root}…{CALL}()` on a device end; take it through \
                 `fb_core_gpu::device::write_address`",
                line_of(&code, at)
            ));
        }
    }
    out
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn every_device_end_is_written_through_write_address() {
    let failures = failures(&workspace_sources());
    assert!(
        failures.is_empty(),
        "a device end's write address taken directly, which locates a \
         `DeviceBuf`'s refusal at the trait's wrapper and not at the caller \
         (docs/testing.md, \"Postconditions and invariants\"):\n{}",
        failures.join("\n")
    );
}

#[test]
fn the_scan_sees_each_form() {
    let planted = |text: &str| failures(&[("planted.rs".to_owned(), text.to_owned())]);
    let caught = [
        "fn f(x: &mut impl DeviceSliceMut<f64>) {\n    let _ = x.as_mut_ptr();\n}",
        "fn f<D: DeviceSliceMut<i32>>(x: &mut D) {\n    let _ = x.as_mut_ptr();\n}",
        "fn f<D>(x: &mut D)\nwhere\n    D: Copy + DeviceSliceMut<i32>,\n{\n    let _ = x.as_mut_ptr ();\n}",
        "fn f((a, b): (&mut Vec<f64>, &mut impl DeviceSliceMut<f64>)) {\n    let _ = b.as_mut_ptr();\n}",
        "fn f(angles: Angles<'_, impl DeviceSliceMut<f64>>) {\n    let _ = angles.cos.as_mut_ptr();\n}",
        "fn f<D: DeviceSliceMut<i32>>(s: &Schedule<D>) {\n    let _ = s.dev.as_mut_ptr();\n}",
        "fn f(x: &mut impl fb_core_gpu::device::DeviceSliceMut<f64>) {\n    let _ = x.as_mut_ptr();\n}",
    ];
    for text in caught {
        let found = planted(text);
        assert_eq!(found.len(), 1, "{text}\n{found:?}");
        assert!(found[0].starts_with("planted.rs:"), "{found:?}");
    }
    let clean = [
        // Through the function the rule asks for.
        "fn f(x: &mut impl DeviceSliceMut<f64>) {\n    let _ = write_address(x, stream);\n}",
        // A host end, by its own trait or a generic it bounds.
        "fn f<H: HostSliceMut<i32>>(h: &mut H) {\n    let _ = h.as_mut_ptr();\n}",
        // The host half of a tuple whose other half is a device end.
        "fn f((a, b): (&mut Vec<f64>, &mut impl DeviceSliceMut<f64>)) {\n    let _ = a.as_mut_ptr();\n}",
        // A local, and a name that only begins with the call's.
        "fn f(x: &mut impl DeviceSliceMut<f64>) {\n    let mut v = vec![0.0];\n    let _ = v.as_mut_ptr();\n    let _ = x.as_mut_ptr_range;\n}",
        // In a comment or a string.
        "fn f(x: &mut impl DeviceSliceMut<f64>) {\n    // x.as_mut_ptr()\n    let _ = \"x.as_mut_ptr()\";\n}",
    ];
    for text in clean {
        let found = planted(text);
        assert!(found.is_empty(), "{text}\n{found:?}");
    }
    let defines = "fn write_address(of: &mut impl DeviceSliceMut<f64>) {\n    of.as_mut_ptr();\n}";
    assert_eq!(
        failures(&[(DEFINES.to_owned(), defines.to_owned())]),
        [] as [String; 0]
    );
}
