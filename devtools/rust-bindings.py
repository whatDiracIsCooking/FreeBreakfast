#!/usr/bin/env python3
"""Generate each kernel library's -sys bindings from its C header.

    devtools/rust-bindings.py           # rewrite every bindings file
    devtools/rust-bindings.py --check   # exit 1, with a diff, if any is stale
    devtools/rust-bindings.py --root D  # the same over the tree at D, not this one

A kernel library's one C header is <module>/kernels/fb_<module>.h, and
its bindings are <module>/sys/src/bindings.rs, committed, or
<module>/gpu/src/bindings.rs for a module with no sys/, whose one crate
holds its bindings and its safe layer together (fb-recipes, fb-mp2, and
fb-core-gpu over the runtime's own core/kernels/)
(docs/gpu_layer.md, "Build"). The tier-3 test in device_check runs
this with --check, so a header changed without its bindings fails there.

A header every library shares (SHARED below: device_headers/fb_launch.h)
is not inlined into each module's bindings. It has one Rust home, a crate
every -sys crate already depends on, and is generated as a bindings file of
its own there (core/kernel_abi/src/bindings.rs), checked the same way; a
module header that includes it opens its bindings with a `pub use` of every
name it defines, so the names stay in each -sys crate's API
(docs/gpu_layer.md, "From bridge to C ABI"). In that home, a typedef in
PROMOTED is a Rust newtype rather than an alias, and the header's constants
of it are values of the newtype.

THE ABI VERSION IS HELD. A module header defines FB_<MODULE>_ABI_VERSION,
bumped with any change to a declaration it reaches (docs/gpu_layer.md,
"What the port changes"). Its bindings record, beside the version, a digest
of those declarations: its own, its inlined includes' and its shared
headers', each as parsed, every comment and the version's own #define left
out. A header whose declarations no longer match the recorded digest while
its version has not gone up is refused, in both modes, and nothing is
written: the tier-3 test fails, and no regeneration gets past it.

WHY NOT BINDGEN. The design names bindgen, but the devcontainer ships neither
bindgen nor libclang's Python bindings, and adding either is a new toolchain
dependency for one header. So this does what WarpWraps' C ABI generator does
for its own (deps/WarpWraps/src/capi/generate.py, spec/fragments.py): it reads
the header as text with stdlib `re`, no clang. That is sound only because the
headers it reads are held to a small, plain-C grammar, and anything outside it
is an error rather than a guess:

- `#include "x.h"`, followed when x.h is beside the including file, under
  the library's kernels/ directory or in device_headers; any other
  include (the C ABI's own common.h, the standard headers) is not read, and
  the types it supplies are EXTERNAL below.
- `#define NAME ((type)literal)`: a typed integer constant.
- `typedef <type> name;`: an integer alias.
- `typedef struct name {` ... `} name;`: a plain struct, one `<type> field;`
  or `<type> *field;` per line, which becomes a `#[repr(C)]` struct of the
  same fields in the same order, so the two layouts follow one rule.
- `<type> name(<type> arg, ...);`: a function, on one or more lines. The
  two ABI entries every module header declares, `fb_<module>_abi_version`
  and `fb_<module>_backend` (docs/gpu_layer.md, "What the port
  changes"), take no arguments and call no runtime, so they are bound as
  `safe fn` and a crate's load check calls them with no `unsafe`; every
  other function stays unsafe to call.
- `///` comments, carried to the next item as its doc comment.

Everything else -- `#pragma once`, include guards, the `extern "C"` braces,
`/* */` comments -- is skipped. stdlib only, so it runs wherever python3 does.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEVICE_HEADERS = REPO / "device_headers"

# The C types the grammar allows, as Rust spells them.
SCALARS = {
    "void": "core::ffi::c_void",
    "bool": "bool",
    "double": "f64",
    "float": "f32",
    "int8_t": "i8",
    "int16_t": "i16",
    "int32_t": "i32",
    "int64_t": "i64",
    "uint8_t": "u8",
    "uint16_t": "u16",
    "uint32_t": "u32",
    "uint64_t": "u64",
    "size_t": "usize",
}

# Types a header takes from a library the crate already depends on, and the
# Rust path that crate binds them at.
EXTERNAL = {"wwr_stream": "wwr_sys::wwr_stream", "wwr_half": "wwr_sys::wwr_half"}

# Headers every kernel library shares: the crate each is bound in, which every
# -sys crate depends on, and the bindings file generated there. A shared header
# declares types and constants only, so its home links nothing.
SHARED = {
    DEVICE_HEADERS / "fb_launch.h": (
        "fb_kernel_abi",
        REPO / "core" / "kernel_abi" / "src" / "bindings.rs",
    ),
}

# Typedefs a shared header's home binds as a newtype it defines beside the
# generated file (a `#[repr(transparent)]` struct over the typedef's scalar,
# so still FFI-safe as a return type), rather than as an alias of the scalar.
PROMOTED = {"fb_launch_status": "crate::LaunchStatus"}

IDENT = r"[A-Za-z_]\w*"
INCLUDE = re.compile(r'#include\s+"([^"]+)"')
DEFINE = re.compile(rf"#define\s+({IDENT})\s+\(\(({IDENT})\)\s*(-?\s*\d+)\)\s*$")
TYPEDEF = re.compile(rf"typedef\s+({IDENT})\s+({IDENT})\s*;")
STRUCT_OPEN = re.compile(rf"typedef\s+struct\s+({IDENT})\s*\{{")
STRUCT_CLOSE = re.compile(rf"\}}\s*({IDENT})\s*;")
FIELD = re.compile(rf"(const\s+)?({IDENT})\s*(\*?)\s*({IDENT})\s*;")
FUNCTION = re.compile(rf"({IDENT}(?:\s*\*)?)\s*\b({IDENT})\s*\(([^)]*)\)\s*;", re.S)
PARAM = re.compile(rf"(const\s+)?({IDENT})\s*(\*?)\s*({IDENT})")


ABI_VERSION = re.compile(r"FB_[A-Z0-9_]+_ABI_VERSION")
STAMP = re.compile(
    r"^// (FB_[A-Z0-9_]+_ABI_VERSION) (\d+) covers the declarations "
    r"with digest ([0-9a-f]{16})\b",
    re.M,
)


class HeaderError(Exception):
    pass


def set_root(root: Path) -> None:
    """Reads and writes the tree under `root` instead of this one: for the
    tier-3 test, which edits a copy."""
    global REPO, DEVICE_HEADERS, SHARED
    REPO = root.resolve()
    DEVICE_HEADERS = REPO / "device_headers"
    SHARED = {
        DEVICE_HEADERS / "fb_launch.h": (
            "fb_kernel_abi",
            REPO / "core" / "kernel_abi" / "src" / "bindings.rs",
        ),
    }


class Module:
    """One header's items, in the order they first appear."""

    def __init__(self, root: Path, home: Path | None = None) -> None:
        # The library's kernels/ directory, an include's second search base.
        self.root = root
        # The shared header being bound in its home, or None for a module's.
        self.home = home
        self.aliases: dict[str, str] = {}
        self.structs: set[str] = set()
        self.items: list[str] = []
        self.functions: list[str] = []
        self.externals: set[str] = set()
        self.seen: set[Path] = set()
        # Every name an item defines, in order: what a shared header exports.
        self.names: list[str] = []
        # Per shared home's crate, the names re-exported from it.
        self.imports: dict[str, list[str]] = {}
        # Every declaration read, as parsed, in order, comments left out:
        # what the ABI version covers.
        self.decls: list[str] = []
        # The header's FB_<MODULE>_ABI_VERSION: its name and value.
        self.abi: tuple[str, int] | None = None
        # The ABI entries declared so far, bound as safe functions.
        self.entries: set[str] = set()

    def abi_entries(self) -> set[str]:
        """The two ABI entries this module's header declares, named from
        its FB_<MODULE>_ABI_VERSION; none before that is read."""
        if not self.abi:
            return set()
        stem = self.abi[0].removeprefix("FB_").removesuffix("_ABI_VERSION").lower()
        return {f"fb_{stem}_abi_version", f"fb_{stem}_backend"}

    def rust_type(self, name: str, pointer: bool, const: bool, where: str) -> str:
        if name in SCALARS:
            base = SCALARS[name]
        elif name in self.aliases or name in self.structs:
            base = name
        elif name in EXTERNAL:
            self.externals.add(name)
            base = name
        else:
            raise HeaderError(f"{where}: unknown type '{name}'")
        if pointer:
            return f"*{'const' if const else 'mut'} {base}"
        if name == "void":
            raise HeaderError(f"{where}: a bare void is only a return type")
        return base


def doc_lines(doc: list[str], indent: str) -> list[str]:
    return [f"{indent}///{line}" if line else f"{indent}///" for line in doc]


def read_header(path: Path, module: Module) -> None:
    path = path.resolve()
    if path in module.seen:
        return
    module.seen.add(path)
    where_file = path.relative_to(REPO)
    text = path.read_text()
    # /* */ comments go first, each kept as its newlines, so line numbers hold.
    text = re.sub(
        r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S
    )
    doc: list[str] = []
    pending = ""
    pending_line = 0
    # The struct being read: its name, doc, fields so far and their
    # declarations as parsed.
    struct: tuple[str, list[str], list[str], list[str]] | None = None
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        where = f"{where_file}:{number}"
        if struct and line and not line.startswith("//"):
            name, struct_doc, fields, decls = struct
            m = STRUCT_CLOSE.fullmatch(line)
            if m:
                if m.group(1) != name:
                    raise HeaderError(f"{where}: struct {name} closed as {m.group(1)}")
                module.items += [
                    *doc_lines(struct_doc, ""),
                    "#[repr(C)]",
                    "#[derive(Debug, Clone, Copy)]",
                    f"pub struct {name} {{",
                    *fields,
                    "}",
                ]
                module.structs.add(name)
                module.names.append(name)
                module.decls.append(f"struct {name} {{ {' '.join(decls)} }}")
                struct = None
                continue
            f = FIELD.fullmatch(line)
            if not f:
                raise HeaderError(f"{where}: a struct field must be <type> [*]name;")
            const, ctype, star, fname = f.groups()
            rtype = module.rust_type(ctype, bool(star), bool(const), where)
            fields += [*doc_lines(doc, "    "), f"    pub {fname}: {rtype},"]
            decls.append(f"{const or ''}{ctype}{star} {fname};")
            doc = []
            continue
        if pending:
            pending += " " + line
            if ";" in line:
                add_function(pending, module, doc, f"{where_file}:{pending_line}")
                doc, pending = [], ""
            continue
        if line.startswith("///"):
            doc.append(line[3:])
            continue
        if not line or line.startswith("//"):
            continue
        if line.startswith("#include"):
            m = INCLUDE.match(line)
            if m:
                for base in (path.parent, module.root, DEVICE_HEADERS):
                    if (base / m.group(1)).is_file():
                        include(base / m.group(1), module, where)
                        break
            continue
        if line.startswith("#define"):
            m = DEFINE.match(line)
            if not m:
                raise HeaderError(f"{where}: a #define must be NAME ((type)integer)")
            name, ctype, value = m.groups()
            value = value.replace(" ", "")  # clang-format writes (t) - 2
            rtype = module.rust_type(ctype, False, False, where)
            if ctype in PROMOTED:
                value = f"{PROMOTED[ctype]}({value})"
            module.items += [
                *doc_lines(doc, ""),
                f"pub const {name}: {rtype} = {value};",
            ]
            module.names.append(name)
            if ABI_VERSION.fullmatch(name) and module.home is None:
                if module.abi:
                    raise HeaderError(f"{where}: a second ABI version, {name}")
                module.abi = (name, int(value))
            else:
                module.decls.append(f"#define {name} (({ctype}){value})")
            doc = []
            continue
        if line.startswith("#") or line in ('extern "C" {', "}"):
            continue
        if line.startswith("typedef struct"):
            m = STRUCT_OPEN.fullmatch(line)
            if not m:
                raise HeaderError(f"{where}: a struct opens as typedef struct name {{")
            struct, doc = (m.group(1), doc, [], []), []
            continue
        if line.startswith("typedef"):
            m = TYPEDEF.fullmatch(line)
            if not m or m.group(1) not in SCALARS:
                raise HeaderError(f"{where}: a typedef must alias a scalar type")
            target, name = m.groups()
            if name in PROMOTED and module.home is None:
                raise HeaderError(
                    f"{where}: {name} is promoted only in a shared header"
                )
            module.aliases[name] = SCALARS[target]
            module.items += [
                *doc_lines(doc, ""),
                f"pub type {name} = {PROMOTED.get(name, SCALARS[target])};",
            ]
            module.names.append(name)
            module.decls.append(f"typedef {target} {name};")
            doc = []
            continue
        pending, pending_line = line, number
        if ";" in line:
            add_function(pending, module, doc, where)
            doc, pending = [], ""
    if pending:
        raise HeaderError(f"{where_file}:{pending_line}: unterminated declaration")
    if struct:
        raise HeaderError(f"{where_file}: struct {struct[0]} is never closed")


def include(path: Path, module: Module, where: str) -> None:
    """Reads an included header: inlined, or, a shared header outside its own
    home, read on its own and its names re-exported from that home."""
    path = path.resolve()
    if path not in SHARED or path == module.home or path in module.seen:
        read_header(path, module)
        return
    module.seen.add(path)
    shared = Module(path.parent, home=path)
    read_header(path, shared)
    if shared.functions or shared.externals:
        raise HeaderError(f"{where}: a shared header declares types and constants only")
    module.aliases.update(shared.aliases)
    module.structs |= shared.structs
    module.imports.setdefault(SHARED[path][0], []).extend(shared.names)
    module.decls += shared.decls


def add_function(decl: str, module: Module, doc: list[str], where: str) -> None:
    m = FUNCTION.fullmatch(decl.strip())
    if not m:
        raise HeaderError(f"{where}: not a declaration this grammar reads: {decl!r}")
    ret, name, params = m.groups()
    ret_pointer = ret.endswith("*")
    ret_type = module.rust_type(ret.rstrip("* "), ret_pointer, False, where)
    args = []
    if params.strip() not in ("", "void"):
        for param in params.split(","):
            p = PARAM.fullmatch(param.strip())
            if not p:
                raise HeaderError(f"{where}: unreadable parameter {param.strip()!r}")
            const, ctype, star, pname = p.groups()
            args.append(
                f"{pname}: {module.rust_type(ctype, bool(star), bool(const), where)}"
            )
    returns = "" if ret == "void" else f" -> {ret_type}"
    safe = ""
    if name in module.abi_entries():
        if args:
            raise HeaderError(f"{where}: the ABI entry {name} takes no arguments")
        safe = "safe "
        module.entries.add(name)
    module.functions += [
        *doc_lines(doc, "    "),
        f"    pub {safe}fn {name}({', '.join(args)}){returns};",
    ]
    module.names.append(name)
    module.decls.append(" ".join(decl.split()))


class Abi:
    """A module header's ABI version and the digest of the declarations it
    covers."""

    def __init__(self, name: str, version: int, digest: str) -> None:
        self.name, self.version, self.digest = name, version, digest

    def stamp(self) -> list[str]:
        return [
            f"// {self.name} {self.version} covers the declarations with digest "
            f"{self.digest};",
            "// devtools/rust-bindings.py refuses a change to them without a bump.",
        ]

    def refusal(self, header: Path, old: str) -> str | None:
        """Why the bindings in `old` cannot be replaced: the declarations
        moved from the digest recorded there while the version did not go
        up. None when they can, or when `old` records nothing yet."""
        m = STAMP.search(old)
        if not m or m.group(1) != self.name or m.group(3) == self.digest:
            return None
        if self.version > int(m.group(2)):
            return None
        return (
            f"{header.relative_to(REPO)}: its declarations changed since "
            f"{self.name} {m.group(2)}, but it is still {self.version}: bump it "
            '(docs/gpu_layer.md, "What the port changes")'
        )


def render(header: Path) -> tuple[str, Abi | None]:
    home = header.resolve() if header.resolve() in SHARED else None
    module = Module(header.parent, home)
    read_header(header, module)
    if home and (module.functions or module.externals):
        raise HeaderError(
            f"{header}: a shared header declares types and constants only"
        )
    rel = header.relative_to(REPO)
    abi = None
    if not home:
        want = f"FB_{header.stem.removeprefix('fb_').upper()}_ABI_VERSION"
        if not module.abi or module.abi[0] != want:
            raise HeaderError(f"{rel}: defines no {want}")
        digest = hashlib.sha256("\n".join(module.decls).encode()).hexdigest()[:16]
        abi = Abi(want, module.abi[1], digest)
        if missing := sorted(module.abi_entries() - module.entries):
            raise HeaderError(f"{rel}: declares no {', '.join(missing)} after {want}")
    lines = [
        f"// GENERATED by devtools/rust-bindings.py from {rel} -- do not edit.",
        "// Regenerate with `devtools/rust-bindings.py`; device_check's",
        "// tier-3 test fails while this file and the header disagree.",
    ]
    lines += (abi.stamp() if abi else []) + [""]
    lines += [f"pub use {EXTERNAL[name]};" for name in sorted(module.externals)]
    for crate, names in module.imports.items():
        lines += [f"pub use {crate}::{{"] + [f"    {n}," for n in names] + ["};"]
    if module.externals or module.imports:
        lines.append("")
    lines += module.items
    if module.functions:
        lines += ["", 'unsafe extern "C" {', *module.functions, "}"]
    return "\n".join(lines) + "\n", abi


def modules() -> list[tuple[Path, Path]]:
    """Each shared header and each kernel library's, and the bindings
    generated from it."""
    found = [(header, out) for header, (_, out) in SHARED.items()]
    for kernels in sorted(REPO.glob("*/kernels")):
        name = kernels.parent.name
        header = kernels / f"fb_{name}.h"
        if header.is_file():
            crate = kernels.parent / "sys"
            if not crate.is_dir():
                crate = kernels.parent / "gpu"
            found.append((header, crate / "src" / "bindings.rs"))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="diff instead of writing")
    parser.add_argument("--root", type=Path, help="the tree to read, not this one")
    args = parser.parse_args()
    check = args.check
    if args.root:
        set_root(args.root)
    pairs = modules()
    if len(pairs) == len(SHARED):
        print("rust-bindings: no */kernels/fb_*.h found", file=sys.stderr)
        return 2
    rendered = []
    refused = []
    for header, out in pairs:
        try:
            text, abi = render(header)
        except HeaderError as e:
            print(f"rust-bindings: {e}", file=sys.stderr)
            return 2
        old = out.read_text() if out.is_file() else ""
        if abi and (why := abi.refusal(header, old)):
            refused.append(why)
        rendered.append((header, out, text, old))
    for why in refused:
        print(f"rust-bindings: {why}", file=sys.stderr)
    if refused:
        return 2
    stale = 0
    for header, out, text, old in rendered:
        rel = out.relative_to(REPO)
        if old == text:
            print(f"rust-bindings: {rel} is current")
        elif check:
            stale += 1
            sys.stdout.writelines(
                difflib.unified_diff(
                    old.splitlines(keepends=True),
                    text.splitlines(keepends=True),
                    f"{rel} (committed)",
                    f"{rel} (from {header.relative_to(REPO)})",
                )
            )
        else:
            out.write_text(text)
            print(f"rust-bindings: wrote {rel}")
    if stale:
        print(
            f"rust-bindings: {stale} bindings file(s) stale; "
            "run devtools/rust-bindings.py"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
