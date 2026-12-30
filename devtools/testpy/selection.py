"""Selection: the paths that fire tier 4 (`WORKSPACE_PATHS`), the changed files
of a range, and the crates a change affects (docs/testing.md, "Selection: the
workspace graph is the selection graph").
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import subprocess
import tomllib
from contextlib import suppress
from pathlib import Path

from .cargo import (
    cargo_query,
    link_free_crates,
)
from .shared import (
    REPO_ROOT,
    load_metrics,
    say,
)

# What fires the push gate's tier 4. A submodule bump changes no path
# under these patterns, and its own hooks are its repository's business; the
# exclude is .pre-commit-config.yaml's, but for vendor/contracts/: the
# workspace builds the contracts crate from it ([patch.crates-io]), so
# it is build input and fires tier 4, while pre-commit's format hooks
# still leave upstream's code alone.
EXCLUDED = re.compile(
    r"^(vendor/(?!contracts/)|third_party/|deps/WarpWraps/|deps/FelizJueves/)"
)


# The workspace and its CMake project are the repository root's, so what
# fires tier 4 is a list of the root's paths: each member's module
# directory (its first path component, which holds its kernels and its -sys
# crate too; a member under tools/, beside the Python tools, its own
# directory), and the workspace's files beside them, its docs, examples,
# shared test data (tests/data/, not tests/pytest/ beside it, which is
# CI's pytest's), the compiled-in data/ and the patched contracts crate
# (vendor/contracts/) among them, whatever it is --
# Rust, a .cu, the CMake project, docs, docs/md2html.py (docs.yml runs it).
WORKSPACE_FILES = (
    "Cargo.toml",
    "Cargo.lock",
    ".cargo/",
    "clippy.toml",
    "CMakeLists.txt",
    "CMakePresets.json",
    "capi_dir.rs",
    "kernel_lib.rs",
    "device_headers/",
    "docs/",
    "examples/",
    "tests/data/",
    "data/",
    "vendor/contracts/",
    "README.md",
    "CLAUDE.md",
)


def workspace_dirs(manifest: Path) -> tuple[str, ...]:
    """The members' directories that fire tier 4, from the workspace
    manifest's `members`: each one's first path component, or the member's
    own directory under tools/. Empty when the manifest cannot be read."""
    try:
        members = tomllib.loads(manifest.read_text())["workspace"]["members"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return ()
    return tuple(
        sorted(
            {
                f"{m}/" if m.startswith("tools/") else f"{m.split('/')[0]}/"
                for m in members
            }
        )
    )


WORKSPACE_PATHS = re.compile(
    "|".join(
        "^" + re.escape(p) + ("" if p.endswith("/") else "$")
        for p in WORKSPACE_FILES + workspace_dirs(REPO_ROOT / "Cargo.toml")
    )
)


# devtools/rust-bindings.py fires it too: fb-device-check runs it and
# compares the committed bindings.
CARGO_FILES = re.compile(WORKSPACE_PATHS.pattern + r"|^devtools/rust-bindings\.py$")


# Files that lie in no crate but belong to one, determinator's path rules
# (docs/testing.md, "Selection"): a module's forked kernels belong to
# the crate beside them that declares `links` (<module>/sys/, or
# <module>/gpu/ for a module with no -sys crate, fb-recipes, fb-mp2, fb-cc,
# fb-ci and fb-core-gpu, whose core/kernels/ is the runtime's own library),
# and so to every crate that depends on it; no kernel library links
# another, which fb-doc-check's path_rules.rs holds; docs/ is read
# by fb-doc-check alone, and so is clippy.toml, which changes no test
# binary (cargo-lint, CI's, is its gate; fb-doc-check's tests read its
# lists), examples/ by fb-steps (whose tests run them through the binary),
# and devtools/rust-bindings.py by fb-device-check. Two more are read from
# the tree, not written here: tests/data/ belongs to the members whose
# sources reach it (data_readers), and Cargo.lock to the members whose
# resolved tree holds a package the change moved (lock_reach). Any other
# file outside every crate affects the whole workspace.
KERNELS_PATH = re.compile(r"^[^/]+/kernels/")


DOC_PATHS = re.compile(r"^docs/|^README\.md$|^CLAUDE\.md$|^clippy\.toml$")


EXAMPLES_PATH = re.compile(r"^examples/")


# The shared test data, the workspace root's tests/data/, and the lock.
DATA_DIR = "tests/data"


LOCK = "Cargo.lock"


class ChangedFiles(list):
    """The files of a change (changed_files), and what the change did to
    Cargo.lock where it is among them."""

    # The lock's packages the change added or altered, each as
    # `<name> <version>` (lock_changes); None where the two locks cannot
    # be told apart package by package, which selects every member.
    lock: frozenset[str] | None = None


def lock_packages(text: str) -> tuple[dict, dict[tuple, dict]]:
    """A Cargo.lock's text as what stands outside its packages, and each
    package's entry by its name, version and source. Raises ValueError,
    KeyError or TypeError on a text that is no lock."""
    doc = tomllib.loads(text)
    entries = {
        (e["name"], e["version"], e.get("source")): e for e in doc.pop("package", [])
    }
    return doc, entries


def lock_changes(old: str, new: str) -> frozenset[str] | None:
    """The packages a change of Cargo.lock from `old` to `new` can have
    moved under a member, as `<name> <version>`: each entry of `new` that
    `old` does not hold as it is (a new package, another version, another
    checksum, another list of dependencies). A package the change dropped
    is named by the entry that depended on it, whose list changed. None,
    which selects every member, where that does not hold: a text that is
    no lock, a change outside the packages (the lock's `version`), or a
    package dropped with no entry altered."""
    try:
        old_rest, old_entries = lock_packages(old)
        new_rest, new_entries = lock_packages(new)
    except (ValueError, KeyError, TypeError):
        return None
    changed = {k for k, e in new_entries.items() if old_entries.get(k) != e}
    if old_rest != new_rest or (not changed and old_entries.keys() - new_entries):
        return None
    return frozenset(f"{name} {version}" for name, version, _ in changed)


def lock_trees(meta: dict) -> dict[str, set[str]]:
    """Each workspace member's resolved tree, itself included, as
    `<name> <version>`: what `cargo tree -e normal,dev,build` lists for
    it, read from `cargo metadata`'s resolve graph, which holds every
    edge kind and every target."""
    label = {p["id"]: f"{p['name']} {p['version']}" for p in meta["packages"]}
    names = {p["id"]: p["name"] for p in meta["packages"]}
    deps = {n["id"]: [d["pkg"] for d in n["deps"]] for n in meta["resolve"]["nodes"]}
    trees = {}
    for member in meta["workspace_members"]:
        seen, todo = {member}, [member]
        while todo:
            for dep in deps.get(todo.pop(), []):
                if dep not in seen:
                    seen.add(dep)
                    todo.append(dep)
        trees[names[member]] = {label[i] for i in seen}
    return trees


def lock_reach(changed: frozenset[str] | None, meta: dict) -> set[str] | None:
    """The members whose resolved tree (lock_trees) holds one of `changed`,
    lock_changes' packages. None, every member, when `changed` is None or
    names a package no member's tree holds: the lock and the checkout's
    graph disagree, and nothing is concluded from that."""
    if changed is None:
        return None
    trees = lock_trees(meta)
    if changed - set().union(*trees.values()):
        return None
    return {member for member, tree in trees.items() if tree & changed}


# A run of path characters, a format string's braces among them.
PATH_TOKEN = re.compile(r"[\w.{}/-]+")


# The directories of a member no other member can depend on.
TEST_DIRS = ("tests/", "benches/", "examples/")


# A module a source declares under `#[cfg(test)]`: its `#[path]`, or its name.
TEST_MODULE = re.compile(
    r"#\[cfg\(test\)\]\s*(?:#\[path\s*=\s*\"([\w./-]+)\.rs\"\]\s*)?"
    r"(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;"
)


def reaches_data(token: str, root: Path, bases: list[str], *, walks: bool) -> bool:
    """Whether a path a member's source spells can name the shared data
    (DATA_DIR) of the workspace at `root`: through `..` from one of
    `bases`, the member's directory first, to the workspace root or into
    its tests/data/; or as a `tests/data` path that is not the member's
    own: one with no file of the member's behind it, or any in a file that
    climbs to the root another way (`walks`). A path that names a
    directory of the tree before its `tests/data` is that directory's, and
    a format string's placeholder after it is no file's name."""
    # A `..` with no path around it is Rust's range, not a directory.
    ends = (DATA_DIR, ".") if "/" in token else (DATA_DIR,)
    token = token.strip("/")
    if token.endswith(".") and not token.endswith(".."):
        token = token[:-1]
    if ".." in token.split("/"):
        for t in (token, token[token.index("..") :]):
            for base in bases:
                at = posixpath.normpath(posixpath.join(base, t))
                if at in ends or at.startswith(DATA_DIR + "/"):
                    return True
        return False
    if DATA_DIR not in token.strip("{}"):
        return False
    rest = token[token.index(DATA_DIR) :]
    head = token[: -len(rest)].strip("{}/")
    rest = rest.split("/{")[0]
    if head and (root / head).is_dir():
        return False
    return walks or (rest != DATA_DIR and not (root / bases[0] / rest).exists())


def data_readers(root: Path, dirs: dict[str, str]) -> dict[str, bool]:
    """The members whose sources reach the shared data, tests/data/ at the
    workspace root, found from the tree: each member a `.rs` or `.toml`
    under whose directory spells a path that can name it (reaches_data),
    read against the member's directory, the file's and the member's own
    tests/data/. The value says whether a member that depends on it reads
    the data through it: True unless every such spelling is test-only (a
    file under the member's tests/, benches/ or examples/, a comment or
    doc example, a `#[cfg(test)]` module's file, or a file's own test
    module), which no dependent compiles. `dirs` is member_dirs'."""
    readers: dict[str, bool] = {}
    for top in sorted(dirs):
        for here, subdirs, names in os.walk(root / top):
            rel = Path(here).relative_to(root).as_posix() + "/"
            subdirs[:] = [
                d
                for d in subdirs
                if d != "target" and not d.startswith(".") and f"{rel}{d}/" not in dirs
            ]
            texts = {}
            for name in names:
                if name.endswith((".rs", ".toml")):
                    with suppress(OSError, UnicodeDecodeError):
                        texts[name] = (Path(here) / name).read_text()
            test_only = {
                Path(path).name if path else mod
                for text in texts.values()
                for path, mod in TEST_MODULE.findall(text)
            }
            bases = [top.rstrip("/"), rel.rstrip("/"), f"{top}{DATA_DIR}"]
            in_tests = rel[len(top) :].startswith(TEST_DIRS)
            for name, text in texts.items():
                through = _reads_data(text, root, bases)
                if through is None:
                    continue
                gated = in_tests or Path(name).stem in test_only
                readers[dirs[top]] = readers.get(dirs[top], False) or (
                    through and not gated
                )
    return readers


# A file's test module: `#[cfg(test)]` and a `mod` opened below it, both at
# the margin. clippy's `items_after_test_module` leaves no item after it.
TEST_TAIL = re.compile(
    r"^#\[cfg\(test\)\]\n(?:#\[[^\n]*\]\n)*(?:pub(?:\([^)]*\))? )?mod \w+ \{", re.M
)


def _reads_data(text: str, root: Path, bases: list[str]) -> bool | None:
    """Whether one source's `text` reaches the shared data (reaches_data
    over each line's path tokens; in a comment, whose code is a doc
    example, over those with a `..` alone, the rest being prose): None
    where no line does, False where each line that does is a comment or
    in the file's test module (TEST_TAIL), True otherwise."""
    if ".." not in text and DATA_DIR not in text:
        return None
    walks = ".ancestors()" in text or '".."' in text
    tail = TEST_TAIL.search(text)
    library = text[: tail.start()].count("\n") if tail else len(text)
    found = None
    for at, line in enumerate(text.splitlines()):
        if ".." not in line and DATA_DIR not in line:
            continue
        comment = line.lstrip().startswith("//")
        tokens = [t for t in PATH_TOKEN.findall(line) if ".." in t or not comment]
        if any(reaches_data(t, root, bases, walks=walks) for t in tokens):
            found = bool(found) or not (comment or at >= library)
    return found


def kernels_sys_dir(f: str) -> str:
    """The directory of the crate that links the module whose kernels/
    holds `f`: <module>/kernels/... gives <module>/sys/, or <module>/gpu/
    where the module has no sys/ (fb-recipes, fb-mp2, fb-cc, fb-ci and
    fb-core-gpu, each one crate over its library)."""
    module = f.split("/")[0]
    if (REPO_ROOT / module / "sys").is_dir():
        return f"{module}/sys/"
    return f"{module}/gpu/"


def affected_crates(files: list[str] | None, meta: dict) -> set[str]:
    """The workspace members a diff can have broken: the crate each changed
    file lies in, and every member that depends on one of them, through any
    edge (a dev-dependent's tests use it too), transitively. `files` are
    repo-relative; None, or a workspace file that lies in no crate and no
    path rule covers, affects every member. The shared test data affects
    the members that read it (data_readers), alone where only their tests
    do; Cargo.lock the members whose tree holds a package the change
    moved (lock_reach, over `files`' ChangedFiles.lock), and every member
    where `files` does not carry what moved. Read from `cargo metadata`'s
    packages and resolve graph."""
    dirs = member_dirs(meta)
    every = set(dirs.values())
    if files is None:
        return every
    hit: set[str] = set()
    alone: set[str] = set()
    for f in files:
        if not CARGO_FILES.match(f):
            continue
        if f == LOCK:
            reach = lock_reach(getattr(files, "lock", None), meta)
            if reach is None:
                return every
            alone |= reach
            continue
        if f == DATA_DIR or f.startswith(DATA_DIR + "/"):
            readers = data_readers(Path(meta["workspace_root"]), dirs)
            alone |= {m for m, through in readers.items() if not through}
            hit |= {m for m, through in readers.items() if through}
            continue
        if KERNELS_PATH.match(f):
            f = kernels_sys_dir(f)
        elif f == "devtools/rust-bindings.py":
            f = "device_check/"
        elif DOC_PATHS.match(f):
            f = "doc_check/"
        elif EXAMPLES_PATH.match(f):
            f = "steps/"
        owner = max((d for d in dirs if f.startswith(d)), key=len, default=None)
        if owner is None:
            return every
        hit.add(dirs[owner])
    return with_dependents(hit, every, meta) | alone


def member_dirs(meta: dict) -> dict[str, str]:
    """Each workspace member's directory under the workspace root, with its
    trailing slash, mapped to the member's name."""
    ids = set(meta["workspace_members"])
    root = Path(meta["workspace_root"])
    dirs = {}
    for p in meta["packages"]:
        if p["id"] in ids:
            rel = Path(p["manifest_path"]).parent.relative_to(root)
            dirs[f"{rel.as_posix()}/"] = p["name"]
    return dirs


def with_dependents(hit: set[str], every: set[str], meta: dict) -> set[str]:
    """`hit` and each member of `every` that depends on one of them,
    through any edge of the resolve graph, transitively."""
    names = {p["id"]: p["name"] for p in meta["packages"]}
    users: dict[str, set[str]] = {}
    for node in meta["resolve"]["nodes"]:
        for dep in node["deps"]:
            users.setdefault(names[dep["pkg"]], set()).add(names[node["id"]])
    todo = list(hit)
    while todo:
        for user in users.get(todo.pop(), set()) & every:
            if user not in hit:
                hit.add(user)
                todo.append(user)
    return hit


def tier4_crates(files: list[str] | None) -> list[str]:
    """The crates tier 4 runs for a diff: the affected crates
    (affected_crates) that link the library, sorted. Raises CargoError,
    ValueError or KeyError when the workspace graph cannot be read."""
    meta = json.loads(cargo_query("metadata", "--format-version", "1"))
    return sorted(affected_crates(files, meta) - set(link_free_crates()))


class DiffError(Exception):
    """The range a push gate was asked to read cannot be diffed."""


def whole_tree(
    ref: str | None, root: Path, git_env: dict[str, str]
) -> list[str] | None:
    """Every file of `ref`'s tree, a submodule as its own path: what a push
    of `ref`'s whole history changes. None when there is no ref or git
    cannot read it."""
    if not ref:
        return None
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "--name-only", "-z", ref],
        env=git_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return sorted(f for f in proc.stdout.split("\0") if f)


def fetch_main(root: Path, git_env: dict[str, str]) -> None:
    """origin/main fetched, quietly and under a timeout: the push gate
    reads its range against main as the remote holds it now, not as the
    last fetch left it. A fetch that fails leaves the ref as it was."""
    with suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(
            ["git", "-C", str(root), "fetch", "--quiet", "origin", "main"],
            env=git_env | {"GIT_TERMINAL_PROMPT": "0"},
            capture_output=True,
            timeout=60,
            check=False,
        )


def changed_files(env: dict[str, str], root: Path = REPO_ROOT) -> list[str] | None:
    """The files a push changes, which tier 4 is selected over: under
    pre-commit, the pushed head's commits not on origin/main,
    origin/main...PRE_COMMIT_TO_REF with origin/main fetched first, so a
    rebase's force-push selects by the branch's own commits and not by the
    commits of main it was rebased over (docs/testing.md, "Gates", the
    range rule). When origin/main cannot be read (no such ref, a shallow
    clone, no merge base with the pushed head) it is the pushed range,
    PRE_COMMIT_FROM_REF...TO_REF, the three-dot diff pre-commit's own
    `files:` filters read (two dots when the two have no merge base). A
    line names the range read. By hand, origin/main...HEAD, and when the tree
    is dirty its staged, unstaged and untracked (non-ignored) files too, with
    a line saying so: a hand run before the commit tests the edit. A
    submodule appears as its own path, never the files inside it.

    A push of a whole history (its root commit among the pushed) carries no
    range: pre-commit sets PRE_COMMIT_LOCAL_BRANCH alone, and the push
    changes every file of that ref's tree, which it lists (the nightly's
    one-file `badges` branch, metrics.py's publish_badge, so runs nothing).

    Where Cargo.lock is among them the list carries what the change did to
    it (ChangedFiles.lock): the lock at the range's base against the pushed
    head's, or by hand the tree's.

    None means tier 4 runs: a whole history whose tree cannot be read (or
    no ref named at all), and under pre-commit a range git cannot read (a
    shallow clone missing the remote's commit) is reported and tested in
    full, never skipped. By hand, an unreadable range raises DiffError
    instead, naming the fix."""
    old, new = env.get("PRE_COMMIT_FROM_REF"), env.get("PRE_COMMIT_TO_REF")
    hooked = env.get("PRE_COMMIT") == "1"
    git_env = {k: v for k, v in env.items() if not k.startswith("GIT_")}
    if not (old and new):
        if hooked:
            return whole_tree(env.get("PRE_COMMIT_LOCAL_BRANCH"), root, git_env)
        old, new = "origin/main", "HEAD"
    specs = [f"{old}...{new}", f"{old}..{new}"]
    if hooked:
        fetch_main(root, git_env)
        specs.insert(0, f"origin/main...{new}")
    for spec in specs:
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "diff",
                "--name-only",
                "--no-ext-diff",
                "-z",
                spec,
            ],
            env=git_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            files = ChangedFiles(f for f in proc.stdout.split("\0") if f)
            if hooked:
                if LOCK in files:
                    files.lock = _lock_change(root, git_env, spec, new)
                if spec.startswith("origin/main"):
                    say(
                        f"push: range {spec}: the pushed head's commits"
                        " not on origin/main"
                    )
                else:
                    say(
                        f"push: cannot read origin/main...{new}:"
                        f" range {spec}, the pushed range"
                    )
                return files
            dirty = _dirty_files(root, git_env)
            if dirty:
                say(f"{len(dirty)} uncommitted file(s) in the tree -- included")
            files = ChangedFiles(sorted(set(files) | set(dirty)))
            if LOCK in files:
                files.lock = _lock_change(root, git_env, spec, None)
            return files
    why = proc.stderr.strip().splitlines()[-1:] or ["no output"]
    if hooked:
        say(
            f"push: cannot diff {old}...{new} ({why[0]}) -- testing in full",
            err=True,
        )
        return None
    raise DiffError(
        f"cannot diff {old}...{new} ({why[0]}). By hand, `push` diffs against"
        " origin/main: fetch it (`git fetch origin main`, or `git fetch"
        " --unshallow` in a shallow clone), or set PRE_COMMIT_FROM_REF and"
        " PRE_COMMIT_TO_REF to the range to test."
    )


def _lock_change(
    root: Path, git_env: dict[str, str], spec: str, new: str | None
) -> frozenset[str] | None:
    """What the range `spec` did to Cargo.lock (lock_changes): the lock at
    the range's base (the merge base of a three-dot range, the left end of
    a two-dot one) against the lock at `new`, or the tree's file where
    `new` is None. None where either cannot be read."""

    def git(*args: str) -> str | None:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            env=git_env,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout if proc.returncode == 0 else None

    if "..." in spec:
        base = (git("merge-base", *spec.split("...")) or "").strip()
    else:
        base = spec.split("..")[0]
    old = git("show", f"{base}:{LOCK}") if base else None
    try:
        text = git("show", f"{new}:{LOCK}") if new else (root / LOCK).read_text()
    except OSError:
        return None
    if old is None or text is None:
        return None
    return lock_changes(old, text)


def range_additions(
    env: dict[str, str], root: Path = REPO_ROOT
) -> tuple[frozenset[str], frozenset[str]] | None:
    """What the push adds, for the push gate's slow-case check
    (metrics.added_by): the identifiers of its diff's added lines, and the
    module names of the `.rs` files it adds. The range is the pushed head's
    commits not on origin/main, origin/main...PRE_COMMIT_TO_REF,
    origin/main fetched first, the range tier 4 is selected over
    (changed_files): a rebase's force-push adds none of the cases of the
    commits it was rebased over. When origin/main
    cannot be read it is the pushed range, PRE_COMMIT_FROM_REF...TO_REF
    (two dots with no merge base), with a line. By hand, origin/main...HEAD
    and the tree's uncommitted edits, its untracked files added whole.
    None, and a line, when git cannot read it, or it is a whole history:
    then no case is the push's, and none fails."""
    old, new = env.get("PRE_COMMIT_FROM_REF"), env.get("PRE_COMMIT_TO_REF")
    hooked = env.get("PRE_COMMIT") == "1"
    git_env = {k: v for k, v in env.items() if not k.startswith("GIT_")}
    if not (old and new):
        if hooked:
            say("push: slow cases: a whole history has no range: none is the push's")
            return None
        old, new = "origin/main", "HEAD"
    diff = ["diff", "--no-ext-diff", "--no-color", "-U0"]
    status = ["diff", "--no-ext-diff", "--name-only", "--diff-filter=A", "-z"]
    ident = load_metrics().IDENTIFIER

    def git(*args: str) -> str | None:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            env=git_env,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        return proc.stdout if proc.returncode == 0 else None

    specs = [f"{old}...{new}", f"{old}..{new}"]
    if hooked:
        fetch_main(root, git_env)
        specs.insert(0, f"origin/main...{new}")
    for spec in specs:
        if (text := git(*diff, spec)) is not None:
            break
    else:
        say(f"push: slow cases: cannot diff {old}...{new}: none is the push's")
        return None
    if hooked and not spec.startswith("origin/main"):
        say(
            f"push: slow cases: cannot read origin/main...{new}:"
            f" judged over the pushed range {spec}"
        )
    names = git(*status, spec) or ""
    if not hooked:
        text += git(*diff, "HEAD") or ""
        names += git(*status, "HEAD") or ""
    words = {
        w
        for line in text.splitlines()
        if line.startswith("+") and not line.startswith("+++ ")
        for w in ident.findall(line)
    }
    files = names.split("\0")
    if not hooked:
        untracked = git("ls-files", "--others", "--exclude-standard", "-z") or ""
        for f in untracked.split("\0"):
            if f.endswith(".rs"):
                files.append(f)
                with suppress(OSError):
                    words |= set(ident.findall((root / f).read_text()))
    modules = {
        Path(f).parent.name if Path(f).name == "mod.rs" else Path(f).stem
        for f in files
        if f.endswith(".rs")
    }
    return frozenset(words), frozenset(modules)


def _dirty_files(root: Path, git_env: dict[str, str]) -> list[str]:
    """The tree's tracked changes against HEAD, staged or not, and its
    untracked files git does not ignore. With the committed range from the
    merge base this is the tree's diff against that base."""
    found: set[str] = set()
    for cmd in (
        ["diff", "--name-only", "--no-ext-diff", "-z", "HEAD"],
        ["ls-files", "--others", "--exclude-standard", "-z"],
    ):
        proc = subprocess.run(
            ["git", "-C", str(root), *cmd],
            env=git_env,
            capture_output=True,
            text=True,
            check=True,
        )
        found |= {f for f in proc.stdout.split("\0") if f}
    return sorted(found)


def tier4_fires(files: list[str] | None) -> bool:
    """Whether a change fires the push gate's tier 4: a workspace path
    (CARGO_FILES), or a diff that cannot be read."""
    if files is None:
        return True
    return any(CARGO_FILES.match(f) for f in files if not EXCLUDED.match(f))


def fired_paths(files: list[str] | None) -> list[str]:
    """The paths of `files` that fire tier 4 (CARGO_FILES), in order; none
    for None, a diff that cannot be read, or a whole-workspace run."""
    return [f for f in files or [] if not EXCLUDED.match(f) and CARGO_FILES.match(f)]


def cargo_why(files: list[str] | None) -> str:
    """Why tier 4 runs for `files`, for the gate's line: the first path
    that fires it, or the diff git could not read."""
    if files is None:
        return "the diff cannot be read"
    fired = fired_paths(files)
    if not fired:
        return "no workspace path changed"
    more = f" and {len(fired) - 1} more" if len(fired) > 1 else ""
    return f"{fired[0]}{more}"
