#!/usr/bin/env python3
"""Emit every FelizJueves unit of the workspace into a generation cache shared
by every worktree, and print the entry's path (docs/build.md, "Build and
test").

    devtools/emit-kernels.py                     # the entry's path on stdout
    devtools/emit-kernels.py --jobs 16           # on at most sixteen processes
    devtools/emit-kernels.py --verify            # and the entry is the manifest's
    devtools/emit-kernels.py --update-manifest   # and the manifest is rewritten
    devtools/emit-kernels.py --key               # the key alone; nothing runs

An entry is `<cache>/<key>/`, the tree the generators write under
`--workspace-root` (`<entry>/integrals/kernels/...`). The cache is
`.build-object-cache/emit/` of the primary checkout, the one every worktree's
container already mounts, or `FB_EMIT_CACHE_DIR`.

The key is the sha256 of the bytes of every Python source the generators
import, from `tools/emit/` and from `deps/FelizJueves/src`, found by reading
their import statements, and of the generator list with its arguments. It is
never the submodule's revision: a checkout ahead of its pointer misses.

A hit prints the entry and runs nothing. A miss runs the generators side by
side, on `--jobs` processes in all: at most that many generators at once, and
what is left after one process each is divided among the generators that
take a `--jobs` of their own (tools/emit/jobs.py), whose bytes do not depend
on it, so no share is in the key. They write into a temporary directory
beside the entry, which is renamed into place;
a process that loses that rename discards its own tree and prints the
winner's. After a miss the eight most recently used entries are kept, and a
temporary directory a killed miss left more than a day ago is swept.

The manifest, `integrals/kernels/emitted.sha256`, is one line per emitted
file, `<sha256>  <path relative to the checkout>`, sorted by path: what
`sha256sum` writes, so `sha256sum -c` in an entry reads it. `--verify` emits
(or hits) and fails, a stderr line per path, when a file's hash differs from
its line, a line's path is not emitted, or an emitted file has no line.
`--update-manifest` emits and rewrites the manifest; that is also how a merge
conflict in it is resolved, never by hand.

stderr carries `emit-kernels: hit|miss <key> <seconds> s`, and under
`--verify` or `--update-manifest` a second line with the count of files. Exit
1 when a generator fails or `--verify` finds a difference (stdout is then
empty), 2 when the driver cannot run (no submodule, a Python that cannot read
FelizJueves).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Where a generator and the modules it imports are looked up, in this order:
# the generators' own directory, then the FelizJueves package's.
SOURCE_ROOTS = (REPO_ROOT / "tools/emit", REPO_ROOT / "deps/FelizJueves/src")
# Each generator with a workspace default, a script of the first source root,
# and its arguments before `--workspace-root`.
GENERATORS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("one_electron_kernels.py", ()),
    ("coulomb_kernels.py", ()),
    ("exchange_kernels.py", ()),
    ("packed_three_center_kernels.py", ()),
    ("df_gradient_kernels.py", ()),
    ("df_hessian_kernels.py", ()),
    ("df_cubic_kernels.py", ()),
    ("conventional_kernels.py", ()),
)
# The generators that emit their classes in `--jobs` worker processes
# (tools/emit/jobs.py), the slowest first: a miss hands each its share.
TAKES_JOBS = (
    "packed_three_center_kernels.py",
    "df_hessian_kernels.py",
    "df_gradient_kernels.py",
    "df_cubic_kernels.py",
)
# The committed list of every emitted file with its sha256.
MANIFEST = REPO_ROOT / "integrals/kernels/emitted.sha256"
# The entries a miss leaves, the most recently used ones, about 195 MB each:
# a worktree whose build.ninja names a pruned one configures again.
KEPT = 8
# The age, in seconds, past which a temporary directory is a killed miss's
# and not a running one's: a miss is minutes.
STALE = 24 * 3600
# A key's spelling: a sha256 in hex.
KEY_LENGTH = 64


class CannotRun(Exception):
    """The driver cannot run here; its message says why (exit 2)."""


def primary_root() -> Path:
    """The checkout that owns the shared .git directory, as devtools/lib.sh's
    `PRIMARY_ROOT` resolves it, else this checkout."""
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return REPO_ROOT
    return Path(common).parent if common else REPO_ROOT


def cache_dir() -> Path:
    """The directory of the entries: `FB_EMIT_CACHE_DIR`, else the primary
    checkout's `.build-object-cache/emit`."""
    given = os.environ.get("FB_EMIT_CACHE_DIR")
    if given:
        return Path(given).resolve()
    return primary_root() / ".build-object-cache/emit"


def _module_files(name: str, roots: tuple[Path, ...]) -> list[Path]:
    """The files importing the dotted `name` reads under `roots`: each parent
    package's `__init__.py` and the module's own file. Empty for a module
    that lives elsewhere (the standard library)."""
    parts = name.split(".")
    for root in roots:
        files = []
        for depth in range(1, len(parts) + 1):
            stem = root.joinpath(*parts[:depth])
            if stem.with_suffix(".py").is_file():
                files.append(stem.with_suffix(".py"))
            elif (stem / "__init__.py").is_file():
                files.append(stem / "__init__.py")
            else:
                break
        if files:
            return files
    return []


def _imports(path: Path, root: Path) -> list[str]:
    """Every dotted name an import statement of `path` may load, anywhere in
    the file: `from a import b` gives `a` and `a.b`, since `b` may be a
    module, and a relative import is resolved against `path`'s package."""
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except SyntaxError as e:
        raise CannotRun(f"this Python cannot parse {path}: {e.msg}") from e
    package = list(path.relative_to(root).parts[:-1])
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - (node.level - 1)] if node.level else []
            base += node.module.split(".") if node.module else []
            if not base:
                continue
            names.append(".".join(base))
            names += [".".join([*base, alias.name]) for alias in node.names]
    return names


def keyed_sources(
    generators: tuple[tuple[str, tuple[str, ...]], ...] = GENERATORS,
    roots: tuple[Path, ...] = SOURCE_ROOTS,
) -> dict[str, Path]:
    """Every Python source the generators import under `roots`, themselves
    included, by a label no worktree changes: the root's index and the path
    relative to it."""
    todo = [roots[0] / name for name, _ in generators]
    found: dict[str, Path] = {}
    while todo:
        path = todo.pop()
        if not path.is_file():
            raise CannotRun(
                f"{path} is missing (git submodule update --init --recursive?)"
            )
        index, root = next(
            (i, r) for i, r in enumerate(roots) if path.is_relative_to(r)
        )
        label = f"{index}:{path.relative_to(root).as_posix()}"
        if label in found:
            continue
        found[label] = path
        for name in _imports(path, root):
            todo += _module_files(name, roots)
    return found


def cache_key(
    generators: tuple[tuple[str, tuple[str, ...]], ...] = GENERATORS,
    roots: tuple[Path, ...] = SOURCE_ROOTS,
) -> str:
    """The entry's key: the keyed sources' labels and bytes, in the labels'
    order, then the generator list with its arguments.

    A data file a keyed module reads is not keyed. The one there is,
    `deps/FelizJueves/data/measured/ceilings.json`, read at import by
    `felizjueves.performance.device`, changes no emitted byte: the entry is
    the manifest's without it
    (`test_the_measured_ceilings_change_no_emitted_byte`). `--verify` fails
    on a drift from any other input."""
    digest = hashlib.sha256()
    for label, path in sorted(keyed_sources(generators, roots).items()):
        data = path.read_bytes()
        digest.update(f"{label}\0{len(data)}\0".encode())
        digest.update(data)
    digest.update(json.dumps(generators).encode())
    return digest.hexdigest()


def job_shares(jobs: int, names: list[str]) -> dict[str, int]:
    """The `--jobs` each generator of `names` that takes one is run with,
    when `jobs` processes are the whole run's: every generator has one, and
    the rest go to those of `TAKES_JOBS`, in its order, evenly."""
    split = [name for name in TAKES_JOBS if name in names]
    if not split:
        return {}
    spare = max(jobs - (len(names) - len(split)), len(split))
    base, extra = divmod(spare, len(split))
    return {name: base + (i < extra) for i, name in enumerate(split)}


def _generate(
    generators: tuple[tuple[str, tuple[str, ...]], ...],
    script_root: Path,
    out: Path,
    jobs: int,
) -> list[str]:
    """Run every generator with `--workspace-root out`, at most `jobs` at
    once and each with its share of them, and return a line per failure with
    its stderr."""
    shares = job_shares(jobs, [name for name, _ in generators])

    def run(generator: tuple[str, tuple[str, ...]]) -> str | None:
        name, arguments = generator
        share = ("--jobs", str(shares[name])) if name in shares else ()
        proc = subprocess.run(
            [
                sys.executable,
                script_root / name,
                *arguments,
                *share,
                "--workspace-root",
                out,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return None
        return f"{name} exited {proc.returncode}:\n{proc.stderr.rstrip()}"

    with ThreadPoolExecutor(max_workers=min(jobs, len(generators))) as pool:
        return [failure for failure in pool.map(run, generators) if failure]


def _entries(cache: Path) -> list[Path]:
    """The cache's entries, the most recently used first."""
    entries = [
        p
        for p in cache.iterdir()
        if len(p.name) == KEY_LENGTH and not p.name.startswith(".") and p.is_dir()
    ]

    def used(entry: Path) -> float:
        try:
            return entry.stat().st_mtime
        except FileNotFoundError:
            return 0.0

    return sorted(entries, key=used, reverse=True)


def prune(cache: Path, keep: Path) -> None:
    """Delete every entry but the `KEPT` most recently used, `keep` never,
    and every temporary directory last written over `STALE` seconds ago, a
    killed miss's or a killed pruning's. An entry leaves by a rename first,
    so a half-deleted one is never a hit; one another process already took
    is skipped."""
    for entry in [e for e in _entries(cache) if e != keep][KEPT - 1 :]:
        doomed = cache / f".{entry.name}.pruned.{os.getpid()}"
        try:
            entry.rename(doomed)
        except OSError:
            continue
        shutil.rmtree(doomed, ignore_errors=True)
    now = time.time()
    for left in cache.iterdir():
        if not left.name.startswith("."):
            continue
        with contextlib.suppress(OSError):
            if left.is_dir() and now - left.stat().st_mtime > STALE:
                shutil.rmtree(left, ignore_errors=True)


def emitted_hashes(entry: Path) -> dict[str, str]:
    """The sha256 of every file under `entry`, by its path relative to it,
    which is its path relative to the checkout."""
    return {
        path.relative_to(entry).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(entry.rglob("*"))
        if path.is_file()
    }


def manifest_text(hashes: dict[str, str]) -> str:
    """The manifest of `hashes`: a `<sha256>  <path>` line per file, sorted
    by path."""
    return "".join(f"{digest}  {path}\n" for path, digest in sorted(hashes.items()))


def read_manifest(manifest: Path) -> dict[str, str]:
    """The manifest's hashes by path. A missing file, or a line that is no
    `<sha256>  <path>` (a merge conflict's marker), raises RuntimeError."""
    remedy = f"{Path(__file__).name} --update-manifest writes it"
    try:
        lines = manifest.read_text().splitlines()
    except FileNotFoundError:
        raise RuntimeError(f"{_shown(manifest)} is missing: {remedy}") from None
    hashes = {}
    for number, line in enumerate(lines, 1):
        digest, separator, path = line.partition("  ")
        if (
            len(digest) != KEY_LENGTH
            or set(digest) - set("0123456789abcdef")
            or not separator
            or not path
            or path in hashes
        ):
            raise RuntimeError(
                f"{_shown(manifest)}:{number} is no `<sha256>  <path>` line "
                f"of its own: {remedy}, never a hand"
            )
        hashes[path] = digest
    return hashes


def differences(emitted: dict[str, str], listed: dict[str, str]) -> list[str]:
    """A line per path on which the emitted files and the manifest disagree,
    sorted by path."""
    out = []
    for path in sorted(emitted.keys() | listed.keys()):
        if path not in listed:
            out.append(f"{path}: emitted, not in the manifest")
        elif path not in emitted:
            out.append(f"{path}: in the manifest, not emitted")
        elif emitted[path] != listed[path]:
            out.append(f"{path}: differs from the manifest")
    return out


def _shown(path: Path) -> str:
    """`path` relative to the checkout when it is inside it."""
    return str(path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path)


def emit(
    jobs: int,
    generators: tuple[tuple[str, tuple[str, ...]], ...] = GENERATORS,
    roots: tuple[Path, ...] = SOURCE_ROOTS,
) -> tuple[Path, str]:
    """The entry for the generators as they are now and whether it was a
    `hit` or a `miss`. A failing generator raises RuntimeError and leaves no
    entry and no temporary directory."""
    key = cache_key(generators, roots)
    cache = cache_dir()
    entry = cache / key
    if entry.is_dir():
        # Its use, for the pruning's order.
        with contextlib.suppress(OSError):
            os.utime(entry)
        return entry, "hit"
    cache.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=cache))
    try:
        failures = _generate(generators, roots[0], scratch, jobs)
        if failures:
            raise RuntimeError("\n".join(failures))
        # mkdtemp's 0700 would keep another user's container out of the entry.
        scratch.chmod(0o755)
        # The rename is the publication: an entry that exists is complete.
        # Onto a winner's entry, a non-empty directory, it fails, and the
        # winner's tree is the one used.
        with contextlib.suppress(OSError):
            scratch.rename(entry)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if not entry.is_dir():
        raise RuntimeError(f"{entry} could not be written")
    with contextlib.suppress(OSError):
        os.utime(entry)
    prune(cache, entry)
    return entry, "miss"


def main(
    argv: list[str] | None = None,
    generators: tuple[tuple[str, tuple[str, ...]], ...] = GENERATORS,
    roots: tuple[Path, ...] = SOURCE_ROOTS,
    manifest: Path = MANIFEST,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--jobs",
        type=int,
        default=len(os.sched_getaffinity(0)),
        metavar="N",
        help="the processes a miss emits on, the generators' own workers "
        "among them (default: the CPUs this process may run on)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify",
        action="store_true",
        help=f"fail, naming each path, unless the entry's files are those of "
        f"{_shown(manifest)}",
    )
    mode.add_argument(
        "--update-manifest",
        action="store_true",
        help=f"rewrite {_shown(manifest)} from the entry",
    )
    mode.add_argument(
        "--key",
        action="store_true",
        help="print the entry's key and run nothing",
    )
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs is at least 1")
    start = time.monotonic()
    try:
        if args.key:
            print(cache_key(generators, roots))
            return 0
        entry, outcome = emit(args.jobs, generators, roots)
        print(
            f"emit-kernels: {outcome} {entry.name} {time.monotonic() - start:.1f} s",
            file=sys.stderr,
        )
        if args.verify:
            emitted = emitted_hashes(entry)
            found = differences(emitted, read_manifest(manifest))
            if found:
                raise RuntimeError(
                    f"verify: {len(found)} path(s) against {_shown(manifest)} "
                    f"(--update-manifest rewrites it):\n" + "\n".join(found)
                )
            print(
                f"emit-kernels: verify: {len(emitted)} files are {_shown(manifest)}'s",
                file=sys.stderr,
            )
        elif args.update_manifest:
            emitted = emitted_hashes(entry)
            text = manifest_text(emitted)
            same = manifest.is_file() and manifest.read_text() == text
            if not same:
                scratch = manifest.with_name(f".{manifest.name}.{os.getpid()}")
                scratch.write_text(text)
                scratch.replace(manifest)
            print(
                f"emit-kernels: manifest: {len(emitted)} files, "
                f"{'unchanged' if same else 'written'} {_shown(manifest)}",
                file=sys.stderr,
            )
    except CannotRun as e:
        print(f"emit-kernels: cannot run: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"emit-kernels: failed: {e}", file=sys.stderr)
        return 1
    print(entry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
