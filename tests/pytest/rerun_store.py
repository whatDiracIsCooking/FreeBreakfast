"""The store of generator reruns' passes: a case whose generator and
everything it read are as they were when it last passed is answered from it
(docs/testing.md, "The generator reruns").

One file per case in the directory `FB_RERUN_STORE` names, which the nightly
and the weekly set (devtools/testpy/pytest_half.py); unset, there is no store
and nothing here runs. An entry holds what the pass depended on, by value:

- **what the case read**, each file of the checkout by its git blob id: what
  the generator and every Python process it started opened (its modules, its
  inputs; rerun_trace/sitecustomize.py records them), what the test module
  opened (the committed files), the test module and the test files it
  imports, the runner and `uv.lock`. Recorded as they happen and never
  listed by hand, so an input added to a generator is in the next key.
- **what is no file of the checkout**: the command, the thread count, the
  Python version, the machine, the installed distributions, the variables a
  numeric library reads and PySCF's configuration files.

A lookup takes each again and compares; the first that differs is why the
case runs. Not a test module (its name has no `test_`); rerun.py is its one
caller.
"""

from __future__ import annotations

import ast
import calendar
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRACER = HERE / "rerun_trace"
# The store's directory, and the switch that reruns every generator
# whatever it holds: devtools/testpy/pytest_half.py sets both.
STORE = "FB_RERUN_STORE"
ALL = "FB_RERUN_ALL"
# An entry older than this answers nothing: with the weekly's rerun of every
# generator, no answer is older than a week.
DAYS = 7
# The variables a generator's libraries read; the runner's own pools are the
# thread count.
LIBRARIES = ("PYSCF_", "OMP_", "OPENBLAS_", "MKL_", "GOMP_", "KMP_", "BLIS_")

_spec = importlib.util.spec_from_file_location(
    "rerun_trace", TRACER / "sitecustomize.py"
)
trace = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trace)

# This process's start: a file changed since may not be the file a case read.
_BEGAN = time.time()
# Each file of tests/pytest/, with the events its code caused in this
# process: its own, and those of what it called.
_EVENTS: dict[str, set[tuple[str, str]]] = {}
# The runner's own: a read of theirs (an entry, the lock) is no case's,
# though a case called them.
_RUNNER = {str(HERE / name) for name in ("rerun.py", "rerun_store.py")}


def _hook(event: str, args: tuple) -> None:
    if event not in ("open", "os.listdir", "os.scandir"):
        return
    got = trace.event_of(event, args)
    if got is None or tree_path(got[1]) is None:
        return
    frame, callers = sys._getframe(1), []
    while frame is not None:
        name = frame.f_code.co_filename
        if name.startswith(f"{HERE}{os.sep}"):
            callers.append(name)
        frame = frame.f_back
    # The innermost says whose read it is; the runner's hook is under every
    # case's call.
    if callers and callers[0] not in _RUNNER:
        for name in callers:
            if name not in _RUNNER:
                _EVENTS.setdefault(name, set()).add(got)


if STORE in os.environ:
    sys.addaudithook(_hook)


def tree_path(path: str) -> str | None:
    """`path` from the checkout's root, a cached bytecode file as its
    source; None for one outside the checkout, or in a virtualenv in it (the
    installed distributions' part of the key)."""
    p = Path(path)
    if p.parent.name == "__pycache__":
        p = p.parent.parent / f"{p.name.split('.')[0]}.py"
    if not p.is_relative_to(ROOT) or p.is_relative_to(sys.prefix):
        return None
    return str(p.relative_to(ROOT))


def digest(path: Path, kind: str = "read") -> str | None:
    """A file's git blob id, or for a listing the hash of the directory's
    names; None where there is none."""
    try:
        if kind == "list":
            names = sorted(p.name for p in path.iterdir() if p.name != "__pycache__")
            return hashlib.sha1("\0".join(names).encode()).hexdigest()
        data = path.read_bytes()
    except OSError:
        return None
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def imported_tests(module: Path) -> set[Path]:
    """`module`, conftest.py and the files of tests/pytest/ they import, each
    one's imports with it."""
    found: set[Path] = set()
    todo = [module, HERE / "conftest.py"]
    while todo:
        path = todo.pop()
        if path in found or not path.is_file():
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            todo += [HERE / f"{n.split('.')[0]}.py" for n in names]
    return found


def context(threads: int, pools: Iterable[str]) -> dict:
    """What a pass depends on that is no file of the checkout."""
    installed = {f"{d.name}=={d.version}" for d in importlib.metadata.distributions()}
    configs = [ROOT / ".pyscf_conf.py", Path.home() / ".pyscf_conf.py"]
    if named := os.environ.get("PYSCF_CONFIG_FILE"):
        configs.append(Path(named))
    return {
        "threads": threads,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "installed": hashlib.sha1("\n".join(sorted(installed)).encode()).hexdigest(),
        "variables": {
            k: v
            for k, v in sorted(os.environ.items())
            if k.startswith(LIBRARIES) and k not in pools
        },
        "pyscf_conf": [digest(c) for c in configs],
    }


def command_of(args: Iterable[object]) -> list[str]:
    """A rerun's arguments as the key holds them: a path of the checkout from
    its root, and one outside it (the case's temporary directory, a new name
    each run) as `<outside>`."""
    out = []
    for arg in map(str, args):
        if Path(arg).is_absolute():
            inside = Path(arg).is_relative_to(ROOT)
            arg = str(Path(arg).relative_to(ROOT)) if inside else "<outside>"
        out.append(arg)
    return out


def store_dir() -> Path | None:
    """The run's store, or None: no store."""
    named = os.environ.get(STORE)
    return Path(named) if named else None


def entry_path(store: Path, case: str) -> Path:
    return store / f"{hashlib.sha1(case.encode()).hexdigest()}.json"


class Answer(NamedTuple):
    """The store's word on a case: the commit its stored pass was at, or
    None and why the generator runs."""

    commit: str | None
    why: str


def lookup(store: Path, case: str, command: list[str], ctx: dict) -> Answer:
    """`case`'s stored pass, when everything it depended on is as it was."""
    if os.environ.get(ALL):
        return Answer(None, "every generator reruns")
    try:
        entry = json.loads(entry_path(store, case).read_text())
        date = calendar.timegm(time.strptime(entry["date"], "%Y-%m-%dT%H:%M:%SZ"))
        commit, reads = entry["commit"], entry["reads"]
        first, was = entry["commands"][0], entry["context"]
        if entry["case"] != case or not reads or not isinstance(commit, str):
            raise ValueError(case)
        files = [(kind, path, old) for kind, of in reads.items() for path, old in of]
    except FileNotFoundError:
        return Answer(None, "no stored pass")
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return Answer(None, "its stored pass cannot be read")
    if not 0 <= time.time() - date <= DAYS * 86400:
        return Answer(None, f"its stored pass is over {DAYS} days old")
    if first != command:
        return Answer(None, "its command changed")
    for key in {*ctx, *was}:
        if ctx.get(key) != was.get(key):
            return Answer(None, f"{key} changed")
    for kind, path, old in files:
        if digest(ROOT / path, kind) != old:
            return Answer(None, f"{path} changed")
    return Answer(commit, f"answered from the store: passed at {commit[:12]}")


class Unstorable(Exception):
    """Why a pass cannot be stored: an input of it is not known."""


def _child_events(traces: list[Path], commands: list[list[str]]) -> set:
    """What the case's generators did, from their traces, each of which must
    show its own generator read: the proof that it was traced."""
    events: set[tuple[str, str]] = set()
    for path, command in zip(traces, commands, strict=True):
        try:
            own = {tuple(json.loads(line)) for line in path.read_text().splitlines()}
        except (OSError, ValueError) as e:
            raise Unstorable("a generator left no trace of its reads") from e
        if ("read", str(ROOT / command[0])) not in own:
            raise Unstorable("a generator left no trace of its reads")
        events |= own
    if ran := sorted(name for kind, name in events if kind == "run"):
        raise Unstorable(f"a generator started {', '.join(ran)}")
    return events


def entry_of(
    case: str, module: Path, commands: list[list[str]], traces: list[Path], ctx: dict
) -> dict:
    """The entry of a case that passed; Unstorable where an input of it is
    not known, or changed while it ran."""
    events = _child_events(traces, commands)
    tests = imported_tests(module)
    for path in tests:
        events |= _EVENTS.get(str(path), set())
    own = [*tests, TRACER / "sitecustomize.py", ROOT / "uv.lock"]
    events |= {("read", str(p)) for p in own}
    reads: dict[str, dict[str, str | None]] = {"read": {}, "list": {}}
    for kind, name in events:
        if (path := tree_path(name)) is None:
            continue
        file = ROOT / path
        if kind == "read" and file.is_dir():
            continue
        if kind == "read" and file.is_file() and file.stat().st_mtime > _BEGAN:
            raise Unstorable(f"{path} changed during the run")
        reads[kind][path] = digest(file, kind)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "case": case,
        "commit": head.stdout.strip() or "unknown",
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commands": commands,
        "context": ctx,
        "reads": {kind: sorted(of.items()) for kind, of in reads.items()},
    }


def save(store: Path, entry: dict) -> None:
    """`entry` in the store in its case's place, whole or not at all."""
    store.mkdir(parents=True, exist_ok=True)
    path = entry_path(store, entry["case"])
    tmp = path.with_suffix(f".{os.getpid()}")
    tmp.write_text(json.dumps(entry, sort_keys=True) + "\n")
    tmp.replace(path)
