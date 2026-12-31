"""What a Python process reads, by its own audit events: how the store of
generator reruns learns a pass's inputs (docs/testing.md, "The generator
reruns").

tests/pytest/rerun.py puts this directory on its child's PYTHONPATH, so the
interpreter imports this file before the generator, in the child and in each
Python process it starts, forked or spawned. With `FB_RERUN_TRACE` naming a
file, each file opened to be read, each directory listed and each other
program started is one JSON line there. tests/pytest/rerun_store.py loads
`event_of` from here for the pytest process's own reads. Standard library
only, and it never imports the tree.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys

TRACE = "FB_RERUN_TRACE"
# Programs whose answer is the machine's, which the key holds: platform's
# `uname -p`.
MACHINE = {"uname"}
# The import system's own code, by its frames' file names.
IMPORT_SYSTEM = ("<frozen importlib", importlib.metadata.__path__[0])
STARTS = {"subprocess.Popen", "os.exec", "os.posix_spawn", "os.system"}


def _absolute(path: object) -> str:
    name = os.fsdecode(path)
    return os.path.abspath(name)  # noqa: PTH100 -- a link's own name, unresolved


def event_of(event: str, args: tuple) -> tuple[str, str] | None:
    """An audit event as `("read", path)`, `("list", directory)` or `("run",
    program)`, each path absolute; None for one that reads nothing. An open
    that only writes, or that truncates, reads nothing; a missing file's
    open is a read of it. A directory the import system lists to find a
    module or an installed distribution is none either: the module it finds
    is opened, and the distributions are in the key by name and version."""
    if event == "open":
        path, _, flags = args
        flags = flags or 0
        writes = flags & os.O_ACCMODE == os.O_WRONLY or flags & os.O_TRUNC
        if path is None or isinstance(path, int) or writes:
            return None
        return "read", _absolute(path)
    if event in ("os.listdir", "os.scandir"):
        path = "." if args[0] is None else args[0]
        caller = sys._getframe(2).f_code.co_filename
        if isinstance(path, int) or caller.startswith(IMPORT_SYSTEM):
            return None
        return "list", _absolute(path)
    if event in STARTS:
        program = os.fsdecode(args[0] if args[0] is not None else args[1][0])
        real = os.path.realpath
        if program in MACHINE or real(program) == real(sys.executable):
            return None
        return "run", program
    return None


def install(trace: str) -> None:
    """Each event of this process and its forks appended to `trace`, once a
    process. An event that cannot be read is a `run` line: a pass whose
    inputs are not all known is not stored."""
    fd = os.open(trace, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    seen: set[tuple[str, str]] = set()

    def hook(event: str, args: tuple) -> None:
        try:
            got = event_of(event, args)
        except Exception as e:  # noqa: BLE001 -- never the generator's failure
            got = "run", f"an unread {event} event ({type(e).__name__})"
        if got is not None and got not in seen:
            seen.add(got)
            os.write(fd, (json.dumps(got) + "\n").encode())

    sys.addaudithook(hook)


if __name__ == "sitecustomize" and TRACE in os.environ:
    install(os.environ[TRACE])
