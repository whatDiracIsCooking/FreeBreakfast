"""devtools/gpu-object-cache.sh: a macro `#include` keeps a source out of the
cache (#2205).

The launcher keys an object on its source and every local header the source
names in a literal `#include`. `core/kernel_abi/abi.cu` names its header through a
macro, `#include FB_ABI_HEADER`, so that header never entered the key, and an
ABI version bump hit the old object: the library reported the old version.

Each case compiles a source twice through the launcher with a fake compiler
that copies the header into the object and counts its calls. The header is
edited between the two compiles. The source lives under this checkout (in the
gitignored `.temp/`), since the launcher hashes only headers inside it, and the
cache is a fresh directory, so nothing is shared with a real build.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "devtools" / "gpu-object-cache.sh"

# Copies the header named by FAKE_HEADER into the object (-o) and appends a
# line per call to FAKE_CALLS.
_FAKE_COMPILER = """#!/usr/bin/env bash
if [ "${1:-}" = --version ]; then echo fake-compiler 1; exit 0; fi
out=
while [ $# -gt 0 ]; do
  [ "$1" = -o ] && out=$2
  shift
done
cat "$FAKE_HEADER" >"$out"
echo call >>"$FAKE_CALLS"
"""


@pytest.fixture
def work() -> Iterator[Path]:
    (_ROOT / ".temp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=_ROOT / ".temp") as d:
        yield Path(d)


def compile_twice(work: Path, include_line: str) -> tuple[list[str], int, Path]:
    """The objects of two compiles with the header edited between, the
    compiler's call count and the cache directory."""
    compiler = work / "cc"
    compiler.write_text(_FAKE_COMPILER)
    compiler.chmod(0o755)
    header = work / "lib.h"
    source = work / "abi.cu"
    source.write_text(f"{include_line}\nint f() {{ return 0; }}\n")
    cache = work / "cache"
    calls = work / "calls"
    calls.write_text("")
    env = {
        **os.environ,
        "BUILD_OBJECT_CACHE_DIR": str(cache),
        "FAKE_HEADER": str(header),
        "FAKE_CALLS": str(calls),
    }
    objects = []
    for version in ("10", "11"):
        header.write_text(f"#define VERSION {version}\n")
        out = work / f"abi.{version}.o"
        subprocess.run(
            [
                "bash",
                str(_SCRIPT),
                str(compiler),
                '-DLIB_HEADER="lib.h"',
                f"-I{work}",
                "-o",
                str(out),
                "-c",
                str(source),
            ],
            env=env,
            check=True,
            timeout=60,
        )
        objects.append(out.read_text())
    return objects, len(calls.read_text().splitlines()), cache


def test_a_literal_include_is_keyed_on_its_header(work: Path) -> None:
    # The control: the header is in the key, so an edit to it is a miss, and
    # each compile is stored.
    objects, ncalls, cache = compile_twice(work, '#include "lib.h"')
    assert objects == ["#define VERSION 10\n", "#define VERSION 11\n"]
    assert ncalls == 2
    assert len(list(cache.rglob("*.o"))) == 2


def test_a_macro_include_always_compiles_and_stores_nothing(work: Path) -> None:
    objects, ncalls, cache = compile_twice(work, "#include LIB_HEADER")
    assert objects == ["#define VERSION 10\n", "#define VERSION 11\n"]
    assert ncalls == 2
    assert not list(cache.rglob("*.o"))
