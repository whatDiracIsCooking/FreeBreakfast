"""Every module under `tools/` imports.

A generator that fails at import is dead without anyone noticing: nothing on
the gates runs `tools/`, and the nine C++-era reference scripts #2461 deleted
had been failing at import, before argparse, since `gradient_reference.py`
stopped exporting what they took from it. This imports each module the way
it is run -- its own directory first on `sys.path` (an `emit/` script takes
its siblings by bare name), then the repo root (`tools.atomic_cd`,
`tools.emit.accd_method`) -- each in a fresh interpreter, so no two share
`sys.modules`.

Most of `tools/` needs PySCF and numpy, which live in the opt-in ``tools``
dependency group, not ``dev``. Where that group is not installed (the push
gate among them), a module whose import stops at a third-party package
skips, naming it; a module the tree itself should provide still fails. Run
it with the group for the whole answer::

    uv run --group tools pytest -rs tests/pytest/test_tools_import.py
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"

# Every module under tools/, skipping Rust build trees.
MODULES = sorted(
    path
    for path in TOOLS.rglob("*.py")
    if "target" not in path.relative_to(TOOLS).parts
)

# What the tree provides by bare name: `tools` itself and every module's
# stem. A missing one of these is a broken import, never a missing group.
OWN = {"tools"} | {path.stem for path in MODULES}

# Whether the `tools` group is installed: PySCF is its marker.
TOOLS_GROUP = importlib.util.find_spec("pyscf") is not None

# Run in the child: import the module, and on a missing module print its name
# and exit 3, so the parent can tell a missing package from a broken import.
PROBE = """
import importlib, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
try:
    importlib.import_module(sys.argv[3])
except ModuleNotFoundError as error:
    print(error.name)
    raise SystemExit(3)
"""


def module_name(path: Path) -> str:
    """The name the module is imported by: dotted from the root inside a
    package (a directory with an `__init__.py`), else its bare stem, as a
    script's siblings import it."""
    if (path.parent / "__init__.py").exists():
        return ".".join(path.relative_to(ROOT).with_suffix("").parts)
    return path.stem


@pytest.mark.parametrize(
    "path", MODULES, ids=[str(p.relative_to(TOOLS)) for p in MODULES]
)
def test_imports(path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            PROBE,
            str(path.parent),
            str(ROOT),
            module_name(path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode == 3:
        missing = result.stdout.strip().splitlines()[-1]
        if not TOOLS_GROUP and missing.split(".")[0] not in OWN:
            pytest.skip(f"needs the `tools` dependency group ({missing})")
    assert result.returncode == 0, result.stderr or result.stdout


def test_found_modules() -> None:
    # The emitters, the generators and tools/basis/ at least: an empty or
    # misrooted glob would pass every case above by having none.
    names = {path.relative_to(TOOLS).as_posix() for path in MODULES}
    assert {"basis/bse_download.py", "emit/df_reference.py"} <= names
