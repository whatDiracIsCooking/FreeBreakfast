"""Every module under `tools/` imports.

A generator that fails at import is dead without anyone noticing: nothing on
the gates runs `tools/`, so a script that imports a name another stopped
exporting fails before argparse, unseen. This imports each module the way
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

A module that imports FelizJueves at load, itself or through a sibling,
needs the Python FelizJueves itself requires (its PEP 695 generics are a
SyntaxError before 3.12), read from deps/FelizJueves/pyproject.toml's
`requires-python`; under an older one its case skips, saying so.

An import defines names and does no more. block2's two Wick modules derive
their equations as they load, so a generator takes them inside the function
that runs them (`ON_USE`), and a sibling that wants one of its constants
does not pay for the derivation.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import subprocess
import sys
import tomllib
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


def load_imports(path: Path) -> set[str]:
    """The top-level names `path` imports when it loads: every import
    statement but those inside a function, which run only when called."""
    names: set[str] = set()
    stack = list(ast.parse(path.read_text()).body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
        stack.extend(ast.iter_child_nodes(node))
    return names


def reaching(packages: set[str]) -> set[Path]:
    """The modules that reach an import of one of `packages` at load,
    directly or through a module of the tree (by bare stem, its own
    directory's first, or by `tools.` dotted path)."""
    by_stem: dict[str, list[Path]] = {}
    for path in MODULES:
        by_stem.setdefault(path.stem, []).append(path)

    def own(path: Path, name: str) -> list[Path]:
        stem = name.split(".")[-1] if name.startswith("tools.") else name
        found = by_stem.get(stem, [])
        return [p for p in found if p.parent == path.parent] or found

    edges = {path: load_imports(path) for path in MODULES}
    reached = {
        p for p, names in edges.items() if {n.split(".")[0] for n in names} & packages
    }
    grew = True
    while grew:
        grew = False
        for path, names in edges.items():
            if path not in reached and any(
                q in reached for name in names for q in own(path, name)
            ):
                reached.add(path)
                grew = True
    return reached


# The modules that load FelizJueves, and the oldest Python it supports, from
# its own `requires-python` (a `>=X.Y` bound).
FELIZJUEVES = reaching({"felizjueves"})
FJ_REQUIRES = tomllib.loads((ROOT / "deps/FelizJueves/pyproject.toml").read_text())[
    "project"
]["requires-python"]
_bound = re.fullmatch(r"\s*>=\s*(\d+)\.(\d+)(?:\.\d+)?\s*", FJ_REQUIRES)
assert _bound, f"deps/FelizJueves requires-python {FJ_REQUIRES!r} is not >=X.Y"
FJ_PYTHON = (int(_bound[1]), int(_bound[2]))

# The third-party modules that compute as they load: imported where they are
# used, never at a module's load.
ON_USE = {"pyblock2.icmr.scnevpt2", "pyblock2.icmr.icnevpt2_full"}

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
    "path",
    MODULES,
    ids=[str(p.relative_to(TOOLS)) for p in MODULES],
)
def test_imports(path: Path) -> None:
    if path in FELIZJUEVES and sys.version_info[:2] < FJ_PYTHON:
        pytest.skip(
            f"imports FelizJueves, which requires Python {FJ_REQUIRES}; "
            f"this is {sys.version_info.major}.{sys.version_info.minor}"
        )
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
        check=False,
    )
    if result.returncode == 3:
        missing = result.stdout.strip().splitlines()[-1]
        if not TOOLS_GROUP and missing.split(".")[0] not in OWN:
            pytest.skip(f"needs the `tools` dependency group ({missing})")
    assert result.returncode == 0, result.stderr or result.stdout


def test_modules_that_compute_on_load_are_imported_on_use() -> None:
    at_load = {
        str(path.relative_to(TOOLS)): sorted(load_imports(path) & ON_USE)
        for path in MODULES
        if load_imports(path) & ON_USE
    }
    assert not at_load, f"imported at load, move into the function: {at_load}"
    # And the walk would see one: the generator that runs them names both.
    source = (TOOLS / "emit/nevpt2_reference.py").read_text()
    assert "from pyblock2.icmr import icnevpt2_full, scnevpt2" in source


def test_found_modules() -> None:
    # The emitters, the generators and tools/basis/ at least: an empty or
    # misrooted glob would pass every case above by having none.
    names = {path.relative_to(TOOLS).as_posix() for path in MODULES}
    assert {"basis/bse_download.py", "emit/df_reference.py"} <= names
    # And the walk finds what it marks: an emitter loads FelizJueves.
    assert TOOLS / "emit/df_kernels.py" in FELIZJUEVES
