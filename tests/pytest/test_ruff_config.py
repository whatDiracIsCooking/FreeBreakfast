"""`pyproject.toml`'s `[tool.ruff.lint]` and the tree's lint suppressions
(#7293): a rule ignored over the whole tree says why, a file is ignored
alone only while a committed reference hashes its bytes, and a suppression
on a line names its rule and its reason
(docs/style.md, "The lint families, and a suppression's reason"). The codes
of a function's shape and annotations are test_ruff_ratchet.py's.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from test_ruff_ratchet import RATCHETED, is_ratcheted

_ROOT = Path(__file__).resolve().parents[2]
# The families docs/style.md names; a change to `select` is a change there.
_FAMILIES = ["E", "F", "I", "UP", "B", "RUF", "SIM", "C4", "PIE", "PTH", "PLE"]
_FAMILIES += ["PLW", "BLE"]
# Spelled in two halves so this file's own text holds no directive.
_DIRECTIVE = re.compile(r"#\s*no" + r"qa\b(?P<rest>.*)")
_FORM = re.compile(
    r": (?P<codes>[A-Z]+[0-9]+(?:, [A-Z]+[0-9]+)*)(?: -- (?P<why>\S.*))?$"
)


def _lint() -> dict:
    return tomllib.loads((_ROOT / "pyproject.toml").read_text())["tool"]["ruff"]["lint"]


def _tracked(pattern: str) -> list[str]:
    # Without the caller's GIT_*: a pre-push hook exports GIT_DIR (#694).
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    out = subprocess.run(
        ["git", "-C", str(_ROOT), "ls-files", "-z", pattern],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return [name for name in out.stdout.split("\0") if name]


def _hashed_generators() -> set[str]:
    """Every `.py` a committed reference's `inputs.files` lists beside its
    `inputs.hash`: the bytes a reference guard in the crates' tests hashes."""
    hashed: set[str] = set()
    for name in _tracked("*/tests/data/*.json"):
        try:
            inputs = json.loads((_ROOT / name).read_text()).get("inputs")
        except (ValueError, AttributeError):
            continue
        if isinstance(inputs, dict) and "hash" in inputs:
            hashed |= {f for f in inputs.get("files", []) if f.endswith(".py")}
    return hashed


def _tracked_python() -> list[Path]:
    # experimental/ is prototypes, built by hand: ruff checks it, this form
    # is not asked of it.
    names = _tracked("*.py")
    return [_ROOT / n for n in names if not n.startswith("experimental/")]


def test_the_selected_families_are_the_style_pages() -> None:
    assert _lint()["select"] == [*_FAMILIES, *RATCHETED]
    page = (_ROOT / "docs/style.md").read_text()
    section = page.split("### The lint families, and a suppression's reason")[1]
    stated = section.split("\n\n")[1]
    assert re.findall(r"`([A-Z]+[0-9]*)`", stated)[: len(_FAMILIES)] == _FAMILIES


def test_every_tree_wide_ignore_carries_its_reason() -> None:
    lint = _lint()
    text = (_ROOT / "pyproject.toml").read_text()
    block = text.split("[tool.ruff.lint]")[1].split("\nignore = [\n")[1].split("]")[0]
    lines = block.splitlines()
    entries = [i for i, line in enumerate(lines) if line.strip().startswith('"')]
    assert [lines[i].strip().strip('",') for i in entries] == lint["ignore"]
    for i in entries:
        above = lines[i - 1].strip() if i else ""
        assert re.match(r"# \S.{10,}", above), f"{lines[i].strip()} has no reason"


def test_a_per_file_ignore_is_a_hashed_generator_and_still_trips() -> None:
    lint = _lint()
    assert "extend-per-file-ignores" not in lint
    alone = lint.get("per-file-ignores", {})
    hashed = _hashed_generators()
    assert hashed, "no reference lists a hashed generator: the scan is broken"
    for name, listed in alone.items():
        codes = {code for code in listed if not is_ratcheted(code)}
        if not codes:
            continue
        assert (_ROOT / name).is_file(), f"{name} is gone: drop its entry"
        assert name in hashed, f"{name} is no reference's hashed input"
        # The configured set with the per-file table emptied: what the file
        # would be told without its entry.
        found = subprocess.run(
            [
                sys.executable,
                "-m",
                "ruff",
                "check",
                "--quiet",
                "--output-format",
                "json",
                "--config",
                "lint.per-file-ignores = {}",
                name,
            ],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        tripped = {finding["code"] for finding in json.loads(found.stdout)}
        tripped = {code for code in tripped if not is_ratcheted(code)}
        assert tripped == codes, f"{name} trips {sorted(tripped)}, not {sorted(codes)}"


def test_a_noqa_names_its_code_and_its_reason() -> None:
    bad = []
    for path in _tracked_python():
        for number, line in enumerate(path.read_text().splitlines(), 1):
            found = _DIRECTIVE.search(line)
            if not found:
                continue
            form = _FORM.match(found["rest"])
            # An import below a `sys.path` or an importorskip line (E402) is
            # its own reason; every other suppression states one.
            if not form or not (form["why"] or form["codes"] == "E402"):
                bad.append(f"{path.relative_to(_ROOT)}:{number}: {line.strip()}")
    assert not bad, "\n".join(bad)
