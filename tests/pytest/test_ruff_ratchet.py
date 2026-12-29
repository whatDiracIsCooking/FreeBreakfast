"""The ratchet on a Python function's shape and annotations (#7299,
docs/style.md, "A function's shape and its annotations"): a file that breaks
one of these rules is an entry of `[tool.ruff.lint.per-file-ignores]` naming
the codes it breaks, an entry whose file no longer breaks one fails, and the
entries only become fewer. The other families' per-file entries are
test_ruff_config.py's.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
RATCHETED = ["C90", "PLR0912", "PLR0913", "PLR0915", "FBT", "ANN"]
# The directories ignored whole, each with its reason in pyproject.toml.
_DIRECTORIES = {"experimental/**": RATCHETED, "tests/pytest/**": ["ANN"]}
# The files listed, and the codes over all their entries. Each only goes
# down: lower it in the PR that drops an entry or a code, never raise it.
_MOST_ENTRIES = 140
_MOST_CODES = 419


def is_ratcheted(code: str) -> bool:
    return code.startswith(tuple(RATCHETED))


def _lint(root: Path) -> dict:
    return tomllib.loads((root / "pyproject.toml").read_text())["tool"]["ruff"]["lint"]


def _entries(root: Path) -> dict[str, set[str]]:
    """Each listed file's ratcheted codes, the whole directories left out."""
    table = _lint(root)["per-file-ignores"]
    files = {
        name: {code for code in codes if is_ratcheted(code)}
        for name, codes in table.items()
        if name not in _DIRECTORIES
    }
    return {name: codes for name, codes in files.items() if codes}


def _stale(root: Path) -> list[str]:
    """The entries of `root`'s table that suppress nothing: a file that is
    gone, and a code its file no longer breaks."""
    entries = _entries(root)
    present = [name for name in entries if (root / name).is_file()]
    broken: dict[str, set[str]] = {name: set() for name in entries}
    if present:
        # One run over every listed file, the per-file table emptied: what
        # ruff would say without the entries. No `--select`: on the command
        # line `ANN` brings back `ANN401`, which the config ignores.
        found = subprocess.run(
            [
                sys.executable,
                "-m",
                "ruff",
                "check",
                "--exit-zero",
                "--quiet",
                "--no-cache",
                "--output-format",
                "json",
                "--config",
                "lint.per-file-ignores = {}",
                *present,
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        for finding in json.loads(found.stdout):
            name = Path(finding["filename"]).relative_to(root).as_posix()
            broken[name].add(finding["code"])
    stale = []
    for name, codes in entries.items():
        if name not in present:
            stale.append(f"{name} is gone: drop its entry")
        elif clean := sorted(codes - broken[name]):
            stale.append(f"{name} no longer breaks {', '.join(clean)}: drop it")
    return stale


def test_every_per_file_ignore_still_fires() -> None:
    assert _entries(_ROOT), "no entry was read: the scan is broken"
    stale = _stale(_ROOT)
    assert not stale, "\n".join(stale)


def test_a_stale_entry_fails(tmp_path: Path) -> None:
    # A planted tree under the real config: a clean file, a file that breaks
    # one of its two codes, and one that is gone.
    root = tmp_path.resolve()
    shutil.copy(_ROOT / "pyproject.toml", root)
    text = (root / "pyproject.toml").read_text()
    table = "[tool.ruff.lint.per-file-ignores]\n"
    planted = (
        '"clean.py" = ["ANN001"]\n"half.py" = ["ANN001", "ANN201"]\n'
        '"fires.py" = ["ANN001"]\n"gone.py" = ["C901"]\n'
    )
    (root / "pyproject.toml").write_text(text.split(table)[0] + table + planted)
    (root / "clean.py").write_text("def f(x: int) -> int:\n    return x\n")
    (root / "half.py").write_text("def f(x) -> int:\n    return x\n")
    (root / "fires.py").write_text("def f(x) -> int:\n    return x\n")
    assert _stale(root) == [
        "clean.py no longer breaks ANN001: drop it",
        "half.py no longer breaks ANN201: drop it",
        "gone.py is gone: drop its entry",
    ]


def test_the_ignore_list_only_shrinks() -> None:
    entries = _entries(_ROOT)
    codes = sum(len(names) for names in entries.values())
    for name, count, most in (
        ("_MOST_ENTRIES", len(entries), _MOST_ENTRIES),
        ("_MOST_CODES", codes, _MOST_CODES),
    ):
        assert count <= most, (
            f"{count} is over {name} = {most}: bring the new code under the rule "
            f"rather than list it. {name} only goes down: lower it when an entry "
            "is dropped"
        )


def test_an_entry_is_a_file_with_whole_codes() -> None:
    table = _lint(_ROOT)["per-file-ignores"]
    assert {name: table.get(name) for name in _DIRECTORIES} == _DIRECTORIES
    for name, codes in _entries(_ROOT).items():
        assert not re.search(r"[*?\[\]{}]", name), f"{name}: list files, not a pattern"
        # `ANN` would let a file break a rule its entry never named.
        short = [code for code in codes if not re.fullmatch(r"[A-Z]+[0-9]{3,4}", code)]
        assert not short, f"{name}: {short} names a family, not a rule"


def test_the_thresholds_are_the_style_pages() -> None:
    lint = _lint(_ROOT)
    assert "ANN401" in lint["ignore"]
    page = (_ROOT / "docs/style.md").read_text()
    section = page.split("### A function's shape and its annotations\n")[1]
    rows = re.findall(r"^\| [^|]+ \| (\d+) \| `(\w+)` \|$", section, re.M)
    assert {code: int(most) for most, code in rows} == {
        "C901": lint["mccabe"]["max-complexity"],
        "PLR0912": lint["pylint"]["max-branches"],
        "PLR0913": lint["pylint"]["max-args"],
        "PLR0915": lint["pylint"]["max-statements"],
    }
