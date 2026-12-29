"""A Python source file stays short, as a ratchet (docs/style.md, "A
Python file's length").

Every `.py` under `devtools/`, `tools/` and `tests/pytest/` is at most `CAP`
lines, every line of the file counted. A file over the cap today is in
`CEILINGS` with its length then as its ceiling, and the list may only
shrink.

A ceiling is a maximum: a listed file longer than its ceiling fails, and so
does an unlisted file over the cap. A listed file at or under the cap, or
gone, fails too, so its entry is dropped in the change that shortens or
moves it; one shorter than its ceiling and still over the cap passes, and
its ceiling may be lowered by anyone and need not be. The Rust sources' twin
is `doc_check/tests/source_length.rs`.
"""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]

# The directories whose `.py` files the cap holds, from the repository root.
TREES = ("devtools", "tools", "tests/pytest")

# The most lines a Python file holds.
CAP = 1000

# The files over CAP today, one a line in path order: the path from the
# repository root and the file's length then as its ceiling. It may only
# shrink.
CEILINGS: dict[str, int] = {
    "devtools/metrics.py": 2136,
    "devtools/test.py": 6676,
    "tests/pytest/test_metrics.py": 1229,
    "tests/pytest/test_test_py.py": 2433,
    "tests/pytest/test_weekly.py": 1638,
    "tools/emit/caspt2_reference.py": 2160,
    "tools/emit/casscf_cubic_prototype.py": 2048,
    "tools/emit/casscf_hessian_prototype.py": 2243,
    "tools/emit/casscf_stretched_reference.py": 2387,
    "tools/emit/dw_qd_nevpt2_hessian_reference.py": 1004,
    "tools/emit/nevpt2_reference.py": 1149,
    "tools/emit/qd_nevpt2_reference.py": 1718,
    "tools/emit/rasscf_reference.py": 1029,
    "tools/grid/reference_xc.py": 1283,
}


def lengths() -> dict[str, int]:
    """Each `.py` under TREES, by its path from the root, with its lines."""
    found = {}
    for tree in TREES:
        for path in sorted((_ROOT / tree).rglob("*.py")):
            parts = path.relative_to(_ROOT).parts
            if any(p.startswith(".") or p == "__pycache__" for p in parts):
                continue
            found["/".join(parts)] = len(path.read_text().splitlines())
    return found


def failures(found: dict[str, int], ceilings: dict[str, int]) -> list[str]:
    """Each departure of `found` (a path and its lines) from `ceilings`."""
    out = []
    for path, n in found.items():
        ceiling = ceilings.get(path)
        if ceiling is None and n > CAP:
            out.append(
                f"{path} is {n} lines, over the cap of {CAP}: split it, one job a file"
            )
        elif ceiling is not None and n > ceiling:
            out.append(
                f"{path} is {n} lines, over its ceiling of {ceiling} in "
                "CEILINGS, which only shrinks"
            )
        elif ceiling is not None and n <= CAP:
            out.append(
                f"{path} is {n} lines, within the cap of {CAP}: "
                "drop its entry from CEILINGS"
            )
    for path in ceilings:
        if path not in found:
            out.append(f"{path} is in CEILINGS but is gone: drop its entry")
    return out


def test_every_python_file_is_within_its_length_ceiling():
    found = lengths()
    assert all(any(p.startswith(f"{t}/") for p in found) for t in TREES)
    assert list(CEILINGS) == sorted(CEILINGS)
    assert not failures(found, CEILINGS), "\n".join(failures(found, CEILINGS))


def test_a_python_file_one_line_over_its_ceiling_fails():
    path = "tools/x.py"
    assert failures({path: CAP}, {}) == []
    assert "over the cap" in failures({path: CAP + 1}, {})[0]
    listed = {path: CAP + 100}
    assert failures({path: CAP + 100}, listed) == []
    assert failures({path: CAP + 50}, listed) == []
    assert "over its ceiling" in failures({path: CAP + 101}, listed)[0]
    assert "drop its entry" in failures({path: CAP}, listed)[0]
    assert "is gone" in failures({}, listed)[0]
