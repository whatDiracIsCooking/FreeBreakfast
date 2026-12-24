"""`note/verdict.md`: every number in it against the `results/` file it is
read from.

A number stands in a table whose last column is **Read from**, a
`<file>#<path>` under `results/`. The path's steps are keys, list positions or
`[key=value]`, the rows of a list with that value (a list's joined by commas; a
second one narrows the first), `{a,b}` two keys in that order, `*` every key
or row, in the path or in the file's name. What it finds are the values of the
columns before it, or is made one by a function around the sources, `max`,
`min`, `largest` (of the absolute values), `spread` (the greatest less the
least), `less` (the first less the second) or `jump`. A value column is what is
found, rounded to its own last digit; "under x" is a bar on it. The prose has
no measured number at all.
"""

from __future__ import annotations

import functools
import json
import pathlib
import re
from decimal import Decimal

import pytest
import threshold

HERE = pathlib.Path(__file__).resolve().parent
VERDICT = HERE / "note" / "verdict.md"
RESULTS = HERE / "results"
SOURCE = "Read from"


def jump(found: list) -> float:
    """The largest of `threshold.steps`' jumps along the stretch, the energies
    first and then as many of FCI's."""
    half = len(found) // 2
    curve = zip(found[:half], found[half:], strict=True)
    rows = [{"x": 0, "kept": 0, "energy": e, "e_fci": f} for e, f in curve]
    return max(abs(step[3]) for step in threshold.steps(rows))


FUNCTIONS = {
    "max": max,
    "min": min,
    "largest": lambda x: max(map(abs, x)),
    "spread": lambda x: max(x) - min(x),
    "less": lambda x: x[0] - x[1],
    "jump": jump,
}


@functools.cache
def _file(path: pathlib.Path):
    return json.loads(path.read_text())


def _text(value) -> str:
    return ",".join(map(str, value)) if isinstance(value, list) else str(value)


def _step(found: list, step: str) -> list:
    out = []
    for x in found:
        if x is None:
            continue
        if match := re.fullmatch(r"\[(\w+)=(.*)\]", step):
            key, value = match.groups()
            some = [x] if isinstance(x, dict) else x
            out += [row for row in some if _text(row[key]) == value]
        elif step[0] == "{":
            out += [x[key] for key in step[1:-1].split(",")]
        elif step == "*":
            out += x.values() if isinstance(x, dict) else x
        else:
            out.append(x[int(step)] if isinstance(x, list) else x[step])
    return out


def values(source: str) -> list:
    """What a `<file>#<path>` finds, None left out."""
    name, path = source.split("#")
    files = sorted(RESULTS.glob(name))
    assert files, source
    found = [_file(f) for f in files]
    for step in path.split("/"):
        found = _step(found, step)
    return [x for x in found if x is not None]


def read(text: str) -> list:
    """The values of a **Read from** cell."""
    match = re.fullmatch(r"(?:(\w+)\()?(.*?)\)?", text.replace("`", ""))
    name, sources = match.group(1), match.group(2).split("; ")
    found = [x for source in sources for x in values(source)]
    assert found, text
    return [FUNCTIONS[name](found)] if name else found


def rows() -> list:
    """(the first cells, a value, the source, which of the source's values it
    is) of every number."""
    out, inside = [], False
    for line in map(str.strip, VERDICT.read_text().splitlines()):
        cells = [x.strip() for x in line.strip("|").split("|")]
        if not line.startswith("|"):
            inside = False
        elif cells[-1] == SOURCE:
            inside = True
        elif inside and set(line) - set("|-: "):
            *what, source = cells
            n = len(read(source))
            assert n < len(what), line
            for k, value in enumerate(what[-n:]):
                out.append((" / ".join(what[:-n]), value, source, k))
    return out


@pytest.mark.parametrize("what, value, source, k", rows(), ids=lambda x: str(x)[:40])
def test_number(what, value, source, k):
    found, printed = read(source)[k], value.replace("−", "-")
    if printed.startswith("under "):
        assert abs(found) < float(printed.removeprefix("under ")), what
    elif isinstance(found, str):
        assert printed == found, what
    else:
        half = Decimal(printed.replace(",", "")).as_tuple().exponent
        half = Decimal(1).scaleb(half) / 2
        miss = abs(Decimal(printed.replace(",", "")) - Decimal(repr(found)))
        # A value on the edge rounds either way.
        assert miss <= half * (1 + Decimal("1e-6")), f"{what}: {found}"


def test_prose_has_none():
    """A measured number is in a table with its source, never in the text.
    The settings, eta's values and the issues' bars, are the exceptions."""
    text = VERDICT.read_text()
    prose = " ".join(x for x in text.splitlines() if x.strip()[:1] != "|")
    prose = re.sub(r"`[^`]*`|\]\([^)]*\)", "", prose)
    numbers = set(re.findall(r"(?<![\w#.])\d+(?:\.\d+|e[-−]?\d+)+", prose))
    assert numbers <= SETTINGS, numbers - SETTINGS


# eta, the default, #5817's and #5819's; the bars of #5816; the ends and the
# grids of the curves; `space.MAX_DETERMINANTS`.
SETTINGS = {
    *("1e-6", "0.1", "1e-4", "1e-5", "1e-10", "3e5"),
    *("1.0", "0.85", "0.9", "1.9", "0.05"),
}
