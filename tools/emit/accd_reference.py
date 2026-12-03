#!/usr/bin/env python3
"""Write the reference data `fb_stamps::accd`'s tests read.

For each (orbital basis, element, threshold) below, the retired Python
tool's uncontracted pipeline (`accd_method.aux_shells` with no contraction
threshold and no `max_l`: the old CLI's `--no-contract` at that
`--threshold`, unscreened, unpruned) is run over the element's shells in this tree's own
`data/basis/<basis>.json`, read by `eri_quartet.basis_from_bse` (not
PySCF's library copy), and its pivots are recorded per target l: the
exponents, tightest first, as `repr` strings, with the l's candidate count.

    uv run --group tools python -m tools.emit.accd_reference

from the repo root writes stamps/tests/data/accd_selection.json. Re-run it
to regenerate; the file is never hand-edited.
"""

from __future__ import annotations

import json
import pathlib

import numpy
import pyscf

from tools.atomic_cd import eri_quartet
from tools.emit import accd_method

ROOT = pathlib.Path(__file__).resolve().parents[2]
CASES = [
    ("cc-pVTZ", "C", 1e-4),
    ("cc-pVTZ", "C", 1e-7),
    ("cc-pVDZ", "Fe", 1e-4),
    ("cc-pVDZ", "Fe", 1e-7),
]
OUT = ROOT / "stamps" / "tests" / "data" / "accd_selection.json"


def main() -> None:
    cases = []
    for basis, element, threshold in CASES:
        document = json.loads((ROOT / "data" / "basis" / f"{basis}.json").read_text())
        shells, counts = accd_method.aux_shells(
            element, eri_quartet.basis_from_bse(document, element), threshold
        )
        cases.append(
            {
                "basis": basis,
                "element": element,
                "threshold": threshold,
                "by_l": [
                    {
                        "l": ell,
                        "candidates": counts[ell],
                        "pivots": [repr(s.exponents[0]) for s in shells[ell]],
                    }
                    for ell in sorted(shells)
                ],
            }
        )
    doc = {
        "description": "tools/atomic_cd's uncontracted acCD pivots per target l "
        "(exponents tightest first) over data/basis/ sets",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": numpy.__version__,
            "command": "uv run --group tools python -m tools.emit.accd_reference",
        },
        "cases": cases,
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
