#!/usr/bin/env python3
"""Write the reference `fb_basis`' frozen-core count is tested against.

PySCF's `pyscf.data.elements.chemcore_atm`: for each atomic number from 0
(a ghost, no nucleus) to 118, the number of chemical-core spatial orbitals
`pyscf.data.elements.chemcore` counts for that element with no effective
core potential, which is what PySCF's `frozen=chemcore(mol)` freezes. The
table is copied, not derived, so `Element::core_orbital_count` freezes what
a PySCF frozen-core reference does.

    uv run --group tools tools/emit/frozen_core_reference.py

from the repo root writes basis/tests/data/frozen_core.json. Re-run it to
regenerate; the file is never hand-edited.
"""

from __future__ import annotations

import json
import pathlib

import pyscf
from pyscf.data import elements

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "basis" / "tests" / "data" / "frozen_core.json"
MAX_Z = 118


def main() -> None:
    counts = [int(count) for count in elements.chemcore_atm]
    if len(counts) != MAX_Z + 1:
        raise SystemExit(f"chemcore_atm has {len(counts)} entries, not {MAX_Z + 1}")
    doc = {
        "provenance": {
            "pyscf": pyscf.__version__,
            "source": "pyscf.data.elements.chemcore_atm",
            "command": "uv run --group tools tools/emit/frozen_core_reference.py",
        },
        "core_orbitals": counts,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
