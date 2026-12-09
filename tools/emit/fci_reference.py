#!/usr/bin/env python3
"""Write the reference data `fb_ci`'s string tests read.

For a few small shapes, n orbitals and N electrons of one spin, PySCF's

- `cistring.make_strings(range(n), N)`, every occupation string as an
  integer bit pattern (bit k set for orbital k occupied), in `cistring`'s
  order, which is the address order, and
- `cistring.gen_linkstr_index(range(n), N)`, each string's single-replacement
  list, one `[p, q, target, sign]` per nonzero `a†_p a_q |I> = sign |J>`,
  `target` the address of J, in PySCF's list order,

flattened: `strings` by address, `links` by address then list order, four
integers a link. The shapes cover the vacuum (N = 0), the full string
(N = n), one electron, and a few in between up to n = 8. The test compares
them with `fb_ci::strings::StringSet` exactly, integers against integers.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python -m tools.emit.fci_reference

from the repo root writes ci/gpu/tests/data/cistring.json. Re-run it to
regenerate; the file is never hand-edited.
"""

from __future__ import annotations

import json
import pathlib

import pyscf
from pyscf.fci import cistring

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "ci" / "gpu" / "tests" / "data" / "cistring.json"
# (n, N): the vacuum, the full string, one electron, and the shapes between.
SHAPES = [(5, 0), (5, 5), (6, 1), (4, 2), (6, 3), (7, 4), (8, 3)]


def case(n: int, electrons: int) -> dict:
    strings = cistring.make_strings(range(n), electrons)
    links = cistring.gen_linkstr_index(range(n), electrons)
    return {
        "n_orbitals": n,
        "n_electrons": electrons,
        "strings": [int(s) for s in strings],
        "links": [int(v) for v in links.reshape(-1)],
    }


def main() -> None:
    document = {
        "pyscf": pyscf.__version__,
        "cases": [case(n, electrons) for n, electrons in SHAPES],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
