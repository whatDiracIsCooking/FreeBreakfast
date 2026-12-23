#!/usr/bin/env python3
"""The close-out's longer alkanes, n-dodecane and n-hexadecane (#5535).

`dlpno_scaling` runs the all-trans n-alkanes C4, C8, C12 and C16. C4 and
C8 are the committed goldens `butane` and `octane`; C12 and C16 are too
large to commit (C16's C alone is 1.2 MB, its SCF and DF-MP2 minutes), so
this script writes them to a directory of their own, untracked, which
the binary is pointed at:

- `<out>/molecules.json`: `dodecane` and `hexadecane`, the same table
  layout as `data/molecules.json` (`molecules.py`'s `alkane`, the same
  ideal geometry as butane and octane);
- `<out>/molecules/<name>/{golden.json,s.npy,c.npy,mo_energy.npy}`:
  `molecules.py`'s `generate`, unchanged: DF-RHF over cc-pVDZ-JKFIT to
  1e-10 and the canonical frozen-core DF-MP2 correlation energy over the
  same fitting set, which the binary quotes as its reference.

The default `<out>` is `.temp/dlpno-alkanes` under the worktree root, in
the gitignored scratch tree. From the worktree root:

    OMP_NUM_THREADS=4 uv run --group tools --python 3.13 python \\
        experimental/dlpno/mp2/reference/alkanes.py [--out DIR] [--only NAME]
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import common
import molecules
import numpy as np

# (name, carbons): the two the committed goldens do not carry.
ALKANES = [("dodecane", 12), ("hexadecane", 16)]
DEFAULT_OUT = common.ROOT / ".temp" / "dlpno-alkanes"


def table() -> dict:
    """`molecules.json` for the alkanes, in bohr, as `molecules.table`
    writes the committed one."""
    entries = {}
    for name, carbons in ALKANES:
        entries[name] = {
            "atoms": [
                [s, [float(v) for v in np.asarray(r) / common.ANGSTROM_PER_BOHR]]
                for s, r in molecules.alkane(carbons)
            ],
            "charge": 0,
            "multiplicity": 1,
        }
    return {
        "basis": common.BASIS_NAME,
        "aux_basis": common.AUX_BASIS_NAME,
        "units": "bohr",
        "order": [name for name, _ in ALKANES],
        "molecules": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=DEFAULT_OUT,
        help=f"the directory written (default {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--only",
        choices=[name for name, _ in ALKANES],
        help="generate one alkane's golden (molecules.json is always written)",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    out = args.out.resolve()
    common.write_json("molecules.json", table(), out)
    for name, _ in ALKANES:
        if args.only in (None, name):
            print(molecules.generate(name, out), flush=True)
    print(f"alkanes.py: {out} in {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
