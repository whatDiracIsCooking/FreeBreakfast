#!/usr/bin/env python3
"""Write fb-grid's D3 tables (experimental/grid/src/dispersion/tables.rs).

Grimme's per-element data of the D3 dispersion for H to Kr, copied number by
number out of the `dftd3` package (`reference_ks_breadth.py`'s `Library`): the
covalent radii its coordination numbers count with, sqrt(Z^1/2 <r^4>/<r^2> /
2), and the reference systems' coordination numbers and C6.

    uv run --group tools python tools/grid/d3_reference.py          # write
    uv run --group tools python tools/grid/d3_reference.py --check  # compare

Every number is Python's shortest repr of the package's double, so rustc
reads back the same bits. The file is written as `rustfmt` leaves it, which
must be on the path.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import dftd3
import reference
from reference_ks_breadth import Library

OUT = reference.REPO / "experimental/grid/src/dispersion/tables.rs"
MAX_Z = 36


def numbers(values) -> str:
    return ", ".join(repr(float(v)) for v in values)


def tables() -> str:
    library = Library()
    elements = range(1, MAX_Z + 1)
    coordination = ",\n".join(f"&[{numbers(library.references(z))}]" for z in elements)
    pairs = [(z, y) for z in elements for y in range(1, z + 1)]
    c6 = ",\n".join(f"&[{numbers(library.c6(*pair).ravel())}]" for pair in pairs)
    return f"""\
// Generated from the dftd3 package {dftd3.__version__} (simple-dftd3,
// LGPL-3.0-or-later, https://github.com/dftd3/simple-dftd3) by
// tools/grid/d3_reference.py; not edited by hand. The numbers are those of
// S. Grimme, J. Antony, S. Ehrlich and H. Krieg, J. Chem. Phys. 132, 154104
// (2010), H to Kr. This file stays under that licence: COPYING.LESSER and
// COPYING beside it, and THIRD-PARTY-NOTICES.md.

/// The covalent radii of the coordination number, by `Z - 1`, bohr: Pyykkö
/// and Atsumi's by the D3 paper's 4/3, a metal's less a tenth.
pub(super) const COVALENT_RADII: [f64; {MAX_Z}] = [{
        numbers(library.radius(z) for z in elements)
    }];

/// `√(√Z ⟨r⁴⟩/⟨r²⟩ / 2)` by `Z - 1`, a.u.
pub(super) const R4_OVER_R2: [f64; {MAX_Z}] = [{
        numbers(library.r4r2(z) for z in elements)
    }];

/// Each element's reference systems' coordination numbers, by `Z - 1`.
pub(super) const REFERENCE_CN: [&[f64]; {MAX_Z}] = [
{coordination}
];

/// The references' C6 with each other, a.u.: the pair of elements `Y <= Z` at
/// `Z (Z - 1) / 2 + Y - 1`, its row Z's reference and its column Y's.
pub(super) const REFERENCE_C6: [&[f64]; {len(pairs)}] = [
{c6}
];
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare, write nothing")
    args = parser.parse_args()
    text = subprocess.run(
        ["rustfmt", "--edition", "2024"],
        input=tables(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if args.check:
        same = OUT.read_text() == text
        print(f"{OUT} {'is' if same else 'is not'} the package's")
        return 0 if same else 1
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
