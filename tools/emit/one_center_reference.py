#!/usr/bin/env python3
"""Write the reference data `fb_stamps`' one-center integral tests read.

For C in cc-pVTZ and Fe in cc-pVDZ, each element's shells taken from this
tree's own `data/basis/<basis>.json` (one shell per coefficient column, in
document order, as `fb_io::basis` reads it), and an even-tempered auxiliary
set reaching l = 10 (`AUX_EXPONENTS` at every l from 0 to `AUX_MAX_L`), all
on one center, PySCF's

- `int2e`, the four-center `(ab|cd)` over the orbital shells,
- `int3c2e` (`df.incore.aux_e2`), the three-center `(ab|P)`,
- `int2c2e`, the two-center `(P|Q)` over the auxiliary shells,

over PySCF's unit-normalised spherical functions.

The tensors are sampled, not written whole (Fe's int3c2e alone is 43² × 363
doubles): per canonical shell block (`a >= b`, `c >= d` and pair `ab >= cd`
for int2e; `a >= b` for int3c2e; `P >= Q` for int2c2e), its Frobenius norm,
and its element of largest magnitude with that element's place in the
block, the block's first index fastest. A test scales its own values by
each function's norm before comparing.

    OMP_NUM_THREADS=32 uv run --group tools python -m tools.emit.one_center_reference

from the repo root writes stamps/tests/data/one_center_integrals.json. Re-run
it to regenerate; the file is never hand-edited.
"""

from __future__ import annotations

import json
import pathlib

import numpy
import pyscf
from pyscf import df, gto

ROOT = pathlib.Path(__file__).resolve().parents[2]
CASES = [("cc-pVTZ", "C", 6), ("cc-pVDZ", "Fe", 26)]
AUX_MAX_L = 10
AUX_EXPONENTS = [0.25, 1.0, 4.0]
OUT = ROOT / "stamps" / "tests" / "data" / "one_center_integrals.json"


def orbital_shells(basis: str, z: int) -> list[tuple[int, list[float], list[float]]]:
    """One (l, exponents, raw coefficients) per coefficient column, in order."""
    document = json.loads((ROOT / "data" / "basis" / f"{basis}.json").read_text())
    shells = []
    for block in document["elements"][str(z)]["electron_shells"]:
        exponents = [float(e) for e in block["exponents"]]
        momenta = block["angular_momentum"]
        for column, coefficients in enumerate(block["coefficients"]):
            ell = momenta[column] if len(momenta) > 1 else momenta[0]
            shells.append((ell, exponents, [float(c) for c in coefficients]))
    return shells


def molecule(symbol: str, shells) -> gto.Mole:
    basis = [
        [ell, *[[e, c] for e, c in zip(exps, coefs, strict=True)]]
        for ell, exps, coefs in shells
    ]
    return gto.M(atom=[[symbol, (0.0, 0.0, 0.0)]], basis={symbol: basis})


def blocks(tensor: numpy.ndarray, locs: list[numpy.ndarray], canonical) -> list:
    """Per canonical shell block: shell indices, norm, argmax place, value."""
    out = []
    for shells in canonical:
        block = tensor[
            tuple(
                slice(loc[s], loc[s + 1]) for loc, s in zip(locs, shells, strict=True)
            )
        ]
        # Fortran order: the block's first index fastest, as the test reads.
        flat = block.ravel(order="F")
        at = int(numpy.argmax(numpy.abs(flat)))
        out.append([*shells, float(numpy.linalg.norm(flat)), at, float(flat[at])])
    return out


def main() -> None:
    aux = [(ell, [e], [1.0]) for ell in range(AUX_MAX_L + 1) for e in AUX_EXPONENTS]
    cases = []
    for basis, symbol, z in CASES:
        shells = orbital_shells(basis, z)
        mol = molecule(symbol, shells)
        auxmol = molecule(symbol, aux)
        loc = mol.ao_loc_nr()
        aux_loc = auxmol.ao_loc_nr()
        n, naux = len(shells), len(aux)
        pairs = [(a, b) for a in range(n) for b in range(a + 1)]
        eri = mol.intor("int2e", aosym="s1")
        three = df.incore.aux_e2(mol, auxmol, "int3c2e", aosym="s1")
        two = auxmol.intor("int2c2e")
        cases.append(
            {
                "basis": basis,
                "z": z,
                "shells": [[ell, exps] for ell, exps, _ in shells],
                "four_center": blocks(
                    eri,
                    [loc] * 4,
                    [
                        (*pairs[x], *pairs[y])
                        for x in range(len(pairs))
                        for y in range(x + 1)
                    ],
                ),
                "three_center": blocks(
                    three,
                    [loc, loc, aux_loc],
                    [(*ab, p) for ab in pairs for p in range(naux)],
                ),
                "two_center": blocks(
                    two,
                    [aux_loc] * 2,
                    [(p, q) for p in range(naux) for q in range(p + 1)],
                ),
            }
        )
    doc = {
        "description": "PySCF int2e / int3c2e / int2c2e over one center, sampled per "
        "canonical shell block, unit-normalised spherical functions",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": numpy.__version__,
            "command": "OMP_NUM_THREADS=32 uv run --group tools python -m "
            "tools.emit.one_center_reference",
        },
        "aux": {"max_l": AUX_MAX_L, "exponents": AUX_EXPONENTS},
        "cases": cases,
    }
    OUT.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
