#!/usr/bin/env python3
"""The SCF cases' geometries and basis files the emitters share, and
`pyscf_basis`, this tree's BSE JSON in PySCF's form.

Writes nothing: the C++ tree's Scf tests read the closed- and open-shell
energies this script wrote, a fixture that stayed with that tree (tag
`cpp-final`), and nothing on main reads one. `df_reference.py` takes
`ROHF_CASES`, and the other emitters and fb-steps' `tests/data/` generators
the geometries and `pyscf_basis`.
"""

from __future__ import annotations

import json
import pathlib

from pyscf import gto

ROOT = pathlib.Path(__file__).resolve().parents[2]

# The builtin basis name the C++ side resolves, and its file under data/basis.
BASES = {
    "sto-3g": "sto-3g.json",
    "cc-pvdz": "cc-pVDZ.json",
    "cc-pvtz": "cc-pVTZ.json",
}

# Water near its equilibrium geometry, no atom on an axis past O; and NH4+,
# which carries a charge, so the SAD guess (which places sum Z electrons)
# must be rescaled. Bohr.
WATER = [
    ("O", (0.0, 0.0, 0.2216)),
    ("H", (0.0, 1.4309, -0.8867)),
    ("H", (0.0, -1.4309, -0.8867)),
]
AMMONIUM = [
    ("N", (0.0, 0.0, 0.0)),
    ("H", (1.1, 1.1, 1.1)),
    ("H", (-1.1, -1.1, 1.1)),
    ("H", (-1.1, 1.1, -1.1)),
    ("H", (1.1, -1.1, -1.1)),
]
# CO, 2.10 bohr apart along no axis, so every f component of cc-pVTZ's f
# shells is reached; the geometry of the C++ tree's Coulomb co_ccpvtz fixture.
CARBON_MONOXIDE = [
    ("C", (0.13, -0.21, 0.17)),
    ("O", (0.77, 0.86, 1.86)),
]

# The open-shell molecules. OH (0.97 A) and NH2 (1.024 A, 103 deg) are
# doublets; CH2 (1.078 A, 134 deg) is the 3B1 triplet, tilted out of every
# coordinate plane so every f component of cc-pVTZ is reached. (O2's triplet
# is not here: its default-guess ROHF is internally unstable, and the stable
# one stalls short of conv_tol_grad along the soft rotation in its pi* pair.)
# Bohr.
HYDROXYL = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.05, 1.5)),
]
AMIDOGEN = [
    ("N", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.514, -1.205)),
    ("H", (0.0, -1.514, -1.205)),
]
METHYLENE = [
    ("C", (0.13, -0.21, 0.17)),
    ("H", (-1.4343, 1.0313, 0.5717)),
    ("H", (0.9901, -0.8926, -1.5457)),
]

# "spin" is 2S = n_alpha - n_beta. H2O+ is the cation, at the neutral's
# geometry.
ROHF_CASES = [
    {"name": "oh_sto3g", "atoms": HYDROXYL, "basis": "sto-3g", "charge": 0, "spin": 1},
    {
        "name": "oh_ccpvdz",
        "atoms": HYDROXYL,
        "basis": "cc-pvdz",
        "charge": 0,
        "spin": 1,
    },
    {
        "name": "nh2_ccpvdz",
        "atoms": AMIDOGEN,
        "basis": "cc-pvdz",
        "charge": 0,
        "spin": 1,
    },
    {
        "name": "ch2_ccpvdz",
        "atoms": METHYLENE,
        "basis": "cc-pvdz",
        "charge": 0,
        "spin": 2,
    },
    {
        "name": "h2o_cation_ccpvdz",
        "atoms": WATER,
        "basis": "cc-pvdz",
        "charge": 1,
        "spin": 1,
    },
    {
        "name": "ch2_ccpvtz",
        "atoms": METHYLENE,
        "basis": "cc-pvtz",
        "charge": 0,
        "spin": 2,
    },
]


def pyscf_basis(file: str, symbols: set[str]) -> dict[str, list]:
    """This tree's BSE JSON basis, in PySCF's form, for the given elements.

    A BSE shell of several momenta (sto-3g's sp) carries one coefficient
    column per momentum; PySCF wants one shell per momentum.
    """
    doc = json.loads((ROOT / "data" / "basis" / file).read_text())
    out: dict[str, list] = {}
    for symbol in symbols:
        shells = []
        for shell in doc["elements"][str(gto.charge(symbol))]["electron_shells"]:
            exponents = [float(e) for e in shell["exponents"]]
            momenta = shell["angular_momentum"]
            columns = [[float(c) for c in col] for col in shell["coefficients"]]
            if len(momenta) == 1:
                groups = [(momenta[0], columns)]
            else:
                assert len(momenta) == len(columns)
                groups = [
                    (ang, [col]) for ang, col in zip(momenta, columns, strict=True)
                ]
            for ang, cols in groups:
                rows = [[e, *(col[k] for col in cols)] for k, e in enumerate(exponents)]
                shells.append([ang, *rows])
        out[symbol] = shells
    return out
