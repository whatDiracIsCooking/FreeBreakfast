#!/usr/bin/env python3
"""The milestones' fixed molecules, and the harness's S, T and V (#5447,
#5635).

Writes, under `data/`:

- `molecules.json`: every molecule and atom the milestones run, in bohr,
  with its charge and multiplicity, in `order`, and in `sets` which of them
  each basis set runs (`SETS`), the one table both sides read
  (`common.mole` here, `fb_relativistic::molecules` in Rust);
- `constants.json`: PySCF's speed of light (`common.write_constants`);
- `harness/<name>_<contraction>_{s,t,v}.npy`: PySCF's `int1e_ovlp`,
  `int1e_kin` and `int1e_nuc` of each, contracted and uncontracted, in the
  tree's AO order and normalization, which `tests/harness.rs` holds
  `fb-integrals-host`'s to (`<name>_<contraction>` in cc-pVDZ,
  `<name>_x2c-svpall_<contraction>` in x2c-SVPall: `common.case`). That
  test is what proves `common.py`'s map.

`data/basis/x2c-SVPall.json`, the heavy set, is not written here: it is the
Basis Set Exchange's document for H, Br and I, fetched once from the
worktree root with

    tools/basis/bse_download.py x2c-SVPall --elements H,Br,I \\
        -o experimental/relativistic/reference/data/basis

The geometries are experimental equilibria in angstrom, converted with the
tree's Bohr radius, then turned by one fixed rotation and shifted, so no
atom of a molecule lies on a coordinate axis or plane and every Cartesian
component of a later gradient is reached. The atoms sit at the origin, in
their ground terms' multiplicity (O and S triplets, Br and I doublets).

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/molecules.py
"""

from __future__ import annotations

import math
import sys
import time

import common
import numpy as np

# Angstrom, in a frame of the molecule's own: (symbol, x, y, z).
WATER_OH, WATER_ANGLE = 0.9572, 104.52
H2S_SH, H2S_ANGLE = 1.3356, 92.11
HBR = 1.4145
HI = 1.60916  # Huber and Herzberg's r_e
# H2CO and H2CS: C=X along z, the CH2 in the xz plane.
FORMALDEHYDE = (1.2033, 1.1005, 116.18)
THIOFORMALDEHYDE = (1.6108, 1.0925, 116.87)


def bent(center: str, outer: str, length: float, angle: float) -> list:
    half = math.radians(angle) / 2
    return [
        (center, 0.0, 0.0, 0.0),
        (outer, length * math.sin(half), 0.0, length * math.cos(half)),
        (outer, -length * math.sin(half), 0.0, length * math.cos(half)),
    ]


def carbonyl(other: str, cx: float, ch: float, angle: float) -> list:
    half = math.radians(angle) / 2
    return [
        ("C", 0.0, 0.0, 0.0),
        (other, 0.0, 0.0, cx),
        ("H", ch * math.sin(half), 0.0, -ch * math.cos(half)),
        ("H", -ch * math.sin(half), 0.0, -ch * math.cos(half)),
    ]


# (name, atoms in angstrom, charge, multiplicity, placed: turned and shifted)
SYSTEMS = [
    ("water", bent("O", "H", WATER_OH, WATER_ANGLE), 0, 1, True),
    ("h2s", bent("S", "H", H2S_SH, H2S_ANGLE), 0, 1, True),
    ("hbr", [("Br", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, HBR)], 0, 1, True),
    ("formaldehyde", carbonyl("O", *FORMALDEHYDE), 0, 1, True),
    ("thioformaldehyde", carbonyl("S", *THIOFORMALDEHYDE), 0, 1, True),
    ("o", [("O", 0.0, 0.0, 0.0)], 0, 3, False),
    ("s", [("S", 0.0, 0.0, 0.0)], 0, 3, False),
    ("br", [("Br", 0.0, 0.0, 0.0)], 0, 2, False),
    # Milestone 107 (#5635): the 5th-row molecule and atom, run only in
    # x2c-SVPall (cc-pVDZ stops at Kr).
    ("hi", [("I", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, HI)], 0, 1, True),
    ("i", [("I", 0.0, 0.0, 0.0)], 0, 2, False),
]

# Which molecules each set runs: cc-pVDZ milestone 103's eight, x2c-SVPall
# the heavy ones, HBr the bridge between the two.
SETS = {
    "cc-pVDZ": [
        "water",
        "h2s",
        "hbr",
        "formaldehyde",
        "thioformaldehyde",
        "o",
        "s",
        "br",
    ],
    "x2c-SVPall": ["hbr", "hi", "i"],
}

# The fixed turn (z-y-z Euler angles, radians) and shift (bohr).
EULER = (0.37, 0.91, 1.43)
SHIFT = np.array([0.11, -0.23, 0.17])


def rotation(alpha: float, beta: float, gamma: float) -> np.ndarray:
    def rz(t):
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    c, s = math.cos(beta), math.sin(beta)
    ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return rz(alpha) @ ry @ rz(gamma)


def table() -> dict:
    turn = rotation(*EULER)
    molecules = {}
    for name, atoms, charge, multiplicity, placed in SYSTEMS:
        entry = []
        for symbol, *xyz in atoms:
            r = np.array(xyz) / common.ANGSTROM_PER_BOHR
            if placed:
                r = turn @ r + SHIFT
                assert np.all(np.abs(r) > 1e-3), (name, symbol, r)
            entry.append([symbol, [float(v) for v in r]])
        molecules[name] = {
            "atoms": entry,
            "charge": charge,
            "multiplicity": multiplicity,
        }
    return {
        "basis": common.BASIS_NAME,
        "units": "bohr",
        "order": [name for name, *_ in SYSTEMS],
        "sets": SETS,
        "molecules": molecules,
    }


def main() -> int:
    start = time.perf_counter()
    common.DATA.mkdir(parents=True, exist_ok=True)
    common.write_json("molecules.json", table())
    common.write_constants()
    assert tuple(SETS) == common.BASES
    for basis in common.BASES:
        for name in common.molecule_names(basis):
            for contraction in common.CONTRACTIONS:
                tree = common.mole(name, contraction, basis=basis)
                for label, integral in (
                    ("s", "int1e_ovlp"),
                    ("t", "int1e_kin"),
                    ("v", "int1e_nuc"),
                ):
                    common.save(
                        f"harness/{tree.case}_{label}",
                        tree.to_tree(tree.mol.intor(integral)),
                    )
                print(f"{basis:10s} {name:17s} {contraction:12s} nao {tree.nao}")
    print(f"molecules.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
