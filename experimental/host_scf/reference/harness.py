#!/usr/bin/env python3
"""The milestone's fixed molecules, and the harness's S, T, V and (P|Q)
(#5657).

Writes, under `data/`:

- `molecules.json`: every molecule the milestone runs, in bohr, with its
  charge and multiplicity, the closed shells in `order` and the open ones
  in `open_shell` (`open_shell_ks` for the Kohn-Sham of
  `experimental/grid`), and the orbital and fitting sets' names, the one
  table both sides read (`common.mole` and `common.aux_mole` here,
  `fb_host_scf::molecules` in Rust);
- `harness/<name>_{s,t,v}.npy`: PySCF's `int1e_ovlp`, `int1e_kin` and
  `int1e_nuc` of each in cc-pVDZ, and `harness/<name>_metric.npy`, its
  `int2c2e` in cc-pVDZ-JKFIT, in the tree's AO order and normalization,
  which `tests/harness.rs` holds `fb-integrals-host`'s to. That test is
  what proves `common.py`'s map, on both sets.

The geometries are `experimental/relativistic`'s (#5447): experimental
equilibria in angstrom, converted with the tree's Bohr radius, then turned
by one fixed rotation and shifted, so no atom lies on a coordinate axis or
plane and every Cartesian component of a later gradient is reached (`BOHR`'s
are given where they stand).

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/host_scf/reference/harness.py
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
# Triplet methylene's and the hydroxyl radical's experimental equilibria.
CH2_CH, CH2_ANGLE = 1.0753, 133.93
OH = 0.96966
# H2CO: C=O along z, the CH2 in the xz plane.
FORMALDEHYDE = (1.2033, 1.1005, 116.18)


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


# (name, atoms in angstrom, charge, multiplicity)
SYSTEMS = [
    ("water", bent("O", "H", WATER_OH, WATER_ANGLE), 0, 1),
    ("formaldehyde", carbonyl("O", *FORMALDEHYDE), 0, 1),
    ("h2s", bent("S", "H", H2S_SH, H2S_ANGLE), 0, 1),
]

# The open shells, for the UHF: a list of their own (`open_shell`), so `order`
# stays the closed-shell set every restricted module runs over.
OPEN_SHELL = [
    ("methylene", bent("C", "H", CH2_CH, CH2_ANGLE), 0, 3),
    ("hydroxyl", [("O", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, OH)], 0, 2),
]

# The open shells of experimental/grid's Kohn-Sham, where hydroxyl's does not
# converge: methylene above and the NH2 radical, given in bohr as they stand.
# A third list (`open_shell_ks`), so the two above stay the UHF's and the RHF's.
OPEN_SHELL_KS = ["methylene", "nh2"]
BOHR = [
    (
        "nh2",
        [
            ("N", 0.11, -0.23, 0.17),
            ("H", 1.62, 0.95, 0.31),
            ("H", -1.31, 1.02, -0.12),
        ],
        0,
        2,
    ),
]

# The fixed turn (z-y-z Euler angles, radians) and shift (bohr),
# experimental/relativistic's.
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
    for name, atoms, charge, multiplicity in SYSTEMS + OPEN_SHELL:
        entry = []
        for symbol, *xyz in atoms:
            r = turn @ (np.array(xyz) / common.ANGSTROM_PER_BOHR) + SHIFT
            assert np.all(np.abs(r) > 1e-3), (name, symbol, r)
            entry.append([symbol, [float(v) for v in r]])
        molecules[name] = {
            "atoms": entry,
            "charge": charge,
            "multiplicity": multiplicity,
        }
    for name, atoms, charge, multiplicity in BOHR:
        molecules[name] = {
            "atoms": [[symbol, list(xyz)] for symbol, *xyz in atoms],
            "charge": charge,
            "multiplicity": multiplicity,
        }
    return {
        "basis": common.BASIS_NAME,
        "aux_basis": common.AUX_NAME,
        "units": "bohr",
        "order": [name for name, *_ in SYSTEMS],
        "open_shell": [name for name, *_ in OPEN_SHELL],
        "open_shell_ks": OPEN_SHELL_KS,
        "molecules": molecules,
    }


def main() -> int:
    start = time.perf_counter()
    common.write_json("molecules.json", table())
    for name in common.molecule_names():
        tree = common.mole(name)
        for label, integral in (
            ("s", "int1e_ovlp"),
            ("t", "int1e_kin"),
            ("v", "int1e_nuc"),
        ):
            common.save(
                f"harness/{name}_{label}", tree.to_tree(tree.mol.intor(integral))
            )
        aux = common.aux_mole(name)
        common.save(f"harness/{name}_metric", aux.to_tree(aux.mol.intor("int2c2e")))
        print(f"{name:13s} nao {tree.nao:3d}  naux {aux.nao:4d}")
    print(f"harness.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
