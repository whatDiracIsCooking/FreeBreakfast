#!/usr/bin/env python3
"""The milestones' fixed molecules, and the harness's S, T, V and (P|Q)
(#5447, #5635, #6161).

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
  `<name>_<set>_<contraction>` in another set, `hi_x2c-svpall_contracted`:
  `common.case`). That test is what proves `common.py`'s map;
- `harness/<name>_<set>_aux_pq.npy`: PySCF's `int2c2e` of the two heavy
  sets' fitting sets on `AUX_CASES`, the lower triangle packed row by row
  (`fb-integrals-host`'s `metric` packing), its two-centre s-s elements
  the closed form's instead (`fitting_metric` says why).

The heavy sets are not written here. `data/basis/x2c-SVPall.json` and
`data/basis/x2c-SVPall-2c.json` are the Basis Set Exchange's documents for
H, Br, I, Au and Tl, fetched once from the worktree root with

    tools/basis/bse_download.py x2c-SVPall x2c-SVPall-2c \\
        --elements H,Br,I,Au,Tl \\
        -o experimental/relativistic/reference/data/basis

and their fitting sets, `<set>-acCD.json`, are written from them, before
this script runs, in `experimental/relativistic` by

    cargo test --locked --test harness -- --ignored write_fitting_sets

The geometries are experimental equilibria in angstrom, converted with the
tree's Bohr radius, then turned by one fixed rotation and shifted, so no
atom of a molecule lies on a coordinate axis or plane and every Cartesian
component of a later gradient is reached. The atoms sit at the origin, in
their ground terms' multiplicity (O and S triplets, Br, I, Tl and Au
doublets).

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
# r_e of the X 1Sigma+ states of 205Tl1H and 197Au1H, K. P. Huber and
# G. Herzberg, Constants of Diatomic Molecules (1979), as the NIST Chemistry
# WebBook (SRD 69) tabulates them.
TLH = 1.8702
AUH = 1.52385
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
    # The third round (#6161): the 6th row, in the two x2c sets.
    ("tlh", [("Tl", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, TLH)], 0, 1, True),
    ("auh", [("Au", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, AUH)], 0, 1, True),
    ("tl", [("Tl", 0.0, 0.0, 0.0)], 0, 2, False),
    ("au", [("Au", 0.0, 0.0, 0.0)], 0, 2, False),
]

# Which molecules each set runs: cc-pVDZ milestone 103's eight, the two x2c
# sets the heavy ones, HBr the bridge between them.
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
    "x2c-SVPall": ["hbr", "hi", "i", "tlh", "auh", "tl", "au"],
    "x2c-SVPall-2c": ["hbr", "hi", "br", "i", "tlh", "auh", "tl", "au"],
}

# Where each generated fitting set's (P|Q) is written: between them every
# element of the set, on one centre and across two.
AUX_CASES = {
    "x2c-SVPall": ["hbr", "hi", "tlh", "auh"],
    "x2c-SVPall-2c": ["hbr", "hi", "tlh", "auh"],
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


def boys_zero(x: np.ndarray) -> np.ndarray:
    """`F_0(x)` in extended precision: its series of positive terms up to
    x = 50, past which `erfc(sqrt(x))` is under 1e-22 and the asymptote is
    exact."""
    out = np.sqrt(PI / np.maximum(x, 1)) / 2
    near = x <= 50
    y = x[near]
    term = np.ones_like(y)
    total = term.copy()
    for k in range(1, 400):
        term = term * 2 * y / (2 * k + 1)
        total += term
    out[near] = np.exp(-y) * total
    return out


# np.longdouble holds these digits where it is 80 bits (x86) or wider.
PI = np.longdouble("3.14159265358979323846264338327950288")


def two_center_s(a: tuple, b: tuple) -> np.ndarray:
    """`(P|Q)` of the s functions of two atoms, `a` and `b` each its
    `(position, s shells)`, rows `a`'s, in the tree's normalization:
    `2 pi^(5/2) / (p q sqrt(p + q)) F_0(p q / (p + q) R^2)` over the
    primitives, summed in extended precision."""
    exponents, weights = [], []
    for _, shells in (a, b):
        exps = np.array(shells[0][1], dtype=np.longdouble)
        assert all(np.array_equal(exps, np.array(e)) for _, e, _ in shells)
        exponents.append(exps)
        norms = (2 * exps / PI) ** np.longdouble(0.75)
        weights.append(np.array([c for *_, c in shells], dtype=np.longdouble) * norms)
    (p, q), (wp, wq) = exponents, weights
    p = p[:, None]
    r2 = sum(
        (np.longdouble(u) - np.longdouble(v)) ** 2
        for u, v in zip(a[0], b[0], strict=True)
    )
    primitive = 2 * PI ** np.longdouble(2.5) / (p * q * np.sqrt(p + q))
    primitive *= boys_zero(p * q / (p + q) * r2)
    return wp @ primitive @ wq.T


def fitting_metric(name: str, basis: str) -> tuple[common.TreeMole, np.ndarray]:
    """`name`'s fitting set in `basis` and its `(P|Q)`: PySCF's `int2c2e`,
    but for the s functions of two different atoms, `two_center_s`.

    An acCD function is a contraction with large cancelling coefficients:
    the sum of its terms' magnitudes is up to 1e5 times a two-centre s-s
    element, and libcint's one-root Rys fit is good to 7e-14 relative per
    primitive there (0 < x < 15), so PySCF's contracted elements are off by
    up to 6e-10, past the harness's 1e-10. The difference is printed."""
    from pyscf import gto

    tree = common.aux(name, basis)
    metric = tree.to_tree(tree.mol.intor("int2c2e"))
    # Each atom's position, its s shells and where they start: the
    # documents put s first.
    atoms, start = [], 0
    for symbol, position in common.molecule(name)["atoms"]:
        shells = common.aux_shells(int(gto.charge(symbol)), basis)
        s = [shell for shell in shells if shell[0] == 0]
        assert shells[: len(s)] == s
        atoms.append((start, len(s), (position, s)))
        start += sum(2 * ell + 1 for ell, *_ in shells)
    worst = 0.0
    for i, (row, m, a) in enumerate(atoms):
        for column, n, b in atoms[:i]:
            exact = two_center_s(a, b).astype(np.float64)
            block = metric[row : row + m, column : column + n]
            worst = max(worst, float(np.abs(block - exact).max()))
            metric[row : row + m, column : column + n] = exact
    print(f"{basis:13s} {name:17s} int2c2e's two-centre s-s off by {worst:.1e}")
    return tree, metric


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
                print(f"{basis:13s} {name:17s} {contraction:12s} nao {tree.nao}")
        for name in AUX_CASES.get(basis, []):
            tree, metric = fitting_metric(name, basis)
            packed = metric[np.tril_indices(tree.nao)]
            common.save(f"harness/{tree.case}_pq", packed)
            print(f"{basis:13s} {name:17s} {common.AUX:12s} naux {tree.nao}")
    print(f"molecules.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
