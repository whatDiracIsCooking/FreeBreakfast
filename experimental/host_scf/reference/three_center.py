#!/usr/bin/env python3
"""The three-centre integrals (mu nu|P) (#5658): PySCF's `int3c2e`.

Writes, under `data/three_center/`, for each molecule of `molecules.json`:

- `<name>_eri3.npy`: `int3c2e` between the molecule in cc-pVDZ and in
  cc-pVDZ-JKFIT, in the tree's AO order and normalization on all three
  axes, packed as `fb_host_scf::three_center` lays it out: the pair
  `(mu, nu)`, `nu <= mu`, at `mu (mu + 1) / 2 + nu`, and the element of
  pair `k` and aux function `P` at `k * naux + P`, so the file is the
  column-major `naux x npairs` array;
- `<name>_points.json` and `<name>_points_eri3.npy`: a seeded all-s
  fitting set, one primitive per centre at off-atom centres (the
  solvation prototype's smeared surface charges), on ghost atoms, and
  `int3c2e` over it, packed the same way.

And `high_l.json` with `high_l_eri3.npy`: water's atoms over an orbital set
of its own through g and a fitting set through l = 8 (the tree's limits),
one primitive per shell but one contracted d, so every class the module
reaches is held to PySCF, not only the carried sets' d and f.

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/host_scf/reference/three_center.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from pyscf.df import incore

# The all-s set: this many centres per molecule, in the molecule's box
# grown by PAD bohr, none within CLEARANCE bohr of an atom, exponents
# log-uniform in EXPONENTS.
POINTS = 24
PAD = 2.0
CLEARANCE = 0.7
EXPONENTS = (0.05, 20.0)
SEED = 5658

# The high-l sets, per element: (l, exponents, coefficients).
HIGH_L_ORBITAL = {
    "O": [
        (0, [1.3], [1.0]),
        (1, [0.9], [1.0]),
        (2, [2.1, 0.6], [0.4, 0.7]),
        (2, [1.1], [1.0]),
        (3, [0.8], [1.0]),
        (4, [0.7], [1.0]),
    ],
    "H": [
        (0, [0.5], [1.0]),
        (1, [0.6], [1.0]),
        (4, [0.9], [1.0]),
    ],
}
HIGH_L_AUX = {
    "O": [(ell, [0.4 + 0.15 * ell], [1.0]) for ell in range(9)],
    "H": [(0, [0.8], [1.0]), (3, [0.7], [1.0]), (8, [1.1], [1.0])],
}


def packed(eri3: np.ndarray) -> np.ndarray:
    """`(nao, nao, naux)` in the tree's order, packed to the column-major
    `naux x npairs` array of the module's layout."""
    rows, cols = np.tril_indices(eri3.shape[0])
    return eri3[rows, cols, :].T


def tensor(tree: common.TreeMole, aux: common.TreeMole) -> np.ndarray:
    eri3 = incore.aux_e2(tree.mol, aux.mol, "int3c2e", aosym="s1")
    return packed(aux.to_tree(tree.to_tree(eri3, (0, 1)), (2,)))


def points(name: str, rng: np.random.Generator) -> list[dict]:
    atoms = np.array([r for _, r in common.molecule(name)["atoms"]])
    low, high = atoms.min(axis=0) - PAD, atoms.max(axis=0) + PAD
    out = []
    while len(out) < POINTS:
        r = rng.uniform(low, high)
        if np.min(np.linalg.norm(atoms - r, axis=1)) < CLEARANCE:
            continue
        exponent = float(np.exp(rng.uniform(*np.log(EXPONENTS))))
        out.append({"center": [float(v) for v in r], "exponent": exponent})
    return out


def point_mole(name: str, centres: list[dict]) -> common.TreeMole:
    atoms = [(f"X{i}", tuple(p["center"])) for i, p in enumerate(centres)]
    return common.tree_mole(
        f"{name}_points",
        atoms,
        lambda i, _symbol: [(0, [centres[i]["exponent"]], [1.0])],
    )


def high_l() -> None:
    atoms = [(symbol, tuple(r)) for symbol, r in common.molecule("water")["atoms"]]

    def of(table):
        return lambda _atom, symbol: table[symbol]

    tree = common.tree_mole("high_l", atoms, of(HIGH_L_ORBITAL))
    aux = common.tree_mole("high_l_aux", atoms, of(HIGH_L_AUX))
    sets = {
        "orbital": {s: [list(shell) for shell in v] for s, v in HIGH_L_ORBITAL.items()},
        "aux": {s: [list(shell) for shell in v] for s, v in HIGH_L_AUX.items()},
    }
    common.write_json("three_center/high_l.json", {"molecule": "water", **sets})
    common.save("three_center/high_l_eri3", tensor(tree, aux))
    print(f"{'high_l':13s} nao {tree.nao:3d}  naux {aux.nao:4d}")


def main() -> int:
    start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    for name in common.molecule_names():
        tree = common.mole(name)
        aux = common.aux_mole(name)
        common.save(f"three_center/{name}_eri3", tensor(tree, aux))
        centres = points(name, rng)
        common.write_json(f"three_center/{name}_points.json", {"points": centres})
        common.save(
            f"three_center/{name}_points_eri3", tensor(tree, point_mole(name, centres))
        )
        print(f"{name:13s} nao {tree.nao:3d}  naux {aux.nao:4d}")
    high_l()
    print(f"three_center.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
