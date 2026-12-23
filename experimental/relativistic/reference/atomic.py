#!/usr/bin/env python3
"""The atomic spin-free X2C references (#5449).

Writes, under `data/atomic/`, for each of the atoms O, S and Br of
`molecules.json` in cc-pVDZ uncontracted, in the tree's AO order and
normalization (`common.TreeMole.to_tree`):

- `<atom>_{s,t,v,w}.npy`: PySCF's `int1e_ovlp`, `int1e_kin`, `int1e_nuc`
  and `int1e_pnucp` (`W = p·Vp` of the point nucleus), which
  `tests/atomic.rs` holds `fb_relativistic::atomic`'s closed-form radial
  blocks, expanded to the AO block, to;
- `<atom>_h.npy`: PySCF's spin-free X2C core Hamiltonian
  (`pyscf.x2c.sfx2c1e`) of the atom in that set, with `xuncontract`
  off, since the basis already is uncontracted: no contraction step
  enters, and the X2C is the one-electron, molecular-X one (`approx`
  `1e`), which on an atom is the atomic one;
- `cond.json`: each atom's `cond(S)`, the bar's scale (`notes/atomic.md`).

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/atomic.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np

ATOMS = ("o", "s", "br")


def main() -> int:
    from pyscf import scf
    from pyscf.lib import param

    assert float(param.LIGHT_SPEED) == common.light_speed()
    cond = {}
    for name in ATOMS:
        start = time.perf_counter()
        tree = common.mole(name, "uncontracted")
        mol = tree.mol
        integrals = {
            "s": mol.intor_symmetric("int1e_ovlp"),
            "t": mol.intor_symmetric("int1e_kin"),
            "v": mol.intor_symmetric("int1e_nuc"),
            "w": mol.intor_symmetric("int1e_pnucp"),
        }
        mf = scf.RHF(mol).sfx2c1e()
        mf.with_x2c.xuncontract = False
        integrals["h"] = mf.get_hcore()
        for label, matrix in integrals.items():
            common.save(f"atomic/{name}_{label}", tree.to_tree(matrix))
        eigenvalues = np.linalg.eigvalsh(integrals["s"])
        cond[name] = float(eigenvalues[-1] / eigenvalues[0])
        seconds = time.perf_counter() - start
        print(
            f"{name}: nao {mol.nao}, cond(S) {cond[name]:.3e}, {seconds:.2f} s",
            flush=True,
        )
    common.write_json("atomic/cond.json", cond)
    return 0


if __name__ == "__main__":
    sys.exit(main())
