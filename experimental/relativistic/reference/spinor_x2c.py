#!/usr/bin/env python3
"""The two-component one-electron X2C core Hamiltonians with spin-orbit
coupling (#6164): PySCF's `scf.GHF(mol).x2c1e().get_hcore()`
(`x2c.x2c.SpinOrbitalX2CHelper`, `approx` `1e`).

Writes, under `data/spinor_x2c/`, in the tree's AO order and normalization
(`common.TreeMole.to_tree` on each spin block), alpha functions then beta:

- `<case>_h_re.npy`, `<case>_h_im.npy`: the `2n x 2n` complex Hermitian
  core Hamiltonian over the contracted set, PySCF's default `xuncontract`,
  for water and HBr in cc-pVDZ and HI and TlH in x2c-SVPall-2c with point
  nuclei;
- `<case>_gaussian_h_re.npy`, `..._im.npy`: HI's with `mol.nucmod = 'G'`.

`tests/spinor_x2c.rs` holds `spinor_x2c::spinor_core_hamiltonian` to them.
A rerun regenerates every file byte for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/spinor_x2c.py
"""

from __future__ import annotations

import sys
import time

import common
import gaussian_nucleus_x2c
import numpy as np

# (molecule, basis, nucmod)
CASES = (
    ("water", "cc-pVDZ", None),
    ("hbr", "cc-pVDZ", None),
    ("hi", "x2c-SVPall-2c", None),
    ("hi", "x2c-SVPall-2c", "G"),
    ("tlh", "x2c-SVPall-2c", None),
)


def spinor_to_tree(tree: common.TreeMole, matrix: np.ndarray) -> np.ndarray:
    """A `2n x 2n` matrix over PySCF's GHF functions, each spin block
    carried to the tree."""
    n = tree.nao
    blocks = tree.to_tree(matrix.reshape(2, n, 2, n), axes=(1, 3))
    return blocks.reshape(2 * n, 2 * n)


def main() -> int:
    from pyscf import scf
    from pyscf.lib import param
    from pyscf.x2c import x2c

    assert float(param.LIGHT_SPEED) == common.light_speed()
    for name, basis, nucmod in CASES:
        kwargs = {} if nucmod is None else {"nucmod": nucmod}
        tree = common.mole(name, basis=basis, **kwargs)
        if nucmod is not None:
            gaussian_nucleus_x2c.check_model(tree.mol)
        mf = scf.GHF(tree.mol).x2c1e()
        assert isinstance(mf.with_x2c, x2c.SpinOrbitalX2CHelper)
        start = time.perf_counter()
        h = mf.get_hcore()
        seconds = time.perf_counter() - start
        h = spinor_to_tree(tree, h)
        stem = f"spinor_x2c/{tree.case}" + ("_gaussian" if nucmod else "")
        common.save(f"{stem}_h_re", h.real)
        common.save(f"{stem}_h_im", h.imag)
        print(f"{stem}: n {tree.nao}, {seconds:.2f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
