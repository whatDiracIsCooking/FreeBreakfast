#!/usr/bin/env python3
"""The atom-by-atom two-component X2C core Hamiltonians (#6171), assembled
in numpy from PySCF's atomic `X` and `R`.

`x2c.x2c._spin_orbital_atomic_1e_x` gives the atoms' two-component `X` on
the diagonal (`approx = 'atom1e'`), and `x2c.x2c._get_r` each isolated
atom's own `R`, which PySCF's `atom1e` does not use (it takes the
molecule's). With `T`, `V` and `W` the molecule's over the decontracted
primitives,

    h = C† R† [V + T X + X† T + X† (W/4c² − T) X] R C.

Writes, under `data/spinor_dlu/`, in the tree's AO order and normalization,
alpha functions then beta (`spinor_x2c.spinor_to_tree`), the real and
imaginary parts as `_re` and `_im`:

- `<case>_h`: water and HBr in cc-pVDZ, HI in x2c-SVPall-2c, contracted;
- `hbr_contracted_screened_h`: HBr's plus `(i/2) sum_k sigma_k (x) h2e^k`,
  `h2e` on each atom's diagonal the numpy X2C-AMFI block
  (`x2c_amfi.atom_blocks`) at its baked SAD stamp.

A rerun regenerates every file byte for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/spinor_dlu.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
import x2c_amfi
from spinor_x2c import spinor_to_tree

CASES = (("water", "cc-pVDZ"), ("hbr", "cc-pVDZ"), ("hi", "x2c-SVPall-2c"))
SCREENED = "hbr"


def atomic_r(xmol, x: np.ndarray, c: float) -> np.ndarray:
    """Each atom's own `R`, of its block of `x`, on the diagonal."""
    from pyscf.x2c import x2c

    n = xmol.nao
    x = x.reshape(2, n, 2, n)
    r = np.zeros_like(x)
    atoms = x2c._atoms_in_mole(xmol)
    for ia, (_, _, p0, p1) in enumerate(xmol.aoslice_by_atom()):
        atom = atoms[xmol.atom_symbol(ia)]
        m = 2 * (p1 - p0)
        xa = x[:, p0:p1, :, p0:p1].reshape(m, m)
        s = np.kron(np.eye(2), atom.intor_symmetric("int1e_ovlp"))
        t = np.kron(np.eye(2), atom.intor_symmetric("int1e_kin"))
        ra = x2c._get_r(s, s + xa.conj().T @ t @ xa * (0.5 / c**2))
        r[:, p0:p1, :, p0:p1] = ra.reshape(2, p1 - p0, 2, p1 - p0)
    return r.reshape(2 * n, 2 * n)


def dlu_hcore(mol) -> np.ndarray:
    """The contracted `2n x 2n` Hamiltonian in PySCF's GHF functions."""
    from pyscf import scf
    from pyscf.x2c import x2c

    c = common.light_speed()
    xmol, contraction = scf.GHF(mol).x2c1e().with_x2c.get_xmol(mol)
    one = np.eye(2)
    t = np.kron(one, xmol.intor_symmetric("int1e_kin"))
    v = np.kron(one, xmol.intor_symmetric("int1e_nuc"))
    w = x2c._sigma_dot(xmol.intor("int1e_spnucsp"))
    x = x2c._spin_orbital_atomic_1e_x(xmol)
    rc = atomic_r(xmol, x, c) @ np.kron(one, contraction)
    tx = t @ x
    h = v + tx + tx.conj().T + x.conj().T @ (w * (0.25 / c**2) - t) @ x
    return rc.conj().T @ h @ rc


def screening(tree) -> np.ndarray:
    """`(i/2) sum_k sigma_k (x) h2e^k` in the tree's basis."""
    from pyscf.lib import PauliMatrices

    n = tree.nao
    parts = x2c_amfi.decontracted(tree.mol)
    h2e = np.zeros((3, n, n))
    for atom in range(tree.mol.natm):
        _, _, ao0, ao1 = (int(v) for v in tree.mol.aoslice_by_atom()[atom])
        at = np.nonzero((tree.order >= ao0) & (tree.order < ao1))[0]
        assert np.all(np.diff(at) == 1)
        d = x2c_amfi.stamp(int(tree.mol.atom_charge(atom)))
        block = x2c_amfi.atom_blocks(tree, atom, [d], parts)[0]
        h2e[:, at[0] : at[-1] + 1, at[0] : at[-1] + 1] = block
    return 0.5j * sum(np.kron(s, h) for s, h in zip(PauliMatrices, h2e, strict=True))


def save(stem: str, h: np.ndarray) -> None:
    common.save(f"spinor_dlu/{stem}_re", h.real)
    common.save(f"spinor_dlu/{stem}_im", h.imag)


def main() -> int:
    from pyscf.lib import param

    assert float(param.LIGHT_SPEED) == common.light_speed()
    for name, basis in CASES:
        start = time.perf_counter()
        tree = common.mole(name, basis=basis)
        h = spinor_to_tree(tree, dlu_hcore(tree.mol))
        save(f"{tree.case}_h", h)
        if name == SCREENED:
            save(f"{tree.case}_screened_h", h + screening(tree))
        seconds = time.perf_counter() - start
        print(f"{tree.case}: n {tree.nao}, {seconds:.2f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
