#!/usr/bin/env python3
"""The DF-RHF nuclear gradient (#5678): PySCF's, with the fitting set's
response (`auxbasis_response = True`).

Writes `data/rhf_gradient/<name>.npy` for each closed-shell molecule of
`molecules.json`, cc-pVDZ fitted in cc-pVDZ-JKFIT (both the tree's
documents): `dE/dR`, `3 x natoms` column-major, so `3 A + k` in order,
hartree/bohr, at an SCF converged as `rhf.py`'s. And
`data/rhf_gradient/<name>_exchange.npy`, `3 natoms x 2`, the same at the
exchange fractions x of `rhf.py`'s `EXCHANGE_FRACTIONS`, a column each
(#5885): `rhf.mean_field`'s SCF, and the gradient's `J - K/2` with its
fitting set's response as `J - (x/2) K`.

Nothing run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        python experimental/host_scf/reference/rhf_gradient.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
import rhf
from pyscf import lib


def nuclear_gradient(tree, aux, exchange: float = 1.0) -> np.ndarray:
    """`dE/dR`, `natoms x 3`, of the DF-RHF at an exchange fraction."""
    mf = rhf.mean_field(tree, aux, exchange)
    mf.kernel()
    assert mf.converged, exchange
    method = mf.nuc_grad_method()
    method.auxbasis_response = True
    if exchange != 1.0:

        def get_veff(mol=None, dm=None):
            if dm is None:
                dm = mf.make_rdm1()
            j, k = method.get_jk(mol, dm)
            half = 0.5 * exchange
            response = (j.aux - half * k.aux).sum((0, 1))
            return lib.tag_array(j - half * k, aux=response)

        method.get_veff = get_veff
    return np.asarray(method.kernel())


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        tree, aux = common.mole(name), common.aux_mole(name)
        gradient = nuclear_gradient(tree, aux)
        common.save(f"rhf_gradient/{name}", gradient.T)
        print(f"{name:13s} |g| {np.linalg.norm(gradient):.10f}")
        columns = [nuclear_gradient(tree, aux, x) for x in rhf.EXCHANGE_FRACTIONS]
        common.save(
            f"rhf_gradient/{name}_exchange",
            np.stack([g.ravel() for g in columns], axis=1),
        )
        for x, g in zip(rhf.EXCHANGE_FRACTIONS, columns, strict=True):
            print(f"{name:13s} x {x} |g| {np.linalg.norm(g):.10f}")
    print(f"rhf_gradient.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
