#!/usr/bin/env python3
"""The two-component SCF (#6172): PySCF's
`scf.GHF(mol).x2c1e().density_fit()`.

Writes `data/ghf/energies.json`: for water and HBr in contracted cc-pVDZ
fitted in cc-pVDZ-JKFIT, HI and TlH in contracted x2c-SVPall-2c fitted in
its acCD set, and the Br atom in cc-pVDZ with 5/6 of an electron in each of
its 31st to 36th spinors (`CASES`), each case's total `energy` and every
`spinor_energies`, ascending, hartree.

PySCF's DIIS drops the directions of its Gram matrix whose eigenvalue is
under an absolute 1e-14, all of them near convergence: left so, HI takes 81
cycles and TlH does not converge in 100, so the residuals are scaled here
(`ScaledDiis`). Its `kernel` returns the spinor energies of the Fock matrix
before the last density; written are those of the last density's, whose
largest residual element in the orbital basis is asserted under 1e-8.

Nothing run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/ghf.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from pyscf import lib, scf

# The molecule, its set, and the open shell: the filled spinors below it and
# the occupation of each of its six.
CASES = (
    ("water", "cc-pVDZ", None),
    ("hbr", "cc-pVDZ", None),
    ("hi", "x2c-SVPall-2c", None),
    ("tlh", "x2c-SVPall-2c", None),
    ("br", "cc-pVDZ", (30, 5 / 6)),
)
RESIDUAL_BAR = 1e-8
ERROR_SCALE = 1e4


class ScaledDiis(scf.diis.CDIIS):
    """PySCF's CDIIS with its residual times `ERROR_SCALE`: the coefficients
    are the same, the absolute cutoff further down."""

    def update(self, s, d, f, *args, **kwargs):
        error = scf.diis.get_err_vec(s, d, f, self.Corth)
        return lib.diis.DIIS.update(self, f, xerr=ERROR_SCALE * error)


def occupations(energies: np.ndarray, core: int, fraction: float) -> np.ndarray:
    """One electron in each of the `core` lowest spinors, `fraction` in each
    of the next six."""
    order = np.argsort(energies)
    occ = np.zeros(energies.size)
    occ[order[:core]] = 1.0
    occ[order[core : core + 6]] = fraction
    return occ


def main() -> int:
    out = {}
    for name, basis, shell in CASES:
        start = time.perf_counter()
        tree = common.mole(name, "contracted", basis=basis)
        mf = scf.GHF(tree.mol).x2c1e()
        mf = mf.density_fit(auxbasis=common.aux_basis(name, basis))
        if shell is not None:
            mf.get_occ = lambda e=None, c=None, shell=shell: occupations(e, *shell)
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-9
        mf.max_cycle = 100
        mf.diis = ScaledDiis(mf)
        mf.kernel()
        assert mf.converged, name
        density = mf.make_rdm1()
        overlap = mf.get_ovlp()
        fock = mf.get_fock(dm=density)
        energies, c = mf.eig(fock, overlap)
        fds = c.conj().T @ fock @ density @ overlap @ c
        residual = np.abs(fds - fds.conj().T).max()
        assert residual < RESIDUAL_BAR, (name, residual)
        energy = mf.energy_tot(dm=density)
        out[tree.case] = {
            "energy": float(energy),
            "spinor_energies": [float(e) for e in energies],
        }
        pairs = np.abs(energies[1::2] - energies[::2]).max()
        print(
            f"{tree.case}: E {energy:.10f}, n {tree.nao}, "
            f"naux {mf.with_df.auxmol.nao}, {mf.cycles} cycles, "
            f"residual {residual:.1e}, pairs within {pairs:.1e}, "
            f"{time.perf_counter() - start:.2f} s",
            flush=True,
        )
    (common.DATA / "ghf").mkdir(exist_ok=True)
    common.write_json("ghf/energies.json", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
