#!/usr/bin/env python3
"""The solvated DF-RHF (#5670): PySCF's `scf.RHF(mol).density_fit().PCM()`.

Writes, under `data/scf/`, for each of host_scf's molecules, `<name>.json`:
per case (`<method>_<solvent>`, and `vacuum`) the total energy, `G`
(`solvation`), the dipole moment (atomic units, about the origin), and
PySCF's iterations; and `<name>_<case>_d.npy`, the converged density in the
tree's order and normalization, for `gradient.py`.

Converged as host_scf's `rhf.py`. Nothing run-dependent is written. From the
worktree root:

    uv run --group tools python experimental/solvation/reference/scf.py
"""

from __future__ import annotations

import sys
import time

import common
from pyscf import scf
from pyscf.solvent.pcm import PCM

CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-10


def solvated(
    name: str, method: str | None = None, epsilon: float = 1.0, order: int = 29
):
    """The converged DF-RHF of `name`, in the solvent if a method is given, on
    spheres of the Lebedev rule of `order` (29, PySCF's default, has 302
    points)."""
    tree, aux = common.mole(name), common.aux_mole(name)
    mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.mol.basis)
    if method is not None:
        model = PCM(tree.mol)
        model.method, model.eps, model.lebedev_order = method, epsilon, order
        mf = mf.PCM(model)
    mf.verbose = 0
    mf.max_cycle = 200
    mf.conv_tol, mf.conv_tol_grad = CONV_TOL, CONV_TOL_GRAD
    mf.kernel()
    assert mf.converged, (name, method, epsilon)
    return tree, mf


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        cases = [("vacuum", None, 1.0)]
        for key, method in common.METHODS:
            cases += [(f"{key}_{s}", method, e) for s, e in common.SOLVENTS]
        out = {}
        for case, method, epsilon in cases:
            tree, mf = solvated(name, method, epsilon)
            dipole = mf.dip_moment(unit="AU", verbose=0)
            out[case] = {
                "energy": float(mf.e_tot),
                "solvation": float(mf.scf_summary.get("e_solvent", 0.0)),
                "dipole": [float(x) for x in dipole],
                "cycles": int(mf.cycles),
            }
            if method is not None:
                common.save(
                    f"scf/{name}_{case}_d", tree.density_to_tree(mf.make_rdm1())
                )
            print(f"{name:13s} {case:14s} E {mf.e_tot:.10f}  {mf.cycles} cycles")
        common.write_json(f"scf/{name}.json", out)
    print(f"scf.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
