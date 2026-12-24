#!/usr/bin/env python3
"""The solvated DF-RKS (#6400): PySCF's
`dft.RKS(mol).density_fit().PCM()` on `experimental/grid`'s grid.

The Kohn-Sham object is the grid crate's own golden's, built by its
generator (`tools/grid/reference_ks_scf.py`, imported): the tree's two bases,
host_scf's geometries, the functionals and libxc's thresholds, no AO or
density cutoff, and the SSF grid, whose points and weights
`experimental/grid` holds to PySCF's.

Writes `data/ks/<name>.json`: per case (`<functional>_vacuum` and
`<functional>_<method>_water`) the total energy, the semilocal E_xc (`exc`,
no exact exchange in it), the electrons on the grid, `G` (`solvation`), the
dipole moment (atomic units, about the origin) and PySCF's iterations. The
grid's point count is in `points`.

`solvated` is what the generators over this one take. Nothing run-dependent
is written. From the worktree root:

    uv run --group tools python experimental/solvation/reference/ks.py
"""

from __future__ import annotations

import sys
import time

import common

# The grid crate's generators; after `common`, which sets the threads.
sys.path.append(str(common.HERE.parents[2] / "tools" / "grid"))

import reference_ks_scf  # noqa: E402
from pyscf.solvent.pcm import PCM  # noqa: E402

FUNCTIONALS = list(reference_ks_scf.FUNCTIONALS)
METHODS = [m for m in common.METHODS if m[0] != "ssvpe"]
WATER = dict(common.SOLVENTS)["water"]
# The level of the grid crate's gradient and response goldens.
LEVEL = reference_ks_scf.GRAD_LEVEL


def solvated(name: str, functional: str, method: str | None, epsilon: float = WATER):
    """The converged DF-RKS of `name`, in the solvent if a method (PySCF's
    name) is given. Its AOs are PySCF's."""
    if not reference_ks_scf.CODES:
        reference_ks_scf.start()
    mf, _ = reference_ks_scf.mean_field(name, functional, LEVEL)
    if method is not None:
        model = PCM(mf.mol)
        model.method, model.eps = method, epsilon
        mf = mf.PCM(model)
    mf.verbose = 0
    mf.kernel()
    assert mf.converged, (name, functional, method, epsilon)
    return mf


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        out = {}
        for functional in FUNCTIONALS:
            for key, method in [("vacuum", None), *METHODS]:
                case = functional + ("_vacuum" if method is None else f"_{key}_water")
                mf = solvated(name, functional, method)
                electrons, exc, _ = mf._numint.nr_rks(
                    mf.mol, mf.grids, mf.xc, mf.make_rdm1()
                )
                dipole = mf.dip_moment(unit="AU", verbose=0)
                out["points"] = int(mf.grids.weights.size)
                out[case] = {
                    "energy": float(mf.e_tot),
                    "exc": float(exc),
                    "electrons": float(electrons),
                    "solvation": float(mf.scf_summary.get("e_solvent", 0.0)),
                    "dipole": [float(x) for x in dipole],
                    "cycles": int(mf.cycles),
                }
                print(f"{name:13s} {case:22s} E {mf.e_tot:.10f}  {mf.cycles} cycles")
        common.write_json(f"ks/{name}.json", out)
    print(f"ks.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
