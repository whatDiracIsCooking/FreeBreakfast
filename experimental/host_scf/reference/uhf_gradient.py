#!/usr/bin/env python3
"""The DF-UHF nuclear gradient (#5680): PySCF's, with the fitting set's
response (`auxbasis_response = True`).

Writes `data/uhf_gradient/<name>.npy` for each open-shell molecule of
`molecules.json`: `dE/dR`, `3 x natoms` column-major, hartree/bohr, at
`uhf.py`'s stable vacuum SCF, converged here to `rhf.py`'s orbital gradient
of 1e-10, since a gradient is first order in it.

Nothing run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        python experimental/host_scf/reference/uhf_gradient.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
import rhf
import uhf


def main() -> int:
    start = time.perf_counter()
    for name in common.open_shell_names():
        mf = uhf.converged(common.mole(name), common.aux_mole(name))
        mf.conv_tol_grad = rhf.CONV_TOL_GRAD
        mf.kernel(mf.make_rdm1())
        assert mf.converged, name
        method = mf.nuc_grad_method()
        method.auxbasis_response = True
        gradient = method.kernel()
        common.save(f"uhf_gradient/{name}", gradient.T)
        print(f"{name:10s} |g| {np.linalg.norm(gradient):.10f}")
    print(f"uhf_gradient.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
