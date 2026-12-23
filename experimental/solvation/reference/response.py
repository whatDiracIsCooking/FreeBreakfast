#!/usr/bin/env python3
"""The static polarizability of the solvated DF-RHF (#5674).

Writes `data/response/<name>.json`: per case the 3 x 3 polarizability,
atomic units, at `scf.py`'s converged SCF. The equations are host_scf's
`cphf.py`'s, solved densely as there (its docstring says why), and the
response is `mf.gen_response(hermi=1)` with the solvent's
(`PCM._B_dot_x`): PySCF adds that only when
`with_solvent.equilibrium_solvation` is set, off by default, and a static
field's response needs it. The orbital Hessian is built in one call, not a
column at a time, because `_B_dot_x` factors K at each call.

Nothing run-dependent is written. From the worktree root:

    uv run --group tools python experimental/solvation/reference/response.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np

import scf as solvated_scf


def polarizability(mf) -> tuple[np.ndarray, float]:
    """`alpha` and its equations' largest residual."""
    occ = mf.mo_occ > 0
    orbo, orbv = mf.mo_coeff[:, occ], mf.mo_coeff[:, ~occ]
    nocc, nvir = orbo.shape[1], orbv.shape[1]
    size = nvir * nocc
    with mf.mol.with_common_orig((0.0, 0.0, 0.0)):
        r = mf.mol.intor_symmetric("int1e_r", comp=3)
    gaps = mf.mo_energy[~occ][:, None] - mf.mo_energy[occ][None, :]

    def density(u):
        half = np.einsum("pa,xai,qi->xpq", orbv, u, orbo, optimize=True)
        return 2.0 * (half + half.transpose(0, 2, 1))

    def project(f):
        return np.einsum("xpq,pa,qi->xai", f, orbv, orbo, optimize=True)

    units = np.eye(size).reshape(size, nvir, nocc)
    induced = mf.gen_response(hermi=1)(density(units))
    hessian = np.diag(gaps.ravel()) + project(induced).reshape(size, size).T
    rhs = -project(r).reshape(3, size).T
    u = np.linalg.solve(hessian, rhs)
    residual = np.abs(hessian @ u - rhs).max()
    alpha = -np.einsum("kpq,lpq->kl", r, density(u.T.reshape(3, nvir, nocc)))
    return alpha, float(residual)


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        out = {}
        for key, method in common.METHODS:
            for solvent, epsilon in common.SOLVENTS:
                _, mf = solvated_scf.solvated(name, method, epsilon)
                mf.with_solvent.equilibrium_solvation = True
                alpha, residual = polarizability(mf)
                case = f"{key}_{solvent}"
                out[case] = [[float(x) for x in row] for row in alpha]
                print(
                    f"{name:13s} {case:14s} mean {alpha.trace() / 3:.6f}"
                    f"  res {residual:.1e}"
                )
        common.write_json(f"response/{name}.json", out)
    print(f"response.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
