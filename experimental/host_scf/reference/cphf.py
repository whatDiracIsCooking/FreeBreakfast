#!/usr/bin/env python3
"""The static dipole polarizability of the DF-RHF (#5663).

Writes, under `data/cphf/`, for each molecule of `molecules.json`,
`<name>.json`: the static dipole polarizability `alpha` (a 3 x 3 list of
rows, `alpha[k][l] = d mu_k / d E_l`, atomic units) of the molecule in
cc-pVDZ fitted in cc-pVDZ-JKFIT (both the tree's documents), and the DF-RHF's
energy (`energy`), for the PR.

The SCF is `scf.RHF(mol).density_fit(auxbasis=...)` converged as
`rhf.py`'s. The polarizability is PySCF's own recipe (that of
`pyscf.prop.polarizability.rhf`, which the `tools` group does not carry):
the dipole integrals `int1e_r`, the occupied-virtual right-hand sides and
`mf.gen_response(hermi=1)`'s fitted response of `dm1 = 2 (C_v U C_o^T +
h.c.)`. The golden solves those equations densely, the orbital Hessian
built column by column from the same response, so its residual is
rounding (printed). PySCF's iterative `scf.cphf.solve` is run beside
it as a check, to `KRYLOV_AGREE`: its Krylov solver stops at a residual
of 1e-5 whatever its `tol` (2.6e-7 in `alpha` on water), too loose for
the test's 1e-6 bar to rest on.

The polarizability is a property of the basis's span, so nothing is
carried to the tree's order or normalization. Nothing run-dependent is
written, so a rerun regenerates every file byte for byte. From the
worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/host_scf/reference/cphf.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from pyscf import scf
from pyscf.scf import cphf

CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-10
CPHF_TOL = 1e-12
KRYLOV_AGREE = 1e-6


def polarizability(mf) -> tuple[np.ndarray, float]:
    """`alpha` of the dense solve, and its equations' largest residual."""
    mol = mf.mol
    c = mf.mo_coeff
    occ = mf.mo_occ > 0
    orbo, orbv = c[:, occ], c[:, ~occ]
    nocc, nvir = orbo.shape[1], orbv.shape[1]
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r = mol.intor_symmetric("int1e_r", comp=3)
    # h1 = E . r: the electron's energy in the field.
    h1 = np.einsum("xpq,pa,qi->xai", r, orbv, orbo)
    response = mf.gen_response(hermi=1)
    gaps = mf.mo_energy[~occ][:, None] - mf.mo_energy[occ][None, :]

    def density(u):
        half = np.einsum("pa,xai,qi->xpq", orbv, u, orbo)
        return 2.0 * (half + half.transpose(0, 2, 1))

    def vind(u):
        u = u.reshape(-1, nvir, nocc)
        v = response(density(u))
        return np.einsum("xpq,pa,qi->xai", v, orbv, orbo).ravel()

    u, _ = cphf.solve(
        lambda u: vind(u).reshape(-1, nvir, nocc),
        mf.mo_energy,
        mf.mo_occ,
        h1,
        max_cycle=200,
        tol=CPHF_TOL,
    )
    krylov = -np.einsum("kpq,lpq->kl", r, density(u.reshape(3, nvir, nocc)))

    # The same equations solved densely: H = diag(gaps) + the response.
    size = nvir * nocc
    hessian = np.empty((size, size))
    for column in range(size):
        unit = np.zeros(size)
        unit[column] = 1.0
        hessian[:, column] = vind(unit) + gaps.ravel() * unit
    rhs = -h1.reshape(3, size).T
    dense = np.linalg.solve(hessian, rhs).T.reshape(3, nvir, nocc)
    alpha = -np.einsum("kpq,lpq->kl", r, density(dense))
    assert np.abs(alpha - krylov).max() < KRYLOV_AGREE, (alpha, krylov)
    residual = np.abs(hessian @ dense.reshape(3, size).T - rhs).max()
    return alpha, float(residual)


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        tree = common.mole(name)
        aux = common.aux_mole(name)
        mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.mol.basis)
        mf.conv_tol = CONV_TOL
        mf.conv_tol_grad = CONV_TOL_GRAD
        mf.verbose = 0
        energy = mf.kernel()
        assert mf.converged, name
        alpha, residual = polarizability(mf)
        common.write_json(
            f"cphf/{name}.json",
            {
                "alpha": [[float(x) for x in row] for row in alpha],
                "energy": float(energy),
            },
        )
        diagonal = "  ".join(f"{alpha[k, k]:.6f}" for k in range(3))
        print(
            f"{name:13s} nao {tree.nao:3d}  alpha diag {diagonal}  res {residual:.1e}"
        )
    print(f"cphf.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
