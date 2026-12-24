#!/usr/bin/env python3
"""The solvated DF-UHF (#5919): PySCF's `scf.UHF(mol).density_fit().PCM()`.

Writes `data/uhf/<name>.json` for each of host_scf's two open-shell
molecules: per case (`<method>_<solvent>`) the total energy, `G`
(`solvation`), `<S^2>` (`s_squared`), the dipole moment (atomic units, about
the origin), and the smallest eigenvalue of the orbital Hessian
(`curvature`, hartree, PySCF's `newton_ah` one).

The hydroxyl radical's hole may turn about the bond at no cost in vacuum;
in the cavity only the surface's discretization holds it, by a few 1e-7
hartree. PySCF's DIIS stalls there at an orbital gradient of about 1e-7 and
its iterative second-order solver no lower, so after the DIIS each run is
finished by Newton steps with the whole orbital Hessian, the solvent's
response in it, 158 and 130 rotations. Every golden is a minimum: the
Hessian is positive there.

Nothing run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        python experimental/solvation/reference/uhf.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
import scipy.linalg
from pyscf import scf
from pyscf.solvent.pcm import PCM

GRADIENT_TOL = 1e-10
# The longest Newton step, as a rotation's norm.
STEP = 0.3


def orbital_hessian(mf, orbitals, occupations):
    """The gradient over the occupied-virtual rotations of both spins and the
    whole Hessian, `newton_ah.gen_g_hop_uhf`'s, its products taken as one
    batch of densities."""
    nao = mf.mol.nao
    fock = mf.get_fock(dm=mf.make_rdm1(orbitals, occupations))
    gradient, diagonal, spaces, densities = [], [], [], []
    for spin, (c, n) in enumerate(zip(orbitals, occupations, strict=True)):
        occupied, virtual = c[:, n > 0], c[:, n == 0]
        gradient.append((virtual.T @ fock[spin] @ occupied).ravel())
        diagonal.append(
            np.kron(virtual.T @ fock[spin] @ virtual, np.eye(occupied.shape[1]))
            - np.kron(np.eye(virtual.shape[1]), occupied.T @ fock[spin] @ occupied)
        )
        rotated = np.einsum("pa,qi->aipq", virtual, occupied).reshape(-1, nao, nao)
        density = np.zeros((2, *rotated.shape))
        density[spin] = rotated + rotated.transpose(0, 2, 1)
        spaces.append((virtual, occupied))
        densities.append(density)
    response = mf.gen_response(orbitals, occupations, hermi=1)
    potential = response(np.concatenate(densities, axis=1))
    coupling = [
        np.einsum("pa,npq,qi->nai", virtual, potential[spin], occupied, optimize=True)
        for spin, (virtual, occupied) in enumerate(spaces)
    ]
    hessian = np.hstack([block.reshape(len(block), -1) for block in coupling])
    hessian += scipy.linalg.block_diag(*diagonal)
    return np.concatenate(gradient), 0.5 * (hessian + hessian.T)


def newton(mf) -> float:
    """`mf` taken to the minimum its orbitals are near, in place; the
    smallest eigenvalue of the Hessian there."""
    second = mf.newton()
    orbitals, occupations = mf.mo_coeff, mf.mo_occ
    for _ in range(40):
        gradient, hessian = orbital_hessian(mf, orbitals, occupations)
        values, vectors = np.linalg.eigh(hessian)
        if np.abs(gradient).max() < GRADIENT_TOL:
            break
        # Down along a negative curvature as along a positive one.
        step = -vectors @ (vectors.T @ gradient / np.abs(values))
        step *= min(1.0, STEP / np.linalg.norm(step))
        rotation = second.update_rotate_matrix(step, occupations)
        orbitals = second.rotate_mo(orbitals, rotation)
    else:
        raise AssertionError(f"the gradient is {np.abs(gradient).max():.1e}")
    assert values[0] > 0.0, values[0]
    # The gradient reads the orbital energies.
    fock = mf.get_fock(dm=mf.make_rdm1(orbitals, occupations))
    mf.mo_energy, mf.mo_coeff = mf.canonicalize(orbitals, occupations, fock)
    mf.e_tot = mf.energy_tot(mf.make_rdm1())
    mf.converged = True
    return float(values[0])


def solvated(name: str, method: str, epsilon: float):
    """The converged DF-UHF of `name` in the solvent, and the smallest
    eigenvalue of its orbital Hessian."""
    tree, aux = common.mole(name), common.aux_mole(name)
    model = PCM(tree.mol)
    model.method, model.eps = method, epsilon
    model.equilibrium_solvation = True
    mf = scf.UHF(tree.mol).density_fit(auxbasis=aux.mol.basis).PCM(model)
    mf.verbose = 0
    mf.max_cycle = 30
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    mf.kernel()
    return mf, newton(mf)


def main() -> int:
    start = time.perf_counter()
    for name in common.host.open_shell_names():
        out = {}
        for key, method in common.METHODS:
            for solvent, epsilon in common.SOLVENTS:
                case = f"{key}_{solvent}"
                mf, curvature = solvated(name, method, epsilon)
                out[case] = {
                    "energy": float(mf.e_tot),
                    "solvation": float(mf.scf_summary["e_solvent"]),
                    "s_squared": float(mf.spin_square()[0]),
                    "dipole": [float(x) for x in mf.dip_moment(unit="AU", verbose=0)],
                    "curvature": curvature,
                }
                print(
                    f"{name:10s} {case:14s} E {mf.e_tot:.12f}  "
                    f"<S2> {out[case]['s_squared']:.8f}  curvature {curvature:.2e}"
                    f"  {time.perf_counter() - start:.0f} s",
                    flush=True,
                )
        common.write_json(f"uhf/{name}.json", out)
    print(f"uhf.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
