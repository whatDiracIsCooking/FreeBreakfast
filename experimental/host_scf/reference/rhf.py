#!/usr/bin/env python3
"""The closed-shell DF-RHF (#5661): PySCF's `scf.RHF(mol).density_fit`.

Writes, under `data/rhf/`, for each molecule of `molecules.json`, the
molecule in cc-pVDZ fitted in cc-pVDZ-JKFIT (both the tree's documents):

- `<name>_d.npy`: the converged density `D = 2 C_occ C_occ^T`, carried to
  the tree's AO order and normalization (`TreeMole.density_to_tree`),
  column-major `nao x nao`;
- `<name>_mo_energy.npy`: the orbital energies, ascending, hartree;
- `<name>.json`: the total energy (`energy`, hartree, nuclear repulsion
  included), the nuclear repulsion (`nuclear_repulsion`), the occupied
  count (`occupied`) and the iterations PySCF took (`cycles`), for the PR;
- `<name>_exchange.json`: `fractions`, for each exchange fraction x of
  `EXCHANGE_FRACTIONS` the total energy with `F = h + J - (x/2) K`
  (`exchange`, `energy`, `cycles`), the same mean field with `get_veff`
  overridden (#5881);
- `<name>_long_range.json`, of `LONG_RANGE_MOLECULES`: `rows`, for each
  `(alpha, beta, omega)` of `LONG_RANGE` the total energy with `F = h + J
  - (alpha K + beta K_lr(omega)) / 2` (`alpha`, `beta`, `omega`, `energy`,
  `cycles`), PySCF's density-fitted RKS of `alpha*HF + beta*LR_HF(omega)`,
  and `<name>_long_range_d<i>.npy` row `i`'s density (#6534).

PySCF converges to `conv_tol` 1e-12 in the energy and `conv_tol_grad`
1e-10 in the orbital gradient, so its side stops at a commutator well under
the tree's 1e-9 and the golden's own error is below either bar. Its start
is its own (MINAO); a converged point does not depend on it.

Nothing run-dependent is written (the cycle count is PySCF's, the same on
a rerun), so a rerun regenerates every file byte for byte. From the
worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/host_scf/reference/rhf.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from pyscf import dft, scf

CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-10
# A pure functional's fraction and B3LYP's; 1 is the Hartree-Fock above.
EXCHANGE_FRACTIONS = (0.0, 0.2)
# The bare Hartree gap is small, so x = 0 takes more than PySCF's 50 cycles.
FRACTION_MAX_CYCLE = 200
# (alpha, beta, omega): CAM-B3LYP's and wB97X's exact exchange.
LONG_RANGE = ((0.19, 0.46, 0.33), (0.157706, 0.842294, 0.3))
LONG_RANGE_MOLECULES = ("water", "formaldehyde")


def mean_field(tree, aux, exchange: float = 1.0):
    """The DF-RHF of `tree`, unconverged, its exchange scaled by `exchange`.

    `get_veff` returns `J - (x/2) K` built whole from the density: PySCF's
    energy is `tr(D h) + tr(D veff) / 2`, so the override scales it too.
    """
    mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.mol.basis)
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.verbose = 0
    if exchange != 1.0:

        def get_veff(mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
            if dm is None:
                dm = mf.make_rdm1()
            j, k = mf.get_jk(mol, dm, hermi)
            return j - 0.5 * exchange * k

        mf.get_veff = get_veff
        mf.max_cycle = FRACTION_MAX_CYCLE
    return mf


def long_range(name: str) -> None:
    """The `LONG_RANGE` rows of molecule `name`: no semilocal part, so the
    quadrature grid enters nothing."""
    tree = common.mole(name)
    aux = common.aux_mole(name)
    rows = []
    for i, (alpha, beta, omega) in enumerate(LONG_RANGE):
        mf = dft.RKS(tree.mol).density_fit(auxbasis=aux.mol.basis)
        mf.xc = f"{alpha}*HF + {beta}*LR_HF({omega})"
        mf.conv_tol = CONV_TOL
        mf.conv_tol_grad = CONV_TOL_GRAD
        mf.max_cycle = FRACTION_MAX_CYCLE
        mf.verbose = 0
        energy = mf.kernel()
        assert mf.converged, (name, alpha, beta, omega)
        common.save(f"rhf/{name}_long_range_d{i}", tree.density_to_tree(mf.make_rdm1()))
        row = {"alpha": alpha, "beta": beta, "omega": omega}
        rows.append({**row, "energy": float(energy), "cycles": int(mf.cycles)})
        print(f"{name:13s} {row}  E {energy:.12f}  {mf.cycles} cycles")
    common.write_json(f"rhf/{name}_long_range.json", {"rows": rows})


def main() -> int:
    start = time.perf_counter()
    for name in common.molecule_names():
        tree = common.mole(name)
        aux = common.aux_mole(name)
        mf = mean_field(tree, aux)
        energy = mf.kernel()
        assert mf.converged, name
        assert mf.with_df.auxmol.nao == aux.nao
        occupied = int(np.count_nonzero(mf.mo_occ))
        assert np.all(mf.mo_occ[:occupied] == 2.0), name
        common.save(f"rhf/{name}_d", tree.density_to_tree(mf.make_rdm1()))
        common.save(f"rhf/{name}_mo_energy", mf.mo_energy)
        common.write_json(
            f"rhf/{name}.json",
            {
                "energy": float(energy),
                "nuclear_repulsion": float(mf.energy_nuc()),
                "occupied": occupied,
                "cycles": int(mf.cycles),
            },
        )
        print(f"{name:13s} nao {tree.nao:3d}  E {energy:.12f}  {mf.cycles} cycles")
        fractions = []
        for exchange in EXCHANGE_FRACTIONS:
            mf = mean_field(tree, aux, exchange)
            energy = mf.kernel()
            assert mf.converged, (name, exchange)
            fractions.append(
                {
                    "exchange": exchange,
                    "energy": float(energy),
                    "cycles": int(mf.cycles),
                }
            )
            print(f"{name:13s} x {exchange}    E {energy:.12f}  {mf.cycles} cycles")
        common.write_json(f"rhf/{name}_exchange.json", {"fractions": fractions})
    for name in LONG_RANGE_MOLECULES:
        long_range(name)
    print(f"rhf.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
