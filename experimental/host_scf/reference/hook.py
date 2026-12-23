#!/usr/bin/env python3
"""Electrostatic embedding (#5662): PySCF's `qmmm.mm_charge` over the DF-RHF.

Writes, under `data/hook/`, for each molecule of `molecules.json`,
`<name>.json`: `CHARGES` seeded point charges (`charges`, each a
`position` in bohr and a `charge` uniform in [-1, 1)), every one between
`NEAREST` and `FARTHEST` bohr from the molecule's nearest atom, and the
embedded DF-RHF's total energy (`energy`, hartree) of the molecule in
cc-pVDZ fitted in cc-pVDZ-JKFIT (both the tree's documents) in their
field, with `nuclear_embedding`, the nuclei's energy in the charges' field
(`sum Z_A q_i / |R_A - r_i|`, which `energy` includes) and the iterations
PySCF took (`cycles`), for the PR.

`mm_charge` adds the charges' potential on the electrons to the core
Hamiltonian and the nuclei's interaction with them to the nuclear
repulsion; it carries no charge-charge energy, and neither does the tree's
side. The charges are points (no `radii`), as `fb-integrals-host`'s
`potential_en` takes them, given in bohr (`unit="Bohr"`).

PySCF converges to `conv_tol` 1e-12 and `conv_tol_grad` 1e-10, as
`rhf.py` does, so the golden's error is far below the 1e-8 bar; its
default 50 cycles do not reach that in formaldehyde's field (55), so it is
given `MAX_CYCLE`.

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/host_scf/reference/hook.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from pyscf import qmmm, scf

CHARGES = 6
NEAREST = 4.0
FARTHEST = 8.0
SEED = 5662
CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-10
MAX_CYCLE = 200


def seeded_charges(rng, atoms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`CHARGES` positions whose nearest atom is `NEAREST` to `FARTHEST`
    bohr away, by rejection from the molecule's box widened by `FARTHEST`,
    and their charges."""
    low = atoms.min(axis=0) - FARTHEST
    high = atoms.max(axis=0) + FARTHEST
    positions = []
    while len(positions) < CHARGES:
        point = rng.uniform(low, high)
        nearest = np.linalg.norm(atoms - point, axis=1).min()
        if NEAREST <= nearest <= FARTHEST:
            positions.append(point)
    return np.array(positions), rng.uniform(-1.0, 1.0, CHARGES)


def main() -> int:
    start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    for name in common.molecule_names():
        tree = common.mole(name)
        aux = common.aux_mole(name)
        coords, charges = seeded_charges(rng, tree.mol.atom_coords())
        mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.mol.basis)
        mf = qmmm.mm_charge(mf, coords, charges, unit="Bohr")
        mf.conv_tol = CONV_TOL
        mf.conv_tol_grad = CONV_TOL_GRAD
        mf.max_cycle = MAX_CYCLE
        mf.verbose = 0
        energy = mf.kernel()
        assert mf.converged, name
        assert mf.with_df.auxmol.nao == aux.nao
        nuclear_embedding = mf.energy_nuc() - tree.mol.energy_nuc()
        common.write_json(
            f"hook/{name}.json",
            {
                "charges": [
                    {"position": [float(x) for x in p], "charge": float(q)}
                    for p, q in zip(coords, charges, strict=True)
                ],
                "energy": float(energy),
                "nuclear_embedding": float(nuclear_embedding),
                "cycles": int(mf.cycles),
            },
        )
        print(
            f"{name:13s} nao {tree.nao:3d}  E {energy:.12f}  "
            f"E_nuc,mm {nuclear_embedding:+.6f}  {mf.cycles} cycles"
        )
    print(f"hook.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
