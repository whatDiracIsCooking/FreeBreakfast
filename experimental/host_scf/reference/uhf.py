#!/usr/bin/env python3
"""The open-shell DF-UHF (#5677): PySCF's `scf.UHF(mol).density_fit`.

Writes `data/uhf/<name>.json` for each open-shell molecule of
`molecules.json` in cc-pVDZ fitted in cc-pVDZ-JKFIT (both the tree's
documents): the total energy (`energy`, hartree), `<S^2>` (`s_squared`) and
the iterations PySCF took (`cycles`), and the same three of the molecule in
the field of seeded point charges (`embedded`, with its `charges`), by
`qmmm.mm_charge` as `hook.py` runs it, whose charges are drawn the same way.

A UHF has more than one stationary point, so the golden is the internally
stable one: PySCF's stability analysis follows any downhill orbital rotation
until there is none. The hydroxyl radical's hole is degenerate about its
axis in vacuum (any orientation has the energy) and has a preferred one in
the charges' field, which is what the analysis finds there.

The embedded hydroxyl's hole turns against a weak restoring force, where
PySCF's DIIS stalls at an orbital gradient of 2e-9 to 6e-9 from any start, so
`conv_tol_grad` is 1e-8 here, not `rhf.py`'s 1e-10: the energy's error is
second order in it, and three starts that reach this minimum agree to 1e-12
hartree and 1e-10 in `<S^2>`.

Nothing run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        python experimental/host_scf/reference/uhf.py
"""

from __future__ import annotations

import sys
import time

import common
import hook
import numpy as np
from pyscf import qmmm, scf

SEED = 5677
CONV_TOL_GRAD = 1e-8


def converged(tree, aux, field=None):
    """The stable DF-UHF of `tree`, in the charges' `field` if given."""
    mf = scf.UHF(tree.mol).density_fit(auxbasis=aux.mol.basis)
    if field is not None:
        mf = qmmm.mm_charge(mf, *field, unit="Bohr")
    mf.conv_tol = hook.CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.max_cycle = hook.MAX_CYCLE
    mf.verbose = 0
    mf.kernel()
    for _ in range(5):
        orbitals, _, stable, _ = mf.stability(return_status=True)
        if stable:
            break
        mf.kernel(mf.make_rdm1(orbitals, mf.mo_occ))
    assert stable and mf.converged, tree.name
    return mf


def summary(mf) -> dict:
    return {
        "energy": float(mf.e_tot),
        "s_squared": float(mf.spin_square()[0]),
        "cycles": int(mf.cycles),
    }


def main() -> int:
    start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    for name in common.open_shell_names():
        tree, aux = common.mole(name), common.aux_mole(name)
        out = summary(converged(tree, aux))
        coords, charges = hook.seeded_charges(rng, tree.mol.atom_coords())
        out["embedded"] = summary(converged(tree, aux, (coords, charges)))
        out["embedded"]["charges"] = [
            {"position": [float(x) for x in p], "charge": float(q)}
            for p, q in zip(coords, charges, strict=True)
        ]
        common.write_json(f"uhf/{name}.json", out)
        for label, case in (("vacuum", out), ("embedded", out["embedded"])):
            print(
                f"{name:10s} {label:8s} E {case['energy']:.12f}  "
                f"<S2> {case['s_squared']:.8f}  {case['cycles']} cycles"
            )
    print(f"uhf.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
