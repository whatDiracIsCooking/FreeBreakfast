#!/usr/bin/env python3
"""SMD's radii, solvent table and electrostatics (#5921): `pyscf.solvent.smd`.

Writes

- `data/smd_solvents.json`: `solvent_db`'s row of each of `common.SOLVENTS`;
- `data/smd/radii.json`: `smd_radii` of each solvent by atomic number, bohr,
  through xenon, null where PySCF has no radius and takes 1.999999 A;
- `data/smd/<name>_<solvent>_surface.npy`, one row per kept point of the
  surface `SMD.build` makes: its area and ζ (`charge_exp`);
- `data/smd/<name>.json`, by solvent: the points each atom keeps
  (`points`), the solvated DF-RHF's energy less the non-electrostatic
  constant (`energy`), `G` (`solvation`) and the dipole (atomic units, about
  the origin).

Converged as `scf.py`. Nothing run-dependent is written. From the worktree
root:

    uv run --group tools python experimental/solvation/reference/smd.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from pyscf import scf
from pyscf.data import radii
from pyscf.solvent.smd import SMD, smd_radii, solvent_db

CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-10
XENON = 54

SOLVENTS = [name for name, _ in common.SOLVENTS]


def solvated(name: str, solvent: str):
    """The converged DF-RHF of `name` in SMD's `solvent`."""
    tree, aux = common.mole(name), common.aux_mole(name)
    mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.mol.basis)
    mf = mf.SMD(SMD(tree.mol, solvent=solvent))
    mf.verbose = 0
    mf.max_cycle = 200
    mf.conv_tol, mf.conv_tol_grad = CONV_TOL, CONV_TOL_GRAD
    mf.kernel()
    assert mf.converged, (name, solvent)
    return tree, mf


def write_tables() -> None:
    keys = ("n", "n25", "alpha", "beta", "gamma", "epsilon", "phi", "psi")
    rows = [
        {"name": s} | dict(zip(keys, map(float, solvent_db[s]), strict=True))
        for s in SOLVENTS
    ]
    for row in rows:
        del row["n25"]  # nothing in PySCF reads it
    common.write_json("smd_solvents.json", {"solvents": rows})

    known = radii.VDW != radii.VDW[0]  # the ghost atom's is the placeholder
    table = {}
    for row in rows:
        plain, own = radii.VDW, smd_radii(row["alpha"])
        table[row["name"]] = [
            float(own[z]) if known[z] or own[z] != plain[z] else None
            for z in range(1, XENON + 1)
        ]
    common.write_json("smd/radii.json", table)


def main() -> int:
    start = time.perf_counter()
    write_tables()
    for name in common.molecule_names():
        out = {}
        for solvent in SOLVENTS:
            _, mf = solvated(name, solvent)
            s = mf.with_solvent.surface
            common.save(
                f"smd/{name}_{solvent}_surface",
                np.column_stack([s["area"], s["charge_exp"]]),
            )
            out[solvent] = {
                "points": [int(b - a) for a, b in s["gslice_by_atom"]],
                "energy": float(mf.e_tot - mf.scf_summary["e_cds"]),
                "solvation": float(mf.scf_summary["e_solvent"]),
                "dipole": [float(x) for x in mf.dip_moment(unit="AU", verbose=0)],
            }
            print(
                f"{name:13s} {solvent:8s} E {out[solvent]['energy']:.10f}"
                f"  {mf.cycles} cycles, {s['area'].size} points"
            )
        common.write_json(f"smd/{name}.json", out)
    print(f"smd.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
