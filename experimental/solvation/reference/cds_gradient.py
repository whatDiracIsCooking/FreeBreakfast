#!/usr/bin/env python3
"""The nuclear gradient of SMD's non-electrostatic term (#5923): the second
return of `pyscf.solvent.smd.get_cds_legacy`.

Writes, under `data/cds_gradient/`, `natoms x 3` rows in hartree/bohr:
`molecules.json`, per molecule and solvent the term's own (`cds`) and
everything SMD adds (`total`, `SMD.grad` at the density
`scf/<name>_iefpcm_<solvent>_d.npy`); `clusters.json` and `gly5.json`, the
term's own of `cds.py`'s clusters and of gly5, per solvent. Nothing
run-dependent is written. From the worktree root, after `scf.py` and
`cds.py`:

    uv run --group tools python experimental/solvation/reference/cds_gradient.py
"""

from __future__ import annotations

import json
import sys
import time

import common
import numpy as np
from cds import bare, gly5
from pyscf.solvent.smd import SMD, get_cds_legacy
from smd import SOLVENTS


def slopes(mol) -> dict:
    """The term's gradient in each solvent."""
    return {s: get_cds_legacy(SMD(mol, solvent=s))[1].tolist() for s in SOLVENTS}


def main() -> int:
    start = time.perf_counter()
    molecules = {}
    for name in common.molecule_names():
        tree = common.mole(name)
        own = slopes(tree.mol)
        out = molecules[name] = {}
        for solvent in SOLVENTS:
            d = np.load(common.DATA / f"scf/{name}_iefpcm_{solvent}_d.npy")
            model = SMD(tree.mol, solvent=solvent)
            model.verbose = 0
            total = model.grad(tree.density_to_pyscf(d))
            out[solvent] = {"cds": own[solvent], "total": total.tolist()}
            norm = np.linalg.norm(own[solvent])
            print(f"{name:13s} {solvent:8s} |g| {norm:.8f}")
    common.write_json("cds_gradient/molecules.json", molecules)

    clusters = json.loads((common.DATA / "cds/clusters.json").read_text())["clusters"]
    rows = [slopes(bare(cluster["atoms"])) for cluster in clusters]
    common.write_json("cds_gradient/clusters.json", {"clusters": rows})
    common.write_json("cds_gradient/gly5.json", slopes(gly5()))
    print(f"cds_gradient.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
