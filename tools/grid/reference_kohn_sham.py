#!/usr/bin/env python3
"""Write fb-grid's Kohn-Sham SCF goldens (experimental/grid/tests/data/kohn_sham*).

For water and formaldehyde, `lda,vwn` and `pbe,pbe`, over
`reference_ks.py`'s molecules, basis, functionals and grid (SSF, here at
`LEVEL`), its AO and pair cutoffs off as there: PySCF's density-fitted
closed-shell Kohn-Sham SCF, `dft.RKS(mol).density_fit`, J fitted in the
tree's cc-pVDZ-JKFIT (`data/aux_basis/`), converged to `CONV_TOL` and
`CONV_TOL_GRAD`. libxc's density threshold stays its default, 1e-15, whose
points carry no energy at the 1e-8 hartree these are held to
(e ~ rho^(4/3)). The density is written in the tree's AO order and
normalisation, the energies in hartree.

`reference_ks.py`'s own densities are over the exact J, so they are not
these: `exact_j_density_gap` is how far PBE's here is from that one,
the largest element difference.

On one thread a rerun writes the same bytes; on more, the SCF's sums are not
ordered and D moves by about 1e-10.

    OMP_NUM_THREADS=1 uv run --group tools \\
        python tools/grid/reference_kohn_sham.py
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pyscf
import reference
import reference_ks as ks
from pyscf import dft
from pyscf.data import elements

AUX_JSON = reference.BASIS_JSON.parents[1] / "aux_basis" / "cc-pVDZ-JKFIT.json"
PREFIX = "kohn_sham"
LEVEL = ks.SCF_LEVEL
CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-10


def aux_basis() -> dict:
    """cc-pVDZ-JKFIT as an explicit PySCF basis, for H, C and O."""
    document = json.loads(AUX_JSON.read_text())
    return {
        elements.ELEMENTS[z]: [
            [l_val, *([float(e), float(c)] for e, c in zip(ex, co, strict=True))]
            for l_val, ex, co in reference.basis_shells(document, z)
        ]
        for z in (1, 6, 8)
    }


def write_case(name: str, functional: str, code: str, shells: dict) -> dict:
    mol, layout = ks.pyscf_molecule(name, shells)
    scale = ks.ao_scale(layout)
    mf = dft.RKS(mol).density_fit(auxbasis=aux_basis())
    mf.xc = code
    mf._numint = ks.numint_tiny()
    mf.grids = ks.ssf_grids(mol, LEVEL)
    mf.small_rho_cutoff = 0
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.max_cycle = 200
    start = time.perf_counter()
    energy = float(mf.kernel())
    if not mf.converged:
        raise SystemExit(f"{name} {functional}: the SCF did not converge")
    dm = mf.make_rdm1() / np.outer(scale, scale)
    dm = (dm + dm.T) / 2
    file = f"{PREFIX}_{name}_{functional}_dm.npy"
    np.save(reference.OUT / file, dm)
    case = {
        "name": name,
        "functional": functional,
        "z": [int(q) for q in mol.atom_charges()],
        "coords_bohr": np.asarray(reference.MOLECULES[name]()[1]).tolist(),
        "nao": int(mol.nao),
        "naux": int(mf.with_df.auxmol.nao),
        "n_points": len(mf.grids.weights),
        "energy": energy,
        "exc": float(mf.scf_summary["exc"]),
        "cycles": int(mf.cycles),
        "dm_file": file,
    }
    if functional == "pbe":
        exact = np.load(reference.OUT / f"{ks.PREFIX}_{name}_dm.npy")
        case["exact_j_density_gap"] = float(f"{np.abs(dm - exact).max():.2e}")
    seconds = time.perf_counter() - start
    print(f"{name} {functional}: E {energy:.12f}, {mf.cycles} cycles, {seconds:.1f} s")
    return case


def main() -> int:
    shells = ks.tree_shells()
    reference.write_json(
        reference.OUT / f"{PREFIX}.json",
        {
            "pyscf_version": pyscf.__version__,
            "basis_file": "data/basis/cc-pVDZ.json",
            "aux_basis_file": "data/aux_basis/cc-pVDZ-JKFIT.json",
            "becke_scheme": "gen_grid.stratmann",
            "level": LEVEL,
            "conv_tol": CONV_TOL,
            "conv_tol_grad": CONV_TOL_GRAD,
            "functionals": ks.FUNCTIONALS,
            "cases": [
                write_case(name, functional, code, shells)
                for name in ks.MOLECULES
                for functional, code in ks.FUNCTIONALS.items()
            ],
        },
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
