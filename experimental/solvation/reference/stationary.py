#!/usr/bin/env python3
"""The harmonic wavenumbers of PySCF's solvated DF-RHF Hessian at the relaxed
geometries of `data/stationary/geometries.json` (#6404), which
`tests/stationary.rs`' `relaxed_geometries` writes: vacuum, and C-PCM and
IEF-PCM in water.

Writes `data/stationary/frequencies.json`: per molecule and case, ascending,
cm^-1, of `pyscf.hessian.thermo.harmonic_analysis` with the most abundant
isotopes' masses, translations and rotations projected out, an imaginary one
negative. Nothing run-dependent is written. From the worktree root:

    uv run --group tools python experimental/solvation/reference/stationary.py
"""

from __future__ import annotations

import json
import sys
import time

import common
import numpy as np
from pyscf.data.elements import COMMON_ISOTOPE_MASSES
from pyscf.hessian.thermo import harmonic_analysis
from total_hessian import nuclear_hessian

import scf

CASES = {"vacuum": None, "cpcm": "C-PCM", "iefpcm": "IEF-PCM"}


def main() -> int:
    start = time.perf_counter()
    path = common.DATA / "stationary" / "geometries.json"
    geometries = json.loads(path.read_text())
    epsilon = dict(common.SOLVENTS)["water"]
    out = {}
    for name in common.molecule_names():
        out[name] = {}
        for case, method in CASES.items():
            _, mf = scf.solvated(name, method, epsilon)
            there = mf.mol.copy().set_geom_(np.array(geometries[name][case]), "Bohr")
            mf = mf.reset(there)
            mf.kernel()
            assert mf.converged, (name, case)
            h = nuclear_hessian(mf)
            n = there.natm
            # `atom_mass_list(isotope_avg=False)` is the mass numbers.
            masses = np.array([COMMON_ISOTOPE_MASSES[z] for z in there.atom_charges()])
            modes = harmonic_analysis(
                there,
                h.reshape(n, 3, n, 3).transpose(0, 2, 1, 3),
                imaginary_freq=False,
                mass=masses,
            )
            out[name][case] = [float(x) for x in modes["freq_wavenumber"]]
            print(f"{name:13s} {case:7s}", np.round(out[name][case], 3), flush=True)
    common.write_json("stationary/frequencies.json", out)
    print(f"stationary.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
