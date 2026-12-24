#!/usr/bin/env python3
"""The singlet excitations of the solvated DF-RKS (#6410): PySCF's
`mf.TDA()` and TDDFT with the linear-response solvent, IEF-PCM in water.

Writes `data/excitations/<name>.json`, per functional (`pbe`, `b3lyp`) and
regime, `vertical` (`equilibrium_solvation = False`: the response at PySCF's
optical dielectric constant, 1.78) and `equilibrium` (`True`: at the static
one), the lowest `STATES` energies (hartree) and oscillator strengths of
`tda` and `tddft`; and, under `vacuum`, the energies of the vacuum SCF.

A and B are read off PySCF's own response, `TDDFT.gen_vind` with the
solvent's in it, on the unit vectors, over the SCF's fitted integrals, and
diagonalized densely as the grid crate's `reference_ks_response.py` does.
`TDDFT` is `tdscf.rks`'s own class, whose product is A and B's for a pure
functional too.

Nothing run-dependent is written. From the worktree root:

    uv run --group tools python experimental/solvation/reference/excitations.py
"""

from __future__ import annotations

import sys
import time

import common
import ks
import numpy as np
from pyscf.solvent._attach_solvent import _for_tdscf
from pyscf.tdscf import rks as tdrks

NAMES = ["water", "formaldehyde"]
FUNCTIONALS = ["pbe", "b3lyp"]
REGIMES = {"vertical": False, "equilibrium": True}
OPTICAL = 1.78
# One past the six compared, which says whether the sixth is degenerate.
STATES = 7


def matrices(td) -> tuple[np.ndarray, np.ndarray]:
    """A and B of `td`, over the pairs `ia` (i outermost)."""
    mf = td._scf
    nocc = int((mf.mo_occ > 0).sum())
    n = nocc * (mf.mo_occ.size - nocc)
    units = np.hstack([np.eye(n), np.zeros((n, n))])
    product = td.gen_vind()[0](units)
    a, b = product[:, :n], -product[:, n:]
    skew = max(np.abs(a - a.T).max(), np.abs(b - b.T).max())
    assert skew < 1e-10, skew
    return (a + a.T) / 2, (b + b.T) / 2


def lowest(energies, sums, r) -> dict:
    """The lowest states of `energies`, `sums` their X + Y as columns."""
    dipoles = np.sqrt(2.0) * r @ sums[:, :STATES]
    strengths = 2.0 / 3.0 * energies[:STATES] * (dipoles**2).sum(axis=0)
    return {
        "energies": [float(e) for e in energies[:STATES]],
        "strengths": [float(f) for f in strengths],
    }


def excitations(td) -> dict:
    a, b = matrices(td)
    mf = td._scf
    occ = mf.mo_occ > 0
    occupied, virtual = mf.mo_coeff[:, occ], mf.mo_coeff[:, ~occ]
    r = np.einsum("xmn,mi,na->xia", mf.mol.intor("int1e_r"), occupied, virtual)
    r = r.reshape(3, -1)
    tda = lowest(*np.linalg.eigh(a), r)
    root = np.linalg.cholesky(a - b)
    squares, z = np.linalg.eigh(root.T @ (a + b) @ root)
    omega = np.sqrt(squares)
    return {"tda": tda, "tddft": lowest(omega, root @ z / np.sqrt(omega), r)}


def main() -> int:
    start = time.perf_counter()
    for name in NAMES:
        out = {}
        for functional in FUNCTIONALS:
            vacuum = excitations(tdrks.TDDFT(ks.solvated(name, functional, None)))
            row = {"vacuum": {k: v["energies"] for k, v in vacuum.items()}}
            mf = ks.solvated(name, functional, "IEF-PCM")
            for regime, equilibrium in REGIMES.items():
                td = _for_tdscf(tdrks.TDDFT(mf), equilibrium_solvation=equilibrium)
                epsilon = ks.WATER if equilibrium else OPTICAL
                assert td.with_solvent.eps == epsilon, td.with_solvent.eps
                row[regime] = excitations(td)
                lowest_ev = row[regime]["tddft"]["energies"][0] * 27.211386
                print(
                    f"{name:13s} {functional:6s} {regime:12s} {lowest_ev:.4f} eV  "
                    f"{time.perf_counter() - start:.0f} s",
                    flush=True,
                )
            out[functional] = row
        common.write_json(f"excitations/{name}.json", out)
    print(f"excitations.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
