#!/usr/bin/env python3
"""gly5's solvated DF-RHF at four point counts (#5910).

Writes `data/scale/gly5.json`: for C-PCM and IEF-PCM in water at 110, 194,
302 and 590 points a sphere, the kept points, the total energy and `G` of
PySCF's `scf.RHF(mol).density_fit().PCM()`, cc-pVDZ over cc-pVDZ-JKFIT as
the tree reads them, on `tests/data/gly5.xyz`. The model is PySCF's `PCM`
but for where its integrals are: `HeldPCM` keeps `int3c2e` over the surface,
2.7 GB at 302 and twice that at 590, where `PCM` regenerates it twice a
cycle on one thread, a quarter of an hour an SCF at 110 points.

The Rust runs 110 and 302; 590 is what says how far those are off.

Converged to 1e-10 hartree and 1e-7 in the gradient, for a bar of 1e-7
hartree. Nothing run-dependent is written. From the worktree root:

    uv run --group tools python experimental/solvation/reference/scale.py
"""

from __future__ import annotations

import sys
import time
from typing import ClassVar

import common
import harness
import numpy as np
from pyscf import df, gto, lib, scf
from pyscf.solvent.pcm import PCM

host = common.host
NAME = "gly5"
METHODS = common.METHODS[:2]
SOLVENT, EPSILON = common.SOLVENTS[0]
# PySCF takes a rule by its order.
ORDERS = {110: 17, 194: 23, 302: 29, 590: 41}


# The surface points integrated in one call.
BLOCK = 200


class HeldPCM(PCM):
    """`PCM` with `(P|ij)`, `i >= j`, computed at `build` and contracted by
    its two integral methods, which are otherwise PySCF's."""

    _keys: ClassVar[set[str]] = {"held"}

    def build(self, ng=None):
        super().build(ng)
        points = self.surface["grid_coords"]
        exponents = self.surface["charge_exp"] ** 2
        nao = self.mol.nao
        self.held = np.empty((len(points), nao * (nao + 1) // 2))
        for a, b in lib.prange(0, len(points), BLOCK):
            charges = gto.fakemol_for_charges(points[a:b], expnt=exponents[a:b])
            block = df.incore.aux_e2(self.mol, charges, "int3c2e", aosym="s2ij")
            self.held[a:b] = block.T

    def _get_v(self, dms):
        packed = lib.pack_tril(dms + dms.transpose(0, 2, 1))
        diagonal = np.arange(1, self.mol.nao + 1).cumsum() - 1
        packed[:, diagonal] *= 0.5
        return (self.held @ packed.T).T

    def _get_vmat(self, q):
        return lib.unpack_tril(-(q.reshape(-1, len(self.held)) @ self.held))


def large_sets(name: str) -> tuple:
    """`tests/data/<name>.xyz` over the tree's cc-pVDZ and cc-pVDZ-JKFIT."""
    bare = harness.large_mole(name)
    atoms = [
        (bare.atom_symbol(a), tuple(float(x) for x in bare.atom_coord(a)))
        for a in range(bare.natm)
    ]
    numbers = {bare.atom_symbol(a): int(bare.atom_charge(a)) for a in range(bare.natm)}

    def over(document):
        return host.tree_mole(
            name, atoms, lambda _, s: host.document_shells(document, numbers[s])
        )

    return over(host.BASIS_FILE).mol, over(host.AUX_FILE).mol


def main() -> int:
    mol, aux = large_sets(NAME)
    out = {}
    for key, method in METHODS:
        out[key] = {}
        dm = None
        for points, order in ORDERS.items():
            start = time.perf_counter()
            model = HeldPCM(mol)
            model.method, model.eps, model.lebedev_order = method, EPSILON, order
            mf = scf.RHF(mol).density_fit(auxbasis=aux.basis).PCM(model)
            mf.verbose = 0
            mf.conv_tol, mf.conv_tol_grad = 1e-10, 1e-7
            mf.kernel(dm)
            assert mf.converged, (method, points)
            # The next count starts from this one's density.
            dm = mf.make_rdm1()
            out[key][str(points)] = {
                "points": int(mf.with_solvent.surface["area"].size),
                "energy": float(mf.e_tot),
                "solvation": float(mf.scf_summary["e_solvent"]),
            }
            print(
                f"{key:6s} {points:3d}: {out[key][str(points)]}, {mf.cycles} cycles, "
                f"{time.perf_counter() - start:.0f} s",
                flush=True,
            )
    common.write_json(f"scale/{NAME}.json", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
