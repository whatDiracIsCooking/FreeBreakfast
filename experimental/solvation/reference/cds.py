#!/usr/bin/env python3
"""SMD's non-electrostatic term (#5922): `pyscf.solvent.smd`'s
`get_cds_legacy`, and its compiled routine's area.

Writes, under `data/cds/`,

- `molecules.json`: per molecule and solvent the term (`cds`, hartree), the
  total accessible area (`area`, square angstrom, `mnsol_interface`'s
  `areacds`), PySCF's whole SMD DF-RHF energy (`energy`, `smd.py`'s runs)
  and what `smd_experiment.py`'s areas give instead (`lebedev`, hartree);
- `clusters.json`: sixteen seeded random clusters of the eleven elements the
  tensions name, atoms 1.0 A apart and up, which open every bond switch and
  bury some spheres: symbols, positions in bohr, and per solvent `cds` and
  `area`;
- `gly5.json`: the same two values of `tests/data/gly5.xyz`.

Nothing run-dependent is written. From the worktree root:

    uv run --group tools python experimental/solvation/reference/cds.py
"""

from __future__ import annotations

import ctypes
import sys
import time

import common
import numpy as np
from pyscf import gto
from pyscf.data import radii
from pyscf.solvent import pcm, smd_experiment
from pyscf.solvent.smd import SMD, get_cds_legacy, hartree2kcal, libsolvent, solvent_db
from smd import SOLVENTS, solvated

SEED = 5922
CLUSTERS = 16
ELEMENTS = ["H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"]
GLY5 = common.HERE.parents[2] / "tests" / "data" / "gly5.xyz"


def bare(atoms, unit: str = "bohr"):
    """A `Mole` for its geometry alone."""
    electrons = sum(gto.charge(symbol) for symbol, _ in atoms)
    return gto.M(atom=atoms, unit=unit, basis="sto-3g", spin=electrons % 2, verbose=0)


def area(mol) -> float:
    """`mnsol_interface`'s `areacds`, which PySCF drops. The solvent does
    not enter it."""
    integer, real = ctypes.c_int, ctypes.c_double
    out, total = real(), real()
    unused = [ctypes.byref(real(0.0)) for _ in range(6)]
    slopes = np.empty((mol.natm, 3))
    pointer = np.ctypeslib.ndpointer
    interface = libsolvent.mnsol_interface_
    interface.argtypes = [pointer(np.float64), pointer(np.int32)]
    interface.argtypes += [ctypes.POINTER(integer)] + 6 * [ctypes.POINTER(real)]
    interface.argtypes += [ctypes.POINTER(integer)] + 2 * [ctypes.POINTER(real)]
    interface.argtypes += [pointer(np.float64)]
    interface(
        np.ascontiguousarray(mol.atom_coords(), dtype=np.float64),
        np.ascontiguousarray(mol.atom_charges(), dtype=np.int32),
        ctypes.byref(integer(mol.natm)),
        *unused,
        ctypes.byref(integer(1)),
        ctypes.byref(out),
        ctypes.byref(total),
        slopes,
    )
    return total.value


def values(mol) -> dict:
    """The term and the area of `mol` in each solvent."""
    total = area(mol)
    return {
        s: {"cds": get_cds_legacy(SMD(mol, solvent=s))[0], "area": total}
        for s in SOLVENTS
    }


def lebedev(mol, solvent: str) -> float:
    """`smd_experiment.get_cds`, whose attribute lookup fails on `SMD`,
    from its own pieces."""
    n, _, alpha, beta, gamma, _, phi, psi = solvent_db[solvent]
    water = solvent == "water"
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    sigma = smd_experiment.atomic_surface_tension(
        symbols, mol.atom_coords(unit="A"), n, alpha, beta, water=water
    )
    if not water:
        sigma += smd_experiment.molecular_surface_tension(beta, gamma, phi, psi)
    s = pcm.gen_surface(mol, ng=590, rad=radii.VDW + 0.4 / radii.BOHR)
    areas = [s["area"][a:b].sum() for a, b in s["gslice_by_atom"]]
    return float(sigma @ areas) * radii.BOHR**2 / 1000 / hartree2kcal


def cluster(rng, size: int) -> list:
    """`size` atoms in a box of 7 cubic angstrom each, one of every element
    and the rest H, C, N and O, no two nearer than 1 angstrom; bohr."""
    side = (7.0 * size) ** (1 / 3) / radii.BOHR
    atoms = []
    while len(atoms) < size:
        r = rng.uniform(0, side, 3)
        if all(np.linalg.norm(r - q) > 1.0 / radii.BOHR for _, q in atoms):
            listed = len(atoms) < len(ELEMENTS)
            symbol = ELEMENTS[len(atoms)] if listed else rng.choice(ELEMENTS[:4])
            atoms.append((str(symbol), r.tolist()))
    return atoms


def gly5():
    rows = [line.split() for line in GLY5.read_text().splitlines()[2:] if line.strip()]
    atoms = [(row[0], [float(x) for x in row[1:4]]) for row in rows]
    return bare(atoms, "angstrom")


def main() -> int:
    start = time.perf_counter()
    molecules = {}
    for name in common.molecule_names():
        mol = common.mole(name).mol
        out = molecules[name] = values(mol)
        for solvent in SOLVENTS:
            _, mf = solvated(name, solvent)
            out[solvent]["energy"] = float(mf.e_tot)
            out[solvent]["lebedev"] = lebedev(mol, solvent)
            print(f"{name:13s} {solvent:8s}", out[solvent])
    common.write_json("cds/molecules.json", molecules)

    rng = np.random.default_rng(SEED)
    clusters = []
    for i in range(CLUSTERS):
        atoms = cluster(rng, 12 + i)
        clusters.append({"atoms": atoms} | values(bare(atoms)))
        print(f"cluster {i}: {len(atoms)} atoms", clusters[-1]["water"])
    common.write_json("cds/clusters.json", {"clusters": clusters})

    common.write_json("cds/gly5.json", values(gly5()))
    print(f"cds.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
