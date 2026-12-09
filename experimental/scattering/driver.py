"""Write scattering.py's inputs from a PySCF state-averaged CASSCF.

    python driver.py --atoms "N 0 0 0.1; H 0.94 0 -0.27; ..." --basis aug-cc-pvdz \
        --ncas 8 --nelecas 10 --nroots 3 --out nh3/

writes nh3/input.json, mo_coeff.npy, dm1.npy and dm2.npy (the transition
density matrices <J|...|K> in the active space for every pair of reference
states, PySCF's trans_rdm12 order) and U.npy (the identity unless --rotation
names a .npy).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import fci, gto, mcscf, scf
from scattering import build_mol


def casscf(mol: gto.Mole, ncas: int, nelecas: int, nroots: int, weights=None):
    """A state-averaged CASSCF over nroots equally weighted roots."""
    mf = (scf.RHF(mol) if mol.spin == 0 else scf.ROHF(mol)).run()
    mc = mcscf.CASSCF(mf, ncas, nelecas)
    if nroots > 1:
        w = weights if weights is not None else [1.0 / nroots] * nroots
        mc = mc.state_average_(w)
    mc.kernel()
    return mc


def transition_rdms(mc) -> tuple[np.ndarray, np.ndarray]:
    """dm1[J, K] = <J|p+ q|K> and dm2[J, K] = <J|p+ r+ s q|K>, spin summed."""
    cis = mc.ci if isinstance(mc.ci, list | tuple) else [mc.ci]
    n, ne = mc.ncas, mc.nelecas
    nr = len(cis)
    dm1 = np.zeros((nr, nr, n, n))
    dm2 = np.zeros((nr, nr, n, n, n, n))
    for j in range(nr):
        for k in range(nr):
            dm1[j, k], dm2[j, k] = fci.direct_spin1.trans_rdm12(cis[j], cis[k], n, ne)
    return dm1, dm2


def write_inputs(
    out: Path,
    mol: gto.Mole,
    basis: str,
    mo_coeff: np.ndarray,
    ncore: int,
    nact: int,
    dm1: np.ndarray,
    dm2: np.ndarray,
    rotation: np.ndarray | None = None,
    labels: list[str] | None = None,
) -> Path:
    """Write the .npy files and input.json into out; returns the JSON's path."""
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "mo_coeff.npy", mo_coeff)
    np.save(out / "dm1.npy", dm1)
    np.save(out / "dm2.npy", dm2)
    u = np.eye(dm1.shape[0]) if rotation is None else rotation
    np.save(out / "U.npy", u)
    coords = mol.atom_coords(unit="angstrom")
    cfg = {
        "atoms": [[mol.atom_symbol(i), coords[i].tolist()] for i in range(mol.natm)],
        "unit": "angstrom",
        "basis": basis,
        "charge": mol.charge,
        "spin": mol.spin,
        "ncore": int(ncore),
        "nact": int(nact),
        "mo_coeff": "mo_coeff.npy",
        "dm1": "dm1.npy",
        "dm2": "dm2.npy",
        "rotation": "U.npy",
        "labels": labels or [f"state{i}" for i in range(u.shape[1])],
    }
    path = out / "input.json"
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--atoms", required=True, help="PySCF atom string, angstrom")
    ap.add_argument("--basis", required=True, help="PySCF name or BSE JSON path")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--spin", type=int, default=0, help="2S")
    ap.add_argument("--ncas", type=int, required=True)
    ap.add_argument("--nelecas", type=int, required=True)
    ap.add_argument("--nroots", type=int, default=1)
    ap.add_argument("--rotation", default=None, help=".npy of U (nroots, nstate)")
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args(argv)

    out = Path(args.out)
    atoms = [
        [p.split()[0], [float(x) for x in p.split()[1:4]]]
        for p in args.atoms.split(";")
        if p.strip()
    ]
    basis = args.basis
    if basis.endswith(".json"):  # input.json names it relative to itself
        basis = os.path.relpath(Path(basis).resolve(), out.resolve())
    cfg = {"atoms": atoms, "basis": basis, "charge": args.charge, "spin": args.spin}
    out.mkdir(parents=True, exist_ok=True)
    mol = build_mol(cfg, out)
    t0 = time.perf_counter()
    mc = casscf(mol, args.ncas, args.nelecas, args.nroots)
    dm1, dm2 = transition_rdms(mc)
    u = np.load(args.rotation) if args.rotation else None
    path = write_inputs(out, mol, basis, mc.mo_coeff, mc.ncore, mc.ncas, dm1, dm2, u)
    e = np.atleast_1d(getattr(mc, "e_states", mc.e_tot))
    print(
        f"wrote {path}: {mol.nao} AOs, {mc.ncore} core, {mc.ncas} active; "
        f"E = {np.array2string(e, precision=8)}; {time.perf_counter() - t0:.1f} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
