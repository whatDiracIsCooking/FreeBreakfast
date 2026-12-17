"""The active space's character at a PSB3 run: natural occupations and pi weights.

Issue #4354. For a `free-breakfast` run directory (its `casscf_orbitals.npy` and
`casscf_rdm1.npy`) and the geometry it ran at, prints and returns:

- the natural occupations of the state-averaged active 1-RDM (equal weights over
  the roots), largest first;
- each active natural orbital's pi weight, and beside them the highest core
  orbital's and the lowest virtual's, for contrast: its Mulliken population on the six
  heavy atoms' p functions along each atom's local normal (the normal to the plane
  of its three bonded neighbours), over the orbital's whole population. A pi
  orbital of a twisted chain is near 1 on its atoms, a sigma orbital near 0.

The orbitals are turned into PySCF's AO order and normalization
(`tools/emit/casscf_reference.py`'s `tree_rows`, the contraction norms of
`steps/tests/data/molecule.py`) over the tree's own cc-pVDZ document, and S is
PySCF's over that basis.

    uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/systems/psb3_meci/pi.py RUN_DIR XYZ [NCAS]
"""

import json
import sys
from pathlib import Path

import numpy as np
from pyscf import gto

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools" / "emit"))
from casscf_reference import molecule_reference, tree_rows  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

BASIS = "cc-pVDZ.json"
HEAVY = ("C", "N")
BOND = 1.65  # Angstrom: a bonded neighbour


def read_xyz(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[0])
    atoms = []
    for line in lines[2 : 2 + n]:
        s, x, y, z = line.split()
        atoms.append((s, (float(x), float(y), float(z))))
    return atoms


def character(run, xyz, ncas=6, charge=1):
    """(occupations, pi weights) of the active natural orbitals of `run`, and
    the highest core orbital's and the lowest virtual's pi weights."""
    run = Path(run)
    atoms = read_xyz(xyz)
    symbols = {s for s, _ in atoms}
    shells = pyscf_basis(BASIS, symbols)
    mol = gto.M(
        atom=[(s, c) for s, c in atoms],
        basis={s: shells[s] for s in symbols},
        charge=charge,
        unit="Angstrom",
        cart=False,
        verbose=0,
    )
    order = tree_rows(mol, atoms, shells)
    norms = molecule_reference().contraction_norms
    d = np.array([v for s, _ in atoms for v in norms(shells[s])])
    tree = np.load(run / "casscf_orbitals.npy")
    c = np.empty_like(tree)
    c[order, :] = tree * d[:, None]
    ncore = json.loads((run / "casscf.json").read_text())["n_core"]
    rdm1 = np.load(run / "casscf_rdm1.npy").mean(axis=0)
    occ, u = np.linalg.eigh(rdm1)
    occ, u = occ[::-1], u[:, ::-1]
    nat = np.column_stack(
        [c[:, ncore : ncore + ncas] @ u, c[:, ncore - 1], c[:, ncore + ncas]]
    )
    s = mol.intor("int1e_ovlp")
    # Each heavy atom's local normal, and the rotation of its p functions
    # into (normal, two in-plane) components.
    xyz_b = mol.atom_coords(unit="Angstrom")
    rot = np.eye(mol.nao)
    along = np.zeros(mol.nao, dtype=bool)
    labels = mol.ao_labels(fmt=False)
    for a, (sym, _) in enumerate(atoms):
        if sym not in HEAVY:
            continue
        dist = np.linalg.norm(xyz_b - xyz_b[a], axis=1)
        nb = [b for b in range(len(atoms)) if b != a and dist[b] < BOND]
        assert len(nb) == 3, (a, sym, nb)
        v1, v2 = xyz_b[nb[1]] - xyz_b[nb[0]], xyz_b[nb[2]] - xyz_b[nb[0]]
        n = np.cross(v1, v2)
        n /= np.linalg.norm(n)
        t1 = np.cross(n, [1.0, 0.0, 0.0])
        if np.linalg.norm(t1) < 0.5:
            t1 = np.cross(n, [0.0, 1.0, 0.0])
        t1 /= np.linalg.norm(t1)
        frame = np.array([n, t1, np.cross(n, t1)])
        p = [i for i, lab in enumerate(labels) if lab[0] == a and lab[2][-1] == "p"]
        for k in range(0, len(p), 3):
            idx = p[k : k + 3]
            assert [labels[i][3] for i in idx] == ["x", "y", "z"], labels[idx[0]]
            rot[np.ix_(idx, idx)] = frame
            along[idx[0]] = True
    cr = rot @ nat
    sr = rot @ s @ rot.T
    pop = cr * (sr @ cr)
    weights = pop[along].sum(axis=0) / pop.sum(axis=0)
    return occ, weights[:ncas], weights[ncas:]


def main():
    run, xyz = sys.argv[1], sys.argv[2]
    ncas = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    occ, w, contrast = character(run, xyz, ncas)
    print("natural occupations:", " ".join(f"{v:.4f}" for v in occ))
    print("pi weights:         ", " ".join(f"{v:.3f}" for v in w))
    print("highest core, lowest virtual:", " ".join(f"{v:.3f}" for v in contrast))


if __name__ == "__main__":
    main()
