"""The ground-state minimum of cyclobutanone at MP2/cc-pVTZ.

Two optimizations, from a planar ring and from one folded by 20 degrees about
the line through the two alpha carbons: a planar start stays planar by
symmetry, minimum or not. The lower of the two is written as
`cyclobutanone.xyz`, and both, with their energies, largest gradient
components and folds, as `geometry.json`. The gradient quoted is recomputed at
the coordinates as written.

MP2 freezes the five 1s cores, Gaussian's default: the MP2/cc-pVTZ geometry of
Janos et al., J. Chem. Phys. 160, 144305, Table I, is Gaussian's, and the
paper names no other choice.

    uv sync --group tools
    OMP_NUM_THREADS=20 python geometry.py
"""

import json
from pathlib import Path

import numpy as np
from pyscf import gto, mp, scf
from pyscf.data.nist import BOHR
from pyscf.geomopt import geometric_solver

HERE = Path(__file__).resolve().parent
BASIS = "cc-pvtz"
N_FROZEN = 5
START_FOLD = 20.0
# geomeTRIC's GAU_TIGHT set: the ring's well is too flat for the default,
# whose largest component is 4.5e-4 hartree/bohr.
TIGHT = {
    "convergence_energy": 1e-6,
    "convergence_grms": 1e-5,
    "convergence_gmax": 1.5e-5,
    "convergence_drms": 4e-5,
    "convergence_dmax": 6e-5,
}
SYMBOLS = ["O", "C", "C", "C", "C"] + ["H"] * 6


def start(fold: float) -> np.ndarray:
    """A ring folded by `fold` degrees, in angstrom, O C Ca Ca' Cb then H."""
    half, z_alpha, height = 1.105, -1.085, 1.085
    angle = np.radians(fold)
    beta = np.array([np.sin(angle), 0.0, -np.cos(angle)])
    normal = np.array([np.cos(angle), 0.0, np.sin(angle)])
    ring = [
        [0.0, 0.0, 1.2],
        [0.0, 0.0, 0.0],
        [0.0, half, z_alpha],
        [0.0, -half, z_alpha],
    ]
    top = np.array([0.0, 0.0, z_alpha]) + height * beta
    hydrogens = []
    for side in (1.0, -1.0):
        for face in (1.0, -1.0):
            hydrogens.append([0.89 * face, side * (half + 0.62), z_alpha - 0.05])
    hydrogens += [
        list(top + 0.62 * beta + 0.89 * face * normal) for face in (1.0, -1.0)
    ]
    return np.array([*ring, top, *hydrogens])


def oriented(xyz: np.ndarray) -> np.ndarray:
    """Carbonyl C at the origin, O on +z, the alpha carbons' line in yz."""
    xyz = xyz - xyz[1]
    z = xyz[0] / np.linalg.norm(xyz[0])
    y = xyz[2] - xyz[3]
    y -= z * (y @ z)
    y /= np.linalg.norm(y)
    return xyz @ np.array([np.cross(y, z), y, z]).T


def fold_of(xyz: np.ndarray) -> float:
    """The angle between the planes Ca-C-Ca' and Ca-Cb-Ca', from flat."""
    axis = xyz[3] - xyz[2]
    one = np.cross(axis, xyz[1] - xyz[2])
    other = np.cross(xyz[4] - xyz[2], axis)
    cosine = one @ other / (np.linalg.norm(one) * np.linalg.norm(other))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def method(xyz: np.ndarray) -> mp.mp2.MP2:
    mol = gto.M(atom=list(zip(SYMBOLS, xyz, strict=True)), basis=BASIS, verbose=0)
    mol.max_memory = 24000
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    return mp.MP2(mf, frozen=N_FROZEN)


def optimum(fold: float) -> dict:
    pt = method(start(fold))
    converged, mol = geometric_solver.kernel(pt, maxsteps=100, **TIGHT)
    assert converged, f"the optimization from a fold of {fold} did not converge"
    xyz = np.round(oriented(mol.atom_coords() * BOHR), 9)
    at = method(xyz)
    at._scf.kernel()
    at.kernel()
    gradient = at.nuc_grad_method().kernel()
    bond = lambda i, j: round(float(np.linalg.norm(xyz[i] - xyz[j])), 5)  # noqa: E731
    return {
        "start_fold_degrees": fold,
        "fold_degrees": round(fold_of(xyz), 3),
        "energy": float(at.e_tot),
        "largest_gradient_component": float(np.abs(gradient).max()),
        "bonds": {
            "C=O": bond(0, 1),
            "C-Ca": bond(1, 2),
            "C-Ca'": bond(1, 3),
            "Ca-Cb": bond(2, 4),
            "Ca'-Cb": bond(3, 4),
        },
        "xyz": xyz.tolist(),
    }


def main() -> None:
    points = [optimum(0.0), optimum(START_FOLD)]
    lowest = min(points, key=lambda p: p["energy"])
    lines = [
        str(len(SYMBOLS)),
        f"MP2(frozen core)/{BASIS} minimum, E = {lowest['energy']:.9f} hartree, "
        f"largest gradient component {lowest['largest_gradient_component']:.1e} "
        f"hartree/bohr, ring fold {lowest['fold_degrees']:.1f} degrees",
    ]
    lines += [
        f"{s:2s} {x:14.9f} {y:14.9f} {z:14.9f}"
        for s, (x, y, z) in zip(SYMBOLS, lowest["xyz"], strict=True)
    ]
    (HERE / "cyclobutanone.xyz").write_text("\n".join(lines) + "\n")
    for point in points:
        print({k: v for k, v in point.items() if k != "xyz"})
    (HERE / "geometry.json").write_text(json.dumps(points, indent=1) + "\n")


if __name__ == "__main__":
    main()
