"""PySCF's overlap half derivative for fb-integrals-host's
`tests/host/overlap_half_gradient.rs`.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    D=integrals/host/tests/data/s_overlap_half_gradient
    OMP_NUM_THREADS=8 uv run --frozen --group tools python $D/reference.py \\
        $D/h2co.xyz cc-pvdz h2co_cc-pvdz

writes, beside this script, `<stem>_a.npy`: a non-symmetric nao x nao matrix
a of uniform entries in [-1, 1) (NumPy's default_rng at SEED below), and
`<stem>_g.npy`: G[a][A, k] = SUM_{m on A} SUM_n a_mn <dm/dA_k | n>, the
overlap's derivative on the bra function's centre alone, a vector of
3 n_atom at 3 A + k, from libcint's `int1e_ipovlp` (<nabla m | n>, the
derivative by the electron's coordinate, so minus the derivative by the
centre): G[A, k] = -SUM_{m on A} SUM_n int1e_ipovlp[k, m, n] a_mn, PySCF's
`mf_grad.get_ovlp` contracted as its `_nac_csf` contracts it.

Before it writes, it checks that G[a] + G[a^T] is the whole derivative of
SUM_mn a_mn S_mn, a central difference of `int1e_ovlp` with each atom moved
(h = 1e-4 bohr, within 1e-8 of max |G|), so the bra is the row index and
the sign is the centre's.

The basis digits, the coordinates and the contraction normalization are the
overlap's (`../s_overlap/reference.py`, whose helpers this loads): a
free_breakfast function is PySCF's times its contraction's norm D_ii, so
the contraction is over D a D.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pyscf import gto

HERE = Path(__file__).resolve().parent
SEED = 3082
STEP = 1e-4
FD_TOLERANCE = 1e-8


def overlap_reference():
    """`../s_overlap/reference.py`, as a module."""
    spec = importlib.util.spec_from_file_location(
        "overlap_reference", HERE.parent / "s_overlap" / "reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def half(mol, a: np.ndarray) -> np.ndarray:
    """G[a], (n_atom, 3): the bra's centre derivative contracted with a."""
    s1 = -mol.intor("int1e_ipovlp", comp=3)
    g = np.zeros((mol.natm, 3))
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        g[atom] = np.einsum("xmn,mn->x", s1[:, p0:p1], a[p0:p1])
    return g


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    xyz, spec, stem = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    ref = overlap_reference()
    doc = ref.bse_document(spec)
    atoms = ref.read_xyz(xyz)
    basis = {s: ref.basis_from_bse(doc, s) for s in sorted({s for s, _ in atoms})}

    def build(at):
        return gto.M(atom=at, basis=basis, unit="Bohr", cart=False, verbose=0)

    mol = build(atoms)
    norms = [ref.contraction_norms(basis[symbol]) for symbol, _ in atoms]
    d = np.array([n for atom in norms for n in atom])
    if d.size != mol.nao:
        raise SystemExit(f"{d.size} contraction norms for {mol.nao} AOs")
    a = np.random.default_rng(SEED).uniform(-1.0, 1.0, (mol.nao, mol.nao))
    dad = d[:, None] * a * d[None, :]
    g = half(mol, dad)

    whole = g + half(mol, dad.T)
    worst = 0.0
    for atom in range(mol.natm):
        for k in range(3):
            moved = []
            for sign in (1.0, -1.0):
                at = [(s, list(p)) for s, p in atoms]
                at[atom][1][k] += sign * STEP
                moved.append(np.sum(dad * build(at).intor("int1e_ovlp")))
            fd = (moved[0] - moved[1]) / (2 * STEP)
            worst = max(worst, abs(fd - whole[atom, k]))
    scale = np.abs(whole).max()
    if worst > FD_TOLERANCE * scale:
        raise SystemExit(f"G[a] + G[a^T] off the difference by {worst:e}")

    np.save(HERE / f"{stem}_a.npy", a)
    np.save(HERE / f"{stem}_g.npy", g.ravel())
    print(
        f"{stem}: nao {mol.nao}, max |G| {np.abs(g).max():.6f},"
        f" sum over atoms {g.sum(axis=0)},"
        f" max |G + G^T - FD| / max {worst / scale:.2e},"
        f" max |D - 1| {np.abs(d - 1).max():.3e}"
    )


if __name__ == "__main__":
    main()
