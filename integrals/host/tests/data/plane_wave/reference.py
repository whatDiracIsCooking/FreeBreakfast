"""PySCF's plane-wave integrals for fb-integrals-host's `tests/host/plane_wave.rs`.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    D=integrals/host/tests/data/plane_wave
    OMP_NUM_THREADS=8 uv run --frozen --group tools python $D/reference.py \\
        tests/data/h2o.xyz cc-pvdz h2o_cc-pvdz
    OMP_NUM_THREADS=8 uv run --frozen --group tools python $D/reference.py \\
        tests/data/co.xyz cc-pvtz co_cc-pvtz

writes, beside this script, `s_points.npy`: the scattering vectors S_POINTS
below, bohr^-1, (n_s, 3) in C order, shared by every stem; and
`<stem>.npy`: <m| cos(s.r) |n> and <m| sin(s.r) |n> for each s, each
matrix's lower triangle packed row by row, laid out [s][cos | sin][triangle],
a vector of 2 n_s n (n + 1) / 2, the crate's `plane_wave` layout.

They come from PySCF's `ft_aopair`, the integral of m n exp(-i G.r), so the
real part is the cos matrix and the imaginary part is minus the sin one.
Before it writes, it checks the s = 0 row of `ft_aopair` against
`int1e_ovlp` (within 1e-12) and the sin matrix at the smallest s against
s . <m| r |n> from `int1e_r` to the cube's bar the docstring of `check_small`
gives, so the sign and the layout are the crate's.

The basis digits, the coordinates and the contraction normalization are the
overlap's (`../s_overlap/reference.py`, whose helpers this loads): a
free_breakfast function is PySCF's times its contraction's norm D_ii, so
each matrix is D M D.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.gto.ft_ao import ft_aopair

HERE = Path(__file__).resolve().parent

# The scattering vectors, bohr^-1, each off every axis: |s| from 1e-3 (the
# small-s check) through about 8.8, where exp(-s^2 / 4p) leaves only the
# tight primitive pairs.
S_POINTS = np.array(
    [
        [0.6e-3, -0.48e-3, 0.64e-3],
        [0.3, -0.2, 0.1],
        [1.2, 0.5, -0.9],
        [-2.5, 3.0, 1.4],
        [6.0, -4.0, 5.0],
    ]
)


def overlap_reference():
    """`../s_overlap/reference.py`, as a module."""
    spec = importlib.util.spec_from_file_location(
        "overlap_reference", HERE.parent / "s_overlap" / "reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def packed(m: np.ndarray) -> np.ndarray:
    """The lower triangle of m, row by row."""
    rows, cols = np.tril_indices(m.shape[0])
    return m[rows, cols]


def check_small(mol, d: np.ndarray, s: np.ndarray, sin: np.ndarray) -> None:
    """sin(s.r) = s.r - (s.r)^3 / 6 + ..., so at |s| = 1e-3 the sin matrix
    is s . <m| r |n> within |s|^3 max <|r|^3> / 6, under 1e-8 for the
    fixtures' few-bohr functions; a wrong sign or a swapped part is off by
    the whole of it, about 1e-3."""
    r = np.einsum("k,kmn->mn", s, mol.intor("int1e_r"))
    worst = np.abs(sin - d[:, None] * r * d[None, :]).max()
    if worst > 1e-8:
        raise SystemExit(f"sin at |s| = {np.linalg.norm(s):.1e} off s.r by {worst:e}")


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    xyz, spec, stem = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    ref = overlap_reference()
    doc = ref.bse_document(spec)
    atoms = ref.read_xyz(xyz)
    basis = {s: ref.basis_from_bse(doc, s) for s in sorted({s for s, _ in atoms})}
    mol = gto.M(atom=atoms, basis=basis, unit="Bohr", cart=False, verbose=0)
    d = np.array(
        [n for symbol, _ in atoms for n in ref.contraction_norms(basis[symbol])]
    )
    if d.size != mol.nao:
        raise SystemExit(f"{d.size} contraction norms for {mol.nao} AOs")

    zero = ft_aopair(mol, np.zeros((1, 3)))[0]
    if np.abs(zero - mol.intor("int1e_ovlp")).max() > 1e-12:
        raise SystemExit("ft_aopair at G = 0 is not int1e_ovlp")

    # exp(-i G.r) at G = s: cos(s.r) - i sin(s.r).
    ft = ft_aopair(mol, S_POINTS)
    dd = d[:, None] * d[None, :]
    cos = ft.real * dd
    sin = -ft.imag * dd
    check_small(mol, d, S_POINTS[0], sin[0])
    out = np.concatenate(
        [np.concatenate([packed(c), packed(s)]) for c, s in zip(cos, sin, strict=True)]
    )

    np.save(HERE / "s_points.npy", S_POINTS)
    np.save(HERE / f"{stem}.npy", out)
    print(
        f"{stem}: nao {mol.nao}, {len(S_POINTS)} s,"
        f" max |cos| {np.abs(cos).max():.6f}, max |sin| {np.abs(sin).max():.6f},"
        f" max |D - 1| {np.abs(d - 1).max():.3e}"
    )


if __name__ == "__main__":
    main()
