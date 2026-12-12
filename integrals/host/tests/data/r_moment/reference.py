"""PySCF's spherical AO moment integrals at orders 1 to 3 and the dipole's
nuclear derivative, for fb-integrals-host's `tests/host/r_moment.rs`.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    uv run --group tools python \
        integrals/host/tests/data/r_moment/reference.py \
        tests/data/h2o.xyz cc-pvdz h2o_cc-pvdz

writes, beside this script, for each order k of 1, 2 and 3,
`<stem>_order<k>.npy`: M^e = <m| (r - O)^e |n> about the origin O below
(libcint's `int1e_r`, `int1e_rr` and `int1e_rrr` under `set_common_orig`, the
unique component of each Cartesian power e picked out), for every power e of
total degree k in lexicographic order (x, y, z; xx, xy, xz, yy, yz, zz; xxx,
xxy, ...), each matrix's lower triangle packed row by row, shape
(n (n + 1) / 2, n_c) in Fortran order, so element (lower_index(m, n), c) at
m (m + 1) / 2 + n + n (n + 1) / 2 c for n <= m, the crate's
`moment_via_cartesian` layout. And `<stem>_dipole_gradient.npy`,
G[3 A + k, c] = SUM_mn M_mn d mu^c_mn / dR_{A,k} about the same origin,
shape (3, 3 n_atom) in Fortran order, so element (c, 3 A + k) at
c + 3 (3 A + k), the crate's layout, at the recipe M_mn = 1 / (m + n + 1),
from libcint's `int1e_irp` (<m| r_c nabla_k |n> at 3 c + k, the nabla on the
ket, minus the derivative by that function's centre), as
`cpp-final:tools/emit/dipole_derivative_reference.py` formed it. Before it
writes, G is checked against central differences of `int1e_r` with the atom
moved (h = 1e-4 bohr, within 1e-8 of max |G|) and against its sum rule,
SUM_A G[3 A + k, c] = delta_kc SUM_mn M_mn S_mn (moving every atom by t is
moving the origin by -t), within 1e-12 of max |G|.

The basis digits, the coordinates and the contraction normalization are the
overlap's (`../s_overlap/reference.py`, whose helpers this loads): a
free_breakfast function is PySCF's times its contraction's norm D_ii, so
M^e = D M^e_pyscf D, and G is PySCF's at D M D.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pyscf import gto

HERE = Path(__file__).resolve().parent
# The origin, bohr: off every axis and off every atom, so each binomial term
# of the moment enters. `tests/host/r_moment.rs`'s ORIGIN.
ORIGIN = (0.7, -0.4, 0.25)
INTORS = {1: "int1e_r", 2: "int1e_rr", 3: "int1e_rrr"}
STEP = 1e-4
FD_TOLERANCE = 1e-8
SUM_RULE_TOLERANCE = 1e-12


def overlap_reference():
    """`../s_overlap/reference.py`, as a module."""
    spec = importlib.util.spec_from_file_location(
        "overlap_reference", HERE.parent / "s_overlap" / "reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def components(order: int) -> list[tuple[int, int, int]]:
    """The powers of total degree `order`, lexicographic: r_moment's."""
    return [
        (x, y, order - x - y)
        for x in range(order, -1, -1)
        for y in range(order - x, -1, -1)
    ]


def moments(mol, order: int) -> np.ndarray:
    """(n_c, nao, nao): each power's matrix from libcint's tensor of the
    order, r_i r_j ... at the index 3^(k-1) i + 3^(k-2) j + ...; the
    tensor is symmetric, so the sorted axes pick each power's one copy."""
    tensor = mol.intor(INTORS[order], comp=3**order)
    picked = []
    for e in components(order):
        axes = [0] * e[0] + [1] * e[1] + [2] * e[2]
        picked.append(tensor[sum(a * 3 ** (order - 1 - p) for p, a in enumerate(axes))])
    return np.array(picked)


def gradient(mol, matrix: np.ndarray) -> np.ndarray:
    """G[3 A + k, c] from int1e_irp: <nabla_k m| r_c |n> is element (n, m)
    of component 3 c + k, and nabla is minus the derivative by m's centre."""
    irp = mol.intor("int1e_irp", comp=9).reshape(3, 3, mol.nao, mol.nao)
    g = np.zeros((mol.natm, 3, 3))
    for a, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        # By m's centre, then by n's; g[a, k, c].
        g[a] -= np.einsum("cknm,mn->kc", irp[:, :, :, p0:p1], matrix[p0:p1])
        g[a] -= np.einsum("ckmn,mn->kc", irp[:, :, :, p0:p1], matrix[:, p0:p1])
    return g.reshape(3 * mol.natm, 3)


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    xyz, spec, stem = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    ref = overlap_reference()
    doc = ref.bse_document(spec)
    atoms = ref.read_xyz(xyz)
    symbols = sorted({symbol for symbol, _ in atoms})
    basis = {s: ref.basis_from_bse(doc, s) for s in symbols}

    def molecule(coords):
        mol = gto.M(
            atom=[(s, tuple(r)) for (s, _), r in zip(atoms, coords, strict=True)],
            basis=basis,
            unit="Bohr",
            cart=False,
            verbose=0,
        )
        mol.set_common_orig(ORIGIN)
        return mol

    coords = np.array([r for _, r in atoms], dtype=float)
    mol = molecule(coords)
    d = np.array(
        [n for symbol, _ in atoms for n in ref.contraction_norms(basis[symbol])]
    )
    if d.size != mol.nao:
        raise SystemExit(f"{d.size} contraction norms for {mol.nao} AOs")
    index = np.arange(mol.nao)
    recipe = 1.0 / (index[:, None] + index[None, :] + 1.0)
    m = d[:, None] * recipe * d[None, :]
    g = gradient(mol, m)
    scale = np.abs(g).max()
    fd = np.zeros_like(g)
    for x in range(coords.size):
        moved = []
        for sign in (1.0, -1.0):
            shifted = coords.copy()
            shifted.reshape(-1)[x] += sign * STEP
            moved.append(molecule(shifted).intor("int1e_r", comp=3))
        fd[x] = np.einsum("cmn,mn->c", moved[0] - moved[1], m) / (2 * STEP)
    err = np.abs(fd - g).max()
    assert err < FD_TOLERANCE * scale, ("fd", err, scale)
    trace = np.einsum("mn,mn->", m, mol.intor("int1e_ovlp"))
    drift = np.abs(g.reshape(mol.natm, 3, 3).sum(axis=0) - trace * np.eye(3)).max()
    assert drift < SUM_RULE_TOLERANCE * scale, ("sum rule", drift)
    lower = np.tril_indices(mol.nao)
    for order in INTORS:
        mu = d[None, :, None] * moments(mol, order) * d[None, None, :]
        packed = np.array([c[lower] for c in mu])
        np.save(HERE / f"{stem}_order{order}.npy", np.asfortranarray(packed.T))
    np.save(HERE / f"{stem}_dipole_gradient.npy", np.asfortranarray(g.T))
    print(
        f"{stem}: nao {mol.nao}, max |G| {scale:.4f}, |G - FD| {err:.1e}, "
        f"sum rule {drift:.1e}, max |D - 1| {np.abs(d - 1).max():.1e}"
    )


if __name__ == "__main__":
    main()
