"""PySCF's spherical four-index ERI, `int2e_sph`, as rows of the packed
lower triangle, for `tests/conventional.rs`: the reference
`conventional_eri_class` is held to (docs/conventional_eri.md, "The
packing", "The layout").

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=16 uv run --group tools python \\
        integrals/sys/tests/data/conventional_reference.py \\
        tests/data/h2o.xyz cc-pvdz 0 24 h2o_cc-pvdz_eri.npy

The fourth and fifth arguments are the batch's AO run [ao0, ao1): the rows
written are the packed rows of those AOs, [ao0 (ao0 + 1) / 2,
ao1 (ao1 + 1) / 2), each row r its r + 1 elements A[r, 0..=r], row after
row (the host's packed-rows layout), A[pidx(m, n), pidx(l, s)] = (mn|ls)
and pidx(m, n) = m (m + 1) / 2 + n for m >= n.

As integrals/host/tests/data/df_metric/reference.py does, three things are
pinned to what free_breakfast itself reads, so the comparison measures the
integrals and nothing else:

- The basis is the same BSE JSON document the binary compiles in
  (data/basis/), found by the same folded name, and converted by
  tools/atomic_cd/eri_quartet.py's basis_from_bse.
- The coordinates are converted to bohr here, with the tree's CODATA 2018
  Bohr radius, and handed to PySCF in bohr.
- The contraction normalization is free_breakfast's, which never
  renormalizes a contraction: each of the four indices is scaled by its
  published contraction's norm (df_metric/reference.py's
  contraction_norms).

The rows are written as a float64 .npy, in PySCF's spherical AO order (the
order free_breakfast's spherical layout follows).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pyscf import gto

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "integrals/host/tests/data/df_metric"))

import json  # noqa: E402

from reference import contraction_norms, read_xyz  # noqa: E402

from tools.atomic_cd.eri_quartet import basis_from_bse  # noqa: E402


def fold(name: str) -> str:
    """resolve_basis's folding: lowercased, `-`, `_` and spaces dropped."""
    return "".join(c for c in name.lower() if c not in "-_ ")


def bse_document(spec: str) -> dict:
    """The carried orbital basis `spec` names."""
    for path in sorted((ROOT / "data" / "basis").glob("*.json")):
        doc = json.loads(path.read_text())
        if fold(doc.get("name", "")) == fold(spec) or fold(path.stem) == fold(spec):
            return doc
    raise SystemExit(f"{spec!r} is not a carried basis")


def main() -> None:
    if len(sys.argv) != 6:
        raise SystemExit(__doc__)
    xyz, spec = Path(sys.argv[1]), sys.argv[2]
    ao0, ao1, out = int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
    doc = bse_document(spec)
    atoms = read_xyz(xyz)
    symbols = sorted({symbol for symbol, _ in atoms})
    basis = {s: basis_from_bse(doc, s) for s in symbols}
    mol = gto.M(atom=atoms, basis=basis, unit="Bohr", cart=False, verbose=0)
    d = np.array([n for symbol, _ in atoms for n in contraction_norms(basis[symbol])])
    if d.size != mol.nao:
        raise SystemExit(f"{d.size} contraction norms for {mol.nao} functions")
    if not 0 <= ao0 < ao1 <= mol.nao:
        raise SystemExit(f"[{ao0}, {ao1}) is not a run of the {mol.nao} AOs")
    eri = mol.intor("int2e_sph")
    eri = np.einsum("i,j,k,l,ijkl->ijkl", d, d, d, d, eri, optimize=True)
    m, n = np.tril_indices(mol.nao)
    # Row-major tril_indices are in pidx order: pidx(m, n) = m (m + 1) / 2 + n.
    a = eri[m, n][:, m, n]
    start, end = ao0 * (ao0 + 1) // 2, ao1 * (ao1 + 1) // 2
    rows = np.concatenate([a[r, : r + 1] for r in range(start, end)])
    np.save(out, rows)
    lmax = max(int(mol.bas_angular(b)) for b in range(mol.nbas))
    print(
        f"{out}: rows [{start}, {end}) of {xyz.name} in {doc.get('name', spec)},"
        f" {mol.nao} AOs, l <= {lmax}; {rows.size} elements,"
        f" max |A| = {np.abs(rows).max():.6f}, max |D - 1| = {np.abs(d - 1).max():.3e}"
    )


if __name__ == "__main__":
    main()
