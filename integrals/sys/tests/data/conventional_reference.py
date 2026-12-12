"""PySCF's spherical four-index ERI, `int2e_sph`, or its combination `G`,
as rows of the packed lower triangle, for `tests/device/conventional.rs`: the
references `conventional_eri_class` and `conventional_eri_pass` are held
to (docs/conventional_eri.md, "The packing", "The tensors", "The
layout").

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=16 uv run --group tools python \\
        integrals/sys/tests/data/conventional_reference.py \\
        tests/data/h2o.xyz cc-pvdz 0 24 h2o_cc-pvdz_eri.npy

The basis is a carried name (data/basis/) or a path to a BSE JSON
document. The fourth and fifth arguments are the batch's AO run [ao0, ao1): the rows
written are the packed rows of those AOs, [ao0 (ao0 + 1) / 2,
ao1 (ao1 + 1) / 2), each row r its r + 1 elements A[r, 0..=r], row after
row (the host's packed-rows layout), A[pidx(m, n), pidx(l, s)] = (mn|ls)
and pidx(m, n) = m (m + 1) / 2 + n for m >= n.

`--tensor g` writes G = A - 0.5 X in place of A,
X[(mn), (ls)] = 0.5 ((ml|ns) + (ms|nl)); `--stride k` keeps every k-th
element of those rows, the first among them, so a batch too large to
commit is held at a sample spread over every column.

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

import argparse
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
    """The carried orbital basis `spec` names, or the document at the
    path `spec`, name first, as resolve_basis reads it."""
    for path in sorted((ROOT / "data" / "basis").glob("*.json")):
        doc = json.loads(path.read_text())
        if fold(doc.get("name", "")) == fold(spec) or fold(path.stem) == fold(spec):
            return doc
    if Path(spec).is_file():
        return json.loads(Path(spec).read_text())
    raise SystemExit(f"{spec!r} is neither a carried basis nor a file")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("xyz", type=Path)
    parser.add_argument("basis")
    parser.add_argument("ao0", type=int)
    parser.add_argument("ao1", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tensor", choices=("a", "g"), default="a")
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    xyz, spec, ao0, ao1, out = args.xyz, args.basis, args.ao0, args.ao1, args.out
    if args.stride < 1:
        raise SystemExit(f"--stride {args.stride} is not positive")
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
    start, end = ao0 * (ao0 + 1) // 2, ao1 * (ao1 + 1) // 2
    rm, rn = m[start:end], n[start:end]
    a = eri[rm, rn][:, m, n]
    if args.tensor == "g":
        # (ml|ns) and (ms|nl) at row (mn), column (ls).
        x = 0.5 * (
            eri[rm[:, None], m[None, :], rn[:, None], n[None, :]]
            + eri[rm[:, None], n[None, :], rn[:, None], m[None, :]]
        )
        a = a - 0.5 * x
    rows = np.concatenate([a[r - start, : r + 1] for r in range(start, end)])
    rows = np.ascontiguousarray(rows[:: args.stride])
    np.save(out, rows)
    lmax = max(int(mol.bas_angular(b)) for b in range(mol.nbas))
    print(
        f"{out}: {args.tensor.upper()}'s rows [{start}, {end}) of {xyz.name} in"
        f" {doc.get('name', spec)}, {mol.nao} AOs, l <= {lmax}; {rows.size}"
        f" elements, every {args.stride}th, max = {np.abs(rows).max():.6f},"
        f" max |D - 1| = {np.abs(d - 1).max():.3e}"
    )


if __name__ == "__main__":
    main()
