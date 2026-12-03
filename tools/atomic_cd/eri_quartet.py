"""The orbital basis on PySCF's side of the acCD sets' checks and of the
references that read `data/basis/` through PySCF: a Mole over a basis
(`build_mol`), one element's shells out of a Basis Set Exchange document
(`basis_from_bse`), and a packed symmetric matrix (`PackedSymmetric`) for
`df_check`'s ERIs. What this module was beside them, the primitive pairs and
aCD's screen, went with the Python generator (#2141; the tag
`cpp-final:tools/atomic_cd` keeps it).

CONVENTION. Spherical AOs, every primitive normalized (PySCF's own).

BASIS INPUT. `Basis` is either a name PySCF's own loader resolves (a built-in
string, or a path to an NWChem-format file -- whatever ``gto.basis.load``/
``mol.basis`` already accept) or a pre-parsed shell list in PySCF's OWN
internal format, ``[[ell, [exponent, coeff, ...], ...], ...]`` -- exactly what
``gto.basis.load`` itself returns, and what ``basis_from_bse`` below produces
from a Basis Set Exchange document. ``build_mol`` passes either straight
through to `mol.basis` (a bare list works unwrapped for the single-atom case).
"""

from __future__ import annotations

import numpy as np
from pyscf import gto
from pyscf.data import elements

Atom = tuple[str, tuple[float, float, float]]
# a basis name/path PySCF's loader resolves, or a pre-parsed PySCF shell list
Basis = str | list


def build_mol(atoms: list[Atom], basis: Basis, unit: str = "Bohr") -> gto.Mole:
    """A PySCF Mole for `atoms` (symbol, (x,y,z) in `unit`), spherical AOs --
    what every basis here means. `spin` is set to the neutral-atom parity so
    odd-electron elements build without needing an explicit charge/spin from
    the caller -- occupation is irrelevant to the AO integrals read off it."""
    mol = gto.Mole()
    mol.atom = list(atoms)
    mol.unit = unit
    mol.basis = basis
    mol.cart = False
    mol.spin = sum(elements.charge(sym) for sym, _xyz in atoms) % 2
    mol.verbose = 0
    mol.build()
    return mol


class PackedSymmetric:
    """A symmetric (n, n) matrix held as its packed lower triangle -- element
    (r, c), r >= c, at r(r+1)/2 + c, PySCF's ``aosym="s8"`` order -- read
    through just what ``df_check`` needs: the diagonal, one full row
    (``m[p]``, the pivot gather) and blocks of lower-triangle rows. Half the
    memory of the dense matrix, and nothing here ever unpacks it whole."""

    def __init__(self, packed: np.ndarray, n: int) -> None:
        if packed.shape != (n * (n + 1) // 2,):
            raise ValueError(f"{packed.shape} is not a packed {n}x{n} triangle")
        self.packed = packed
        self.shape = (n, n)

    def diagonal(self) -> np.ndarray:
        r = np.arange(self.shape[0])
        return self.packed[r * (r + 1) // 2 + r]

    def __getitem__(self, p: int) -> np.ndarray:
        # (p, c<=p) is one contiguous segment; (q>p, p) one per later row
        start = p * (p + 1) // 2
        q = np.arange(p + 1, self.shape[0])
        return np.concatenate(
            [self.packed[start : start + p + 1], self.packed[q * (q + 1) // 2 + p]]
        )

    def lower_rows(self, r0: int, r1: int) -> np.ndarray:
        """Rows r0..r1-1, columns 0..r1-1, dense; entries above the diagonal
        are zero (their values are the transposed ones below it)."""
        block = np.zeros((r1 - r0, r1))
        for r in range(r0, r1):
            start = r * (r + 1) // 2
            block[r - r0, : r + 1] = self.packed[start : start + r + 1]
        return block


def basis_from_bse(document: dict, element: str) -> list:
    """One element's electron shells out of a Basis Set Exchange document --
    the same shape ``free-breakfast-accd`` writes, or
    ``basis_set_exchange.get_basis()`` returns -- converted to PySCF's own
    internal basis format (see module docstring's BASIS INPUT section),
    directly usable as `basis` above.

    A shell's ``angular_momentum`` has more than one entry only for a
    combined shell (Pople-style "SP"/"SPD"): one coefficient column per
    momentum, all sharing that shell's one exponent set -- split into one
    PySCF shell per momentum. A single-momentum shell's coefficient columns
    are instead multiple contracted functions of that SAME momentum sharing
    one exponent set (e.g. cc-pVDZ's general contraction); PySCF's own
    format already stacks those as extra columns of one shell, so they carry
    over as given.
    """
    z = str(gto.charge(element))
    try:
        electron_shells = document["elements"][z]["electron_shells"]
    except KeyError as exc:
        raise ValueError(
            f"{element!r} (Z={z}) not in this BSE document's elements: "
            f"{sorted(document.get('elements', {}))}"
        ) from exc

    shells: list = []
    for shell in electron_shells:
        exponents = [float(e) for e in shell["exponents"]]
        momenta = shell["angular_momentum"]
        columns = [[float(c) for c in col] for col in shell["coefficients"]]
        if len(momenta) > 1:
            for ell, col in zip(momenta, columns, strict=True):
                rows = [[e, c] for e, c in zip(exponents, col, strict=True)]
                shells.append([ell, *rows])
        else:
            rows = [[e, *(col[i] for col in columns)] for i, e in enumerate(exponents)]
            shells.append([momenta[0], *rows])
    return shells
