"""What every reference generator of `experimental/host_scf` shares.

A generator (`reference/<module>.py`) imports this module, builds PySCF's
molecule from the committed `data/molecules.json` with `mole` (and its
fitting set with `aux_mole`), computes its quantity in PySCF, carries every
AO axis to the tree's order and normalization with `TreeMole.to_tree`, and
writes it with `save`, column major, under `data/<module>/`. The Rust tests
read the same files (`fb_host_scf::molecules`); neither side needs the other
to run.

The conventions, each settled by `harness.py`'s S, T, V and (P|Q) against
`fb-integrals-host` (`tests/harness.rs`):

- **The bases are the tree's**: `data/basis/cc-pVDZ.json` and
  `data/aux_basis/cc-pVDZ-JKFIT.json`, the BSE documents the binary compiles
  in, never PySCF's builtins of the same names, whose contractions differ.
  A shell is one coefficient column of the document, as `fb_io::basis`
  reads it.
- **The AO order**: the tree's is atom by atom, the shells in the document's
  order, each shell's `2l + 1` real solid harmonics `m = -l..l` (p as x, y,
  z), which is PySCF's order within a shell. PySCF sorts an atom's shells
  by l (`gto.format_basis`), so the two differ where the document does not;
  the map is found shell by shell, never assumed.
- **The normalization**: the tree never renormalizes a contraction, PySCF
  scales each to norm 1, so a tree function is `d` times PySCF's, `d` the
  published contraction's norm over normalized primitives (1 for a
  one-primitive shell, so every JKFIT function). An AO axis of a PySCF
  array is scaled by `d` on its way to the tree.
- **Units**: bohr, hartree.
"""

from __future__ import annotations

import json
import os
import pathlib
from dataclasses import dataclass

# Before numpy loads its BLAS: the milestone's runs are 2 threads, one at a
# time; a caller's own setting wins.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "2")

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
ROOT = HERE.parents[2]

# The one orbital set and the one fitting set the milestone runs in.
BASIS_NAME = "cc-pVDZ"
BASIS_FILE = ROOT / "data" / "basis" / "cc-pVDZ.json"
AUX_NAME = "cc-pVDZ-JKFIT"
AUX_FILE = ROOT / "data" / "aux_basis" / "cc-pVDZ-JKFIT.json"

# The tree's Bohr radius (fb_core::constants, CODATA 2018), for the
# geometries harness.py writes from angstrom.
ANGSTROM_PER_BOHR = 0.529177210903


def load_json(name: str) -> dict:
    """`data/<name>`, parsed."""
    return json.loads((DATA / name).read_text())


def write_json(name: str, value: dict) -> None:
    """`value` to `data/<name>`, sorted, indented, newline-terminated, so a
    rerun writes the same bytes."""
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, sort_keys=True)
    path.write_text(text + "\n")


def save(name: str, array) -> pathlib.Path:
    """`array` as float64 in Fortran (column-major) order to
    `data/<name>.npy`, the layout `fb_io::npy::read_npy` hands back as is.
    Returns the path."""
    path = DATA / f"{name}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asfortranarray(np.asarray(array, dtype=np.float64)))
    return path


def document_shells(
    document: pathlib.Path, z: int
) -> list[tuple[int, list[float], list[float]]]:
    """Element `z`'s shells as the tree reads the BSE `document`: one
    `(l, exponents, coefficients)` per coefficient column, in order, a
    zero coefficient's primitive dropped."""
    doc = json.loads(document.read_text())
    out = []
    for shell in doc["elements"][str(z)]["electron_shells"]:
        exponents = [float(e) for e in shell["exponents"]]
        momenta = shell["angular_momentum"]
        columns = [[float(c) for c in col] for col in shell["coefficients"]]
        if len(momenta) == 1:
            momenta = momenta * len(columns)
        for ell, column in zip(momenta, columns, strict=True):
            kept = [(e, c) for e, c in zip(exponents, column, strict=True) if c != 0.0]
            out.append((ell, [e for e, _ in kept], [c for _, c in kept]))
    return out


@dataclass
class TreeMole:
    """PySCF's molecule over one of the tree's bases, and the map to the
    tree.

    `order[i]` is the PySCF AO of tree AO `i`; `norms[i]` is tree AO `i`'s
    contraction norm `d` (the tree's function is `d` times PySCF's).
    """

    name: str
    mol: object
    order: np.ndarray
    norms: np.ndarray

    @property
    def nao(self) -> int:
        return int(self.order.size)

    def to_tree(self, array, axes=None) -> np.ndarray:
        """`array` with each AO axis in `axes` (default: the last two)
        carried from PySCF's order and normalization to the tree's."""
        out = np.asarray(array)
        if axes is None:
            axes = (out.ndim - 2, out.ndim - 1)
        for axis in axes:
            out = np.take(out, self.order, axis=axis)
            shape = [1] * out.ndim
            shape[axis] = self.nao
            out = out * self.norms.reshape(shape)
        return out

    def from_tree(self, array, axes=None) -> np.ndarray:
        """`to_tree`'s inverse: a tree matrix element (an integral, a Fock
        matrix) carried to PySCF's order and normalization, each AO axis
        divided by `d`. Not for a density, whose coefficients multiply the
        functions and so carry the other way: `density_to_pyscf`."""
        out = np.asarray(array)
        if axes is None:
            axes = (out.ndim - 2, out.ndim - 1)
        inverse = np.argsort(self.order)
        for axis in axes:
            shape = [1] * out.ndim
            shape[axis] = self.nao
            out = out / self.norms.reshape(shape)
            out = np.take(out, inverse, axis=axis)
        return out

    def density_to_pyscf(self, density) -> np.ndarray:
        """The tree's density (the last two axes AO) as PySCF's: the same
        one-particle density over PySCF's functions, `D_p[order i, order j]
        = d_i d_j D_t[i, j]`. A density's coefficients multiply the
        functions, so it goes to PySCF times `d d`, where `from_tree`
        divides a matrix element by it."""
        density = np.asarray(density)
        out = np.empty_like(density)
        index = (..., *np.ix_(self.order, self.order))
        out[index] = density * np.outer(self.norms, self.norms)
        return out

    def density_to_tree(self, density) -> np.ndarray:
        """`density_to_pyscf`'s inverse: PySCF's density (a converged
        `make_rdm1`) over the tree's functions, `D_t[i, j] = D_p[order i,
        order j] / (d_i d_j)`."""
        density = np.asarray(density)
        picked = density[(..., *np.ix_(self.order, self.order))]
        return picked / np.outer(self.norms, self.norms)


def contraction_norm(
    ell: int, exponents: list[float], coefficients: list[float]
) -> float:
    """The norm of a contraction under its published coefficients over
    normalized primitives."""
    from pyscf import gto

    exps = np.array(exponents)
    c = np.array(coefficients) * np.array([gto.gto_norm(ell, a) for a in exps])
    pair = np.array(
        [[gto.gaussian_int(2 * ell + 2, a + b) for b in exps] for a in exps]
    )
    return float(np.sqrt(c @ pair @ c))


def molecule(name: str) -> dict:
    """The entry `name` of `data/molecules.json`: its atoms (symbol,
    position in bohr), charge and multiplicity."""
    molecules = load_json("molecules.json")["molecules"]
    if name not in molecules:
        raise KeyError(f"{name!r} is not in molecules.json: {sorted(molecules)}")
    return molecules[name]


def molecule_names() -> list[str]:
    """Every closed-shell molecule of `data/molecules.json`, in its order."""
    return list(load_json("molecules.json")["order"])


def open_shell_names() -> list[str]:
    """Every open-shell molecule of `data/molecules.json`, in its order."""
    return list(load_json("molecules.json")["open_shell"])


def tree_mole(
    name: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    shells_of,
    charge: int = 0,
    spin: int = 0,
    **kwargs,
) -> TreeMole:
    """PySCF's molecule over `atoms` (symbol, bohr), each atom's shells
    `shells_of(atom_index, symbol)` as `(l, exponents, coefficients)` in the
    tree's order, spherical, and the map to the tree. A symbol may carry a
    PySCF suffix (`H1`, `X-H`) to give an atom a basis of its own; `kwargs`
    go to `gto.M`. `mole` and `aux_mole` are this over the document's
    shells; a module's own set (seeded all-s shells at off-atom centres, on
    ghost atoms) is this over its own."""
    from pyscf import gto

    basis = {}
    tree = []  # per tree shell: (atom, l, rank among the atom's of that l, exponents)
    norms = []
    for atom, (symbol, _) in enumerate(atoms):
        shells = shells_of(atom, symbol)
        entry = [
            [ell, *([e, c] for e, c in zip(exps, cs, strict=True))]
            for ell, exps, cs in shells
        ]
        if basis.setdefault(symbol, entry) != entry:
            raise ValueError(f"two atoms {symbol!r} with different shells")
        seen: dict[int, int] = {}
        for ell, exps, cs in shells:
            tree.append((atom, ell, seen.get(ell, 0), exps))
            seen[ell] = seen.get(ell, 0) + 1
            norms += [contraction_norm(ell, exps, cs)] * (2 * ell + 1)
    mol = gto.M(
        atom=list(atoms),
        unit="Bohr",
        basis=basis,
        cart=False,
        charge=charge,
        spin=spin,
        verbose=0,
        **kwargs,
    )
    # PySCF's shell of each (atom, l, rank), and where its AOs start.
    where = {}
    counts: dict[tuple[int, int], int] = {}
    for b in range(mol.nbas):
        assert mol.bas_nctr(b) == 1, "one coefficient column per shell"
        key = (mol.bas_atom(b), mol.bas_angular(b))
        rank = counts.get(key, 0)
        counts[key] = rank + 1
        where[(*key, rank)] = b
    order = []
    for atom, ell, rank, exps in tree:
        b = where[(atom, ell, rank)]
        assert np.array_equal(mol.bas_exp(b), exps), (name, atom, ell, rank)
        start = int(mol.ao_loc[b])
        order += range(start, start + 2 * ell + 1)
    order = np.array(order)
    assert order.size == mol.nao and sorted(order) == list(range(mol.nao))
    return TreeMole(name, mol, order, np.array(norms))


def _atoms(name: str) -> list[tuple[str, tuple[float, float, float]]]:
    return [(symbol, tuple(position)) for symbol, position in molecule(name)["atoms"]]


def _document(document: pathlib.Path):
    from pyscf import gto

    return lambda _atom, symbol: document_shells(document, int(gto.charge(symbol)))


def mole(name: str, **kwargs) -> TreeMole:
    """PySCF's molecule `name` from `data/molecules.json` over the tree's
    cc-pVDZ, spherical, in bohr, with its charge and multiplicity; `kwargs`
    go to `gto.M`."""
    entry = molecule(name)
    return tree_mole(
        name,
        _atoms(name),
        _document(BASIS_FILE),
        charge=entry["charge"],
        spin=entry["multiplicity"] - 1,
        **kwargs,
    )


def aux_mole(name: str, **kwargs) -> TreeMole:
    """The fitting set of molecule `name`: the same atoms over the tree's
    cc-pVDZ-JKFIT, as PySCF's `auxmol` takes it (`int3c2e` over
    `mole(name).mol` and this, `int2c2e` over this). Its electron count
    means nothing; it is given the molecule's charge and multiplicity."""
    entry = molecule(name)
    return tree_mole(
        name,
        _atoms(name),
        _document(AUX_FILE),
        charge=entry["charge"],
        spin=entry["multiplicity"] - 1,
        **kwargs,
    )
