"""What every reference generator of `experimental/dlpno/mp2` shares.

A generator (`reference/<module>.py`) imports this module, builds PySCF's
molecule from the committed `data/molecules.json` with `mole` (and its
fitting set with `aux_mole`), computes its quantity in PySCF or numpy,
carries every AO axis to the tree's order and normalization with
`TreeMole.to_tree`, and writes it with `save`, column major, under `data/`.
The Rust tests read the same files (`fb_dlpno_mp2::molecules`); neither
side needs the other to run. `experimental/relativistic/reference/common.py`
is the model; this one adds the fitting set.

The conventions, settled by `molecules.py`'s S against `fb-integrals-host`
(`tests/goldens.rs`):

- **The bases are the tree's**: `data/basis/cc-pVDZ.json` and
  `data/aux_basis/cc-pVDZ-JKFIT.json`, the BSE documents the binary
  compiles in, never PySCF's builtins of the same names, whose contractions
  differ. A document's shells are taken one per coefficient column, as
  `fb_io::basis` reads them.
- **The AO order**: the tree's is atom by atom, the shells in the
  document's order, each shell's `2l + 1` real solid harmonics
  `m = -l..l` (p as x, y, z), which is PySCF's order within a shell. PySCF
  sorts an atom's shells by l, so the two differ where the document does
  not; the map is found shell by shell, never assumed.
- **The normalization**: the tree never renormalizes a contraction, PySCF
  scales each to norm 1, so a tree function is `d` times PySCF's, `d` the
  published contraction's norm over normalized primitives. An AO axis of a
  PySCF array is scaled by `d` on its way to the tree; a coefficient axis
  (C's rows) is divided by it (`TreeMole.coefficients_to_tree`).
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
ROOT = HERE.parents[3]

# The carried sets the milestone runs in: the orbital basis and the SCF's
# fitting set, which the correlated methods of the tree read too.
BASIS_NAME = "cc-pVDZ"
BASIS_FILE = ROOT / "data" / "basis" / "cc-pVDZ.json"
AUX_BASIS_NAME = "cc-pVDZ-JKFIT"
AUX_BASIS_FILE = ROOT / "data" / "aux_basis" / "cc-pVDZ-JKFIT.json"

# The tree's Bohr radius (fb_core::constants, CODATA 2018), for the
# geometries molecules.py writes from angstrom.
ANGSTROM_PER_BOHR = 0.529177210903


def load_json(name: str, data: pathlib.Path = DATA) -> dict:
    """`data/<name>`, parsed."""
    return json.loads((data / name).read_text())


def write_json(name: str, value: dict, data: pathlib.Path = DATA) -> None:
    """`value` to `data/<name>`, sorted, indented, newline-terminated, so a
    rerun writes the same bytes. Floats are written as Python's shortest
    round-trip repr, which serde_json's `float_roundtrip` reads to the bit."""
    path = data / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def save(name: str, array, data: pathlib.Path = DATA) -> pathlib.Path:
    """`array` as float64 in Fortran (column-major) order to
    `data/<name>.npy`, the layout `fb_io::npy::read_npy` hands back as is.
    Returns the path."""
    path = data / f"{name}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asfortranarray(np.asarray(array, dtype=np.float64)))
    return path


def document_shells(
    basis_file: pathlib.Path, z: int
) -> list[tuple[int, list[float], list[float]]]:
    """Element `z`'s shells as the tree reads the document `basis_file`:
    one `(l, exponents, coefficients)` per coefficient column, in order,
    zero coefficients dropped."""
    doc = json.loads(basis_file.read_text())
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
    `basis` is the PySCF basis dict, for `density_fit(auxbasis=...)`.
    """

    name: str
    mol: object
    basis: dict
    order: np.ndarray
    norms: np.ndarray

    @property
    def nao(self) -> int:
        return int(self.order.size)

    def to_tree(self, array, axes=None) -> np.ndarray:
        """`array` with each AO axis in `axes` (default: the last two)
        carried from PySCF's order and normalization to the tree's: an
        integral over PySCF's functions becomes one over the tree's."""
        out = np.asarray(array)
        if axes is None:
            axes = (out.ndim - 2, out.ndim - 1)
        for axis in axes:
            out = np.take(out, self.order, axis=axis)
            shape = [1] * out.ndim
            shape[axis] = self.nao
            out = out * self.norms.reshape(shape)
        return out

    def coefficients_to_tree(self, c) -> np.ndarray:
        """MO coefficients over PySCF's functions (AO rows) as coefficients
        over the tree's: the rows reordered and divided by `d`, so the
        orbital `Σ_μ c_μ φ_μ` is the same function."""
        c = np.take(np.asarray(c), self.order, axis=0)
        return c / self.norms.reshape([-1] + [1] * (c.ndim - 1))

    def coefficients_from_tree(self, c) -> np.ndarray:
        """`coefficients_to_tree`'s inverse, for a tree orbital fed to
        PySCF."""
        c = np.asarray(c) * self.norms.reshape([-1] + [1] * (np.ndim(c) - 1))
        return np.take(c, np.argsort(self.order), axis=0)


def _contraction_norm(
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


def molecule(name: str, data: pathlib.Path = DATA) -> dict:
    """The entry `name` of `data/molecules.json`: its atoms (symbol,
    position in bohr), charge and multiplicity."""
    molecules = load_json("molecules.json", data)["molecules"]
    if name not in molecules:
        raise KeyError(f"{name!r} is not in molecules.json: {sorted(molecules)}")
    return molecules[name]


def molecule_names(data: pathlib.Path = DATA) -> list[str]:
    """Every molecule of `data/molecules.json`, in its order."""
    return list(load_json("molecules.json", data)["order"])


def _tree_mole(name: str, entry: dict, basis_file: pathlib.Path, **kwargs) -> TreeMole:
    """PySCF's molecule of `entry` over `basis_file`, and the map from
    its AOs to the tree's."""
    from pyscf import gto

    atoms = [(symbol, tuple(position)) for symbol, position in entry["atoms"]]
    basis = {}
    tree = []  # per tree shell: (atom, l, rank among the atom's of that l, exponents)
    norms = []
    for atom, (symbol, _) in enumerate(atoms):
        shells = document_shells(basis_file, int(gto.charge(symbol)))
        basis[symbol] = [
            [ell, *([e, c] for e, c in zip(exps, cs, strict=True))]
            for ell, exps, cs in shells
        ]
        seen: dict[int, int] = {}
        for ell, exps, cs in shells:
            tree.append((atom, ell, seen.get(ell, 0), exps))
            seen[ell] = seen.get(ell, 0) + 1
            norms += [_contraction_norm(ell, exps, cs)] * (2 * ell + 1)
    mol = gto.M(
        atom=atoms,
        unit="Bohr",
        basis=basis,
        cart=False,
        charge=entry["charge"],
        spin=entry["multiplicity"] - 1,
        verbose=0,
        **kwargs,
    )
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
        assert np.allclose(mol.bas_exp(b), exps, rtol=0, atol=0), (name, atom, ell)
        start = int(mol.ao_loc[b])
        order += range(start, start + 2 * ell + 1)
    order = np.array(order)
    assert order.size == mol.nao and sorted(order) == list(range(mol.nao))
    return TreeMole(name, mol, basis, order, np.array(norms))


def mole(name: str, data: pathlib.Path = DATA, **kwargs) -> TreeMole:
    """PySCF's molecule `name` from `data/molecules.json` over the tree's
    cc-pVDZ, or the carried set its entry's `basis` names, spherical, in
    bohr, with its charge and multiplicity; `kwargs` go to `gto.M`."""
    entry = molecule(name, data)
    basis_file = BASIS_FILE.with_name(f"{entry.get('basis', BASIS_NAME)}.json")
    return _tree_mole(name, entry, basis_file, **kwargs)


def aux_mole(name: str, data: pathlib.Path = DATA) -> TreeMole:
    """The same molecule over the tree's cc-pVDZ-JKFIT: its `mol` is the
    fitting set as a molecule (`int2c2e` is the metric), `basis` the dict
    `density_fit(auxbasis=...)` takes, and `to_tree` carries an aux axis."""
    return _tree_mole(name, molecule(name, data), AUX_BASIS_FILE)


def golden(name: str, data: pathlib.Path = DATA) -> dict:
    """Molecule `name`'s committed golden (`molecules.py`): its header's
    scalars, and `s`, `c`, `mo_energy` as arrays in the tree's AO order."""
    folder = data / "molecules" / name
    out = load_json(f"molecules/{name}/golden.json", data)
    for key in ("s", "c", "mo_energy"):
        out[key] = np.load(folder / f"{key}.npy")
    return out
