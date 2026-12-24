"""What every reference generator of `experimental/relativistic` shares.

A generator (`reference/<module>.py`) imports this module, builds PySCF's
molecule from the committed `data/molecules.json` with `mole`, computes its
quantity in PySCF, carries every AO axis to the tree's order and
normalization with `TreeMole.to_tree`, and writes it with `save`, column
major, under `data/`. The Rust tests read the same files
(`fb_relativistic::molecules`); neither side needs the other to run.

The conventions, each settled by `molecules.py`'s S, T and V against
`fb-integrals-host` (`tests/harness.rs`):

- **The basis is the tree's**: a BSE document of `BASIS_FILES`, by the
  set's name (`basis=`). `cc-pVDZ` (the default, milestone 103's one set) is
  `data/basis/cc-pVDZ.json`, the document the binary compiles in;
  `x2c-SVPall` (milestone 107's heavy set) and `x2c-SVPall-2c` (the same
  set contracted for two-component use, #6161) are this directory's
  `data/basis/<name>.json`, H, Br, I, Au and Tl only, which the Rust side
  reads by path. Never PySCF's builtin of the same name, whose contractions can
  differ. `contracted` is the document's shells, one shell per
  coefficient column (as `fb_io::basis` reads it); `uncontracted` is every
  distinct exponent of each l its own one-primitive shell of coefficient 1,
  l ascending, tightest first (`fb_relativistic::molecules::uncontracted`).
- **The fitting sets** are one per orbital set (`AUX_FILES`): the tree's
  cc-pVDZ-JKFIT for cc-pVDZ, and for the two heavy sets the generated acCD
  documents beside them, `data/basis/<name>-acCD.json`
  (`tests/harness.rs`' ignored `write_fitting_sets`). `aux` is a molecule's
  `TreeMole` in it and `aux_basis` the same shells as PySCF's
  `density_fit(auxbasis=...)` takes them, so PySCF and
  `TestMolecule::aux_in` read one document.
- **The AO order**: the tree's is atom by atom, the shells in that order,
  each shell's `2l + 1` real solid harmonics `m = -l..l` (p as x, y, z),
  which is PySCF's order within a shell. PySCF sorts an atom's shells by l
  (`gto.format_basis`), so the two differ where the document does not; the
  map is found shell by shell, never assumed.
- **The normalization**: the tree never renormalizes a contraction, PySCF
  scales each to norm 1, so a tree function is `d` times PySCF's, `d` the
  published contraction's norm over normalized primitives (1 for an
  uncontracted shell). An AO axis of a PySCF array is scaled by `d` on its
  way to the tree.
- **Units**: bohr, hartree; the speed of light is PySCF's
  (`pyscf.lib.param.LIGHT_SPEED`), written to `data/constants.json` so the
  Rust side uses the same c.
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

# The sets a reference is run in, by name (`fb_relativistic::molecules::
# BasisName`'s labels), and each one's BSE document. `BASIS_NAME` is the
# default, milestone 103's one set.
BASIS_FILES = {
    "cc-pVDZ": ROOT / "data" / "basis" / "cc-pVDZ.json",
    "x2c-SVPall": DATA / "basis" / "x2c-SVPall.json",
    "x2c-SVPall-2c": DATA / "basis" / "x2c-SVPall-2c.json",
}
# Each set's fitting set, one for both of its contractions.
AUX_FILES = {
    "cc-pVDZ": ROOT / "data" / "aux_basis" / "cc-pVDZ-JKFIT.json",
    "x2c-SVPall": DATA / "basis" / "x2c-SVPall-acCD.json",
    "x2c-SVPall-2c": DATA / "basis" / "x2c-SVPall-2c-acCD.json",
}
BASES = tuple(BASIS_FILES)
BASIS_NAME = "cc-pVDZ"
BASIS_FILE = BASIS_FILES[BASIS_NAME]

# The tree's Bohr radius (fb_core::constants, CODATA 2018), for the
# geometries molecules.py writes from angstrom.
ANGSTROM_PER_BOHR = 0.529177210903

CONTRACTIONS = ("contracted", "uncontracted")
# What stands in a contraction's place in a fitting set's file names.
AUX = "aux"


def load_json(name: str) -> dict:
    """`data/<name>`, parsed."""
    return json.loads((DATA / name).read_text())


def write_json(name: str, value: dict) -> None:
    """`value` to `data/<name>`, sorted, indented, newline-terminated, so a
    rerun writes the same bytes."""
    text = json.dumps(value, indent=2, sort_keys=True)
    (DATA / name).write_text(text + "\n")


def save(name: str, array) -> pathlib.Path:
    """`array` as float64 in Fortran (column-major) order to
    `data/<name>.npy`, the layout `fb_io::npy::read_npy` hands back as is.
    Returns the path."""
    path = DATA / f"{name}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asfortranarray(np.asarray(array, dtype=np.float64)))
    return path


def write_constants() -> None:
    """`data/constants.json`: the constants both sides read, PySCF's."""
    import pyscf
    from pyscf.lib import param

    write_json(
        "constants.json",
        {"LIGHT_SPEED": float(param.LIGHT_SPEED), "pyscf": pyscf.__version__},
    )


def light_speed() -> float:
    """The speed of light every reference and test uses, from
    `data/constants.json`."""
    return float(load_json("constants.json")["LIGHT_SPEED"])


def basis_file(basis: str) -> pathlib.Path:
    """The BSE document of the set named `basis` (one of `BASES`)."""
    if basis not in BASIS_FILES:
        raise ValueError(f"basis {basis!r} is not one of {BASES}")
    return BASIS_FILES[basis]


def aux_file(basis: str) -> pathlib.Path:
    """The document of the fitting set of the set named `basis`."""
    basis_file(basis)
    return AUX_FILES[basis]


def _document_shells(
    z: int, document: pathlib.Path
) -> list[tuple[int, list[float], list[float]]]:
    """Element `z`'s shells as the tree reads the BSE `document`: one
    `(l, exponents, coefficients)` per coefficient column, in order."""
    doc = json.loads(document.read_text())
    if str(z) not in doc["elements"]:
        raise KeyError(f"{document.name} carries no element {z}")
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


def element_shells(
    z: int, contraction: str, basis: str = BASIS_NAME
) -> list[tuple[int, list[float], list[float]]]:
    """Element `z`'s shells of `basis` in the tree's order: the document's
    (`contracted`), or every distinct `(l, exponent)` of them its own
    one-primitive shell, l ascending, tightest first (`uncontracted`)."""
    shells = _document_shells(z, basis_file(basis))
    if contraction == "contracted":
        return shells
    if contraction != "uncontracted":
        raise ValueError(f"contraction {contraction!r} is not one of {CONTRACTIONS}")
    pairs = sorted({(ell, e) for ell, exps, _ in shells for e in exps})
    pairs.sort(key=lambda p: (p[0], -p[1]))
    return [(ell, [e], [1.0]) for ell, e in pairs]


def aux_shells(
    z: int, basis: str = BASIS_NAME
) -> list[tuple[int, list[float], list[float]]]:
    """Element `z`'s shells of `basis`'s fitting set (`AUX_FILES`), as
    `element_shells` gives the orbital ones."""
    return _document_shells(z, aux_file(basis))


@dataclass
class TreeMole:
    """PySCF's molecule over the tree's basis, and the map to the tree.

    `order[i]` is the PySCF AO of tree AO `i`; `norms[i]` is tree AO `i`'s
    contraction norm `d` (the tree's function is `d` times PySCF's).
    """

    name: str
    contraction: str
    mol: object
    order: np.ndarray
    norms: np.ndarray
    basis: str = BASIS_NAME

    @property
    def nao(self) -> int:
        return int(self.order.size)

    @property
    def case(self) -> str:
        """The stem of this case's reference files: `<name>_<contraction>`
        in cc-pVDZ (milestone 103's names), `<name>_<set>_<contraction>`
        in another set, the set's name lowercased (`hi_x2c-svpall_contracted`).
        `TestMolecule::case` in Rust is the same. A fitting set's
        (`aux`) has `aux` for the contraction, `TestMolecule::aux_case`."""
        return case(self.name, self.contraction, self.basis)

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
        """`to_tree`'s inverse: a tree array carried to PySCF's order and
        normalization, for a tree quantity fed to PySCF."""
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


def molecule(name: str) -> dict:
    """The entry `name` of `data/molecules.json`: its atoms (symbol,
    position in bohr), charge and multiplicity."""
    molecules = load_json("molecules.json")["molecules"]
    if name not in molecules:
        raise KeyError(f"{name!r} is not in molecules.json: {sorted(molecules)}")
    return molecules[name]


def case(name: str, contraction: str, basis: str = BASIS_NAME) -> str:
    """`TreeMole.case` without building the molecule."""
    basis_file(basis)
    if basis == BASIS_NAME:
        return f"{name}_{contraction}"
    return f"{name}_{basis.lower()}_{contraction}"


def molecule_names(basis: str | None = None) -> list[str]:
    """Every molecule of `data/molecules.json`, in its order; with `basis`,
    only those run in that set (the table's `sets`), in the set's order."""
    table = load_json("molecules.json")
    if basis is None:
        return list(table["order"])
    basis_file(basis)
    return list(table["sets"][basis])


def mole(
    name: str, contraction: str = "contracted", basis: str = BASIS_NAME, **kwargs
) -> TreeMole:
    """PySCF's molecule `name` from `data/molecules.json` over the tree's
    `basis` (one of `BASES`, by default cc-pVDZ) in `contraction`,
    spherical, in bohr, with its charge and multiplicity; `kwargs` go to
    `gto.M`."""
    return _tree_mole(
        name,
        contraction,
        basis,
        lambda z: element_shells(z, contraction, basis),
        kwargs,
    )


def aux(name: str, basis: str = BASIS_NAME, **kwargs) -> TreeMole:
    """The fitting set (`AUX_FILES`) of molecule `name` in `basis`: the same
    atoms over its document, as PySCF's `auxmol` takes it (`int2c2e` over
    this, `int3c2e` over `mole(name).mol` and this), with the map to
    `TestMolecule::aux_in`'s order and normalization. Its electron count
    means nothing; it is given the molecule's charge and multiplicity."""
    return _tree_mole(name, AUX, basis, lambda z: aux_shells(z, basis), kwargs)


def aux_basis(name: str, basis: str = BASIS_NAME) -> dict:
    """The fitting set of `aux(name, basis)` as PySCF's
    `density_fit(auxbasis=...)` takes it: each element's shells by symbol."""
    from pyscf import gto

    symbols = {symbol for symbol, _ in molecule(name)["atoms"]}
    return {
        symbol: _pyscf_shells(aux_shells(int(gto.charge(symbol)), basis))
        for symbol in sorted(symbols)
    }


def _pyscf_shells(shells: list[tuple[int, list[float], list[float]]]) -> list:
    """`shells` in PySCF's internal format, one shell each."""
    return [
        [ell, *([e, c] for e, c in zip(exps, cs, strict=True))]
        for ell, exps, cs in shells
    ]


def _tree_mole(name: str, contraction: str, basis: str, shells_of, kwargs) -> TreeMole:
    """PySCF's molecule `name` over the shells `shells_of(z)` of each
    element, in the tree's order, and the map to the tree."""
    from pyscf import gto

    entry = molecule(name)
    atoms = [(symbol, tuple(position)) for symbol, position in entry["atoms"]]
    pyscf_basis = {}
    tree = []  # per tree shell: (atom, l, rank of the shell among the atom's of that l)
    norms = []
    for atom, (symbol, _) in enumerate(atoms):
        shells = shells_of(int(gto.charge(symbol)))
        pyscf_basis[symbol] = _pyscf_shells(shells)
        seen: dict[int, int] = {}
        for ell, exps, cs in shells:
            tree.append((atom, ell, seen.get(ell, 0), exps))
            seen[ell] = seen.get(ell, 0) + 1
            norms += [_contraction_norm(ell, exps, cs)] * (2 * ell + 1)
    mol = gto.M(
        atom=atoms,
        unit="Bohr",
        basis=pyscf_basis,
        cart=False,
        charge=entry["charge"],
        spin=entry["multiplicity"] - 1,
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
        assert np.allclose(mol.bas_exp(b), exps, rtol=0, atol=0), (
            name,
            atom,
            ell,
            rank,
        )
        start = int(mol.ao_loc[b])
        order += range(start, start + 2 * ell + 1)
    order = np.array(order)
    assert order.size == mol.nao and sorted(order) == list(range(mol.nao))
    return TreeMole(name, contraction, mol, order, np.array(norms), basis)
