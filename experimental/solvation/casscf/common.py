"""What every module of `experimental/solvation/casscf` shares: the cases,
the vacuum CASSCF each starts from, and PySCF's `PCM` over them.

Nothing is copied. The CASSCF, its tolerances, its geometries, the
gradient and the coupling are `tools/emit/casscf_gradient_reference.py`'s
and `casscf_nac_reference.py`'s, imported here as `emit` and `nac`; the
solvent, the methods and the map to the tree's AO order are
`../reference/common.py`'s, imported as `reference` (that file shares this
one's name, so it is loaded by path). A change in either may break this
directory; `experimental/` allows that.

A case is the dict `emit`'s and `nac`'s functions take (`name`, `atoms` in
bohr, `basis`, `cas` as (electrons, orbitals), `weights`, and `active` where
the space is not the frontier). `CASES` are milestone 117's two and
`SKEWED` milestone 128's four, formaldehyde with no symmetry; `case(name)`
is one of either.
`frontier_pair(name)` is a CAS(2,1), one determinant, at one of
`../reference/data/scf/`'s molecules.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import pathlib
import sys
from dataclasses import dataclass

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = HERE / "data"


def _by_path(name: str, path: pathlib.Path):
    """The module at `path`, under a name no other module has."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Pins BLAS and OpenMP to two threads before numpy loads.
reference = _by_path("solvation_reference_common", HERE.parent / "reference/common.py")

import numpy as np  # noqa: E402
from pyscf import gto, scf  # noqa: E402

# tools/emit's scripts import each other by name.
sys.path.append(str(ROOT / "tools" / "emit"))
import casscf_gradient_reference as emit  # noqa: E402
import casscf_nac_reference as nac  # noqa: E402

# (file key, PySCF's name), `../reference/`'s keys.
METHODS = [m for m in reference.METHODS if m[0] in ("cpcm", "iefpcm")]
# Water's.
EPSILON = dict(reference.SOLVENTS)["water"]


def _emitted(name: str) -> dict:
    """`emit`'s case `name`, with the weights of a single state filled in."""
    (case,) = [c for c in emit.CASES if c["name"] == name]
    return {"weights": [1.0], **case}


# cc-pVDZ over cc-pVDZ-JKFIT: water CAS(4,4), one state, and formaldehyde
# SA-2 CAS(4,3) at (0.5, 0.5).
CASES = {
    "water": _emitted("h2o_ccpvdz"),
    "formaldehyde": _emitted("h2co_ccpvdz_sa2"),
}


# Formaldehyde off its plane and its axis, so that no coupling is zero by
# symmetry, in the same space and bases: `casscf_nac.json`'s geometry, at two
# and three roots, their weights equal and not.
SKEWED = {
    name: {
        "name": f"h2co_skew_ccpvdz_{name.removeprefix('skewed_')}",
        "atoms": nac.FORMALDEHYDE_SKEW,
        "basis": "cc-pvdz",
        "cas": (4, 3),
        "weights": weights,
    }
    for name, weights in [
        ("skewed_sa2", [0.5, 0.5]),
        ("skewed_sa3", [1 / 3, 1 / 3, 1 / 3]),
        ("skewed_sa2_unequal", [0.7, 0.3]),
        ("skewed_sa3_unequal", [0.5, 0.3, 0.2]),
    ]
}


def case(name: str) -> dict:
    """The case `name` of `CASES` or of `SKEWED`."""
    return CASES[name] if name in CASES else SKEWED[name]


def frontier_pair(name: str) -> dict:
    """CAS(2,1) of `experimental/host_scf`'s molecule `name`: the HOMO alone,
    so there is one determinant and its functional's minimum is the DF-RHF
    of `../reference/data/scf/<name>.json`. Its core-active rotations are
    redundant and the orbital Hessian singular along them, so
    `solve_vacuum`, whose polish inverts it, does not take this case."""
    atoms = [(s, tuple(r)) for s, r in reference.host.molecule(name)["atoms"]]
    return {
        "name": f"{name}_cas21",
        "atoms": atoms,
        "basis": "cc-pvdz",
        "cas": (2, 1),
        "weights": [1.0],
    }


def displaced(case: dict, shift: np.ndarray) -> dict:
    """`case` with its atoms moved by `shift` (n_atom x 3, bohr)."""
    atoms = [
        (s, tuple(np.add(r, d))) for (s, r), d in zip(case["atoms"], shift, strict=True)
    ]
    return {**case, "atoms": atoms}


def tree(case: dict):
    """The case's molecule and the map of its AO arrays to the tree's order
    and normalization (`density_to_tree`), what a file the crate reads needs.
    Its `mol` is `emit.molecule(case)`'s AO for AO."""
    host = reference.host

    def shells(_atom, symbol):
        return host.document_shells(host.BASIS_FILE, int(gto.charge(symbol)))

    return host.tree_mole(case["name"], case["atoms"], shells)


def pcm(mol, method: str):
    """PySCF's `PCM` of `mol` in water, `method` PySCF's name for it, every
    other option its default."""
    return reference.pcm(mol, method, EPSILON)


def rotated(mc, mo: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """`mo exp(kappa)`, `kappa` packed as `gen_g_hop`'s gradient is, over
    `mc.uniq_var_indices`."""
    return mo @ emit.mc1step.expmat(mc.unpack_uniq_var(kappa))


def random_kappa(mc, mo: np.ndarray, norm: float, rng) -> np.ndarray:
    """A packed rotation of the given norm drawn from `rng`."""
    pairs = mc.uniq_var_indices(mo.shape[1], mc.ncore, mc.ncas, mc.frozen)
    kappa = rng.standard_normal(np.count_nonzero(pairs))
    return kappa * (norm / np.linalg.norm(kappa))


@dataclass
class Vacuum:
    """The converged vacuum DF-CASSCF of a case."""

    case: dict
    mol: object
    auxbasis: dict
    # The CASSCF object, `mo_coeff` and `ci` set to `state`'s; its `_scf` is
    # `emit.fitted_scf`, sharing its fit.
    mc: object
    # `emit.canonical`'s dict: `mo`, `ci` (one alpha x beta matrix a root,
    # signed by `nac.signed`), `energies` and the orbital energies.
    state: dict


def start_orbitals(case: dict, mol) -> np.ndarray:
    """The exact RHF's orbitals, `case`'s active ones sorted into place."""
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-14, 1e-11
    mf.max_cycle = 200
    mf.verbose = 0
    mf.kernel()
    assert mf.converged, f"{case['name']}: RHF did not converge"
    if "active" not in case:
        return mf.mo_coeff
    electrons, orbitals = case["cas"]
    mc = emit.casscf(mf, orbitals, electrons, [1.0])
    return mc.sort_mo(case["active"], base=0)


def solve_vacuum(case: dict, start: np.ndarray | None = None) -> Vacuum:
    """The vacuum CASSCF of `case` from `start` (`start_orbitals`' if not
    given): mc1step, polished to |g| < 1e-10, in canonical orbitals."""
    name, weights = case["name"], case["weights"]
    mol = emit.molecule(case)
    auxbasis, _ = emit.aux_basis(case, mol)
    if start is None:
        start = start_orbitals(case, mol)
    mc = emit.build(case, mol, auxbasis, start)
    emit.optimize(mc, mc.kernel, start)
    assert mc.converged, f"{name}: mc1step did not converge"
    state = emit.canonical(
        name, mc, emit.polish(name, mc, mc.mo_coeff, weights), weights
    )
    state["ci"] = nac.signed(name, state["ci"])
    mc.mo_coeff = state["mo"]
    mc.ci = state["ci"] if len(weights) > 1 else state["ci"][0]
    return Vacuum(case, mol, auxbasis, mc, state)


@functools.cache
def vacuum(name: str) -> Vacuum:
    """`solve_vacuum` of `case(name)`, once a process. Shared: a caller that
    changes its `mc` builds its own with `emit.build`."""
    return solve_vacuum(case(name))


def write_json(name: str, value: dict) -> None:
    """`value` to `casscf/data/<name>`, sorted."""
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def save(name: str, array) -> None:
    """`array` as column-major float64 to `casscf/data/<name>.npy`."""
    path = DATA / f"{name}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asfortranarray(np.asarray(array, dtype=np.float64)))
