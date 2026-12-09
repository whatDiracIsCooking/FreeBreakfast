"""PySCF's density-fitted active-space integrals, for fb-integrals'
`active_space_device` test: E_core (nuclear repulsion included), h_eff,
(tu|vw), ppaa (pq|uv) and papa (pu|qv) of a set of orbitals over a core
and an active space, the quantities `EriManager::active_space` leaves.

The case: `jk_derivative_reference.py`'s skew water (bohr) in cc-pVDZ /
cc-pVDZ-JKFIT, the BSE documents the binary compiles in
(`steps/tests/data/molecule.py`), at PySCF's converged DF-RHF orbitals
(`conv_tol` 1e-12, `conv_tol_grad` 1e-10) with a core of one orbital and an
active space of the next six, eight electrons in it. PySCF's
`mcscf.CASSCF` over the density-fitted RHF is its DF-CASSCF, fitted over
the same aux set: `get_h1eff` gives h_eff and E_core, `get_h2eff` (tu|vw),
and `ao2mo` ppaa and papa, PySCF's `(p, u, q, v)` order carried to the
tree's `(p, q, u, v)`. Before it writes, each is checked against the same
quantity summed densely from PySCF's fitted factor (`with_df._cderi`) at
1e-11 of its largest element, and ppaa's active block and papa's against
(tu|vw).

In free_breakfast's normalization a function is PySCF's times its
contraction's norm d (`molecule.py`): the orbitals written are PySCF's
with each row divided by d, and the core Hamiltonian PySCF's times
d_m d_n. Every MO-basis quantity is the same on both sides. The files are
'<f8' Fortran-order .npy: `active_space_h2o_c` (nao x nmo, the orbitals),
`_h` (nao x nao), `_h_eff` (ncas x ncas), `_eri` (ncas^4, (t, u, v, w) at
t + ncas (u + ncas (v + ncas w))), `_ppaa` and `_papa` (nmo^2 ncas^2,
(p, q, u, v) at p + nmo (q + nmo (u + ncas v))); `active_space.json` names
them and carries the atoms, the sets, ncore, ncas, E_core and E_nuc.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/active_integrals_reference.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from pyscf import ao2mo, lib, mcscf, scf

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "integrals" / "gpu" / "tests" / "data"
MANIFEST = DATA / "active_space.json"

# Bohr: jk_derivative_reference.py's skew water.
ATOMS = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]
BASIS = "cc-pvdz"
AUX_BASIS = "cc-pvdz-jkfit"
NCORE = 1
NCAS = 6
NELECAS = 8
# PySCF's API against its own dense sum: the same sums in another order.
SAME_TOLERANCE = 1e-11


def molecule_reference():
    """`steps/tests/data/molecule.py`, as a module."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference", ROOT / "steps" / "tests" / "data" / "molecule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(name: str, array: np.ndarray) -> str:
    """One '<f8' Fortran-order .npy in the test's data; its file name."""
    path = DATA / f"{name}.npy"
    np.save(path, np.asfortranarray(array, dtype="<f8"), allow_pickle=False)
    return path.name


def close(what: str, a: np.ndarray, b: np.ndarray) -> None:
    """`a` against `b` within SAME_TOLERANCE of `b`'s largest element."""
    scale = np.abs(b).max()
    off = np.abs(a - b).max()
    print(f"{what}: max |x| {scale:.3e}, off {off:.2e}")
    assert off <= SAME_TOLERANCE * scale, what


def dense(mf, c: np.ndarray) -> dict:
    """Every quantity from PySCF's fitted factor, summed densely."""
    nao = c.shape[0]
    b = lib.unpack_tril(np.asarray(mf.with_df._cderi)).reshape(-1, nao, nao)
    bmo = np.einsum("mp,Qmn,nq->Qpq", c, b, c, optimize=True)
    core = slice(0, NCORE)
    act = slice(NCORE, NCORE + NCAS)
    hmo = c.T @ mf.get_hcore() @ c
    g = 2.0 * np.einsum("Qpq,Qii->pq", bmo, bmo[:, core, core]) - np.einsum(
        "Qpi,Qqi->pq", bmo[:, :, core], bmo[:, :, core]
    )
    e_core = mf.energy_nuc() + np.trace(2.0 * hmo[core, core] + g[core, core])
    ppaa = np.einsum("Qpq,Quv->pquv", bmo, bmo[:, act, act])
    papa = np.einsum("Qpu,Qqv->pquv", bmo[:, :, act], bmo[:, :, act])
    return {
        "e_core": e_core,
        "h_eff": (hmo + g)[act, act],
        "eri": ppaa[act, act],
        "ppaa": ppaa,
        "papa": papa,
    }


def main() -> None:
    ref = molecule_reference()
    symbols = sorted({symbol for symbol, _ in ATOMS})
    mols, norms = [], []
    for spec, directory in [(BASIS, "basis"), (AUX_BASIS, "aux_basis")]:
        doc = ref.bse_document(spec, directory)
        basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
        mols.append(
            ref.gto.M(atom=ATOMS, basis=basis, unit="Bohr", cart=False, verbose=0)
        )
        norms.append(
            np.array([n for s, _ in ATOMS for n in ref.contraction_norms(basis[s])])
        )
    mol, auxmol = mols
    d = norms[0]
    mf = scf.RHF(mol).density_fit(auxbasis=auxmol._basis)
    mf.conv_tol = 1e-12
    # PySCF's default conv_tol_grad, 1e-6, leaves the orbitals off by about
    # 3e-8 (#2153).
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    c = mf.mo_coeff
    nmo = c.shape[1]

    mc = mcscf.CASSCF(mf, NCAS, NELECAS)
    assert mc.ncore == NCORE
    assert getattr(mc, "with_df", None) is not None, "PySCF's DF-CASSCF"
    h_eff, e_core = mc.get_h1eff(c)
    eri = ao2mo.restore(1, mc.get_h2eff(c), NCAS)
    eris = mc.ao2mo(c)
    ppaa = np.asarray(eris.ppaa)
    papa = np.asarray(eris.papa).transpose(0, 2, 1, 3)

    want = dense(mf, c)
    assert abs(e_core - want["e_core"]) <= SAME_TOLERANCE * abs(want["e_core"])
    for name, got in [("h_eff", h_eff), ("eri", eri), ("ppaa", ppaa), ("papa", papa)]:
        close(name, got, want[name])
    act = slice(NCORE, NCORE + NCAS)
    close("ppaa's active block", ppaa[act, act], eri)
    close("papa's active block", papa[act, act].transpose(0, 2, 1, 3), eri)

    manifest = {
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in ATOMS],
        "basis": BASIS,
        "aux_basis": AUX_BASIS,
        "nao": mol.nao,
        "naux": auxmol.nao,
        "nmo": nmo,
        "ncore": NCORE,
        "ncas": NCAS,
        "e_core": float(e_core),
        "e_nuc": float(mol.energy_nuc()),
        "c": save("active_space_h2o_c", c / d[:, None]),
        "h": save("active_space_h2o_h", mf.get_hcore() * d[:, None] * d[None, :]),
        "h_eff": save("active_space_h2o_h_eff", h_eff),
        "eri": save("active_space_h2o_eri", eri),
        "ppaa": save("active_space_h2o_ppaa", ppaa),
        "papa": save("active_space_h2o_papa", papa),
        "provenance": "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
        "tools/emit/active_integrals_reference.py",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)}: e_core {e_core:.12f}")


if __name__ == "__main__":
    main()
