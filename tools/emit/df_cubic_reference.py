#!/usr/bin/env python3
"""E1's fit terms of the DF-RHF cubic force constants on water, for fb-steps'
`df_cubic_device` test (`docs/cubic.md`, "The four groups", "The passes"
item 3): the page's reference implementation,
`tests/pytest/test_cubic_formula.py`'s `e1_fit` over `FirstOrder`,
evaluated literally on PySCF's converged quantities, which
`cubic_response_reference.py`'s `Point` exports: C and ε of PySCF's DF-RHF
over the tree's cc-pVDZ / cc-pVDZ-JKFIT documents, S^x, the skeleton F^(x),
U^x's vir-occ block from a dense solve of the CPHF, and the fitted tensor
with its first nuclear derivatives, (mn|P)^x and (P|Q)^x, carried to the MO
basis of C. Every quantity is in the MO basis or a contraction over the aux
set, so the terms depend on neither set's normalization nor an orbital's
sign.

The skew water is `steps/tests/data/runs/h2o_skew_ccpvdz`'s. It writes
`steps/tests/data/df_cubic_h2o_e1_fit.npy` ('<f8', Coulomb's tensor then
exchange's, each `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`, flat)
and `steps/tests/data/df_cubic.json`: the case, the CPHF's dense residual,
each part's largest element and its `rounding`.

**Its rounding.** E1's fit terms are products such as `d^yᵀ M^x d^c`, each
first-order fit `M⁻¹ (·)`, so a float64 evaluation carries `ε κ(M)` (κ(M)
about 2.4e6 here) times the products' scale before they cancel to about
0.1. The terms are evaluated twice, M⁻¹ by `np.linalg.inv` and by Cholesky
solves (the written value), and their largest difference per part is
recorded as `rounding`: the estimate of that error the test's bar takes.

Before it writes, it checks each part symmetric under every permutation of
its indices within 1e-10 of its largest element. BLAS and OpenMP are
pinned to one thread, so a rerun writes the same bytes.

    OMP_NUM_THREADS=4 uv run --frozen --group tools python \\
        tools/emit/df_cubic_reference.py
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
from pyscf import gto, lib, scf

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "steps" / "tests" / "data"
MANIFEST = DATA / "df_cubic.json"
SYMMETRY_BAR = 1e-10


def module(name: str, path: Path):
    """The file at `path` as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    out = importlib.util.module_from_spec(spec)
    sys.modules[name] = out
    spec.loader.exec_module(out)
    return out


def main() -> None:
    lib.num_threads(1)
    response = module(
        "cubic_response_reference",
        ROOT / "tools" / "emit" / "cubic_response_reference.py",
    )
    ref = module("molecule_reference", DATA / "molecule.py")
    formula = module("test_cubic_formula", response.FORMULA)
    water = response.WATER
    symbols = sorted({symbol for symbol, _ in water})
    mols = []
    for spec, directory in [
        (response.BASIS, "basis"),
        (response.AUX_BASIS, "aux_basis"),
    ]:
        doc = ref.bse_document(spec, directory)
        basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
        mols.append(gto.M(atom=water, basis=basis, unit="Bohr", cart=False, verbose=0))
    mol, auxmol = mols
    mf = scf.RHF(mol).density_fit(auxbasis=auxmol._basis)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    nocc = int((mf.mo_occ > 0).sum())
    nx = 3 * mol.natm
    formula.N_AO, formula.N_AUX, formula.N_OCC, formula.N_X = (
        mol.nao,
        auxmol.nao,
        nocc,
        nx,
    )
    formula.OCC, formula.VIR = slice(0, nocc), slice(nocc, None)
    start = time.perf_counter()
    pt = response.Point(mf, auxmol)
    by_inverse = formula.e1_fit(pt, formula.FirstOrder(pt))
    m0 = pt.m[0]
    pt.minv = scipy.linalg.cho_solve(scipy.linalg.cho_factor(m0), np.eye(len(m0)))
    occ = formula.OCC
    pt.d = pt.minv @ pt.u
    pt.ct[occ, occ] = np.einsum("ijP,PQ->ijQ", pt.t[0][occ, occ], pt.minv)
    parts = formula.e1_fit(pt, formula.FirstOrder(pt))
    rounding = [
        float(np.abs(a - b).max()) for a, b in zip(parts, by_inverse, strict=True)
    ]
    kappa = float(np.linalg.cond(m0))
    largest = [float(np.abs(p).max()) for p in parts]
    asymmetry = [
        max(
            float(np.abs(p - np.transpose(p, perm)).max())
            for perm in itertools.permutations(range(3))
        )
        for p in parts
    ]
    print(
        f"h2o: nao {mol.nao}, naux {auxmol.nao}, nocc {nocc}, CPHF residual "
        f"{pt.residual:.1e}, max |E1 fit| Coulomb {largest[0]:.6e} exchange "
        f"{largest[1]:.6e}, rounding {rounding[0]:.1e} {rounding[1]:.1e} at "
        f"κ(M) {kappa:.2e}, asymmetry {asymmetry[0]:.1e} {asymmetry[1]:.1e} "
        f"({time.perf_counter() - start:.0f} s)"
    )
    for a, big in zip(asymmetry, largest, strict=True):
        assert a <= SYMMETRY_BAR * big, a
    name = "df_cubic_h2o_e1_fit.npy"
    flat = np.concatenate([p.reshape(-1) for p in parts])
    np.save(DATA / name, np.ascontiguousarray(flat, dtype="<f8"))
    doc = {
        "name": "h2o",
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in water],
        "basis": response.BASIS,
        "aux_basis": response.AUX_BASIS,
        "nao": int(mol.nao),
        "naux": int(auxmol.nao),
        "nocc": nocc,
        "energy": float(mf.e_tot),
        "cphf_residual": pt.residual,
        "largest": largest,
        "rounding": rounding,
        "kappa_metric": kappa,
        "asymmetry": asymmetry,
        "e1_fit": name,
    }
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
