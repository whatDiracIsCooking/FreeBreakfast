#!/usr/bin/env python3
"""#4384: the tree's DF-SA3-CASSCF(4,4) at ethylene's loop points against
PySCF's.

At one loop point (`../cas44/geoms/<label>.xyz`) this takes two sets of
orbitals:

- **tree**: the tree's converged `casscf_orbitals.npy` from a `free-breakfast`
  run of `../cas44/runs/<label>.energy.toml` (its output directory given),
  carried into PySCF's AO order and normalization;
- **pyscf**: `tools/emit/qd_nevpt2_reference.py`'s own polished SA-CASSCF
  from the RHF (as `../cut/cut.py` builds it).

For each it prints the three roots and the SA energy over those orbitals (a
dense DF-CASCI), ||g||, the orbital Hessian's (CI held, `gen_g_hop`'s
doubled) lowest eigenvalues, the SA natural occupations, each root's
leading determinants, and the overlap of the two active spaces. It writes
PySCF's orbitals in the tree's layout as `<out>/pyscf_start/casscf_orbitals.npy`
(beside a copy of the tree run's other files), for a tree run started from
them (`[casscf] start = "input"`), and adds its result to `solutions.json`
beside this file under `"<label> <tree run's directory name>"`. The committed
`solutions.json` was assembled from two such runs, the #4332 chain's and the
default start's, under `chain`, `default` and `pyscf`.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/systems/ethylene_meci/solutions/solutions.py \\
        <label> <tree run output dir> <out dir>
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil
import sys

import numpy

HERE = pathlib.Path(__file__).resolve().parent
CUT = HERE.parent / "cut" / "cut.py"


def load_cut():
    spec = importlib.util.spec_from_file_location("cut", CUT)
    module = importlib.util.module_from_spec(spec)
    sys.argv, argv = [sys.argv[0]], sys.argv
    spec.loader.exec_module(module)
    sys.argv = argv
    return module


cut = load_cut()
ref = cut.ref
sys.path.insert(0, str(cut.GENERATOR.parent))
import casscf_gradient_reference as cgr  # noqa: E402
import dw_qd_nevpt2_derivative_reference as derivative  # noqa: E402
from casscf_reference import molecule_reference, tree_rows  # noqa: E402

NCAS, NELECAS = 4, 4


def layout(label: str):
    case = {"atoms": cut.atoms(label), "basis": "cc-pvdz", "cas": (4, 4)}
    mol = ref.molecule(case)
    symbols = {s for s, _ in case["atoms"]}
    shells = ref.pyscf_basis(ref.BASES["cc-pvdz"], symbols)
    order = tree_rows(mol, case["atoms"], shells)
    norms_of = molecule_reference().contraction_norms
    norms = numpy.array([d for s, _ in case["atoms"] for d in norms_of(shells[s])])
    return case, mol, order, norms


def describe(mc, mo, s_ao) -> dict:
    """The roots over mo, the SA energy, ||g||, the orbital Hessian's lowest
    eigenvalues, the SA natural occupations and each root's leading
    determinants."""
    energies, dm1, _, g, hessian = cgr.derivatives(mc, mo, ref.THIRD)
    _, vectors, following = cgr.spin_roots(mc, mo, 3)
    lowest = numpy.linalg.eigvalsh(hessian)[:6]
    occupations = numpy.linalg.eigvalsh(dm1)[::-1]
    leading = []
    for v in vectors:
        flat = numpy.asarray(v).ravel()
        top = numpy.argsort(-numpy.abs(flat))[:3]
        leading.append([[int(i), float(flat[i])] for i in top])
    return {
        "roots": [float(e) for e in energies],
        "sa_energy": float(numpy.dot(ref.THIRD, energies)),
        "next_root": None if following is None else float(following),
        "gradient_norm": float(numpy.linalg.norm(g)),
        "hessian_lowest": [float(x) for x in lowest],
        "sa_occupations": [float(x) for x in occupations],
        "leading_determinants": leading,
    }


def main() -> None:
    label, tree_out, out = (
        sys.argv[1],
        pathlib.Path(sys.argv[2]),
        pathlib.Path(sys.argv[3]),
    )
    case, mol, order, norms = layout(label)
    auxbasis, _ = ref.aux_basis(case, mol)
    mf = ref.scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.verbose = 1e-14, 1e-11, 0
    mf.kernel()
    fitted = cgr.fitted_scf(mol, auxbasis, mf.mo_coeff)
    mc = cgr.casscf(fitted, NCAS, NELECAS, ref.THIRD, auxbasis)
    s_ao = mol.intor("int1e_ovlp")

    tree_mo = derivative.pyscf_orbitals(
        numpy.load(tree_out / "casscf_orbitals.npy"), order, norms
    )
    py_mo, _, _ = ref.polished(
        f"ethylene_{label}", fitted, NCAS, NELECAS, ref.THIRD, auxbasis, mf.mo_coeff
    )
    found = {"label": label}
    for name, mo in (("tree", tree_mo), ("pyscf", py_mo)):
        found[name] = describe(mc, mo, s_ao)
    ncore = mc.ncore
    act = slice(ncore, ncore + NCAS)
    cross = tree_mo[:, act].T @ s_ao @ py_mo[:, act]
    found["active_overlap_singular_values"] = [
        float(x) for x in numpy.linalg.svd(cross, compute_uv=False)
    ]
    occ = slice(0, ncore)
    found["core_overlap_least"] = float(
        numpy.linalg.svd(
            tree_mo[:, occ].T @ s_ao @ py_mo[:, occ], compute_uv=False
        ).min()
    )
    # PySCF's orbitals in the tree's layout, beside the tree run's files.
    start = out / "pyscf_start"
    if start.exists():
        shutil.rmtree(start)
    shutil.copytree(tree_out, start)
    tree_layout = py_mo[order, :] / norms[:, None]
    numpy.save(start / "casscf_orbitals.npy", tree_layout)
    found["pyscf_start"] = str(start)
    print(json.dumps(found, indent=1))
    path = HERE / "solutions.json"
    every = json.loads(path.read_text()) if path.exists() else {}
    every[f"{label} {tree_out.name}"] = found
    path.write_text(json.dumps(every, indent=1) + "\n")


if __name__ == "__main__":
    main()
