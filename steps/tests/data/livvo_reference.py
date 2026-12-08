"""The fixtures of fb-steps' LIVVO test (`src/steps/scf/localization.rs`,
`the_livvos_match_pyscfs_over_minao`): PySCF's closed-shell RHF of water
and ethylene in cc-pVDZ, the valence virtual orbitals of its occupied
orbitals' intrinsic atomic orbitals over MINAO (`lo.vvo.vvo` over
`lo.iao.iao`, Loewdin-orthonormalized) and their localization at
Knizia's exponent 4 (`lo.ibo.ibo`'s Pipek-Mezey over the VVOs, driven to
a maximum, as `ibo_reference.py` drives the IBOs, whose helpers this
script loads).

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=6 uv run --frozen --group tools python \\
        steps/tests/data/livvo_reference.py

The sets and the geometry are read as `ibo_reference.py` reads them. For
each case it writes beside this script, float64 in Fortran order:

- `livvo_<case>_c.npy`: every canonical orbital, n x n, ascending, **in the
  tree's AO normalization** (PySCF's divided by each function's published
  contraction norm D), S-orthonormal under the tree's own S: the test
  checks that first, the guard of this file against a changed basis
  document or geometry.

and `livvo_reference.json`: per case the orbital energies, then, all
invariant under a transformation within an atom's functions and under
each orbital's sign:

- `vvo_energies`, the eigenvalues of the Fock matrix within the VVOs'
  span, and `functional_before`, `L_4 = sum_l sum_A (Q^A_ll)^4` over the
  IAO populations of its eigenvectors, the VVOs the step starts from,
  fixed up to signs where those energies are apart;
- `functional_after`, L_4 of the LIVVOs, and `populations`, each LIVVO's
  IAO population per atom (orbital by atom);
- `orbital_energies_after`, each LIVVO's `<l|F|l>`, ascending, and
  `fock_offdiagonal`, the largest `|<l|F|k>|` between two LIVVOs, which
  sets the test's bar on them.

Knizia's iteration (`lo.vvo.livvo`, `locmethod="IBO"`) is run beside the
Pipek-Mezey one as a cross-check of the maximum, as for the IBOs.
"""

from __future__ import annotations

import datetime
import importlib.util
import json
import platform
from pathlib import Path

import numpy as np
import pyscf
from pyscf import lo, scf

HERE = Path(__file__).resolve().parent
GEOMETRIES = HERE.parents[2] / "tests" / "data"
CASES = ["h2o", "ethylene"]
EXPONENT = 4
CROSS_CHECK = 1e-8
COMMAND = (
    "OMP_NUM_THREADS=6 uv run --frozen --group tools python "
    "steps/tests/data/livvo_reference.py"
)


def load(name: str):
    """`<name>.py`, beside this script, as a module."""
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    ibo = load("ibo_reference")
    ref = ibo.molecule_reference()
    print(f"PySCF {pyscf.__version__}")
    out = {
        "description": (
            "PySCF RHF over the tree's cc-pVDZ, the VVOs (lo.vvo.vvo) of its "
            "occupied orbitals' IAOs over MINAO (lo.iao.iao, Loewdin-"
            "orthonormalized) and their LIVVOs at exponent 4 (lo.ibo.ibo, "
            "locmethod PM, conv_tol 1e-12, alternated with stability_jacobi "
            "until stable). functional_before: L_4 over the IAO populations of "
            "the VVOs diagonalizing F in their span; functional_after: of the "
            "LIVVOs; populations: each LIVVO's IAO population per atom (rows "
            "orbitals, columns atoms); vvo_energies: F's eigenvalues in the "
            "VVOs' span; orbital_energies_after: each LIVVO's <l|F|l>, "
            "ascending; fock_offdiagonal: max |<l|F|k>| over two LIVVOs"
        ),
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "date": datetime.date.today().isoformat(),
            "host": platform.node(),
            "command": COMMAND,
        },
        "cases": {},
    }
    for case in CASES:
        mol, _, d, _ = ref.named(GEOMETRIES / f"{case}.xyz", "cc-pvdz", "cc-pvdz-jkfit")
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-9
        mf.kernel()
        if not mf.converged:
            raise SystemExit(f"{case}: PySCF did not converge")
        s = mol.intor_symmetric("int1e_ovlp")
        fock = mf.get_fock()
        occupied = mf.mo_occ > 0
        orbocc, orbvirt = mf.mo_coeff[:, occupied], mf.mo_coeff[:, ~occupied]
        np.save(
            HERE / f"livvo_{case}_c.npy", np.asfortranarray(mf.mo_coeff / d[:, None])
        )
        iaos = lo.orth.vec_lowdin(lo.iao.iao(mol, orbocc), s)
        vvos = lo.vvo.vvo(mol, orbocc, orbvirt, iaos=iaos, s=s)
        energies, w = np.linalg.eigh(vvos.T @ fock @ vvos)
        q0 = ibo.iao_populations(mol, s, iaos, vvos @ w)
        livvos, rounds = ibo.localize(mol, vvos, iaos, s, EXPONENT)
        q = ibo.iao_populations(mol, s, iaos, livvos)
        after = float((q**EXPONENT).sum())
        knizia = lo.vvo.livvo(mol, orbocc, orbvirt, iaos=iaos, s=s, grad_tol=1e-10)
        l_knizia = float((ibo.iao_populations(mol, s, iaos, knizia) ** EXPONENT).sum())
        if abs(l_knizia - after) > CROSS_CHECK:
            raise SystemExit(f"{case}: Knizia's L {l_knizia} vs Pipek-Mezey's {after}")
        f_local = livvos.T @ fock @ livvos
        order = np.argsort(np.diag(f_local), kind="stable")
        off = np.abs(f_local - np.diag(np.diag(f_local))).max()
        before = float((q0**EXPONENT).sum())
        print(
            f"{case}: {livvos.shape[1]} LIVVOs, VVO energies {energies}, "
            f"L {before:.12f} -> {after:.15f} in {rounds} round(s), "
            f"Knizia's {l_knizia - after:+.1e}, max |F_lk| {off:.3f}"
        )
        out["cases"][case] = {
            "n_occ": int(orbocc.shape[1]),
            "orbital_energies": [float(v) for v in mf.mo_energy],
            "vvo_energies": [float(v) for v in energies],
            "functional_before": before,
            "functional_after": after,
            "populations": [[float(v) for v in row] for row in q[order]],
            "orbital_energies_after": [float(v) for v in np.diag(f_local)[order]],
            "fock_offdiagonal": float(off),
        }
    text = json.dumps(out, indent=1) + "\n"
    (HERE / "livvo_reference.json").write_text(text)


if __name__ == "__main__":
    main()
