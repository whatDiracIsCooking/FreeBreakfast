"""The fixtures of fb-steps' IBO tests (`src/steps/scf/localization/tests.rs`):
PySCF's closed-shell RHF of water and ethylene in cc-pVDZ, its occupied
orbitals' intrinsic atomic orbitals over MINAO (`lo.iao.iao`,
Loewdin-orthonormalized) and their intrinsic bond orbitals at both
exponents (`lo.ibo.ibo`'s Pipek-Mezey, `locmethod="PM"`, driven to a
maximum).

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=6 uv run --frozen --group tools python \\
        steps/tests/data/ibo_reference.py

Both sets are the BSE JSON documents the binary compiles in,
`data/basis/cc-pVDZ.json` and `data/basis/minao.json` (PySCF's MINAO bit for
bit), read through `molecule.py` beside this script, the coordinates
converted to bohr by CODATA 2018. For each case it writes beside this
script, float64 in Fortran order:

- `ibo_<case>_c.npy`: the canonical occupied orbitals, n x n_occ,
  ascending, **in the tree's AO normalization**: PySCF's divided by each
  function's published contraction norm D (`molecule.py`), so that they
  are S-orthonormal under the tree's own S, which never renormalizes a
  contraction. The test checks that before anything else, which is the
  guard of this file against a changed basis document or geometry.

and `ibo_reference.json`: per case, the IAO partial charges of eq 3,
`Z_A - 2 sum_i sum_(r in A) (C_IAO)_ri^2`, which depend on the IAOs alone;
and per exponent `L_p = sum_i sum_A (Q^A_ii)^p` over the IAO populations
`Q^A_ii = sum_(r in A) (C_IAO)_ri^2` of the canonical orbitals and of the
IBOs, and each IBO's IAO population on each atom (orbital by atom). All are
invariant under any transformation within an atom's functions, so PySCF's
normalization of MINAO (it rescales each contraction to 1, the tree
normalizes MINAO's functions before the IAOs' Loewdin step) needs no
conversion.

PySCF's Pipek-Mezey stops at any stationary point, and from a symmetric
molecule's canonical orbitals that can be a saddle, so the kernel is
alternated with its Jacobi stability check until the check finds no uphill
rotation, as `pm_reference.py` does. Knizia's own iteration (`lo.ibo.ibo`'s
default `locmethod="IBO"`) is run beside it as a cross-check of the
maximum: the script stops if its L_p differs by more than 1e-8 (that
iteration stops on a gradient of 1e-10, and symmetrically orthonormalizes
its result, so it does not sit exactly at the maximum).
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
MOLECULE = HERE / "molecule.py"
CASES = ["h2o", "ethylene"]
EXPONENTS = (2, 4)
# Kernel-then-stability rounds before giving up.
MAX_ROUNDS = 20
# Knizia's iteration against the Pipek-Mezey maximum.
CROSS_CHECK = 1e-8
COMMAND = (
    "OMP_NUM_THREADS=6 uv run --frozen --group tools python "
    "steps/tests/data/ibo_reference.py"
)


def molecule_reference():
    """`molecule.py`, beside this script, as a module."""
    spec = importlib.util.spec_from_file_location("molecule_reference", MOLECULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def iao_populations(mol, s, iaos, c) -> np.ndarray:
    """Each orbital's IAO population on each atom, orbital by atom."""
    c_iao = iaos.T @ s @ c
    return np.array(
        [
            np.einsum("ri,ri->i", c_iao[p0:p1], c_iao[p0:p1])
            for _, _, p0, p1 in lo.iao.reference_mol(mol).offset_nr_by_atom()
        ]
    ).T


def localize(mol, orbocc, iaos, s, exponent: int) -> tuple[np.ndarray, int]:
    """`lo.ibo.ibo`'s Pipek-Mezey over the IAO populations, driven to a
    maximum, and the kernel rounds it took."""
    pm = lo.ibo.ibo(mol, orbocc, locmethod="PM", iaos=iaos, s=s, exponent=exponent)
    pm.conv_tol = 1e-12
    pm.verbose = 0
    c = pm.kernel()
    for rounds in range(1, MAX_ROUNDS + 1):
        # (orbitals, stable), in whichever order this PySCF returns them.
        status = pm.stability_jacobi(return_status=True)
        uphill = next(x for x in status if getattr(x, "ndim", 0) == 2)
        if next(x for x in status if getattr(x, "ndim", 0) != 2):
            return c, rounds
        c = pm.kernel(uphill)
    raise SystemExit(f"no stable maximum after {MAX_ROUNDS} rounds")


def main() -> None:
    ref = molecule_reference()
    print(f"PySCF {pyscf.__version__}")
    out = {
        "description": (
            "PySCF RHF over the tree's cc-pVDZ, its occupied orbitals' IAOs over "
            "MINAO (lo.iao.iao, Loewdin-orthonormalized) and IBOs (lo.ibo.ibo, "
            "locmethod PM, conv_tol 1e-12, alternated with stability_jacobi until "
            "stable). iao_charges: Z_A - 2 sum_i (IAO population of i on A); per "
            "exponent, L over the IAO populations of the canonical orbitals "
            "(functional_before) and of the IBOs (functional_after), and each "
            "IBO's IAO population per atom (rows orbitals, columns atoms)"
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
        orbocc = mf.mo_coeff[:, mf.mo_occ > 0]
        np.save(HERE / f"ibo_{case}_c.npy", np.asfortranarray(orbocc / d[:, None]))
        iaos = lo.orth.vec_lowdin(lo.iao.iao(mol, orbocc), s)
        q0 = iao_populations(mol, s, iaos, orbocc)
        charges = mol.atom_charges() - 2.0 * q0.sum(axis=0)
        record = {
            "n_occ": int(orbocc.shape[1]),
            "iao_charges": [float(v) for v in charges],
            "exponents": [],
        }
        for p in EXPONENTS:
            c, rounds = localize(mol, orbocc, iaos, s, p)
            q = iao_populations(mol, s, iaos, c)
            after = float((q**p).sum())
            knizia = lo.ibo.ibo(
                mol, orbocc, iaos=iaos, s=s, exponent=p, grad_tol=1e-10, verbose=0
            )
            l_knizia = float((iao_populations(mol, s, iaos, knizia) ** p).sum())
            if abs(l_knizia - after) > CROSS_CHECK:
                raise SystemExit(
                    f"{case} p={p}: Knizia's L {l_knizia} vs Pipek-Mezey's {after}"
                )
            print(
                f"{case} p={p}: L = {after:.15f} in {rounds} round(s), "
                f"Knizia's {l_knizia - after:+.1e}"
            )
            record["exponents"].append(
                {
                    "exponent": p,
                    "functional_before": float((q0**p).sum()),
                    "functional_after": after,
                    "populations": [[float(v) for v in row] for row in q],
                }
            )
        out["cases"][case] = record
    text = json.dumps(out, indent=1) + "\n"
    (HERE / "ibo_reference.json").write_text(text)


if __name__ == "__main__":
    main()
