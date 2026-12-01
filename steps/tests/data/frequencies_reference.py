"""PySCF's harmonic analysis of two DF-RHF Hessians, for fb-steps' harmonic
analysis (`steps/src/steps/harmonic.rs`, `docs/hessian.md`, "Frequencies"):

- `h2o`: water at its DF-RHF minimum in cc-pVDZ / cc-pVDZ-JKFIT, found here
  by Newton steps on PySCF's DF gradient and Hessian from a bent start
  until the gradient's largest component is under 1e-9 hartree/bohr;
  three internal modes.
- `co2`: carbon dioxide along (1, 2, 2) / 3, off every axis, C-O 2.2
  bohr, in the same sets; not a minimum, since the Hessian is only the
  analysis's input; four internal modes, the bend doubly degenerate.

Each case's Hessian is PySCF's `df.hessian.rhf` (`auxbasis_response` 2) at
PySCF's converged DF-RHF orbitals (`conv_tol` 1e-12,
`conv_tol_grad` 1e-10), symmetrized, as the
3 n_atom x 3 n_atom matrix H[3 A + k][3 B + l] in hartree/bohr^2, over the
BSE documents the binary compiles in (`molecule.py`); a Hessian element is
an energy's derivative, so the functions' normalization does not enter.
The frequencies are `pyscf.hessian.thermo.harmonic_analysis(...,
imaginary_freq=False)` of it, in cm^-1, ascending, at the most abundant
isotope's masses, `pyscf.data.elements.COMMON_ISOTOPE_MASSES`, which the
tree carries as `fb_core::constants::ISOTOPE_MASSES` (harmonic_analysis's
default is the isotope-averaged weights, so they are passed). PySCF converts
with its CODATA 2014 constants and the tree with CODATA 2018's, which moves
a frequency by about 1e-8 of itself, 4e-5 cm^-1 at 4000.

Before it writes, it checks each case's mode count (3N - 6, 3N - 5 linear).
`frequencies.json` holds, per case, the atoms (Z and bohr), the masses, the
flat Hessian and the frequencies; BLAS and OpenMP are pinned to one thread,
so a rerun writes the same bytes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    uv run --group tools python steps/tests/data/frequencies_reference.py
"""

from __future__ import annotations

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pyscf  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from pyscf.data import elements  # noqa: E402
from pyscf.hessian import thermo  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "frequencies.json"
BASIS = "cc-pvdz"
AUX_BASIS = "cc-pvdz-jkfit"
# The minimum's stop: the gradient's largest component, hartree/bohr.
GRADIENT_TOLERANCE = 1e-9
THIRD = 1.0 / 3.0
AXIS = (THIRD, 2 * THIRD, 2 * THIRD)

CASES = [
    {
        "name": "h2o",
        "atoms": [
            ("O", (0.0, 0.0, 0.0)),
            ("H", (0.0, 1.43, -1.1)),
            ("H", (0.0, -1.43, -1.1)),
        ],
        "optimize": True,
        "internal": 3,
    },
    {
        "name": "co2",
        "atoms": [
            ("C", (0.0, 0.0, 0.0)),
            ("O", tuple(2.2 * c for c in AXIS)),
            ("O", tuple(-2.2 * c for c in AXIS)),
        ],
        "optimize": False,
        "internal": 4,
    },
]


def molecule_reference():
    """`molecule.py`, beside this script, as a module."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference", HERE / "molecule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def flat(hessian: np.ndarray) -> np.ndarray:
    """PySCF's (A, B, k, l) to (3 A + k, 3 B + l)."""
    n = 3 * hessian.shape[0]
    return hessian.transpose(0, 2, 1, 3).reshape(n, n)


def evaluate(ref, symbols: list, coords: np.ndarray):
    """The molecule, and its DF-RHF gradient (n_atom x 3) and Hessian
    (PySCF's 4-index form, symmetrized) at `coords`, bohr."""
    atoms = list(zip(symbols, coords.tolist(), strict=True))
    bases = []
    for spec, directory in [(BASIS, "basis"), (AUX_BASIS, "aux_basis")]:
        doc = ref.bse_document(spec, directory)
        bases.append({s: ref.basis_from_bse(doc, s) for s in set(symbols)})
    mol = gto.M(atom=atoms, basis=bases[0], unit="Bohr", cart=False, verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis=bases[1])
    mf.conv_tol = 1e-12
    # PySCF's default conv_tol_grad, 1e-6, leaves the orbitals off by about
    # 3e-8 (#2153).
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    gradient = mf.nuc_grad_method().kernel()
    hessian = mf.Hessian().kernel()
    hessian = 0.5 * (hessian + hessian.transpose(1, 0, 3, 2))
    return mol, gradient, hessian


def run_case(ref, case: dict) -> dict:
    symbols = [s for s, _ in case["atoms"]]
    coords = np.array([c for _, c in case["atoms"]])
    mol, gradient, hessian = evaluate(ref, symbols, coords)
    while case["optimize"] and np.abs(gradient).max() >= GRADIENT_TOLERANCE:
        # A Newton step, the rigid motions' near-zero modes dropped.
        step = -np.linalg.pinv(flat(hessian), rcond=1e-6, hermitian=True) @ (
            gradient.ravel()
        )
        coords = coords + step.reshape(coords.shape)
        mol, gradient, hessian = evaluate(ref, symbols, coords)
        print(f"{case['name']}: |g|max {np.abs(gradient).max():.2e}")

    mass = np.array([elements.COMMON_ISOTOPE_MASSES[z] for z in mol.atom_charges()])
    result = thermo.harmonic_analysis(mol, hessian, imaginary_freq=False, mass=mass)
    freq = np.asarray(result["freq_wavenumber"])
    assert len(freq) == case["internal"], (case["name"], len(freq))
    print(f"{case['name']}: {freq}")
    return {
        "name": case["name"],
        "atoms": [
            {"z": int(z), "bohr": mol.atom_coord(a).tolist()}
            for a, z in enumerate(mol.atom_charges())
        ],
        "masses": mass.tolist(),
        "gradient_max_abs": float(np.abs(gradient).max()),
        "hessian": flat(hessian).ravel().tolist(),
        "frequencies": freq.tolist(),
    }


def main() -> None:
    ref = molecule_reference()
    doc = {
        "source": (
            "PySCF DF-RHF/cc-pVDZ/cc-pVDZ-JKFIT Hessians and "
            "pyscf.hessian.thermo.harmonic_analysis(imaginary_freq=False) at "
            "pyscf.data.elements.COMMON_ISOTOPE_MASSES"
        ),
        "command": (
            "uv run --group tools python steps/tests/data/frequencies_reference.py"
        ),
        "pyscf": pyscf.__version__,
        "numpy": np.__version__,
        "cases": [run_case(ref, case) for case in CASES],
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
