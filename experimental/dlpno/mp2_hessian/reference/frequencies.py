#!/usr/bin/env python3
"""The harmonic frequencies' goldens (#6118).

Writes `data/frequencies/<name>.json` (or, with `--check`, computes them
again and compares), for h2o and h2o_dimer: the wavenumbers of PySCF's DF-RHF
Hessian, the fitting set's response in full, and of that plus the committed
correlation Hessian `data/hessian/<name>.json`, symmetrized. Both by
`pyscf.hessian.thermo.harmonic_analysis` at the most abundant isotopes'
masses, the translations and rotations projected out. `data/README.md` has
the layout. No Rust of this repository enters.

The SCF is `hessian.py`'s. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python \\
        experimental/dlpno/mp2_hessian/reference/frequencies.py [--check]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mp2" / "reference"))

import common  # noqa: E402
import hessian  # noqa: E402
import numpy as np  # noqa: E402

# --check's bar, cm^-1.
CHECK_TOL = 1e-4
# The DF-RHF Hessian's asymmetry and sum rule, hartree/bohr^2.
GUARD = 1e-7


def frequencies(name: str) -> dict:
    """The golden of `name`."""
    from pyscf.data import elements
    from pyscf.hessian import thermo

    mf = hessian.converge(common.molecule(name))
    method = mf.Hessian()
    method.auxbasis_response = 2
    scf = np.asarray(method.kernel())
    n = 3 * mf.mol.natm
    square = scf.transpose(0, 2, 1, 3).reshape(n, n)
    asymmetry = float(np.abs(square - square.T).max())
    sum_rule = float(np.abs(scf.sum(axis=0)).max())
    assert max(asymmetry, sum_rule) < GUARD, name

    golden = common.load_json(f"hessian/{name}.json", hessian.DATA)
    h = np.array(golden["hessian"])
    h = (h + h.T) / 2
    correlation = h.reshape(-1, 3, mf.mol.natm, 3).transpose(0, 2, 1, 3)
    # The table fb_core's ISOTOPE_MASSES is copied from; `atom_mass_list`
    # without the average gives the mass numbers, 1 and 16.
    masses = np.array(
        [elements.COMMON_ISOTOPE_MASSES[z] for z in mf.mol.atom_charges()]
    )

    def wavenumbers(matrix) -> list[float]:
        results = thermo.harmonic_analysis(
            mf.mol, matrix, imaginary_freq=False, mass=masses
        )
        return [float(w) for w in results["freq_wavenumber"]]

    out = {
        "name": name,
        "masses": [float(m) for m in masses],
        "rhf": wavenumbers(scf),
        "total": wavenumbers(scf + correlation),
    }
    gradient = float(np.abs(mf.nuc_grad_method().kernel()).max())
    print(
        f"{name:10s} DF-RHF asymmetry {asymmetry:.1e}  sum rule {sum_rule:.1e}"
        f"  largest DF-RHF gradient {gradient:.1e}\n"
        f"    rhf   {np.round(out['rhf'], 3)}\n"
        f"    total {np.round(out['total'], 3)}",
        flush=True,
    )
    return out


def check(name: str, got: dict) -> int:
    """`got` against the committed file, at `CHECK_TOL`."""
    want = common.load_json(f"frequencies/{name}.json", hessian.DATA)
    error = max(
        float(np.abs(np.array(got[key]) - want[key]).max()) for key in ("rhf", "total")
    )
    ok = got["masses"] == want["masses"] and error <= CHECK_TOL
    print(f"--check {name:10s} {error:.1e} cm^-1: {'ok' if ok else 'FAIL'}")
    return int(not ok)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare with data/")
    args = parser.parse_args()
    status = 0
    for name in hessian.NAMES:
        got = frequencies(name)
        if args.check:
            status |= check(name, got)
        else:
            common.write_json(f"frequencies/{name}.json", got, hessian.DATA)
    return status


if __name__ == "__main__":
    sys.exit(main())
