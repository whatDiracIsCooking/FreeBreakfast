#!/usr/bin/env python3
"""Write the coefficient reference `fb_stamps::accd`'s contraction is tested
against.

For each (orbital basis, element) below, the retired Python tool's pipeline
at the `*-acCD-6-6` settings (`accd_method.aux_shells` at threshold 1e-6,
contraction threshold 1e-6, max l 6, unscreened, unpruned) is run
over the element's shells in this tree's own `data/basis/<basis>.json`
(read by `eri_quartet.basis_from_bse`, not PySCF's library copy), with ONE
change to its contraction (`accd_method.contract`, the retired
`tools/atomic_cd/contract.py`): the l block of the metric V is scaled to
unit diagonal before its `eigh`, X = D^-1/2 (D^-1/2 V D^-1/2)^-1/2 in place
of V^-1/2. Any X with X^T V X = 1 gives the same contracted functions, but
near-duplicate pivot exponents push V's condition number to about 1e14, so
the unscaled `eigh` leaves the committed sets' coefficients good to only
about 1e-3 in the Coulomb norm; scaled, the condition number is the unit
diagonal metric's. The scaling is made by wrapping `accd_method._inverse_sqrt`,
so the rest of the method is as the Python tool had it.

Each contracted function's coefficients are then signed so their
largest-magnitude entry is positive (the first such on a tie), the
convention `fb_stamps::accd::contracted_shells` fixes. BLAS and OpenMP are
pinned to one thread, whatever the caller's `OMP_NUM_THREADS`, and nothing
run-dependent (date, host) is written, so a rerun regenerates the file byte
for byte.

    uv run --group tools python -m tools.emit.accd_contraction_reference

from the repo root writes stamps/tests/data/accd_contraction.json. Re-run it
to regenerate; the file is never hand-edited.
"""

from __future__ import annotations

import os

# Before numpy loads its BLAS: one thread, so every reduction runs in one
# order and the output is reproducible bit for bit.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import json  # noqa: E402
import pathlib  # noqa: E402

import numpy  # noqa: E402
import pyscf  # noqa: E402

from tools.atomic_cd import eri_quartet  # noqa: E402
from tools.emit import accd_method  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASES = ["cc-pVTZ", "aug-cc-pVTZ", "def2-TZVP"]
ELEMENTS = ["C", "Fe", "Zn"]
THRESHOLD = 1e-6
CONTRACTION_THRESHOLD = 1e-6
MAX_L = 6
OUT = ROOT / "stamps" / "tests" / "data" / "accd_contraction.json"
COMMAND = "uv run --group tools python -m tools.emit.accd_contraction_reference"

_unscaled_inverse_sqrt = accd_method._inverse_sqrt


def _scaled_inverse_sqrt(v: numpy.ndarray) -> numpy.ndarray:
    """X = D^-1/2 S^-1/2, S = D^-1/2 V D^-1/2 the unit-diagonal metric:
    X^T V X = 1, as V^-1/2 is, at S's conditioning rather than V's."""
    d = 1.0 / numpy.sqrt(numpy.diag(v))
    return d[:, None] * _unscaled_inverse_sqrt(d[:, None] * v * d[None, :])


def _signed(row: tuple[float, ...]) -> list[float]:
    """`row` with its largest-magnitude entry (the first such) positive."""
    top = max(range(len(row)), key=lambda k: (abs(row[k]), -k))
    sign = -1.0 if row[top] < 0.0 else 1.0
    return [sign * c for c in row]


def main() -> None:
    accd_method._inverse_sqrt = _scaled_inverse_sqrt
    cases = []
    for basis in BASES:
        document = json.loads((ROOT / "data" / "basis" / f"{basis}.json").read_text())
        for element in ELEMENTS:
            shells, _counts = accd_method.aux_shells(
                element,
                eri_quartet.basis_from_bse(document, element),
                THRESHOLD,
                MAX_L,
                contract_threshold=CONTRACTION_THRESHOLD,
            )
            by_l = []
            for ell in sorted(shells):
                (shell,) = shells[ell]
                by_l.append(
                    {
                        "l": ell,
                        "exponents": [repr(e) for e in shell.exponents],
                        "coefficients": [
                            [repr(c) for c in _signed(row)]
                            for row in shell.coefficients
                        ],
                    }
                )
            cases.append({"basis": basis, "element": element, "by_l": by_l})
            count = sum(len(b["coefficients"]) for b in by_l)
            print(f"{basis} {element}: {count} shells")
    doc = {
        "description": "tools/atomic_cd's SVD-contracted acCD shells per l, with the "
        "metric scaled to unit diagonal before its eigh, over data/basis/ sets",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": numpy.__version__,
            "command": COMMAND,
        },
        "threshold": THRESHOLD,
        "contraction_threshold": CONTRACTION_THRESHOLD,
        "max_l": MAX_L,
        "cases": cases,
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
