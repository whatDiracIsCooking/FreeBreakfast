#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/dw_qd_nevpt2/dw_casscf_root_gradients.json:
each dynamically weighted CASSCF root's d . grad E_s along the committed
displacement of `dw_qd_nevpt2.json`, the reference of the CASSCF Hessian's
steps beside a QD `[nevpt2]` at dynamic weights (#4229;
docs/casscf_hessian.md, "Dynamic weights"): dE_s/dx = E_s^(x) + g_s .
lambda^x through the CP columns, against a central difference of the
converged roots' energies.

**Its points are `dw_qd_nevpt2.json`'s** (`dw_qd_nevpt2_derivative_reference.py`):
the skew H2CO SA-3, CAS(4,3), cc-pVDZ over cc-pVDZ-JKFIT, at beta = 3 and
10, every point's CASSCF converged to ||g|| < 1e-10 by this tree's own
binary, unscreened, at R0 + k h d for k = -4, -2, -1, 1, 2, 4, h = 2.5e-4
bohr, each root matched to R0's by its CI overlap (a swap refused, the
worst |S_II| recorded there). The energies need no gauge: a root's energy
is even in its CI phase and its orbitals' signs, and the roots are in
R0's order by that match. So nothing is re-run here: the differences are
taken of the committed energies, by that script's own `stencil` (its
five-point value at h, three-point at h and five-point at 2h, and the
estimate |five(h) - five(2h)| + NOISE / h), imported, not copied, and a
value whose estimate passes ERROR_BAR is refused.

    uv run --frozen --group tools python tools/emit/dw_casscf_root_gradient_reference.py

Re-run it to regenerate; the file is never hand-edited. It is a pure
function of `dw_qd_nevpt2.json`, so a rerun is byte for byte the same.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dw_qd_nevpt2_derivative_reference as derivative  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "dw_qd_nevpt2"
SOURCE = DATA / "dw_qd_nevpt2.json"
OUT = DATA / "dw_casscf_root_gradients.json"
COMMAND = (
    "uv run --frozen --group tools python "
    "tools/emit/dw_casscf_root_gradient_reference.py"
)


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    source = json.loads(SOURCE.read_text())
    if source["step"] != derivative.STEP or source["noise"] != derivative.NOISE:
        raise SystemExit("the source's step or noise is not its generator's")
    cases = []
    for case in source["cases"]:
        series = {p["k"]: p["casscf_energies"] for p in case["displaced"]}
        roots = len(case["casscf_energies"])
        gradients = []
        for s in range(roots):
            five, three, coarse, estimate = derivative.stencil(
                {k: energies[s] for k, energies in series.items()}
            )
            if estimate > source["error_bar"]:
                raise SystemExit(
                    f"beta {case['beta']} root {s}: estimate {estimate:.2e} over "
                    f"{source['error_bar']:.0e}"
                )
            gradients.append(derivative.record(five, three, coarse, estimate, root=s))
        cases.append(
            {
                "beta": case["beta"],
                "casscf_energies": case["casscf_energies"],
                "weights": case["weights"],
                "root_match": min(p["root_match"] for p in case["displaced"]),
                "gradient": gradients,
            }
        )
        print(
            f"beta {case['beta']}: d . grad E_s "
            f"{[g['directional'] for g in gradients]}, estimates "
            f"{[g['error_estimate'] for g in gradients]}"
        )
    out = {
        "description": (
            "Each dynamically weighted CASSCF root's d . grad E_s, the five-point "
            "central difference at h of dw_qd_nevpt2.json's converged root energies "
            "along its displacement, with its three-point value, its five-point "
            "value at 2h and the error estimate |five(h) - five(2h)| + noise / h. "
            "Hartree, bohr"
        ),
        "name": source["molecule"],
        "atoms": [{"symbol": a, "coord": r} for a, r in source["atoms"]],
        "charge": 0,
        "multiplicity": 1,
        "basis": source["basis"],
        "aux_basis": source["aux_basis"],
        "ncas": source["ncas"],
        "nelecas": source["nelecas"],
        "nroots": source["nroots"],
        "direction": source["direction"],
        "step": source["step"],
        "noise": source["noise"],
        "error_bar": source["error_bar"],
        "source": SOURCE.relative_to(ROOT).as_posix(),
        "cases": cases,
        "provenance": {
            "command": COMMAND,
            "source_revision": git("log", "-1", "--format=%h", "--", str(SOURCE)),
        },
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
