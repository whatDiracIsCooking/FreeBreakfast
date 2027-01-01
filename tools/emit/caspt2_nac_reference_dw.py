#!/usr/bin/env python3
"""Write mrpt/gpu/tests/data/caspt2_nac_dw/: the CASPT2 derivative
coupling's references, their second set (docs/caspt2_gradient.md, "The
coupling"): `heff_coupling`, h_PQ, and `rotation_coupling`, (U^T dU)_IJ, by
five-point differences of this tree's own `[caspt2]` H_eff and U, one file
a case (`CASES`), every pair of its three states:

- `h2co_skew_ccpvdz_sa3_dw_xms`: XMS over the skew H2CO's SA-3 CAS(4,3) at
  `dynamic_weights_beta = 3`, cc-pVDZ over cc-pVDZ-JKFIT;
- `h2co_skew_ccpvdz_sa3_xdw`: its XDW at `zeta = 50`, equal weights;
- `h2co_skew_ccpvdz_sa3_dw_xdw`: that XDW at `dynamic_weights_beta = 3`;
- `h2co_skew_ccpvdz_sa3_rms`: its RMS at equal weights;
- `h2o_skew_cation_ccpvdz_sa3_xms`: XMS over the skew water cation's SA-3
  CAS(5,4) of doublets, cc-pVDZ over cc-pVDZ-JKFIT, at equal weights.

All all-electron at `shift = 0.2`: unshifted, the H2CO's third rotated
state has a Si denominator near zero. The geometries, the spaces, the
weights, the shift and the convergence are those of `sa3_dynamic`,
`sa3_equal` and, but for its basis, `doublet_sa3` of
`mrpt/gpu/tests/common/caspt2_point.rs`.

The definitions, the signs and their refusal, the stencil, the bars, the
noise and the files' schema are the first set's,
`tools/emit/caspt2_nac_reference.py`, whose functions these are. Of this
set alone:

- **Under dynamic weights** each point's weights are its own converged
  ones, so both derivatives carry the weights' response.
- **XDW's and RMS's U is XMS's**: the three share the average's Fock, so
  `xdw`'s and `rms`'s `rotation_coupling` is the first set's within the
  bars and `dw_xdw`'s is `dw_xms`'s; H_eff, each rotated state over its own
  Fock, is not.
- **The doublets' first state couples to neither other.** A triatomic is
  planar at every displacement and that state is of the other reflection,
  so its two pairs are zero and the pair (1, 2) is the case's.
- **The doublets are cc-pVDZ's, at half the step** (`step`, 1.25e-3 bohr).
  In STO-3G, `doublet_sa3`'s basis, H_eff and U are too anharmonic along
  the oxygen's x: U^T dU's two steps disagree by 3e-2 at 2.5e-3 bohr, and
  a step fine enough for that is too fine for the noise's bound.
- **Their displaced points start from R0's converged CASSCF** (`from_r0`:
  `input` and `[casscf] start = "input"` beside the file's `config`): in
  STO-3G an SCF's start 0.01 bohr away reaches another solution. The rigid
  translations keep their own SCF's start, so that the noise is over
  independent starts.
- **The CASSCF's solution is R0's at every point of every case**: the
  least singular value of the active space's overlap with R0's, in R0's
  metric, is over `caspt2_gradient_reference_dw.OVERLAP`, or the tool
  stops.

Built and run as the first set, on one card under its lock:

    cmake --preset cuda && cmake --build build-cuda
    FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \\
        --target-dir target/cuda -p fb-steps --bin fbf
    bash -c '. devtools/lib.sh && with_gpu_card cuda \\
        env OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/caspt2_nac_reference_dw.py \\
        --binary target/cuda/release/fbf'

with the first set's `--case`, `--runs`, `--seconds`, `--time`, `--check`
and `--out`. Re-run it to regenerate; the files are never hand-edited.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import caspt2_nac_reference as first
from caspt2_gradient_reference_dw import OVERLAP
from caspt2_nac_reference import carried_atoms, differences, parser
from dw_qd_nevpt2_derivative_reference import MRPT

COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/caspt2_nac_reference_dw.py --binary target/cuda/release/fbf"
)
OUT = MRPT / "caspt2_nac_dw"
SHIFT = "shift = 0.2\n"


def cation_atoms() -> list:
    """The skew water cation of `qd_nevpt2/qd_nevpt2_open_shell.json`,
    (symbol, bohr)."""
    document = json.loads((MRPT / "qd_nevpt2/qd_nevpt2_open_shell.json").read_text())
    (case,) = [c for c in document["cases"] if c["name"] == "h2o_skew_cation_sto3g_sa3"]
    return [(symbol, tuple(position)) for symbol, position in case["atoms_bohr"]]


def h2co(suffix: str, casscf: str, caspt2: str) -> dict:
    """A case of the skew H2CO's SA-3."""
    return {
        "name": f"h2co_skew_ccpvdz_sa3_{suffix}",
        "atoms": carried_atoms("h2co_skew_ccpvdz_sa3"),
        "charge": 0,
        "multiplicity": 1,
        "basis": ("cc-pvdz", "cc-pVDZ.json"),
        "aux_basis": "cc-pvdz-jkfit",
        "ncas": 3,
        "nelecas": 4,
        "nroots": 3,
        "casscf": casscf,
        "caspt2": caspt2 + SHIFT,
    }


# The first set's case keys; `step` (bohr) where it is not its STEP, and
# `from_r0` where the displaced points' CASSCF starts from R0's.
CASES = [
    h2co("dw_xms", "dynamic_weights_beta = 3.0\n", 'multistate = "xms"\n'),
    h2co("xdw", "", 'multistate = "xdw"\nzeta = 50.0\n'),
    h2co(
        "dw_xdw",
        "dynamic_weights_beta = 3.0\n",
        'multistate = "xdw"\nzeta = 50.0\n',
    ),
    h2co("rms", "", 'multistate = "rms"\n'),
    {
        "name": "h2o_skew_cation_ccpvdz_sa3_xms",
        "atoms": cation_atoms(),
        "charge": 1,
        "multiplicity": 2,
        "basis": ("cc-pvdz", "cc-pVDZ.json"),
        "aux_basis": "cc-pvdz-jkfit",
        "ncas": 4,
        "nelecas": 5,
        "nroots": 3,
        "casscf": "",
        "caspt2": 'multistate = "xms"\n' + SHIFT,
        "step": 1.25e-3,
        "from_r0": True,
    },
]


class Runs(first.Runs):
    """The first set's runs, a `from_r0` case's displaced points started
    from its R0's CASSCF, and every point's CASSCF held to R0's solution."""

    def run(self, where: pathlib.Path, config: str, xyz: str) -> dict:
        (case,) = [c for c in CASES if c["name"] == where.parent.name]
        own = where.name == "r0" or where.name.startswith("translated")
        if case.get("from_r0") and not own:
            table = "[casscf]\n"
            assert config.count(table) == 1, where
            config = 'input = "../r0/fbf_output"\n' + config.replace(
                table, f'{table}start = "input"\n'
            )
        return super().run(where, config, xyz)

    def point(self, case: dict, label: str, atoms: list) -> dict:
        found = super().point(case, label, atoms)
        r0 = self.root / case["name"] / "r0" / "fbf_output" / "casscf_orbitals.npy"
        active = slice(found["ncore"], found["ncore"] + case["ncas"])
        # C0^T (C0 C0^T)^-1 is C0's inverse.
        overlap = numpy.linalg.solve(numpy.load(r0), found["mo"])[active, active]
        least = float(numpy.linalg.svd(overlap, compute_uv=False).min())
        if least < OVERLAP:
            raise SystemExit(
                f"{case['name']} {label}: another CASSCF solution than R0's, their "
                f"active spaces' overlap {least:.3f}, the least allowed {OVERLAP}"
            )
        return found


def main() -> None:
    command_line = parser(CASES, __doc__.split("\n")[0])
    args = command_line.parse_args()
    if args.seconds is not None and args.runs is None:
        command_line.error("--seconds needs --runs, where the finished runs are kept")
    began, seconds, step = time.monotonic(), args.seconds, first.STEP
    # `differences` makes its runs by this name.
    first.Runs = Runs
    for case in CASES:
        if args.case not in (None, case["name"]):
            continue
        # The first set's functions read their step there.
        first.STEP = case.get("step", step)
        if seconds is not None:
            args.seconds = seconds - (time.monotonic() - began)
        differences(args, [case], args.out or OUT, COMMAND)


if __name__ == "__main__":
    main()
