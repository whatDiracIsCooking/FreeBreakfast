"""The DF-CCSD Hessian's end-to-end references, written to
`ccsd_hessian.json` and its `.npy` files for the device cases of `[ccsd]`
with `[hessian]` (`docs/ccsd_hessian.md`, "The bars"). Generated once and
committed: no test recomputes a finite difference.

PySCF has no DF-CCSD gradient or Hessian, so the reference is a Richardson
central difference of `ccsd_hessian_dense.py`'s dense analytic gradient
(`ccsd_gradient_dense.py`'s, at that script's tolerances: the SCF at
`conv_tol` 1e-12 Eh and `conv_tol_grad` 1e-11, the amplitudes and Λ to an
update of 1e-12, the Z-vector a dense solve), every displaced SCF started
from the central density. The cases, each over cc-pVDZ / cc-pVDZ-JKFIT in
the tree's own documents:

- `h2o_ccpvdz`, `h2o_ccpvdz_fc`: the dense script's skew water
  (`experimental/ccsd/water_skew.xyz`), every electron and the oxygen 1s
  frozen;
- `nh4_ccpvdz`: `fb-cc`'s fixture `ccsd_nh4_ccpvdz`, the ammonium cation
  of `steps/tests/data/runs/nh4_ccpvdz.xyz`, every electron.

Per case the file carries, hartree and bohr, x = 3 A + k:

- `energy`, `gradient` (n_atom x 3): the dense script's at the central
  geometry;
- `hessian_h1`, `hessian_h2`: the central differences of the gradient at
  h = 1e-3 and 2e-3 bohr, rows x the displaced coordinate, columns y,
  unsymmetrized; `hessian`, their Richardson combination
  (4 H(h) - H(2h)) / 3: the reference;
- `explicit`, `amplitudes`, `response`: the dense script's three parts
  (`analytic`), the page's split, `amplitudes` with Q in it; `quadratic`,
  Q = t^x . L_tt . t^y alone;
- `frequencies`: `mp2_hessian_reference.harmonic` of the symmetrized
  `hessian` (PySCF's `harmonic_analysis` at `COMMON_ISOTOPE_MASSES`,
  cm^-1 ascending, an imaginary mode negative); the geometries are not
  minima, so these are the analysis of these Hessians, not spectra;
- the waters' `first_order_amplitudes`: the file of the dense t^x of
  every coordinate, `analytic(pt)["firsts"][x].t`, (o v + o^2 v^2) x
  3 n_atom, '<f8' Fortran order, so coordinate x's column is contiguous:
  t1 [i, a] then t2 [i, j, a, b], each row-major over the active
  orbitals, the tree's layout;
- `found`: the measured values of the bars below.

Checked before anything is written, each against `bars`:

- `plain_apart`: the two plain differences, under 1e-5 hartree/bohr^2,
  their second-order truncation (h2^2 - h1^2) / 6 = 5e-7 bohr^2 times the
  gradient's third derivative, at one of 20 Eh/bohr^3;
- `hessian_minus_analytic`: the Richardson Hessian against the sum of the
  dense parts, under 1e-7 hartree/bohr^2, the dense gradient's 1e-10 over
  h (#4900's bar);
- `asymmetry`, `sum_rule`: the Richardson Hessian's largest asymmetry and
  sum over the atoms per axis, under 1e-8, the difference's noise;
- `amplitudes_minus_fd` (the waters): each t^x against the central
  difference of the amplitudes converged at `h +- eps h^x`, `B +- eps B^x`
  in the unperturbed orbitals (`ccsd_hessian_dense.amplitude_difference`,
  eps = 1e-5), under 1e-7.

`inputs` lists the files the numbers come from, this script first, and
their FNV-1a hash (`rhf_cubic_reference.fnv1a64`);
`tests/host/ccsd_hessian_reference_host.rs` fails on any of them edited,
naming `command`.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=10 uv run --frozen --group tools python \\
        steps/tests/data/ccsd_hessian_reference.py

each case's `found` records its seconds; `--time` times one dense gradient
of each case and prints the differences' estimate.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools" / "emit"))

import ccsd_gradient_dense as cg  # noqa: E402
import ccsd_hessian_dense as hd  # noqa: E402
import mp2_hessian_dense as mh  # noqa: E402
import numpy as np  # noqa: E402
import pyscf  # noqa: E402
from mp2_hessian_reference import harmonic  # noqa: E402

# Last: the module sets OMP_NUM_THREADS=1 for its own runs, which binds
# nothing once numpy's BLAS and PySCF's OpenMP have started.
from rhf_cubic_reference import ANGSTROM_PER_BOHR, fnv1a64, git  # noqa: E402

OUT = HERE / "ccsd_hessian.json"
COMMAND = (
    "OMP_NUM_THREADS=10 uv run --frozen --group tools python "
    "steps/tests/data/ccsd_hessian_reference.py"
)
STEPS = hd.STEPS  # bohr
BARS = {
    "plain_apart": 1e-5,
    "hessian_minus_analytic": hd.HESSIAN_BAR,
    "asymmetry": 1e-8,
    "sum_rule": 1e-8,
    "amplitudes_minus_fd": hd.AMPLITUDE_BAR,
}
WATER_XYZ = "experimental/ccsd/water_skew.xyz"
NH4_XYZ = "steps/tests/data/runs/nh4_ccpvdz.xyz"


def read_xyz(path: str) -> list:
    """The atoms of an xyz file in Angstrom, in bohr at CODATA 2018."""
    lines = (ROOT / path).read_text().splitlines()[2:]
    return [
        (s, tuple(float(x) / ANGSTROM_PER_BOHR for x in xyz))
        for s, *xyz in map(str.split, lines)
        if s
    ]


# (name, xyz, atoms, charge, frozen, whether t^x is written)
CASES = [
    ("h2o_ccpvdz", WATER_XYZ, hd.ATOMS, 0, 0, True),
    ("h2o_ccpvdz_fc", WATER_XYZ, hd.ATOMS, 0, 1, True),
    ("nh4_ccpvdz", NH4_XYZ, read_xyz(NH4_XYZ), 1, 0, False),
]
# What computes the numbers, hashed in this order.
INPUTS = [
    "steps/tests/data/ccsd_hessian_reference.py",
    "steps/tests/data/ccsd_hessian_dense.py",
    "steps/tests/data/ccsd_gradient_dense.py",
    "steps/tests/data/mp2_hessian_dense.py",
    "data/basis/cc-pVDZ.json",
    "data/aux_basis/cc-pVDZ-JKFIT.json",
    WATER_XYZ,
    NH4_XYZ,
]


def converge(atoms: list, charge: int, dm0=None):
    """The dense scripts' DF-RHF at `atoms` (bohr) in cc-pVDZ /
    cc-pVDZ-JKFIT at `charge`."""
    return mh.converge(atoms, dm0, {"basis": "cc-pvdz", "charge": charge})


def gradient(atoms: list, charge: int, frozen: int, dm0) -> np.ndarray:
    """`ccsd_hessian_dense.gradient` at `charge`."""
    pt = hd.Point(converge(atoms, charge, dm0), frozen)
    return cg.gradient_terms(pt.sy, pt.rs)[1]


def reference(name, xyz, atoms, charge, frozen, amplitudes) -> tuple[dict, dict]:
    """The case's document and its found values."""
    start = time.monotonic()
    n = 3 * len(atoms)
    mf = converge(atoms, charge)
    dm0 = mf.make_rdm1()
    pt = hd.Point(mf, frozen)
    g0 = cg.gradient_terms(pt.sy, pt.rs)[1]
    out = hd.analytic(pt)
    analytic = out["total"]
    plain = []
    for step in STEPS:
        h = np.zeros((n, n))
        for x in range(n):
            plus = gradient(hd.displaced(atoms, x, step), charge, frozen, dm0)
            minus = gradient(hd.displaced(atoms, x, -step), charge, frozen, dm0)
            h[x] = (plus - minus).ravel() / (2.0 * step)
        plain.append(h)
    hessian = (4.0 * plain[0] - plain[1]) / 3.0
    found = {
        "plain_apart": float(np.abs(plain[0] - plain[1]).max()),
        "hessian_minus_analytic": float(np.abs(hessian - analytic).max()),
        "asymmetry": float(np.abs(hessian - hessian.T).max()),
        "sum_rule": float(np.abs(hessian.reshape(-1, 3, n).sum(axis=0)).max()),
    }
    firsts = out["firsts"]
    if amplitudes:
        found["amplitudes_minus_fd"] = max(
            hd.amplitude_difference(pt, f) for f in firsts
        )
    found["seconds"] = round(time.monotonic() - start, 1)
    print(f"{name}: {json.dumps(found)}", flush=True)
    for key, bar in BARS.items():
        if key in found:
            assert found[key] < bar, (name, key, found[key], bar)
    frequencies, _ = harmonic(mf.mol, hessian, np.zeros((n, 3)))  # no dipole yet
    na, nv = pt.shape1
    case = {
        "name": name,
        "xyz": xyz,
        "atoms": [[s, list(c)] for s, c in atoms],
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "charge": charge,
        "frozen": frozen,
        "n_mo": pt.sy.n,
        "n_occ": pt.sy.nocc,
        "n_act": na,
        "n_vir": nv,
        "n_aux": int(pt.sy.b.shape[0]),
        "energy": pt.energy(),
        "gradient": g0.tolist(),
        "hessian": hessian.tolist(),
        "hessian_h1": plain[0].tolist(),
        "hessian_h2": plain[1].tolist(),
        "explicit": out["explicit"].tolist(),
        "amplitudes": (out["amplitudes"] + out["quadratic"]).tolist(),
        "quadratic": out["quadratic"].tolist(),
        "response": out["response"].tolist(),
        "frequencies": frequencies,
        "found": found,
    }
    if amplitudes:
        file = f"ccsd_hessian_{name}_first_order_amplitudes.npy"
        tx = np.stack([f.t for f in firsts], axis=1)
        np.save(HERE / file, np.asfortranarray(tx, dtype="<f8"), allow_pickle=False)
        case["first_order_amplitudes"] = file
    return case


def time_one() -> None:
    total = 0.0
    for name, _, atoms, charge, frozen, _ in CASES:
        mf = converge(atoms, charge)
        start = time.monotonic()
        gradient(hd.displaced(atoms, 0, STEPS[0]), charge, frozen, mf.make_rdm1())
        one = time.monotonic() - start
        count = 2 * len(STEPS) * 3 * len(atoms)
        total += one * count
        print(f"{name}: one gradient {one:.1f} s, {count} of them", flush=True)
    print(f"the differences ~{total:.0f} s, beside one analytic Hessian a case")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--time", action="store_true", help="time and exit")
    args = parser.parse_args()
    if args.time:
        time_one()
        return
    start = time.monotonic()
    print(f"{pyscf.lib.num_threads()} threads", flush=True)
    cases = [reference(*case) for case in CASES]
    document = {
        "generator": "steps/tests/data/ccsd_hessian_reference.py",
        "command": COMMAND,
        "revision": git("rev-parse", "--short=12", "HEAD"),
        "date": datetime.date.today().isoformat(),
        "pyscf": pyscf.__version__,
        "threads": pyscf.lib.num_threads(),
        "inputs": {
            "files": INPUTS,
            "hash": fnv1a64([(ROOT / f).read_bytes() for f in INPUTS]),
        },
        "units": "hartree, bohr; hessian rows x and columns y at 3 A + k; cm^-1",
        "steps": list(STEPS),
        "tolerance": hd.TOLERANCE,
        "bars": BARS,
        "cases": cases,
    }
    OUT.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {OUT.name}: {time.monotonic() - start:.0f} s")


if __name__ == "__main__":
    main()
