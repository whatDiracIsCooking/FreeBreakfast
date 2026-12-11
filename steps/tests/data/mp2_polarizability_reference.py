"""The DF-MP2 static polarizability's references, written to
mp2_polarizability.json for `tests/device/mp2_hessian_device.rs`
(`docs/mp2_hessian.md`, "The polarizability", "The bars"). Generated once
and committed: no test recomputes a finite field.

PySCF has no DF-MP2 polarizability (`pyscf.prop.polarizability` is the
SCF's), so the reference is a finite field of PySCF's DF-MP2 relaxed
dipole: at each uniform field F (h += F . r, the origin at zero) the
DF-RHF over cc-pVDZ-JKFIT, `DFRMP2`'s relaxed density over the same fit
(`multipoles_mp2_reference.py`'s, its CPHF at `cphf_tol` 1e-12 with the
Krylov floor lowered), and its dipole about the origin, electrons -1 and
nuclei Z. The cases are `mp2_gradient_reference.CASES`' two waters, the
skew water in cc-pVDZ with every electron correlated and with oxygen's 1s
frozen, over the tree's basis documents. Every field's SCF starts from the
zero field's density, at `conv_tol` 1e-12 Eh and `conv_tol_grad` 1e-11.

    alpha_cd = d mu_c / d F_d = -d^2 E / dF_c dF_d,      bohr^3

Per case the file carries `dipole`, the zero field's relaxed dipole (e
bohr), `polarizability_h1` and `polarizability_h2`, the central
differences at F = 1e-3 and 2e-3 a.u., rows c of columns d, unsymmetrized,
and `polarizability`, their Richardson combination (4 a(h) - a(2h)) / 3,
the reference; `found` the measured values of the guards, and
`plain_gap`, the two plain differences' largest gap, recorded: it is
gamma (4 - 1) h^2 / 6 for a second hyperpolarizability gamma, the
truncation the Richardson step removes (9.2e-5 bohr^3 on these waters,
gamma about 185 a.u.).

**The guards**, asserted before the file is written, each against a bar
fixed by analysis:

- `dipole_minus_json`: the zero field's dipole against
  `mp2_gradient.json`'s `dipole.relaxed`, under 1e-9 e bohr (as
  `multipoles_mp2_reference.py` holds its own): the same density.
- `richardson_gap`: the reference against the same Richardson step one
  field down, over 5e-4 and 1e-3 a.u., under 1e-7 bohr^3: the residual
  truncation, the fifth-order term at h^4 (1e-12 at h = 1e-3) times a
  coefficient of the hyperpolarizabilities' order, sixteen times smaller
  one field down, so the gap measures it; and the noise below, doubled at
  the smaller field.
- `asymmetry`: max |a - a^T| of the Richardson reference, under 1e-7
  bohr^3: each element is (4/3) (mu(h) - mu(-h)) / 2h less a sixth of the
  same at 2h, so a dipole off by delta at each field moves it by about
  (4/3 + 1/12) delta / h ~ 1.4e3 delta; the SCF at a gradient of 1e-11 and
  the CPHF at 1e-12 hold delta to about 1e-11 through dipole integrals of
  a few bohr over the gap, 1.4e-8, under the bar by a factor of seven. The
  Richardson residual, the fifth-order term at h^4 = 1e-12 times a
  coefficient of the hyperpolarizabilities' order, is under it too.

The reference's error is therefore under 1e-7 bohr^3 an element, and the
device case holds its polarizability to 1e-6 (`docs/mp2_hessian.md`,
"The bars").

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=4 uv run --frozen --group tools python \\
        steps/tests/data/mp2_polarizability_reference.py
"""

from __future__ import annotations

import functools
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pyscf
from pyscf import lib
from pyscf.mp import dfmp2_native

HERE = Path(__file__).resolve().parent
OUT = HERE / "mp2_polarizability.json"
COMMAND = (
    "OMP_NUM_THREADS=4 uv run --frozen --group tools python "
    "steps/tests/data/mp2_polarizability_reference.py"
)
NAMES = ("h2o_ccpvdz", "h2o_ccpvdz_fc")
FIELDS = (1e-3, 2e-3)  # a.u.
# One field down, for `richardson_gap`.
FINE = 5e-4
CONV_TOL_GRAD = 1e-11
BARS = {"dipole_minus_json": 1e-9, "richardson_gap": 1e-7, "asymmetry": 1e-7}


def module(name: str, path: Path):
    """The script at `path`, as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


gradient = module("mp2_gradient_reference", HERE / "mp2_gradient_reference.py")
gradient.CONV_TOL_GRAD = CONV_TOL_GRAD


def relaxed_dipole(case: dict, dm0, field) -> tuple[np.ndarray, np.ndarray]:
    """The DF-MP2 relaxed dipole about the origin in `field`, and the
    SCF's density."""
    mf, pt = gradient.solve(case, case["atoms"], dm0, field)
    _, aux, _ = gradient.bases(case)
    native = dfmp2_native.DFRMP2(mf, frozen=case["frozen"] or None, auxbasis=aux)
    native.verbose = 0
    native.cphf_tol = gradient.CPHF_TOL
    native.kernel()
    assert abs(native.e_corr - pt.e_corr) < 1e-10, "one fit, one energy"
    krylov = lib.krylov
    lib.krylov = functools.partial(krylov, lindep=gradient.KRYLOV_LINDEP)
    try:
        dm = native.make_rdm1(relaxed=True, ao_repr=True)
    finally:
        lib.krylov = krylov
    mol = mf.mol
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r = mol.intor_symmetric("int1e_r", comp=3)
    nuclear = np.einsum("a,ak->k", mol.atom_charges(), mol.atom_coords())
    return nuclear - np.einsum("kmn,nm->k", r, dm), mf.make_rdm1()


def reference(case: dict) -> dict:
    start = time.perf_counter()
    mu0, dm0 = relaxed_dipole(case, None, None)
    stored = json.loads((HERE / "mp2_gradient.json").read_text())
    stored = next(c for c in stored["cases"] if c["name"] == case["name"])
    found = {
        "dipole_minus_json": float(
            np.abs(mu0 - np.asarray(stored["dipole"]["relaxed"])).max()
        )
    }
    plain = []
    for h in (FINE, *FIELDS):
        alpha = np.zeros((3, 3))
        for d in range(3):
            field = np.zeros(3)
            field[d] = h
            plus, _ = relaxed_dipole(case, dm0, field)
            minus, _ = relaxed_dipole(case, dm0, -field)
            alpha[:, d] = (plus - minus) / (2.0 * h)
        plain.append(alpha)
    fine, plain = plain[0], plain[1:]
    alpha = gradient.richardson(plain[0], plain[1])
    found["richardson_gap"] = float(
        np.abs(gradient.richardson(fine, plain[0]) - alpha).max()
    )
    found["plain_gap"] = float(np.abs(plain[0] - plain[1]).max())
    found["asymmetry"] = float(np.abs(alpha - alpha.T).max())
    seconds = time.perf_counter() - start
    print(
        f"{case['name']}: alpha diagonal {np.diag(alpha)}, found {found}, "
        f"{seconds:.1f} s"
    )
    for key, bar in BARS.items():
        assert found[key] < bar, f"{case['name']}: {key} {found[key]:.2e} >= {bar}"
    _, _, aux_name = gradient.bases(case)
    return {
        "name": case["name"],
        "basis": case["basis"],
        "aux_basis": aux_name,
        "frozen": case["frozen"],
        "atoms": [[s, list(r)] for s, r in case["atoms"]],
        "dipole": mu0.tolist(),
        "polarizability_h1": plain[0].tolist(),
        "polarizability_h2": plain[1].tolist(),
        "polarizability": alpha.tolist(),
        "found": found,
        "seconds": seconds,
    }


def main() -> None:
    cases = [
        reference(next(c for c in gradient.CASES if c["name"] == name))
        for name in NAMES
    ]
    out = {
        "description": "The DF-MP2 static polarizability of the skew water, "
        "alpha_cd = d mu_c / d F_d in bohr^3 (rows c, columns d), by a Richardson "
        "central difference over uniform fields of 1e-3 and 2e-3 a.u. of PySCF's "
        "DF-MP2 relaxed dipole (DF-RHF at conv_tol 1e-12, conv_tol_grad 1e-11, "
        "DFRMP2's relaxed density over the SCF's fit, cphf_tol 1e-12), over this "
        "tree's data/basis and data/aux_basis files",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "threads": lib.num_threads(),
            "command": COMMAND,
        },
        "fields": list(FIELDS),
        "bars": BARS,
        "cases": cases,
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
