"""The DF-MP2 Hessian's references, written to mp2_hessian.json and its .npy
files for the device cases of `[mp2]` with `[hessian]`
(`docs/mp2_hessian.md`, "The bars"). Generated once and committed: no test
recomputes a finite difference.

The installed PySCF has no analytic DF-MP2 gradient or Hessian
(`mp2_gradient_reference.py`), so every reference here is a central
difference of `mp2_hessian_dense.py`'s analytic dense gradient and relaxed
dipole, which that script holds to `mp2_gradient.json` and to its own
analytic Hessian. The cases are `mp2_gradient_reference.CASES`, at their
geometries, bases, charges and frozen counts: the skew water in cc-pVDZ
with every electron and with its core frozen, the skew ammonium cation, and
carbon monoxide in cc-pVTZ with both cores frozen, each over its JKFIT set
for the SCF and the MP2. The SCF is the dense script's `converge`:
`conv_tol` 1e-12 Eh and `conv_tol_grad` 1e-11; its Z-vector and CPHF are
dense solves, so no iterative solver's floor enters. Every displaced SCF
starts from the central density. Geometries are bohr; x = 3 A + k.

Per case the file carries:

- `scf_energy`, `e_corr`, `gradient` (n_atom x 3, hartree/bohr) and
  `dipole` (the relaxed density's, e bohr, about the origin), the central
  point's, by the dense script.
- `hessian_h1`, `hessian_h2`: the central differences of the dense
  gradient at h = 1e-3 and 2e-3 bohr, 3 n_atom rows x of 3 n_atom columns
  y, H[x][y] = (g_y(+h) - g_y(-h)) / 2h, hartree/bohr^2, unsymmetrized.
  `hessian`: their Richardson combination, (4 H(h) - H(2h)) / 3, the
  reference.
- `dipole_derivative_h1`, `dipole_derivative_h2`, `dipole_derivative`: the
  same of the relaxed dipole, 3 n_atom rows x of three components c,
  d mu_c / dx in e, about the xyz frame's origin (electrons -1, nuclei Z):
  a charged molecule's depends on the origin.
- `frequencies`, `intensities`: `pyscf.hessian.thermo.harmonic_analysis`
  (`imaginary_freq=False`, so an imaginary mode is a negative number) of
  the symmetrized `hessian` at `COMMON_ISOTOPE_MASSES`, cm^-1 ascending,
  and each mode's IR intensity K |SUM_x L_qx d mu/dx|^2 in km/mol, L its
  `norm_mode` and K `dipole_derivative_reference.KM_PER_MOL`, 974.88
  (`docs/hessian.md`, "Intensities"). The geometries are not minima, so
  these are the analysis of these Hessians, not spectra.
- On the two waters, `unrelaxed_derivative`: the file of the Richardson
  central difference of the unrelaxed MP2 density correction in the AO
  basis, nao x nao x 3 n_atom, the coordinate last; at each geometry the
  correction is C (P_ij + P_ab) C^T over the active-occupied and virtual
  blocks, the orbitals' response in it, in `mp2_gradient.json`'s
  convention (the correction alone, spin-summed, the tree's AO order and
  normalization, PySCF's element over d_mu d_nu). '<f8', Fortran order.
- `found`: the measured values of the bars below; `bars` at the top holds
  the bars.

Checked before anything is written, each against a bar fixed by analysis:

- `gradient_minus_json`: the dense gradient at the central geometry
  against `mp2_gradient.json`'s Richardson gradient, under 1e-7
  hartree/bohr, that file's bar.
- `unrelaxed_minus_json` (the waters): the central unrelaxed correction
  against `mp2_gradient_<case>_unrelaxed.npy`, under 1e-8: the two SCFs'
  commutators (1e-10, 1e-11) over the HOMO-LUMO gap move the orbitals by
  about 2e-10, times density elements of a few units; it ties the
  derivative file's convention to the gradient's.
- `hessian_plain_gap`: the two plain differences against each other, under
  1e-5 hartree/bohr^2, their second-order truncation (h2^2 - h1^2) |f''''|
  / 6 = 5e-7 |f''''| at a fourth derivative of a few Eh/bohr^4; the
  largest measured, and where (`hessian_plain_gap_at`, [x, y]).
- `asymmetry`: max |H - H^T| of the Richardson Hessian, under 2e-7
  hartree/bohr^2, the gradient's 1e-10 over h, twice for the two elements.
- `sum_rule`: its sum over the displaced atoms per axis,
  max |SUM_A H[3 A + k][y]|, under 2e-7 hartree/bohr^2, the same bound.

Recorded, not gated: `dipole_sum_rule`, the dipole derivative's sum over
the atoms less charge x I (the identity a translation gives), and
`seconds`.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=4 uv run --frozen --group tools python \\
        steps/tests/data/mp2_hessian_reference.py

`--time` instead times one displaced gradient of each case and prints the
set's estimate, `2 x 2 x 3 n_atom` gradients a case.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mp2_gradient_reference as gradient_reference  # noqa: E402
import mp2_hessian_dense as dense  # noqa: E402
import numpy as np  # noqa: E402
import pyscf  # noqa: E402
from pyscf.data import elements  # noqa: E402
from pyscf.hessian import thermo  # noqa: E402

OUT = HERE / "mp2_hessian.json"
CASES = gradient_reference.CASES
STEPS = dense.STEPS  # bohr, (1e-3, 2e-3)
DENSITY_CASES = ("h2o_ccpvdz", "h2o_ccpvdz_fc")
BARS = {
    "gradient_minus_json": 1e-7,  # hartree/bohr, mp2_gradient.json's
    "unrelaxed_minus_json": 1e-8,
    "hessian_plain_gap": 1e-5,  # hartree/bohr^2
    "asymmetry": 2e-7,  # hartree/bohr^2
    "sum_rule": 2e-7,  # hartree/bohr^2
}


def km_per_mol() -> float:
    """`dipole_derivative_reference.KM_PER_MOL`, read from the module after
    numpy is loaded: it pins OMP_NUM_THREADS to 1 at import, which would
    leave BLAS one thread if it ran first."""
    spec = importlib.util.spec_from_file_location(
        "dipole_derivative_reference",
        HERE.parents[2] / "scf/gpu/tests/data/dipole_derivative_reference.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.KM_PER_MOL


KM_PER_MOL = km_per_mol()


def norms(case: dict) -> np.ndarray:
    """Each AO's contraction norm d: a tree function is PySCF's times d."""
    orbital, _, _ = gradient_reference.bases(case)
    contraction = gradient_reference.molecule_reference().contraction_norms
    return np.array([n for s, _ in case["atoms"] for n in contraction(orbital[s])])


def unrelaxed(st: dense.State) -> np.ndarray:
    """The unrelaxed MP2 correction in the AO basis, PySCF's normalization."""
    c = st.c
    ca, cv = c[:, st.a], c[:, st.v]
    return ca @ st.pij @ ca.T + cv @ st.pab @ cv.T


def evaluate(case: dict, atoms: list, dm0, density: bool):
    """The dense gradient (flat), relaxed dipole and, with `density`, the
    unrelaxed correction at `atoms`, from one SCF."""
    st = dense.State(dense.converge(atoms, dm0, case), case["frozen"])
    return (
        dense.state_gradient(st).ravel(),
        dense.state_dipole(st),
        unrelaxed(st) if density else None,
    )


def richardson(fine: np.ndarray, coarse: np.ndarray) -> np.ndarray:
    return (4.0 * fine - coarse) / 3.0


def gradient_json(name: str) -> dict:
    cases = json.loads((HERE / "mp2_gradient.json").read_text())["cases"]
    return next(c for c in cases if c["name"] == name)


def harmonic(mol, hessian: np.ndarray, dmu: np.ndarray) -> tuple[list, list]:
    """Frequencies (cm^-1) and IR intensities (km/mol) of the symmetrized
    Hessian, PySCF's analysis at the most abundant isotopes' masses."""
    natm = mol.natm
    sym = 0.5 * (hessian + hessian.T)
    four = sym.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)
    mass = np.array([elements.COMMON_ISOTOPE_MASSES[z] for z in mol.atom_charges()])
    modes = thermo.harmonic_analysis(mol, four, imaginary_freq=False, mass=mass)
    norm_mode = modes["norm_mode"].reshape(-1, 3 * natm)
    dq = norm_mode @ dmu
    return (
        [float(f) for f in modes["freq_wavenumber"]],
        [float(i) for i in KM_PER_MOL * (dq**2).sum(axis=1)],
    )


def reference(case: dict) -> dict:
    start = time.monotonic()
    name, atoms, frozen = case["name"], case["atoms"], case["frozen"]
    density = name in DENSITY_CASES
    n = 3 * len(atoms)
    mf = dense.converge(atoms, None, case)
    st = dense.State(mf, frozen)
    dm0 = mf.make_rdm1()
    g0 = dense.state_gradient(st)
    mu0 = dense.state_dipole(st)
    json_case = gradient_json(name)
    found = {
        "gradient_minus_json": float(np.abs(g0 - np.array(json_case["gradient"])).max())
    }
    d = norms(case)
    if density:
        stored = np.load(HERE / json_case["unrelaxed"])
        found["unrelaxed_minus_json"] = float(
            np.abs(unrelaxed(st) / np.outer(d, d) - stored).max()
        )

    plain_h, plain_mu, plain_p = [], [], []
    for step in STEPS:
        h = np.zeros((n, n))
        mu = np.zeros((n, 3))
        p = np.zeros((n, mf.mol.nao, mf.mol.nao)) if density else None
        for x in range(n):
            gp, mp, pp = evaluate(case, dense.displaced(atoms, x, step), dm0, density)
            gm, mm, pm = evaluate(case, dense.displaced(atoms, x, -step), dm0, density)
            h[x] = (gp - gm) / (2.0 * step)
            mu[x] = (mp - mm) / (2.0 * step)
            if density:
                p[x] = (pp - pm) / (2.0 * step)
        plain_h.append(h)
        plain_mu.append(mu)
        plain_p.append(p)
    hessian = richardson(*plain_h)
    dmu = richardson(*plain_mu)

    gap = np.abs(plain_h[0] - plain_h[1])
    found["hessian_plain_gap"] = float(gap.max())
    found["hessian_plain_gap_at"] = [
        int(i) for i in np.unravel_index(gap.argmax(), gap.shape)
    ]
    found["asymmetry"] = float(np.abs(hessian - hessian.T).max())
    found["sum_rule"] = float(np.abs(hessian.reshape(-1, 3, n).sum(axis=0)).max())
    found["dipole_sum_rule"] = float(
        np.abs(dmu.reshape(-1, 3, 3).sum(axis=0) - case["charge"] * np.eye(3)).max()
    )
    found["seconds"] = round(time.monotonic() - start, 1)
    print(f"  {name}: {json.dumps(found)}", flush=True)
    for key, bar in BARS.items():
        if key in found:
            assert found[key] < bar, (name, key, found[key], bar)

    frequencies, intensities = harmonic(mf.mol, hessian, dmu)
    print(f"  {name}: frequencies {frequencies}, intensities {intensities}")
    out = {
        "name": name,
        "geometry": case["geometry"],
        "atoms": [{"symbol": s, "coord": list(c)} for s, c in atoms],
        "basis": case["basis"],
        "aux_basis": gradient_reference.BASES[case["basis"]][1],
        "charge": case["charge"],
        "frozen": frozen,
        "nao": int(mf.mol.nao),
        "scf_energy": float(mf.e_tot),
        "e_corr": float(st.e_corr),
        "gradient": g0.tolist(),
        "dipole": mu0.tolist(),
        "hessian": hessian.tolist(),
        "hessian_h1": plain_h[0].tolist(),
        "hessian_h2": plain_h[1].tolist(),
        "dipole_derivative": dmu.tolist(),
        "dipole_derivative_h1": plain_mu[0].tolist(),
        "dipole_derivative_h2": plain_mu[1].tolist(),
        "frequencies": frequencies,
        "intensities": intensities,
        "found": found,
    }
    if density:
        tree = richardson(*plain_p) / np.outer(d, d)[None]
        out["unrelaxed_derivative"] = gradient_reference.save(
            f"mp2_hessian_{name}_unrelaxed_derivative", tree.transpose(1, 2, 0)
        )
    return out


def time_one() -> None:
    """One displaced gradient of each case, and the set's estimate."""
    total = 0.0
    for case in CASES:
        mf = dense.converge(case["atoms"], None, case)
        start = time.monotonic()
        evaluate(
            case,
            dense.displaced(case["atoms"], 0, STEPS[0]),
            mf.make_rdm1(),
            case["name"] in DENSITY_CASES,
        )
        one = time.monotonic() - start
        count = 2 * 2 * 3 * len(case["atoms"])
        total += one * count
        print(f"{case['name']}: one gradient {one:.1f} s, {count} of them")
    print(f"the set ~{total:.0f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--time", action="store_true", help="time and exit")
    args = parser.parse_args()
    if args.time:
        time_one()
        return
    start = time.monotonic()
    cases = [reference(c) for c in CASES]
    document = {
        "pyscf": pyscf.__version__,
        "units": (
            "hartree, bohr, e; hessian rows x and columns y at 3 A + k, "
            "hartree/bohr^2; dipole_derivative rows x, components c, e; "
            "frequencies cm^-1, intensities km/mol"
        ),
        "steps": list(STEPS),
        "conv_tol": dense.CONV_TOL,
        "conv_tol_grad": dense.CONV_TOL_GRAD,
        "km_per_mol": KM_PER_MOL,
        "bars": BARS,
        "command": (
            "OMP_NUM_THREADS=4 uv run --frozen --group tools python "
            "steps/tests/data/mp2_hessian_reference.py"
        ),
        "cases": cases,
    }
    OUT.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {OUT.name}: {time.monotonic() - start:.0f} s")


if __name__ == "__main__":
    main()
