"""The DF-CCSD Hessian's end-to-end references, written to
`ccsd_hessian.json` and its `.npy` files for the device cases of `[ccsd]`
with `[hessian]` (`docs/ccsd_hessian.md`, "The bars"). Generated once and
committed: no test recomputes a finite difference.

PySCF has no DF-CCSD gradient or Hessian, so the reference is a Richardson
central difference of `ccsd_hessian_dense.py`'s dense analytic gradient
(`ccsd_gradient_dense.py`'s, at that script's tolerances: the SCF at
`conv_tol` 1e-12 Eh and `conv_tol_grad` 1e-11, the amplitudes and Λ to an
update of 1e-12, the Z-vector a dense solve), every displaced SCF started
from the central density. The cases, each over cc-pVDZ-JKFIT and in the
tree's own documents:

- `h2o_sto3g`: the dense script's skew water
  (`experimental/ccsd/water_skew.xyz`) in STO-3G, every electron, the
  device tests' light case;
- `h2o_ccpvdz`, `h2o_ccpvdz_fc`: the same water in cc-pVDZ, every
  electron and the oxygen 1s frozen;
- `nh4_ccpvdz`: `fb-cc`'s fixture `ccsd_nh4_ccpvdz`, the ammonium cation
  of `steps/tests/data/runs/nh4_ccpvdz.xyz` in cc-pVDZ, every electron.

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
- `dipole` (e bohr): the relaxed density's, about the xyz frame's origin
  (electrons -1, nuclei Z), the central point's;
  `dipole_derivative_h1`, `dipole_derivative_h2`, `dipole_derivative`:
  its central differences at the two steps and their Richardson
  combination, 3 n_atom rows x of three components c, d mu_c / dx in e:
  the reference (`docs/ccsd_hessian.md`, "The dipole derivative");
- `dipole_derivative_analytic`: the dense one, Z_A delta_kc - H_(x, F_c),
  the element `ccsd_hessian_dense.element` forms with the field
  component c the first perturbation (h^[F] = mu_c, no other first-order
  integral, `ccsd_hessian_dense.First` at
  `mp2_hessian_dense.Integrals.field`: U^F, t^F) and coordinate x the
  second (h^[F x] = d mu_c / dx, `Integrals.dipole_first`, every other
  mixed integral zero); `dipole_explicit`, `dipole_amplitudes` (Q in it),
  `dipole_quadratic`, `dipole_response`: its parts H_(x, F_c), n x 3, the
  page's split;
- `frequencies`, `intensities`: `mp2_hessian_reference.harmonic` of the
  symmetrized `hessian` and the Richardson `dipole_derivative` (PySCF's
  `harmonic_analysis` at `COMMON_ISOTOPE_MASSES`, cm^-1 ascending, an
  imaginary mode negative; K |SUM_x L_qx d mu/dx|^2 in km/mol); the
  geometries are not minima, so these are the analysis of these
  Hessians, not spectra;
- the waters' `first_order_amplitudes`: the file of the dense t^x of
  every coordinate, `analytic(pt)["firsts"][x].t`, (o v + o^2 v^2) x
  3 n_atom, '<f8' Fortran order, so coordinate x's column is contiguous:
  t1 [i, a] then t2 [i, j, a, b], each row-major over the active
  orbitals, the tree's layout; `field_amplitudes`, the same of t^F, its
  three columns the components c;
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
- `amplitudes_minus_fd` (the waters): each t^x and t^F against the
  central difference of the amplitudes converged at `h +- eps h^x`,
  `B +- eps B^x` in the unperturbed orbitals
  (`ccsd_hessian_dense.amplitude_difference`, eps = 1e-5), under 1e-7;
- `dipole_minus_analytic`: the Richardson dipole derivative against the
  dense one, under 1e-7 e, the relaxed dipole's 1e-10 over h
  (`docs/mp2_hessian.md`'s dense row, by the same analysis);
- `dipole_sum_rule`: the dense one's sum over the atoms per axis less the
  charge times the identity, under 1e-8 e, translational invariance at
  the solves' tolerances;
- `dipole_parts_minus_compact`, `dipole_response_minus_stacks`,
  `dipole_slots`: the field's elements' parts against the half gauge's
  compact sum (1e-9), their response part against the stacks the steps
  trace (1e-10), and the element with the field second against first
  (1e-10), `ccsd_hessian_dense`'s bars for the coordinates' elements.

Recorded, not gated: `dipole_plain_apart`, the two plain differences of
the dipole; on `h2o_ccpvdz`, `dipole_coefficients`, how far a residual of
norm 1e-6 in each solve (the CPHF's on every column, the field's
included; t^x's and t^F's; Λ's; the Z-vector's) moves the dense dipole
derivative, over 1e-6, `ccsd_hessian_dense.coefficients`' for the
Hessian.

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
from scf_reference import pyscf_basis  # noqa: E402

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
    "dipole_minus_analytic": 1e-7,  # e
    "dipole_sum_rule": hd.SUM_RULE_BAR,
    "dipole_parts_minus_compact": hd.COMPACT_BAR,
    "dipole_response_minus_stacks": hd.ROUNDING_BAR,
    "dipole_slots": hd.ROUNDING_BAR,
}
RESIDUAL = hd.RESIDUAL  # the coefficients' residual norm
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


# The orbital sets, each its data/basis file; the fit is cc-pVDZ-JKFIT's.
BASES = {"cc-pvdz": "cc-pVDZ.json", "sto-3g": "sto-3g.json"}
AUX = ("cc-pvdz-jkfit", "../aux_basis/cc-pVDZ-JKFIT.json")

# (name, xyz, atoms, charge, frozen, whether t^x is written, orbital set)
CASES = [
    ("h2o_sto3g", WATER_XYZ, hd.ATOMS, 0, 0, False, "sto-3g"),
    ("h2o_ccpvdz", WATER_XYZ, hd.ATOMS, 0, 0, True, "cc-pvdz"),
    ("h2o_ccpvdz_fc", WATER_XYZ, hd.ATOMS, 0, 1, True, "cc-pvdz"),
    ("nh4_ccpvdz", NH4_XYZ, read_xyz(NH4_XYZ), 1, 0, False, "cc-pvdz"),
]
# What computes the numbers, hashed in this order.
INPUTS = [
    "steps/tests/data/ccsd_hessian_reference.py",
    "steps/tests/data/ccsd_hessian_dense.py",
    "steps/tests/data/ccsd_gradient_dense.py",
    "steps/tests/data/mp2_hessian_dense.py",
    "data/basis/cc-pVDZ.json",
    "data/basis/sto-3g.json",
    "data/aux_basis/cc-pVDZ-JKFIT.json",
    WATER_XYZ,
    NH4_XYZ,
]


def converge(atoms: list, charge: int, basis: str, dm0=None):
    """The dense scripts' DF-RHF at `atoms` (bohr) in `basis` /
    cc-pVDZ-JKFIT at `charge`, as `mp2_hessian_dense.converge` makes it."""
    symbols = {symbol for symbol, _ in atoms}
    mol = pyscf.gto.M(
        atom=atoms,
        unit="Bohr",
        basis=pyscf_basis(BASES[basis], symbols),
        charge=charge,
        cart=False,
        verbose=0,
    )
    mf = pyscf.scf.RHF(mol).density_fit(auxbasis=pyscf_basis(AUX[1], symbols))
    mf.conv_tol = mh.CONV_TOL
    mf.conv_tol_grad = mh.CONV_TOL_GRAD
    mf.max_cycle = mh.MAX_CYCLE
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


def relaxed_dipole(pt: hd.Point) -> np.ndarray:
    """The relaxed density's dipole about the origin, e bohr."""
    mol = pt.sy.mf.mol
    nuclear = np.einsum("a,ak->k", mol.atom_charges(), mol.atom_coords())
    d_rel = pt.sy.c @ pt.drel @ pt.sy.c.T
    return nuclear - np.einsum("kmn,mn->k", pt.sy.ints.r, d_rel)


def evaluate(atoms: list, charge: int, frozen: int, basis: str, dm0) -> tuple:
    """`ccsd_hessian_dense.gradient` at `charge` (flat) and the relaxed
    dipole, from one point."""
    pt = hd.Point(converge(atoms, charge, basis, dm0), frozen)
    return cg.gradient_terms(pt.sy, pt.rs)[1].ravel(), relaxed_dipole(pt)


def firsts(pt: hd.Point, cphf_residual=None, tx_residual=None, seed: int = 7):
    """The coordinates' and the field's `ccsd_hessian_dense.First`; with a
    residual, each CPHF column (each t^x and t^F) given a random one of
    that norm, as `ccsd_hessian_dense.analytic` gives it."""
    st, ints = pt.st, pt.st.ints
    rng = np.random.default_rng(seed)

    def one(ints1):
        r = dt = None
        if cphf_residual is not None:
            r = rng.standard_normal((st.nmo - st.nocc, st.nocc))
            r = cphf_residual * r / np.linalg.norm(r)
        if tx_residual is not None:
            v1, v2 = pt.unpack(rng.standard_normal(pt.t.size))
            v = pt.pack(v1, 0.5 * (v2 + v2.transpose(1, 0, 3, 2)))
            dt = tx_residual * v / np.linalg.norm(pt.sigma(v))
        return hd.First(pt, mh.First(st, ints1, r), tx_residual=dt)

    nuclear = [one(ints.first(x)) for x in range(3 * ints.natm)]
    return nuclear, [one(ints.field(c)) for c in range(3)]


def dipole_derivative(pt: hd.Point, nuclear: list, fields: list) -> dict:
    """The dense dipole derivative, n x 3, its parts H_(x, F_c), and the
    checks' arrays: the half gauge's sum, the response from the stacks,
    the element with the field second."""
    st, ints = pt.st, pt.st.ints
    nao, naux = st.c.shape[0], st.K.shape[0]
    n = 3 * ints.natm
    keys = (*hd.PARTS, "stacks", "compact", "slots")
    out = {k: np.zeros((n, 3)) for k in keys}
    zero = (np.zeros((nao, nao)), np.zeros((naux, nao, nao)), np.zeros((naux, naux)))
    for x in range(n):
        dr = ints.dipole_first(x)
        for c in range(3):
            args = (dr[c], zero[0], zero[1], zero[2], 0.0)
            el = hd.element(pt, fields[c], nuclear[x], *args)
            for key in (*hd.PARTS, "stacks", "compact"):
                out[key][x, c] = el[key]
            swapped = hd.element(pt, nuclear[x], fields[c], *args)
            out["slots"][x, c] = sum(swapped[k] for k in hd.PARTS)
    total = sum(out[k] for k in hd.PARTS)
    charges = st.mf.mol.atom_charges()
    nuclear_part = np.zeros((n, 3))
    for x in range(n):
        nuclear_part[x, x % 3] = charges[x // 3]
    out["total"] = total
    out["dipole"] = nuclear_part - total
    return out


def coefficients(pt: hd.Point, exact: np.ndarray) -> dict:
    """How far a residual of norm RESIDUAL in each solve moves the dense
    dipole derivative, over RESIDUAL, as `ccsd_hessian_dense.coefficients`
    moves the Hessian."""

    def moved(**residuals):
        mu = dipole_derivative(pt, *firsts(pt, **residuals))["dipole"]
        return float(abs(mu - exact).max() / RESIDUAL)

    out = {
        "cphf": moved(cphf_residual=RESIDUAL),
        "first_order_amplitudes": moved(tx_residual=RESIDUAL),
    }
    # Λ off the solution, g(λ + δλ) of norm RESIDUAL; z off it, M δz of it.
    sy, st = pt.sy, pt.st
    rng = np.random.default_rng(11)
    l1, l2 = pt.l1.copy(), pt.l2.copy()
    d1 = rng.standard_normal(l1.shape)
    d2 = rng.standard_normal(l2.shape)
    d2 = 0.5 * (d2 + d2.transpose(1, 0, 3, 2))
    q = cg.equations(sy, pt.t1, pt.t2, l1 + d1, l2 + d2)
    q0 = cg.equations(sy, pt.t1, pt.t2, l1, l2)
    g = pt.pack(q["g1"] - q0["g1"], q["g2"] - q0["g2"])
    scale = RESIDUAL / np.linalg.norm(g)
    pt.l1, pt.l2 = l1 + scale * d1, l2 + scale * d2
    pt.relax()
    out["lambda"] = moved()
    pt.l1, pt.l2 = l1, l2
    dz = rng.standard_normal((st.nmo - st.nocc, st.nocc))
    dz *= RESIDUAL / np.linalg.norm(st.mmat @ dz.ravel())
    shift = np.zeros((sy.n, sy.n))
    shift[sy.vir, sy.occ] = dz
    shift[sy.occ, sy.vir] = dz.T
    pt.relax(dz_shift=shift)
    out["z_vector"] = moved()
    pt.relax()
    return out


def reference(name, xyz, atoms, charge, frozen, amplitudes, basis) -> tuple[dict, dict]:
    """The case's document and its found values."""
    start = time.monotonic()
    n = 3 * len(atoms)
    mf = converge(atoms, charge, basis)
    dm0 = mf.make_rdm1()
    pt = hd.Point(mf, frozen)
    g0 = cg.gradient_terms(pt.sy, pt.rs)[1]
    mu0 = relaxed_dipole(pt)
    out = hd.analytic(pt)
    analytic = out["total"]
    fields = firsts(pt)[1]
    dense_mu = dipole_derivative(pt, out["firsts"], fields)
    plain, plain_mu = [], []
    for step in STEPS:
        h = np.zeros((n, n))
        mu = np.zeros((n, 3))
        for x in range(n):
            gp, mp = evaluate(hd.displaced(atoms, x, step), charge, frozen, basis, dm0)
            gm, mm = evaluate(hd.displaced(atoms, x, -step), charge, frozen, basis, dm0)
            h[x] = (gp - gm) / (2.0 * step)
            mu[x] = (mp - mm) / (2.0 * step)
        plain.append(h)
        plain_mu.append(mu)
    hessian = (4.0 * plain[0] - plain[1]) / 3.0
    dmu = (4.0 * plain_mu[0] - plain_mu[1]) / 3.0
    found = {
        "plain_apart": float(np.abs(plain[0] - plain[1]).max()),
        "hessian_minus_analytic": float(np.abs(hessian - analytic).max()),
        "asymmetry": float(np.abs(hessian - hessian.T).max()),
        "sum_rule": float(np.abs(hessian.reshape(-1, 3, n).sum(axis=0)).max()),
        "dipole_plain_apart": float(np.abs(plain_mu[0] - plain_mu[1]).max()),
        "dipole_minus_analytic": float(np.abs(dmu - dense_mu["dipole"]).max()),
        "dipole_sum_rule": float(
            np.abs(
                dense_mu["dipole"].reshape(-1, 3, 3).sum(axis=0) - charge * np.eye(3)
            ).max()
        ),
        "dipole_parts_minus_compact": float(
            np.abs(dense_mu["total"] - dense_mu["compact"]).max()
        ),
        "dipole_response_minus_stacks": float(
            np.abs(dense_mu["response"] - dense_mu["stacks"]).max()
        ),
        "dipole_slots": float(np.abs(dense_mu["total"] - dense_mu["slots"]).max()),
    }
    nuclear = out["firsts"]
    if amplitudes:
        found["amplitudes_minus_fd"] = max(
            hd.amplitude_difference(pt, f) for f in (*nuclear, *fields)
        )
    if name == "h2o_ccpvdz":
        found["dipole_coefficients"] = coefficients(pt, dense_mu["dipole"])
    found["seconds"] = round(time.monotonic() - start, 1)
    print(f"{name}: {json.dumps(found)}", flush=True)
    for key, bar in BARS.items():
        if key in found:
            assert found[key] < bar, (name, key, found[key], bar)
    frequencies, intensities = harmonic(mf.mol, hessian, dmu)
    na, nv = pt.shape1
    case = {
        "name": name,
        "xyz": xyz,
        "atoms": [[s, list(c)] for s, c in atoms],
        "basis": basis,
        "aux_basis": AUX[0],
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
        "dipole": mu0.tolist(),
        "dipole_derivative": dmu.tolist(),
        "dipole_derivative_h1": plain_mu[0].tolist(),
        "dipole_derivative_h2": plain_mu[1].tolist(),
        "dipole_derivative_analytic": dense_mu["dipole"].tolist(),
        "dipole_explicit": dense_mu["explicit"].tolist(),
        "dipole_amplitudes": (dense_mu["amplitudes"] + dense_mu["quadratic"]).tolist(),
        "dipole_quadratic": dense_mu["quadratic"].tolist(),
        "dipole_response": dense_mu["response"].tolist(),
        "frequencies": frequencies,
        "intensities": intensities,
        "found": found,
    }
    if amplitudes:
        file = f"ccsd_hessian_{name}_first_order_amplitudes.npy"
        tx = np.stack([f.t for f in nuclear], axis=1)
        np.save(HERE / file, np.asfortranarray(tx, dtype="<f8"), allow_pickle=False)
        case["first_order_amplitudes"] = file
        file = f"ccsd_hessian_{name}_field_amplitudes.npy"
        tf = np.stack([f.t for f in fields], axis=1)
        np.save(HERE / file, np.asfortranarray(tf, dtype="<f8"), allow_pickle=False)
        case["field_amplitudes"] = file
    return case


def time_one() -> None:
    total = 0.0
    for name, _, atoms, charge, frozen, _, basis in CASES:
        mf = converge(atoms, charge, basis)
        start = time.monotonic()
        evaluate(
            hd.displaced(atoms, 0, STEPS[0]), charge, frozen, basis, mf.make_rdm1()
        )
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
        "units": (
            "hartree, bohr, e; hessian rows x and columns y at 3 A + k; "
            "dipole_* rows x, components c; cm^-1, km/mol"
        ),
        "steps": list(STEPS),
        "tolerance": hd.TOLERANCE,
        "bars": BARS,
        "cases": cases,
    }
    OUT.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {OUT.name}: {time.monotonic() - start:.0f} s")


if __name__ == "__main__":
    main()
