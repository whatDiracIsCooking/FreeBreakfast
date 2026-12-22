"""The DF-CCSD Hessian's first-order harness: at two seeded coordinates of
two of `fb-cc`'s CCSD fixtures, the first-order quantities a perturbation's
pieces read and the dense first-order amplitudes they solve for, written
to `ccsd_hessian_harness.json` and its `.npy` files (`docs/ccsd_hessian.md`,
"The first-order quantities"). Generated once and committed; the device
cases start from the fixture's committed MO store and orbital energies
(`ccsd_mo_store.json`, `tests/common`'s `ccsd_store`) and read these.

The rows, each its fixture's geometry, orbitals and orbital energies in
cc-pVDZ / cc-pVDZ-JKFIT from the tree's own documents:

- `ccsd_h2o_ccpvdz`, every electron;
- `ccsd_h2co_skew_ccpvdz`, the two 1s frozen.

The point is the fixture's, not a fresh SCF's: PySCF's DF-RHF is
converged at the geometry for its integrals and its energy alone, and the
fixture's orbitals (the tree's AO normalisation, each row times its
contraction's norm, `molecule.contraction_norms`, for PySCF's) and orbital
energies put in its place, so every array is in the fixture's orbital
gauge, phases included. On it `ccsd_hessian_dense.py` (`Point`, and
`First` over `mp2_hessian_dense.First`) gives, for each coordinate x of
the two `numpy.random.default_rng(SEED)` draws:

- `b`: B^x = B^[x] + U^xT B + B U^x, the half gauge's total first-order
  fitted tensor, the fit's metric response and the orbitals' in it;
  `beta`: beta^x = B^x - 1/2 m^x B, the r-gauge's. Each in the MO store's
  three blocks and layouts (`eom_mo_store_reference.py`): `oo`, (ij|Q) at
  i (i + 1) / 2 + j, j <= i, over every occupied orbital; `vo`, (ai|Q) at
  a + v i; `vv`, (ab|Q) at a (a + 1) / 2 + c, c <= a; each pairs x n_aux
  x 2, the coordinate last;
- `u`: U^x, every block, the frozen-active one by its formula; `h`:
  h^x = h^[x] + U^xT h + h U^x; `fock`: the SCF's first-order Fock matrix
  F^x in the path's orbitals; each n_mo x n_mo x 2;
- `xi`: xi^x, Omega's tangent in its integrals at fixed t; `t`: t^x from
  A t^x = -xi^x, Jacobi with DIIS to an update of 1e-12; each
  (o v + o^2 v^2) x 2 over the active orbitals, t1 [i, a] then
  t2 [i, j, a, b], each row-major, the tree's layout.

Every file is '<f8' Fortran order, so a coordinate's slab is contiguous and
each n_mo x n_mo matrix column-major, as the steps hold them.

Checked before anything is written, each against `bars`:

- `store_minus_fixture`: B at the fixture's orbitals in the store's layout
  against the committed store, under 1e-10 of its largest element: the two
  codes' integrals and Cholesky solves of one metric, rounding over its
  conditioning; it ties the layout and the gauge;
- `energy_minus_reference`: the dense CCSD energy at this point against
  the fixture's reference (`ccsd.json`'s water, `eom_ccsd.json`'s
  formaldehyde), under 1e-9 Eh, those files' bar;
- `asymmetry`: B^x, beta^x, h^x and F^x each symmetric within 1e-10 of
  its largest element, the store's bar, the fit's derivative integrals
  through the metric's Cholesky solve (2e-12 measured on B^x); the store's
  blocks take each tensor's symmetric part;
- `amplitudes_minus_fd`: each t^x against the central difference of the
  amplitudes converged at `h +- eps h^x`, `B +- eps B^x` in the unperturbed
  orbitals (`ccsd_hessian_dense.amplitude_difference`, eps = 1e-5, the
  amplitudes to an update of 1e-14), under 1e-7, the update over eps and
  the difference's eps^2 t''' / 6 under it.

`inputs` lists the files the numbers come from, this script first, the
fixtures' last, and their FNV-1a hash (`rhf_cubic_reference.fnv1a64`);
`tests/ccsd_hessian_harness_host.rs` fails on any of them edited, naming
`command`.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=10 uv run --frozen --group tools python \\
        cc/gpu/tests/data/ccsd_hessian_harness_reference.py

each case's `found` records its seconds.
"""

from __future__ import annotations

import datetime
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STEPS = ROOT / "steps" / "tests" / "data"
sys.path.insert(0, str(STEPS))
sys.path.insert(0, str(ROOT / "tools" / "emit"))

import ccsd_hessian_dense as hd  # noqa: E402
import mp2_hessian_dense as mh  # noqa: E402
import numpy as np  # noqa: E402
import pyscf  # noqa: E402
from molecule import contraction_norms  # noqa: E402

# After numpy and PySCF: the module sets OMP_NUM_THREADS=1 for its own
# runs, which binds nothing once their BLAS and OpenMP have started.
from rhf_cubic_reference import ANGSTROM_PER_BOHR, fnv1a64, git  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

OUT = HERE / "ccsd_hessian_harness.json"
MANIFEST = HERE / "ccsd_mo_store.json"
COMMAND = (
    "OMP_NUM_THREADS=10 uv run --frozen --group tools python "
    "cc/gpu/tests/data/ccsd_hessian_harness_reference.py"
)
SEED = 4901
COORDINATES = 2
BARS = {
    "store_minus_fixture": 1e-10,
    "energy_minus_reference": 1e-9,
    "amplitudes_minus_fd": hd.AMPLITUDE_BAR,
}
# (row, frozen, the reference energy's file and case)
CASES = [
    ("ccsd_h2o_ccpvdz", 0, "ccsd.json", "h2o_ccpvdz"),
    ("ccsd_h2co_skew_ccpvdz", 2, "eom_ccsd.json", "h2co_ccpvdz_fc"),
]
BLOCKS = ("oo", "vo", "vv")


def inputs() -> list[str]:
    """What the numbers come from, hashed in this order."""
    rows = json.loads(MANIFEST.read_text())["rows"]
    fixture = []
    for row, *_ in CASES:
        entry = rows[row]
        fixture += [entry["xyz"], entry["orbitals"], entry["orbital_energies"]]
        fixture += [entry["blocks"][b]["file"] for b in BLOCKS]
    return [
        "cc/gpu/tests/data/ccsd_hessian_harness_reference.py",
        "steps/tests/data/ccsd_hessian_dense.py",
        "steps/tests/data/ccsd_gradient_dense.py",
        "steps/tests/data/mp2_hessian_dense.py",
        "data/basis/cc-pVDZ.json",
        "data/aux_basis/cc-pVDZ-JKFIT.json",
        *(f"cc/gpu/tests/data/{f}" for f in fixture),
    ]


def store(x: np.ndarray, n_occ: int) -> dict:
    """An n_aux x n_mo x n_mo tensor, symmetric in its orbitals to rounding,
    symmetrized, in the MO store's three blocks, each pairs x n_aux."""
    x = 0.5 * (x + x.transpose(0, 2, 1))
    v = x.shape[1] - n_occ
    oo = np.tril_indices(n_occ)
    vv = np.tril_indices(v)
    return {
        "oo": x[:, oo[0], oo[1]].T,
        "vo": x[:, n_occ:, :n_occ].transpose(0, 2, 1).reshape(x.shape[0], -1).T,
        "vv": x[:, n_occ + vv[0], n_occ + vv[1]].T,
    }


def save(name: str, arrays: list) -> str:
    """The coordinates' arrays stacked last, '<f8' Fortran order; its file."""
    file = f"ccsd_hessian_harness_{name}.npy"
    stacked = np.stack(arrays, axis=-1)
    np.save(HERE / file, np.asfortranarray(stacked, dtype="<f8"), allow_pickle=False)
    return file


def harness(row: str, frozen: int, energy_file: str, energy_case: str) -> dict:
    start = time.monotonic()
    entry = json.loads(MANIFEST.read_text())["rows"][row]
    lines = (HERE / entry["xyz"]).read_text().splitlines()[2:]
    atoms = [
        (s, tuple(float(x) / ANGSTROM_PER_BOHR for x in xyz))
        for s, *xyz in map(str.split, lines)
        if s
    ]
    charge = entry["charge"]
    mf = mh.converge(atoms, None, {"basis": "cc-pvdz", "charge": charge})
    found = {"scf_minus_fixture": abs(float(mf.e_tot) - entry["scf_energy"])}
    basis = pyscf_basis("cc-pVDZ.json", {s for s, _ in atoms})
    d = np.array([n for s, _ in atoms for n in contraction_norms(basis[s])])
    c = np.load(HERE / entry["orbitals"]) * d[:, None]
    assert c.shape == mf.mo_coeff.shape, (c.shape, mf.mo_coeff.shape)
    mf.mo_coeff = c
    mf.mo_energy = np.load(HERE / entry["orbital_energies"])
    found["orthonormality"] = float(
        np.abs(c.T @ mf.get_ovlp() @ c - np.eye(c.shape[1])).max()
    )
    pt = hd.Point(mf, frozen)
    sy, st = pt.sy, pt.st
    n_occ, n_aux = sy.nocc, sy.b.shape[0]
    fixture = {b: np.load(HERE / entry["blocks"][b]["file"]) for b in BLOCKS}
    ours = store(sy.b, n_occ)
    scale = max(float(np.abs(f).max()) for f in fixture.values())
    found["store_minus_fixture"] = (
        max(float(np.abs(ours[b] - fixture[b]).max()) for b in BLOCKS) / scale
    )
    reference = next(
        c
        for c in json.loads((HERE / energy_file).read_text())["cases"]
        if c["name"] == energy_case
    )
    found["energy_minus_reference"] = abs(pt.energy() - reference["e_total"])
    n = 3 * mf.mol.natm
    rng = np.random.default_rng(SEED)
    coordinates = sorted(int(x) for x in rng.choice(n, COORDINATES, replace=False))
    firsts = []
    for x in coordinates:
        fx = mh.First(st, st.ints.first(x))
        firsts.append(hd.First(pt, fx))
    found["amplitudes_minus_fd"] = max(hd.amplitude_difference(pt, f) for f in firsts)
    found["asymmetry"] = max(
        float(np.abs(a - np.swapaxes(a, -1, -2)).max() / np.abs(a).max())
        for f in firsts
        for a in (f.rhf.bt, f.rhf.beta, f.ht, f.rhf.f)
    )
    found["first_order_iterations"] = max(f.iterations for f in firsts)
    found["first_order_residual"] = max(f.residual for f in firsts)
    found["seconds"] = round(time.monotonic() - start, 1)
    print(f"{row}: {json.dumps(found)}", flush=True)
    for key, bar in BARS.items():
        assert found[key] < bar, (row, key, found[key], bar)
    # The store keeps one triangle: B^x, beta^x, h^x and F^x are symmetric,
    # each to the fit's rounding of its largest element, the store's bar.
    assert found["asymmetry"] < BARS["store_minus_fixture"], found
    tag = row.removeprefix("ccsd_")
    files = {
        "b": {
            b: save(f"{tag}_b_{b}", [store(f.rhf.bt, n_occ)[b] for f in firsts])
            for b in BLOCKS
        },
        "beta": {
            b: save(f"{tag}_beta_{b}", [store(f.rhf.beta, n_occ)[b] for f in firsts])
            for b in BLOCKS
        },
        "u": save(f"{tag}_u", [f.rhf.u for f in firsts]),
        "h": save(f"{tag}_h", [f.ht for f in firsts]),
        "fock": save(f"{tag}_fock", [f.rhf.f for f in firsts]),
        "xi": save(f"{tag}_xi", [f.xi for f in firsts]),
        "t": save(f"{tag}_t", [f.t for f in firsts]),
    }
    na, nv = pt.shape1
    return {
        "name": row,
        "frozen": frozen,
        "n_mo": sy.n,
        "n_occ": n_occ,
        "n_act": na,
        "n_vir": nv,
        "n_aux": int(n_aux),
        "coordinates": coordinates,
        "energy": pt.energy(),
        "energy_reference": f"{energy_file}'s {energy_case}",
        "files": files,
        "found": found,
    }


def main() -> None:
    start = time.monotonic()
    cases = [harness(*case) for case in CASES]
    files = inputs()
    document = {
        "generator": "cc/gpu/tests/data/ccsd_hessian_harness_reference.py",
        "command": COMMAND,
        "revision": git("rev-parse", "--short=12", "HEAD"),
        "date": datetime.date.today().isoformat(),
        "pyscf": pyscf.__version__,
        "threads": pyscf.lib.num_threads(),
        "inputs": {
            "files": files,
            "hash": fnv1a64([(ROOT / f).read_bytes() for f in files]),
        },
        "units": "hartree, bohr; coordinates x = 3 A + k",
        "seed": SEED,
        "amplitude_step": hd.AMPLITUDE_STEP,
        "tolerance": hd.TOLERANCE,
        "bars": BARS,
        "cases": cases,
    }
    OUT.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {OUT.name}: {time.monotonic() - start:.0f} s")


if __name__ == "__main__":
    main()
