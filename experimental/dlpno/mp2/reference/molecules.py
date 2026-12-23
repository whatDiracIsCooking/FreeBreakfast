#!/usr/bin/env python3
"""The milestone's fixed molecules and their SCF goldens (#5522).

Writes, under `data/` (or, with `--check`, under a temporary directory it
then compares with `data/`):

- `molecules.json`: every molecule the milestone runs, in bohr, with its
  charge and multiplicity, in `order`, the one table both sides read
  (`common.mole` here, `fb_dlpno_mp2::molecules` in Rust), and the two
  carried sets' names;
- `molecules/<name>/s.npy`: PySCF's `int1e_ovlp` in the tree's AO order and
  normalization, which `tests/goldens.rs` holds `fb-integrals-host`'s to
  (what proves `common.py`'s map);
- `molecules/<name>/c.npy`, `mo_energy.npy`: the DF-RHF orbitals over
  cc-pVDZ-JKFIT, C's rows in the tree's AO order and normalization, each
  column's sign fixed so its largest element is positive;
- `molecules/<name>/golden.json`: the header: the dimensions (`nao`,
  `nmo`, `naux`, `n_frozen`, `n_occupied`), each array's shape, E(RHF),
  the nuclear repulsion and the canonical frozen-core DF-MP2 correlation
  energy over the same fitting set.

The SCF stops at 1e-12 in the energy (`CONV_TOL`) and 1e-9 in the orbital
gradient's norm (`CONV_TOL_GRAD`) from PySCF's default guess. The gradient
is what bounds the orbitals: C and the DF-MP2 energy are first order in it
where E(RHF) is second, and the energy alone at 1e-10 left the correlation
energies 1e-9 to 1e-8 hartree from the converged ones (#5789). The DF-MP2
energy is computed here in numpy from the stored C and ε, over the same
three-index integrals and metric the SCF used, so the golden is the
canonical energy of exactly the orbitals stored; PySCF's own `DFMP2` on the
same SCF is computed beside it and must agree to 1e-10.

The geometries: water at its experimental equilibrium (r = 0.9572 Å, 104.52°);
the water dimer built from two rigid copies of that monomer in the
classic Cs arrangement (a linear hydrogen bond, R(O–O) = 2.91 Å, the
acceptor's bisector tilted 57° off the O–O axis), and the same with R(O–O)
set to 30 and 60 bohr; n-butane and n-octane all-trans from ideal
tetrahedral angles (C–C 1.53 Å, C–H 1.09 Å), the carbon chain in the xy
plane. Converted with the tree's Bohr radius.

Nothing run-dependent is written, so a rerun regenerates every file. From
the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python \\
        experimental/dlpno/mp2/reference/molecules.py [--check]
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
import tempfile
import time

import common
import numpy as np

CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-9
# --check's bar: the SCF's stopping tolerance (energies) and what a rerun
# on the same box reproduces of C (a fresh SCF bounds C only to about the
# tolerance's square root, but the run is deterministic).
CHECK_TOL = 1e-9

WATER_OH, WATER_ANGLE = 0.9572, 104.52
DIMER_OO, DIMER_TILT = 2.91, 57.0
CC, CH = 1.53, 1.09
FROZEN_ELEMENTS = {"C", "O"}  # one frozen core orbital, the 1s, each


def water() -> list:
    """The monomer, O at the origin, the bisector along +z, in the xz
    plane."""
    half = math.radians(WATER_ANGLE) / 2
    r = WATER_OH
    return [
        ("O", np.zeros(3)),
        ("H", np.array([r * math.sin(half), 0.0, r * math.cos(half)])),
        ("H", np.array([-r * math.sin(half), 0.0, r * math.cos(half)])),
    ]


def _frame(bisector: np.ndarray, in_plane: np.ndarray) -> np.ndarray:
    """The rotation taking the monomer's +z (bisector) to `bisector` and its
    +x (the H–H direction) to `in_plane` (orthogonalized)."""
    z = bisector / np.linalg.norm(bisector)
    x = in_plane - (in_plane @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def dimer(r_oo: float) -> list:
    """Two rigid monomers, `r_oo` angstrom apart, the donor's O at the
    origin, its bonded H on the +x axis toward the acceptor's O; the donor
    in the xz plane, the acceptor's H atoms mirror images through it."""
    half = math.radians(WATER_ANGLE) / 2
    # Donor: one O–H along +x, so its bisector is that bond turned by half
    # the angle in the xz plane.
    donor_bisector = np.array([math.cos(half), 0.0, math.sin(half)])
    donor = _frame(donor_bisector, np.array([1.0, 0.0, 0.0]) - donor_bisector)
    # The monomer's +x H is at +sin(half) x + cos(half) z; with `donor` it
    # must land on +x: check below.
    tilt = math.radians(DIMER_TILT)
    acceptor_bisector = np.array([math.cos(tilt), 0.0, -math.sin(tilt)])
    acceptor = _frame(acceptor_bisector, np.array([0.0, 1.0, 0.0]))
    o_acceptor = np.array([r_oo, 0.0, 0.0])
    atoms = [(s, donor @ r) for s, r in water()]
    h_bonded = atoms[1][1]
    assert np.allclose(h_bonded / np.linalg.norm(h_bonded), [1.0, 0.0, 0.0])
    atoms += [(s, o_acceptor + acceptor @ r) for s, r in water()]
    return atoms


def alkane(n_carbon: int) -> list:
    """All-trans CnH(2n+2): the carbons a zigzag in the xy plane, every
    angle tetrahedral, centred on the origin."""
    tetrahedral = math.acos(-1.0 / 3.0)
    half = tetrahedral / 2
    step = np.array([CC * math.sin(half), CC * math.cos(half), 0.0])
    carbons = [np.array([k * step[0], (k % 2) * step[1], 0.0]) for k in range(n_carbon)]
    # The chain continued one carbon past each end, where a terminal C's
    # in-plane H points.
    before = np.array([-step[0], step[1], 0.0])
    after = np.array([n_carbon * step[0], (n_carbon % 2) * step[1], 0.0])
    ext = [before, *carbons, after]
    beta = math.acos(
        1.0 / math.sqrt(3.0)
    )  # half the angle between the two out-of-plane bonds
    atoms = [("C", c) for c in carbons]
    hydrogens = []
    for k, c in enumerate(carbons):
        a, b = ext[k], ext[k + 2]
        n_a = (a - c) / np.linalg.norm(a - c)
        n_b = (b - c) / np.linalg.norm(b - c)
        m = -(n_a + n_b)
        m /= np.linalg.norm(m)
        z = np.array([0.0, 0.0, 1.0])
        for sign in (1.0, -1.0):
            hydrogens.append(c + CH * (math.cos(beta) * m + sign * math.sin(beta) * z))
        if k == 0:
            hydrogens.append(c + CH * n_a)
        if k == n_carbon - 1:
            hydrogens.append(c + CH * n_b)
    atoms += [("H", h) for h in hydrogens]
    centre = np.mean([r for _, r in atoms], axis=0)
    return [(s, r - centre) for s, r in atoms]


def bohr(r_oo_bohr: float) -> float:
    return r_oo_bohr * common.ANGSTROM_PER_BOHR


# (name, atoms in angstrom)
SYSTEMS = [
    ("h2o", water()),
    ("h2o_dimer", dimer(DIMER_OO)),
    ("h2o_dimer_30", dimer(bohr(30.0))),
    ("h2o_dimer_60", dimer(bohr(60.0))),
    ("butane", alkane(4)),
    ("octane", alkane(8)),
]


def table() -> dict:
    molecules = {}
    for name, atoms in SYSTEMS:
        entry = [
            [s, [float(v) for v in np.asarray(r) / common.ANGSTROM_PER_BOHR]]
            for s, r in atoms
        ]
        molecules[name] = {"atoms": entry, "charge": 0, "multiplicity": 1}
    return {
        "basis": common.BASIS_NAME,
        "aux_basis": common.AUX_BASIS_NAME,
        "units": "bohr",
        "order": [name for name, _ in SYSTEMS],
        "molecules": molecules,
    }


def fix_signs(c: np.ndarray) -> np.ndarray:
    """Each column of `c` with its largest-magnitude element positive (the
    first such, on a tie)."""
    pivots = np.argmax(np.abs(c), axis=0)
    signs = np.sign(c[pivots, np.arange(c.shape[1])])
    return c * signs


def df_mp2(tree, aux, c, eps, n_frozen: int, n_occ: int) -> float:
    """The closed-shell frozen-core DF-MP2 correlation energy of the tree
    orbitals `c`, `eps`, over the fitting set `aux`, in numpy."""
    from pyscf import df

    c_pyscf = tree.coefficients_from_tree(c)
    nao = tree.nao
    ints = df.incore.aux_e2(tree.mol, aux.mol, intor="int3c2e", aosym="s1")
    ints = np.asarray(ints).reshape(nao, nao, aux.nao)
    metric = aux.mol.intor("int2c2e")
    lower = np.linalg.cholesky(metric)
    co = c_pyscf[:, n_frozen:n_occ]
    cv = c_pyscf[:, n_occ:]
    ov = np.einsum("mi,mnP,na->iaP", co, ints, cv, optimize=True)
    no, nv, naux = ov.shape
    b = np.linalg.solve(lower, ov.reshape(-1, naux).T).T.reshape(no, nv, naux)
    eo, ev = eps[n_frozen:n_occ], eps[n_occ:]
    energy = 0.0
    for i in range(no):
        iajb = np.einsum("aP,jbP->ajb", b[i], b, optimize=True)
        denom = eo[i] + eo[None, :, None] - ev[:, None, None] - ev[None, None, :]
        energy += float(np.sum(iajb * (2.0 * iajb - iajb.transpose(2, 1, 0)) / denom))
    return energy


def generate(name: str, data: pathlib.Path) -> str:
    from pyscf import scf
    from pyscf.mp.dfmp2 import DFMP2

    start = time.perf_counter()
    tree = common.mole(name, data)
    aux = common.aux_mole(name, data)
    folder = f"molecules/{name}"
    s = tree.to_tree(tree.mol.intor("int1e_ovlp"))
    common.save(f"{folder}/s", s, data)

    mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.basis)
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.kernel()
    assert mf.converged, name
    assert mf.with_df.auxmol.nao == aux.nao, name
    c = fix_signs(tree.coefficients_to_tree(mf.mo_coeff))
    eps = np.asarray(mf.mo_energy)
    n_occ = tree.mol.nelectron // 2
    n_frozen = sum(
        1 for s_, _ in common.molecule(name, data)["atoms"] if s_ in FROZEN_ELEMENTS
    )
    common.save(f"{folder}/c", c, data)
    common.save(f"{folder}/mo_energy", eps, data)

    e_corr = df_mp2(tree, aux, c, eps, n_frozen, n_occ)
    pyscf_mp2 = DFMP2(mf, frozen=n_frozen)
    pyscf_mp2.kernel()
    assert abs(pyscf_mp2.e_corr - e_corr) < 1e-10, (name, pyscf_mp2.e_corr, e_corr)

    nao, nmo = c.shape
    common.write_json(
        f"{folder}/golden.json",
        {
            "name": name,
            "nao": nao,
            "nmo": nmo,
            "naux": aux.nao,
            "n_frozen": n_frozen,
            "n_occupied": n_occ,
            "shapes": {"s": [nao, nao], "c": [nao, nmo], "mo_energy": [nmo]},
            "e_rhf": float(mf.e_tot),
            "e_nuc": float(tree.mol.energy_nuc()),
            "e_corr_df_mp2": e_corr,
            "conv_tol": CONV_TOL,
            "conv_tol_grad": CONV_TOL_GRAD,
        },
        data,
    )
    return (
        f"{name:13s} nao {nao:3d} naux {aux.nao:4d} occ {n_occ:2d} frozen {n_frozen}"
        f"  E(RHF) {mf.e_tot:.10f}  E_corr {e_corr:.10f}"
        f"  ({time.perf_counter() - start:.1f} s)"
    )


def write_all(data: pathlib.Path) -> None:
    common.write_json("molecules.json", table(), data)
    for name in common.molecule_names(data):
        print(generate(name, data), flush=True)


def _compare(got, want, where: str, failures: list) -> None:
    if isinstance(want, dict):
        if set(got) != set(want):
            failures.append(f"{where}: keys {sorted(got)} != {sorted(want)}")
            return
        for key in want:
            _compare(got[key], want[key], f"{where}.{key}", failures)
    elif isinstance(want, list):
        if len(got) != len(want):
            failures.append(f"{where}: length {len(got)} != {len(want)}")
            return
        for k, (g, w) in enumerate(zip(got, want, strict=True)):
            _compare(g, w, f"{where}[{k}]", failures)
    elif isinstance(want, float):
        if abs(got - want) > CHECK_TOL:
            failures.append(f"{where}: {got!r} != {want!r}")
    elif got != want:
        failures.append(f"{where}: {got!r} != {want!r}")


def check() -> int:
    """Regenerate into a temporary directory and compare every file this
    generator writes (`molecules.json`, `molecules/`) with the committed
    one at `CHECK_TOL` absolute."""
    failures: list[str] = []
    worst = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        write_all(fresh)
        files, committed = (
            sorted(
                p.relative_to(root)
                for p in [root / "molecules.json", *(root / "molecules").rglob("*")]
                if p.is_file()
            )
            for root in (fresh, common.DATA)
        )
        if files != committed:
            failures.append(f"file lists differ: {set(files) ^ set(committed)}")
        for rel in files:
            if rel.suffix == ".npy":
                got, want = np.load(fresh / rel), np.load(common.DATA / rel)
                if got.shape != want.shape:
                    failures.append(f"{rel}: shape {got.shape} != {want.shape}")
                    continue
                error = float(np.max(np.abs(got - want)))
                worst = max(worst, error)
                if error > CHECK_TOL:
                    failures.append(f"{rel}: max |Δ| {error:.2e}")
            else:
                _compare(
                    common.load_json(str(rel), fresh),
                    common.load_json(str(rel)),
                    str(rel),
                    failures,
                )
    print(f"--check: largest array difference {worst:.2e}, bar {CHECK_TOL:.0e}")
    for failure in failures:
        print(f"FAIL {failure}")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temporary directory and compare with data/",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    status = check() if args.check else (write_all(common.DATA) or 0)
    print(f"molecules.py: {time.perf_counter() - start:.1f} s")
    return status


if __name__ == "__main__":
    sys.exit(main())
