#!/usr/bin/env python3
"""The DF-CASSCF references of the local icMRCCSD (#6312).

Writes, under `data/` (`data/README.md` has the fields):

- `molecules.json`: every case of `CASES`, in bohr, with its orbital basis;
- `<case>/reference.json`: the counts, the arrays' shapes, `E_ref`, `E_nuc`
  and the gradient's tolerance;
- `<case>/c.npy`: the orbitals, frozen, core, active, virtual, the AO rows
  in the tree's order and normalization (`../../mp2/reference/common.py`);
- `<case>/ci.npy`: the CI vector over PySCF's (alpha, beta) strings of the
  active orbitals.

A case is the state-specific DF-CASSCF of the lowest singlet over
cc-pVDZ-JKFIT, or the DF-RHF where the CAS is (0, 0). The frozen orbitals
are the lowest of the inactive ones, one for each C and O. The inactive and
the virtual orbitals diagonalize the generalised Fock matrix; the active
ones are the optimizer's. Each column's largest element is positive, and
the CI vector is solved over the orbitals stored.

Before a case is written, the generator asserts that

- the generalised Fock matrix's inactive-virtual block and the orbital
  gradient's norm are below `GRADIENT`;
- the orbitals are at a minimum: the orbital Hessian's least eigenvalue is
  above `CURVATURE`;
- `E_ref` over integrals fitted here, apart from the SCF object's, is the
  CASSCF's to `AGREEMENT`; so every two-electron integral is fitted;
- the two water points of `experimental/ic_mr_ccsd`'s stretch have the
  energies committed there.

A new case is a row of `CASES`. Its `start`, an earlier case of the same
atoms and basis, gives the orbitals the CASSCF starts from, so that a curve
follows one solution; without one it starts from the DF-RHF's.

`CURVES` are the points of `src/bin/mr_curve.rs` (#6329), the same files under
`data/curves/`, made by `--curves`. Each starts from the point before it, and
its spaces are asserted to be that one's to `FOLLOWED`; a point that is a case
of `CASES` too has its energy.

`CHAINS`, the molecules of `src/bin/mr_scaling.rs` (#6330), are 1.9 MB of
orbitals and not committed: they are made by name, with `--out`.

From the worktree root, every case or the named ones, into `data/` or, for
references too large to commit, into another directory:

    OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python \\
        experimental/dlpno/ic_mr_ccsd/reference/references.py \\
        [--check] [--curves] [--out DIR] [case ...]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
ROOT = HERE.parents[3]
sys.path[:0] = [
    str(HERE.parents[1] / "mp2" / "reference"),
    str(ROOT / "tools" / "emit"),
]

import common  # noqa: E402  (mp2's, which sets the thread counts first)
import numpy as np  # noqa: E402
from casscf_gradient_reference import (  # noqa: E402
    fitted_scf,
    spin_roots,
)
from molecules import CH, FROZEN_ELEMENTS, alkane, fix_signs  # noqa: E402
from scf_reference import WATER  # noqa: E402

SCF_TOL, SCF_TOL_GRAD = 1e-12, 1e-9
SPIN_SHIFT = 2.0  # hartree, on <S^2> in the optimizer's CI
POLISH, POLISH_STEPS = 1e-8, 20  # the orbital gradient's norm
GRADIENT = 1e-6
CURVATURE = 1e-3
AGREEMENT = 1e-9
CHECK_TOL = 1e-9  # --check's bar on the energies
FOLLOWED = 0.9  # the least singular value of two neighbours' overlap

CC_DOUBLE, CC_VINYL, CC_DIENE, CC_SINGLE = 1.34, 1.50, 1.46, 1.53  # angstrom
STRETCH = ROOT / "experimental/ic_mr_ccsd/results/benchmark/h2o_stretch.json"


# ------------------------------------------------------------ the geometries


def stretched_water(x: float) -> list:
    """Water at `x` times the equilibrium O-H, `states.py`'s, bohr."""
    o = np.array(WATER[0][1])
    return [(s, o + x * (np.array(r) - o)) for s, r in WATER]


def moved(atoms: list, shift) -> list:
    return [(s, r + np.array(shift)) for s, r in atoms]


def chain(bonds: list[float], double: list[int]) -> list:
    """An all-trans carbon chain with its hydrogens, bohr: `bonds` are the
    C-C distances in angstrom, those at the positions `double` double. The
    carbons are a zigzag in the xy plane, the angles 120 degrees at a
    doubly bonded carbon and tetrahedral at any other."""
    sp2 = {k + end for k in double for end in (0, 1)}
    n = len(bonds) + 1
    half = [math.pi / 3 if k in sp2 else math.acos(-1 / 3) / 2 for k in range(n)]
    # Each bond's direction, the turn at a carbon alternating in sign.
    turn, directions = 0.0, []
    for k in range(n + 1):
        directions.append(np.array([math.cos(turn), math.sin(turn), 0.0]))
        if k < n:
            turn += (-1) ** k * (math.pi - 2 * half[k])
    carbons = [np.zeros(3)]
    for k, bond in enumerate(bonds):
        carbons.append(carbons[-1] + bond * directions[k + 1])
    out_of_plane = math.acos(1 / math.sqrt(3))
    z = np.array([0.0, 0.0, 1.0])
    hydrogens = []
    for k, c in enumerate(carbons):
        back, on = -directions[k], directions[k + 1]
        away = -(back + on) / np.linalg.norm(back + on)
        if k in sp2:
            bound = [away]
        else:
            c_, s_ = math.cos(out_of_plane), math.sin(out_of_plane)
            bound = [c_ * away + s_ * z, c_ * away - s_ * z]
        bound += [back] * (k == 0) + [on] * (k == n - 1)
        hydrogens += [c + CH * u for u in bound]
    atoms = [("C", c) for c in carbons] + [("H", h) for h in hydrogens]
    return [(s, r / common.ANGSTROM_PER_BOHR) for s, r in atoms]


def ethylene(twist: float) -> list:
    """Ethylene, one CH2 turned about the C-C axis by `twist` degrees."""
    atoms = chain([CC_DOUBLE], [0])
    axis = atoms[1][1] / np.linalg.norm(atoms[1][1])
    angle = math.radians(twist)
    out = []
    for k, (symbol, r) in enumerate(atoms):
        if k in (2, 3):  # the hydrogens of the carbon at the origin
            r = (
                math.cos(angle) * r
                + math.sin(angle) * np.cross(axis, r)
                + (1 - math.cos(angle)) * (axis @ r) * axis
            )
        out.append((symbol, r))
    return out


def alkene(n_carbon: int, stretch: float = 1.0) -> list:
    """The all-trans 1-alkene of `n_carbon` carbons, its double bond
    `stretch` times its length."""
    single = [CC_SINGLE] * (n_carbon - 3)
    return chain([stretch * CC_DOUBLE, CC_VINYL, *single], [0])


def case(atoms: list, basis: str, cas: tuple[int, int], start: str | None = None):
    """A row: atoms in bohr, a carried basis, (electrons, orbitals)."""
    return {"atoms": atoms, "basis": basis, "cas": cas, "start": start}


CASES = {
    "h2o_sym": case(stretched_water(1.02), "6-31g", (4, 4)),
    "h2o_str": case(stretched_water(1.9), "6-31g", (4, 4)),
    "h2o_cas00": case(stretched_water(1.0), "6-31g", (0, 0)),
    "ethylene_90": case(ethylene(90.0), "cc-pVDZ", (2, 2)),
    "butadiene": case(
        chain([CC_DOUBLE, CC_DIENE, CC_DOUBLE], [0, 2]), "cc-pVDZ", (4, 4)
    ),
    "butene": case(alkene(4), "6-31g", (2, 2)),
    "hexene": case(alkene(6), "6-31g", (2, 2)),
    # Its two parts apart are `ethylene` and `h2o_cas00`. Along x, across
    # water's dipole, ethylene's quadrupole has no first-order interaction
    # with it; along z the two make 6e-7 hartree.
    "ethylene_h2o_60": case(
        ethylene(0.0) + moved(stretched_water(1.0), (60.0, 0.0, 0.0)),
        "6-31g",
        (2, 2),
    ),
    "ethylene": case(ethylene(0.0), "6-31g", (2, 2)),
}
# The lengths of the scaling run, each 1-alkene and the alkane beside it.
CHAINS = {}
for n_carbon in (4, 6, 8, 12):
    CHAINS[f"alkene_c{n_carbon}"] = case(alkene(n_carbon), "cc-pVDZ", (2, 2))
    CHAINS[f"alkane_c{n_carbon}"] = case(
        [(s, r / common.ANGSTROM_PER_BOHR) for s, r in alkane(n_carbon)],
        "cc-pVDZ",
        (0, 0),
    )
# The points of `experimental/ic_mr_ccsd`'s h2o_stretch two cases are.
WATER_POINTS = {"h2o_sym": 1.02, "h2o_str": 1.9}


def curve(name: str, points: dict[str, list], basis: str, cas: tuple[int, int]):
    """The rows of a curve, `<name>_<point>`, each started from the one before."""
    names = [f"{name}_{point}" for point in points]
    starts = [None, *names[:-1]]
    return {
        row: case(atoms, basis, cas, start)
        for row, atoms, start in zip(names, points.values(), starts, strict=True)
    }


CURVES = {
    # Degrees about the C-C axis.
    "ethylene_twist": curve(
        "ethylene_twist",
        {f"{twist:02d}": ethylene(float(twist)) for twist in range(0, 91, 10)},
        "cc-pVDZ",
        (2, 2),
    ),
    # Hundredths of the double bond's length.
    "butene_stretch": curve(
        "butene_stretch",
        {str(x): alkene(4, x / 100) for x in range(100, 221, 15)},
        "6-31g",
        (2, 2),
    ),
}
POINTS = {name: row for points in CURVES.values() for name, row in points.items()}
# A curve's end that is a case of `CASES`.
SAME = {"ethylene_twist_90": "ethylene_90", "butene_stretch_100": "butene"}


def row(name: str) -> dict:
    return (CASES | POINTS | CHAINS)[name]


def table(names: list[str]) -> dict:
    """`molecules.json` for the cases `names`."""
    return {
        "basis": common.BASIS_NAME,
        "aux_basis": common.AUX_BASIS_NAME,
        "units": "bohr",
        "order": names,
        "molecules": {
            name: {
                "atoms": [[s, [float(v) for v in r]] for s, r in row(name)["atoms"]],
                "basis": row(name)["basis"],
                "charge": 0,
                "multiplicity": 1,
            }
            for name in names
        },
    }


# ------------------------------------------------------------- the reference


def carried(name: str, tree, data: pathlib.Path) -> np.ndarray:
    """The orbitals of `name`'s `start`, orthonormalized symmetrically in
    `tree`'s overlap, in PySCF's AO order."""
    start = row(name)["start"]
    before = row(start)
    symbols = [[s for s, _ in x["atoms"]] for x in (row(name), before)]
    assert symbols[0] == symbols[1], f"{name}: {start} is another molecule"
    assert before["basis"] == row(name)["basis"], f"{name}: {start}'s basis"
    c = tree.coefficients_from_tree(np.load(data / start / "c.npy"))
    values, vectors = np.linalg.eigh(c.T @ tree.mol.intor("int1e_ovlp") @ c)
    return c @ (vectors / np.sqrt(values)) @ vectors.T


def followed(name: str, tree, c: np.ndarray, occupied: int, data) -> float:
    """The least singular value between the orbitals `c` and `carried`'s, of
    the active ones and of every occupied one: 1 for the same spaces."""
    inactive = occupied - row(name)["cas"][1]
    s_before = tree.mol.intor("int1e_ovlp") @ carried(name, tree, data)
    return min(
        np.linalg.svd(c[:, at].T @ s_before[:, at], compute_uv=False).min()
        for at in (slice(inactive, occupied), slice(0, occupied))
    )


def fitted_energy(tree, aux, c: np.ndarray, inactive: int, ci: np.ndarray) -> float:
    """`<0|H|0>` of the orbitals `c` (inactive, active) and the CI vector,
    the two-electron integrals fitted here."""
    import scipy.linalg
    from pyscf import df, fci

    nao, n = c.shape
    ints = df.incore.aux_e2(tree.mol, aux.mol, intor="int3c2e", aosym="s2ij")
    lower = np.linalg.cholesky(aux.mol.intor("int2c2e"))
    rows, columns = np.tril_indices(nao)
    b = np.empty((aux.nao, n, n))
    full = np.empty((nao, nao))
    for q in range(aux.nao):
        full[rows, columns] = full[columns, rows] = ints[:, q]
        b[q] = c.T @ full @ c
    b = scipy.linalg.solve_triangular(lower, b.reshape(aux.nao, -1), lower=True)
    b = b.reshape(-1, n, n)
    h = c.T @ (tree.mol.intor("int1e_kin") + tree.mol.intor("int1e_nuc")) @ c
    i, a = slice(0, inactive), slice(inactive, n)
    f = h + 2 * np.einsum("Qpq,Qjj->pq", b, b[:, i, i])
    f -= np.einsum("Qpj,Qqj->pq", b[:, :, i], b[:, :, i])
    e = tree.mol.energy_nuc() + np.trace(h[i, i]) + np.trace(f[i, i])
    n_active = n - inactive
    if n_active:
        g = np.einsum("Qpq,Qrs->pqrs", b[:, a, a], b[:, a, a], optimize=True)
        electrons = tree.mol.nelectron - 2 * inactive
        e += fci.direct_spin1.energy(f[a, a], g, ci, n_active, electrons)
    return float(e)


def orbital_hessian(mc, mo: np.ndarray, ci: np.ndarray) -> tuple:
    """The orbital gradient, the orbital Hessian as a function of a vector
    and its diagonal, over `mo` at the fixed CI vector `ci` (`gen_g_hop`
    gives halves)."""
    from pyscf.mcscf import mc1step

    d1, d2 = mc.fcisolver.make_rdm12(ci, mc.ncas, mc.nelecas)
    g, _, h_op, diagonal = mc1step.gen_g_hop(mc, mo, 1, d1, d2, mc.ao2mo(mo))
    return 2 * g, lambda x: 2 * h_op(x), 2 * diagonal


def root(mc, mo: np.ndarray) -> tuple[float, np.ndarray]:
    """The lowest singlet over `mo`: its energy and its normalised CI
    vector, the largest element positive."""
    (energy,), (ci,), _ = spin_roots(mc, mo, 1)
    return energy, ci * np.sign(ci.flat[abs(ci).argmax()]) / np.linalg.norm(ci)


def polished(name: str, mc, mo: np.ndarray) -> np.ndarray:
    """`mo` after Newton steps in the orbitals, the CI vector solved anew
    before each, to an orbital gradient's norm of `POLISH`."""
    from pyscf.mcscf import mc1step
    from scipy.sparse.linalg import LinearOperator, minres

    for _ in range(POLISH_STEPS):
        g, h_op, diagonal = orbital_hessian(mc, mo, root(mc, mo)[1])
        if np.linalg.norm(g) < POLISH:
            return mo
        shape = (g.size, g.size)
        hessian = LinearOperator(shape, matvec=h_op, dtype=float)
        scaled = LinearOperator(shape, matvec=lambda x, d=diagonal: x / abs(d))
        step, _ = minres(hessian, -g, M=scaled, rtol=1e-4)
        mo = mo @ mc1step.expmat(mc.unpack_uniq_var(step))
    raise AssertionError(f"{name}: the orbital gradient stays {np.linalg.norm(g):.1e}")


def least_curvature(h_op, diagonal: np.ndarray) -> float:
    """The least eigenvalue of the orbital Hessian `h_op`: the lowest three
    by Davidson, from random vectors, which have a part along every direction
    that breaks the molecule's symmetry."""
    from pyscf import lib

    start = np.random.default_rng(6312).standard_normal((diagonal.size, 3))
    converged, values, _ = lib.davidson1(
        lambda xs: [h_op(x) for x in xs],
        list(np.linalg.qr(start)[0].T),
        lambda r, e, _: r / np.maximum(abs(diagonal - e), 1e-2),
        tol=1e-8,
        tol_residual=1e-3,
        max_cycle=100,
        max_space=60,
        nroots=3,
    )
    assert all(converged), "the least curvature did not converge"
    return float(min(values))


def optimized(name: str, tree, aux, data: pathlib.Path):
    """The converged SCF object, the orbitals, and the CASSCF object, `None`
    without active orbitals."""
    from pyscf import mcscf, scf

    electrons, orbitals = row(name)["cas"]
    if row(name)["start"]:
        mf = fitted_scf(tree.mol, aux.basis, carried(name, tree, data))
    else:
        mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.basis)
        mf.conv_tol, mf.conv_tol_grad = SCF_TOL, SCF_TOL_GRAD
        mf.kernel()
        # Only a start where orbitals are active: at ethylene's 90 degrees,
        # where two configurations are degenerate, it does not converge.
        assert mf.converged or orbitals, f"{name}: the DF-RHF did not converge"
    if not orbitals:
        return mf, mf.mo_coeff, None
    mc = mcscf.CASSCF(mf, orbitals, electrons)
    assert mc.with_df is mf.with_df, f"{name}: two fitting objects"
    mc.verbose = 0
    mc.fix_spin_(shift=SPIN_SHIFT, ss=0)
    mc.kernel()
    assert mc.converged, f"{name}: the CASSCF did not converge"
    return mf, polished(name, mc, mc.mo_coeff), mc


def generate(name: str, data: pathlib.Path) -> str:
    clock = time.perf_counter()
    tree, aux = common.mole(name, data), common.aux_mole(name, data)
    electrons, n_active = row(name)["cas"]
    inactive = (tree.mol.nelectron - electrons) // 2
    occupied = inactive + n_active
    n_frozen = sum(s in FROZEN_ELEMENTS for s, _ in row(name)["atoms"])

    mf, c, mc = optimized(name, tree, aux, data)
    assert mf.with_df.auxmol.nao == aux.nao, f"{name}: another fitting set"
    d1 = np.zeros((0, 0))
    if mc:
        d1 = mc.fcisolver.make_rdm1(root(mc, c)[1], n_active, mc.nelecas)

    # The generalised Fock matrix, and its eigenvectors in the two blocks.
    core, active = c[:, :inactive], c[:, inactive:occupied]
    density = 2 * core @ core.T + active @ d1 @ active.T
    fock = mf.get_fock(dm=density)
    c = np.array(c)
    for block in (slice(0, inactive), slice(occupied, None)):
        c[:, block] = (
            c[:, block] @ np.linalg.eigh(c[:, block].T @ fock @ c[:, block])[1]
        )
    c = fix_signs(tree.coefficients_to_tree(c))
    c_pyscf = tree.coefficients_from_tree(c)
    brillouin = abs(c_pyscf[:, :inactive].T @ fock @ c_pyscf[:, occupied:]).max()

    e_scf, ci, gradient, curvature = mf.e_tot, np.ones((1, 1)), 0.0, math.inf
    if mc:
        e_scf, ci = root(mc, c_pyscf)
        g, h_op, diagonal = orbital_hessian(mc, c_pyscf, ci)
        gradient, curvature = np.linalg.norm(g), least_curvature(h_op, diagonal)
        assert curvature > CURVATURE, f"{name}: a saddle, {curvature:.2e}"
    assert max(brillouin, gradient) < GRADIENT, (name, brillouin, gradient)
    e_ref = fitted_energy(tree, aux, c_pyscf[:, :occupied], inactive, ci)
    assert abs(e_ref - e_scf) < AGREEMENT, (name, e_ref, e_scf)
    if name in WATER_POINTS:
        for line in STRETCH.read_text().splitlines():
            point = line.strip().rstrip(",")
            if point.startswith(f'{{"x":{WATER_POINTS[name]},'):
                other = json.loads(point)["e_ref"]
                assert abs(e_ref - other) < AGREEMENT, (name, e_ref, other)
                break
        else:
            raise AssertionError(f"{name}: no such point in {STRETCH}")
    if name in SAME:
        other = common.load_json(f"{SAME[name]}/reference.json", DATA)["e_ref"]
        assert abs(e_ref - other) < AGREEMENT, (name, e_ref, other)
    same = ""
    if row(name)["start"]:
        least = followed(name, tree, c_pyscf, occupied, data)
        assert least > FOLLOWED, f"{name}: another solution, overlap {least:.3f}"
        same = f"  overlap {least:.4f}"

    common.save(f"{name}/c", c, data)
    common.save(f"{name}/ci", ci, data)
    nao, nmo = c.shape
    common.write_json(
        f"{name}/reference.json",
        {
            "name": name,
            "nao": nao,
            "nmo": nmo,
            "naux": aux.nao,
            "n_frozen": n_frozen,
            "n_core": inactive - n_frozen,
            "n_active": n_active,
            "n_virtual": nmo - occupied,
            "n_active_electrons": electrons,
            "shapes": {"c": [nao, nmo], "ci": list(ci.shape)},
            "e_ref": e_ref,
            "e_nuc": float(tree.mol.energy_nuc()),
            "gradient_tol": POLISH if mc else SCF_TOL_GRAD,
        },
        data,
    )
    return (
        f"{name:15s} ({inactive - n_frozen:2d},{n_active:2d},{nmo - occupied:3d})"
        f" frozen {n_frozen} naux {aux.nao:4d}  E_ref {e_ref:.10f}"
        f"  F_iv {brillouin:.1e}  |g| {gradient:.1e}  curvature {curvature:.3f}"
        f"  n {' '.join(f'{x:.3f}' for x in np.linalg.eigvalsh(d1)[::-1])}{same}"
        f"  ({time.perf_counter() - clock:.1f} s)"
    )


def write_all(names: list[str], data: pathlib.Path) -> None:
    """`names` into `data`; its table keeps the cases already there."""
    path = data / "molecules.json"
    there = json.loads(path.read_text())["order"] if path.exists() else []
    tabled = [name for name in (*CASES, *POINTS, *CHAINS) if name in {*there, *names}]
    common.write_json("molecules.json", table(tabled), data)
    for name in names:
        print(generate(name, data), flush=True)


def check(names: list[str], every: list[str], data: pathlib.Path) -> int:
    """Regenerate `names` into a temporary directory and compare the table,
    which has `every` one, the headers and, to `CHECK_TOL`, the energies with
    those of `data`."""
    failures = []
    if common.load_json("molecules.json", data) != table(every):
        failures.append(f"{data / 'molecules.json'} is not the table here")
    worst = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        write_all(names, fresh)
        for name in names:
            got, want = (
                common.load_json(f"{name}/reference.json", d) for d in (fresh, data)
            )
            for key in ("e_ref", "e_nuc"):
                error = abs(got.pop(key) - (e := want.pop(key)))
                worst = max(worst, error)
                if error > CHECK_TOL:
                    failures.append(f"{name}: {key} off {e!r} by {error:.1e}")
            if got != want:
                failures.append(f"{name}: header {got} != {want}")
    for failure in failures:
        print(f"FAIL {failure}")
    print(
        f"--check: {len(names)} cases, the worst energy off by {worst:.1e},"
        f" {len(failures)} failures"
    )
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temporary directory and compare with data/",
    )
    parser.add_argument(
        "--curves", action="store_true", help="the points of CURVES, not CASES"
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        help="the directory written (default: data/, or data/curves/)",
    )
    parser.add_argument("names", nargs="*", help="cases (default: every one)")
    args = parser.parse_args()
    rows, home = (POINTS, DATA / "curves") if args.curves else (CASES, DATA)
    names = args.names or list(rows)
    if args.out and args.out.resolve() != home and not args.check:
        rows = rows | CHAINS
    if unknown := set(names) - set(rows):
        parser.error(f"not in the table: {sorted(unknown)} (CHAINS need --out)")
    if args.check:
        return check(names, list(rows), home)
    write_all(names, (args.out or home).resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
