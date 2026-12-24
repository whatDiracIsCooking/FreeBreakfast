#!/usr/bin/env python3
"""The cases every module of the icMRCCSD prototype runs on.

`load(name)` gives one row of `CASES` as a plain dict, built on first use
and cached as one `.npz` under `cache/` beside this file (gitignored, no
pickles); later loads read it back bitwise. A changed row is not noticed:
rebuild it (`--rebuild`).

The keys of a case, m = nc + na + nv the correlated orbitals, core, active,
virtual (`note/ic_mr_ccsd.md`, "The state"):

- `name`; `nc`, `na`, `nv` and `nfrozen` (nc is without the frozen ones);
  `nelec`, the active (alpha, beta) electrons;
- `h` (m, m), the frozen core's field in it; `g` (m, m, m, m), (pq|rs);
  `b`, the fit, g = sum_Q b[Q,p,q] b[Q,r,s];
- `ci`: the normalised active CI vector over PySCF's (alpha, beta) strings,
  a single 1 where the CAS is one CSF;
- `e_const`: the nuclear repulsion plus the frozen electrons' own energy;
- `e_ref`: <0|H|0> by PySCF's CASCI functions over every orbital;
- `e_fci`: the lowest singlet's by `direct_spin1` over h and g. Both are
  total energies, e_const in them;
- `fci`: that singlet, a state of the uncapped `Space`;
- `h_all`, `b_all`, `mo`: h and b over every orbital, the frozen ones first
  and without their field, and the orbitals (AO, nfrozen + m); `e_nuc`.

`space(state)` is its uncapped `Space`, and `reference(state)` the dict
`caspt2_reference.oracle` takes, frozen orbitals included.

A row is made by one of four functions. `tree` is a case of
`tools/emit/caspt2_reference.py`, by its `reference`. `molecule` is any
geometry, basis and CAS, at its DF-CASSCF (state-specific, the lowest
singlet) or its DF-RHF, built with the same tool's functions: a new curve
is one row per point, added to `CASES`. `repartitioned` moves the border
orbitals of a closed-shell case into the active space. `product` puts two
cases far apart. Core and virtual orbitals are canonical over the
reference's generalised Fock (`caspt2_reference.canonical`).

The generator is imported, never copied, and only when something is built:
the import takes about 40 s (block2).

Run from the repository root:

    OMP_NUM_THREADS=2 uv run --frozen --group tools python \\
        experimental/ic_mr_ccsd/states.py [--rebuild] [--only <case>]
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy
from pyscf import fci, gto
from scipy import linalg

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools" / "emit")]
import space as sp  # noqa: E402

CACHE = HERE / "cache"
SCALARS = ("nc", "na", "nv", "nfrozen", "e_nuc", "e_const", "e_ref", "e_fci")
ARRAYS = ("h", "g", "b", "ci", "fci", "h_all", "b_all", "mo")
# |H c - E c| of a stored FCI vector; its energy's error is the square.
FCI_RESIDUAL = 1e-6
# E_ref over the correlated orbitals and e_const against that over all.
FOLDING = 1e-10
BOHR = 0.529177210903  # angstrom
# H to Kr (cc-pVDZ-JKFIT, the generator's cases', has no Li).
UNIVERSAL = "def2-universal-JKFIT"
# The far pair's and its fragments'. A fitted density's charge is off by a
# little, and two such errors a distance R apart interact as their product /
# R: 8e-8 hartree for this pair with UNIVERSAL, 7e-11 with this set (6e-12
# with exact integrals).
TIGHT = "6-311plusplusgstarstar-acCD-6-6"


# ---------------------------------------------------------------- the rows


def tree(source: str, nfrozen: int) -> dict:
    """`caspt2_reference.CASES`' `source`, its `nfrozen` lowest canonical
    core orbitals frozen."""
    return {"kind": "tree", "source": source, "nfrozen": nfrozen}


def molecule(
    atoms, basis, cas, *, nfrozen=0, unit="Bohr", aux=UNIVERSAL, start=None, group=None
) -> dict:
    """A neutral singlet: `atoms` (symbol, (x, y, z)) in `unit`, `basis` a
    file of data/basis and `aux` one of data/aux_basis, both without their
    .json, and `cas` (electrons, orbitals). (0, 0) is the DF-RHF; any other
    the DF-CASSCF's lowest singlet, started from the RHF's orbitals or, with
    `start`, from that `molecule` case's, carried over to this geometry (to
    stay on one solution along a curve), with no SCF of its own. Without
    `group` no symmetry is imposed, and a saddle of the orbitals is refused,
    not descended from. With `group`, a point group of PySCF's, the CASSCF
    keeps the RHF's irreps, the CI vector is the totally symmetric singlet,
    and only a rotation inside the irreps must not lower the energy."""
    if start and group:
        raise ValueError("a start and a point group: the irreps already fix it")
    atoms = [(s, tuple(float(x) for x in r)) for s, r in atoms]
    return {
        "kind": "molecule",
        "atoms": atoms,
        "unit": unit,
        "basis": basis,
        "aux": aux,
        "cas": tuple(cas),
        "nfrozen": nfrozen,
        "start": start,
        "group": group,
    }


def repartitioned(source: str, full: int, empty: int) -> dict:
    """The one-determinant case `source` with its `full` highest core and
    `empty` lowest virtual orbitals active: the same determinant."""
    return {"kind": "repartitioned", "source": source, "full": full, "empty": empty}


def product(first: str, second: str, shift) -> dict:
    """Two `molecule` cases of the same unit, basis and fitting set, the
    second moved by `shift`, too far to overlap: the CAS is the first's,
    the second must be one determinant. The orbitals are the two cases'
    own, side by side."""
    return {"kind": "product", "parts": (first, second), "shift": tuple(shift)}


CASES = {
    "h2o_631g_cas22": tree("h2o_631g_cas22_casscf", nfrozen=1),
    # The generator's C2v solution, O 2s and the b1 lone pair active: stationary,
    # but a saddle, 0.05 hartree above the minimum `molecule` finds.
    "h2o_631g_cas44": tree("h2o_631g_cas44_casscf", nfrozen=1),
    # The generator's own: every orbital, the O 1s too, rotated by a seeded
    # exp(K), and the root plus 0.1 of a seeded random singlet.
    "h2o_631g_cas44_random": tree("h2o_631g_cas44_random", nfrozen=1),
    "h2o_631g_cas00": tree("h2o_631g_cas00_rhf", nfrozen=1),
    "h2o_631g_cas21": repartitioned("h2o_631g_cas00", full=1, empty=0),
    "h2o_631g_cas01": repartitioned("h2o_631g_cas00", full=0, empty=1),
    "h2o_631g_cas42": repartitioned("h2o_631g_cas00", full=2, empty=0),
    # Collinear He-H-H, both distances 1.2 angstrom: with no symmetry between
    # the core and the active orbitals the core's singles take part.
    "heh2_sto3g_cas22": molecule(
        [("He", (0, 0, 0)), ("H", (0, 0, 1.2)), ("H", (0, 0, 2.4))],
        "sto-3g",
        (2, 2),
        unit="Angstrom",
    ),
    # About twice the equilibrium distance.
    "h2_str_631gss_cas22": molecule(
        [("H", (0, 0, 0)), ("H", (0, 0, 2.8))], "6-31gstarstar", (2, 2)
    ),
    # caspt2_reference's LIH_R, near the ionic-covalent crossing.
    "lih_str_631g_cas22": molecule(
        [("Li", (0, 0, 0)), ("H", (0, 0, 6.0))], "6-31g", (2, 2), aux=TIGHT
    ),
    "h2_631g_cas00": molecule(
        [("H", (0, 0, 0)), ("H", (0, 0, 1.4))], "6-31g", (0, 0), aux=TIGHT
    ),
    # 100 angstrom along x, both molecules along z: LiH's dipole then has no
    # first-order interaction with H2's quadrupole, which end to end is
    # 3 mu Theta / R^4, about 1e-9 hartree.
    "lih_h2_far": product(
        "lih_str_631g_cas22", "h2_631g_cas00", (100.0 / BOHR, 0.0, 0.0)
    ),
}


# -------------------------------------------------------------- the curves

# Water's of scf_reference, at its equilibrium.
WATER = (
    ("O", (0.0, 0.0, 0.2216)),
    ("H", (0.0, 1.4309, -0.8867)),
    ("H", (0.0, -1.4309, -0.8867)),
)


def stretched_water(x: float, start: str | None = None) -> dict:
    """Water's symmetric stretch at x times the equilibrium O-H: 6-31G, O 1s
    frozen, CAS(4,4), over the generator's fitting set."""
    o = numpy.array(WATER[0][1])
    atoms = [(s, o + x * (numpy.array(r) - o)) for s, r in WATER]
    return molecule(atoms, "6-31g", (4, 4), nfrozen=1, aux="cc-pVDZ-JKFIT", start=start)


def lih(x: float, start: str | None = None) -> dict:
    """LiH at x angstrom: 6-31G, Li 1s correlated, CAS(2,2)."""
    atoms = [("Li", (0, 0, 0)), ("H", (0, 0, x))]
    return molecule(atoms, "6-31g", (2, 2), unit="Angstrom", start=start)


def rectangle(ratio: float) -> list:
    """Two H2 of bond 2 bohr, parallel, 2 / ratio bohr apart."""
    y = 2.0 / ratio
    return [("H", r) for r in ((0, 0, 0), (2, 0, 0), (0, y, 0), (2, y, 0))]


def h4(ratio: float, start: None = None) -> dict:
    """The `rectangle`, a square at ratio 1: 6-31G, CAS(2,2) in D2h. Its two
    active orbitals have different irreps, so the two configurations that
    are degenerate at the square are the CAS vector's all along. Off the
    square it is a saddle: see `h4_broken`."""
    return molecule(rectangle(ratio), "6-31g", (2, 2), start=start, group="D2h")


def h4_broken(ratio: float, start: str | None = None) -> dict:
    """The same with no symmetry: the CASSCF minimum with both active
    orbitals on one H2, the other H2 a closed shell. The first point starts
    from a trapezoid."""
    start = start or "h4_trapezoid"
    return molecule(rectangle(ratio), "6-31g", (2, 2), start=start)


def n2(x: float, start: str | None = None) -> dict:
    """N2 at x angstrom: STO-3G, both 1s frozen, CAS(6,6)."""
    atoms = [("N", (0, 0, 0)), ("N", (0, 0, x))]
    return molecule(atoms, "sto-3g", (6, 6), nfrozen=2, unit="Angstrom", start=start)


def curve(prefix: str, row, points, anchor: float | None) -> dict:
    """The cases `<prefix>_<point>` of `points` in order, added to `CASES`:
    `row(point, start)`, the point nearest `anchor` from its RHF and each
    other one started from its neighbour on that side, so the curve follows
    one solution; without an anchor no point has a start. Point to name."""
    points = [round(float(x), 4) for x in points]
    names = {x: f"{prefix}_{x:g}" for x in points}
    first = None if anchor is None else min(points, key=lambda x: abs(x - anchor))
    for k, x in enumerate(points):
        start = None
        if first is not None and x != first:
            start = names[points[k + (1 if x < first else -1)]]
        CASES[names[x]] = row(x, start)
    return names


CASES["h4_trapezoid"] = molecule(
    [("H", (0, 0, 0)), ("H", (2.6, 0, 0)), ("H", (0, 4, 0)), ("H", (1.6, 4, 0))],
    "6-31g",
    (2, 2),
)
# Curve to its points' cases.
CURVES = {
    "h2o_stretch": curve(
        "h2o_stretch", stretched_water, numpy.linspace(0.8, 3.0, 11), 1.0
    ),
    "lih": curve("lih", lih, numpy.linspace(1.0, 5.0, 11), 2.2),
    "h4": curve("h4", h4, numpy.linspace(0.5, 1.0, 11), None),
    "h4_broken": curve("h4_broken", h4_broken, numpy.linspace(0.5, 1.0, 11), 0.5),
    "n2": curve("n2", n2, numpy.linspace(0.9, 3.0, 11), 1.1),
}
# The size-consistency triple.
FRAGMENTS = {"lih_h2_far": CASES["lih_h2_far"]["parts"]}


# ------------------------------------------------------------ the building


def mean_field(name: str, row: dict) -> tuple:
    """A `molecule` row's Mole, fitting basis and converged DF-RHF, by
    `caspt2_reference.scf_of` (which reads its molecules and fitting sets by
    name)."""
    import caspt2_reference as caspt2

    key = f"ic_mr_ccsd/{name}"
    caspt2.MOLECULES[key] = (row["atoms"], row["unit"], row["group"])
    caspt2.AUX_SETS.setdefault(row["aux"], f"../aux_basis/{row['aux']}.json")
    return caspt2.scf_of(key, f"{row['basis']}.json", row["aux"])


def all_orbital(mol, mf, mo, ci, cas) -> dict:
    """The generator's reference dict over every orbital, canonical."""
    import caspt2_reference as caspt2

    nelecas, na = cas
    mo = numpy.asarray(mo)
    return caspt2.canonical(
        {
            "h": mo.T @ mf.get_hcore() @ mo,
            "b": caspt2.b_blocks(mf, mo),
            "mo": mo,
            "ci": numpy.asarray(ci),
            "ncore": (mol.nelectron - nelecas) // 2,
            "nact": na,
            "nelecas": (nelecas // 2,) * 2,
            "e_nuc": float(mol.energy_nuc()),
        }
    )


def started(name: str, row: dict) -> tuple:
    """`mean_field`'s three, the RHF unrun and carrying the orbitals of the
    case `row["start"]`: its AO coefficients (the same atoms in the same
    basis, elsewhere), orthonormalised symmetrically here."""
    import caspt2_reference as caspt2
    from casscf_gradient_reference import fitted_scf

    before = CASES[row["start"]]
    symbols = [s for s, _ in row["atoms"]]
    same = symbols == [s for s, _ in before["atoms"]]
    assert same and row["basis"] == before["basis"], f"{name}: another molecule"
    basis = caspt2.pyscf_basis(f"{row['basis']}.json", set(symbols))
    auxbasis = caspt2.pyscf_basis(f"../aux_basis/{row['aux']}.json", set(symbols))
    mol = gto.M(atom=row["atoms"], unit=row["unit"], basis=basis, verbose=0)
    mo = load(row["start"])["mo"]
    values, vectors = numpy.linalg.eigh(mo.T @ mol.intor("int1e_ovlp") @ mo)
    mo = mo @ (vectors / numpy.sqrt(values)) @ vectors.T
    return mol, auxbasis, fitted_scf(mol, auxbasis, mo)


def casscf(name: str, row: dict, mol, auxbasis, mf) -> tuple:
    """The lowest singlet's DF-CASSCF orbitals and CI vector from mf's
    orbitals, Newton polished to the generator's |g| < 1e-10 at a minimum of
    the orbitals (of the symmetric ones, with a point group)."""
    import caspt2_reference as caspt2
    from nevpt2_reference import polish_symmetric

    nelecas, na = row["cas"]
    mc = caspt2.casscf(mf, na, nelecas, [1.0])
    assert mc.with_df is mf.with_df, f"{name}: two fitting objects"
    mc.fix_spin_(shift=caspt2.SPIN_SHIFT, ss=0)
    caspt2.optimize(mc, mc.kernel, mf.mo_coeff)
    assert mc.converged, f"{name}: mc1step did not converge"
    caspt2.check_aux(name, mc, mol, auxbasis)
    if row["group"]:
        mo = polish_symmetric(name, mc, mc.mo_coeff)
    else:
        mo = caspt2.polish(name, mc, mc.mo_coeff, [1.0])
    _, vectors, _ = caspt2.spin_roots(mc, mo, 1)
    ci = numpy.asarray(vectors[0])
    return mo, caspt2.signed(ci.reshape(-1, 1)).reshape(ci.shape)


def build_molecule(name: str, row: dict) -> dict:
    mol, auxbasis, mf = (started if row["start"] else mean_field)(name, row)
    if row["cas"] == (0, 0):
        mo, ci = mf.mo_coeff, numpy.ones((1, 1))
    else:
        mo, ci = casscf(name, row, mol, auxbasis, mf)
    return all_orbital(mol, mf, mo, ci, row["cas"])


def build_product(name: str, row: dict) -> dict:
    """Of the pair's own SCF only the one-electron integrals and the fit are
    used."""
    one, two = (CASES[p] for p in row["parts"])
    for key in ("unit", "basis", "aux"):
        assert one[key] == two[key], f"{name}: the parts' {key} differ"
    a, b = (load(p) for p in row["parts"])
    assert b["na"] == 0, f"{name}: {b['name']} has active orbitals"
    moved = [(s, tuple(numpy.add(r, row["shift"]))) for s, r in two["atoms"]]
    pair = one | {"atoms": one["atoms"] + moved}
    mol, _, mf = mean_field(name, pair)
    core_a, core_b = a["nfrozen"] + a["nc"], b["nfrozen"] + b["nc"]
    occupied_a, n = core_a + a["na"], a["mo"].shape[1]
    order = [
        *range(core_a),
        *range(n, n + core_b),
        *range(core_a, occupied_a),
        *range(occupied_a, n),
        *range(n + core_b, n + b["mo"].shape[1]),
    ]
    mo = linalg.block_diag(a["mo"], b["mo"])[:, order]
    overlap = mo.T @ mol.intor("int1e_ovlp") @ mo
    assert abs(overlap - numpy.eye(len(order))).max() < 1e-10, f"{name}: overlap"
    return all_orbital(mol, mf, mo, a["ci"], one["cas"])


def repartition(source: dict, full: int, empty: int) -> dict:
    """The case with other orbitals active and nothing else changed."""
    if source["na"] or full > source["nc"] or empty > source["nv"]:
        raise ValueError(f"{source['name']}: no {full} full, {empty} empty")
    return source | {
        "nc": source["nc"] - full,
        "na": full + empty,
        "nv": source["nv"] - empty,
        "nelec": (full, full),
        "ci": _lowest_determinant(full + empty, full),
    }


def _lowest_determinant(na: int, n: int) -> numpy.ndarray:
    """The CI vector with the lowest n of na orbitals doubly occupied."""
    strings = fci.cistring.num_strings(na, n)
    ci = numpy.zeros((strings, strings))
    ci[0, 0] = 1.0
    return ci


def fold(ref: dict, nfrozen: int) -> dict:
    """The case of an all-orbital reference dict: the frozen orbitals out of
    h, g and b and into h's field and e_const, both energies made."""
    import caspt2_reference as caspt2

    h, b, nc, na = ref["h"], ref["b"], ref["ncore"] - nfrozen, ref["nact"]
    f, rest = slice(0, nfrozen), slice(nfrozen, None)
    j = numpy.einsum("Qpq,Qff->pq", b, b[:, f, f])
    k = numpy.einsum("Qpf,Qqf->pq", b[:, :, f], b[:, :, f])
    folded = h + 2 * j - k
    e_const = ref["e_nuc"] + numpy.trace(h[f, f]) + numpy.trace(folded[f, f])
    kept = b[:, rest, rest]
    m = kept.shape[1]
    flat = kept.reshape(-1, m * m)
    g = (flat.T @ flat).reshape((m,) * 4)
    state = {
        "nc": nc,
        "na": na,
        "nv": m - nc - na,
        "nfrozen": nfrozen,
        "nelec": tuple(int(n) for n in ref["nelecas"]),
        "h": folded[rest, rest],
        "g": g,
        "b": kept,
        "ci": numpy.asarray(ref["ci"]),
        "e_nuc": ref["e_nuc"],
        "e_const": float(e_const),
        "e_ref": caspt2.pyscf_energy(ref),
        "h_all": h,
        "b_all": b,
        "mo": numpy.asarray(ref["mo"]),
    }
    return state | full_ci(state)


def full_ci(state: dict) -> dict:
    """`fci` and `e_fci`: the lowest singlet by PySCF's `direct_spin1` over
    h and g, started from the reference."""
    where = space(state)
    c0 = where.embed(state["ci"])
    h, g = state["h"], state["g"]
    miss = numpy.vdot(c0, where.apply_h(c0, h, g)) + state["e_const"] - state["e_ref"]
    assert abs(miss) < FOLDING, f"<0|H|0> misses E_ref by {miss:.1e}"
    nelec = tuple(state["nc"] + k for k in state["nelec"])
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-13
    solver.conv_tol_residual = FCI_RESIDUAL / 10
    solver.lindep = 1e-18
    solver.max_cycle = 300
    solver = fci.addons.fix_spin_(solver, shift=1.0, ss=0)
    solver.verbose = 0
    e, c = solver.kernel(h, g, where.m, nelec, ci0=c0)
    c = numpy.asarray(c).reshape(where.shape)
    residual = numpy.linalg.norm(where.apply_h(c, h, g) - e * c)
    assert residual < FCI_RESIDUAL, f"the FCI's residual is {residual:.1e}"
    s2 = fci.spin_op.spin_square0(c, where.m, nelec)[0]
    assert abs(s2) < 1e-8, f"the FCI root has <S^2> {s2:.1e}"
    return {"fci": c, "e_fci": float(e + state["e_const"])}


def build(name: str) -> dict:
    """The case of the row `CASES[name]`, made anew (the cases it is made
    from come from the cache)."""
    row = CASES[name]
    if row["kind"] == "repartitioned":
        state = repartition(load(row["source"]), row["full"], row["empty"])
    elif row["kind"] == "tree":
        import caspt2_reference as caspt2

        state = fold(caspt2.reference(row["source"])[0], row["nfrozen"])
    elif row["kind"] == "molecule":
        state = fold(build_molecule(name, row), row["nfrozen"])
    else:
        nfrozen = {CASES[p]["nfrozen"] for p in row["parts"]}
        assert nfrozen == {0}, f"{name}: a product's parts freeze nothing"
        state = fold(build_product(name, row), 0)
    return state | {"name": name}


# --------------------------------------------------------------- the cache


def path(name: str) -> pathlib.Path:
    return CACHE / f"{name}.npz"


def save(state: dict) -> None:
    CACHE.mkdir(exist_ok=True)
    keys = (*SCALARS, *ARRAYS, "nelec")
    # Written aside and moved, so an interrupted build leaves no half file.
    aside = CACHE / f".{state['name']}.{time.time_ns()}.npz"
    numpy.savez(aside, **{k: numpy.asarray(state[k]) for k in keys})
    aside.replace(path(state["name"]))


def load(name: str) -> dict:
    """The case `name` from the cache, built first if it is not there."""
    if name not in CASES:
        raise KeyError(f"{name}: not one of {', '.join(CASES)}")
    if not path(name).exists():
        save(build(name))
    with numpy.load(path(name), allow_pickle=False) as f:
        state = {"name": name}
        state |= {k: f[k].item() for k in SCALARS}
        state |= {k: f[k] for k in ARRAYS}
        state["nelec"] = tuple(int(k) for k in f["nelec"])
    return state


def space(state: dict) -> sp.Space:
    """The case's uncapped determinant space."""
    return sp.Space(state["nc"], state["na"], state["nv"], state["nelec"])


def reference(state: dict) -> dict:
    """The case as `caspt2_reference`'s reference dict over every orbital,
    `nfrozen` of its core ones to be left uncorrelated."""
    ncore = state["nfrozen"] + state["nc"]
    return {
        "h": state["h_all"],
        "b": state["b_all"],
        "mo": state["mo"],
        "ci": state["ci"],
        "ncore": ncore,
        "nact": state["na"],
        "nfrozen": state["nfrozen"],
        "nelectron": 2 * ncore + sum(state["nelec"]),
        "nelecas": state["nelec"],
        "e_nuc": state["e_nuc"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true", help="ignore the cache")
    parser.add_argument("--only", choices=CASES)
    args = parser.parse_args()
    for name in [args.only] if args.only else CASES:
        start = time.perf_counter()
        built = args.rebuild or not path(name).exists()
        if built:
            save(build(name))
        seconds = time.perf_counter() - start
        state = load(name)
        print(
            f"{name}: nc {state['nc']} na {state['na']} nv {state['nv']} "
            f"frozen {state['nfrozen']} nelec {state['nelec']}, "
            f"{state['fci'].size} determinants, E_ref {state['e_ref']:.10f} "
            f"E_FCI {state['e_fci']:.10f}"
            + (f", built in {seconds:.1f} s" if built else ""),
            flush=True,
        )


if __name__ == "__main__":
    main()
