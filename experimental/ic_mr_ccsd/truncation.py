#!/usr/bin/env python3
"""The truncation ladder of `note/ic_mr_ccsd.md`, "Truncation": the relaxed
energy at every pair of orders (residual, energy) from (1, 1) to the
terminating (8, 4), against the exact one and FCI, over `NAMES`.

`run(name)` makes one case's table and writes `results/truncation/<name>.json`:

- `case`, `eta`, `e_ref`, `e_fci`, `size` (determinants);
- `exact`: the row at order None, started from nothing;
- `pairs`: a row per pair, each started from the exact solution, so each is
  the solution of its equations next to that one;
- `terms`: what the commutator series still misses at that solution, over
  n = 0 to 8: `residual`, the norm of R~^(n) - R~, and `energy`, E^(n) - E,
  both of `hbar.hbar`'s series with no term left out;
- `ends`: the least n from which each is under TERMINATED.

A row has `order` (null, or the pair), `converged`, `residual` (|R~|, null
where it is no longer finite), `complex`, `energy`, `exact` and `fci` (the
energy less those two; `fci` alone in the exact row), `macro` and
`iterations`, `kept` (functions in all) and `same` (as many in every class
as in the exact row: a metric eigenvalue that crosses the cut moves the
energy by itself). Energies are total, in hartree. A row that did not
converge is in the table with the residual it ended at.

`verdict(tables)` is the least pair under each of `BARS` on every case,
least by the sum of the two orders, then by the residual's.

Run from the repository root, one case at a time or all:

    OMP_NUM_THREADS=2 uv run --frozen --group tools python \\
        experimental/ic_mr_ccsd/truncation.py [--case <name>] [--show]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy
import solve
import states
from hbar import hbar
from operators import project_t
from pyscf import gto

RESULTS = pathlib.Path(__file__).resolve().parent / "results" / "truncation"
ETA = 1e-6
TERMINATING = (8, 4)
PAIRS = [
    (r, e) for r in range(1, TERMINATING[0] + 1) for e in range(1, TERMINATING[1] + 1)
]
BARS = (1e-4, 1e-5)
# The series has ended where it misses less than this.
TERMINATED = 1e-12

# ---------------------------------------------------------------- the cases

# scf_reference's WATER, bohr: the equilibrium.
WATER = (
    ("O", (0.0, 0.0, 0.2216)),
    ("H", (0.0, 1.4309, -0.8867)),
    ("H", (0.0, -1.4309, -0.8867)),
)
STRETCHES = (1.0, 1.5, 2.0, 2.5, 3.0)


def stretched(x: float) -> str:
    return f"water_sym_{x}"


def stretch(x: float, start: str | None) -> dict:
    """Water with both O-H bonds x times the equilibrium's: 6-31G, O 1s
    frozen, CAS(4,4)."""
    o = numpy.array(WATER[0][1])
    atoms = [(s, o + x * (numpy.array(r) - o)) for s, r in WATER]
    return states.molecule(
        atoms, "6-31g", (4, 4), nfrozen=1, aux="cc-pVDZ-JKFIT", start=start
    )


def load(name: str) -> dict:
    """`states.load`, and a point of the stretch that is not cached yet built
    here: its CASSCF starts from the point before it, whose orbitals are
    orthonormalised at the new geometry. No RHF is run there: PySCF's does
    not converge at twice the equilibrium."""
    row = states.CASES[name]
    fresh = name in map(stretched, STRETCHES) and row["start"]
    if fresh and not states.path(name).exists():
        states.save(build(name, row))
    return states.load(name)


def build(name: str, row: dict) -> dict:
    import caspt2_reference as caspt2
    from casscf_gradient_reference import fitted_scf

    symbols = {s for s, _ in row["atoms"]}
    basis = caspt2.pyscf_basis(f"{row['basis']}.json", symbols)
    aux = caspt2.pyscf_basis(f"../aux_basis/{row['aux']}.json", symbols)
    mol = gto.M(atom=row["atoms"], unit=row["unit"], basis=basis, verbose=0)
    # The same basis functions, moved.
    mo = load(row["start"])["mo"]
    values, vectors = numpy.linalg.eigh(mo.T @ mol.intor("int1e_ovlp") @ mo)
    mf = fitted_scf(mol, aux, mo @ (vectors / numpy.sqrt(values)) @ vectors.T)
    mo, ci = states.casscf(name, row | {"start": None}, mol, aux, mf)
    whole = states.all_orbital(mol, mf, mo, ci, row["cas"])
    return states.fold(whole, row["nfrozen"]) | {"name": name}


# Each point starts from the one before it.
for _x, _start in zip(STRETCHES, (None, *map(stretched, STRETCHES)), strict=False):
    states.CASES[stretched(_x)] = stretch(_x, _start)

NAMES = (
    "h2o_631g_cas22",
    "h2o_631g_cas44",
    "lih_str_631g_cas22",
    *map(stretched, STRETCHES),
)


# --------------------------------------------------------------- the tables


def number(x: float) -> float | None:
    """`x` for the table: 12 decimals, None where it is not finite."""
    return round(float(x), 12) + 0.0 if math.isfinite(x) else None


def row(state: dict, order, out: dict, exact: dict | None) -> dict:
    residual = out["history"][-1]
    entry = {
        "order": order,
        "converged": out["converged"],
        "residual": float(f"{residual:.1e}") if math.isfinite(residual) else None,
        "complex": out["complex"],
        "energy": number(out["energy"]),
        "exact": number(out["energy"] - exact["energy"]) if exact else None,
        "fci": number(out["energy"] - state["e_fci"]),
        "macro": len(out["macro"]),
        "iterations": out["iterations"],
        "kept": out["basis"].size,
        "same": exact is None or out["kept"] == exact["kept"],
    }
    if exact is None:
        del entry["exact"], entry["same"]
    return entry


def terms(state: dict, out: dict) -> dict:
    """What the series misses at the solution `out`, by its last order."""
    space = states.space(state)
    c = space.embed(out["ci"])

    def at(order):
        x = hbar(space, out["amps"], c, state["h"], state["g"], order)
        raw = project_t(space, c, x)
        return out["basis"].to_orthogonal(raw), numpy.vdot(c, x)

    r, e = at(None)
    missing = [at(n) for n in range(TERMINATING[0] + 1)]
    return {
        "residual": [float(f"{numpy.linalg.norm(x - r):.1e}") for x, _ in missing],
        "energy": [float(f"{y - e:.1e}") for _, y in missing],
    }


def ends(missing: list) -> int:
    """The least order from which every entry of `missing` is under
    TERMINATED."""
    over = [n for n, x in enumerate(missing) if abs(x) >= TERMINATED]
    return over[-1] + 1 if over else 0


def table(name: str, pairs=PAIRS, eta: float = ETA) -> dict:
    """The case's table, as the module's docstring has it."""
    state = load(name)

    def solved(order, exact=None):
        begin = time.perf_counter()
        out = solve.icmrccsd(state, order, eta, start=exact)
        entry = row(state, order, out, exact)
        seconds = time.perf_counter() - begin
        print(f"{name} {json.dumps(entry)} {seconds:.1f} s", flush=True)
        return out, entry

    exact, first = solved(None)
    missing = terms(state, exact)
    return {
        "case": name,
        "eta": eta,
        "e_ref": number(state["e_ref"]),
        "e_fci": number(state["e_fci"]),
        "size": int(state["fci"].size),
        "exact": first,
        "terms": missing,
        "ends": {k: ends(v) for k, v in missing.items()},
        "pairs": [solved(pair, exact)[1] for pair in pairs],
    }


def path(name: str) -> pathlib.Path:
    return RESULTS / f"{name}.json"


def run(name: str) -> dict:
    out = table(name)
    text = json.dumps(out, separators=(",", ":"), allow_nan=False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path(name).write_text(text.replace('{"order"', '\n{"order"') + "\n")
    return out


def read(name: str) -> dict:
    return json.loads(path(name).read_text())


def worst(tables: list) -> dict:
    """Pair to (|E - E_exact|, case), the largest over the tables; infinite
    where a case did not converge."""
    out = {pair: (0.0, "") for pair in PAIRS}
    for t in tables:
        for entry in t["pairs"]:
            pair = tuple(entry["order"])
            miss = abs(entry["exact"]) if entry["converged"] else math.inf
            out[pair] = max(out[pair], (miss, t["case"]))
    return out


def verdict(tables: list) -> dict:
    """Bar to (pair, the largest |E - E_exact| there, its case)."""
    order = sorted(PAIRS, key=lambda p: (sum(p), p[0]))
    found = worst(tables)
    return {
        bar: next((p, *found[p]) for p in order if found[p][0] < bar) for bar in BARS
    }


# ------------------------------------------------------------------ the CLI


def show(tables: list) -> None:
    """E - E_exact in microhartree, a column per energy order: `!` marks a
    row that did not converge, `~` one with other kept counts."""
    for t in tables:
        exact = t["exact"]
        print(
            f"{t['case']}: E - E_FCI {exact['fci']:.3e}, exact "
            f"{'converged' if exact['converged'] else 'NOT converged'} in "
            f"{exact['macro']} macro, {exact['iterations']} updates, kept "
            f"{exact['kept']}, series ends {t['ends']}"
        )
        for r in range(1, TERMINATING[0] + 1):
            cells = []
            for entry in t["pairs"]:
                if entry["order"][0] != r:
                    continue
                miss = entry["exact"]
                text = "none" if miss is None else f"{1e6 * miss:.4f}"
                text += "" if entry["converged"] else "!"
                text += "" if entry["same"] else "~"
                cells.append(f"{text:>14} ({entry['iterations']:>3})")
            print(f"  {r}" + "".join(cells))
    print("the largest over the cases:")
    for pair, (miss, name) in worst(tables).items():
        print(f"  {pair} {miss:.3e} {name}")
    for bar, (pair, miss, name) in verdict(tables).items():
        print(f"under {bar:.0e}: {pair}, {miss:.2e} on {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=NAMES, action="append")
    parser.add_argument("--show", action="store_true", help="only print the results")
    args = parser.parse_args()
    names = args.case or NAMES
    if not args.show:
        for name in names:
            run(name)
    show([read(name) for name in names])


if __name__ == "__main__":
    main()
