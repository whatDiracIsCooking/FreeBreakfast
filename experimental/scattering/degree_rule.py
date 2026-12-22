"""The README's Lebedev-degree rule, scored: degree against s times the diameter.

    uv run --group tools python experimental/scattering/degree_rule.py WORKDIR

Writes each case's inputs with driver.py, then evaluates every state's signal
at 40 magnitudes over 0.3-10 1/A on every Lebedev grid from degree 3 up, past
both the 1e-8 agreement and the rule's degree. Everything reported is read off
that ladder of grids: the degree each magnitude needs at each tolerance (from
which every finer pair agrees; the coarser of the first such pair), the rule's
round-one misses, its overshoot in grid levels, the least-squares fit, and
where a loop started at degree 3 stops. Inputs and ladders already in WORKDIR
are reused.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import scattering as sc
from bench import AMMONIA, HERE, THREAD_VARS, _methyl, _methylene, butanone, child
from pyscf.data.nist import BOHR

DEGREES = np.array(sc.LEBEDEV_DEGREES)
S_ANG = np.linspace(0.3, 10.0, 40)
TOLS = (1e-5, 1e-6, 1e-8)


# ---------------------------------------------------------------------------
# Geometries (angstrom), idealised
# ---------------------------------------------------------------------------


def polyyne(n: int) -> list:
    """H-(C#C)n-H along z."""
    z, out = 0.0, [("H", (0, 0, -1.06))]
    for _ in range(n):
        out += [("C", (0, 0, z)), ("C", (0, 0, z + 1.21))]
        z += 1.21 + 1.37
    return [*out, ("H", (0, 0, z - 1.37 + 1.06))]


def benzene() -> list:
    out = []
    for k in range(6):
        c, s = math.cos(math.pi / 3 * k), math.sin(math.pi / 3 * k)
        out += [("C", (1.39 * c, 1.39 * s, 0)), ("H", (2.48 * c, 2.48 * s, 0))]
    return out


def cyclobutanone() -> list:
    """An idealised planar ring."""
    h = 1.10
    out = [("C", (0, h, 0)), ("C", (h, 0, 0)), ("C", (0, -h, 0)), ("C", (-h, 0, 0))]
    out.append(("O", (0, h + 1.20, 0)))
    for x, y in ((1, 0), (0, -1), (-1, 0)):
        out += [("H", (x * (h + 0.62), y * (h + 0.62), z)) for z in (0.89, -0.89)]
    return out


TETRAHEDRON = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)], float)
OCTAHEDRON = np.array([v for e in np.eye(3) for v in (e, -e)])


def neopentane() -> list:
    centre = np.zeros(3)
    carbons = 1.54 / math.sqrt(3) * TETRAHEDRON
    out = [("C", centre)] + [("C", c) for c in carbons]
    return out + [("H", h) for c in carbons for h in _methyl(c, centre)]


def cubane() -> list:
    corners = [(x, y, z) for x in (1, -1) for y in (1, -1) for z in (1, -1)]
    out = []
    for v in np.array(corners, float):
        out += [("C", 0.785 * v), ("H", (0.785 + 1.09 / math.sqrt(3)) * v)]
    return out


def adamantane() -> list:
    """The diamond lattice's cage: four CH on a tetrahedron, six CH2."""
    t = 1.54 / math.sqrt(3)
    ch, ch2 = t * TETRAHEDRON, 2 * t * OCTAHEDRON
    out = [("C", c) for c in ch] + [("C", c) for c in ch2]
    out += [("H", c * (1 + 1.09 / 1.54)) for c in ch]
    for c in ch2:
        a, b = (p for p in ch if np.linalg.norm(p - c) < 1.6)
        out += [("H", h) for h in _methylene(c, a, b)]
    return out


def sf6() -> list:
    return [("S", np.zeros(3))] + [("F", 1.56 * v) for v in OCTAHEDRON]


def tetrahalide(halogen: str, bond: float) -> list:
    ends = bond / math.sqrt(3) * TETRAHEDRON
    return [("C", np.zeros(3))] + [(halogen, v) for v in ends]


def rotated(atoms: list) -> list:
    """The same molecule off the Lebedev grids' octahedral axes."""
    q = np.array([0.8, 0.3, -0.4, 0.33])
    w, x, y, z = q / np.linalg.norm(q)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    r = np.eye(3) + 2 * w * k + 2 * k @ k
    return [(a, r @ np.asarray(p, float)) for a, p in atoms]


@dataclass
class Case:
    name: str
    atoms: str | list
    group: str  # one of GROUPS
    basis: str = "cc-pvdz"
    ncas: int = 2
    nelecas: int = 2
    nroots: int = 2

    def atom_string(self) -> str:
        if isinstance(self.atoms, str):
            return self.atoms
        return "; ".join(f"{a} {x:.6f} {y:.6f} {z:.6f}" for a, (x, y, z) in self.atoms)


# "first": #4820's own cases, which 0.82 s D + 16 was fitted to. "second": not
# in that fit; the intercept was refitted over both. "check": neither fit's.
GROUPS = ("first", "second", "check")

CASES = [
    Case("butanone", butanone(), "second", "aug-cc-pvdz", 8, 10, 3),
    Case("adamantane", adamantane(), "second"),
    Case("neopentane", neopentane(), "second"),
    Case("cubane", cubane(), "second"),
    Case("sf6", sf6(), "second"),
    Case("sf6_rotated", rotated(sf6()), "second"),
    Case("cbr4", tetrahalide("Br", 1.94), "second"),
    Case("nh3", AMMONIA, "first"),
    Case("c2h2", polyyne(1), "first"),
    Case("c4h2", polyyne(2), "first"),
    Case("c6h2", polyyne(3), "first"),
    Case("c8h2", polyyne(4), "first"),
    Case("benzene", benzene(), "first"),
    Case("cyclobutanone", cyclobutanone(), "first"),
    Case("cyclobutanone_aug", cyclobutanone(), "first", "aug-cc-pvdz", 4, 4, 3),
    Case("cf4", tetrahalide("F", 1.32), "check"),
    Case("ccl4", tetrahalide("Cl", 1.77), "check"),
    Case("neopentane_rotated", rotated(neopentane()), "check"),
    Case("cubane_rotated", rotated(cubane()), "check"),
]


# ---------------------------------------------------------------------------
# The ladder of grids
# ---------------------------------------------------------------------------


def write_case(case: Case, work: Path, threads: int) -> None:
    out = work / case.name
    if (out / "input.json").exists():
        return
    wall, text = child(
        [sys.executable, str(HERE / "driver.py"), "--atoms", case.atom_string(),
         "--basis", case.basis, "--ncas", str(case.ncas),
         "--nelecas", str(case.nelecas), "--nroots", str(case.nroots),
         "--out", str(out)],
        threads=threads,
    )  # fmt: skip
    print(f"{case.name}: driver {wall:.0f} s; {text.splitlines()[-1]}", flush=True)


def pair_change(el: np.ndarray, inel: np.ndarray) -> np.ndarray:
    """scatter()'s test between neighbouring grids, as a fraction of I_tot.

    el and inel are (ndegree, nstate); entry k compares degrees k and k + 1.
    """
    change = np.maximum(np.abs(np.diff(el, axis=0)), np.abs(np.diff(inel, axis=0)))
    return change.max(axis=1) / np.abs(el + inel)[1:].max(axis=1)


_target: sc.Target


def _load(path: Path) -> None:
    global _target
    _target = sc.load_target(path)


def _ladder_at(s_ang: float) -> np.ndarray:
    """pair_change at one magnitude, NaN past the last grid evaluated."""
    s = s_ang * BOHR
    top = sc.start_level(_target.mol, s, min(TOLS)) + 3
    out = np.full(len(DEGREES) - 1, np.nan)
    el, inel = [], []
    for k, degree in enumerate(DEGREES):
        sig = sc.signals_at(_target, s, int(degree), max_memory_mb=700.0)
        el.append(sig["el"])
        inel.append(sig["inel"])
        if k:
            out[:k] = pair_change(np.array(el), np.array(inel))
            if k >= top and out[k - 1] <= min(TOLS):
                break
    return out


def ladder(case: Case, work: Path, jobs: int) -> tuple[float, np.ndarray]:
    """The case's diameter (angstrom) and pair_change, (ns, ndegree - 1)."""
    path = work / case.name / "input.json"
    store = work / case.name / "ladder.npy"
    if not store.exists():
        # One thread a process: the magnitudes run in parallel instead. Spawned,
        # so that each worker's BLAS reads the environment as it loads.
        os.environ.update(dict.fromkeys(THREAD_VARS, "1"))
        with get_context("spawn").Pool(jobs, _load, (path,)) as pool:
            # Largest s first: they are the longest.
            rows = pool.map(_ladder_at, S_ANG[::-1], chunksize=1)
        np.save(store, np.array(rows[::-1]))
    # Past the last grid evaluated: agreed, since the ladder ends on a pair that
    # agrees to the tightest tolerance.
    change = np.nan_to_num(np.load(store), nan=0.0)
    return sc.diameter(sc.load_target(path).mol) * BOHR, change


# ---------------------------------------------------------------------------
# What the ladder says
# ---------------------------------------------------------------------------


def needed(change: np.ndarray, tol: float) -> np.ndarray:
    """Per s, the level from which every evaluated pair up agrees to tol."""
    return np.array([1 + np.flatnonzero(row > tol).max(initial=-1) for row in change])


def first_agreeing(change: np.ndarray, tol: float) -> np.ndarray:
    """Per s, the level at which a loop started at degree 3 stops."""
    return np.array([np.flatnonzero(row <= tol)[0] for row in change])


def sequential(change: np.ndarray, tol: float) -> np.ndarray:
    """Per s, the level the never-descending loop from degree 3 stops at."""
    level, out = 0, []
    for row in change:
        while row[level] > tol:
            level += 1
        out.append(level)
    return np.array(out)


def rule_levels(diameter: float, intercept: float) -> np.ndarray:
    """start_level() at every magnitude, for any intercept; diameter in angstrom."""
    level = np.searchsorted(DEGREES, sc.RULE_SLOPE * S_ANG * diameter + intercept)
    return np.minimum(level, len(DEGREES) - 2)


def misses(diameter: float, change: np.ndarray, intercept: float, tol: float) -> int:
    """Magnitudes at which the rule's grid and the next one up disagree."""
    level = rule_levels(diameter, intercept)
    return int(np.sum(change[np.arange(len(S_ANG)), level] > tol))


def report(cases: list[Case], data: dict, tol: float) -> None:
    b_rule = sc.rule_intercept(tol)
    print(
        f"\ntol {tol:g}. Misses at intercept 16 and at the tool's {b_rule:.1f}; the\n"
        "smallest intercept without one; levels the tool's start is above the\n"
        "degree needed (mean, max); the degree needed at 0.3, 2.5, 5, 7.5, 10 1/A"
    )
    at = [int(np.argmin(np.abs(S_ANG - s))) for s in (0.3, 2.5, 5, 7.5, 10)]
    for c in cases:
        d, change = data[c.name]
        need = needed(change, tol)
        free = next(b for b in np.arange(0, 60, 0.5) if not misses(d, change, b, tol))
        over = rule_levels(d, b_rule) - need
        print(
            f"  {c.name:18s} {c.group:6s} D={d:5.2f}  {misses(d, change, 16, tol):2d} "
            f"{misses(d, change, b_rule, tol):2d}  {free:4.1f}  "
            f"{over.mean():4.1f} {over.max()}  {DEGREES[need[at]]}"
        )
    for group in GROUPS:
        chosen = [data[c.name] for c in cases if c.group == group]
        if not chosen:
            continue
        x = np.concatenate([S_ANG * d for d, _ in chosen])
        y = np.concatenate([DEGREES[needed(change, tol)] for _, change in chosen])
        (a, b), res, *_ = np.linalg.lstsq(
            np.stack([x, np.ones_like(x)], 1), y, rcond=None
        )
        rms = math.sqrt(res[0] / len(x))
        print(f"  degree needed, {group}: {a:.2f} s D + {b:.1f}, rms {rms:.1f}")
    need = np.concatenate([needed(data[c.name][1], tol) for c in cases])
    for label, stop in (("ascending", sequential), ("fresh", first_agreeing)):
        got = np.concatenate([stop(data[c.name][1], tol) for c in cases])
        print(
            f"  a loop from degree 3, {label}: of {len(need)} magnitudes, stops above "
            f"the degree needed at {np.sum(got > need)}, below at {np.sum(got < need)}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("workdir", type=Path)
    ap.add_argument("--cases", nargs="*", help="names (default: all)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    cases = [c for c in CASES if not args.cases or c.name in args.cases]
    args.workdir.mkdir(parents=True, exist_ok=True)
    with ThreadPool(2) as pool:
        pool.map(
            lambda c: write_case(c, args.workdir, max(1, args.jobs // 2)),
            cases,
            chunksize=1,
        )
    data = {c.name: ladder(c, args.workdir, args.jobs) for c in cases}
    for tol in TOLS:
        report(cases, data, tol)
    return 0


if __name__ == "__main__":
    sys.exit(main())
