#!/usr/bin/env python3
"""Write fb-grid's excited-state goldens (.../tests/data/ks_excited.json).

The two lowest singlet states, Tamm-Dancoff (TDA) and full (TDDFT), of
`reference_ks_scf.py`'s density-fitted closed-shell SCFs (its molecules,
functionals, SSF grids at levels 1 and 3 and cutoffs), by
`reference_ks_response.py`'s dense A and B over the fitted integrals. Per
molecule, functional, level and approximation:

- each state's excitation energy at `ks_scf`'s stored D; at level 1 it is
  `ks_response.json`'s to `RESPONSE_BAR`;
- its total energy, the SCF's plus the excitation's, at `OFFSETS` times
  `STEP` along three seeded unit directions, the SCF reconverged and the grid
  rebuilt at each, and the five-point difference of those: the gradient's
  projection on the direction, the reference;
- its relaxed dipole, the excited state's less the ground state's;
- `analytic_gradient`, which is no reference.

**PySCF has no gradient of a density-fitted TDDFT**: 2.14.0's constructor
refuses one. `analytic_gradient` is its code with that refusal stepped over:
the response is over the fitted integrals, the derivative two-electron
integrals are the exact ones, and the grid's points and weights are held. It
is off the difference by the fit's error and the grid's response together,
`analytic_gap`.

**The relaxed dipole** is `-tr(P r)` of the relaxed difference density that
code forms on its way (`dmz1doo`: the unrelaxed one and the Z-vector's), over
the fitted integrals, its Z-vector solved to `Z_TOL`. At level 1 it is held
to the five-point difference of the excitation energy in a uniform field
(`FIELD_BAR`).

**A state is followed by overlap**: of the transition densities `X + Y` and
`X - Y` over Loewdin-orthogonalised AOs, those of the reference geometry
against every state's at the displaced one (`FOLLOWED` of them). A state that
is not in its own place at every point of the stencil, or whose overlap is
under `OVERLAP_BAR`, crosses another: it is left out of `states` and named in
`dropped`.

**The step**, `STEP`, is 2.5e-4 bohr. The three- and five-point rules differ
by h^2 E'''/6, and E'''/6 was seen to reach 0.22 hartree/bohr^3 on
formaldehyde: 2e-7 at 1e-3, over `DIFFERENCE_BAR`, and 1.4e-8 at this step.
The five-point rule multiplies an energy's error by 1.5/h, 6000 bohr^-1, so
the SCFs are taken to a commutator of `CONV_TOL_GRAD`, ten times under
`ks_scf`'s, an excitation energy being first order in it: an error of 1e-12
hartree is 6e-9 in a difference.

**The field's step**, `FIELD_STEP`, is 1e-4 a.u. H2S' two lowest singlets are
0.011 to 0.018 hartree apart and mix in the field, so their energies'
derivatives grow by the inverse of that gap an order: the five-point rule at
1e-3 is off by up to 6e-5, its truncation, h^4, by 1e-4 of that here. An
error of 1e-12 hartree is 1.5e-8 at this step.

    uv run --group tools python tools/grid/reference_ks_excited.py          # write
    uv run --group tools python tools/grid/reference_ks_excited.py --check  # compare

`--check` holds the energies to `ENERGY_BAR`, the differences to
`DIFFERENCE_BAR`, the dipoles and the analytic gradients to `DIPOLE_BAR`.
Each process runs one thread, `--processes` of them (2 by default). A bar
missed is reported with every other one, and nothing is written.
experimental/grid/tests/data/README.md documents the file.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import multiprocessing
import os
import pathlib
import pickle
import sys
import time
import types

# First: it sets one thread to a process before numpy loads its BLAS.
import reference_ks_response as response  # isort: skip

import numpy as np
import pyscf
import reference
import scipy.linalg
from pyscf.dft import libxc
from pyscf.grad import tdrks as tdrks_grad
from pyscf.lib import diis
from pyscf.tdscf import rks as tdrks

ks_scf = response.ks_scf
OUT = reference.OUT
FILE = "ks_excited.json"
LEVELS = ks_scf.LEVELS
STATES = 2
KINDS = ["tda", "tddft"]
SEED = 6521
DIRECTIONS = 3
STEP = 2.5e-4
OFFSETS = response.OFFSETS
CONV_TOL = 1e-13
CONV_TOL_GRAD = 1e-11
# The three- against the five-point difference, hartree/bohr.
DIFFERENCE_BAR = 1e-7
# The excitation energies against `ks_response.json`'s, hartree.
RESPONSE_BAR = 1e-10
# The states a followed one is looked for among, and its least overlap.
FOLLOWED = 6
OVERLAP_BAR = 0.9
Z_TOL = 1e-10
# The relaxed dipole against the field's difference, a.u.
FIELD_STEP = 1e-4
FIELD_BAR = 1e-6
FIELD_LEVEL = 1
# --check's: a rerun's energies (hartree), and its dipoles and analytic
# gradients, first order in the Z-vector's residual.
ENERGY_BAR = 1e-10
DIPOLE_BAR = 1e-7


CACHE: pathlib.Path | None = None


def start(cache: pathlib.Path | None = None) -> None:
    """A process's one-time setup: `reference_ks_response.py`'s, and PySCF's
    DIIS with LAPACK's `dsyev`: its default `dsyevr` fails on the near-singular
    matrices of an SCF taken to rounding, which reach the same fixed point by
    either."""
    global CACHE
    CACHE = cache
    response.start()
    eigh = functools.partial(scipy.linalg.eigh, driver="ev")
    diis.scipy = types.SimpleNamespace(linalg=types.SimpleNamespace(eigh=eigh))


# ---- The states -------------------------------------------------------------


def lowest_states(mf, what: str, count: int) -> dict[str, list]:
    """kind -> the lowest singlets as (omega, X + Y, X - Y), each amplitude
    over the pairs `ia` (i outermost), `(X + Y).(X - Y) = 1`."""
    a, b, _ = response.fitted_ab(mf, what)
    energies, x = np.linalg.eigh(a)
    root = np.linalg.cholesky(a - b)
    squared, z = np.linalg.eigh(root.T @ (a + b) @ root)
    full = []
    for k in range(count):
        omega = float(np.sqrt(squared[k]))
        plus = root @ z[:, k] / np.sqrt(omega)
        full.append((omega, plus, (a + b) @ plus / omega))
    return {
        "tda": [(float(energies[k]), x[:, k], x[:, k]) for k in range(count)],
        "tddft": full,
    }


def transition_densities(mf, state) -> np.ndarray:
    """(2, nao, nao): S^1/2 C_occ Z C_vir^T S^1/2 for Z = X + Y and X - Y."""
    s, u = np.linalg.eigh(mf.get_ovlp())
    c = (u * s**0.5) @ u.T @ mf.mo_coeff
    nocc = mf.mol.nelectron // 2
    occupied, virtual = c[:, :nocc], c[:, nocc:]
    return np.array([occupied @ z.reshape(nocc, -1) @ virtual.T for z in state[1:]])


def moved_states(mf, energy: float, what: str) -> dict:
    """The total energies and the transition densities of the FOLLOWED lowest."""
    states = lowest_states(mf, what, FOLLOWED)
    return {
        kind: {
            "energies": np.array([energy + s[0] for s in states[kind]]),
            "densities": np.array([transition_densities(mf, s) for s in states[kind]]),
        }
        for kind in KINDS
    }


def analytic(mf, kind: str, state) -> tuple[np.ndarray, np.ndarray]:
    """PySCF's gradient (module doc) and its relaxed difference density."""
    td = (tdrks.TDA if kind == "tda" else tdrks.TDDFT)(mf)
    fitting, mf.with_df = mf.with_df, None
    try:
        gradient = tdrks_grad.Gradients(td)
    finally:
        mf.with_df = fitting
    gradient.cphf_conv_tol = Z_TOL
    gradient.cphf_max_cycle = 100
    seen = []

    def extra_force(_atom, local):
        seen.append(local["dmz1doo"])
        return 0

    gradient.extra_force = extra_force
    # PySCF's amplitudes are over sqrt(2) of ours.
    plus, minus = (z / np.sqrt(2.0) for z in state[1:])
    de = gradient.kernel(xy=((plus + minus) / 2, (plus - minus) / 2), singlet=True)
    return de, (seen[0] + seen[0].T) / 2


# ---- The tasks, each run in a process of its own ----------------------------


def at_reference(task) -> dict:
    """Everything at the reference geometry and the stored D."""
    name, functional, level, dm_tree = task
    what = f"{name} {functional} level {level}"
    mf = response.at_density(name, functional, dm_tree, level)
    r = mf.mol.intor("int1e_r")
    out: dict = {"energy": mf.e_tot}
    for kind, states in lowest_states(mf, what, STATES).items():
        out[kind] = []
        for state in states:
            de, density = analytic(mf, kind, state)
            out[kind].append(
                {
                    "omega": state[0],
                    "densities": transition_densities(mf, state),
                    "dipole": -np.einsum("xmn,nm->x", r, density),
                    "gradient": de,
                }
            )
    return out


def converge(mf, layout, dm_tree: np.ndarray, what: str) -> float:
    mf.conv_tol, mf.conv_tol_grad = CONV_TOL, CONV_TOL_GRAD
    scale = ks_scf.ks.ao_scale(layout)
    return ks_scf.converge(mf, what, dm_tree * np.outer(scale, scale))


def at_displaced(task) -> dict:
    name, functional, level, dm_tree, displacement, label = task
    what = f"{name} {functional} level {level} {label}"
    mf, layout = ks_scf.mean_field(name, functional, level, displacement)
    return moved_states(mf, converge(mf, layout, dm_tree, what), what)


def in_field(task) -> dict:
    """The excitation energies alone, in `offset * FIELD_STEP` along `axis`."""
    name, functional, level, dm_tree, axis, offset = task
    what = f"{name} {functional} field {axis} {offset:+d}h"
    mf, layout = ks_scf.mean_field(name, functional, level)
    core = mf.get_hcore() + offset * FIELD_STEP * mf.mol.intor("int1e_r")[axis]
    mf.get_hcore = lambda *_: core
    converge(mf, layout, dm_tree, what)
    return moved_states(mf, 0.0, what)


def run(call):
    """`function(task)`, from the cache where it is there."""
    function, task = call
    if CACHE is None:
        return function(task)
    settings = [CONV_TOL, CONV_TOL_GRAD, FOLLOWED, Z_TOL]
    if function is in_field:
        settings.append(FIELD_STEP)
    inputs = pickle.dumps((function.__name__, settings, task))
    path = CACHE / f"{hashlib.sha256(inputs).hexdigest()}.pickle"
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = function(task)
    partial = path.with_suffix(f".{os.getpid()}")
    partial.write_bytes(pickle.dumps(result))
    partial.replace(path)
    return result


# ---- The golden -------------------------------------------------------------


def directions(natm: int) -> np.ndarray:
    """(DIRECTIONS, natm, 3), each of unit norm over all 3N."""
    d = np.random.default_rng(SEED).uniform(-1.0, 1.0, (DIRECTIONS, natm, 3))
    return d / np.sqrt(np.sum(d * d, axis=(1, 2), keepdims=True))


def follow(densities: np.ndarray, k: int, points: list[dict]) -> tuple:
    """State k's energy at each point, by overlap; its least overlap, and
    whether it is the k-th everywhere."""
    energies, least, in_place = [], 1.0, True
    for point in points:
        # (X+Y).(X'-Y') and (X-Y).(X'+Y'), their mean 1 at no displacement.
        overlaps = 0.5 * np.abs(
            np.einsum("cmn,scmn->s", densities, point["densities"][:, ::-1])
        )
        place = int(np.argmax(overlaps))
        least = min(least, float(overlaps[place]))
        in_place &= place == k
        energies.append(float(point["energies"][place]))
    return np.array(energies), least, in_place


def differences(energies: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """The five- and the three-point derivatives, `energies` (.., OFFSETS)."""
    m2, m1, p1, p2 = np.moveaxis(energies, -1, 0)
    return (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * step), (p1 - m1) / (2.0 * step)


def state_row(at: dict, k: int, moved: list, unit: np.ndarray, what: str, failures):
    """State k's entry, or why it is dropped."""
    energies, least, in_place = follow(at["densities"], k, moved)
    if not in_place or least < OVERLAP_BAR:
        return f"crosses another within the stencil (least overlap {least:.3f})"
    energies = energies.reshape(DIRECTIONS, len(OFFSETS))
    five, three = differences(energies, STEP)
    errors = np.abs(five - three)
    if not errors.max() <= DIFFERENCE_BAR:
        failures.append(f"{what}: the differences are good to {errors.max():.2e} only")
    projection = np.einsum("dax,ax->d", unit, at["gradient"])
    return {
        "state": k,
        "excitation_energy": at["omega"],
        "energies": energies.tolist(),
        "difference": five.tolist(),
        "error": errors.tolist(),
        "least_overlap": least,
        "relaxed_dipole": at["dipole"].tolist(),
        "analytic_gradient": at["gradient"].tolist(),
        "analytic_gap": float(np.abs(projection - five).max()),
    }


def golden(processes: int, names: list[str], cache: pathlib.Path | None) -> dict:
    failures: list[str] = []
    systems = {n: g for n, g in ks_scf.geometries().items() if n in names}
    keys = [(n, f, lv) for n in systems for f in ks_scf.FUNCTIONALS for lv in LEVELS]
    dms = {key: np.load(OUT / ks_scf.dm_name(*key)) for key in keys}
    units = {name: directions(len(z)) for name, (z, _) in systems.items()}
    header = json.loads((OUT / f"{response.PREFIX}.json").read_text())
    stored = {
        (case["name"], row["functional"]): row
        for case in header["cases"]
        for row in case["responses"]
    }

    def timed(pool, function, tasks) -> list:
        clock = time.perf_counter()
        results = pool.map(run, [(function, t) for t in tasks], chunksize=1)
        seconds = time.perf_counter() - clock
        print(f"{len(tasks)} {function.__name__}: {seconds:.0f} s", flush=True)
        return results

    def points(key) -> bool:
        return key[2] == FIELD_LEVEL

    with multiprocessing.get_context("spawn").Pool(processes, start, (cache,)) as pool:
        tasks = [(*key, dms[key]) for key in keys]
        reference_points = dict(
            zip(keys, timed(pool, at_reference, tasks), strict=True)
        )
        moves = [
            (*key, dms[key], offset * STEP * unit, f"direction {i} {offset:+d}h")
            for key in keys
            for i, unit in enumerate(units[key[0]])
            for offset in OFFSETS
        ]
        moved = iter(timed(pool, at_displaced, moves))
        fields = [
            (*key, dms[key], axis, offset)
            for key in filter(points, keys)
            for axis in range(3)
            for offset in OFFSETS
        ]
        fielded = iter(timed(pool, in_field, fields))

    rows: dict[str, list] = {name: [] for name in systems}
    for key in keys:
        name, functional, level = key
        at = reference_points[key]
        row: dict = {"functional": functional, "level": level, "energy": at["energy"]}
        stencil = [next(moved) for _ in range(DIRECTIONS * len(OFFSETS))]
        field = [next(fielded) for _ in range(3 * len(OFFSETS))] if points(key) else []
        for kind in KINDS:
            states, dropped = [], []
            for k, state in enumerate(at[kind]):
                what = f"{name} {functional} level {level} {kind} state {k}"
                entry = state_row(
                    state, k, [p[kind] for p in stencil], units[name], what, failures
                )
                if points(key):
                    want = stored[(name, functional)][kind][k]
                    if not abs(state["omega"] - want) <= RESPONSE_BAR:
                        failures.append(f"{what}: {state['omega']!r}, not {want!r}")
                    energies, _, _ = follow(
                        state["densities"], k, [p[kind] for p in field]
                    )
                    five, _ = differences(energies.reshape(3, 4), FIELD_STEP)
                    # d omega / dE = tr(P r) in the field h + E . r.
                    error = float(np.abs(five + state["dipole"]).max())
                    if not error <= FIELD_BAR:
                        failures.append(f"{what}: the dipole is off by {error!r}")
                    if isinstance(entry, dict):
                        entry["field_error"] = error
                if isinstance(entry, str):
                    dropped.append({"state": k, "why": entry})
                    print(f"{what}: dropped, it {entry}")
                else:
                    states.append(entry)
                    print(
                        f"{what}: {state['omega']:.6f}, "
                        f"difference good to {max(entry['error']):.1e}, "
                        f"overlap {entry['least_overlap']:.6f}, "
                        f"analytic off by {entry['analytic_gap']:.1e}, "
                        f"dipole by {entry.get('field_error', float('nan')):.1e}",
                        flush=True,
                    )
            row[kind] = {"states": states, "dropped": dropped}
        rows[name].append(row)
    if failures:
        raise SystemExit("\n".join(failures))
    return {
        "pyscf_version": pyscf.__version__,
        "libxc_version": libxc.libxc_version(),
        "scf_file": f"{ks_scf.PREFIX}.json",
        "levels": LEVELS,
        "states": STATES,
        "seed": SEED,
        "step": STEP,
        "offsets": OFFSETS,
        "conv_tol": CONV_TOL,
        "conv_tol_grad": CONV_TOL_GRAD,
        "bars": {
            "difference": DIFFERENCE_BAR,
            "response": RESPONSE_BAR,
            "overlap": OVERLAP_BAR,
            "field_step": FIELD_STEP,
            "field": FIELD_BAR,
        },
        "cases": [
            {
                "name": name,
                **reference.geometry(z, xyz),
                "directions": units[name].reshape(DIRECTIONS, -1).tolist(),
                "excited": rows[name],
            }
            for name, (z, xyz) in systems.items()
        ],
    }


# ---- --check ----------------------------------------------------------------

BARS = {
    "energy": ENERGY_BAR,
    "excitation_energy": ENERGY_BAR,
    "energies": ENERGY_BAR,
    "difference": DIFFERENCE_BAR,
    "relaxed_dipole": DIPOLE_BAR,
    "analytic_gradient": DIPOLE_BAR,
}
UNCOMPARED = {"error", "least_overlap", "analytic_gap", "field_error"}


def check(fresh: dict) -> int:
    a, got = response.split(fresh, held=set(BARS), uncompared=UNCOMPARED)
    committed = json.loads((OUT / FILE).read_text())
    b, want = response.split(committed, held=set(BARS), uncompared=UNCOMPARED)
    diffs = reference.same_json(a, b, FILE)
    diffs += [f"{p}: in one only" for p in sorted(got.keys() ^ want.keys())]
    for path in sorted(got.keys() & want.keys()):
        bar = BARS[path.rsplit(".", 1)[1]]
        worst = float(np.abs(np.array(got[path]) - np.array(want[path])).max())
        if not worst <= bar:
            diffs.append(f"{path}: off by {worst!r}, over {bar!r}")
    print("\n".join([*diffs, f"{FILE}: {len(diffs)} difference(s)"]))
    return 1 if diffs else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare, write nothing")
    parser.add_argument(
        "--processes", type=int, default=2, help="one-thread processes (default 2)"
    )
    parser.add_argument("--only", metavar="NAME", help="one molecule, nothing written")
    parser.add_argument(
        "--cache",
        type=pathlib.Path,
        help="a directory to keep each task's result in, and to take it from",
    )
    args = parser.parse_args()
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    clock = time.perf_counter()
    status = 0
    names = [args.only] if args.only else list(ks_scf.geometries())
    fresh = golden(args.processes, names, args.cache)
    if args.check:
        status = check(fresh)
    elif not args.only:
        reference.write_json(OUT / FILE, fresh)
        print(f"wrote {OUT / FILE}")
    print(f"{time.perf_counter() - clock:.0f} s")
    return status


if __name__ == "__main__":
    sys.exit(main())
