"""A velocity-Verlet trajectory of carried steps over the release binary
(#7119): `run`, `check`, `cold` and `table`; and `compare`, trajectories at
other solver tolerances against the tightest one (#7123).

Decapentaene SA2-CAS(10,10) on its upper QD state. Each step is
`../step_redundancy/step.toml`, the ledger's carried step: its CASSCF starts
from the last two steps' orbitals extrapolated, its response from their
Z-vectors extrapolated. Step 0 starts from the ledger's `converged` run and step 1
has one step behind it, so step 2 is the first carried one.

A trajectory is `<states>/<name>/`: `trajectory.json` (its settings), and a
step n's `step_<n>/` (the binary's output), `.toml`, `.xyz`, `.log`,
`.meta.json` and `.state.json` (positions, velocities, energies). `run`
resumes at the first step with no `.state.json`. Every run of the binary
takes the card's lock itself and pauses after it (`workstation.locked_call`):
never wrap this in `with_gpu_card`. Standard library only; atomic units.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGER = HERE.parent / "step_redundancy"
sys.path.insert(0, str(LEDGER))
import ledger  # noqa: E402
import workstation  # noqa: E402

BOHR = 0.529177210903  # angstrom, fb_core::constants
FEMTOSECOND = 41.341373335  # atomic units
DALTON = 1822.888486209  # electron masses
KELVIN = 3.166811563e-6  # hartree
MASSES = {"H": 1.00782503207, "C": 12.0}
STATE = 1  # the upper QD state
CARRIED_FROM = 2  # the first step with two behind it
BAR = 1e-6  # hartree/bohr, #4969's
FIRST_NORM = re.compile(r"\|g\| = (\S+) from (\S+); (\d+) macro iterations")
FIRST_RESIDUAL = re.compile(
    r"CP-CASSCF's columns (\d+)\.\.\d+, pass 0: column (\d+)'s unreduced residual (\S+)"
)

Vectors = list[list[float]]


def dot(a: Vectors, b: Vectors) -> float:
    return sum(
        x * y for p, q in zip(a, b, strict=True) for x, y in zip(p, q, strict=True)
    )


def moved(a: Vectors, scale: float, b: Vectors) -> Vectors:
    """a + scale b."""
    return [
        [x + scale * y for x, y in zip(p, q, strict=True)]
        for p, q in zip(a, b, strict=True)
    ]


def cross(a: list[float], b: list[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def solve3(m: Vectors, b: list[float]) -> list[float]:
    """m x = b by Cramer's rule."""

    def det(a: Vectors) -> float:
        return sum(x * y for x, y in zip(a[0], cross(a[1], a[2]), strict=True))

    whole = det(m)
    columns = [
        [[b[i] if j == k else m[i][j] for j in range(3)] for i in range(3)]
        for k in range(3)
    ]
    return [det(c) / whole for c in columns]


def momenta(masses: list[float], x: Vectors, v: Vectors) -> tuple[list, list, list]:
    """The centre of mass, and the total and angular momentum about it."""
    total = sum(masses)
    centre = [
        sum(m * p[k] for m, p in zip(masses, x, strict=True)) / total for k in range(3)
    ]
    linear = [sum(m * p[k] for m, p in zip(masses, v, strict=True)) for k in range(3)]
    angular = [0.0] * 3
    for m, p, q in zip(masses, x, v, strict=True):
        arm = [a - b for a, b in zip(p, centre, strict=True)]
        angular = [a + m * b for a, b in zip(angular, cross(arm, q), strict=True)]
    return centre, linear, angular


def start_velocities(
    masses: list[float], x: Vectors, kelvin: float, seed: int
) -> Vectors:
    """Maxwell-Boltzmann velocities, seeded, with no total or angular
    momentum, scaled so the kinetic energy is (3 n - 6) kT / 2 exactly."""
    draw = random.Random(seed)
    v = [[draw.gauss(0.0, math.sqrt(1 / m)) for _ in range(3)] for m in masses]
    centre, linear, angular = momenta(masses, x, v)
    arms = [[a - b for a, b in zip(p, centre, strict=True)] for p in x]
    inertia = [
        [
            sum(
                m * ((dot([r], [r]) if i == j else 0.0) - r[i] * r[j])
                for m, r in zip(masses, arms, strict=True)
            )
            for j in range(3)
        ]
        for i in range(3)
    ]
    spin = solve3(inertia, angular)
    drift = [p / sum(masses) for p in linear]
    v = [
        [a - b - c for a, b, c in zip(q, drift, cross(spin, r), strict=True)]
        for q, r in zip(v, arms, strict=True)
    ]
    want = (3 * len(masses) - 6) * KELVIN * kelvin / 2
    scale = math.sqrt(want / kinetic(masses, v))
    return [[scale * a for a in q] for q in v]


def kinetic(masses: list[float], v: Vectors) -> float:
    return sum(m * dot([q], [q]) for m, q in zip(masses, v, strict=True)) / 2


# ---------------------------------------------------------------- the runs


def write_xyz(path: Path, names: list[str], x: Vectors, note: str) -> None:
    rows = [
        f"{n} " + " ".join(f"{a * BOHR:.14f}" for a in p)
        for n, p in zip(names, x, strict=True)
    ]
    path.write_text("\n".join([str(len(names)), note, *rows]) + "\n")


def step_config(args, xyz: Path, output: Path, source: Path) -> dict:
    """The ledger's carried step at `xyz` from `source`'s orbitals, with
    neither the extrapolation nor the carried response."""
    c = tomllib.loads((LEDGER / "step.toml").read_text())
    c = {**c, "input": str(source), "output": str(output)}
    c["molecule"]["xyz"] = str(xyz)
    c["resources"]["host_compute_threads"] = workstation.HOST_THREADS
    del c["casscf"]["earlier_input"], c["nevpt2_response"]["start"]
    if args.response_tolerance:
        c["casscf"]["response_tolerance"] = args.response_tolerance
    if args.conv_tol_grad:
        c["casscf"]["conv_tol_grad"] = args.conv_tol_grad
    if args.conv_tol:
        c["casscf"]["conv_tol"] = args.conv_tol
    return c


def run_binary(args, config: dict, name: str, into: Path) -> None:
    path = into / f"{name}.toml"
    path.write_text(ledger.toml_text(config, f"# {name}: written by trajectory.py"))
    workstation.run_config(
        "cuda", Path(args.binary).resolve(), path, into / f"{name}.log", args.commit
    )
    time.sleep(args.pause)


def read_gradient(run: Path) -> tuple[list[float], Vectors]:
    """The QD energies and STATE's gradient."""
    record = json.loads((run / "gradient.json").read_text())
    flat = ledger.read_npy(run / "gradient.npy")
    per = len(flat) // len(record["roots"])
    g = flat[record["roots"].index(STATE) * per :][:per]
    return record["eigenvalues"], [g[i : i + 3] for i in range(0, per, 3)]


def label(n: int) -> str:
    return f"step_{n:04d}"


def state_of(into: Path, n: int) -> dict:
    return json.loads((into / f"{label(n)}.state.json").read_text())


def prune(run: Path) -> None:
    """Drop a finished step's arrays that only a next step starts from."""
    for p in run.glob("*.npy"):
        if p.name not in ("gradient.npy", "nac.npy"):
            p.unlink()


def cmd_run(args) -> None:
    into = args.states / args.name
    into.mkdir(parents=True, exist_ok=True)
    settings = {
        k: getattr(args, k)
        for k in (
            "dt",
            "kelvin",
            "seed",
            "response_tolerance",
            "conv_tol_grad",
            "conv_tol",
            "commit",
        )
    } | {"start": str(args.start), "converged": str(args.converged)}
    record = into / "trajectory.json"
    # A record from before #7123 has no conv_tol: the default's.
    if record.exists() and (
        {"conv_tol": None} | json.loads(record.read_text()) != settings
    ):
        sys.exit(f"{record} holds other settings: give another --name")
    record.write_text(json.dumps(settings, indent=1) + "\n")

    names, angstrom = ledger.read_xyz(args.start)
    masses = [MASSES[n] * DALTON for n in names]
    dt = args.dt * FEMTOSECOND
    done = 0
    while (into / f"{label(done)}.state.json").exists():
        done += 1
    for n in range(done, args.steps + 1):
        if n == 0:
            x = [[a / BOHR for a in p] for p in angstrom]
            v = start_velocities(masses, x, args.kelvin, args.seed)
        else:
            last = state_of(into, n - 1)
            _, g = read_gradient(into / label(n - 1))
            # Half a kick with the last gradient, then the drift.
            v = [
                [a - dt * b / (2 * m) for a, b in zip(p, q, strict=True)]
                for m, p, q in zip(masses, last["v"], g, strict=True)
            ]
            x = moved(last["x"], dt, v)
        xyz = into / f"{label(n)}.xyz"
        write_xyz(xyz, names, x, f"{args.name}, step {n}")
        source = into / label(n - 1) if n else args.converged
        c = step_config(args, xyz, into / label(n), source)
        if n:
            c["nevpt2_response"]["start"] = "input"
        if n >= CARRIED_FROM:
            c["casscf"]["earlier_input"] = str(into / label(n - 2))
        # What a run that was cut short left behind.
        shutil.rmtree(into / label(n), ignore_errors=True)
        run_binary(args, c, label(n), into)
        energies, g = read_gradient(into / label(n))
        if n:
            v = [
                [a - dt * b / (2 * m) for a, b in zip(p, q, strict=True)]
                for m, p, q in zip(masses, v, g, strict=True)
            ]
        potential, moving = energies[STATE], kinetic(masses, v)
        state = {
            "step": n,
            "potential": potential,
            "kinetic": moving,
            "total": potential + moving,
            "energies": energies,
            "x": x,
            "v": v,
        }
        # The state marks the step done, so it lands whole and after its files.
        part = into / f"{label(n)}.state.part"
        part.write_text(json.dumps(state) + "\n")
        os.sync()
        part.rename(into / f"{label(n)}.state.json")
        if args.prune and n >= CARRIED_FROM:
            prune(into / label(n - 2))
        print(
            f"step {n}: V {potential:.10f} T {moving:.10f} E {potential + moving:.10f}"
        )


def cmd_check(args) -> None:
    """Step 0's gradient along one direction against central differences of
    the upper state's energy at h and 2h, Richardson's. The direction is the
    sum of the unit gradient and the unit velocity: the force's sign and unit
    and the velocity's own frame all enter it."""
    into = args.states / args.name
    first = state_of(into, 0)
    _, g = read_gradient(into / label(0))
    names, _ = ledger.read_xyz(args.start)
    s = moved(
        [[a / math.sqrt(dot(g, g)) for a in p] for p in g],
        1 / math.sqrt(dot(first["v"], first["v"])),
        first["v"],
    )
    s = [[a / math.sqrt(dot(s, s)) for a in p] for p in s]
    energy = {}
    for k in (-2, -1, 1, 2):
        name = f"check_{'m' if k < 0 else 'p'}{abs(k)}"
        xyz = into / f"{name}.xyz"
        write_xyz(xyz, names, moved(first["x"], k * args.h, s), f"{k} h, h {args.h}")
        c = step_config(args, xyz, into / name, into / label(0))
        for table in ("gradient", "nac", "nevpt2_response"):
            del c[table]
        del c["casscf"]["response_tolerance"]
        c["casscf"]["conv_tol_grad"] = 1e-9
        if not (into / name / "nevpt2.json").exists():
            run_binary(args, c, name, into)
        record = json.loads((into / name / "nevpt2.json").read_text())
        energy[k] = record["quasi_degenerate"]["energies"][STATE]
    near = (energy[1] - energy[-1]) / (2 * args.h)
    far = (energy[2] - energy[-2]) / (4 * args.h)
    best = near + (near - far) / 3
    print(f"D(h) {near:.10f}  D(2h) {far:.10f}  Richardson {best:.10f}")
    gap = abs(dot(g, s) - best)
    print(f"g.s {dot(g, s):.10f}  difference {gap:.2e} hartree/bohr, bar {BAR:.0e}")
    sys.exit(0 if gap <= BAR else 1)


def cmd_cold(args) -> None:
    """The ledger's `cold` at each named step's geometry: from the converged
    run's orbitals, no carried response, the default response tolerance."""
    into = args.states / args.name
    for n in args.at:
        name = f"cold_{n:04d}"
        c = step_config(args, into / f"{label(n)}.xyz", into / name, args.converged)
        del c["casscf"]["response_tolerance"], c["nevpt2_response"]
        if not (into / name / "gradient.json").exists():
            run_binary(args, c, name, into)


def cmd_again(args) -> None:
    """The steps `--at` of the trajectory `--of` from its own stored states,
    at this command's tolerances, each beside the original: the counts, and
    the upper state's gradient against `--of`'s `cold` run, or against the
    original where it has none."""
    into, of = args.states / args.name, args.of
    into.mkdir(parents=True, exist_ok=True)
    print(
        "| Step | Run | Macro | CASSCF J/K passes | Products | \\|g\\| at the end "
        "| Steps' runs, s | Max \\|Δg\\| | Norm |"
    )
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for n in args.at:
        c = step_config(
            args, of / f"{label(n)}.xyz", into / label(n), of / label(n - 1)
        )
        c["nevpt2_response"]["start"] = "input"
        c["casscf"]["earlier_input"] = str(of / label(n - 2))
        if not (into / label(n) / "gradient.json").exists():
            run_binary(args, c, label(n), into)
        cold = of / f"cold_{n:04d}"
        _, g = read_gradient(cold if cold.exists() else of / label(n))
        for where in (of, into):
            r = counts(where, n)
            error = moved(read_gradient(where / label(n))[1], -1.0, g)
            print(
                f"| {n} | {where.name} | {r['macro']} | {r['jk']} | {r['products']} "
                f"| {r['norm_end']:.1e} | {r['runs_s']:.1f} "
                f"| {max(abs(a) for q in error for a in q):.1e} "
                f"| {math.sqrt(dot(error, error)):.1e} |"
            )


# ---------------------------------------------------------------- reading


def counts(into: Path, n: int) -> dict:
    run = workstation.Run(into, label(n))
    text = run.log.read_text()
    last, first, _macro = FIRST_NORM.search(text).groups()
    return run.counts() | {
        "norm": float(first),
        "norm_end": float(last),
        "residuals": [float(m.group(3)) for m in FIRST_RESIDUAL.finditer(text)],
    }


def slope(y: list[float]) -> tuple[float, float]:
    """The least-squares slope of y against its index, and the rms left."""
    n = len(y)
    mid, mean = (n - 1) / 2, sum(y) / n
    m = sum((i - mid) * (a - mean) for i, a in enumerate(y)) / sum(
        (i - mid) ** 2 for i in range(n)
    )
    left = [a - mean - m * (i - mid) for i, a in enumerate(y)]
    return m, math.sqrt(sum(a * a for a in left) / n)


def shadow(masses: list[float], dt: float, states: list[dict], g: list) -> list[float]:
    """The energy velocity Verlet conserves to dt^4, at steps 1 to n - 1:
    E + dt^2 (v V'' v / 12 - g M^-1 g / 24), V'' v from the central
    difference of the gradients along the path. What it still loses is not
    the integrator's second-order swing."""
    out = []
    for n in range(1, len(states) - 1):
        bend = dot(states[n]["v"], moved(g[n + 1], -1.0, g[n - 1])) / (2 * dt)
        push = sum(dot([a], [a]) / m for m, a in zip(masses, g[n], strict=True))
        out.append(states[n]["total"] + dt * dt * (bend / 12 - push / 24))
    return out


def torque(masses: list[float], x: Vectors, g: Vectors) -> float:
    """The net torque a gradient leaves: zero for an exact one."""
    return math.hypot(*momenta([1.0] * len(masses), x, g)[2])


def against_cold(into: Path, n: int) -> tuple[bool, str]:
    warm, cold = into / label(n), into / f"cold_{n:04d}"
    a, b = (ledger.read_npy(p / "gradient.npy") for p in (warm, cold))
    dg = ledger.largest_delta(a, b)
    p, q = (ledger.read_npy(r / "nac.npy") for r in (warm, cold))
    sign = 1.0 if sum(x * y for x, y in zip(p, q, strict=True)) > 0 else -1.0
    dc = ledger.largest_delta(p, [sign * y for y in q]) / max(map(abs, q))
    e, f = (ledger.qd_energies(r) for r in (warm, cold))
    return dg <= BAR, (
        f"| {n} | {dg:.1e} | {dc:.1e} | {ledger.largest_delta(e, f):.1e} "
        f"| {'pass' if dg <= BAR else 'FAIL'} |"
    )


def cmd_table(args) -> None:
    into = args.states / args.name
    names, _ = ledger.read_xyz(args.start)
    masses = [MASSES[n] * DALTON for n in names]
    states = []
    while (into / f"{label(len(states))}.state.json").exists():
        states.append(state_of(into, len(states)))
    rows = [counts(into, s["step"]) for s in states]
    print(
        "| Step | E − E(0), µhartree | T, mhartree | \\|g\\| at the start | Macro "
        "| J/K passes | Sigmas: CASSCF, Z | Products | First residuals "
        "| Steps' runs, s |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s, r in zip(states, rows, strict=True):
        # Step 0's first logged residual is its converged one: no carried start.
        first = [f"{a:.1e}" for a in r["residuals"]] if s["step"] else ["–"]
        print(
            f"| {s['step']} | {(s['total'] - states[0]['total']) * 1e6:.2f} "
            f"| {s['kinetic'] * 1e3:.2f} | {r['norm']:.1e} | {r['macro']} | {r['jk']} "
            f"| {r['casscf_sigmas']}, {r['z_sigmas']} "
            f"| {', '.join(map(str, r['products']))} "
            f"| {', '.join(first)} | {r['runs_s']:.1f} |"
        )
    total = [s["total"] for s in states]
    moving = [s["kinetic"] for s in states]
    drift, rest = slope(total)
    mean = sum(moving) / len(moving)
    print(
        f"\ndrift {drift:.2e} hartree a step ({drift / mean:.2e} of the mean kinetic "
        f"energy {mean:.4e}), rms about it {rest:.2e}; largest |E - E(0)| "
        f"{max(abs(e - total[0]) for e in total):.2e}, last {total[-1] - total[0]:.2e}"
    )
    dt = json.loads((into / "trajectory.json").read_text())["dt"] * FEMTOSECOND
    g = [read_gradient(into / label(s["step"]))[1] for s in states]
    kept = shadow(masses, dt, states, g)
    loss, noise = slope(kept)
    print(
        f"shadow energy, steps 1 to {len(kept)}: drift {loss:.2e} hartree a step "
        f"({loss / mean:.2e} of the mean kinetic energy), rms about it {noise:.2e}, "
        f"largest from its first {max(abs(e - kept[0]) for e in kept):.2e}"
    )
    turns = [torque(masses, s["x"], a) for s, a in zip(states, g, strict=True)]
    print(f"largest net torque of a gradient {max(turns):.1e} hartree")
    gaps = [s["energies"][1] - s["energies"][0] for s in states]
    print(f"gap {min(gaps):.4f} to {max(gaps):.4f} hartree")
    longest = max(
        math.dist(p, q)
        for a, b in zip(states[1:], states, strict=False)
        for p, q in zip(a["x"], b["x"], strict=True)
    )
    print(f"largest move of an atom in a step {longest:.4f} bohr")
    for s in (states[0], states[-1]):
        _, linear, angular = momenta(masses, s["x"], s["v"])
        p, a = math.hypot(*linear), math.hypot(*angular)
        print(f"step {s['step']}: |P| {p:.1e}, |L| {a:.1e}")
    size = sum(p.stat().st_size for p in into.rglob("*") if p.is_file())
    metas = [json.loads(p.read_text()) for p in into.glob("*.meta.json")]
    held = sum(m["seconds"] for m in metas)
    print(f"{len(metas)} runs, {held:.0f} card seconds, {size / 2**20:.0f} MiB\n")
    fine = True
    print("| Step | Max \\|Δg\\| | Coupling | Max \\|ΔE\\| | |")
    print("|---:|---:|---:|---:|---|")
    for p in sorted(into.glob("cold_*.log")):
        ok, line = against_cold(into, int(p.stem.removeprefix("cold_")))
        fine &= ok
        print(line)
    sys.exit(0 if fine else 1)


class Trajectory:
    """A trajectory's states, the upper state's gradients and shadow energies,
    over its first `last` steps, or all of them."""

    def __init__(self, into: Path, masses: list[float], last: int | None = None):
        self.into, self.states = into, []
        while (into / f"{label(len(self.states))}.state.json").exists():
            if last is not None and len(self.states) > last:
                break
            self.states.append(state_of(into, len(self.states)))
        self.last = len(self.states) - 1
        self.dt = json.loads((into / "trajectory.json").read_text())["dt"] * FEMTOSECOND
        self.g = [read_gradient(into / label(n))[1] for n in range(self.last + 1)]
        self.shadow = shadow(masses, self.dt, self.states, self.g)


def halves(y: list[float]) -> str:
    """The slopes of y's two halves: how far a slope moves with its window,
    which a standard error of these correlated residues would understate."""
    middle = len(y) // 2
    return f"{slope(y[: middle + 1])[0]:.1e}, {slope(y[middle:])[0]:.1e}"


def cmd_compare(args) -> None:
    """The trajectories in `--runs` against the first, the tightest. All of
    them move by one integrator from one start, so the difference of two
    shadow energies at a step holds the solvers' errors and little of the
    integrator's own residue, which is most of either one's scatter."""
    names, _ = ledger.read_xyz(args.start)
    masses = [MASSES[n] * DALTON for n in names]
    first = Trajectory(args.runs[0], masses)
    print(
        "| Trajectory | Steps | Raw drift, hartree a step | Shadow drift (first, "
        "second half) | rms about it | Shadow less the tightest's: slope (first, "
        "second half) | rms | At the last step | Largest "
        "| Largest move from the tightest's, bohr |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for into in args.runs:
        t = Trajectory(into, masses, first.last)
        base = Trajectory(args.runs[0], masses, t.last)
        raw, _ = slope([s["total"] for s in t.states])
        drift, rest = slope(t.shadow)
        gap = [a - b for a, b in zip(t.shadow, base.shadow, strict=True)]
        off, left = slope(gap)
        away = max(
            math.dist(p, q)
            for a, b in zip(t.states, base.states, strict=True)
            for p, q in zip(a["x"], b["x"], strict=True)
        )
        print(
            f"| {into.name} | {t.last} | {raw:.2e} | {drift:.2e} ({halves(t.shadow)}) "
            f"| {rest:.1e} | {off:.2e} ({halves(gap)}) | {left:.1e} | {gap[-1]:.1e} "
            f"| {max(map(abs, gap)):.1e} "
            f"| {away:.1e} |"
        )
    print(
        "\n| Trajectory | Steps | Macro iterations | CASSCF J/K passes "
        "| All J/K passes | Z-vector products | Sigmas: CASSCF, Z | Steps' runs, s "
        "| A step: products, all J/K, s |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for into in args.runs:
        t = Trajectory(into, masses, first.last)
        rows = [counts(into, n) for n in range(CARRIED_FROM, t.last + 1)]
        total = {
            k: sum(r[k] for r in rows)
            for k in ("macro", "jk", "jk_total", "casscf_sigmas", "z_sigmas", "runs_s")
        }
        products = [sum(r["products"][k] for r in rows) for k in range(3)]
        print(
            f"| {into.name} | {CARRIED_FROM} to {t.last} | {total['macro']} "
            f"| {total['jk']} | {total['jk_total']} | {sum(products)} "
            f"({' + '.join(map(str, products))}) | {total['casscf_sigmas']}, "
            f"{total['z_sigmas']} | {total['runs_s']:.0f} "
            f"| {sum(products) / len(rows):.1f}, {total['jk_total'] / len(rows):.0f}, "
            f"{total['runs_s'] / len(rows):.1f} |"
        )
    print(
        "\nA carried gradient's error, the upper state's, against `cold` at the same "
        "geometry, and its work over a step's move:\n"
    )
    print("| Trajectory | Step | Max \\|Δg\\| | Norm | Work, hartree | Its bound |")
    print("|---|---:|---:|---:|---:|---:|")
    for into in args.runs:
        for p in sorted(into.glob("cold_*/gradient.json")):
            n = int(p.parent.name.removeprefix("cold_"))
            _, cold = read_gradient(p.parent)
            _, warm = read_gradient(into / label(n))
            state = state_of(into, n)
            error = moved(warm, -1.0, cold)
            dt = args.dt * FEMTOSECOND
            norm = math.sqrt(dot(error, error))
            path = dt * math.sqrt(dot(state["v"], state["v"]))
            largest, work = (
                max(abs(a) for q in error for a in q),
                dot(error, state["v"]),
            )
            print(
                f"| {into.name} | {n} | {largest:.1e} | {norm:.1e} | {dt * work:.1e} "
                f"| {norm * path:.1e} |"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "command", choices=("run", "check", "cold", "table", "compare", "again")
    )
    parser.add_argument("--states", type=Path, default=HERE / "states")
    parser.add_argument("--name", default="base")
    parser.add_argument("--start", type=Path, default=LEDGER / "moved.xyz")
    parser.add_argument(
        "--converged",
        type=Path,
        default=LEDGER / "runs" / "decapentaene" / "converged",
        help="the ledger's converged run (ledger.py run --system decapentaene)",
    )
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--dt", type=float, default=0.5, help="femtoseconds")
    parser.add_argument("--kelvin", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=7119)
    parser.add_argument("--response-tolerance", type=float)
    parser.add_argument("--conv-tol-grad", type=float)
    parser.add_argument("--conv-tol", type=float)
    parser.add_argument(
        "--pause", type=float, default=0.0, help="seconds between two holds, besides"
    )
    parser.add_argument(
        "--prune", action="store_true", help="run: keep the last two steps' arrays only"
    )
    parser.add_argument("--h", type=float, default=0.01, help="check: bohr")
    parser.add_argument("--at", type=int, nargs="*", default=[2, 21, 40])
    parser.add_argument(
        "--runs", type=Path, nargs="*", help="compare: directories, the tightest first"
    )
    parser.add_argument("--of", type=Path, help="again: a trajectory's directory")
    parser.add_argument("--binary", default=str(workstation.binary_of("cuda")))
    parser.add_argument(
        "--commit", help="the binary's commit (default this checkout's)"
    )
    args = parser.parse_args()
    for k in ("states", "start", "converged"):
        setattr(args, k, getattr(args, k).resolve())
    args.commit = args.commit or workstation.head()
    commands = {
        "run": cmd_run,
        "check": cmd_check,
        "cold": cmd_cold,
        "table": cmd_table,
        "compare": cmd_compare,
        "again": cmd_again,
    }
    if args.of:
        args.of = args.of.resolve()
    commands[args.command](args)


if __name__ == "__main__":
    main()
