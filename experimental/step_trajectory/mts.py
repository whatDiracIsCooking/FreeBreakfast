"""Multiple time-stepping over the carried step (#7704): `run`, `path`,
`split`, `cold`, `model`, `single`, `turns` and `table`.

The impulse form (r-RESPA): the SA-CASSCF force of the upper root is applied
every step, and the correction, the QD-NEVPT2 force of the upper state less
it, every k-th step, k times as large. At k = 1 that is `trajectory.py`'s
velocity Verlet, and no SA-CASSCF gradient is run.

A trajectory is `<states>/k<k>/`, its files `trajectory.py`'s: `step_<n>` is
the NEVPT2 step at an outer step n, `cas_<n>` the SA-CASSCF gradient step at n.
`run` resumes at the first step with no `.state.json`.

A command that needs the card runs itself again under the card's lock and
gives it back after `--segment` seconds, then queues for it again: never wrap
this in `with_gpu_card`. Standard library only; atomic units.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import shutil
import sys
import time
import tomllib
from pathlib import Path

import trajectory as tr
from trajectory import (
    FEMTOSECOND,
    LEDGER,
    STATE,
    dot,
    label,
    ledger,
    moved,
    workstation,
)

AGAIN = 75  # a held process's exit code: the segment is over, not the work
WAVENUMBER = 219474.6313632  # a hartree in 1/cm
CLOSING = LEDGER.parent / "invariant_nevpt2" / "systems" / "psb3_meci" / "geoms"
STEPS = {"decapentaene": "step.toml", "psb3": "psb3_step.toml"}
Vectors = tr.Vectors


def cas(n: int) -> str:
    return f"cas_{n:04d}"


def low(n: int) -> str:
    """The lower root's SA-CASSCF gradient, on PSB3's closing alone."""
    return f"low_{n:04d}"


# ---------------------------------------------------------------- the runs


def config(
    args, xyz: Path, output: Path, source: Path, root: int | None = None
) -> dict:
    """The system's carried step at `xyz` from `source`'s orbitals, or with a
    `root` that root's SA-CASSCF gradient at the same settings."""
    c = tomllib.loads((LEDGER / STEPS[args.system]).read_text())
    c = {**c, "input": str(source), "output": str(output)}
    c |= {"log_level": "debug", "sync_stages": True}
    c["molecule"]["xyz"] = str(xyz)
    c.setdefault("resources", {})["host_compute_threads"] = workstation.HOST_THREADS
    c["casscf"].pop("earlier_input", None)
    del c["nevpt2_response"]["start"]
    if root is not None:
        del c["nevpt2"], c["nevpt2_response"], c["nac"]
        c["gradient"] = {"root": root}
    return c


def run_binary(args, c: dict, name: str, into: Path) -> None:
    """One run, the lock already held, unless it is there; the segment ends
    between two runs, never in one."""
    if (into / name / "timing.json").exists():
        return
    if time.time() > args.deadline:
        sys.exit(AGAIN)
    shutil.rmtree(into / name, ignore_errors=True)
    path, log = into / f"{name}.toml", into / f"{name}.log"
    path.write_text(ledger.toml_text(c, f"# {name}: written by mts.py"))
    print(f"running {path}", flush=True)
    code = workstation.exec_one(args.commit, "cuda", args.binary, path, log)
    if code:
        sys.exit(f"{path} failed ({code}); see {log}")


def nevpt2_force(run: Path) -> tuple[float, Vectors]:
    """The upper QD state's energy and gradient."""
    energies, g = tr.read_gradient(run)
    return energies[STATE], g


def casscf_force(run: Path) -> tuple[float, Vectors]:
    """The run's root's energy and gradient."""
    record = json.loads((run / "gradient.json").read_text())
    flat = ledger.read_npy(run / "gradient.npy")
    return record["energy"], [flat[i : i + 3] for i in range(0, len(flat), 3)]


def less(a: Vectors, b: Vectors) -> Vectors:
    return moved(a, -1.0, b)


def norm(a: Vectors) -> float:
    return math.sqrt(dot(a, a))


def kicked(masses: list[float], v: Vectors, dt: float, g: Vectors) -> Vectors:
    return [
        [a - dt * b / m for a, b in zip(p, q, strict=True)]
        for m, p, q in zip(masses, v, g, strict=True)
    ]


def forces(into: Path, n: int, k: int) -> tuple[Vectors, Vectors | None]:
    """Step n's inner gradient and, at an outer step, its outer one. At k = 1
    the inner one is NEVPT2's whole and the outer one is zero."""
    if k == 1:
        g = nevpt2_force(into / label(n))[1]
        return g, [[0.0] * 3 for _ in g]
    g = casscf_force(into / cas(n))[1]
    if n % k:
        return g, None
    return g, less(nevpt2_force(into / label(n))[1], g)


def start(args) -> tuple[list[str], list[float], Vectors]:
    names, angstrom = ledger.read_xyz(args.start)
    masses = [tr.MASSES[n] * tr.DALTON for n in names]
    return names, masses, [[a / tr.BOHR for a in p] for p in angstrom]


def cmd_run(args) -> None:
    into, k = args.states / f"k{args.k}", args.k
    into.mkdir(parents=True, exist_ok=True)
    settings = {n: getattr(args, n) for n in ("k", "dt", "kelvin", "seed", "commit")}
    record = into / "trajectory.json"
    if record.exists() and json.loads(record.read_text()) != settings:
        sys.exit(f"{record} holds other settings: give another --states")
    record.write_text(json.dumps(settings, indent=1) + "\n")

    names, masses, x = start(args)
    v = tr.start_velocities(masses, x, args.kelvin, args.seed)
    dt = args.dt * FEMTOSECOND
    done = 0
    while (into / f"{label(done)}.state.json").exists():
        done += 1
    for n in range(done, args.steps + 1):
        if n:
            last = tr.state_of(into, n - 1)
            inner, outer = forces(into, n - 1, k)
            v = kicked(masses, last["v"], dt / 2, inner)
            if outer:
                v = kicked(masses, v, k * dt / 2, outer)
            x = moved(last["x"], dt, v)
        xyz = into / f"{label(n)}.xyz"
        tr.write_xyz(xyz, names, x, f"k {k}, step {n}")
        if n % k == 0:
            # The carried step's own starts: the last two outer steps'.
            source = into / label(n - k) if n else args.converged
            c = config(args, xyz, into / label(n), source)
            if n:
                c["nevpt2_response"]["start"] = "input"
            if n >= 2 * k:
                c["casscf"]["earlier_input"] = str(into / label(n - 2 * k))
            run_binary(args, c, label(n), into)
        if k > 1:
            # From the NEVPT2 step's own orbitals at an outer step, else
            # from the last two steps' SA-CASSCF orbitals extrapolated.
            source = into / (label(n) if n % k == 0 else cas(n - 1))
            c = config(args, xyz, into / cas(n), source, STATE)
            if n % k and n >= 2:
                c["casscf"]["earlier_input"] = str(into / cas(n - 2))
            run_binary(args, c, cas(n), into)
        inner, outer = forces(into, n, k)
        if n:
            v = kicked(masses, v, dt / 2, inner)
            if outer:
                v = kicked(masses, v, k * dt / 2, outer)
        state = {"step": n, "kinetic": tr.kinetic(masses, v), "x": x, "v": v}
        if outer:
            energies = tr.read_gradient(into / label(n))[0]
            state |= {"energies": energies, "potential": energies[STATE]}
            state["total"] = state["potential"] + state["kinetic"]
        # The state marks the step done, so it lands whole and after its files.
        part = into / f"{label(n)}.state.part"
        part.write_text(json.dumps(state) + "\n")
        os.sync()
        part.rename(into / f"{label(n)}.state.json")
        print(f"k {k}, step {n}: E {state.get('total', math.nan):.10f}", flush=True)


def cmd_path(args) -> None:
    """PSB3's closing on a line: `--points` equal moves from close0 towards
    close5, the SA-CASSCF intersection, which is left out. Both roots'
    gradients: past the QD intersection the upper state is the lower root's."""
    args.system, into = "psb3", args.states / "psb3"
    into.mkdir(parents=True, exist_ok=True)
    names, a = ledger.read_xyz(CLOSING / "close0.xyz")
    _, b = ledger.read_xyz(CLOSING / "close5.xyz")
    for n in range(args.points):
        x = moved(a, n / args.points, less(b, a))
        xyz = into / f"{label(n)}.xyz"
        tr.write_xyz(xyz, names, [[u / tr.BOHR for u in p] for p in x], f"point {n}")
        source = into / label(n - 1) if n else args.converged
        c = config(args, xyz, into / label(n), source)
        if n:
            c["nevpt2_response"]["start"] = "input"
        run_binary(args, c, label(n), into)
        for name, root in ((cas(n), STATE), (low(n), 0)):
            c = config(args, xyz, into / name, into / label(n), root)
            run_binary(args, c, name, into)


def cmd_split(args) -> None:
    """The SA-CASSCF gradient at each of the k = 1 trajectory's points, which
    its own run does not need, from that point's orbitals."""
    into = args.states / "k1"
    for n in range(args.steps + 1):
        xyz = into / f"{label(n)}.xyz"
        c = config(args, xyz, into / cas(n), into / label(n), STATE)
        run_binary(args, c, cas(n), into)


def cmd_cold(args) -> None:
    """Both kinds of step at `--at`, from the converged run's orbitals with no
    carried response at the default response tolerance."""
    into = args.states / f"k{args.k}"
    for n in args.at:
        for name, root in ((label(n), None), (cas(n), STATE)):
            if not (into / name).exists():
                continue
            xyz = into / f"{label(n)}.xyz"
            c = config(args, xyz, into / f"cold_{name}", args.converged, root)
            del c["casscf"]["response_tolerance"]
            c.pop("nevpt2_response", None)
            run_binary(args, c, f"cold_{name}", into)


# ---------------------------------------------------------------- reading


def pieces(masses, v, span, around, g, other) -> tuple[float, float, float]:
    """For a gradient g and the gradients `around` it, `span` to either side:
    v V'' v, g M^-1 g and g M^-1 other."""
    bend = dot(v, less(around[1], around[0])) / (2 * span)
    push, cross = (
        sum(dot([a], [b]) / m for m, a, b in zip(masses, g, h, strict=True))
        for h in (g, other)
    )
    return bend, push, cross


def correction(masses, dt: float, k: int, v, inner: list, outer: list, apart: float):
    """The two second-order terms of the energy r-RESPA conserves less the
    true one: the inner force's and the outer's. `inner` is the inner
    gradient at n - 1, n, n + 1, `outer` the outer one at `apart` before n,
    n and `apart` after. With h = k dt and a the pair of accelerations,
    dt^2 (v V_f'' v / 12 - g_f M^-1 g_f / 24)
    + h^2 ((v V_s'' v - g_s M^-1 g_f) / 12 - g_s M^-1 g_s / 24)."""
    bend, push, _ = pieces(masses, v, dt, inner[::2], inner[1], inner[1])
    fast = dt * dt * (bend / 12 - push / 24)
    bend, push, cross = pieces(masses, v, apart, outer[::2], outer[1], inner[1])
    return fast, (k * dt) ** 2 * ((bend - cross) / 12 - push / 24)


class Trajectory:
    """A trajectory at k: its states, its gradients and, at every outer step
    with one to either side, its shadow energy."""

    def __init__(self, into: Path, masses: list[float]):
        self.into, self.states = into, []
        settings = json.loads((into / "trajectory.json").read_text())
        self.k, self.dt = settings["k"], settings["dt"] * FEMTOSECOND
        while (into / f"{label(len(self.states))}.state.json").exists():
            self.states.append(tr.state_of(into, len(self.states)))
        self.last = len(self.states) - 1
        self.g = [forces(into, n, self.k) for n in range(self.last + 1)]
        k, self.outer = self.k, range(0, self.last + 1, self.k)
        self.total = {n: self.states[n]["total"] for n in self.outer}
        self.shadow = {}
        for n in range(k, self.last - k + 1, k):
            inner = [self.g[i][0] for i in (n - 1, n, n + 1)]
            outer = [self.g[i][1] for i in (n - k, n, n + k)]
            both = correction(
                masses, self.dt, k, self.states[n]["v"], inner, outer, k * self.dt
            )
            self.shadow[n] = self.total[n] + sum(both)


def below(series: list[Vectors], dt: float, shares: tuple) -> list[float]:
    """The frequencies, 1/cm, under which each of `shares` of a series' power
    lies: its line from end to end taken out, a Hann window, a transform on a
    grid of 25 1/cm. The window smears a line over about 2 / T, 1600 1/cm
    for 20 fs, so each is high rather than low."""
    last = len(series) - 1
    flat = [[a for p in g for a in p] for g in series]
    rows = []
    for c in zip(*flat, strict=True):
        line = [c[0] + (c[-1] - c[0]) * n / last for n in range(last + 1)]
        rows.append(
            [
                (a - b) * math.sin(math.pi * n / last) ** 2
                for n, (a, b) in enumerate(zip(c, line, strict=True))
            ]
        )
    grid = [25.0 * j for j in range(int(math.pi / dt * WAVENUMBER / 25))]
    power = []
    for w in grid:
        turn = [w / WAVENUMBER * dt * n for n in range(last + 1)]
        cos, sin = [math.cos(t) for t in turn], [math.sin(t) for t in turn]
        power.append(
            sum(math.sumprod(r, cos) ** 2 + math.sumprod(r, sin) ** 2 for r in rows)
        )
    out, whole, run = [], sum(power), 0.0
    for w, a in zip(grid, power, strict=True):
        run += a
        while len(out) < len(shares) and run >= shares[len(out)] * whole:
            out.append(w)
    return out


def median(a: list[float]) -> float:
    b = sorted(a)
    return (b[(len(b) - 1) // 2] + b[len(b) // 2]) / 2


def spread(a: list[float]) -> str:
    return f"{median(a):.1e} ({min(a):.1e} to {max(a):.1e})"


MIX = re.compile(r"QD state (\d+) of .*, mix \[([^\]]*)\]")


def root_of(run: Path) -> tuple[int, float]:
    """The root the upper QD state is made of, and its weight in the state."""
    mixes = dict(MIX.findall(run.with_suffix(".log").read_text()))
    mix = [float(a) for a in mixes[str(STATE)].split(",")]
    return mix.index(max(mix)), max(mix)


class Points:
    """The points of a directory that hold both kinds of step: the whole
    gradients, the upper root's (`inner`), the geometries, the QD-NEVPT2 and
    SA-CASSCF gaps, and the root each upper QD state is made of."""

    def __init__(self, into: Path):
        self.whole, self.inner, self.x, self.gaps, self.roots = [], [], [], [], []
        while (into / cas(n := len(self.whole)) / "timing.json").exists():
            step = into / label(n)
            self.whole.append(nevpt2_force(step)[1])
            self.inner.append(casscf_force(into / cas(n))[1])
            _, angstrom = ledger.read_xyz(into / f"{label(n)}.xyz")
            self.x.append([[a / tr.BOHR for a in p] for p in angstrom])
            qd = tr.read_gradient(step)[0]
            ref = json.loads((step / "casscf.json").read_text())["energies"]
            self.gaps.append((qd[STATE] - qd[0], ref[STATE] - ref[0]))
            self.roots.append(root_of(step))
        self.outer = [less(a, b) for a, b in zip(self.whole, self.inner, strict=True)]


def cmd_single(args) -> None:
    """The correction at single points: along k = 1's trajectory and PSB3's
    closing; and what the points predict of each k."""
    _, masses, _ = start(args)
    into = args.states / "k1"
    p = Points(into)
    dt = args.dt * FEMTOSECOND
    three = (("whole", p.whole), ("SA-CASSCF", p.inner), ("correction", p.outer))
    moves = [norm(less(b, a)) for a, b in itertools.pairwise(p.x)]
    print("| Gradient | Norm | Change in a step | Over its norm | Per bohr moved |")
    print("|---|---:|---:|---:|---:|")
    for name, g in three:
        steps = [norm(less(b, a)) for a, b in itertools.pairwise(g)]
        print(
            f"| {name} | {spread([norm(a) for a in g])} | {spread(steps)} "
            f"| {spread([s / norm(a) for s, a in zip(steps, g, strict=False)])} "
            f"| {spread([s / m for s, m in zip(steps, moves, strict=True)])} |"
        )
    for name, side in (("QD-NEVPT2", 0), ("SA-CASSCF", 1)):
        gap = [g[side] for g in p.gaps]
        print(f"{name} gap {min(gap):.4f} to {max(gap):.4f} hartree")
    print(f"the upper state's root and least weight: {min(p.roots)}, {max(p.roots)}")
    shares = (0.9, 0.99, 0.999)
    print("\n| Gradient | " + " | ".join(f"{a:.1%} below" for a in shares) + " |")
    print("|---|---:|---:|---:|")
    for name, g in three:
        tops = " | ".join(f"{w:.0f}" for w in below(g, dt, shares))
        print(f"| {name} | {tops} |")
    print(
        "\nThe correction's second difference by step, 1e-4 hartree/bohr, and the gap:"
    )
    bends = [
        norm(moved(less(c, b), -1.0, less(b, a)))
        for a, b, c in zip(p.outer, p.outer[1:], p.outer[2:], strict=False)
    ]
    for n, bend in enumerate(bends, 1):
        print(f"{n}: {bend * 1e4:.1f}, {p.gaps[n][1]:.4f}, weight {p.roots[n][1]:.3f}")

    v = [tr.state_of(into, n)["v"] for n in range(len(p.x))]
    terms = [
        correction(
            masses, dt, 1, v[n], p.inner[n - 1 : n + 2], p.outer[n - 1 : n + 2], dt
        )
        for n in range(1, len(v) - 1)
    ]
    print(
        "\n| k | Outer step, fs | Predicted E: rms, µhartree | Its range "
        "| The outer term's rms |"
    )
    print("|---:|---:|---:|---:|---:|")
    for k in range(1, 10):
        both = [-(f + k * k * s) * 1e6 for f, s in terms]
        slow = [-k * k * s * 1e6 for _, s in terms]
        rms = (tr.slope(both)[1], tr.slope(slow)[1])
        print(
            f"| {k} | {k * args.dt} | {rms[0]:.0f} | {max(both) - min(both):.0f} "
            f"| {rms[1]:.0f} |"
        )

    p = Points(args.states / "psb3")
    lower = [
        casscf_force(args.states / "psb3" / low(n))[1] for n in range(len(p.whole))
    ]
    print(
        "\n| Point | QD gap | SA-CASSCF gap | Upper state's root (weight) | Whole "
        "| Less the upper root's | Its change a bohr | Less its own root's "
        "| Its change a bohr | The whole's |"
    )
    print("|" + "---:|" * 10)
    own = [
        less(g, (b, a)[root])
        for g, a, b, (root, _) in zip(p.whole, p.inner, lower, p.roots, strict=True)
    ]
    for n, (gap, (root, weight)) in enumerate(zip(p.gaps, p.roots, strict=True)):
        change = ["–"] * 3
        if n:
            move = norm(less(p.x[n], p.x[n - 1]))
            change = [
                f"{norm(less(a[n], a[n - 1])) / move:.3f}"
                for a in (p.outer, own, p.whole)
            ]
        print(
            f"| {n} | {gap[0]:.4f} | {gap[1]:.4f} | {root} ({weight:.3f}) "
            f"| {norm(p.whole[n]):.3f} | {norm(p.outer[n]):.3f} | {change[0]} "
            f"| {norm(own[n]):.3f} | {change[1]} | {change[2]} |"
        )


def cmd_turns(args) -> None:
    """How far the active orbitals turn among themselves from one SA-CASSCF
    gradient step to the next, radians, and that step's products. A rotation
    the energy does not see, but the extrapolation feeds on. Needs numpy."""
    import numpy as np

    core = 31  # decapentaene's
    active = slice(core, core + 10)
    print("| k | Step | Turn | Products |\n|---:|---:|---:|---:|")
    for k in args.ks:
        into = args.states / f"k{k}"
        n = 1
        while (into / f"{label(n)}.state.json").exists() and k > 1:
            a, b = (np.load(into / cas(i) / "casscf_orbitals.npy") for i in (n - 1, n))
            overlap = (np.linalg.solve(b @ b.T, b).T @ a)[active, active]
            left, _, right = np.linalg.svd(overlap)
            turn = np.abs(left @ right)
            # Off the permutation and signs the start takes out itself.
            rows = np.take_along_axis(turn, turn.argsort(axis=1), axis=1)[:, :-1]
            record = json.loads((into / cas(n) / "gradient.json").read_text())
            print(
                f"| {k} | {n} | {np.linalg.norm(rows):.1e} "
                f"| {record['response_products']} |"
            )
            n += 1


COUNTS = ("macro", "jk", "jk_total", "casscf_sigmas", "z_sigmas", "runs_s")


def counts(into: Path, name: str) -> dict:
    """`Run.counts`, a SA-CASSCF gradient's products from its record: the
    harness reads only NEVPT2's. Its Z-vector's sigmas are not logged."""
    row = workstation.Run(into, name).counts()
    if name.startswith("cas"):
        record = json.loads((into / name / "gradient.json").read_text())
        row["products"] = [record["response_products"]]
        row["z_sigmas"] = math.nan
    return row


def mean_counts(into: Path, names: list[str]) -> dict:
    rows = [counts(into, n) for n in names]
    out = {c: sum(r[c] for r in rows) / len(rows) for c in COUNTS}
    out["products"] = sum(sum(r["products"]) for r in rows) / len(rows)
    out["runs"] = len(rows)
    return out


def cost_line(k: int, what: str, c: dict) -> str:
    z = "–" if math.isnan(c["z_sigmas"]) else f"{c['z_sigmas']:.0f}"
    return (
        f"| {k} | {what} | {c.get('runs', '')} | {c['macro']:.1f} | {c['jk']:.0f} "
        f"| {c['jk_total']:.0f} | {c['products']:.1f} | {c['casscf_sigmas']:.0f}, {z} "
        f"| {c['runs_s']:.1f} |"
    )


def cmd_table(args) -> None:
    _, masses, _ = start(args)
    runs = [Trajectory(args.states / f"k{k}", masses) for k in args.ks]
    base = runs[0]
    micro = 1e6
    # k = 1's own path between two outer steps, where every point is known.
    p = Points(base.into)
    near = {
        n: correction(
            masses,
            base.dt,
            1,
            base.states[n]["v"],
            p.inner[n - 1 : n + 2],
            p.outer[n - 1 : n + 2],
            base.dt,
        )
        for n in range(1, min(base.last, len(p.x) - 1))
    }
    print(
        "| k | Points | NEVPT2 steps | SA-CASSCF gradient steps | rms of E "
        "| Largest \\|E − E(0)\\| | k = 1's at the same points | Shadow: slope a step "
        "| rms about it | Largest from its first | k = 1's at the same points "
        "| With k = 1's curvature: slope a step, rms, largest "
        "| Largest move from k = 1's, bohr |"
    )
    print("|---:|" + "---:|" * 12)
    for t in runs:
        k = t.k

        def swing(e: dict, of=t) -> tuple[float, float]:
            y = [e[n] for n in of.outer]
            return tr.slope(y)[1] * micro, max(abs(a - y[0]) for a in y) * micro

        def held(e: dict, of=t) -> tuple[float, float, float]:
            y = [e[n] for n in of.shadow]
            slope, rest = tr.slope(y)
            far = max(abs(a - y[0]) for a in y)
            return slope / of.k, rest * micro, far * micro

        (rms, far), (slope, rest, most) = swing(t.total), held(t.shadow)
        away = max(
            math.dist(p, q)
            for a, b in zip(t.states, base.states, strict=False)
            for p, q in zip(a["x"], b["x"], strict=True)
        )
        fine = held({n: t.total[n] + near[n][0] + k * k * near[n][1] for n in t.shadow})
        inner = 0 if k == 1 else t.last + 1
        print(
            f"| {k} | {len(t.outer)} | {len(t.outer)} | {inner} | {rms:.0f} "
            f"| {far:.0f} | {swing(base.total)[0]:.0f}, {swing(base.total)[1]:.0f} "
            f"| {slope:.1e} | {rest:.2f} | {most:.2f} "
            f"| {held(base.shadow)[1]:.2f}, {held(base.shadow)[2]:.2f} "
            f"| {fine[0]:.1e}, {fine[1]:.2f}, {fine[2]:.2f} | {away:.1e} |"
        )
    print(
        "\n| k | Step | Runs | Macro | CASSCF J/K passes | All J/K passes | Products "
        "| Sigmas: CASSCF, Z | Steps' runs, s |"
    )
    print("|---:|---|" + "---:|" * 7)
    for t in runs:
        k = t.k
        # The carried ones: two outer steps behind it, two steps behind it.
        nev = mean_counts(t.into, [label(n) for n in t.outer if n >= 2 * k])
        print(cost_line(k, "NEVPT2", nev))
        mean = nev
        if k > 1:
            at = mean_counts(t.into, [cas(n) for n in t.outer if n >= 2 * k])
            between = [n for n in range(2 * k, t.last + 1) if n % k]
            among = mean_counts(t.into, [cas(n) for n in between])
            print(cost_line(k, "SA-CASSCF gradient, outer", at))
            print(cost_line(k, "SA-CASSCF gradient, inner", among))
            mean = {
                c: (nev[c] + at[c] + (k - 1) * among[c]) / k
                for c in (*COUNTS, "products")
            }
        print(cost_line(k, "**a step's mean**", mean))
    fine = True
    print("\n| k | Step | Kind | Max \\|Δg\\|, hartree/bohr | Max \\|ΔE\\| | |")
    print("|---:|---:|---|---:|---:|---|")
    for t in runs:
        for cold in sorted(t.into.glob("cold_*/timing.json")):
            name = cold.parent.name.removeprefix("cold_")
            read = casscf_force if name.startswith("cas") else nevpt2_force
            (e, g), (e0, g0) = read(t.into / name), read(cold.parent)
            if read is nevpt2_force:  # both states' gradients
                g, g0 = (
                    [ledger.read_npy(p / "gradient.npy")]
                    for p in (t.into / name, cold.parent)
                )
            most = max(abs(a) for q in less(g, g0) for a in q)
            fine &= most <= tr.BAR
            print(
                f"| {t.k} | {int(name[-4:])} | {name[:-5]} | {most:.1e} "
                f"| {abs(e - e0):.1e} | {'pass' if most <= tr.BAR else 'FAIL'} |"
            )
    most = max(abs(e - base.shadow[1]) for e in base.shadow.values()) * micro
    fine &= most <= 2.0
    print(f"\nk = 1's shadow energy: {most:.2f} µhartree from its first, bar 2")
    metas = [json.loads(p.read_text()) for p in args.states.rglob("*.meta.json")]
    print(f"{len(metas)} runs, {sum(m['seconds'] for m in metas):.0f} card seconds")
    sys.exit(0 if fine else 1)


def cmd_model(args) -> None:
    """The conserved energy checked on a model: two coupled anharmonic
    particles, no solver. Its largest move over the same time must fall 16
    times when the step halves, the true energy's 4."""
    masses = [1.0, 3.0]

    def inner(x):
        a, b = x[0][0], x[1][0]
        return [[9 * a + a**3 + 0.7 * b], [4 * b + 0.7 * a]]

    def outer(x):
        a, b = x[0][0], x[1][0]
        return [[0.5 * a + 0.3 * (a - b) ** 3], [0.4 * b - 0.3 * (a - b) ** 3]]

    def potential(x):
        a, b = x[0][0], x[1][0]
        whole = 4.5 * a * a + a**4 / 4 + 0.7 * a * b + 2 * b * b
        return whole + 0.25 * a * a + 0.2 * b * b + 0.075 * (a - b) ** 4

    print("| k | Step | Largest move of E | Of the shadow energy |")
    print("|---:|---:|---:|---:|")
    for k in range(1, 5):
        for dt in (0.02, 0.01):
            x, v, path = [[1.0], [-0.5]], [[0.3], [0.2]], []
            for n in range(round(12 / dt) + 1):
                if n:
                    v = kicked(masses, v, dt / 2, inner(x))
                    if (n - 1) % k == 0:
                        v = kicked(masses, v, k * dt / 2, outer(x))
                    x = moved(x, dt, v)
                    v = kicked(masses, v, dt / 2, inner(x))
                    if n % k == 0:
                        v = kicked(masses, v, k * dt / 2, outer(x))
                path.append((x, v))
            true, kept = [], []
            for n in range(k, len(path) - k, k):
                x, v = path[n]
                f = [inner(path[i][0]) for i in (n - 1, n, n + 1)]
                s = [outer(path[i][0]) for i in (n - k, n, n + k)]
                true.append(potential(x) + tr.kinetic(masses, v))
                both = correction(masses, dt, k, v, f, s, k * dt)
                kept.append(true[-1] + sum(both))
            far = [max(abs(a - y[0]) for a in y) for y in (true, kept)]
            print(f"| {k} | {dt} | {far[0]:.1e} | {far[1]:.1e} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    on_card = {"run": cmd_run, "path": cmd_path, "split": cmd_split, "cold": cmd_cold}
    reading = {
        "model": cmd_model,
        "single": cmd_single,
        "turns": cmd_turns,
        "table": cmd_table,
    }
    parser.add_argument("command", choices=(*on_card, *reading))
    parser.add_argument("--k", type=int, default=1, help="run, cold")
    parser.add_argument("--ks", type=int, nargs="*", default=[1, 2, 3, 4])
    parser.add_argument("--states", type=Path, default=tr.HERE / "states")
    parser.add_argument("--start", type=Path, default=LEDGER / "moved.xyz")
    parser.add_argument(
        "--converged", type=Path, required=False, help="the ledger's converged run"
    )
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--dt", type=float, default=0.5, help="femtoseconds")
    parser.add_argument("--kelvin", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=7119)
    parser.add_argument("--points", type=int, default=12, help="path")
    parser.add_argument("--at", type=int, nargs="*", default=[], help="cold")
    parser.add_argument(
        "--segment", type=float, default=480.0, help="seconds a hold of the card"
    )
    parser.add_argument("--binary", type=Path, default=workstation.binary_of("cuda"))
    parser.add_argument("--commit", help="the binary's (default this checkout's)")
    parser.add_argument("--held", help=argparse.SUPPRESS)  # the caller's directory
    args = parser.parse_args()
    args.system = "decapentaene"
    if args.command in on_card and not args.held:
        me = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
        code = AGAIN
        while code == AGAIN:
            code = workstation.locked_call(
                "cuda", [*me, "--held", str(Path.cwd())]
            ).returncode
        sys.exit(code)
    if args.held:
        os.chdir(args.held)
    system = "psb3" if args.command == "path" else args.system
    args.converged = args.converged or LEDGER / "runs" / system / "converged"
    for k in ("states", "start", "converged", "binary"):
        setattr(args, k, getattr(args, k).resolve())
    args.commit = args.commit or workstation.head()
    args.deadline = time.time() + args.segment
    (on_card | reading)[args.command](args)


if __name__ == "__main__":
    main()
