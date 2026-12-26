"""Higher-order starts of a carried step, scored on `trajectory.py`'s stored
states (#7124): `guess`, `loop`, `stride`, `run`, `validate`, `table` and
`solves`.

At step n a predictor is a guess for n from the steps before it, sum_j c_j
x_(n-j) with sum c_j = 1 (`PREDICTORS`), of the orbitals, the roots' CI
vectors and the three Z-vector columns. `guess` writes the orbitals' and the
CI's and `loop` feeds them back (host, numpy). `run` scores with the release
binary at f1f255547 under `predictors.patch`, which solves nothing:

- `FB_SCORE_GUESSES`: the CASSCF's first point, the CI at the guess's orbitals
  and |g|, at each guess directory after the config's own start;
- `FB_SCORE_FROM`, `FB_SCORE_INTO`: at step n's stored orbitals and CI, the
  residual of each earlier step's Z-vector columns carried to n by the
  library's `transport`. A residual is affine in its start, so a
  predictor's is sum_j c_j r_j, and `table` forms it from those files.

Every hold of the card takes several steps' runs and is followed by a pause:
never wrap this in `with_gpu_card`. Needs numpy; atomic units.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "step_redundancy")]
import ledger  # noqa: E402
import trajectory  # noqa: E402
import workstation  # noqa: E402


def polynomial(points: int) -> list[float]:
    return [(-1) ** (j + 1) * math.comb(points, j) for j in range(1, points + 1)]


def least_squares(points: int, degree: int) -> list[float]:
    """The weights of the last `points` values in their degree-`degree`
    least-squares fit's value at the next step."""
    v = np.vander(-np.arange(1.0, points + 1), degree + 1, increasing=True)
    return list(np.linalg.pinv(v)[0])


def aspc(points: int) -> list[float]:
    """Kolafa's always stable predictor over `points` = k + 2 values."""
    k = points - 2
    return [
        (-1) ** (j + 1)
        * j
        * math.comb(2 * k + 4, k + 2 - j)
        / math.comb(2 * k + 2, k + 1)
        for j in range(1, points + 1)
    ]


PREDICTORS = {
    "carried": [1.0],
    "two": polynomial(2),
    "three": polynomial(3),
    "four": polynomial(4),
    "fit1": least_squares(5, 1),
    "fit2": least_squares(5, 2),
    "fit3": least_squares(5, 3),
    "aspc": aspc(5),
}
TITLES = {
    "carried": "Carried",
    "two": "Two-point (today's)",
    "three": "Three-point",
    "four": "Four-point",
    "fit1": "Five-point fit, linear",
    "fit2": "Five-point fit, quadratic",
    "fit3": "Five-point fit, cubic",
    "aspc": "Five-point always-stable",
}
REACH = 5
COLUMNS = ("state 0", "state 1", "h_PQ")
NUMBER = r"([-+0-9.e]+)"
GRADIENT = re.compile(rf"score: gradient {NUMBER} energy {NUMBER} ci (\d+)")
GUESS = re.compile(r"score: guess(.*)")
RESIDUAL = re.compile(
    rf"score: residual (\S+) orbital {NUMBER} ci {NUMBER} all {NUMBER}"
)
PASS = re.compile(
    r"pass (\d): column 0's unreduced residual (\S+) .*after (\d+) products, "
    r"against ([-+0-9.e]+)"
)


# ------------------------------------------------------------- the guesses


class States:
    """The stored orbitals and CI, read once."""

    def __init__(self, base: Path):
        self.base, self.held = base, {}
        record = json.loads((base / "step_0000" / "casscf.json").read_text())
        self.core, self.act = record["n_core"], record["ncas"]

    def at(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        if n not in self.held:
            run = self.base / trajectory.label(n)
            self.held[n] = tuple(
                np.load(run / f"casscf_{f}.npy") for f in ("orbitals", "ci")
            )
        return self.held[n]

    def blocks(self) -> tuple[slice, slice, slice]:
        a, b = self.core, self.core + self.act
        return slice(0, a), slice(a, b), slice(b, None)


def overlap(c: np.ndarray) -> np.ndarray:
    """S of the geometry `c` is orthonormal at: C^T S C = 1, C square."""
    inverse = np.linalg.inv(c)
    return inverse.T @ inverse


def root(m: np.ndarray) -> np.ndarray:
    """m^(-1/2), symmetric."""
    w, v = np.linalg.eigh(m)
    return (v / np.sqrt(w)) @ v.T


def carried(c: np.ndarray, s: np.ndarray, blocks) -> np.ndarray:
    """`steps::carry::Carry`: each block off the ones before it, then Löwdin's."""
    c = c.copy()
    for block in blocks:
        p, b = c[:, : block.start], c[:, block]
        b = b - p @ (p.T @ (s @ b))
        c[:, block] = b @ root(b.T @ s @ b)
    return c


def framed(c: np.ndarray, sf: np.ndarray, blocks) -> np.ndarray:
    """`steps::carry::frame`: the core and the virtuals by the polar factor of
    their overlap with F, the active orbitals by permutation and sign."""
    c = c.copy()
    u = c.T @ sf
    core, act, virtual = blocks
    for block in (core, virtual):
        b = u[block, block]
        c[:, block] = c[:, block] @ (b @ root(b.T @ b))
    a = u[act, act]
    at = np.abs(a).argmax(0)
    if (at != np.arange(len(at))).any():
        sys.exit(f"the active orbitals reorder: {at}; the CI needs the same turn")
    c[:, act] = c[:, act] * np.sign(np.diag(a))
    return c


def orbital_guess(
    states: States, n: int, weights: list[float], pinned: bool = False
) -> np.ndarray:
    """`steps::carry::Extrapolation` at any weights; `pinned` then turns the
    active orbitals among themselves to the last step's."""
    s, blocks = overlap(states.at(n)[0]), states.blocks()
    f = carried(states.at(n - 1)[0], s, blocks)
    x = sum(
        w * framed(states.at(n - j)[0], s @ f, blocks) for j, w in enumerate(weights, 1)
    )
    x = carried(x, s, blocks)
    if pinned:
        act = blocks[1]
        u = x[:, act].T @ s @ f[:, act]
        x[:, act] = x[:, act] @ (u @ root(u.T @ u))
    return x


def ci_guess(states: States, n: int, weights: list[float]) -> np.ndarray:
    """Each root's sign the last step's, then Löwdin's orthonormal set."""
    last = states.at(n - 1)[1]
    x = 0.0
    for j, w in enumerate(weights, 1):
        ci = states.at(n - j)[1]
        x = x + w * ci * np.sign((ci * last).sum(0))
    return x @ root(x.T @ x)


def z_guess(
    states: States, n: int, weights: list[float], c: np.ndarray, ci: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The three Z-vector columns' guess in the frame of the guess (`c`, `ci`):
    `fb_mcscf::transport` of each earlier step's, h_PQ's times the sign of
    H_eff's eigenvectors against the last step's, and their sum."""
    s, nc = overlap(states.at(n)[0]), states.core
    na, roots = nc + states.act, ci.shape[1]

    def record(k: int) -> np.ndarray:
        path = states.base / trajectory.label(k) / "nevpt2_response.json"
        return np.array(json.loads(path.read_text())["coupling"]["eigenvectors"])

    last, orbital, vectors = record(n - 1), 0.0, 0.0
    for j, w in enumerate(weights, 1):
        run = states.base / trajectory.label(n - j)
        from_c, from_ci = states.at(n - j)
        z, y = (
            np.column_stack(
                [np.load(run / f"nevpt2_{f}.npy"), np.load(run / f"nevpt2_hpq_{f}.npy")]
            )
            for f in ("z_orbital", "z_ci")
        )
        u, sign = from_c.T @ s @ c, np.sign((from_ci * ci).sum(0))
        turned = np.empty_like(z)
        for k in range(z.shape[1]):
            kappa, cut = np.zeros_like(u), nc * (len(u) - nc)
            kappa[nc:, :nc] = z[:cut, k].reshape((-1, nc), order="F")
            kappa[na:, nc:na] = z[cut:, k].reshape((-1, na - nc), order="F")
            kappa = u.T @ (kappa - kappa.T) @ u
            turned[:, k] = np.concatenate(
                [kappa[nc:, :nc].ravel("F"), kappa[na:, nc:na].ravel("F")]
            )
        y = y.reshape((-1, roots, z.shape[1]), order="F") * sign[None, :, None]
        y = y - np.einsum("dr,rsk->dsk", ci, np.einsum("dr,dsk->rsk", ci, y))
        along = record(n - j).reshape(roots, roots) * sign * last.reshape(roots, roots)
        parity = np.prod(np.sign(along.sum(1)))
        turned[:, -1] *= parity
        y[:, :, -1] *= parity
        orbital = orbital + w * turned
        vectors = vectors + w * y.reshape((-1, z.shape[1]), order="F")
    return orbital, vectors


def start_directory(args, n: int, predictor: str) -> Path:
    """The predictor's whole start as an `input` directory, which the binary
    carries to itself."""
    states, weights = States(args.base), PREDICTORS[predictor]
    c, ci = orbital_guess(states, n, weights, True), ci_guess(states, n, weights)
    orbital, vectors = z_guess(states, n, weights, c, ci)
    into = args.into / "start" / trajectory.label(n) / predictor
    into.mkdir(parents=True, exist_ok=True)
    last = args.base / trajectory.label(n - 1)
    for record in ("casscf.json", "nevpt2_response.json"):
        shutil.copyfile(last / record, into / record)
    for name, x in {
        "casscf_orbitals": c,
        "casscf_ci": ci,
        "nevpt2_z_orbital": orbital[:, :-1],
        "nevpt2_z_ci": vectors[:, :-1],
        "nevpt2_hpq_z_orbital": orbital[:, -1],
        "nevpt2_hpq_z_ci": vectors[:, -1],
    }.items():
        np.save(into / f"{name}.npy", np.asfortranarray(x))
    return into


def distances(states: States, n: int, c: np.ndarray, ci: np.ndarray) -> list[float]:
    """The guess from step n's answer: the orbitals' part between the three
    spaces, |kappa| to first order, and each root's |c - c_n|, sign aligned."""
    c_n, ci_n = states.at(n)
    u = c.T @ overlap(c_n) @ c_n
    for block in states.blocks():
        u[block, block] = 0.0
    signed = ci * np.sign((ci * ci_n).sum(0))
    return [
        float(np.linalg.norm(u) / math.sqrt(2)),
        *np.linalg.norm(signed - ci_n, axis=0),
    ]


def reachable(n: int) -> list[str]:
    return [p for p, w in PREDICTORS.items() if len(w) <= n]


def cmd_guess(args) -> None:
    states, record = States(args.base), {}
    for n in args.at:
        record[n] = {}
        c_n, ci_n = states.at(n)
        guesses = {
            p: (orbital_guess(states, n, w), ci_guess(states, n, w))
            for p, w in PREDICTORS.items()
            if len(w) <= n
        } | {"exact": (c_n, ci_n)}
        carried_ci = guesses["carried"][1]
        for p, (c, ci) in guesses.items():
            record[n][p] = distances(states, n, c, ci)
            for name, vectors in ((p, ci), (f"{p}+carried", carried_ci)):
                into = args.into / "guess" / trajectory.label(n) / name
                into.mkdir(parents=True, exist_ok=True)
                np.save(into / "casscf_orbitals.npy", np.asfortranarray(c))
                np.save(into / "casscf_ci.npy", np.asfortranarray(vectors))
        states.held.pop(n - REACH - 1, None)
        print(n, {p: f"{d[0]:.1e} {d[1]:.1e} {d[2]:.1e}" for p, d in record[n].items()})
    path = args.into / "distances.json"
    before = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(before | {str(n): r for n, r in record.items()}) + "\n")


def cmd_loop(args) -> None:
    """The guesses fed back, on the host. A macro step has no rotation among
    the active orbitals, so the answer inherits the guess's: here step n's
    answer is its stored active space in the frame nearest the guess's. Prints
    how far the active orbitals turn among themselves in the last step, the
    antisymmetric part of their overlap, under each predictor."""
    stored = States(args.base)
    last, blocks = max(args.at), stored.blocks()
    act = blocks[1]

    def turn(states: States, n: int) -> float:
        c = states.at(n)[0]
        u = states.at(n - 1)[0][:, act].T @ overlap(c) @ c[:, act]
        return float(np.linalg.norm(u - u.T) / 2)

    shown = range(REACH, last + 1, 5)
    print("| Predictor | " + " | ".join(f"Step {n}" for n in shown) + " |")
    print("|---|" + "---:|" * len(shown))
    row = " | ".join(f"{turn(stored, n):.1e}" for n in shown)
    print(f"| The trajectory's own | {row} |")
    rows = [(TITLES[p], w, False) for p, w in PREDICTORS.items()]
    rows.append(("Four-point, turned to the last step's", PREDICTORS["four"], True))
    for title, w, pinned in rows:
        fed = States(args.base)
        for n in range(1, last + 1):
            if n <= len(w):
                fed.at(n)
                continue
            c = stored.at(n)[0].copy()
            fed.held[n] = (c, stored.at(n)[1])
            u = c[:, act].T @ overlap(c) @ orbital_guess(fed, n, w, pinned)[:, act]
            c[:, act] = c[:, act] @ (u @ root(u.T @ u))
        row = " | ".join(f"{turn(fed, n):.1e}" for n in shown)
        print(f"| {title} | {row} |")


def cmd_stride(args) -> None:
    """The orbitals' distances with `--strides` steps between two points, as a
    longer time step would give them, on the host."""
    stored = States(args.base)
    print("| Time step, stored ones | " + " | ".join(TITLES.values()) + " |")
    print("|---:|" + "---:|" * len(PREDICTORS))
    for stride in args.strides:
        cells = []
        for w in PREDICTORS.values():
            far = []
            for n in range(REACH * stride, max(args.at) + 1):
                view = States(args.base)
                view.held = {n - j: stored.at(n - j * stride) for j in range(REACH + 1)}
                c = orbital_guess(view, n, w)
                far.append(distances(view, n, c, stored.at(n)[1])[0])
            cells.append(f"{statistics.median(far):.1e}")
        print(f"| {stride} | " + " | ".join(cells) + " |")


# ---------------------------------------------------------------- the runs


def outputs(args, name: str) -> list[Path]:
    """The binary's output directories of `name`, one an attempt: it takes a
    fresh one."""
    return sorted((args.into / "out").glob(f"{name}.*"))


def job(args, n: int, kind: str) -> tuple[Path, Path, dict[str, str]]:
    """A run's config, its log and its environment, by its kind: `casscf` and
    `z` score, `rerun` is the trajectory's own step under the patch, whose
    solves then print their first residuals in full, `again` is `z` at that
    rerun's answer, and `solve-<predictor>` the whole step from that start."""
    into, name = args.into, f"{kind}_{n:04d}"
    c = tomllib.loads((args.base / f"{trajectory.label(n)}.toml").read_text())
    (into / "out").mkdir(parents=True, exist_ok=True)
    c["output"] = str(into / "out" / f"{name}.{len(outputs(args, name))}")
    env = {}
    if kind == "casscf":
        guesses = sorted((into / "guess" / trajectory.label(n)).iterdir())
        env = {"FB_SCORE_GUESSES": ":".join(map(str, guesses))}
        for table in ("gradient", "nac", "nevpt2_response", "nevpt2"):
            del c[table]
        del c["casscf"]["response_tolerance"]
    elif kind.startswith("solve-"):
        c["input"] = str(start_directory(args, n, kind.removeprefix("solve-")))
        del c["casscf"]["earlier_input"]
    elif kind != "rerun":
        # Step n's own answer, loaded: its residual starts under the bar.
        rerun = outputs(args, f"rerun_{n:04d}")
        answer = args.base / trajectory.label(n) if kind == "z" else rerun[-1]
        c["input"] = str(answer)
        c["scf"] = {"load": True}
        c["casscf"]["load"] = True
        for key in ("start", "earlier_input"):
            c["casscf"].pop(key, None)
        residuals = into / name / "residuals"
        residuals.mkdir(parents=True, exist_ok=True)
        points = [
            args.base / trajectory.label(n - j) for j in range(1, min(n, REACH) + 1)
        ]
        env = {
            "FB_SCORE_FROM": ":".join(map(str, points)),
            "FB_SCORE_INTO": str(residuals),
        }
    path = into / f"{name}.toml"
    path.write_text(ledger.toml_text(c, f"# {name}: written by predictors.py"))
    return path, into / f"{name}.log", env


def finished(log: Path, kind: str) -> bool:
    if not log.exists():
        return False
    text = log.read_text()
    if kind == "rerun" or kind.startswith("solve-"):
        return len(RESIDUAL.findall(text)) == 3 and "completed: 0 errors" in text
    if kind in ("z", "again"):
        return len(RESIDUAL.findall(text)) == 3 * (text.count("/residual_0_") + 1)
    return len(GUESS.findall(text)) == len(GRADIENT.findall(text)) > 1


def cmd_run(args) -> None:
    """`--hold` runs a hold of the card, each hold this file's `exec`."""
    todo = [
        (n, kind)
        for kind in args.kinds
        for n in args.at
        if not finished(args.into / f"{kind}_{n:04d}.log", kind)
    ]
    for at in range(0, len(todo), args.hold):
        names = [f"{kind}:{n}" for n, kind in todo[at : at + args.hold]]
        me = [sys.executable, str(HERE / "predictors.py"), "exec", "--jobs", *names]
        me += ["--base", str(args.base), "--into", str(args.into)]
        me += ["--binary", str(args.binary)]
        print("holding the card for", *names, flush=True)
        if workstation.locked_call("cuda", me).returncode != 0:
            sys.exit("a scoring run failed")
        if at + args.hold < len(todo):
            subprocess.run(["sleep", str(args.gap)], check=True)


def cmd_exec(args) -> None:
    for name in args.jobs:
        kind, n = name.rsplit(":", 1)
        path, log, env = job(args, int(n), kind)
        code = subprocess.run(
            [
                sys.executable,
                str(HERE.parent / "step_redundancy" / "ledger.py"),
                "exec",
                args.commit,
                "cuda",
                str(args.binary),
                str(path),
                str(log),
            ],
            env=os.environ | env,
            check=False,
        ).returncode
        if code != 0 or not finished(log, kind):
            sys.exit(f"{name} failed ({code}); see {log}")


# ---------------------------------------------------------------- reading


def casscf_scores(args, n: int) -> dict[str, tuple[float, int]]:
    """|g| and the first CI's iterations at each guess; "" the binary's own."""
    text = (args.into / f"casscf_{n:04d}.log").read_text()
    names = [Path(g.strip()).name for g in GUESS.findall(text)]
    return {
        g: (float(m[0]), int(m[2]))
        for g, m in zip(names, GRADIENT.findall(text), strict=True)
    }


def z_scores(args, n: int, name: str | None = None) -> dict[str, list[float]]:
    """Each predictor's first residual, a column each."""
    into = args.into / (name or f"z_{n:04d}") / "residuals"
    out = {p: [] for p in reachable(n)}
    for column in range(3):
        r = [
            np.fromfile(into / f"residual_{column}_{j}.f64")
            for j in range(1, min(n, REACH) + 1)
        ]
        for p in out:
            x = sum(w * v for w, v in zip(PREDICTORS[p], r, strict=False))
            out[p].append(float(np.linalg.norm(x)))
    return out


def own_log(args, n: int) -> Path:
    return args.base / f"{trajectory.label(n)}.log"


def logged(log: Path) -> list[tuple[str, float, int, float]]:
    """A step's columns: the first residual as printed, the last, the products
    between them and the bar."""
    out = []
    for at, residual, products, bar in PASS.findall(log.read_text()):
        if at == "0":
            out.append([residual, float(residual), 0, float(bar)])
        else:
            out[-1][1:3] = float(residual), int(products)
    return [tuple(c) for c in out]


def four_digits(x: float) -> str:
    """As Rust's {:.3e} prints it."""
    mantissa, exponent = f"{x:.3e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def cmd_validate(args) -> None:
    """Today's predictor recomputed against the trajectory's own record: |g|
    at every step, the residuals' four digits where the `z` run is there."""
    fine, worst, compared = True, 0.0, 0
    for n in args.at:
        got = want = []
        if finished(args.into / f"z_{n:04d}.log", "z"):
            got = [four_digits(x) for x in z_scores(args, n)["two"]]
            want = [c[0] for c in logged(own_log(args, n))]
            compared += len(want)
        record = json.loads(
            (args.base / trajectory.label(n) / "casscf.json").read_text()
        )["start_gradient_norm"]
        g = casscf_scores(args, n)
        off = [abs(g[k][0] / record - 1) for k in ("", "two+carried")]
        worst = max(worst, *off)
        ok = got == want and max(off) < 1e-6
        fine &= ok
        print(n, got, want, f"|g| {record:.6e}", "ok" if ok else "DIFFERS")
    print(f"{compared} residuals compared; |g| off by at most {worst:.1e} relative")
    for log in sorted(args.into.glob("again_*.log")):
        n = int(log.stem.removeprefix("again_"))
        z = z_scores(args, n, log.stem)["two"]
        text = (args.into / f"rerun_{n:04d}.log").read_text()
        for k, m in enumerate(RESIDUAL.findall(text)):
            off = abs(z[k] / float(m[3]) - 1)
            fine &= off <= 1e-8
            print(
                f"step {n} rerun, {COLUMNS[k]}: printed {m[3]}, "
                f"recomputed {z[k]:.17e}, off {off:.1e}"
            )
    sys.exit(0 if fine else 1)


def middle(x: list[float]) -> str:
    return f"{statistics.median(x):.2f} ({min(x):.2f} to {max(x):.2f})"


def cmd_table(args) -> None:
    """The scores over the steps with five behind them: the first point's at
    every one of `--at`, the Z-vectors' at those whose `z` run is there."""
    far = json.loads((args.into / "distances.json").read_text())
    g = {n: casscf_scores(args, n) for n in args.at}
    zs = [n for n in args.at if finished(args.into / f"z_{n:04d}.log", "z")]
    z = {n: z_scores(args, n) for n in zs}
    steps = [n for n in args.at if n >= REACH]
    z_steps = [n for n in zs if n >= REACH]
    ends = {n: logged(own_log(args, n)) for n in range(max(args.at) + 1)}
    median = statistics.median

    # ln(r_0 / r_end) a product, each column over its own solve.
    rate = []
    for k in range(3):
        own = [ends[n][k] for n in z_steps]
        rate.append([math.log(float(c[0]) / c[1]) / c[2] for c in own])
        each = middle([math.exp(x) for x in rate[k]])
        print(f"{COLUMNS[k]}: a product divides the residual by {each}")

    print(f"\nthe first point, {len(steps)} steps, {steps[0]} to {steps[-1]}\n")
    print(
        "| Predictor | Orbitals | CI, root 0 | CI, root 1 | First gradient | Its "
        "factor under today's | First CI, its CI predicted | Its CI carried |\n"
        "|---|" + "---:|" * 7
    )
    for p in PREDICTORS:
        cells = [f"{median([far[str(n)][p][i] for n in steps]):.1e}" for i in range(3)]
        cells.append(f"{median([g[n][p][0] for n in steps]):.1e}")
        cells.append(middle([g[n]["two"][0] / g[n][p][0] for n in steps]))
        for q in (p, f"{p}+carried"):
            cells.append(f"{median([g[n][q][1] for n in steps]):.0f}")
        print(f"| {TITLES[p]} | " + " | ".join(cells) + " |")

    print(f"\nthe Z-vectors, steps {z_steps}\n")
    print(
        "| Predictor | State 0 | State 1 | h_PQ | Factor: state 0 | State 1 | h_PQ "
        "| Products saved, all three |\n|---|" + "---:|" * 7
    )
    for p in PREDICTORS:
        under = [[z[n]["two"][k] / z[n][p][k] for n in z_steps] for k in range(3)]
        cells = [f"{median([z[n][p][k] for n in z_steps]):.1e}" for k in range(3)]
        cells += [middle(f) for f in under]
        saved = [
            sum(math.log(under[k][i]) / rate[k][i] for k in range(3))
            for i in range(len(z_steps))
        ]
        cells.append(middle(saved))
        print(f"| {TITLES[p]} | " + " | ".join(cells) + " |")

    print("\nthe answers' own errors: sqrt(sum_j c_j^2 r_(n-j)^2), medians\n")
    print(
        "| Predictor | Root of sum c_j^2 | First gradient | State 0 | State 1 | h_PQ |"
        "\n|---|---:|---:|---:|---:|---:|"
    )
    norm = {
        n: json.loads((args.base / trajectory.label(n) / "casscf.json").read_text())[
            "gradient_norm"
        ]
        for n in ends
    }
    errors = [norm, *({n: ends[n][k][1] for n in ends} for k in range(3))]
    for p, w in PREDICTORS.items():
        cells = [
            median(
                [math.hypot(*(c * e[n - j] for j, c in enumerate(w, 1))) for n in steps]
            )
            for e in errors
        ]
        row = " | ".join(f"{x:.1e}" for x in cells)
        print(f"| {TITLES[p]} | {math.hypot(*w):.1f} | {row} |")

    names = ("carried", "two", "three", "four", "aspc")
    head = "| Step | " + " | ".join(TITLES[p] for p in names) + " |\n|---:|"
    print("\nevery step's first gradient\n\n" + head + "---:|" * len(names))
    for n in args.at:
        cells = [f"{g[n][p][0]:.1e}" if p in g[n] else "–" for p in names]
        print(f"| {n} | " + " | ".join(cells) + " |")
    print("\nfirst residuals: states 0 and 1, h_PQ\n\n" + head + "---:|" * len(names))
    for n in zs:
        cells = [", ".join(f"{x:.1e}" for x in z[n].get(p, [])) or "–" for p in names]
        print(f"| {n} | " + " | ".join(cells) + " |")


def cmd_solves(args) -> None:
    """The whole steps from a predictor's start, beside the trajectory's own."""
    print(
        "| Step | Start | First gradient | Macro | J/K | First residuals | Products "
        "| Runs, s | Max of the gradients' difference |\n" + "|---:|---|" + "---:|" * 7
    )
    for n in args.at:
        own = args.base / trajectory.label(n)
        runs = [("the trajectory's", own, own.with_suffix(".log"))]
        for p in PREDICTORS:
            log = args.into / f"solve-{p}_{n:04d}.log"
            if finished(log, f"solve-{p}"):
                runs.append((TITLES[p], outputs(args, log.stem)[-1], log))
        for title, run, log in runs if len(runs) > 1 else []:
            record = json.loads((run / "casscf.json").read_text())
            z = logged(log)
            seconds = sum(s["run"] for s in ledger.load(run)["steps"]) * ledger.NS
            off = np.abs(np.load(run / "gradient.npy") - np.load(own / "gradient.npy"))
            print(
                f"| {n} | {title} | {record['start_gradient_norm']:.1e} "
                f"| {record['macro_iterations']} | {record['jk_passes']} "
                f"| {', '.join(f'{float(c[0]):.1e}' for c in z)} "
                f"| {', '.join(str(c[2]) for c in z)} | {seconds:.1f} "
                f"| {off.max():.1e} |"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = {
        "guess": cmd_guess,
        "loop": cmd_loop,
        "stride": cmd_stride,
        "run": cmd_run,
        "exec": cmd_exec,
        "validate": cmd_validate,
        "table": cmd_table,
        "solves": cmd_solves,
    }
    parser.add_argument("command", choices=commands)
    parser.add_argument(
        "--base", type=Path, default=HERE / "states" / "base", help="the trajectory"
    )
    parser.add_argument("--into", type=Path, default=HERE / "states" / "predictors")
    parser.add_argument("--at", type=int, nargs="*", default=list(range(2, 41)))
    parser.add_argument(
        "--kinds",
        nargs="*",
        default=["casscf", "z"],
        help="run: rerun, again and solve-<predictor> too",
    )
    parser.add_argument("--hold", type=int, default=8, help="runs a hold of the card")
    parser.add_argument("--gap", type=float, default=30.0, help="seconds between holds")
    parser.add_argument("--binary", type=Path, default=workstation.binary_of("cuda"))
    parser.add_argument("--commit", default="f1f255547+predictors.patch")
    parser.add_argument("--strides", type=int, nargs="*", default=[1, 2, 3, 4])
    parser.add_argument("--jobs", nargs="*", help="exec: kind:step")
    args = parser.parse_args()
    for k in ("base", "into", "binary"):
        if getattr(args, k):
            setattr(args, k, getattr(args, k).resolve())
    commands[args.command](args)


if __name__ == "__main__":
    main()
