#!/usr/bin/env python3
"""The milestone's baseline (#3187): what a nuclear Hessian costs by finite
differences of the analytic DF-RHF gradient, beside the analytic Hessian's
three rows, on one card ("Baseline" in ../README.md).

  uv run --group numeric python \\
      experimental/optimize_nuclear_hessian/baseline/baseline.py [--out DIR]

run under the card's lock (`devtools/lib.sh`'s `with_gpu_card cuda`). Each
run is a directory of its own under --out (default `.run/baseline` beside
this directory's parent, gitignored), its `config.toml` written there with
absolute paths; a run whose `timing.json` exists is read, not rerun, so a
killed set resumes, and `--fresh` starts over.

The runs, in order:

- `budget_gly5`, `budget_gly10`: `--budget-only` of `[scf]` with
  `[hessian]` at the defaults, which picks the molecule (the largest whose
  plan fits the card).
- `reference`: the SCF from SAD at the commutator tolerance below, with the
  run's `sync_stages` on, so its turn's `contract` stage is the device's
  time: the fp64 J/K pass's time, its rate by the turn's flop count, and
  the unit of the turn equivalents.
- `rate32`: the same with `[eri] fp32_copy`: its fp32 turns' `contract`
  gives the fp32 rate (the fp64 turns' share taken out at the reference's
  time a pass).
- `default`, `explicit`, `fp32`: `[scf] load` from `reference` with
  `[hessian]`: the defaults (writing the response's files, U among them,
  for the bound's ‖U‖); `[scf.response] explicit_orbital_hessian`; and
  `[eri] fp32_copy`.
- `plus`, `minus`: the one coordinate displaced by ±h, the SCF from the
  reference's orbitals (`[guess] type = "orbitals"`) at the same tolerance,
  with `[gradient]`. Each is the finite-difference Hessian's point.

It prints the acceptance (the central difference against the default
row's Hessian column, within twice the bound) and the table, and writes
`baseline.json` in --out. Exit 1 when the column is past the bar.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
REPO = EXPERIMENT.parents[1]
BINARY = REPO / "target" / "release" / "free-breakfast"

# CODATA 2018, the tree's (`fb_core::constants`).
BOHR_ANGSTROM = 0.529177210903

# The finite difference, fixed by analysis (README, "Baseline"): the
# Hessian element's target, the third derivative of the gradient it is
# bounded by, the step and the SCF's commutator tolerance.
TARGET = 1e-6
THIRD_DERIVATIVE = 20.0
STEP = 3e-4
COMMUTATOR_TOLERANCE = 1e-10
# The timed coordinate: the middle carbonyl O of gly5 (atom 18, 0-based)
# along z, its C=O bond's larger component.
ATOM, AXIS = 18, 2

BASIS = """
[basis]
name = "cc-pvdz"

[eri]
aux_basis = "cc-pvdz-jkfit"
"""


def scf_table(extra: str = "") -> str:
    return f"\n[scf]\ncommutator_tolerance = {COMMUTATOR_TOLERANCE:.0e}\n{extra}"


def write_config(run: Path, body: str) -> Path:
    run.mkdir(parents=True, exist_ok=True)
    path = run / "config.toml"
    path.write_text(body)
    return path


def free_breakfast(config: Path, log: Path, *args: str) -> subprocess.CompletedProcess:
    with log.open("w") as out:
        return subprocess.run(
            [str(BINARY), str(config), *args],
            stdout=out,
            stderr=subprocess.STDOUT,
            check=False,
        )


def run(out: Path, name: str, body: str) -> Path:
    """One run of the binary, its output `out/name/output`; read, not
    rerun, once its `timing.json` exists."""
    d = out / name
    result = d / "output"
    if (result / "timing.json").exists():
        print(f"{name}: read from {result}", flush=True)
        return result
    if d.exists():
        shutil.rmtree(d)
    config = write_config(d, f'output = "{result}"\n{body}')
    start = time.monotonic()
    done = free_breakfast(config, d / "run.log")
    if done.returncode != 0:
        log = d / "run.log"
        sys.exit(f"{name}: free-breakfast exited {done.returncode}; see {log}")
    print(f"{name}: {time.monotonic() - start:.1f} s", flush=True)
    return result


def budget(out: Path, xyz: Path) -> dict:
    """`--budget-only` of the Hessian at the defaults: accepted or not, and
    the refusal's last lines."""
    d = out / f"budget_{xyz.stem}"
    if d.exists():
        shutil.rmtree(d)
    body = f'[molecule]\nxyz = "{xyz}"\n{BASIS}\n[scf]\n\n[hessian]\n'
    config = write_config(d, f'output = "{d / "output"}"\n{body}')
    done = free_breakfast(config, d / "run.log", "--budget-only")
    text = (d / "run.log").read_text().strip().splitlines()
    return {"fits": done.returncode == 0, "tail": text[-6:]}


def timing(result: Path) -> dict:
    return json.loads((result / "timing.json").read_text())


def wall(result: Path) -> float:
    """The run's setup, budget and execute, seconds."""
    t = timing(result)
    return (t["setup"] + t["budget"] + t["execute"]) * 1e-9


def find_scope(scopes: list, name: str) -> dict | None:
    for s in scopes:
        if s["name"] == name and "gpu" not in s:
            return s
        found = find_scope(s["scopes"], name)
        if found is not None:
            return found
    return None


def contract(result: Path) -> tuple[float, int]:
    """The SCF loop's `contract` stage: its total seconds and its count."""
    (scf,) = (s for s in timing(result)["steps"] if s["name"] == "scf")
    stage = find_scope(scf["scopes"], "contract")
    return stage["total"] * 1e-9, stage["count"]


def step_seconds(result: Path) -> dict[str, float]:
    """Each step's run + write + sync, as `devtools/timing.py` times it."""
    return {
        s["name"]: (s["run"] + s.get("write", 0) + s["sync"]) * 1e-9
        for s in timing(result)["steps"]
        if not s["loaded"]
    }


def scf_json(result: Path) -> dict:
    return json.loads((result / "scf.json").read_text())


def displaced(xyz: Path, target: Path, atom: int, axis: int, bohr: float) -> None:
    lines = xyz.read_text().splitlines()
    fields = lines[2 + atom].split()
    fields[1 + axis] = f"{float(fields[1 + axis]) + bohr * BOHR_ANGSTROM:.12f}"
    lines[2 + atom] = "  ".join(fields)
    target.write_text("\n".join(lines) + "\n")


def dims(result: Path) -> tuple[int, int | None, int]:
    """n_ao, n_aux and n_occ: the orbitals' rows, B's rows as the budget
    table counts them, and the SCF's occupied count."""
    c = np.load(result / "orbitals.npy", mmap_mode="r")
    table = (result / "budget.txt").read_text()
    rows = re.search(r"eri takes \d+ of (\d+) units", table)
    n_aux = int(rows.group(1)) if rows else None
    return c.shape[0], n_aux, scf_json(result)["n_alpha"]


def turn_flops(n_ao: int, n_aux: int, n_occ: int) -> float:
    """One SCF turn's J/K `contract` flops (`fb-integrals`' df_eri pass,
    the occupied factor): the half-transform `B_Q C`, `2 n_aux n² n_occ`;
    K's syrk, `n (n + 1) n_occ n_aux`; J's two gemvs, `2 n_aux (n² + n
    n_occ)`."""
    n = n_ao
    half = 2 * n_aux * n * n * n_occ
    syrk = n * (n + 1) * n_occ * n_aux
    gemvs = 2 * n_aux * (n * n + n * n_occ)
    return half + syrk + gemvs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, default=EXPERIMENT / ".run" / "baseline")
    p.add_argument("--fresh", action="store_true", help="remove --out first")
    p.add_argument("--n-aux", type=int, help="n_aux, when the log does not say it")
    args = p.parse_args()
    out = args.out.resolve()
    if args.fresh and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    if not BINARY.exists():
        sys.exit(f"no {BINARY}: cargo build --release --locked -p fb-steps")

    data = REPO / "tests" / "data"
    sizes = {name: budget(out, data / f"{name}.xyz") for name in ("gly5", "gly10")}
    for name, b in sizes.items():
        print(f"budget {name}: {'fits' if b['fits'] else 'refused'}", flush=True)
    fitting = [n for n in ("gly10", "gly5") if sizes[n]["fits"]]
    if not fitting:
        sys.exit("neither gly5 nor gly10 fits the card at the defaults")
    molecule = fitting[0]
    xyz = data / f"{molecule}.xyz"
    head = f'[molecule]\nxyz = "{xyz}"\n{BASIS}'

    reference = run(out, "reference", f"sync_stages = true\n{head}{scf_table()}")
    rate32 = run(
        out,
        "rate32",
        f"sync_stages = true\n{head}fp32_copy = true\n{scf_table()}",
    )
    load = f'input = "{reference}"\n{head}'
    hessian = "\n[hessian]\n"
    loaded = scf_table("load = true")
    response = "\n[scf.response]\n"
    fp32 = f'input = "{reference}"\n{head}fp32_copy = true\n'
    rows = {
        "default": run(
            out, "default", f"{load}{loaded}{response}write = true\n{hessian}"
        ),
        "explicit": run(
            out,
            "explicit",
            f"{load}{loaded}{response}explicit_orbital_hessian = true\n{hessian}",
        ),
        "fp32": run(out, "fp32", f"{fp32}{loaded}{hessian}"),
    }
    points = {}
    for sign, name in ((1, "plus"), (-1, "minus")):
        moved = out / "xyz" / f"{molecule}_{name}.xyz"
        moved.parent.mkdir(exist_ok=True)
        displaced(xyz, moved, ATOM, AXIS, sign * STEP)
        body = (
            f'input = "{reference}"\n[molecule]\nxyz = "{moved}"\n{BASIS}'
            f'\n[guess]\ntype = "orbitals"\n{scf_table()}\n[gradient]\n'
        )
        points[name] = run(out, name, body)

    # The acceptance: the central difference against the analytic column.
    column = 3 * ATOM + AXIS
    g = {k: np.load(v / "gradient.npy").reshape(-1) for k, v in points.items()}
    fd = (g["plus"] - g["minus"]) / (2 * STEP)
    h = {k: np.load(v / "hessian.npy") for k, v in rows.items()}
    u = np.load(rows["default"] / "orbital_response.npy")
    u_norm = float(np.linalg.norm(u.reshape(u.shape[0], -1), axis=1).max())
    residuals = {k: scf_json(v)["residual"] for k, v in points.items()}
    truncation = STEP**2 / 6 * THIRD_DERIVATIVE
    gradient_error = math.sqrt(2) * u_norm * COMMUTATOR_TOLERANCE / STEP
    bound = truncation + gradient_error
    differences = {k: float(np.abs(fd - v[:, column]).max()) for k, v in h.items()}
    passed = differences["default"] <= 2 * bound
    print(
        f"\ncoordinate {column} (atom {ATOM}, axis {'xyz'[AXIS]}), "
        f"h = {STEP:g} bohr, commutator tolerance {COMMUTATOR_TOLERANCE:g}",
        flush=True,
    )
    print(
        f"  max ‖U^y‖ = {u_norm:.4f}; "
        f"truncation (h²/6)·{THIRD_DERIVATIVE:g} = {truncation:.3e}, "
        f"gradient √2 ‖U‖ τ / h = {gradient_error:.3e}, "
        f"bound {bound:.3e}, bar {2 * bound:.3e}"
    )
    print(
        "  the points' final commutators: "
        + ", ".join(f"{k} {v:.2e}" for k, v in residuals.items())
    )
    print(
        f"  max |central − H[:, {column}]|: "
        + ", ".join(f"{k} {v:.3e}" for k, v in differences.items())
    )
    largest = np.abs(h["default"][:, column]).max()
    print(
        f"  the column's largest element {largest:.4f}: {'PASS' if passed else 'FAIL'}"
    )

    # The rates and the turn equivalents.
    n_ao, n_aux, n_occ = dims(reference)
    n_aux = args.n_aux or n_aux
    if n_aux is None:
        sys.exit("n_aux not in the reference's log: pass --n-aux")
    flops = turn_flops(n_ao, n_aux, n_occ)
    t64_total, t64_count = contract(reference)
    turn = t64_total / t64_count
    t_total, t_count = contract(rate32)
    s32 = scf_json(rate32)
    n32 = s32["fp32_iterations"]
    t32 = (t_total - (t_count - n32) * turn) / n32
    rate64, rate32_ = flops / turn * 1e-9, flops / t32 * 1e-9
    card = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()

    n_atom = 0
    for line in xyz.read_text().splitlines()[2:]:
        n_atom += bool(line.split())
    point = {k: wall(v) for k, v in points.items()}
    one = point["plus"]
    table = [
        ("finite difference: one displaced point (`plus`)", one),
        (f"finite difference, one-sided: × 3N = {3 * n_atom}", one * 3 * n_atom),
        (f"finite difference, central: × 6N = {6 * n_atom}", one * 6 * n_atom),
    ]
    names = {
        "default": "analytic, the defaults",
        "explicit": "analytic, `[scf.response] explicit_orbital_hessian = true`",
        "fp32": "analytic, `[eri] fp32_copy = true`",
    }
    table += [(names[k], wall(v)) for k, v in rows.items()]
    one_sided, central = one * 3 * n_atom, one * 6 * n_atom
    print(
        f"\n{card}; {molecule}: n_ao {n_ao}, n_aux {n_aux}, n_occ {n_occ}; "
        f"a turn's contract {flops * 1e-9:.1f} GFLOP: "
        f"fp64 {turn:.4f} s ({rate64:.0f} GFLOP/s, {t64_count} passes), "
        f"fp32 {t32:.4f} s ({rate32_:.0f} GFLOP/s, {n32} of {t_count} passes)\n",
        flush=True,
    )
    print(
        "| Row | Seconds | fp64 turn equivalents "
        "| Analytic over one-sided | Analytic over central |"
    )
    print("|---|---|---|---|---|")
    for label, seconds in table:
        ratio = ("—", "—")
        if label.startswith("analytic"):
            ratio = (f"{seconds / one_sided:.3f}", f"{seconds / central:.3f}")
        cells = [label, f"{seconds:.1f}", f"{seconds / turn:.0f}", *ratio]
        print("| " + " | ".join(cells) + " |")
    for k, v in points.items():
        s = scf_json(v)
        steps = step_seconds(v)
        print(
            f"{k}: {s['iterations']} SCF turns, scf {steps.get('scf', 0):.2f} s, "
            f"gradient steps {sum(t for n, t in steps.items() if 'gradient' in n):.2f}"
            " s, "
            f"run {wall(v):.2f} s"
        )
    for k, v in rows.items():
        steps = step_seconds(v)
        hj = json.loads((v / "hessian.json").read_text())["cphf"]
        top = sorted(steps.items(), key=lambda kv: -kv[1])[:4]
        print(
            f"{k}: cphf {hj}; "
            + ", ".join(f"{n} {t:.1f} s" for n, t in top)
            + f"; run {wall(v):.1f} s"
        )

    record = {
        "card": card,
        "molecule": molecule,
        "budget": sizes,
        "dims": {"n_ao": n_ao, "n_aux": n_aux, "n_occ": n_occ, "n_atom": n_atom},
        "step": STEP,
        "commutator_tolerance": COMMUTATOR_TOLERANCE,
        "third_derivative": THIRD_DERIVATIVE,
        "coordinate": column,
        "u_norm": u_norm,
        "truncation": truncation,
        "gradient_error": gradient_error,
        "bound": bound,
        "differences": differences,
        "point_residuals": residuals,
        "turn_flops": flops,
        "turn_fp64_seconds": turn,
        "turn_fp32_seconds": t32,
        "rate_fp64_gflops": rate64,
        "rate_fp32_gflops": rate32_,
        "point_seconds": point,
        "point_turns": {k: scf_json(v)["iterations"] for k, v in points.items()},
        "analytic_seconds": {k: wall(v) for k, v in rows.items()},
        "passed": passed,
    }
    (out / "baseline.json").write_text(json.dumps(record, indent=2) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
