"""The carried step with its core frozen and not (#7116). `README.md` says
what it found.

    frozen.py run --system S [--variants a,b] [--lrsb DIR] [--timeout S]
    frozen.py plans --lrsb DIR               full L-RSB's plans on this card
    frozen.py read --system S                the runs into frozen.json
    frozen.py page                           write tables.md from it

A system is ../step_redundancy's (`workstation.py`), or `lrsb`, full L-RSB
at SA2-CAS(12,12) from its converged run. A variant is one path of that
harness (`earlier`, `previous`, `step`, `cold`) under runs/<system>/<variant>/:

    all      [gradient] alone, frozen_core = false
    frozen   [gradient] alone, frozen_core = true
    nac      the carried step as it is: [gradient] and [nac], all-electron

`[nac]` beside a frozen core is refused at setup, so the first two are the
carried step without its coupling. Every run takes the card's lock itself,
one hold a run: never wrap `run` or `plans` in `with_gpu_card`. Needs numpy:
`uv run --group numeric python experimental/step_frozen_core/frozen.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step_redundancy"))
sys.path.insert(0, str(HERE.parent / "device_lambda"))
import ledger  # noqa: E402
import sizing  # noqa: E402
import workstation as ws  # noqa: E402

RUNS = HERE / "runs"
RECORD, PAGE = HERE / "frozen.json", HERE / "tables.md"
CARD = "cuda"
# This directory's runs are one card's. The harness's own label for a CUDA
# card is the workstation's, so it is set here, in this process alone, and
# its 8000 MiB caps for that card's L-RSB runs are dropped: every run takes
# this card's default cap.
LABEL = "GH200 480GB, 97.9 GiB, CUDA"
ws.CARDS[CARD] = LABEL
ws.RUNS = RUNS
VARIANTS = {
    "all": "All-electron",
    "frozen": "Frozen core",
    "nac": "All-electron, with `[nac]`",
}
SYSTEMS = {**ws.SYSTEMS, "lrsb": "Full L-RSB, SA2-CAS(12,12)"}
ORDER = ("psb3", "decapentaene", "lrsb-cas10", "lrsb")
GRADIENT_BAR = ledger.GRADIENT_BAR  # #4969's, hartree/bohr
EV = 27.211386245988


# ---------------------------------------------------------------- the runs


def lrsb_configs(lrsb: str, into: Path) -> list[tuple[str, dict]]:
    """Full L-RSB's path from its converged SA2-CAS(12,12) run, as
    `ledger.py run --lrsb` writes it, at the harness's host threads."""
    sim = Path(lrsb).resolve()
    into.mkdir(parents=True, exist_ok=True)
    out = ledger.path_configs(
        tomllib.loads(ledger.CARRIED.read_text()),
        sim / "261213" / "02_energy" / "out",
        sim / "261213" / "LRSB_S1_trans.xyz",
        sim / "md_step" / "lrsb_md.xyz",
        into,
    )
    for _, c in out:
        c["resources"]["host_compute_threads"] = ws.HOST_THREADS
    return out


def configs(system: str, lrsb: str | None, variant: str) -> list[tuple[str, dict]]:
    """A variant's path. `converged` is `all`'s for every variant: it is a
    CASSCF alone, which no `[nevpt2]` key reaches."""
    into = RUNS / system / variant
    into.mkdir(parents=True, exist_ok=True)
    if system == "lrsb":
        if not lrsb:
            sys.exit("--system lrsb needs --lrsb DIR, .temp/nevpt2/rsb/sim/")
        out = lrsb_configs(lrsb, into)
    else:
        if variant != "all" and not (into / "converged").exists():
            (into / "converged").symlink_to(Path("..") / "all" / "converged")
        out = ws.configs(system, lrsb, into, None, CARD)
    for name, c in out:
        c["resources"].pop("device_cap_mib", None)
        if name == "converged":
            continue
        c["nevpt2"]["frozen_core"] = variant == "frozen"
        if variant != "nac":
            c.pop("nac", None)
    return out


def cmd_run(args) -> None:
    binary = ws.binary_of(CARD)
    for variant in args.variants.split(","):
        into = RUNS / args.system / variant
        only = args.only.split(",")
        for run, config in configs(args.system, args.lrsb, variant):
            if run not in only:
                continue
            if (into / run / "timing.json").exists():
                print(f"{into / run} is there already: not run again")
                continue
            path, log = into / f"{run}.toml", into / f"{run}.log"
            head = f"# {run} of {args.system}, {variant}: written by frozen.py"
            path.write_text(ledger.toml_text(config, head))
            # Inside the lock: a wedged card ends the run, not the queue.
            me = ["timeout", "-k", "30", str(args.timeout), sys.executable]
            me += [str(HERE / "frozen.py"), "exec", ws.head()]
            me += [str(binary), str(path), str(log)]
            code = ws.locked_call(CARD, me).returncode
            if code != 0:
                sys.exit(f"{path} failed ({code}); see {log}")
            meta = json.loads(log.with_suffix(".meta.json").read_text())
            print(f"{args.system} {variant} {run}: {meta['seconds']:.1f} s", flush=True)


def cmd_exec(args) -> None:
    """One run, the lock held: the harness's, under this card's label."""
    sys.exit(
        ws.exec_one(
            args.commit, CARD, Path(args.binary), Path(args.config), Path(args.log)
        )
    )


# ---------------------------------------------------------------- the plans


NO_COUPLING = re.compile(
    r"'(/[^']+\.json)' is of .*, not the config's states \[([\d, ]*)\] and no coupling"
)


def stage(into: Path) -> None:
    """`sizing.plan`, with no card visible: `into`/config.toml and the
    stand-ins setup asks for, a refusal at a time. A start's record of a
    plan without `[nac]` is written here: sizing.py's names a coupling."""
    config = sizing.staged_config(into / "source.toml", into)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}
    made: dict = {}
    for _ in range(200):
        run = subprocess.run(
            [str(ws.binary_of(CARD)), str(config), "--budget-only"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        text = run.stdout + run.stderr
        if run.returncode == 0:
            return
        if (m := NO_COUPLING.search(text)) and m[1] not in made:
            states = [int(x) for x in m[2].split(",")]
            record = {"rho": 0.0, "states": states, "quasi_degenerate": {"mix": [1.0]}}
            Path(m[1]).write_text(json.dumps(record))
            made[m[1]] = 1
        elif not sizing.stand_in(text, into, made):
            break
    sys.exit(f"{config}: the plan was refused:\n{text[-2000:]}")


def cmd_plans(args) -> None:
    """Full L-RSB's `step` planned on this card at its default cap, each
    variant from `device_lambda/sizing.py`'s zero-filled stand-ins for the
    two earlier points, which no byte of the plan reads."""
    got = {}
    for variant in VARIANTS:
        into = RUNS / "plans" / variant
        into.mkdir(parents=True, exist_ok=True)
        source = tomllib.loads(ledger.CARRIED.read_text())
        xyz = Path(args.lrsb).resolve() / "md_step" / "lrsb_md.xyz"
        source["molecule"]["xyz"] = str(xyz)
        source["input"] = str(into / "none")
        source["casscf"]["earlier_input"] = str(into / "none")
        source["resources"] = {"host_compute_threads": ws.HOST_THREADS}
        source["nevpt2"]["frozen_core"] = variant == "frozen"
        if variant != "nac":
            source.pop("nac")
        (into / "source.toml").write_text(ledger.toml_text(source, "# plans' source"))
        stage(into)
        run = ws.locked_call(
            CARD,
            [str(ws.binary_of(CARD)), str(into / "config.toml"), "--budget-only"],
            capture_output=True,
            text=True,
        )
        text = run.stdout + run.stderr
        (into / f"{CARD}-default.txt").write_text(text)
        if "memory budget:" not in text:
            sys.exit(f"{variant}: no plan ({run.returncode}): {text[-2000:]}")
        got[variant] = text
        print(variant, re.search(r"memory budget: (\w+)", text).group(0), flush=True)
    save("plans", got)


# ---------------------------------------------------------------- reading


def solve_rows(run: ws.Run) -> list:
    """`workstation.solves_page_rows`, less the solves a run has none of
    (h_PQ's, without `[nac]`)."""
    out = []
    for label, step, path in ledger.SOLVES:
        root = ledger.node(run.steps[step], path)
        if root is None:
            continue
        rows, jk, rest = ledger.solve_rows(root)
        out.append([f"{label} › the J/K pass", ws.count(root, "contract"), *jk])
        out += [[f"{label} › {n}", r[0], r[1], r[2]] for n, r in rows.items()]
        out.append([f"{label} › no scope", 1, *rest])
    return out


ROWS = {
    "stages": ws.stage_rows,
    "walks": ws.walk_page_rows,
    "rhs": ws.rhs_page_rows,
    "solves": solve_rows,
}


def read_run(into: Path, name: str) -> dict:
    run = ws.Run(into, name)
    e = ledger.qd_energies(run.dir)
    g = np.load(run.dir / "gradient.npy")
    casscf = json.loads((run.dir / "casscf.json").read_text())
    config = tomllib.loads((into / f"{name}.toml").read_text())
    # The chemical core of H, C and N: a 1s on every atom but hydrogen.
    names, _ = ledger.read_xyz(Path(config["molecule"]["xyz"]))
    heavy = sum(n != "H" for n in names)
    return {
        "card": run.meta["card"],
        "seconds": run.meta["seconds"],
        "n_core": casscf["n_core"],
        "frozen": heavy if config["nevpt2"]["frozen_core"] else 0,
        "energies": e,
        "gap": e[1] - e[0],
        "gradient_max": np.abs(g).max(axis=(1, 2)).tolist(),
        "gradient_norm": np.linalg.norm(g, axis=(1, 2)).tolist(),
        "difference_max": float(np.abs(g[1] - g[0]).max()),
        "difference_norm": float(np.linalg.norm(g[1] - g[0])),
        "casscf_gradient": casscf["gradient_norm"],
        "counts": run.counts(),
        **{
            key: [[r[0], r[1], round(r[2], 4), round(r[3], 4)] for r in rows(run)]
            for key, rows in ROWS.items()
        },
    }


def compare(run: Path, ref: Path) -> dict:
    """`run` less `ref`: energies in hartree, gradients in hartree/bohr, and
    each as a part of ref's."""
    e, e0 = (np.array(ledger.qd_energies(r)) for r in (run, ref))
    g, g0 = (np.load(r / "gradient.npy") for r in (run, ref))
    d, d0 = g[1] - g[0], g0[1] - g0[0]
    gap, gap0 = e[1] - e[0], e0[1] - e0[0]
    return {
        "energy": (e - e0)[:2].tolist(),
        "gap": float(gap - gap0),
        "gap_relative": float((gap - gap0) / gap0),
        "gradient_max": np.abs(g - g0).max(axis=(1, 2)).tolist(),
        "gradient_norm": np.linalg.norm(g - g0, axis=(1, 2)).tolist(),
        "gradient_relative": (
            np.linalg.norm(g - g0, axis=(1, 2)) / np.linalg.norm(g0, axis=(1, 2))
        ).tolist(),
        "largest_relative": float(np.abs(g - g0).max() / np.abs(g0).max()),
        "difference_max": float(np.abs(d - d0).max()),
        "difference_norm": float(np.linalg.norm(d - d0)),
        "difference_relative": float(np.linalg.norm(d - d0) / np.linalg.norm(d0)),
    }


def cmd_read(args) -> None:
    into = RUNS / args.system
    got: dict = {}
    for variant in VARIANTS:
        runs = [
            n for n in ("cold", "step") if (into / variant / n / "timing.json").exists()
        ]
        if runs:
            got[variant] = {n: read_run(into / variant, n) for n in runs}
            if len(runs) == 2:
                c = compare(into / variant / "step", into / variant / "cold")
                got[variant]["step_cold"] = c
    for name in ("cold", "step"):
        if all(name in got.get(v, {}) for v in ("all", "frozen")):
            got[f"frozen_all_{name}"] = compare(
                into / "frozen" / name, into / "all" / name
            )
    save(args.system, got)
    for line in acceptance(args.system, got):
        print(line)


def save(key: str, got: dict) -> None:
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    record[key] = got
    # One run a line, so a run's change is one line of a diff.
    text = ",\n".join(
        f" {json.dumps(k)}: {{\n"
        + ",\n".join(
            f"  {json.dumps(n)}: {json.dumps(v, ensure_ascii=False)}"
            for n, v in part.items()
        )
        + "\n }"
        for k, part in record.items()
    )
    RECORD.write_text("{\n" + text + "\n}\n")


def acceptance(system: str, got: dict) -> list[str]:
    """Each variant's `step` against its own `cold`, at #4969's bar."""
    lines = []
    for variant, runs in got.items():
        if (c := runs.get("step_cold")) is None:
            continue
        worst = max(c["gradient_max"])
        gated = system != "lrsb" and variant != "nac"
        verdict = (
            ("pass" if worst <= GRADIENT_BAR else "FAIL") if gated else "not gated"
        )
        lines.append(
            f"- {SYSTEMS[system]}, {VARIANTS[variant].lower()}: `step` against its "
            f"`cold`, max \\|Δg\\| {worst:.2e} hartree/bohr against "
            f"{GRADIENT_BAR:.0e}, {c['largest_relative']:.2e} of the largest "
            f"component; ΔE {max(map(abs, c['energy'])):.1e} hartree: {verdict}"
        )
    return lines


# ---------------------------------------------------------------- the page


def table(head: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    return lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def two(values: list[float]) -> str:
    return ", ".join(f"{v:.2e}" for v in values)


def error_rows(record: dict, name: str) -> list[str]:
    rows = []
    for system in ORDER:
        got = record.get(system, {})
        if (c := got.get(f"frozen_all_{name}")) is None:
            continue
        ref, fro = got["all"][name], got["frozen"][name]
        rows.append(
            [
                SYSTEMS[system],
                f"{fro['frozen']} of {ref['n_core']}",
                f"{ref['gap']:.6f}",
                f"{c['gap']:+.2e} ({1000 * EV * c['gap']:+.2f} meV)",
                f"{100 * c['gap_relative']:+.3f} %",
                two(c["energy"]),
                two(ref["gradient_norm"]),
                two(c["gradient_max"]),
                two(c["gradient_norm"]),
                ", ".join(f"{100 * v:.2f} %" for v in c["gradient_relative"]),
                f"{ref['difference_norm']:.4f}",
                f"{c['difference_max']:.2e}",
                f"{c['difference_norm']:.2e}",
                f"{100 * c['difference_relative']:.2f} %",
            ]
        )
    head = ["System", "Frozen, of the core", "Gap, hartree", "Δgap, hartree"]
    head += ["Δgap, relative", "ΔE, states 0, 1, hartree", "‖g‖, states 0, 1"]
    head += ["max \\|Δg\\|, states 0, 1, hartree/bohr", "‖Δg‖, states 0, 1"]
    head += ["‖Δg‖ / ‖g‖", "‖g₁ − g₀‖", "max \\|Δ(g₁ − g₀)\\|", "‖Δ(g₁ − g₀)‖"]
    head += ["‖Δ(g₁ − g₀)‖ / ‖g₁ − g₀‖"]
    return table(head, rows)


COUNTS = (
    ("Wall time, the run, s", lambda r: f"{r['seconds']:.1f}"),
    ("The steps' runs, s", lambda r: f"{r['counts']['runs_s']:.1f}"),
    ("Blocked in a sync, s", lambda r: f"{r['counts']['blocked_s']:.1f}"),
    ("Frozen orbitals, of the core", lambda r: f"{r['frozen']} of {r['n_core']}"),
    ("CASSCF macro iterations", lambda r: r["counts"]["macro"]),
    ("CASSCF orbital Hessian products", lambda r: r["counts"]["hessian"]),
    ("CASSCF J/K calls", lambda r: r["counts"]["jk"]),
    ("CASSCF sigmas", lambda r: r["counts"]["casscf_sigmas"]),
    (
        "Z-vector products, a call each (probe)",
        lambda r: (
            ", ".join(map(str, r["counts"]["products"])) + f" ({r['counts']['probe']})"
        ),
    ),
    ("Z-vector sigmas", lambda r: r["counts"]["z_sigmas"]),
    ("J/K passes, the whole run", lambda r: r["counts"]["jk_total"]),
    ("Syncs, the whole run", lambda r: r["counts"]["syncs"]),
    (
        "Device peak, planned, of the cap",
        lambda r: f"{r['counts']['planned']} of {r['counts']['cap']}",
    ),
    (
        "Device peak, sampled, less what was in use, MiB",
        lambda r: r["counts"]["vram_peak_mib"] - r["counts"]["vram_before_mib"],
    ),
    (
        "Claims granted, of the units asked",
        lambda r: "<br>".join(
            f"`{k}` {g} of {m}, {b}" for k, g, m, b in r["counts"]["claims"]
        ),
    ),
    ("Load average at the start", lambda r: f"{r['counts']['load_start']:.1f}"),
    ("Commit", lambda r: f"`{r['counts']['commit']}`"),
)


def columns(got: dict) -> list[tuple[str, dict]]:
    """A system's runs, in the tables' column order."""
    pairs = (("all", "step"), ("frozen", "step"), ("nac", "step"))
    pairs += (("all", "cold"), ("frozen", "cold"))
    return [
        (f"{VARIANTS[v]}, `{n}`", got[v][n]) for v, n in pairs if n in got.get(v, {})
    ]


def row_table(cols: list[tuple[str, dict]], key: str, least: float) -> list[str]:
    """One row a scope: each run's calls and seconds. A row every run gives
    under `least` of its own sum is summed into the last."""
    per = [{r[0]: r for r in run[key]} for _, run in cols]
    sums = [sum(r[2] for r in p.values()) for p in per]
    labels = list(dict.fromkeys(label for p in per for label in p))
    head = [f"Row ({key})"] + [f"{name}: calls, s" for name, _ in cols]
    rows, small = [], [0.0] * len(cols)
    for label in labels:
        got = [p.get(label, [label, 0, 0.0, 0.0]) for p in per]
        if not any(r[1] for r in got):
            continue
        if all(r[2] < least * s for r, s in zip(got, sums, strict=True)):
            small = [a + r[2] for a, r in zip(small, got, strict=True)]
            continue
        rows.append([label, *(f"{r[1]}, {r[2]:.2f}" if r[1] else "" for r in got)])
    if least:
        under = f"every row under {100 * least:.0f} %"
        rows.append([under, *(f"{s:.2f}" for s in small)])
    rows.append(["**Sum**", *(f"**{s:.2f}**" for s in sums)])
    return table(head, rows)


def plan_lines(plans: dict) -> list[str]:
    for variant, name in VARIANTS.items():
        ws.CARDS[variant] = name
    return ws.plan_lines([(v, None, text) for v, text in plans.items()])


def cmd_page(_args) -> None:
    record = json.loads(RECORD.read_text())
    lines = ["# The tables", "", "Written by `frozen.py page` from `frozen.json`;"]
    lines += ["[`README.md`](README.md) reads them. Every run and every plan is"]
    lines += [f"one card's: {LABEL}.", ""]
    lines += ["## The error: frozen core less all-electron", ""]
    for name in ("cold", "step"):
        lines += [f"Between the two `{name}` runs:", "", *error_rows(record, name), ""]
    lines += ["## Acceptance", ""]
    for system in ORDER:
        lines += acceptance(system, record.get(system, {}))
    for system in ORDER:
        if not (got := record.get(system)):
            continue
        cols = columns(got)
        lines += ["", f"## {SYSTEMS[system]}", ""]
        lines += table(
            ["Count", *(name for name, _ in cols)],
            [[k, *(f(r) for _, r in cols)] for k, f in COUNTS],
        )
        steps = [c for c in cols if "`step`" in c[0]]
        for key in ROWS:
            lines += ["", *row_table(steps, key, 0.0 if key == "stages" else 0.01)]
    if "plans" in record:
        lines += ["", "## Full L-RSB's plans", "", *plan_lines(record["plans"])]
    PAGE.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("plans", "run", "read", "page"):
        q = sub.add_parser(name)
        if name in ("plans", "run"):
            q.add_argument("--lrsb", required=name == "plans")
        if name in ("run", "read"):
            q.add_argument("--system", choices=SYSTEMS, required=True)
        if name == "run":
            q.add_argument("--variants", default=",".join(VARIANTS))
            q.add_argument("--only", default="converged,earlier,previous,step,cold")
            q.add_argument("--timeout", type=int, default=600)
    q = sub.add_parser("exec", help="one run, the lock held (run's own)")
    for name in ("commit", "binary", "config", "log"):
        q.add_argument(name)
    args = p.parse_args()
    globals()[f"cmd_{args.command}"](args)


if __name__ == "__main__":
    main()
