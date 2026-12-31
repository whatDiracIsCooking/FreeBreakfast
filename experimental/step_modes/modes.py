"""The carried step by what a dynamics mode asks of it (#7698): one gradient
or two, with the coupling or without, all-electron or with a frozen core.
`README.md` says what it found.

    modes.py run --system S [--variants a,b] [--only a,b] [--lrsb DIR]
    modes.py refused --system S              the two configs setup refuses
    modes.py read --system S                 the runs into modes.json
    modes.py page                            write tables.md from it

A system is ../step_redundancy's (`workstation.py`). A variant is one path of
that harness (`converged`, `earlier`, `previous`, `step`, `cold`) under
runs/<system>/<variant>/, `converged` being `joint`'s for every variant: it is
a CASSCF alone, which no key a variant edits reaches. Every run takes the
card's lock itself, one hold a run: never wrap one in `with_gpu_card`. Needs
numpy: `uv run --group numeric python experimental/step_modes/modes.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step_redundancy"))
import ledger  # noqa: E402
import workstation as ws  # noqa: E402

RUNS = HERE / "runs"
ws.RUNS = RUNS  # the pause between two holds is this directory's
RECORD, PAGE = HERE / "modes.json", HERE / "tables.md"
CARD = "cuda"
STATE = 1  # the one state a single gradient is asked for: the upper QD state
# A variant: its name in a table, its [gradient], whether it has [nac], and
# its frozen_core.
BOTH, ONE = {"roots": [0, 1]}, {"root": STATE}
VARIANTS = {
    "joint": ("(i) two gradients, the coupling", BOTH, True, False),
    "two": ("(ii) two gradients", BOTH, False, False),
    "one-nac": ("(iii) one gradient, the coupling", ONE, True, False),
    "one": ("(iv) one gradient", ONE, False, False),
    "two-frozen": ("(ii), frozen core", BOTH, False, True),
    "one-frozen": ("(iv), frozen core", ONE, False, True),
}
REFUSED = {
    "joint-frozen": ("(i), frozen core", BOTH, True, True),
    "one-nac-frozen": ("(iii), frozen core", ONE, True, True),
}
SYSTEMS = ("psb3", "decapentaene", "lrsb-cas10")


# ---------------------------------------------------------------- the runs


def configs(system: str, lrsb: str | None, variant: str) -> list[tuple[str, dict]]:
    into = RUNS / system / variant
    into.mkdir(parents=True, exist_ok=True)
    if variant != "joint" and not (into / "converged").is_symlink():
        (into / "converged").symlink_to(Path("..") / "joint" / "converged")
    _, gradient, nac, frozen = {**VARIANTS, **REFUSED}[variant]
    out = ws.configs(system, lrsb, into, None, CARD)
    if variant == "joint":
        return out  # the harness's own path, not a key changed
    for _, c in out[1:]:
        c["gradient"] = dict(gradient)
        c["nevpt2"]["frozen_core"] = frozen
        if not nac:
            c.pop("nac")
    return out


def write_config(path: Path, config: dict, what: str) -> None:
    path.write_text(ledger.toml_text(config, f"# {what}: written by modes.py"))


def cmd_run(args) -> None:
    for variant in args.variants.split(","):
        into = RUNS / args.system / variant
        for run, config in configs(args.system, args.lrsb, variant):
            if run not in args.only.split(",") or (into / run / "timing.json").exists():
                continue
            path, log = into / f"{run}.toml", into / f"{run}.log"
            write_config(path, config, f"{run} of {args.system}, {variant}")
            ws.run_config(CARD, ws.binary_of(CARD), path, log)
            meta = json.loads(log.with_suffix(".meta.json").read_text())
            print(f"{args.system} {variant} {run}: {meta['seconds']:.1f} s", flush=True)


def cmd_refused(args) -> None:
    """`--budget-only` of the coupling beside a frozen core: the plan's words."""
    got = {}
    for variant in REFUSED:
        config = dict(configs(args.system, args.lrsb, variant))["cold"]
        path = RUNS / args.system / variant / "cold.toml"
        write_config(path, config, f"cold of {args.system}, {variant}")
        run = ws.locked_call(
            CARD,
            [str(ws.binary_of(CARD)), str(path), "--budget-only"],
            capture_output=True,
            text=True,
        )
        lines = [
            line for line in (run.stdout + run.stderr).splitlines() if "error" in line
        ]
        if run.returncode == 0 or not lines:
            sys.exit(f"{variant}: not refused ({run.returncode})")
        got[variant] = lines[0]
        print(lines[0])
    save("refused", got)


# ---------------------------------------------------------------- reading


def stages(run: ws.Run) -> dict:
    """The ledger's rows summed into its stages: {stage: [calls, s]}."""
    out: dict = {}
    for label, calls, s, _ in ws.stage_rows(run):
        got = out.setdefault(ledger.stage_of(label), [0, 0.0])
        got[0] += calls
        got[1] += s
    return {k: [c, round(s, 4)] for k, (c, s) in out.items()}


def arrays(run: Path, variant: str) -> tuple[dict, np.ndarray | None]:
    """A run's gradients by QD state, and its coupling."""
    g = np.load(run / "gradient.npy")
    states = VARIANTS[variant][1].get("roots", [STATE])
    if len(states) == 1:
        g = g.reshape(1, *g.shape[-2:])
    nac = np.load(run / "nac.npy") if VARIANTS[variant][2] else None
    return dict(zip(states, g, strict=True)), nac


def compare(run: Path, variant: str, ref: Path, against: str) -> dict:
    """`run` less `ref`, hartree/bohr, and each as a part of ref's largest."""
    (g, d), (g0, d0) = arrays(run, variant), arrays(ref, against)
    out = {
        "gradient": {str(k): float(np.abs(g[k] - g0[k]).max()) for k in g if k in g0},
        "relative": max(
            float(np.abs(g[k] - g0[k]).max() / np.abs(g0[k]).max())
            for k in g
            if k in g0
        ),
    }
    if d is not None and d0 is not None:
        sign = 1.0 if float((d * d0).sum()) >= 0 else -1.0
        out["coupling"] = float(np.abs(sign * d - d0).max() / np.abs(d0).max())
    return out


def cmd_read(args) -> None:
    into, got = RUNS / args.system, {}
    for variant in VARIANTS:
        runs = {}
        for name in ("cold", "step"):
            if not (into / variant / name / "timing.json").exists():
                continue
            run = ws.Run(into / variant, name)
            runs[name] = {
                "card": run.meta["card"],
                "seconds": round(run.meta["seconds"], 2),
                "energies": ledger.qd_energies(run.dir),
                "counts": run.counts(),
                "stages": stages(run),
                "rows": [
                    [r[0], r[1], round(r[2], 4), round(r[3], 4)]
                    for r in ws.stage_rows(run)
                ],
            }
            if variant != "joint" and not VARIANTS[variant][3]:
                runs[name]["joint"] = compare(
                    run.dir, variant, into / "joint" / name, "joint"
                )
            if variant == "one-frozen":
                runs[name]["two-frozen"] = compare(
                    run.dir, variant, into / "two-frozen" / name, "two-frozen"
                )
        if "step" in runs and "cold" in runs:
            runs["step"]["cold"] = compare(
                into / variant / "step", variant, into / variant / "cold", variant
            )
        if runs:
            got[variant] = runs
    save(args.system, got)
    print("\n".join(acceptance(args.system, got)))


def save(key: str, got: dict) -> None:
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    record[key] = got
    # One variant a line, so a variant's change is one line of a diff.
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
    """#4969's bars for one step, a gradient's in hartree/bohr and the
    coupling's relative: an all-electron variant against `joint`'s same run,
    a frozen-core one's `step` against its own `cold`. The other lines are
    printed, not gated."""
    lines = []
    for variant, runs in got.items():
        for name, run in runs.items():
            for ref in ("joint", "two-frozen", "cold"):
                if (c := run.get(ref)) is None:
                    continue
                g, d = max(c["gradient"].values()), c.get("coupling")
                ok = g <= ledger.GRADIENT_BAR and (d or 0) <= ledger.COUPLING_BAR
                of = f"`{ref}`'s `{name}`" if ref != "cold" else "its own `cold`"
                gated = ref == "joint" or (ref == "cold" and VARIANTS[variant][3])
                lines.append(
                    f"- {ws.SYSTEMS[system]}, `{variant}`, `{name}` against {of}: "
                    f"max \\|Δg\\| {g:.2e} hartree/bohr, {c['relative']:.2e} of its "
                    "largest component"
                    + (f"; the coupling {d:.2e} relative" if d is not None else "")
                    + f": {('pass' if ok else 'FAIL') if gated else 'not gated'}"
                )
    return lines


# ---------------------------------------------------------------- the page


def table(head: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    return lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def stage(name: str):
    return lambda r: f"{r['stages'][name][1]:.2f}"


COUNTS = (
    ("The steps' runs, s", lambda r: f"{r['counts']['runs_s']:.2f}"),
    ("Wall time, s", lambda r: f"{r['seconds']:.1f}"),
    (
        "Z-vector columns: products of each (the probe's)",
        lambda r: (
            f"{len(r['counts']['products'])}: "
            + ", ".join(map(str, r["counts"]["products"]))
            + f" ({r['counts']['probe']})"
        ),
    ),
    ("Z-vector sigmas", lambda r: r["counts"]["z_sigmas"]),
    ("The Z-vectors, s", stage("The Z-vectors")),
    ("The walks backwards, s", stage("The class walks backwards")),
    ("Their count", lambda r: r["stages"]["The class walks backwards"][0]),
    ("The derivative pass, s", stage("The derivative pass")),
    (
        "The right-hand sides, s",
        stage("The right-hand sides (orbital sources, z^c and Φ)"),
    ),
    ("The CASSCF, s", stage("The CASSCF")),
    ("CASSCF macro iterations", lambda r: r["counts"]["macro"]),
    ("J/K passes, the whole run", lambda r: r["counts"]["jk_total"]),
    ("Syncs, the whole run", lambda r: r["counts"]["syncs"]),
    (
        "The plan's peak, of the cap",
        lambda r: f"{r['counts']['planned']} of {r['counts']['cap']}",
    ),
    (
        "Λ's core rows granted, of those asked",
        lambda r: next(
            f"{got} of {most}, {size}"
            for rank, got, most, size in r["counts"]["claims"]
            if rank == "LambdaCore"
        ),
    ),
    (
        "Device peak, sampled, less what was in use, MiB",
        lambda r: r["counts"]["vram_peak_mib"] - r["counts"]["vram_before_mib"],
    ),
    ("Load average at the start", lambda r: f"{r['counts']['load_start']:.1f}"),
)

# The GH200's 51.0 s L-RSB step, a stage's share of it (%), by
# ../step_redundancy/README.md, "The measured state". Every other stage is
# held at the joint step's cost.
TARGET_S = 51.0
TARGET = {
    "The class walks backwards": 20.0,
    "The CASSCF": 17.0,
    "The Z-vectors": 16.6,
    "The derivative pass": 9.4,
    "The right-hand sides (orbital sources, z^c and Φ)": 8.3,
}


def saved(joint: dict, run: dict) -> float:
    """The share of the GH200's step a variant takes off, %, computed: each
    stage of TARGET scaled by the two runs' ratio of that stage's seconds.
    The CASSCF is the same work in every variant, so it is held."""
    return sum(
        share * (1 - run["stages"][s][1] / joint["stages"][s][1])
        for s, share in TARGET.items()
        if s != "The CASSCF"
    )


# ../aims/measurements.md, a run's evaluations and those of them that ask for
# a spawn's direction (None: not printed there): "The modes at the TBFs' own
# centres, and the cap" (pyrazine, 120 fs, cap 20) and "Elements from the
# TBFs' own centres" (the cone, offset 0). What a TBF's evaluation asks for is
# aims/src/run.rs's `couplings`: the vector in `Vector` and in `Crude`, none in
# `Overlap`, whose directions alone ask for one.
SAMPLES = (
    ("Pyrazine, `Crude`, span", 16644, None, ("one-nac",)),
    ("Pyrazine, `Vector`", 16896, None, ("one-nac",)),
    ("Pyrazine, `Overlap`", 16755, None, ("one", "one-frozen")),
    ("The cone, `Vector`", 7517.5, None, ("one-nac",)),
    ("The cone, `Overlap`", 7496.2, 1320.8, ("one", "one-frozen")),
)


def aims_rows(record: dict) -> list[list]:
    """A sample's hours at each mode's step. A direction of the all-electron
    `Overlap` is priced as (iii), over what it asks for: the coupling alone. A
    frozen core has none, so its direction is ∇ΔE, two gradients: (ii)."""
    deca, lrsb = record["decapentaene"], record.get("lrsb-cas10", {})

    def card(v: str) -> float:
        return deca[v]["step"]["counts"]["runs_s"]

    def target(v: str) -> float:
        part = saved(lrsb["joint"]["cold"], lrsb[v]["cold"])
        return TARGET_S * (1 - part / 100)

    direction = {"one": "one-nac", "one-frozen": "two-frozen"}
    rows = []
    for what, n, asked, variants in SAMPLES:
        for v in ("joint", *variants):
            k = (asked or 0) if v in direction else 0
            hours = [
                f"{((n - k) * f(v) + k * f(direction.get(v, v))) / 3600:.0f}"
                if of
                else ""
                for f, of in ((card, deca), (target, lrsb))
            ]
            name = VARIANTS[v][0]
            if k:
                name += f"; {k:.0f} of {VARIANTS[direction[v]][0]}"
            rows.append([what, f"{n:.0f}", name, *hours])
    return rows


def cmd_page(_args) -> None:
    record = json.loads(RECORD.read_text())
    systems = [s for s in SYSTEMS if s in record]
    lines = ["# The tables", "", "Written by `modes.py page` from `modes.json`;"]
    lines += ["[`README.md`](README.md) reads them. Every run is one card's: the"]
    lines += ["RTX 3080 (10 GB, CUDA).", "", "## Acceptance", ""]
    for system in systems:
        lines += acceptance(system, record[system])
    for system in systems:
        got = record[system]
        for name in ("step", "cold"):
            cols = [(v, r[name]) for v, r in got.items() if name in r]
            if not cols:
                continue
            lines += ["", f"## {ws.SYSTEMS[system]}, `{name}`", ""]
            head = ["Count", *(VARIANTS[v][0] for v, _ in cols)]
            lines += table(head, [[k, *(f(r) for _, r in cols)] for k, f in COUNTS])
            rows = []
            for label in (r[0] for r in cols[0][1]["rows"]):
                per = [next(x for x in r["rows"] if x[0] == label) for _, r in cols]
                if any(p[1] for p in per):
                    cells = (f"{p[1]}, {p[2]:.3f}" if p[1] else "" for p in per)
                    rows.append([label, *cells])
            lines += ["", *table(["Row: calls, s", *head[1:]], rows)]
    lines += ["", "## The saving of the GH200's step, computed", ""]
    rows = []
    for v in VARIANTS:
        row = [VARIANTS[v][0]]
        for system in systems:
            for name in ("step", "cold"):
                if name in record[system].get(v, {}):
                    joint, run = (record[system][x][name] for x in ("joint", v))
                    whole = 100 * (
                        1 - run["counts"]["runs_s"] / joint["counts"]["runs_s"]
                    )
                    row += [f"{whole:.1f} %", f"{saved(joint, run):.1f} %"]
        rows.append(row)
    head = ["Variant"]
    for system in systems:
        for name in ("step", "cold"):
            if name in record[system]["joint"]:
                head += [f"{system} `{name}`, measured", "the GH200's, computed"]
    lines += table(head, rows)
    lines += ["", "## A spawning sample's cost, computed", ""]
    head = ["Run", "Evaluations", "Each a step of", "Decapentaene, the 3080, h"]
    lines += table([*head, "L-RSB, a GH200, h"], aims_rows(record))
    if "refused" in record:
        lines += ["", "## The two refused plans", ""]
        for v, text in record["refused"].items():
            words = text[text.index("[nac] beside") :]
            lines += [f"{REFUSED[v][0]}:", "", "```", words, "```", ""]
    PAGE.write_text("\n".join(lines).rstrip("\n") + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "refused", "read", "page"):
        q = sub.add_parser(name)
        if name != "page":
            q.add_argument("--system", choices=SYSTEMS, required=True)
            q.add_argument("--lrsb")
        if name == "run":
            q.add_argument("--variants", default=",".join(VARIANTS))
            q.add_argument("--only", default="converged,earlier,previous,step,cold")
    args = p.parse_args()
    globals()[f"cmd_{args.command}"](args)


if __name__ == "__main__":
    main()
