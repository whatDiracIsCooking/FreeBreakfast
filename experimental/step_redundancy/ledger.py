"""The ledger of one carried dynamics step (milestone 90, #4809; the
measured step with every port on, milestone 95, #4986).

A step needs every QD state's gradient and the coupling between them. Since
#4845 that is one run of the plan (`[gradient] roots = [0, 1]`, `[nac]
states = [0, 1]`). The carried step is the third point of a path: its
CASSCF starts from orbitals extrapolated over the two before it (#4967), and
its response from the last point's (#4983). So `run` makes the path's two
first points, then the step and the two runs it is read against:

- `earlier`: the whole step at x₋₁ = 2 x₀ − x₁, from the converged run,
  its response cold and written (`[nevpt2_response] write = true`).
- `previous`: the step at x₀, the converged run's geometry, carried from
  `earlier` (`start = "input"`) and written.
- `step`: the carried step's config at x₁, from `previous` and `earlier`:
  its CASSCF and its Z-vectors each started extrapolated over the two
  (#4967, #6076).
- `coupled`: the step with `[casscf] response_solve = "coupled"` (#4985),
  which refuses a carried response, so cold.
- `cold`: #4981's settings at x₁ in one run: the CASSCF from the converged
  run, `response_tolerance` 1e-10, the gate on, the block solve, cold. The
  reference the step's gradients and coupling are held to.

`table` reads their `timing.json` and logs into `redundancy.md`: one row a
stage, its calls and seconds a run, beside #4981's two-run step
(`baseline_4981.json`), and what each port took off. `walks` writes
`walks.md`, the class walks backwards inside, and `rhs` writes `rhs.md`,
the right-hand sides inside.

    ledger.py run [--binary B] [--lrsb DIR]   # under the card's lock
    ledger.py table                           # writes redundancy.md
    ledger.py walks                           # writes walks.md
    ledger.py write                           # writes write.md
    ledger.py rhs                             # writes rhs.md
    ledger.py solves                          # writes solves.md
    ledger.py run --system S [--lrsb DIR]     # a workstation stand-in
    ledger.py table|walks|rhs|solves --system S
    ledger.py plans --lrsb DIR                # full L-RSB's plan, no run

Decapentaene's step is `step.toml`, carried from `converged.toml`'s run.
L-RSB's (`--lrsb DIR`, the inputs' `.temp/nevpt2/rsb/sim/`) is
`../step_tolerances/carried_step.toml`, carried from `261213/02_energy/out`
at `261213/LRSB_S1_trans.xyz` to `md_step/lrsb_md.xyz`. A run already in
`runs/` is not run again. `--system` names one of `workstation.py`'s
stand-ins, whose runs take the card's lock themselves. Standard library only.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import struct
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = HERE / "runs"
CARRIED = ROOT / "experimental" / "step_tolerances" / "carried_step.toml"
BASELINE = HERE / "baseline_4981.json"

# Acceptance (#4809, #4986): each run's rows sum to its steps' run within
# 1 s (up to 0.4 s of nevpt2_response no scope covers,
# docs/measured/nevpt2_gradient.md, "What a run measured", doubled); the
# step's and `coupled`'s gradients and coupling are `cold`'s within #4969's
# bars: max |Δg| 1e-6 hartree/bohr, the coupling's largest |Δ| 1e-6 of its
# largest component. walks.md's QD energies are redundancy.md's, the same
# runs', within 1e-10 hartree.
SUM_BAR_S = 1.0
ENERGY_BAR = 1e-10
GRADIENT_BAR = 1e-6
COUPLING_BAR = 1e-6
TARGET_S = 120.0  # the carried L-RSB step's target, on an H100

NS = 1e-9

# The runs `table` reads, in its columns' order (README.md, "The path").
RUN_NAMES = ("cold", "step", "coupled")


# The workstation's stand-ins (#7110), `--system`'s names; workstation.py's.
STAND_INS = ("decapentaene", "lrsb-cas10", "lrsb-cas8", "psb3")

# ---------------------------------------------------------------- the runs


def read_xyz(path: Path) -> tuple[list[str], list[list[float]]]:
    lines = path.read_text().splitlines()
    atoms = [line.split() for line in lines[2 : 2 + int(lines[0])]]
    return [a[0] for a in atoms], [[float(v) for v in a[1:4]] for a in atoms]


def write_earlier(x0: Path, x1: Path, into: Path) -> Path:
    """x₋₁ = 2 x₀ − x₁, the point before x₀ on a constant velocity."""
    names, a = read_xyz(x0)
    names1, b = read_xyz(x1)
    if names != names1:
        sys.exit(f"{x0} and {x1} hold other atoms")
    out = [str(len(names)), f"2 x0 - x1: x0 {x0.name}, x1 {x1.name} (ledger.py)"]
    for n, p, q in zip(names, a, b, strict=True):
        out.append(
            f"{n} " + " ".join(f"{2 * u - v:.10f}" for u, v in zip(p, q, strict=True))
        )
    path = into / "earlier.xyz"
    path.write_text("\n".join(out) + "\n")
    return path


def toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    raise TypeError(v)


def toml_text(config: dict, head: str) -> str:
    out = [head]
    out += [
        f"{k} = {toml_value(v)}" for k, v in config.items() if not isinstance(v, dict)
    ]
    for k, v in config.items():
        if isinstance(v, dict):
            out += ["", f"[{k}]", *(f"{a} = {toml_value(b)}" for a, b in v.items())]
    return "\n".join(out) + "\n"


def path_configs(carried: dict, converged: Path, x0: Path, x1: Path, into: Path):
    """The path's configs, in run order, from the carried step's config:
    (name, config) for earlier, previous, step, coupled and cold."""
    base = copy.deepcopy(carried)
    for key in ("input", "output", "log_level", "sync_stages"):
        base.pop(key, None)
    base["log_level"] = "debug"  # the Z-vectors' products are logged at debug
    base["sync_stages"] = True
    base.setdefault("resources", {})["host_compute_threads"] = 8
    casscf, response = base["casscf"], base.get("nevpt2_response", {})
    casscf.pop("earlier_input", None)
    response.pop("start", None)
    response.pop("write", None)
    earlier = write_earlier(x0, x1, into)

    def at(xyz: Path, source: Path, name: str, **tables) -> tuple[str, dict]:
        c = copy.deepcopy(base)
        c = {"input": str(source), "output": str(into / name), **c}
        c["molecule"]["xyz"] = str(xyz)
        for table, edit in tables.items():
            if edit is None:
                c.pop(table, None)
            else:
                c.setdefault(table, {}).update(edit)
        return name, c

    def drop(c: dict, table: str, *keys: str) -> dict:
        for k in keys:
            c.get(table, {}).pop(k, None)
        if table in c and not c[table]:
            del c[table]
        return c

    carried_in = {"earlier_input": str(into / "earlier")}
    configs = [
        at(earlier, converged, "earlier", nevpt2_response={"write": True}),
        at(
            x0,
            into / "earlier",
            "previous",
            nevpt2_response={"start": "input", "write": True},
        ),
        at(
            x1,
            into / "previous",
            "step",
            casscf=carried_in,
            nevpt2_response={"start": "input", "write": True},
        ),
        at(
            x1,
            into / "previous",
            "coupled",
            casscf={**carried_in, "response_solve": "coupled"},
        ),
        at(x1, converged, "cold", nevpt2_response=None),
    ]
    drop(configs[-1][1], "casscf", "response_tolerance", "response_solve")
    return configs


def run_path(binary: Path, configs, into: Path, carried: Path, only=None) -> None:
    for name, config in configs:
        if only and name not in only:
            continue
        if (into / name / "timing.json").exists():
            print(f"{into / name} is in runs/ already: not run again")
            continue
        path = into / f"{name}.toml"
        head = f"# {name}: written by ledger.py from {carried}"
        path.write_text(toml_text(config, head))
        run_one(binary, path, into / f"{name}.log")


def run_one(binary: Path, config: Path, log: Path) -> None:
    print(f"running {config} -> {log}", flush=True)
    with log.open("w") as out:
        code = subprocess.call(
            [str(binary), str(config)], stdout=out, stderr=subprocess.STDOUT
        )
    if code != 0:
        sys.exit(f"{config} failed ({code}); see {log}")


def cmd_run(args: argparse.Namespace) -> None:
    if args.system:
        workstation().cmd_run(args)
        return
    binary = Path(
        args.binary or ROOT / "target" / "release" / "free-breakfast"
    ).resolve()
    RUNS.mkdir(exist_ok=True)
    if not (RUNS / "converged").exists():
        run_one(binary, HERE / "converged.toml", RUNS / "converged.log")
    configs = path_configs(
        tomllib.loads((HERE / "step.toml").read_text()),
        RUNS / "converged",
        ROOT / "tests" / "data" / "decapentaene.xyz",
        HERE / "moved.xyz",
        RUNS,
    )
    only = args.only.split(",") if args.only else None
    run_path(binary, configs, RUNS, HERE / "step.toml", only)
    if not args.lrsb:
        print("L-RSB skipped: no --lrsb <dir>")
        return
    sim = Path(args.lrsb).resolve()
    into = RUNS / "lrsb"
    into.mkdir(exist_ok=True)
    configs = path_configs(
        tomllib.loads(CARRIED.read_text()),
        sim / "261213" / "02_energy" / "out",
        sim / "261213" / "LRSB_S1_trans.xyz",
        sim / "md_step" / "lrsb_md.xyz",
        into,
    )
    run_path(binary, configs, into, CARRIED, only)


# ---------------------------------------------------------------- reading


def load(run: Path) -> dict:
    return json.loads((run / "timing.json").read_text())


# The ledger's rows: (label, fb step, scope path under it, or None for the
# step's whole run). A row's seconds are its node's total less the rows
# nested under it, so the rows of a step sum to its top rows' totals. A
# label starting "rest:" is time inside a scope that no scope of its own
# covers.
SCF_STEPS = (
    "overlap",
    "core_hamiltonian",
    "guess",
    "orthogonalizer",
    "metric",
    "eri",
    "scf",
)
L = ("lagrangian",)
QF = L + ("qd forward",)
BW = L + ("E[W] backwards",)
HPQ = L + ("h_PQ lagrangian",)
ROWS = [
    ("The SCF and B's build (overlap to scf, seven steps)", "scf*", None),
    ("The CASSCF", "casscf", ()),
    ("H̃'s point: h, B over every pair, F, the Hessian", "nevpt2_response", ("point",)),
    ("rest: QD forward, H_eff", "nevpt2_response", QF),
    (
        "The forward builders: the shared arrays, the rest",
        "nevpt2_response",
        QF + ("builders forward",),
    ),
    (
        "Each root's `rdm3`",
        "nevpt2_response",
        QF + ("builders forward", "own rdms"),
    ),
    (
        "The pair's `trans_rdm3`",
        "nevpt2_response",
        QF + ("builders forward", "transition rdms"),
    ),
    ("E[W]'s walk forward", "nevpt2_response", QF + ("walk forward",)),
    ("The class walks backwards", "nevpt2_response", BW + ("qd walk backwards",)),
    (
        "The RDM adjoints: `trans_rdm3_adjoint`'s hand-off",
        "nevpt2_response",
        BW + ("hand-off",),
    ),
    ("The builders backwards", "nevpt2_response", BW + ("builders backwards",)),
    (
        "The RDM adjoints: `rdm3_adjoint`",
        "nevpt2_response",
        BW + ("builders backwards", "own rdms backwards"),
    ),
    # #5410's scopes (scopes_5410.patch): E[W] backwards' host work before
    # its walk, which a run without them holds in its rest row.
    (
        "E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows",
        "nevpt2_response",
        BW + ("zero outputs",),
    ),
    ("E[W] backwards' held forward arrays", "nevpt2_response", BW + ("held arrays",)),
    ("E[W] backwards' walk targets", "nevpt2_response", BW + ("walk's targets",)),
    ("rest: E[W] backwards", "nevpt2_response", BW),
    (
        "The state's orbital source, z^c and Φ, right-hand side",
        "nevpt2_response",
        L + ("orbital source",),
    ),
    ("", "nevpt2_response", L + ("z^c",)),
    ("", "nevpt2_response", L + ("z^c adjoint",)),
    ("", "nevpt2_response", L + ("right-hand side",)),
    ("The Lagrangian's Z-vector", "nevpt2_response", L + ("Z-vector",)),
    ("The Lagrangian's symmetry gate", "nevpt2_response", L + ("gate",)),
    (
        "h_PQ's orbital source, z^c and Φ, right-hand side",
        "nevpt2_response",
        HPQ + ("orbital source",),
    ),
    ("", "nevpt2_response", HPQ + ("z^c",)),
    ("", "nevpt2_response", HPQ + ("z^c adjoint",)),
    ("", "nevpt2_response", HPQ + ("right-hand side",)),
    ("h_PQ's Z-vector", "nevpt2_response", HPQ + ("Z-vector",)),
    ("h_PQ's symmetry gate", "nevpt2_response", HPQ + ("gate",)),
    ("rest: h_PQ lagrangian", "nevpt2_response", HPQ),
    (
        "D^PT2's second forward walk of the diagonal pairs' kets",
        "nevpt2_response",
        L + ("D^PT2",),
    ),
    (
        "The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's "
        "Z-vector (#4843)",
        "nevpt2_response",
        L + ("d^CAS and d^PT2",),
    ),
    ("rest: lagrangian", "nevpt2_response", L),
    ("rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ)", "nevpt2_response", ()),
    ("The derivative passes' prelude: J/K at the point", "df_gradient", ("integrals",)),
    ("The derivative pass, an adjoint each", "df_gradient", ("pass",)),
    ("rest: df_gradient", "df_gradient", ()),
    ("densities", "densities", None),
    ("The one-electron gradient, host", "one_electron_gradient", None),
    ("The host sum: `gradient`'s metric terms", "gradient", ("metric terms",)),
    ("rest: gradient", "gradient", ()),
    ("The host sum: `nac`'s one-electron terms", "nac", ("one-electron terms",)),
    ("rest: nac", "nac", ()),
]
# Rows whose label is "" join the row above them.
PROBE = "of it, the probe column (columns' share, no scope)"


def node(step: dict, path: tuple[str, ...]) -> dict | None:
    for name in path:
        kids = [c for c in step.get("scopes", []) if c["name"] == name]
        if not kids:
            return None
        step = kids[0]
    return step


def measure(timing: dict) -> list[tuple[int, float]]:
    """(calls, seconds) for each of ROWS in one run; seconds are self:
    the node's total (a step's run) less the rows' nodes nested in it."""
    return measure_by(timing, "total")


def step_blocked(step: dict) -> int:
    """A step's time blocked in a sync, in ns: its top scopes' (a sync
    outside every scope is not recorded, so a step with none has 0)."""
    return sum(c["blocked"] for c in step.get("scopes", []))


def measure_by(timing: dict, key: str) -> list[tuple[int, float]]:
    """measure's rows at `key`: "total" for the seconds, "blocked" for the
    seconds blocked in a sync (#6010), each its own, the nested rows' out."""
    whole = (lambda st: st["run"]) if key == "total" else step_blocked
    steps = {s["name"]: s for s in timing["steps"]}
    named = {s for _, s, _ in ROWS} - {"scf*"}
    unknown = set(steps) - named - set(SCF_STEPS)
    if unknown:
        sys.exit(f"steps with no row: {sorted(unknown)}")
    out = []
    for _, name, path in ROWS:
        if name == "scf*":
            out.append((1, sum(whole(steps[s]) for s in SCF_STEPS) * NS))
            continue
        st = steps.get(name)
        if st is None:
            out.append((0, 0.0))
            continue
        if path is None:
            out.append((1, whole(st) * NS))
            continue
        here = node(st, path) if path else st
        if here is None:
            out.append((0, 0.0))
            continue
        total = whole(st) if not path else here[key]
        nested = [
            p
            for _, n2, p in ROWS
            if n2 == name
            and p is not None
            and len(p) > len(path)
            and p[: len(path)] == path
        ]
        # Only the outermost nested rows are subtracted.
        nested = [
            p
            for p in nested
            if not any(len(q) < len(p) and p[: len(q)] == q for q in nested)
        ]
        sub = sum(node(st, p)[key] for p in nested if node(st, p) is not None)
        calls = 1 if not path else here["count"]
        out.append((calls, (total - sub) * NS))
    return out


ZROWS = ("The Lagrangian's Z-vector", "h_PQ's Z-vector")
# Since #4843 the combination's scope is its right-hand side, its solve
# h_PQ's: #4981's row was its own Z-vector.
COMBINATION = (
    "The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's "
    "Z-vector (#4843)"
)
RENAMED = {COMBINATION: "The d^CAS + d^PT2 combination's Z-vector"}
PROBE_LINE = re.compile(
    r"H̃'s probe column: ρ \S+ over the bar \S+ after (\d+) products"
)
BLOCK_LINE = re.compile(
    r"CP-CASSCF's columns (\d+)\.\.\d+, pass (\d+): .* after (\d+) products"
)
COUPLED_LINE = re.compile(r"the coupled solve: column (\d+): (\d+) products")


def zvector_calls(log: Path) -> tuple[int, list[int]]:
    """A run's probe products (0 when no probe column ran: a carried ρ, or
    H̃ probed already) and each Z-vector call's own products, in order, from
    the debug log. A block solve's call is its run of `CP-CASSCF's columns`
    lines from columns 0 at pass 0, its products the last line's; a coupled
    solve's, its `the coupled solve: column` lines from column 0."""
    probe, calls = 0, []
    for line in log.read_text().splitlines():
        if m := PROBE_LINE.search(line):
            if probe:
                sys.exit(f"{log}: a second probe column: H̃ probed twice")
            probe = int(m.group(1))
        elif m := BLOCK_LINE.search(line):
            first, sweep, products = (int(g) for g in m.groups())
            if first == 0 and sweep == 0:
                calls.append(0)
            calls[-1] = max(calls[-1], products)
        elif m := COUPLED_LINE.search(line):
            column, products = (int(g) for g in m.groups())
            if column == 0:
                calls.append(0)
            calls[-1] = max(calls[-1], products)
    return probe, calls


def qd_energies(run: Path) -> list[float]:
    return json.loads((run / "gradient.json").read_text())["eigenvalues"]


def read_npy(path: Path) -> list[float]:
    """A float64 little-endian .npy's values, flat, in its file order."""
    raw = path.read_bytes()
    size = struct.unpack("<H", raw[8:10])[0]
    header = raw[10 : 10 + size].decode()
    if "'<f8'" not in header:
        sys.exit(f"{path}: not float64: {header}")
    body = raw[10 + size :]
    return list(struct.unpack(f"<{len(body) // 8}d", body))


# What took each stage off, and #4860's projection of it
# (experimental/zvector_solves/README.md, "The projected step"): the
# milestone 90 ledger's L-RSB seconds (#4809, two runs, 345.58 s), and the
# step after milestone 91's levers (194.56 s, every number projected).
# Each stage holds the ledger's rows whose label starts with a prefix.
STAGES = [
    ("The SCF and B's build", ("The SCF",), 4.98, 2.42, "#4845, one run"),
    ("The CASSCF", ("The CASSCF",), 35.32, 13.12, "#4845; #4967's extrapolated start"),
    ("H̃'s point", ("H̃'s point",), 6.52, 3.26, "#4845"),
    (
        "The forward builders and the RDMs",
        ("rest: QD forward", "The forward builders", "Each root's", "The pair's"),
        3.24,
        1.62,
        "#4845",
    ),
    ("E[W]'s walk forward", ("E[W]'s walk",), 16.86, 8.22, "#4845"),
    (
        "The class walks backwards",
        ("The class walks",),
        81.25,
        71.87,
        "#4845's one run, three seeds in two walks; #5068",
    ),
    (
        "The builders and RDM adjoints backwards, the rest of E[W] backwards",
        (
            "The RDM adjoints",
            "The builders backwards",
            "E[W] backwards'",
            "rest: E[W] backwards",
        ),
        7.54,
        7.54,
        "",
    ),
    (
        "The right-hand sides (orbital sources, z^c and Φ)",
        ("The state's orbital source", "h_PQ's orbital source"),
        27.62,
        27.62,
        "",
    ),
    (
        "The Z-vectors",
        (*ZROWS, COMBINATION),
        98.00,
        34.76,
        "#4842 one probe, #4843 the fold, #4969's 1e-6, #4966 and #4983's "
        "carried ρ and λ",
    ),
    (
        "The symmetry gates",
        ("The Lagrangian's symmetry gate", "h_PQ's symmetry gate"),
        10.73,
        0.0,
        "#4855's `symmetry_gate = false` with #4969's 1e-6",
    ),
    ("D^PT2's second walk of the diagonal kets", ("D^PT2",), 0.78, 0.78, ""),
    (
        "The derivative passes' prelude",
        ("The derivative passes'",),
        1.02,
        0.51,
        "#4845",
    ),
    (
        "The derivative pass",
        ("The derivative pass,",),
        39.27,
        13.42,
        "#4846 and #4984, one k-adjoint pass",
    ),
    (
        "The one-electron gradient, host",
        ("The one-electron gradient",),
        5.69,
        3.85,
        "#4845's one sweep",
    ),
    ("The host sums", ("The host sum",), 6.75, 5.55, "#4892"),
    (
        "The rest rows",
        (
            "rest: h_PQ",
            "rest: lagrangian",
            "rest: nevpt2",
            "rest: df",
            "densities",
            "rest: gradient",
            "rest: nac",
        ),
        0.03,
        0.03,
        "",
    ),
]


def stage_of(label: str) -> str:
    hits = [s[0] for s in STAGES if label.startswith(s[1])]
    if len(hits) != 1:
        sys.exit(f"row {label!r} is in {len(hits)} stages")
    return hits[0]


def baseline(system: str) -> dict:
    """#4981's two runs: {label: run 0 s + run 1 s}, its probe rows apart,
    a renamed row under today's label."""
    rows = json.loads(BASELINE.read_text())["ledger"][system]
    out, last = {}, None
    for label, s0, s1 in rows:
        if label.startswith("of it"):
            out[(last, "probe")] = s0 + s1
            continue
        out[label] = s0 + s1
        last = label
    for now, was in RENAMED.items():
        out[now] = out.pop(was)
        if (was, "probe") in out:
            out[(now, "probe")] = out.pop((was, "probe"))
    return out


def merged(cols: list[list[tuple[int, float]]]) -> list[list]:
    """`measure`'s columns as rows [label, [(calls, s) per run]], each ""
    row of ROWS added to the row above it."""
    rows: list[list] = []
    for (label, _, _), *per in zip(ROWS, *cols, strict=True):
        if label == "":
            for k, (c, sec) in enumerate(per):
                rows[-1][1][k] = (rows[-1][1][k][0] + c, rows[-1][1][k][1] + sec)
            continue
        rows.append([label, list(per)])
    return rows


def table(name: str, system: str, into: Path) -> tuple[list[str], dict]:
    runs = [into / n for n in RUN_NAMES]
    timings = [load(r) for r in runs]
    cols = [measure(t) for t in timings]
    calls = [zvector_calls(into / f"{n}.log") for n in RUN_NAMES]
    base = baseline(system)
    rows = merged(cols)
    # Each run's Z-vector calls in the rows' order: a row of n calls takes
    # the next n. The probe column ran inside the first call, so its
    # seconds are the first row's at its share of that row's products.
    probe_rows = []
    for k, (probe, own) in enumerate(calls):
        counts = [per[k][0] for label, per in rows if label in ZROWS]
        if sum(counts) != len(own):
            sys.exit(
                f"{RUN_NAMES[k]}: {sum(counts)} Z-vector scopes but {len(own)} "
                "solves in the log"
            )
        first, products = 0, []
        for c in counts:
            products.append(sum(own[first : first + c]))
            first += c
        probe_rows.append((probe, products))
    lines = [f"### {name}", ""]
    head = "| Stage | #4981 s (run 0 + run 1) |"
    rule = "|---|---|"
    for n in RUN_NAMES:
        head += f" `{n}` calls | `{n}` s |"
        rule += "---|---|"
    lines += [head, rule]

    def cells(per) -> str:
        return "".join(f" {c} | {sec:.3f} |" if c else " | |" for c, sec in per)

    zi = 0
    for label, per in rows:
        was = base.get(label)
        lines.append(
            f"| {label} | {'' if was is None else f'{was:.3f}'} |" + cells(per)
        )
        if label in ZROWS:
            split = []
            for k, (probe, products) in enumerate(probe_rows):
                c, sec = per[k]
                own = products[zi]
                if probe and zi == next(i for i, p in enumerate(products) if p):
                    split.append((probe, sec * probe / (probe + own)))
                else:
                    split.append((0, 0.0))
            zi += 1
            was = base.get((label, "probe"))
            lines.append(
                f"|   {PROBE} | {'' if was is None else f'{was:.3f}'} |" + cells(split)
            )
    run_s = [sum(s["run"] for s in t["steps"]) * NS for t in timings]
    write_s = [sum(s["write"] for s in t["steps"]) * NS for t in timings]
    execute = [t["execute"] * NS for t in timings]
    rest_s = [
        sum(per[k][1] for label, per in rows if label.startswith("rest:"))
        for k in range(len(runs))
    ]
    rows_s = [sum(per[k][1] for _, per in rows) for k in range(len(runs))]
    base_total = sum(v for k, v in base.items() if isinstance(k, str))
    lines.append(
        f"| **The steps' runs, summed** | **{base_total:.3f}** |"
        + "".join(f" | **{s:.3f}** |" for s in run_s)
    )
    lines.append(
        "| The steps' writes (`write`, outside their runs) | |"
        + "".join(f" | {s:.3f} |" for s in write_s)
    )
    lines.append(
        "| **`execute`, the run's wall time** | |"
        + "".join(f" | **{s:.3f}** |" for s in execute)
    )
    lines.append("")
    # The stages, and what each port took off.
    step = RUN_NAMES.index("step")
    got = {s[0]: [0.0, 0.0] for s in STAGES}  # #4981, the step
    for label, per in rows:
        st = stage_of(label)
        got[st][0] += base.get(label, 0.0)
        got[st][1] += per[step][1]
    projected = system == "lrsb"
    lines.append(
        "What each port took off, stage by stage: #4981's two runs against "
        "the step"
        + (
            ", and beside them #4860's projection (`experimental/zvector_solves/"
            'README.md`, "The projected step"): its saving from milestone 90\'s '
            "ledger (#4809's run, 345.58 s) to the step after milestone 91's "
            "levers. **(p)** is projected."
            if projected
            else ". No projection was made for decapentaene."
        )
    )
    lines.append("")
    if projected:
        lines += [
            "| Stage | #4981 s | The step s | Saving s | #4809 s | Projected s (p) "
            "| Projected saving s (p) | The step against the projection s | Ports |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    else:
        lines += [
            "| Stage | #4981 s | The step s | Saving s | Ports |",
            "|---|---|---|---|---|",
        ]
    sums = [0.0] * 4
    for st, _, ledger_s, proj_s, ports in STAGES:
        was, now = got[st]
        sums = [a + b for a, b in zip(sums, (was, now, ledger_s, proj_s), strict=True)]
        row = f"| {st} | {was:.3f} | {now:.3f} | {was - now:+.3f} |"
        if projected:
            row += (
                f" {ledger_s:.2f} | {proj_s:.2f} | {ledger_s - proj_s:+.2f} "
                f"| {now - proj_s:+.3f} |"
            )
        lines.append(row + f" {ports} |")
    tot = (
        f"| **The step** | **{sums[0]:.3f}** | **{sums[1]:.3f}** "
        f"| **{sums[0] - sums[1]:+.3f}** |"
    )
    if projected:
        tot += (
            f" **{sums[2]:.2f}** | **{sums[3]:.2f}** | **{sums[2] - sums[3]:+.2f}** "
            f"| **{sums[1] - sums[3]:+.3f}** |"
        )
    lines += [tot + " |", ""]
    lines.append(
        f"The step: {run_s[step]:.3f} s of its steps' runs, {execute[step]:.3f} s "
        f"of wall time (`execute`, which holds its writes, {write_s[step]:.3f} s), "
        f"against the target's {TARGET_S:.0f} s: "
        f"{execute[step] - TARGET_S:+.3f} s."
    )
    lines.append("")
    lines += left(got, write_s[step], run_s, execute)
    pass_lines, pass_checks = pass_table(timings)
    lines += pass_lines
    checks = {
        "gaps": [abs(run_s[k] - (rows_s[k] - rest_s[k])) for k in range(len(runs))],
        "energies": [qd_energies(r) for r in runs],
        "gradients": [read_npy(r / "gradient.npy") for r in runs],
        "couplings": [read_npy(r / "nac.npy") for r in runs],
        "probes": probe_rows,
        "stages": got,
        "execute": execute,
        **pass_checks,
    }
    return lines, checks


# Group (5) opened (#4981): one derivative pass, `df_gradient › pass`, split
# into its Γ build, its fit and its three-centre derivative kernels. The
# kernels are pass two's `launches` (their `cells` inside); the fit is the
# `fit` scope and the `transform` before it, which makes the store's partner
# T^w = Cᵀ B C that only the fit reads (`EriManager::transform`'s trace
# scope, added by #4981); the Γ build is every other scope: the adjoint's
# RDMs, its J/K, the Fock, the store's assembly, the Coulomb vectors,
# and pass two's `rows` (the store's rows up) and `gamma` (Γ's gemms).
PASS = ("pass",)
PASS_TWO = "pass two"
PASS_KERNELS = "launches"
FIT_LABELS = {
    "transform": "the partner T^w = Cᵀ B C's transform",
    "fit": "the fit's own scope (`upload`, `trsm`, `product`, `download`)",
}
GAMMA_LABELS = {
    "rdms": "the adjoint's RDMs",
    "broadcast": "its J/K: broadcast",
    "contract": "its J/K: contract",
    "reduce": "its J/K: reduce",
    "fock": "the Fock, F + F_L",
    "store assembly": "the store's assembly",
    "coulomb vectors": "the Coulomb vectors",
    "rows": "pass two's rows of the store up",
    "gamma": "pass two's Γ gemms",
}


def pass_split(timing: dict) -> dict | None:
    """One run's `df_gradient › pass` split, in seconds: its count and
    total, the Γ build's pieces and the fit's, each (name, calls, s), the
    fit's upload and trsm halved (the partner's half), the kernels, and the
    rest no scope covers."""
    step = {s["name"]: s for s in timing["steps"]}.get("df_gradient")
    here = node(step, PASS) if step else None
    if here is None:
        return None
    kids = {c["name"]: c for c in here.get("scopes", [])}
    two = kids.get(PASS_TWO, {"scopes": []})
    two_kids = {c["name"]: c for c in two.get("scopes", [])}
    pieces = [(n, c) for n, c in kids.items() if n != PASS_TWO]
    pieces += [(n, c) for n, c in two_kids.items() if n != PASS_KERNELS]
    unknown = [n for n, _ in pieces if n not in GAMMA_LABELS and n not in FIT_LABELS]
    if unknown:
        sys.exit(f"df_gradient › pass: scopes with no row: {unknown}")
    fit = [(n, c["count"], c["total"] * NS) for n, c in pieces if n in FIT_LABELS]
    gamma = [(n, c["count"], c["total"] * NS) for n, c in pieces if n in GAMMA_LABELS]
    fit_kids = {
        c["name"]: c["total"] * NS for c in kids.get("fit", {}).get("scopes", [])
    }
    kernels = two_kids.get(PASS_KERNELS)
    out = {
        "count": here["count"],
        "total": here["total"] * NS,
        "gamma": gamma,
        "fit": fit,
        "partner": (fit_kids.get("upload", 0.0) + fit_kids.get("trsm", 0.0)) / 2,
        "kernels": (kernels["count"], kernels["total"] * NS) if kernels else (0, 0.0),
        "average": sum(
            c["total"] * NS
            for c in kids.get("fock", {}).get("scopes", [])
            if c["name"] == "average fock"
        ),
    }
    named = sum(s for _, _, s in gamma + fit) + out["kernels"][1]
    out["rest"] = out["total"] - named
    # Each row's seconds blocked in a sync (#6010), in pass_table's order
    # below its two totals: the Γ build's pieces, the fit's, the kernels and
    # the rest.
    blocked = {n: c["blocked"] * NS for n, c in pieces}
    kernels_w = kernels["blocked"] * NS if kernels else 0.0
    out["waits"] = [
        *(blocked[n] for n, _, _ in gamma),
        *(blocked[n] for n, _, _ in fit),
        kernels_w,
        here["blocked"] * NS - sum(blocked.values()) - kernels_w,
    ]
    return out


# The open issues that touch a stage the step still spends, by stage (none
# where no open issue does). Read off the tracker at #4986.
OPEN = {
    "The class walks backwards": "#4661 (its fetches and drains on a side "
    "stream, at most walks.md's bound); the seven classes' own reverse, the "
    "rest, no open issue",
    "The Z-vectors": "#4878 (milestone 92's uniform QD Lagrangian at equal "
    "weights, no ζ) reshapes the QD solves; no issue times them",
    "The derivative pass": "#4663 (`transform_derivative` over the caller's B, "
    "its own fit dropped) reaches the fit's rows",
}


def left(got: dict, write: float, run_s: list[float], execute: list[float]) -> list:
    """The closing section: what the step still spends, by stage, largest
    first, the open issue that touches each, and the step against `cold`
    and `coupled`."""
    k = {n: RUN_NAMES.index(n) for n in RUN_NAMES}
    out = [
        "What is left, by stage, largest first (the step's seconds), and the "
        "open issue, if any, that touches each:",
        "",
        "| Stage | The step s | Share of its runs | Open issue |",
        "|---|---|---|---|",
    ]
    total = run_s[k["step"]]
    for st, (_, now) in sorted(got.items(), key=lambda kv: -kv[1][1]):
        out.append(
            f"| {st} | {now:.3f} | {100 * now / total:.1f} % | {OPEN.get(st, 'none')} |"
        )
    out.append(
        f"| The step's writes (`[nevpt2_response] write = true`, the next "
        f"step's start; outside the runs, inside `execute`) | {write:.3f} | | "
        "none |"
    )
    out += [
        "",
        f"The step's runs are {run_s[k['step']]:.3f} s against `cold`'s "
        f"{run_s[k['cold']]:.3f} s and `coupled`'s {run_s[k['coupled']]:.3f} s "
        f"(`execute` {execute[k['step']]:.3f}, {execute[k['cold']]:.3f} and "
        f"{execute[k['coupled']]:.3f} s, the step's holding its writes): "
        + (
            "the block solve with the carried start is the faster, so it is "
            "the carried step's config."
            if run_s[k["step"]] <= run_s[k["coupled"]]
            else "the coupled solve, cold, is the faster."
        ),
        "",
    ]
    return out


def pass_table(timings: list[dict]) -> tuple[list[str], dict]:
    splits = [pass_split(t) for t in timings]
    if any(s is None for s in splits):
        sys.exit("a run has no df_gradient › pass scope")

    def row(label: str, per) -> str:
        return f"| {label} |" + "".join(
            f" {c} | {s:.3f} |" if c != "" or s else " | |" for c, s in per
        )

    head = "| Row |" + "".join(f" `{n}` calls | `{n}` s |" for n in RUN_NAMES)
    lines = [
        "The derivative pass, `df_gradient › pass`, one pass over every adjoint "
        "since #4984 (each state's and h_PQ's), split into its Γ build, its fit "
        "and its three-centre derivative kernels (pass two's `launches`). Each "
        "row is its scopes' totals. The fit holds the `transform` that makes "
        'its partner T^w = Cᵀ B C. The "rest" row is the pass\'s time no scope '
        "covers: κ and the densities' gemms.",
        "",
        head,
        "|---|" + "---|---|" * len(RUN_NAMES),
    ]
    for label, key, labels in (
        ("The Γ build", "gamma", GAMMA_LABELS),
        ("The fit", "fit", FIT_LABELS),
    ):
        lines.append(row(label, [("", sum(s for _, _, s in sp[key])) for sp in splits]))
        names = [n for n, _, _ in splits[0][key]]
        for n in names:
            per = []
            for sp in splits:
                got = {m: (c, s) for m, c, s in sp[key]}
                per.append(got.get(n, (0, 0.0)))
            lines.append(row(f"  of it, {labels[n]}", per))
    lines.append(
        row("The three-centre derivative kernels", [sp["kernels"] for sp in splits])
    )
    lines.append(
        row(
            "rest: pass, no scope (κ, the densities' gemms)",
            [(1, sp["rest"]) for sp in splits],
        )
    )
    lines.append(
        "| **The pass** |"
        + "".join(f" {sp['count']} | **{sp['total']:.3f}** |" for sp in splits)
    )
    lines.append("")
    return lines, {
        "pass_rest": [sp["rest"] for sp in splits],
        "pass": [sp["total"] for sp in splits],
    }


def largest_delta(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def acceptance(checks: dict, names: tuple[str, ...] = RUN_NAMES) -> list[str]:
    """The acceptance lines of `checks`' runs, `names` in its lists' order."""
    lines = []
    for k, n in enumerate(names):
        gap = checks["gaps"][k]
        verdict = "pass" if gap <= SUM_BAR_S else "FAIL"
        lines.append(
            f"- `{n}`: the named rows sum to the steps' runs within {gap:.3f} s "
            f"(the rest rows), against {SUM_BAR_S} s: {verdict}"
        )
    for k, n in enumerate(names):
        gap = abs(checks["pass_rest"][k])
        verdict = "pass" if gap <= SUM_BAR_S else "FAIL"
        lines.append(
            f"- `{n}`: the derivative pass's three rows sum to its "
            f"{checks['pass'][k]:.3f} s within {gap:.3f} s (its rest row), "
            f"against {SUM_BAR_S} s: {verdict}"
        )
    cold = names.index("cold")
    e0, g0, d0 = (checks[key][cold] for key in ("energies", "gradients", "couplings"))
    scale = max(abs(v) for v in d0)
    for k, n in enumerate(names):
        if k == cold:
            continue
        de = largest_delta(checks["energies"][k], e0)
        # Not gated: the PT2 energy is first order in the orbitals, and the
        # two runs' CASSCFs stop at two points within conv_tol_grad of each
        # other from two starts. ENERGY_BAR is walks.md's, the same run's.
        lines.append(
            f"- `{n}`'s QD energies {checks['energies'][k]} against `cold`'s "
            f"{e0}: max |ΔE| {de:.2e} hartree, not gated (the CASSCFs stop "
            "at two points within conv_tol_grad)"
        )
        dg = largest_delta(checks["gradients"][k], g0)
        verdict = "pass" if dg <= GRADIENT_BAR else "FAIL"
        lines.append(
            f"- `{n}`'s gradients, both states, against `cold`'s: max |Δg| "
            f"{dg:.2e} hartree/bohr against {GRADIENT_BAR:.0e}: {verdict}"
        )
        d = checks["couplings"][k]
        # Each run's CASSCF picks its own roots' signs: the coupling's
        # overall sign is the run's gauge.
        sign = 1.0 if sum(x * y for x, y in zip(d, d0, strict=True)) >= 0 else -1.0
        dd = largest_delta([sign * x for x in d], d0) / scale
        verdict = "pass" if dd <= COUPLING_BAR else "FAIL"
        lines.append(
            f"- `{n}`'s coupling against `cold`'s, its sign aligned "
            f"({'same' if sign > 0 else 'flipped'}): largest |Δ| {dd:.2e} of "
            f"`cold`'s largest component, {scale:.4e}, against "
            f"{COUPLING_BAR:.0e}: {verdict}"
        )
    return lines


# ---------------------------------------------------------------- the x86 column

# #6010: the path's four runs (`earlier`, `previous`, `step`, `cold`) at one
# commit + scopes_5410.patch (without its scopes L-RSB's rest row is 1.5 s,
# over the 1 s line, #5410) on an x86 host with one H100 PCIe 80GB, one
# run each, the box otherwise idle. `step`'s and `cold`'s timing.json, QD
# energies, gradients, coupling and Z-vector calls are baseline_6010.json,
# which `table --x86 DIR --commit C` writes from DIR's runs (DIR/{cold,step},
# DIR/lrsb/{cold,step}), with the host it ran on. The GH200's columns are
# read from the section `table` or `walks` writes (from runs/, or the
# committed page's section when runs/ holds none), so the column needs no
# GH200 run on the box.
X86 = HERE / "baseline_6010.json"
X86_RUNS = ("cold", "step")
# The x86 column before #6010 (#5410): `cold` alone at 5097e8f39, L-RSB's
# with scopes_5410.patch, and the step projected from it, the GH200's step
# row by row at `cold`'s x86 / GH200 ratios. baseline_5410.json is kept as
# its record; its projection, (runs s, `execute` s) (p), is what the
# measured step is read against.
X86_PROJECTED = {"decapentaene": (8.779, 9.261), "lrsb": (203.914, 216.349)}
X86_COMMIT = "5097e8f39"
# The GH200's columns: #7006's runs (`runs/`), at one commit on main with
# `scopes_5410.patch`, every config under the 80 GB card's cap.
GH200_RUNS = "#7006, at 53394ceed + scopes_5410.patch, `device_cap_mib = 77466`"
X86_PATCH = HERE / "scopes_5410.patch"
# #4986 kept no `gradient.npy`, so #5936 ran the GH200's `cold` again at
# 5097e8f39 + scopes_5410.patch (one GH200 480GB, under the card's lock):
# its QD energies, gradients and coupling are baseline_5936.json, which
# `table --gh200 DIR` writes from DIR's `cold` runs. The x86 `cold` is read
# against them, not gated: #6010's binary is another commit.
GH200 = HERE / "baseline_5936.json"
# A ratio is printed only for a row the GH200 spends this much on: a ratio
# of two near-zero timings is noise.
X86_RATIO_FLOOR_S = 0.05
# Neither port that changes the step's rows had merged at #6010's commit:
# #5977 (`[nevpt2_response] write_lambda`, the step's write of Λ) and #6009
# (the CI response's two host maps in memory order).
X86_UNMERGED = (
    "Neither #5977 (`[nevpt2_response] write_lambda`: the step still writes "
    "Λ's two files, in its writes row) nor #6009 (the CI response's two host "
    "maps in memory order, inside the Z-vector rows) had merged at this commit."
)

DEVICE, PINNED, HOST, MIXED = "device", "pinned copy", "host loop", "mixed"
# Each stage row's mark: device (its seconds are the device's, synced under
# `sync_stages`), pinned copy (a wait on a host-device copy), host loop, or
# mixed, which the pass's rows below it and walks.md open. A rest row is
# host time no scope covers.
STAGE_MARKS = {
    "The SCF and B's build": DEVICE,
    "The CASSCF": DEVICE,
    "H̃'s point": DEVICE,
    "rest: QD forward": HOST,
    "The forward builders": DEVICE,
    "Each root's": DEVICE,
    "The pair's": DEVICE,
    "E[W]'s walk": DEVICE,
    "The class walks": MIXED,
    "The RDM adjoints": DEVICE,
    "The builders backwards": DEVICE,
    "E[W] backwards'": HOST,
    "The state's orbital source": DEVICE,
    "h_PQ's orbital source": DEVICE,
    "The Lagrangian's Z-vector": DEVICE,
    "The Lagrangian's symmetry gate": DEVICE,
    "h_PQ's Z-vector": DEVICE,
    "h_PQ's symmetry gate": DEVICE,
    "D^PT2": DEVICE,
    "The d^CAS": DEVICE,
    "of it, the probe column": DEVICE,
    "The derivative passes'": DEVICE,
    "The derivative pass,": MIXED,
    "densities": DEVICE,
    "The one-electron gradient": HOST,
    "The host sum": HOST,
    "rest:": HOST,
}
# The pass's rows (pass_table's labels): the host Fock and the store's
# assembly are host loops (#5746), the store's rows up and the fit's own
# scope pinned copies (its upload and download, #5747: 4.8 s of its 6.5 s).
PASS_MARKS = {
    "of it, the Fock": HOST,
    "of it, the store's assembly": HOST,
    "of it, pass two's rows of the store up": PINNED,
    "of it, the fit's own scope": PINNED,
}
# The walks' rows, by the scope a row is the own time of (OWN's keys).
WALK_MARKS = {
    "block fetch": PINNED,
    "bars drain": PINNED,
    "scatter": HOST,
    "gather": HOST,
}


def stage_mark(label: str) -> str:
    hits = [m for p, m in STAGE_MARKS.items() if label.startswith(p)]
    if not hits:
        sys.exit(f"row {label!r} has no mark")
    return hits[0]


def pass_mark(label: str) -> str:
    return next((m for p, m in PASS_MARKS.items() if label.startswith(p)), DEVICE)


def walk_mark(label: str) -> str:
    last = label.split(" › ")[-1]
    keys = [k for k, own in OWN.items() if own == last]
    return WALK_MARKS.get(keys[0], DEVICE) if keys else HOST


def md_table(text: str, head: str) -> tuple[list[str], list[list[str]]]:
    """The first markdown table in `text` whose header line starts with
    `head`: its header cells and its rows' cells, labels stripped of
    indent and bold."""
    lines = text.splitlines()
    try:
        at = next(i for i, line in enumerate(lines) if line.startswith(head))
    except StopIteration:
        sys.exit(f"no table headed {head!r}")

    def cells(line: str) -> list[str]:
        return [c.strip().strip("*").strip() for c in line.strip()[1:-1].split("|")]

    rows = []
    for line in lines[at + 2 :]:
        if not line.startswith("|"):
            break
        rows.append(cells(line))
    return cells(lines[at]), rows


def seconds(cell: str) -> float:
    return float(cell) if cell else 0.0


def section(text: str, name: str) -> str | None:
    """A system's `### name` section of a page, less its x86 subsection."""
    at = text.find(f"### {name}\n")
    if at < 0:
        return None
    body = text[at:]
    end = body.find("\n### ", 1)
    body = body if end < 0 else body[: end + 1]
    cut = body.find(X86_PREFIX)
    return (body if cut < 0 else body[:cut]).rstrip("\n") + "\n"


X86_PREFIX = "#### The x86 host's "
X86_HEAD = X86_PREFIX + "step, measured (#6010)"


def host_info() -> dict:
    """This box: its CPU, cores, memory, NUMA nodes and each NVIDIA card's
    PCIe link (sysfs: the link's current speed and width, and its max)."""
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    mem = next(
        int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemTotal:")
    )
    nodes = sorted(Path("/sys/devices/system/node").glob("node[0-9]*"))
    links = []
    for d in sorted(Path("/sys/bus/pci/devices").iterdir()):
        if (d / "vendor").read_text().strip() != "0x10de":
            continue
        if not (d / "class").read_text().startswith("0x03"):
            continue

        def get(f: str, d=d) -> str:
            return (d / f).read_text().strip()

        links.append(
            {
                "device": d.name,
                "current": f"{get('current_link_speed')} x{get('current_link_width')}",
                "max": f"{get('max_link_speed')} x{get('max_link_width')}",
                "numa_node": int(get("numa_node")),
            }
        )
    return {
        "cpu": cpu,
        "cores": len([c for c in Path("/sys/devices/system/cpu").glob("cpu[0-9]*")]),
        "memory_gib": round(mem / 2**20, 1),
        "numa_nodes": len(nodes),
        "pcie": links,
    }


# PCIe's per-lane rate by generation, GT/s, to name a link's generation.
PCIE_GEN = {"2.5": 1, "5.0": 2, "8.0": 3, "16.0": 4, "32.0": 5, "64.0": 6}


def host_line(h: dict) -> str:
    links = []
    for link in h["pcie"]:
        rate = link["max"].split()[0]
        width = link["max"].split()[-1]
        links.append(
            f"PCIe Gen{PCIE_GEN.get(rate, '?')} {width}, {rate} GT/s a lane "
            f"(its max; sysfs read {link['current']} when the baseline was "
            "written)"
        )
    return (
        f"{h['cpu']}, {h['cores']} cores, {h['memory_gib']:.0f} GiB, "
        f"{h['numa_nodes']} NUMA node{'s' if h['numa_nodes'] != 1 else ''}; "
        f"the card on {', '.join(links)}"
    )


def write_x86(runs: Path, commit: str) -> None:
    """baseline_6010.json from `runs`' `cold` and `step` runs, each
    system's, and this box's host."""
    out = {
        "issue": 6010,
        "commit": commit,
        "patch": X86_PATCH.name,
        "patch_sha256": hashlib.sha256(X86_PATCH.read_bytes()).hexdigest(),
        "host": host_info(),
        "systems": {},
    }
    for system, _, into in SYSTEMS:
        got = {}
        for n in X86_RUNS:
            run = runs / into.relative_to(RUNS) / n
            if not (run / "timing.json").exists():
                sys.exit(f"{run}: no timing.json")
            probe, calls = zvector_calls(run.parent / f"{n}.log")
            timing = load(run)
            out["card"] = f"{timing['cards'][0]} (x86)"
            got[n] = {
                "eigenvalues": qd_energies(run),
                "gradient": read_npy(run / "gradient.npy"),
                "nac": read_npy(run / "nac.npy"),
                "probe": probe,
                "calls": calls,
                "timing": timing,
            }
        out["systems"][system] = got
    X86.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {X86}")


def write_gh200(runs: Path) -> None:
    """baseline_5936.json from `runs`' `cold` runs, each system's arrays."""
    out = {
        "issue": 5936,
        "commit": X86_COMMIT,
        "patch": X86_PATCH.name,
        "patch_sha256": hashlib.sha256(X86_PATCH.read_bytes()).hexdigest(),
        "systems": {},
    }
    for system, _, into in SYSTEMS:
        run = runs / into.relative_to(RUNS) / "cold"
        if not (run / "gradient.npy").exists():
            sys.exit(f"{run}: no gradient.npy")
        out["card"] = load(run)["cards"][0]
        out["systems"][system] = {
            "eigenvalues": qd_energies(run),
            "gradient": read_npy(run / "gradient.npy"),
            "nac": read_npy(run / "nac.npy"),
        }
    GH200.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {GH200}")


def x86_rows(x: dict) -> list[tuple[str, float, float]]:
    """An x86 run's stage rows, the main table's labels and order (the ""
    rows joined above, each Z-vector row followed by its probe row): label,
    own s, own s blocked in a sync."""
    rows: list[list] = []
    t = x["timing"]
    for (label, _, _), (c, s), (_, w) in zip(
        ROWS, measure(t), measure_by(t, "blocked"), strict=True
    ):
        if label == "":
            rows[-1][1] += c
            rows[-1][2] += s
            rows[-1][3] += w
        else:
            rows.append([label, c, s, w])
    counts = [c for label, c, _, _ in rows if label in ZROWS]
    if sum(counts) != len(x["calls"]):
        sys.exit(f"x86: {sum(counts)} Z-vector scopes but {len(x['calls'])} calls")
    out, first, done = [], 0, False
    for label, c, s, w in rows:
        out.append((label, s, w))
        if label in ZROWS:
            own = sum(x["calls"][first : first + c])
            first += c
            share = 0.0
            if x["probe"] and own and not done:
                share, done = x["probe"] / (x["probe"] + own), True
            out.append((PROBE, s * share, w * share))
    return out


def run_totals(t: dict) -> tuple[float, float, float]:
    """A run's steps' runs, their writes and `execute`, in seconds."""
    return (
        sum(s["run"] for s in t["steps"]) * NS,
        sum(s["write"] for s in t["steps"]) * NS,
        t["execute"] * NS,
    )


def ratio_cell(x: float, gh: float) -> str:
    return f"{x / gh:.2f}" if gh >= X86_RATIO_FLOOR_S else ""


def x86_table(name: str, system: str, body: str) -> tuple[list[str], list[str]]:
    """The x86 path's `cold` and `step` beside the GH200's, a mark a row,
    each row's seconds and its seconds blocked in a sync, and the
    acceptance."""
    b = json.loads(X86.read_text())
    cold, step = (b["systems"][system][n] for n in X86_RUNS)
    head, got = md_table(body, "| Stage | #4981 s (run 0 + run 1) |")
    ci, si = head.index("`cold` s"), head.index("`step` s")
    ends = ("The steps'", "`execute`")
    page = [(r[0], seconds(r[ci]), seconds(r[si])) for r in got]
    page = [s for s in page if not s[0].startswith(ends)]
    # The page's order: the steps' runs, their writes, `execute`.
    totals = [r for r in got if r[0].startswith(ends)]
    mc, ms = x86_rows(cold), x86_rows(step)
    if [r[0] for r in mc] != [r[0] for r in ms]:
        sys.exit(f"{name}: the x86 `cold`'s rows are not its `step`'s")
    # A row the page lacks is one of #5410's scopes, which this commit has
    # not: 0 in every column.
    stage, at = [], 0
    for label, _, _ in mc:
        if at < len(page) and page[at][0] == label:
            stage.append(page[at])
            at += 1
        elif label.startswith("E[W] backwards'"):
            stage.append((label, 0.0, 0.0))
        else:
            sys.exit(f"{name}: the page has no row {label!r}")
    if at != len(page):
        sys.exit(f"{name}: the page's rows are not the ledger's ROWS")
    run_gh, write_gh, exe_gh = ((seconds(r[ci]), seconds(r[si])) for r in totals)
    (rc, wc, ec), (rs, ws, es) = (run_totals(x["timing"]) for x in (cold, step))
    p_head, p_gh = md_table(body, "| Row | `cold` calls |")
    pc, ps = p_head.index("`cold` s"), p_head.index("`step` s")
    ts = [cold["timing"], step["timing"]]
    _, p_x = md_table("\n".join(pass_table(ts)[0]), "| Row | `cold` calls |")
    if [r[0] for r in p_gh] != [r[0] for r in p_x]:
        sys.exit(f"{name}: the page's pass rows are not pass_table's")
    p_w = [pass_split(t)["waits"] for t in ts]
    lines = [
        X86_HEAD,
        "",
        f"The path again on one {b['card']}, the release binary at "
        f"{b['commit']} + {b['patch']} (trace scopes alone, no arithmetic, "
        "over E[W] backwards' host work before its walk, whose rows the "
        "GH200's run holds in its rest row: 0 in its columns), one run each "
        "of `earlier`, `previous`, `step` and "
        "`cold` under the card's lock with no build or other job on the box "
        "(`baseline_6010.json`), beside the GH200's `cold` and `step` above "
        f"({GH200_RUNS}). The host: {host_line(b['host'])}. "
        "A row's mark says what its seconds are: device (synced under "
        "`sync_stages`), pinned copy (a wait on a host-device copy), host "
        "loop, or mixed (opened below, or in walks.md). Waits are the row's "
        "own seconds blocked in a sync (`blocked` in `timing.json`); a step "
        "with no scope (the SCF's, `densities`, the one-electron gradient) "
        "records none. The ratio is printed for rows the GH200's step spends "
        f"{X86_RATIO_FLOOR_S} s or more on. {X86_UNMERGED}",
        "",
        "| Stage | Mark | `cold` GH200 s | `cold` x86 s | `cold` x86 waits s "
        "| `step` GH200 s | `step` x86 s | `step` x86 waits s "
        "| `step` x86 / GH200 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    host = {HOST: [0.0, 0.0], PINNED: [0.0, 0.0]}
    host_rows = []  # the x86 step's host loops and pinned copies: (s, label, mark)
    waits = [0.0, 0.0]
    for (label, cold_gh, step_gh), (_, cx, cw), (_, sx, sw) in zip(
        stage, mc, ms, strict=True
    ):
        mark = stage_mark(label)
        probe = label == PROBE
        if not probe:
            waits[0] += cw
            waits[1] += sw
            if mark in host:
                host[mark][0] += step_gh
                host[mark][1] += sx
                host_rows.append((sx, label, mark))
        lines.append(
            f"| {'  ' if probe else ''}{label} | {mark} | {cold_gh:.3f} "
            f"| {cx:.3f} | {cw:.3f} | {step_gh:.3f} | {sx:.3f} | {sw:.3f} "
            f"| {ratio_cell(sx, step_gh)} |"
        )
        if label.startswith("The derivative pass,"):
            rows = [
                (g, m)
                for g, m in zip(p_gh, p_x, strict=True)
                if not g[0].startswith(("The pass", "The Γ build", "The fit"))
            ]
            for (g, m), cw2, sw2 in zip(rows, p_w[0], p_w[1], strict=True):
                pm = pass_mark(g[0])
                cg, cx2, sg, sx2 = (seconds(v) for v in (g[pc], m[pc], g[ps], m[ps]))
                if pm in host:
                    host[pm][0] += sg
                    host[pm][1] += sx2
                    host_rows.append((sx2, f"the pass › {g[0]}", pm))
                lines.append(
                    f"|   {g[0]} | {pm} | {cg:.3f} | {cx2:.3f} | {cw2:.3f} "
                    f"| {sg:.3f} | {sx2:.3f} | {sw2:.3f} | {ratio_cell(sx2, sg)} |"
                )
    # The right-hand sides' stage rows are marked device, but rhs.md opens
    # them into host loops and copies: the x86 step's are counted from its
    # rows (the GH200's run has not those scopes).
    response = {s["name"]: s for s in step["timing"]["steps"]}["nevpt2_response"]
    rhs_host = 0.0
    for row in rhs_rows(response)[0]:
        kind = KIND.get(row["path"][-1], "")
        mark = HOST if kind.startswith("a host") else PINNED
        if kind.startswith(("a host", "a copy")):
            host[mark][1] += row["own"]
            rhs_host += row["own"]
            host_rows.append((row["own"], " › ".join(row["path"]), mark))
    walk_gh, walk_x = x86_walk_host(name, system)
    for mark, s in walk_gh.items():
        host[mark][0] += s
    for s, label, mark in walk_x:
        host[mark][1] += s
        host_rows.append((s, f"the class walks › {label}", mark))
    lines += [
        f"| **The steps' runs, summed** | | **{run_gh[0]:.3f}** | **{rc:.3f}** "
        f"| {waits[0]:.3f} | **{run_gh[1]:.3f}** | **{rs:.3f}** | {waits[1]:.3f} "
        f"| {rs / run_gh[1]:.2f} |",
        f"| The steps' writes (`write`, outside their runs) | | {write_gh[0]:.3f} "
        f"| {wc:.3f} | | {write_gh[1]:.3f} | {ws:.3f} | "
        f"| {ratio_cell(ws, write_gh[1])} |",
        f"| **`execute`, the run's wall time** | | **{exe_gh[0]:.3f}** "
        f"| **{ec:.3f}** | | **{exe_gh[1]:.3f}** | **{es:.3f}** | "
        f"| {es / exe_gh[1]:.2f} |",
        "",
        "The host side of the step, the rows marked host loop or pinned copy "
        "(the stage rows, the pass's rows above, walks.md's rows inside "
        "the class walks backwards and, on x86 alone, rhs.md's inside the "
        "right-hand sides, whose stage rows are marked device): "
        f"host loops {host[HOST][0]:.3f} s on the GH200 and {host[HOST][1]:.3f} s "
        f"on x86, pinned copies {host[PINNED][0]:.3f} s and {host[PINNED][1]:.3f} s, "
        f"together {host[HOST][0] + host[PINNED][0]:.3f} s and "
        f"{host[HOST][1] + host[PINNED][1]:.3f} s, {rhs_host:.3f} s of it "
        "rhs.md's. Its largest rows on x86:",
        "",
    ]
    for s, label, mark in sorted(host_rows, reverse=True)[:5]:
        lines.append(f"- {label} ({mark}): {s:.3f} s")
    proj_run, proj_exe = X86_PROJECTED[system]
    lines += [
        "",
        f"**The step on x86, measured: {rs:.3f} s of runs and {es:.3f} s of "
        f"wall time** (`execute`, its writes {ws:.3f} s), against #5410's "
        f"projection, {proj_run:.3f} s and {proj_exe:.3f} s (p): "
        f"{es - proj_exe:+.3f} s, and against the target's {TARGET_S:.0f} s: "
        f"{es - TARGET_S:+.3f} s.",
        "",
    ]
    acc = x86_acceptance(system, cold, step, (mc, ms), (rc, rs))
    return [*lines, "Acceptance (the x86 column's check):", "", *acc, ""], acc


def x86_acceptance(system, cold, step, rows, runs) -> list[str]:
    out = []
    for n, mine, run_x in zip(X86_RUNS, rows, runs, strict=True):
        rest = sum(s for label, s, _ in mine if label.startswith("rest:"))
        named = sum(s for label, s, _ in mine if label != PROBE)
        gap = abs(run_x - (named - rest))
        out.append(
            f"- x86 `{n}`: the named rows sum to the steps' runs within {gap:.3f} s "
            f"(the rest rows), against {SUM_BAR_S} s: "
            + ("pass" if gap <= SUM_BAR_S else "FAIL")
        )
    de = largest_delta(step["eigenvalues"], cold["eigenvalues"])
    out.append(
        f"- x86 `step`'s QD energies {step['eigenvalues']} against x86 `cold`'s "
        f"{cold['eigenvalues']}: max |ΔE| {de:.2e} hartree, not gated (the "
        "CASSCFs stop at two points within conv_tol_grad)"
    )
    dg = largest_delta(step["gradient"], cold["gradient"])
    out.append(
        "- x86 `step`'s gradients, both states, against x86 `cold`'s: max |Δg| "
        f"{dg:.2e} hartree/bohr against {GRADIENT_BAR:.0e}: "
        + ("pass" if dg <= GRADIENT_BAR else "FAIL")
    )
    out.append(coupling_line("x86 `step`'s", "x86 `cold`'s", step, cold, COUPLING_BAR))
    gh200 = json.loads(GH200.read_text())["systems"] if GH200.exists() else {}
    if system in gh200:
        g = gh200[system]
        de = largest_delta(cold["eigenvalues"], g["eigenvalues"])
        dg = largest_delta(cold["gradient"], g["gradient"])
        out.append(
            "- x86 `cold` against #5936's GH200 `cold` (`baseline_5936.json`, "
            f"5097e8f39 + {X86_PATCH.name}), not gated, another commit: max "
            f"|ΔE| {de:.2e} hartree, max |Δg| {dg:.2e} hartree/bohr"
        )
        out.append(coupling_line("x86 `cold`'s", "the GH200's", cold, g, None))
    return out


def coupling_line(who: str, ref: str, x: dict, y: dict, bar) -> str:
    d, d0 = x["nac"], y["nac"]
    scale = max(abs(v) for v in d0)
    # Each run's CASSCF picks its own roots' signs: the coupling's overall
    # sign is the run's gauge.
    sign = 1.0 if sum(a * b for a, b in zip(d, d0, strict=True)) >= 0 else -1.0
    dd = largest_delta([sign * v for v in d], d0) / scale
    line = (
        f"- {who} coupling against {ref}, its sign aligned "
        f"({'same' if sign > 0 else 'flipped'}): largest |Δ| {dd:.2e} of "
        f"{ref} largest component, {scale:.4e}"
    )
    if bar is None:
        return line + ", not gated"
    return line + f", against {bar:.0e}: " + ("pass" if dd <= bar else "FAIL")


def x86_walk_rows(x: dict) -> list[tuple[str, float, float]]:
    """An x86 run's walks rows: label (walks_table's), own s, waits s."""
    steps = {s["name"]: s for s in x["timing"]["steps"]}
    root = node(steps["nevpt2_response"], WALKS)
    if root is None:
        sys.exit(f"x86: no {' > '.join(WALKS)} scope")
    out = []
    for row in walk_rows(root):
        p = row["path"]
        out.append(
            (" › ".join(p[:-1] + (OWN.get(p[-1], p[-1]),)), row["own"], row["waits"])
        )
    return out


def walks_section(name: str) -> str:
    text = (HERE / "walks.md").read_text()
    body = section(text, name)
    if body is None:
        sys.exit(f"walks.md holds no section for {name}")
    return body


def x86_walk_host(name: str, system: str) -> tuple[dict, list]:
    """walks.md's host loops and pinned copies in the step: the GH200's
    {mark: s}, and the x86's rows (s, label, mark)."""
    x = json.loads(X86.read_text())["systems"][system]["step"]
    head, got = md_table(walks_section(name), "| Row (own time) |")
    si = head.index("`step` s")
    gh_rows = {r[0]: seconds(r[si]) for r in got}
    gh = {HOST: 0.0, PINNED: 0.0}
    for label, s in gh_rows.items():
        mark = walk_mark(label)
        if mark in gh and not label.startswith(("rest:", "The class walks")):
            gh[mark] += s
    rows = []
    for label, own, _ in x86_walk_rows(x):
        mark = walk_mark(label)
        if mark in gh:
            rows.append((own, label, mark))
    return gh, rows


def x86_walks(name: str, system: str, body: str) -> tuple[list[str], list[str]]:
    """walks.md's x86 column: the x86 path's `cold` and `step` walks beside
    the GH200's, a mark a row, each row's seconds and its waits."""
    b = json.loads(X86.read_text())
    cold, step = (b["systems"][system][n] for n in X86_RUNS)
    head, got = md_table(body, "| Row (own time) |")
    ci, si = head.index("`cold` s"), head.index("`step` s")
    gh = {r[0]: (seconds(r[ci]), seconds(r[si])) for r in got}
    mine = [{lb: (s, w) for lb, s, w in x86_walk_rows(x)} for x in (cold, step)]
    labels = list(mine[0]) + [lb for lb in mine[1] if lb not in mine[0]]
    total = "The class walks backwards"
    rest_label = "rest: qd walk backwards, no scope"
    wall_gh = gh[total]
    walls = [
        node({s["name"]: s for s in x["timing"]["steps"]}["nevpt2_response"], WALKS)
        for x in (cold, step)
    ]
    wall_x = [w["total"] * NS for w in walls]
    lines = [
        X86_HEAD,
        "",
        f"The x86 path's `cold` and `step` walks (`baseline_6010.json` at "
        f"{b['commit']} + {b['patch']}, `redundancy.md`'s x86 column) beside "
        "the GH200's, a "
        "mark a row: device, pinned copy (the fetch's upload and the drain's "
        "download, and their waits) or host loop (the scatter onto Λ's host "
        "rows). Waits are the row's own seconds blocked in a sync. A row the "
        "GH200's section has not is blank there.",
        "",
        "| Row (own time) | Mark | `cold` GH200 s | `cold` x86 s | `cold` x86 "
        "waits s | `step` GH200 s | `step` x86 s | `step` x86 waits s "
        "| `step` x86 / GH200 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    sums = {HOST: [0.0, 0.0], PINNED: [0.0, 0.0], DEVICE: [0.0, 0.0]}
    named, waits = [0.0, 0.0], [0.0, 0.0]
    none = (0.0, 0.0)
    for label in labels:
        mark = walk_mark(label)
        (cx, cw), (sx, sw) = (m.get(label, none) for m in mine)
        g = gh.get(label)
        named[0] += cx
        named[1] += sx
        waits[0] += cw
        waits[1] += sw
        sums[mark][0] += g[1] if g else 0.0
        sums[mark][1] += sx
        gc, gs = (f"{v:.3f}" for v in g) if g else ("", "")
        lines.append(
            f"| {label} | {mark} | {gc} | {cx:.3f} | {cw:.3f} | {gs} | {sx:.3f} "
            f"| {sw:.3f} | {ratio_cell(sx, g[1]) if g else ''} |"
        )
    rest = [w - n for w, n in zip(wall_x, named, strict=True)]
    rest_gh = gh.get(rest_label, none)
    lines += [
        f"| {rest_label} | {HOST} | {rest_gh[0]:.3f} | {rest[0]:.3f} | "
        f"| {rest_gh[1]:.3f} | {rest[1]:.3f} | | |",
        f"| **{total}** | | **{wall_gh[0]:.3f}** | **{wall_x[0]:.3f}** "
        f"| {waits[0]:.3f} | **{wall_gh[1]:.3f}** | **{wall_x[1]:.3f}** "
        f"| {waits[1]:.3f} | {wall_x[1] / wall_gh[1]:.2f} |",
        "",
        "By mark, the step on the GH200 and on x86: "
        + "; ".join(f"{mark} {a:.3f} and {c:.3f} s" for mark, (a, c) in sums.items())
        + ".",
        "",
    ]
    acc = [
        f"- x86 `{n}`: the named rows sum to the walks' {w:.3f} s within "
        f"{abs(r):.3f} s (the rest row), against {SUM_BAR_S} s: "
        + ("pass" if abs(r) <= SUM_BAR_S else "FAIL")
        for n, w, r in zip(X86_RUNS, wall_x, rest, strict=True)
    ]
    return [*lines, "Acceptance (the x86 column's check):", "", *acc, ""], acc


def cmd_table(args: argparse.Namespace) -> None:
    if args.system:
        workstation().cmd_page("table", args)
        return
    if args.x86:
        if not args.commit:
            sys.exit("table --x86 DIR needs --commit, the runs' binary's commit")
        write_x86(Path(args.x86).resolve(), args.commit)
    if args.gh200:
        write_gh200(Path(args.gh200).resolve())
    page = HERE / "redundancy.md"
    was = page.read_text() if page.exists() else ""
    x86 = json.loads(X86.read_text())["systems"] if X86.exists() else {}
    out = [HEADER, ""]
    fails = False
    printed = []
    for system, name, into in SYSTEMS:
        if all((into / n / "timing.json").exists() for n in RUN_NAMES):
            body, checks = table(name, system, into)
            acc = acceptance(checks)
            body = [*body, "Acceptance (`ledger.py table`'s check):", "", *acc, ""]
            printed += [name, *acc]
            fails |= any("FAIL" in line for line in acc)
        elif (kept := section(was, name)) and "Not run" not in kept:
            # The runs are another box's (#4986's GH200): keep their record.
            body = kept.splitlines() + [""]
            printed.append(f"{name}: runs/ holds none, the page's section kept")
        else:
            out += [f"### {name}", "", "Not run: `runs/` holds no step of it.", ""]
            printed.append(f"{name}: not run")
            if system == "decapentaene":
                fails = True
            continue
        out += body
        if system in x86:
            lines, acc = x86_table(name, system, "\n".join(body))
            out += lines
            printed += acc
            fails |= any("FAIL" in line for line in acc)
    page.write_text("\n".join(out))
    print("\n".join(printed))
    if fails:
        sys.exit(1)


SYSTEMS = (
    ("decapentaene", "Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT", RUNS),
    ("lrsb", "L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT", RUNS / "lrsb"),
)


HEADER = """# The ledger of one carried step, every port on

Written by `ledger.py table` from `runs/` (`README.md` says how they were
run): for each system, the carried step (`step`) and the two runs it is read
against, `cold` (#4981's settings in one run) and `coupled` (the step with
the coupled solve, cold). One row a stage, its calls (a scope's count) and
seconds a run (`timing.json`, the stage's own time, its nested rows taken
out), beside #4981's two-run step (`baseline_4981.json`, run 0 and run 1
summed, on another card: one H100 80GB HBM3 at 54bc92f43). A "rest:" row
is time inside a scope that no scope of its own covers. Under `sync_stages
= true` the RDM rows and the class walks backwards sync at their ends, so
their seconds are the device's. A probe column has no scope: its seconds
are its call's, at its share of the call's products, and a run whose ρ is
carried or probed already runs none.

#7006's runs: one GH200 480GB (an H100 96GB HBM3 behind a Grace CPU), the
card's lock held, the release binary at 53394ceed + `scopes_5410.patch`,
every config at `[resources] device_cap_mib = 77466` (the 80 GB card's
cap, so `finish` grants what it would on the x86 H100 PCIe). #4981's and #4860's
numbers are one H100 80GB HBM3 behind an x86 host, so a saving against
them holds the card's change with the ports'; `cold` is this card's
like-for-like reference. Each system closes on #6010's x86 column: the
path again at one commit on one H100 PCIe 80GB behind an x86 host
(`baseline_6010.json`), its `cold` and `step` a mark a row, each row's
seconds and its seconds blocked in a sync. With no runs in `runs/`,
`table` keeps a system's section as the page holds it and writes the x86
column beside it."""


# ---------------------------------------------------------------- walks.md

# The class walks backwards (#4857): the scope `ledger.py table` reads as one
# row, and the RDM adjoints' synced rows beside it in E[W] backwards.
WALKS = BW + ("qd walk backwards",)
BESIDE = (
    ("`trans_rdm3_adjoint`'s fold of the held pairs", BW + ("hand-off",)),
    ("`rdm3_adjoint`", BW + ("builders backwards", "own rdms backwards")),
)
# The seven classes `ket backwards` scopes one each (#4951), pc_adjoint's
# names, in `Class::ALL`'s order less Sijrs.
CLASSES = ("sr", "si", "sijr", "srsi", "srs", "sij", "sir")
# What each scope's own time is, by its name.
OWN = {
    "ket backwards": "ket backwards' own: the framing beside its classes",
    **{f"{c} backwards": f"{c} backwards' own: its reverse" for c in CLASSES},
    "sijrs backwards": "sijrs backwards' own: Sijrs' reverse",
    "slab": "the slab's own",
    "block fetch": "the fetch less its gather: upload and waits",
    "gather": "the gather, a host loop",
    "bars drain": "the drain less its scatter: download and waits",
    "scatter": "the scatter onto Λ's host rows, a host loop",
    "hand-off": "the pairs' bars copied aside",
    "bars flush": "the flush's own",
}
TILE_MIB = (256, 512)  # adjoint::TILE_BYTES, and the cap #4648's key can set


def walk_rows(node_: dict, path: tuple[str, ...] = ()) -> list[dict]:
    """Every scope under `node_`, a parent before its children: its path,
    calls, own seconds (its total less its children's) and own waits."""
    out = []
    for child in node_.get("scopes", []):
        here = path + (child["name"],)
        kids = child.get("scopes", [])
        out.append(
            {
                "path": here,
                "calls": child["count"],
                "own": (child["total"] - sum(k["total"] for k in kids)) * NS,
                "total": child["total"] * NS,
                "waits": (child["blocked"] - sum(k["blocked"] for k in kids)) * NS,
            }
        )
        out.extend(walk_rows(child, here))
    return out


def counts_of(run: Path, log: Path) -> dict:
    """The walks' frame from a run's log and orbitals: aux, core, act, virt."""
    text = log.read_text()
    aux = int(re.search(r"(\d+) aux functions", text).group(1))
    core = int(re.search(r"over a core of (\d+)", text).group(1))
    act = int(re.search(r"CAS\((\d+),", text).group(1))
    with (run / "casscf_orbitals.npy").open("rb") as f:
        f.read(8)
        header = f.read(int.from_bytes(f.read(2), "little")).decode()
    nmo = int(re.search(r"'shape': \(\d+, (\d+)\)", header).group(1))
    return {"aux": aux, "core": core, "act": act, "virt": nmo - core - act}


def slot_columns(c: dict, mib: int) -> int:
    """`integrals::streamed_scratch`'s slot in B_cv's columns (aux each)."""
    nc, nv = c["core"], c["virt"]
    rows = max(1, min(nc * nv, (mib << 20) // 8 // (2 * c["aux"])))
    return min(nc * nv, max(rows, max(nc, nv)))


WALK_RUNS = ("cold", "step")
OLD_KET = "ket backwards' own: the seven classes' reverse"


def walks_table(name: str, system: str, into: Path) -> tuple[list, dict]:
    runs = [into / n for n in WALK_RUNS]
    timings = [load(r) for r in runs]
    steps = [{s["name"]: s for s in t["steps"]}["nevpt2_response"] for t in timings]
    roots = [node(st, WALKS) for st in steps]
    if any(r is None for r in roots):
        sys.exit(f"{name}: a run has no {' > '.join(WALKS)} scope")
    per = [{row["path"]: row for row in walk_rows(r)} for r in roots]
    paths = list(per[0]) + [p for p in per[1] if p not in per[0]]
    none = {"calls": 0, "own": 0.0, "total": 0.0, "waits": 0.0}
    old = {
        label: (s0 + s1, three)
        for label, s0, s1, three in json.loads(BASELINE.read_text())["walks"][system]
    }

    def was(label: str) -> str:
        got = old.get(label)
        return " | |" if got is None else f" {got[0]:.3f} | {got[1]:.3f} |"

    lines = [f"### {name}", ""]
    head = "| Row (own time) | #4981 s (run 0 + run 1) | #4981 three seeds s (p) |"
    for n in WALK_RUNS:
        head += f" `{n}` calls | `{n}` s | `{n}` waits s |"
    lines += [head, "|---|---|---|" + "---|---|---|" * len(WALK_RUNS)]
    rows = []
    for p in paths:
        label = " › ".join(p[:-1] + (OWN.get(p[-1], p[-1]),))
        rows.append((p, label, [per[j].get(p, none) for j in range(len(runs))]))
    walls = [r["total"] * NS for r in roots]
    rest = [w - sum(row[2][j]["own"] for row in rows) for j, w in enumerate(walls)]
    for _, label, got in rows:
        lines.append(
            f"| {label} |{was(label)}"
            + "".join(
                f" {g['calls']} | {g['own']:.3f} | {g['waits']:.3f} |" for g in got
            )
        )
    lines.append(
        "| rest: qd walk backwards, no scope |"
        + was("rest: qd walk backwards, no scope")
        + "".join(f" 1 | {r:.3f} | |" for r in rest)
    )
    lines.append(
        "| **The class walks backwards** |"
        + was("The class walks backwards")
        + "".join(
            f" {r['count']} | **{w:.3f}** | |"
            for r, w in zip(roots, walls, strict=True)
        )
    )
    lines.append("")
    # #4981's walks had no class scopes: its `ket backwards`' own row held
    # the seven classes' reverse, which is today's own and classes' rows.
    ket = []
    for j in range(len(runs)):
        ket.append(
            sum(
                row[2][j]["own"]
                for row in rows
                if row[0] == ("ket backwards",)
                or (
                    len(row[0]) == 2
                    and row[0][0] == "ket backwards"
                    and row[0][1].removesuffix(" backwards") in CLASSES
                )
            )
        )
    lines.append(
        "#4981's `ket backwards`' own row, which had no class scopes, is "
        "today's `ket backwards`' own row and its seven classes' own rows "
        "together: "
        + ", ".join(f"`{n}` {k:.3f} s" for n, k in zip(WALK_RUNS, ket, strict=True))
        + (
            f", against #4981's {old[OLD_KET][0]:.3f} s over its two runs "
            f"({old[OLD_KET][1]:.3f} s projected at three seeds)."
            if OLD_KET in old
            else "."
        )
    )
    lines.append("")
    lines.append(
        "Beside it in `E[W] backwards`, outside the walks' scope and its sum, "
        "#4851's synced RDM rows:"
    )
    lines.append("")
    lines.append("| Row |" + "".join(f" `{n}` calls | `{n}` s |" for n in WALK_RUNS))
    lines.append("|---|" + "---|---|" * len(WALK_RUNS))
    for label, path in BESIDE:
        got = [node(st, path) for st in steps]
        lines.append(
            f"| {label} |"
            + "".join(
                f" {g['count']} | {g['total'] * NS:.3f} |" if g else " | |" for g in got
            )
        )
    lines.append("")

    # The levers, each an upper bound on the seconds it can remove.
    def summed(last: str, key: str, j: int) -> float:
        return sum(row[2][j][key] for row in rows if row[0][-1] == last)

    def calls(last: str, j: int) -> int:
        return sum(row[2][j]["calls"] for row in rows if row[0][-1] == last)

    js = range(len(runs))
    drain = [summed("bars drain", "total", j) for j in js]
    fetch_rest = [summed("block fetch", "own", j) for j in js]
    fetch = [summed("block fetch", "total", j) for j in js]
    device = [
        sum(summed(f"{c} backwards", "own", j) for c in CLASSES + ("sijrs",))
        for j in js
    ]
    side = [min(drain[j] + fetch_rest[j], device[j]) for j in js]
    step = WALK_RUNS.index("step")
    c = counts_of(runs[step], into / "step.log")
    cols = {mib: slot_columns(c, mib) for mib in TILE_MIB}
    whole = c["core"] * c["virt"]
    ratio = cols[TILE_MIB[0]] / cols[TILE_MIB[1]]
    tile = [(fetch[j] + drain[j]) * (1 - ratio) for j in js]
    lines.append(
        "What each lever left can reach, read off the rows, an upper bound in "
        "seconds (the two overlap, so they do not add). #4457's gather-free "
        "fetch landed (PR 5007): the walks hold no gather. The tile cap is a "
        "key (#4648, PR 4898) the step leaves at its default:"
    )
    lines.append("")
    lines.append(
        "| Lever | What it can remove |" + "".join(f" `{n}` s |" for n in WALK_RUNS)
    )
    lines.append("|---|---|" + "---|" * len(WALK_RUNS))

    def lever(name_: str, what: str, vals) -> str:
        return f"| {name_} | {what} |" + "".join(f" {v:.3f} |" for v in vals)

    lines.append(
        lever(
            "#4661, fetch and drain on a side stream",
            "every drain (its scatter and waits) and every fetch less its gather, "
            "at most the classes' own time it can hide behind",
            side,
        )
    )
    lines.append(
        lever(
            f"`[nevpt2] tile_mib = {TILE_MIB[1]}` for its default {TILE_MIB[0]} "
            "(#4648's key, PR 4898)",
            "every fetch and drain, at calls in proportion to 1 / columns a slot "
            f"(1 − {ratio:.2f})",
            tile,
        )
    )
    lines.append("")
    lines.append(
        f"The tile cap's counts: the frame is {c['aux']} aux, {c['core']} core, "
        f"{c['act']} active and {c['virt']} virtual orbitals, so B_cv is "
        f"{whole} columns of {c['aux']} aux. A slot holds "
        + ", ".join(
            f"{cols[m]} columns at {m} MiB"
            + (" (B_cv whole)" if cols[m] == whole else "")
            for m in TILE_MIB
        )
        + ", and at k seeds the source's runs and each seed's bar slot are a "
        "k-th of that. The step's walks made "
        f"{calls('block fetch', step)} fetches and {calls('bars drain', step)} "
        "drains."
    )
    lines.append("")
    lead = sorted(rows, key=lambda r: r[2][step]["own"])[::-1][:3]
    levers = {
        "scatter": "#4661 (the drain on a side stream) and `tile_mib` (fewer drains)",
        "bars drain": "#4661 and `tile_mib`",
        "block fetch": "#4661 (hidden on a side stream) and `tile_mib`",
    }
    lines.append("The three rows that lead in the step:")
    lines.append("")
    for p, label, got in lead:
        lever_ = levers.get(p[-1])
        lines.append(
            f"- {label}: {got[step]['own']:.3f} s. "
            + (f"Lever: {lever_}." if lever_ else "No open lever.")
        )
    lines.append("")
    # `ket backwards`' total against its seven class scopes', its own and
    # its hand-off's (#4951's acceptance).
    kets = [per[j].get(("ket backwards",), none) for j in js]
    kids = [
        [
            r
            for path, r in per[j].items()
            if len(path) == 2 and path[0] == "ket backwards"
        ]
        for j in js
    ]
    classes = [
        sum(
            r["total"]
            for r in kids[j]
            if r["path"][1].removesuffix(" backwards") in CLASSES
        )
        for j in js
    ]
    parts = [kets[j]["own"] + sum(r["total"] for r in kids[j]) for j in js]
    checks = {
        "rest": rest,
        "walls": walls,
        "ket": [(kets[j]["total"], classes[j], kets[j]["own"], parts[j]) for j in js],
        "energies": [qd_energies(r) for r in runs],
    }
    return lines, checks


def walks_acceptance(checks: dict, reference: list[list[float]] | None) -> list[str]:
    lines = []
    for j, n in enumerate(WALK_RUNS):
        r = checks["rest"][j]
        verdict = "pass" if abs(r) <= SUM_BAR_S else "FAIL"
        lines.append(
            f"- `{n}`: the named rows sum to the walks' {checks['walls'][j]:.3f} s "
            f"within {abs(r):.3f} s (the rest row), against {SUM_BAR_S} s: {verdict}"
        )
    for j, n in enumerate(WALK_RUNS):
        total, classes, own, parts = checks["ket"][j]
        verdict = "pass" if abs(total - parts) <= SUM_BAR_S else "FAIL"
        lines.append(
            f"- `{n}`: `ket backwards`' {total:.3f} s is its seven classes' "
            f"{classes:.3f} s, its own {own:.3f} s and its hand-off's, within "
            f"{abs(total - parts):.3f} s against {SUM_BAR_S} s: {verdict}"
        )
    for j, n in enumerate(WALK_RUNS):
        got, want = checks["energies"][j], reference[j]
        de = max(abs(x - y) for x, y in zip(got, want, strict=True))
        verdict = "pass" if de <= ENERGY_BAR else "FAIL"
        lines.append(
            f"- `{n}`: QD energies {got} against redundancy.md's {want}: "
            f"max |ΔE| {de:.2e} hartree against {ENERGY_BAR:.0e}: {verdict}"
        )
    return lines


def redundancy_energies(name: str) -> list[list[float]]:
    """A system's `step` and `cold` QD energies, as redundancy.md quotes
    them, in WALK_RUNS' order."""
    text = (HERE / "redundancy.md").read_text()
    section = text[text.index(f"### {name}") :]
    found = {}
    for m in re.finditer(
        r"`(\w+)`'s QD energies (\[[^\]]*\]) against `cold`'s (\[[^\]]*\])", section
    ):
        found[m.group(1)] = json.loads(m.group(2))
        found["cold"] = json.loads(m.group(3))
        if len(found) == 3:
            break
    if not all(n in found for n in WALK_RUNS):
        sys.exit(f"redundancy.md quotes no QD energies for {name}")
    return [found[n] for n in WALK_RUNS]


def cmd_walks(args: argparse.Namespace) -> None:
    if args.system:
        workstation().cmd_page("walks", args)
        return
    out = [WALKS_HEADER, ""]
    fails = False
    printed = []
    page = HERE / "walks.md"
    was = page.read_text() if page.exists() else ""
    x86 = json.loads(X86.read_text())["systems"] if X86.exists() else {}
    for system, name, into in SYSTEMS:
        if all((into / n / "timing.json").exists() for n in WALK_RUNS):
            body, checks = walks_table(name, system, into)
            acc = walks_acceptance(checks, redundancy_energies(name))
            body = [*body, "Acceptance (`ledger.py walks`' check):", "", *acc, ""]
            printed += [name, *acc]
            fails |= any("FAIL" in line for line in acc)
        elif (kept := section(was, name)) and "Not run" not in kept:
            body = kept.splitlines() + [""]
            printed.append(f"{name}: runs/ holds none, the page's section kept")
        else:
            out += [f"### {name}", "", "Not run: `runs/` holds no step of it.", ""]
            printed.append(f"{name}: not run")
            if system == "decapentaene":
                fails = True
            continue
        out += body
        if system in x86:
            lines, acc = x86_walks(name, system, "\n".join(body))
            out += lines
            printed += acc
            fails |= any("FAIL" in line for line in acc)
    page.write_text("\n".join(out))
    print("\n".join(printed))
    if fails:
        sys.exit(1)


WALKS_HEADER = """# The class walks backwards, inside

Written by `ledger.py walks` from `runs/` (`README.md` says how they were
run): the inside of `redundancy.md`'s row "The class walks backwards",
`nevpt2_response › lagrangian › E[W] backwards › qd walk backwards`, for the
carried step (`step`) and `cold`, beside #4981's two runs (run 0 and run 1
summed, and #4981's projection of #4845's one run at three seeds). One row a
scope under it, at its own time (its total less its children's), the
scope's path written down to it; "rest:" is the walks' time no scope under
it covers. Since #4845 one run walks every seed: the first state's walk one
seed, the last state's beside the coupling's, two, so the walks' scope is
two calls and three seeds. Waits are the host's time blocked in a sync
inside the row, its own. The walks' fetch, slab and drain scopes are
`trace` scopes; a run records every level, so the runs' `log_level =
"debug"` keeps them.

Inside `ket backwards` each of the seven classes' `reverse` calls is a scope
of its own (#4951), `sr backwards` to `sir backwards`, so a ket's walk splits
by class. A class's own row is every second inside its scope its fetch,
slab and drain scopes do not cover: its kernels and their host waits.
`ket backwards`' own row is the walk's framing beside its classes, the pair
bars' zero and the bras' weights; the pairs' hand-off is a row of its own.

#7006's runs: one GH200 480GB at 53394ceed + `scopes_5410.patch` under
the 80 GB card's cap, #4981's one H100 80GB HBM3 (`README.md`, "The
verdict"). Each system closes on #6010's x86 column, the path again
at one commit on one H100 PCIe 80GB behind an x86 host
(`baseline_6010.json`), its `cold` and `step` a mark a row."""


# ---------------------------------------------------------------- write.md

# The runs whose response is written (`[nevpt2_response] write = true`):
# `previous`, cold, and `step`, carried, each for the next point.
WRITE_RUNS = ("previous", "step")
WRITE_BAR_S = 0.5  # the framing rows' sum: the write no file's mtime covers
START = "steps/src/steps/nevpt2/response/start.rs"
CASSCF_BODY = "steps/src/steps/casscf/body.rs"
CASSCF_RECORD = "steps/src/steps/casscf/record.rs"
# The files the next step's `start = "input"` (and `[casscf] start = "input"`,
# `earlier_input`) reads from `input`, each at its reading line: (path, line,
# a token the line holds, which `write` checks against the tree).
READERS = {
    "nevpt2_response.json": [(START, 122, "read_json"), (START, 279, "RECORD")],
    "nevpt2_z_orbital.npy": [(START, 308, "Z_ORBITAL")],
    "nevpt2_z_ci.npy": [(START, 312, "Z_CI")],
    "nevpt2_hpq_z_orbital.npy": [(START, 320, "HPQ_Z_ORBITAL")],
    "nevpt2_hpq_z_ci.npy": [(START, 321, "HPQ_Z_CI")],
    "casscf_orbitals.npy": [
        (CASSCF_BODY, 148, "orbitals"),
        (CASSCF_BODY, 159, "orbitals"),
        (START, 290, "ORBITALS"),
    ],
    "casscf_ci.npy": [(CASSCF_BODY, 170, "ci_file"), (START, 291, "CI")],
    "casscf.json": [(CASSCF_RECORD, 80, ".json"), (CASSCF_BODY, 146, "carried")],
}
# Where an unread array's in-memory reader on the carried path is: the run
# computes it and the reader takes the `Output`, never the file.
IN_MEMORY = {
    "adjoint_h": ("steps/src/steps/casscf/gradient/shared.rs", 71, "adjoint"),
    "adjoint_lambda": ("steps/src/steps/casscf/gradient/shared.rs", 71, "adjoint"),
    "adjoint_x": ("steps/src/steps/casscf/gradient/shared.rs", 71, "adjoint"),
    "nac_motion": ("steps/src/steps/nevpt2/nac.rs", 237, "motion"),
}
# Every file of `start.rs`'s reads: the span `unread` names.
UNREAD = (
    f"unread (`{START}:279`–`321`, `{CASSCF_BODY}:146`–`170`; "
    "`load = true` alone, `steps/src/files.rs:329`)"
)
# The response's files in the order its write takes them
# (`steps/src/steps/nevpt2/response/files.rs`' `files`, `coupling.rs`'): a
# file's mtime is the kernel's coarse clock, a tick of a millisecond or more,
# so two files can share one, and the order breaks the tie.
WRITE_ORDER = [
    "nevpt2_response.json",
    *(
        f"nevpt2_{f}.npy"
        for f in (
            "hpq_z_orbital",
            "hpq_z_ci",
            "hpq_inactive",
            "hpq_adjoint_h",
            "hpq_adjoint_lambda",
            "hpq_adjoint_x",
            "nac_z_orbital",
            "nac_z_ci",
            "nac_motion",
            "z_orbital",
            "z_ci",
            "inactive",
            "adjoint_h",
            "adjoint_lambda",
            "adjoint_x",
        )
    ),
]
# A run's files that are no step's write.
NOT_WRITTEN = {"timing.json", "budget.txt"}


def file_step(name: str) -> str:
    """The step whose write a file is, by its name (the steps' file lists)."""
    if name.startswith("nevpt2_"):
        return "nevpt2_response"
    if name.startswith("casscf"):
        return "casscf"
    if name in ("scf.json", "orbitals.npy", "orbital_energies.npy"):
        return "scf"
    for step in ("gradient", "nac", "nevpt2"):
        if name.split(".")[0] == step:
            return step
    return "?"


def cited(path: str, line: int, token: str) -> str:
    lines = (ROOT / path).read_text().splitlines()
    held = line <= len(lines) and token in lines[line - 1]
    return f"`{path}:{line}`" + ("" if held else f" (FAIL: no `{token}` there)")


def readers(name: str) -> str:
    if name in READERS:
        return "read: " + ", ".join(cited(*r) for r in READERS[name])
    key = name.removesuffix(".npy").removeprefix("nevpt2_").removeprefix("hpq_")
    out = UNREAD
    if key in IN_MEMORY:
        out += "; in memory, " + cited(*IN_MEMORY[key])
    return out


def order(p: Path) -> tuple[int, int, str]:
    at = WRITE_ORDER.index(p.name) if p.name in WRITE_ORDER else len(WRITE_ORDER)
    return (p.stat().st_mtime_ns, at, p.name)


def write_rows(run: Path) -> tuple[list[dict], dict]:
    """One row a file of `run`'s output that a step writes: its step, bytes
    and seconds (its mtime less the step's file before it; a step's first
    file is its write less the rest, the framing row), in write order."""
    timing = load(run)
    writes = {s["name"]: s["write"] * NS for s in timing["steps"] if s["write"]}
    files = [
        p
        for p in run.iterdir()
        if p.is_file() and p.name not in NOT_WRITTEN and file_step(p.name) != "?"
    ]
    by_step: dict[str, list[Path]] = {}
    for p in files:
        by_step.setdefault(file_step(p.name), []).append(p)
    rows, framing = [], {}
    for step, total in writes.items():
        got = sorted(by_step.get(step, []), key=order)
        if not got:
            sys.exit(f"{run}: {step} writes {total:.3f} s but no file is its")
        times = [p.stat().st_mtime_ns * NS for p in got]
        span = times[-1] - times[0]
        framing[step] = total - span
        for i, p in enumerate(got):
            sec = times[i] - times[i - 1] if i else None
            rows.append(
                {"step": step, "file": p.name, "bytes": p.stat().st_size, "s": sec}
            )
    stray = [p.name for p in files if file_step(p.name) not in writes]
    if stray:
        sys.exit(f"{run}: files of no writing step: {stray}")
    return rows, {"writes": writes, "framing": framing}


def write_table(name: str, into: Path) -> tuple[list[str], list[str]]:
    out = [f"### {name}", ""]
    acc = []
    for run in WRITE_RUNS:
        rows, w = write_rows(into / run)
        total = sum(w["writes"].values())
        out += [
            f"#### `{run}`: {total:.3f} s of writes",
            "",
            "| Step | File | Bytes | s | GB/s | The next start |",
            "|---|---|---|---|---|---|",
        ]
        for r in rows:
            sec = r["s"]
            rate = f"{r['bytes'] / sec * 1e-9:.2f}" if sec else ""
            cell = "" if sec is None else f"{sec:.3f}"
            out.append(
                f"| {r['step']} | `{r['file']}` | {r['bytes']:,} | {cell} | {rate} "
                f"| {readers(r['file'])} |"
            )
        for step, f in w["framing"].items():
            out.append(
                f"| {step} | its first file and the write's framing (no mtime "
                f"before it) | | {f:.3f} | | |"
            )
        skip = [
            r
            for r in rows
            if r["step"] == "nevpt2_response"
            and r["file"] not in READERS
            and r["s"] is not None
        ]
        skip_s = sum(r["s"] for r in skip)
        skip_b = sum(r["bytes"] for r in skip)
        resp = w["writes"].get("nevpt2_response", 0.0)
        out += [
            "",
            f"The response's unread files: {len(skip)}, {skip_b:,} bytes, "
            f"{skip_s:.3f} s of `{run}`'s {resp:.3f} s "
            "response write.",
            "",
        ]
        framing = sum(w["framing"].values())
        state = "PASS" if framing <= WRITE_BAR_S else "FAIL"
        acc.append(
            f"- {name} `{run}`: the file rows sum to the writes' {total:.3f} s "
            f"within {framing:.3f} s (bar {WRITE_BAR_S} s): {state}"
        )
        cites = [readers(r["file"]) for r in rows]
        bad = sum("FAIL" in c for c in cites)
        acc.append(
            f"- {name} `{run}`: every file marked read or unread by a cited "
            f"line, {len(cites) - bad} of {len(cites)} citations hold: "
            + ("PASS" if not bad else "FAIL")
        )
    return out, acc


def bulk_rewrite(run: Path) -> list[str]:
    """Each Λ file of `run` written again beside itself in one `write()`,
    then renamed and removed: the bound a bulk writer reaches against
    `fb_io::npy::write_npy`'s value-at-a-time loop, on the same disk."""
    out = [
        f"A bulk re-write of `{run.name}`'s Λ files (`ledger.py write --bulk`: "
        "the bytes in one `write()`, then a rename), beside the binary's:",
        "",
        "| File | Bytes | Bulk s | Bulk GB/s |",
        "|---|---|---|---|",
    ]
    for name in ("nevpt2_hpq_adjoint_lambda.npy", "nevpt2_adjoint_lambda.npy"):
        raw = (run / name).read_bytes()
        tmp, to = run / f"{name}.bulk.tmp", run / f"{name}.bulk"
        began = time.perf_counter()
        with tmp.open("wb") as f:
            f.write(raw)
        tmp.rename(to)
        sec = time.perf_counter() - began
        to.unlink()
        out.append(
            f"| `{name}` | {len(raw):,} | {sec:.3f} | {len(raw) / sec * 1e-9:.2f} |"
        )
        del raw
    return [*out, ""]


def cmd_write(args: argparse.Namespace) -> None:
    out = [WRITE_HEADER, ""]
    printed, fails = [], False
    for _, name, into in SYSTEMS:
        if not all((into / n / "timing.json").exists() for n in WRITE_RUNS):
            out += [f"### {name}", "", "Not run: `runs/` holds no `step` of it.", ""]
            printed.append(f"{name}: not run")
            continue
        body, acc = write_table(name, into)
        if args.bulk:
            body += bulk_rewrite(into / "step")
        out += [*body, "Acceptance (`ledger.py write`'s check):", "", *acc, ""]
        printed += [name, *acc]
        fails |= any("FAIL" in line for line in acc)
    (HERE / "write.md").write_text("\n".join(out))
    print("\n".join(printed))
    if fails:
        sys.exit(1)


WRITE_HEADER = """# The carried step's writes, a row a file

Written by `ledger.py write` from `runs/`: of `previous` (cold) and `step`
(carried), each run's files a step writes, in write order. A file's
seconds are its mtime less its step's file before it, so each row is that
file's own write as the binary's writer made it (`fb_io::npy::write_npy`,
a device array's download before it); a step's first file has no mtime
before it and is in its step's framing row, the step's `write`
(`timing.json`) less its files' span. The last column is whether the next
step's `[nevpt2_response] start = "input"` or `[casscf] start = "input"`
reads the file from its `input`, at the cited line; an unread array's
in-memory reader on the carried path (`gradient`, `nac`, `df_gradient`
read the `Output`, never the file) is named beside it. A row's seconds
are good to the clock's tick, 1 ms here.

#5411's runs: one H100 PCIe 80GB behind an x86 host, the card's lock held,
the release binary at 391cff945, one run each."""


# ---------------------------------------------------------------- rhs.md

# The right-hand sides (redundancy.md's stage "The right-hand sides"): the
# state's and h_PQ's four scopes under the Lagrangian, each a root of the
# table, its owner's word before it.
RHS_RUNS = ("cold", "step")
RHS = [
    (owner, base + (scope,))
    for owner, base in (("the state's", L), ("h_PQ's", HPQ))
    for scope in ("orbital source", "z^c", "z^c adjoint", "right-hand side")
]
# What each scope is, by its name: a J/K pass, a device contraction, a host
# loop or a copy. A trace scope times the host: a copy's waits hold the
# device's work enqueued before it.
KIND = {
    "D, Λ back-transformed against B": "a host loop: `EriManager::lambda`, "
    "the J/K call's shape, whose host stages each aux batch's rows of Λ's "
    "slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its "
    "gathers and two gemms enqueued behind them",
    "Λ's columns down": "a copy",
    "Λ's slab staged, a host loop": "a host loop: each aux batch's rows of "
    "every (r, l) column of the slab, (Q, r, l) to (r, Q, l) in the pinned "
    "staging (#5878)",
    "B's packed rows staged, a host copy": "a host copy: a batch's rows of B "
    "that are not resident, into the pinned staging (#5878)",
    "uploads": "copies enqueued: the slab's rows and B's (#5878)",
    "waits": "the ring's syncs: the tables, each batch's uploads behind the "
    "batch before, and Λ down (#5878)",
    "D up, X and A": "a copy, two gemms and a permute",
    "z^c": "a copy down and up, z^c's multipliers on the host",
    "γ and D": "the roots' γ, a copy down and up, D on the host",
    "B's rows gathered, a host loop": "a host loop",
    "B's rows up": "a copy",
    "the batch's contractions": "a device contraction, enqueued",
    "Λ^Φ onto Λ's rows": "a device contraction, enqueued",
    "Λ^Φ down": "a copy, the batch's contractions' device time in its waits",
    "Λ^Φ scattered onto Λ's host rows, a host loop": "a host loop",
    "𝒲 and Φ down, the sigma's operator": "a copy, the operator on the host",
    "y^c": "a sigma, a device contraction",
    **{
        k: "the J/K pass"
        for k in (
            "broadcast",
            "contract",
            "rows of B",
            "half-transform",
            "shared half-transform",
            "J",
            "K",
            "reduce",
            "transform",
        )
    },
}


def rhs_rows(st: dict) -> tuple[list[dict], float, float]:
    """One run's rows: every scope under each root (a root with none is a
    row itself), its own time; the roots' total, and what no row covers."""
    rows, total, covered = [], 0.0, 0.0
    for owner, path in RHS:
        root = node(st, path)
        if root is None:
            continue
        total += root["total"] * NS
        label = (f"{owner} {path[-1]}",)
        if not root.get("scopes"):
            rows.append(
                {
                    "path": label,
                    "calls": root["count"],
                    "own": root["total"] * NS,
                    "total": root["total"] * NS,
                    "waits": root["blocked"] * NS,
                }
            )
            continue
        for row in walk_rows(root):
            rows.append({**row, "path": label + row["path"]})
    covered = sum(r["own"] for r in rows)
    return rows, total, total - covered


def rhs_table(name: str, into: Path) -> tuple[list[str], dict]:
    runs = [into / n for n in RHS_RUNS]
    steps = [{s["name"]: s for s in load(r)["steps"]}["nevpt2_response"] for r in runs]
    got = [rhs_rows(st) for st in steps]
    per = [{r["path"]: r for r in g[0]} for g in got]
    paths = list(per[0]) + [p for p in per[1] if p not in per[0]]
    none = {"calls": 0, "own": 0.0, "total": 0.0, "waits": 0.0}
    lines = [f"### {name}", ""]
    head = "| Row (own time) | What it is |"
    for n in RHS_RUNS:
        head += f" `{n}` calls | `{n}` s | `{n}` waits s |"
    lines += [head, "|---|---|" + "---|---|---|" * len(RHS_RUNS)]
    for p in paths:
        cells = [per[j].get(p, none) for j in range(len(runs))]
        lines.append(
            f"| {' › '.join(p)} | {KIND.get(p[-1], '')} |"
            + "".join(
                f" {c['calls']} | {c['own']:.3f} | {c['waits']:.3f} |" for c in cells
            )
        )
    lines.append(
        "| rest: the roots' own, no scope under them | |"
        + "".join(f" | {g[2]:.3f} | |" for g in got)
    )
    lines.append(
        "| **The right-hand sides** | |"
        + "".join(
            f" {sum(node(st, p)['count'] for _, p in RHS if node(st, p))} | "
            f"**{g[1]:.3f}** | |"
            for st, g in zip(steps, got, strict=True)
        )
    )
    lines.append("")
    step = RHS_RUNS.index("step")
    lead = sorted(got[step][0], key=lambda r: r["own"])[::-1][:3]
    lines.append("The three rows that lead in the step, what each is:")
    lines.append("")
    for r in lead:
        lines.append(
            f"- {' › '.join(r['path'])}: {r['own']:.3f} s, {r['waits']:.3f} s "
            f"of it waits, over {r['calls']} calls. {KIND.get(r['path'][-1], '')}."
        )
    lines.append("")
    checks = {
        "rest": [g[2] for g in got],
        "totals": [g[1] for g in got],
        "energies": [qd_energies(r) for r in runs],
    }
    return lines, checks


# The leading row and its four scopes inside `gpu_lambda` (#5878): what
# the rest of it is, and the two levers' floors over the bytes the staging
# loop moves. A lever cannot move the slab's bytes faster than the host
# copies them contiguously (HOST_COPY_GBS, one thread, measured on this box
# beside the run, rhs.md says how) or the link carries them (PCIE_GBS, the
# card's Gen5 x16 nominal, so a floor).
BACK = "D, Λ back-transformed against B"
SPLIT = (
    "Λ's slab staged, a host loop",
    "B's packed rows staged, a host copy",
    "uploads",
    "waits",
)
HOST_COPY_GBS = 9.25
PCIE_GBS = 64.0


def split_lines(name: str, into: Path) -> list[str]:
    run = into / "step"
    st = {s["name"]: s for s in load(run)["steps"]}["nevpt2_response"]
    c = counts_of(run, into / "step.log")
    nmo = c["core"] + c["act"] + c["virt"]
    lines = [f"### {name}: the leading row, split", ""]
    for owner, base in (("the state's", L), ("h_PQ's", HPQ)):
        source = node(st, base + ("orbital source",))
        back = node(st, base + ("orbital source", BACK))
        if back is None:
            continue
        kids = {k["name"]: k for k in back.get("scopes", [])}
        if SPLIT[0] not in kids:
            lines += [f"{owner}: this run's binary has no #5878 scopes.", ""]
            continue
        rest = back["total"] - sum(k["total"] for k in kids.values())
        rest_w = back["blocked"] - sum(k["blocked"] for k in kids.values())
        lines += [
            f"| {owner} `{BACK}` | calls | s | waits s |",
            "|---|---|---|---|",
            f"| the row | {back['count']} | **{back['total'] * NS:.3f}** "
            f"| {back['blocked'] * NS:.3f} |",
        ]
        for k in SPLIT:
            got = kids.get(k, {"count": 0, "total": 0, "blocked": 0})
            lines.append(
                f"| › {k} | {got['count']} | {got['total'] * NS:.3f} "
                f"| {got['blocked'] * NS:.3f} |"
            )
        lines.append(
            "| › rest: the gathers and gemms enqueued, the forks and joins, "
            f"Λ's sum into D | | {rest * NS:.3f} | {rest_w * NS:.3f} |"
        )
        # Every call stages its whole slab once over its batches, and an
        # orbital source's calls cover Λ's n_mo columns: n_aux n_mo² doubles.
        gb = source["count"] * c["aux"] * nmo * nmo * 8 / 1e9
        loop = kids.get(SPLIT[0], {"total": 0})["total"] * NS
        host, link = gb / HOST_COPY_GBS, gb / PCIE_GBS
        lines += [
            "",
            f"{owner} loop moves {source['count']} orbital sources × n_aux "
            f"{c['aux']} × n_mo² ({nmo}²) doubles, {gb:.2f} GB, at "
            f"{gb / loop:.2f} GB/s. Its floors: the host's contiguous copy at "
            f"{HOST_COPY_GBS:.2f} GB/s, {host:.3f} s, and the link at "
            f"{PCIE_GBS:.0f} GB/s, {link:.3f} s. Of the loop's {loop:.3f} s, the "
            f"transpose on the device takes at most {loop - max(host, link):.3f} s "
            f"off on this host Λ and {loop - link:.3f} s on a pinned or device Λ; "
            f"the blocked transpose at most {loop - host:.3f} s.",
            "",
        ]
    return lines


def rhs_acceptance(checks: dict, reference: list[list[float]]) -> list[str]:
    lines = []
    for j, n in enumerate(RHS_RUNS):
        r = checks["rest"][j]
        verdict = "pass" if abs(r) <= SUM_BAR_S else "FAIL"
        lines.append(
            f"- `{n}`: the named rows sum to the right-hand sides' "
            f"{checks['totals'][j]:.3f} s within {abs(r):.3f} s (the rest row), "
            f"against {SUM_BAR_S} s: {verdict}"
        )
    for j, n in enumerate(RHS_RUNS):
        got, want = checks["energies"][j], reference[j]
        de = max(abs(x - y) for x, y in zip(got, want, strict=True))
        verdict = "pass" if de <= ENERGY_BAR else "FAIL"
        lines.append(
            f"- `{n}`: QD energies {got} against redundancy.md's {want}: "
            f"max |ΔE| {de:.2e} hartree against {ENERGY_BAR:.0e}: {verdict}"
        )
    return lines


def cmd_rhs(args: argparse.Namespace) -> None:
    if args.system:
        workstation().cmd_page("rhs", args)
        return
    out = [RHS_HEADER, ""]
    fails, printed = False, []
    for system, name, into in SYSTEMS:
        if not all((into / n / "timing.json").exists() for n in RHS_RUNS):
            out += [f"### {name}", "", "Not run: `runs/` holds no step of it.", ""]
            printed.append(f"{name}: not run")
            fails |= system == "decapentaene"
            continue
        body, checks = rhs_table(name, into)
        acc = rhs_acceptance(checks, redundancy_energies(name))
        out += [*body, "Acceptance (`ledger.py rhs`' check):", "", *acc, ""]
        out += split_lines(name, into)
        printed += [name, *acc]
        fails |= any("FAIL" in line for line in acc)
    (HERE / "rhs.md").write_text("\n".join(out))
    print("\n".join(printed))
    if fails:
        sys.exit(1)


RHS_HEADER = """# The right-hand sides, inside

Written by `ledger.py rhs` from `runs/` (`README.md` says how they were
run): the inside of `redundancy.md`'s stage "The right-hand sides", each
state's and h_PQ's `orbital source`, `z^c`, `z^c adjoint` and `right-hand
side` under `nevpt2_response › lagrangian` (h_PQ's under `h_PQ
lagrangian`), for the carried step (`step`) and `cold`. One row a scope
under them, at its own time (its total less its children's), the scope's
path written down to it; a root with no scope under it (`z^c`) is a row
whole. "rest:" is the roots' own time, which no row covers. Waits are the
host's time blocked in a sync inside the row, its own. The scopes under
`orbital source` and `z^c adjoint` are `trace` scopes (#5412); the J/K
pass's under `right-hand side` are the J/K call's own. A trace scope times
the host, so a device contraction's row is its enqueue, and its device
time lands in the next copy's waits.

#6010's runs: one H100 PCIe 80GB behind an x86 host, the card's lock held
and no build or other job on the box, the release binary at 5f4ac8b14 +
`scopes_5410.patch`, one run each of the path's `earlier`, `previous`,
`step` and `cold` (`baseline_6010.json`, redundancy.md's x86 column), the
load average 1.46 at its start and 1.02 at its end. That commit holds
#5412's scopes and #5878's four `trace` scopes inside `gpu_lambda`
(`integrals/gpu/src/df_eri/lambda.rs`).
redundancy.md's 12.7 s for L-RSB's step is #4986's GH200's, and the
acceptance applies its form, the rows summing to the total within the rest
row's 1 s, to this card's total.

The row that scales with `[nevpt2] tile_mib` is `orbital source › D, Λ
back-transformed against B`. On a host Λ, each `EriManager::lambda` call
takes `tile_mib` of Λ's columns (`adjoint::rows(tile_bytes, n_aux n_mo,
n_mo)`). The ERI buffer then holds fewer aux rows a batch beside the
wider slab, and the host's staging loop reads every column's run of those
rows, so a wider tile means more batches and shorter contiguous runs over
the same bytes. #4896 measured that row 2.2–2.6× slower at 512 MiB and up
than at 256.

## The leading row, split (#5878)

Each system's last section splits `D, Λ back-transformed against B` into
its four scopes inside `gpu_lambda`, from the `step` run: the slab's
staging loop, B's packed rows' copy (none on a manager whose rows are all
resident), the uploads enqueued and the ring's waits; the rest is the
gathers and gemms enqueued and the call's own outside the GPU's pass.
The bytes are the staging loop's: every call stages its whole slab once
over its batches. The floors are the levers': the host's contiguous copy
is one thread's memcpy of a 256 MiB tile on this box, 9.25 GB/s
(median of seven, beside the run, the load average 1.6), and the link the
card's Gen5 x16 nominal 64 GB/s.

The two levers, bounded, not built:

- **The transpose on the device after a contiguous upload.** A call's slab
  is one contiguous run of Λ (`tile_mib` of its columns), so it goes up
  whole and each batch's (Q, r, l) to (r, Q, l) is a device permute,
  which at the card's bandwidth is hundredths of a second. On the host Λ
  the carried step has, the slab still crosses pageable memory into the
  pinned staging, so the row's floor is the contiguous copy's; on a
  pinned or device Λ (#5413) it is the link's. It needs the slab's
  `tile_mib` on the card beside the ERI buffer's batch.
- **A blocked transpose on the host.** The same loop in tiles of (r, Q),
  so the writes, now one a page at n_r's stride, stay in cache. It reads
  and writes the same bytes, so its floor is the contiguous copy's too,
  and its reads stay runs of a batch's rows at n_aux's stride: the floor
  is a bound it can only approach. It needs no device room.

The spread #5412 saw (that row 9.9 to 25.0 s over five runs) is the
staging loop's: in #6010's run the loop is 95 % of the row and every other
piece together is under 0.7 s, so a swing of seconds can lie nowhere else.
What swings the loop (siblings' memory traffic, the pages Λ lies on) one
run does not say."""


# ---------------------------------------------------------------- the solves

# #6014: the Z-vectors' and the CASSCF step's time, inside. The three
# totals, each a scope whose children scopes_6014.patch adds (on top of
# scopes_5410.patch): (label, fb step, path).
SOLVES = (
    ("The Lagrangian's Z-vector", "nevpt2_response", L + ("Z-vector",)),
    ("h_PQ's Z-vector", "nevpt2_response", HPQ + ("Z-vector",)),
    ("The CASSCF's `step`", "casscf", ("loop", "step")),
)
SOLVE_RUNS = ("cold", "step")
SOLVES_PATCH = HERE / "scopes_6014.patch"
# The J/K call's own scopes: a node of one of these names is the J/K pass,
# its whole subtree.
JK_SCOPES = ("broadcast", "contract", "reduce")
# Acceptance (#6014): the named rows cover each total within 5 % (the
# total's own time, no scope under it, at most 5 % of it), and the scopes
# move the run's total by less than 2 %, measured as their cost: n, the
# closes of scopes_6014.patch's scopes in the run (timing.json's counts),
# times t, one `trace` scope's open and close (`scope_cost.patch`'s test,
# in a step whose tree already holds 256 rows, more than either run's
# largest step), under 2 % of the run's steps' runs. The two-run form, the
# totals against #6010's, cannot resolve 2 %: one row no scope here
# touches, Λ's staging loop, swings 10 to 25 s run to run (#5412, #5878).
# It is printed beside, not checked.
COVER_SHARE = 0.05
MOVE_SHARE = 0.02
SCOPE_COST_NS = 340.2  # scope_cost.patch: the median of 201 batches of 10,000
NEW_SCOPES = (
    "H̃ product",
    "H's product",
    "columns down",
    "derivative maps",
    "derivative sigmas",
    "overlaps read",
    "CI solve",
    "δ assembled",
    "RDMs",
    "adjoint maps",
    "responses up",
    "H̃'s coupled product",
    "H₀ sigmas",
    "preconditioner",
    "probe column",
    "w, the CI rows' solve",
    "the columns' solve",
    "H's subspaces",
    "H̃'s setup",
    "TRAH",
)
# A stage row whose seconds moved by more than this against #6010's is
# printed in the two-run comparison.
MOVED_ROW_S = 0.4
# Each scope's cause, the solves' table's grouping of the "outside the J/K
# pass, not waiting" column, and each cause's lever (solves.md).
CAUSES = {
    "derivative maps": "host maps",
    "adjoint maps": "host maps",
    "H₀ sigmas": "CI solves",
    "CI solve": "CI solves",
    "w, the CI rows' solve": "CI solves",
    "derivative sigmas": "derivative sigmas",
    "RDMs": "RDMs and their read",
    "H's product": "H's own product",
    "H's subspaces": "H's own product",
    "columns down": "reads and uploads",
    "overlaps read": "reads and uploads",
    "responses up": "reads and uploads",
    "δ assembled": "δ and the outer solves",
    "the columns' solve": "δ and the outer solves",
    "probe column": "δ and the outer solves",
    "preconditioner": "δ and the outer solves",
    "TRAH": "δ and the outer solves",
    "H̃ product": "δ and the outer solves",
    "H̃'s coupled product": "δ and the outer solves",
    "H̃'s setup": "H̃'s setup",
}
REST_CAUSE = "no scope"


def solve_rows(root: dict) -> tuple[dict, float, float]:
    """Under one total's node: each scope name's (calls, own s, own waits s,
    parents), the J/K pass's (s, waits s) and the root's own (s, waits s)."""
    rows: dict[str, list] = {}
    jk = [0.0, 0.0]

    def visit(node: dict, parent: str) -> None:
        for c in node.get("scopes", []):
            if c["name"] in JK_SCOPES:
                jk[0] += c["total"] * NS
                jk[1] += c["blocked"] * NS
                continue
            kids = c.get("scopes", [])
            own = (c["total"] - sum(k["total"] for k in kids)) * NS
            waits = (c["blocked"] - sum(k["blocked"] for k in kids)) * NS
            r = rows.setdefault(c["name"], [0, 0.0, 0.0, []])
            r[0] += c["count"]
            r[1] += own
            r[2] += waits
            if parent not in r[3]:
                r[3].append(parent)
            visit(c, c["name"])

    visit(root, "")
    kids = root.get("scopes", [])
    rest = (
        (root["total"] - sum(k["total"] for k in kids)) * NS,
        (root["blocked"] - sum(k["blocked"] for k in kids)) * NS,
    )
    return rows, tuple(jk), rest


def scope_closes(t: dict) -> int:
    """The closes of scopes_6014.patch's scopes over a run's steps."""

    def count(n: dict) -> int:
        return sum(
            (c["count"] if c["name"] in NEW_SCOPES else 0) + count(c)
            for c in n.get("scopes", [])
        )

    return sum(count(s) for s in t["steps"])


def moved_rows(was: dict, now: dict) -> str:
    """The stage rows whose seconds moved by over MOVED_ROW_S, was → now."""
    got = []
    for (label, _, _), (_, a), (_, b) in zip(
        ROWS, measure(was), measure(now), strict=True
    ):
        if abs(b - a) > MOVED_ROW_S:
            got.append(f"{label or 'its row above'} {a:.2f} → {b:.2f} s")
    return "; ".join(got) + "."


def solves_table(into: Path) -> tuple[list[str], list[str], dict]:
    out: list[str] = []
    acc: list[str] = []
    split: dict[str, dict[str, float]] = {}
    base = json.loads(X86.read_text())["systems"]["lrsb"]
    for n in SOLVE_RUNS:
        t = load(into / n)
        steps = {s["name"]: s for s in t["steps"]}
        summary = [
            "| | Total s | In the J/K pass s | Outside it, waiting s "
            "| Outside it, not waiting s | No scope s |",
            "|---|---|---|---|---|---|",
        ]
        detail: list[str] = []
        for label, step, path in SOLVES:
            root = node(steps[step], path)
            rows, jk, rest = solve_rows(root)
            total, blocked = root["total"] * NS, root["blocked"] * NS
            outside = total - jk[0]
            wait = blocked - jk[1]
            summary.append(
                f"| {label} | {total:.1f} | {jk[0]:.1f} | {wait:.1f} "
                f"| {outside - wait:.1f} | {rest[0]:.2f} |"
            )
            detail += [
                f"#### {label}, `{n}`",
                "",
                "| Scope | Under | Calls | Own s | Waits s | Not waiting s | Cause |",
                "|---|---|---|---|---|---|---|",
                f"| the J/K pass ({', '.join(JK_SCOPES)}) | | | {jk[0]:.2f} "
                f"| {jk[1]:.2f} | {jk[0] - jk[1]:.2f} | J/K |",
            ]
            cut = split.setdefault(f"{label}, `{n}`", {})
            for name, (calls, own, waits, parents) in sorted(
                rows.items(), key=lambda kv: -kv[1][1]
            ):
                cause = CAUSES.get(name, "?")
                under = ", ".join(p or "the total" for p in parents)
                detail.append(
                    f"| {name} | {under} | {calls} | {own:.2f} | {waits:.2f} "
                    f"| {own - waits:.2f} | {cause} |"
                )
                cut[cause] = cut.get(cause, 0.0) + own - waits
            detail += [
                f"| rest: {label}, no scope | | | {rest[0]:.2f} | {rest[1]:.2f} "
                f"| {rest[0] - rest[1]:.2f} | {REST_CAUSE} |",
                "",
            ]
            cut[REST_CAUSE] = cut.get(REST_CAUSE, 0.0) + rest[0] - rest[1]
            share = rest[0] / total
            verdict = "PASS" if share <= COVER_SHARE else "FAIL"
            acc.append(
                f"- `{n}`, {label}: the named rows cover {total - rest[0]:.2f} of "
                f"{total:.2f} s, no scope {rest[0]:.2f} s ({share:.1%}) against "
                f"{COVER_SHARE:.0%}: {verdict}"
            )
        runs_s, _, execute = run_totals(t)
        was, _, was_execute = run_totals(base[n]["timing"])
        closes = scope_closes(t)
        cost = closes * SCOPE_COST_NS * NS
        verdict = "PASS" if cost < MOVE_SHARE * runs_s else "FAIL"
        acc.append(
            f"- `{n}`: the scopes' cost n × t = {closes} × {SCOPE_COST_NS:.0f} ns = "
            f"{cost * 1e3:.2f} ms, {cost / runs_s:.4%} of the steps' runs "
            f"{runs_s:.1f} s, against {MOVE_SHARE:.0%}: {verdict}"
        )
        moved = (runs_s - was) / was
        acc.append(
            f"- `{n}`, not checked: the steps' runs {runs_s:.1f} s against #6010's "
            f"{was:.1f} s ({moved:+.1%}; `execute` {execute:.1f} s against "
            f"{was_execute:.1f} s). The two-run form fails 2 %; the rows that "
            f"moved over {MOVED_ROW_S} s: " + moved_rows(base[n]["timing"], t)
        )
        out += [f"### `{n}`", "", *summary, "", *detail]
    return out, acc, split


def cause_table(split: dict) -> list[str]:
    causes: list[str] = []
    for cut in split.values():
        for c in cut:
            if c not in causes:
                causes.append(c)
    heads = list(split)
    out = [
        "| Cause | " + " | ".join(heads) + " |",
        "|---|" + "---|" * len(heads),
    ]
    order = sorted(causes, key=lambda c: -sum(split[h].get(c, 0.0) for h in heads))
    for c in order:
        out.append(
            f"| {c} | "
            + " | ".join(f"{split[h].get(c, 0.0):.2f}" for h in heads)
            + " |"
        )
    out.append(
        "| Sum | " + " | ".join(f"{sum(split[h].values()):.2f}" for h in heads) + " |"
    )
    return out


def thread_lines(into: Path) -> list[str]:
    """The by-thread sampler's windows (threads.py), when the run kept it:
    each run's Z-vector and CASSCF step windows summed, wall against the
    logging thread's CPU and the other threads'."""
    import threads  # noqa: PLC0415 (beside this script; only this command reads it)

    samples_path = into / "threads.jsonl"
    if not samples_path.exists():
        return ["No by-thread samples: `runs/lrsb/threads.jsonl` is missing.", ""]
    samples = [json.loads(x) for x in samples_path.read_text().splitlines()]
    out = [
        "| Run | Windows | Wall s | Logging thread's CPU s | Its share running "
        "| Other threads' CPU s |",
        "|---|---|---|---|---|---|",
    ]
    for n in SOLVE_RUNS:
        log = into / f"{n}.log"
        main_tid = None
        for line in log.read_text().splitlines():
            if "zvector.rs" in line and (s := threads.stamp(line)):
                main_tid = s[1]
                break
        per: dict[str, list[float]] = {}
        for label, a, b in threads.windows(log):
            kind = label.split(",")[0]
            inside = [s for s in samples if a <= s["t"] <= b]
            if len(inside) < 2:
                continue
            first, last = inside[0], inside[-1]
            cpu0 = {r[0]: r[3] + r[4] for r in first["threads"]}
            mine = others = 0.0
            for r in last["threads"]:
                cpu = (r[3] + r[4] - cpu0.get(r[0], r[3] + r[4])) / threads.TICK
                if r[0] == main_tid:
                    mine += cpu
                else:
                    others += cpu
            running = sum(
                1
                for s in inside
                for q in s["threads"]
                if q[0] == main_tid and q[2] == "R"
            )
            got = per.setdefault(kind, [0, 0.0, 0.0, 0.0, 0])
            got[0] += 1
            got[1] += last["t"] - first["t"]
            got[2] += mine
            got[3] += others
            got[4] += running
            got.append(len(inside))
        for kind, (count, wall, mine, others, running, *lens) in per.items():
            out.append(
                f"| `{n}` | {kind} ×{count} | {wall:.1f} | {mine:.1f} "
                f"| {running / sum(lens):.0%} | {others:.1f} |"
            )
    return [*out, ""]


def cmd_solves(args: argparse.Namespace) -> None:
    if args.system:
        workstation().cmd_page("solves", args)
        return
    into = RUNS / "lrsb"
    if not all((into / n / "timing.json").exists() for n in SOLVE_RUNS):
        sys.exit(f"{into}: no cold and step runs")
    body, acc, split = solves_table(into)
    out = [
        SOLVES_HEADER.format(
            patch=SOLVES_PATCH.name,
            sha=hashlib.sha256(SOLVES_PATCH.read_bytes()).hexdigest()[:12],
        ),
        "",
        "## The not-waiting column, by cause",
        "",
        "Each total's seconds outside the J/K pass and outside every sync, "
        "grouped by the cause each scope is given (`CAUSES` in `ledger.py`).",
        "",
        *cause_table(split),
        "",
        SOLVES_LEVERS,
        "",
        "## The CPU's side, by thread",
        "",
        SOLVES_THREADS,
        "",
        *thread_lines(into),
        "## Each total, inside",
        "",
        *body,
        "## Acceptance",
        "",
        "`ledger.py solves`' check:",
        "",
        *acc,
        "",
    ]
    (HERE / "solves.md").write_text("\n".join(out))
    print("\n".join(acc))
    if any("FAIL" in line for line in acc):
        sys.exit(1)


SOLVES_HEADER = """# The solves' host time, named

Written by `ledger.py solves` from `runs/lrsb/` (#6014): the inside of
three totals of L-RSB's `cold` and carried `step`, the Lagrangian's
Z-vector (`nevpt2_response › lagrangian › Z-vector`, the two states'
calls), h_PQ's (`… › h_PQ lagrangian › Z-vector`) and the CASSCF's
Newton steps (`casscf › loop › step`). #5410's x86 `cold` left 41.9 s of
them outside the J/K pass and outside every sync with no scope over it.

`{patch}` (sha256 `{sha}…`) adds `trace` scopes alone over each piece of
H̃'s product (`RelaxedHessian::apply` and `apply_coupled_with`,
`mcscf/gpu/src/relaxed_hessian.rs`): H's own product, the columns' read,
the derivative map `Integrals::derivative` and its sigmas, the overlaps'
read, the CI response's solve (and the H₀ sigmas inside its `pcg`), δ's
assembly, the RDMs and their read, the adjoint map `Integrals::adjoint`
and the responses' upload; over the block solve's preconditioner, probe
column, w solve and columns' solve (`mcscf/gpu/src/zvector.rs`); and over
the CASSCF step's H subspaces, H̃'s setup and TRAH (`mcscf/gpu/src/solve.rs`).
It is applied on top of `scopes_5410.patch`, as #6010's binary was, and
neither is committed to a crate.

One run each of `cold` and `step` (`run --only cold,step --lrsb …`), at
91ae47a86 + both patches, on one H100 PCIe 80GB behind #6010's x86 host,
under the card's lock with no build or other job on the box (the box
lock's load average 1.42 at the start and 1.83 at the end), the path's
`earlier` and `previous` #6010's. Between 5f4ac8b14 (#6010's) and
91ae47a86 the crates changed only `df_cubic`, which the step does not
run. Each row is a scope's own time (its total less its children's),
summed over every place it opens, its waits the host's time blocked in a
sync inside it (`sync_meter`'s, `Stream::sync` and `Event::sync`). The
J/K pass is every `broadcast`, `contract` and `reduce` under the total,
whole."""

SOLVES_LEVERS = """**The host maps are the column.** `Integrals::derivative` and
`Integrals::adjoint`, each once a nonzero column of every product of H̃,
on the step's one thread, are 36.7 s of `cold`'s 39.9 s and 17.6 s of
`step`'s 19.1 s. A call is 144 ms (`adjoint`) and 55 ms (`derivative`) on
this host, against #6009's 160 and 36–41 ms on a 2.1 GHz container: the
same loops, the adjoint's reads m and m² doubles apart over 324 MB
arrays. Their waits are 0: it is the host's own time.

Every cause over 1 s, with its lever:

- **The host maps** (`derivative`, `adjoint`): 36.70 s in `cold`, 17.61
  s in `step`. Lever: #6009, both maps in memory order, measured 200 → 39
  ms a product on another CPU. At this host's calls, about 27 s off
  `cold` and 13 s off `step` (p), at #6009's ratios per map.
- **The CI response's `pcg`** (its own work and its H₀ sigmas enqueued):
  2.78 s in `cold`, 1.16 s in `step`. Lever: none. It is 0.4 ms of host
  a call of its operator, over 7,178 calls in `cold`; the solve's 21.8 s
  of waits on its reads is the waiting column's, not this one.

Every other cause is under 0.3 s in each total: the RDMs' and the
columns' reads and the responses' upload, H's product outside its J/K
pass, the derivative sigmas' integrals' upload, δ's assembly and the
outer solves' own work. The time no scope covers is at most 0.04 s.

No new leader over 3 s: the leader is #6009's, which the issue named, so
no prototype issue is filed."""

SOLVES_THREADS = """`perf` cannot sample on this box: no `perf` binary is installed,
`kernel.perf_event_paranoid` is 4, and there is no root. In its place
`threads.py record` read each `free-breakfast` thread's
`/proc/<pid>/task/<tid>/stat` every 20 ms beside the same two runs: it
reads another process's files, so it interrupts nothing in the run. Its
windows are the debug log's: a Z-vector from its solve's first line to
its "the Z-vector: N products" line, a CASSCF macro step its line's own
`step <s> s` back from it.

The logging thread (the step's own) is on the CPU in every sample of
every window, and every other thread together is under 0.1 s. So the
syncs spin rather than sleep, and no worker thread is busy beside the
step: the host time is one thread's. Without stacks the sampler cannot
split that thread's spin from its compute; the scopes above do."""


def walk(node: dict, depth: int = 0, out=None) -> list[str]:
    """The scope tree as indented lines: name, count, total ms."""
    out = [] if out is None else out
    for child in node.get("scopes", []):
        out.append(
            f"{'  ' * depth}{child['name']}  x{child['count']}  "
            f"{child['total'] * 1e-6:.1f} ms"
        )
        walk(child, depth + 1, out)
    return out


def cmd_tree(args: argparse.Namespace) -> None:
    timing = load(Path(args.run))
    for s in timing["steps"]:
        print(f"{s['name']}  run {s['run'] * 1e-6:.1f} ms  loaded {s['loaded']}")
        for line in walk(s, 1):
            print(line)


def workstation():
    """The stand-ins' half (#7110), which imports this module."""
    import workstation as w  # noqa: PLC0415 (beside this script, a cycle at the top)

    return w


def cmd_exec(args: argparse.Namespace) -> None:
    code = workstation().exec_one(
        args.commit, args.card, Path(args.binary), Path(args.config), Path(args.log)
    )
    sys.exit(code)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run the path, the step and its two references")
    run.add_argument(
        "--binary",
        help="default target/release/free-breakfast, or with --system the "
        "card's target/<card>/release/free-breakfast",
    )
    run.add_argument("--system", choices=STAND_INS, help="a workstation stand-in")
    run.add_argument("--card", choices=("cuda", "hip"), default="cuda")
    run.add_argument("--cap", type=int, help="with --system: device_cap_mib")
    run.add_argument(
        "--commit", help="with --system: the binary's commit (default this checkout's)"
    )
    run.add_argument("--lrsb", help="L-RSB's inputs, .temp/nevpt2/rsb/sim/")
    run.add_argument(
        "--only", help="the path's runs to make, comma-separated (default every one)"
    )
    run.set_defaults(func=cmd_run)
    tab = sub.add_parser("table", help="write redundancy.md from runs/")
    tab.add_argument(
        "--x86",
        metavar="DIR",
        help="write baseline_6010.json from DIR's `cold` and `step` runs first (#6010)",
    )
    tab.add_argument("--commit", help="with --x86: the runs' binary's commit")
    tab.add_argument(
        "--gh200",
        metavar="DIR",
        help="write baseline_5936.json from DIR's `cold` runs first (#5936)",
    )
    tab.set_defaults(func=cmd_table)
    walks = sub.add_parser("walks", help="write walks.md from runs/")
    walks.set_defaults(func=cmd_walks)
    write = sub.add_parser("write", help="write write.md from runs/")
    write.add_argument(
        "--bulk", action="store_true", help="time a bulk re-write of each Λ file"
    )
    write.set_defaults(func=cmd_write)
    rhs = sub.add_parser("rhs", help="write rhs.md from runs/")
    rhs.set_defaults(func=cmd_rhs)
    solves = sub.add_parser("solves", help="write solves.md from runs/lrsb/")
    solves.set_defaults(func=cmd_solves)
    tree = sub.add_parser("tree", help="print a run's scope tree")
    tree.add_argument("run")
    tree.set_defaults(func=cmd_tree)
    for page in (tab, walks, rhs, solves):
        page.add_argument(
            "--system",
            choices=STAND_INS,
            help="a workstation stand-in: its section of the workstation's page",
        )
    plans = sub.add_parser("plans", help="full L-RSB's step planned on both cards")
    plans.add_argument("--lrsb", required=True, help="L-RSB's inputs")
    plans.add_argument(
        "--card", choices=("cuda", "hip"), help="plan on this card alone"
    )
    plans.set_defaults(func=lambda a: workstation().cmd_plans(a))
    one = sub.add_parser("exec", help="one run, the lock held (run --system's own)")
    for name in ("commit", "card", "binary", "config", "log"):
        one.add_argument(name)
    one.set_defaults(func=cmd_exec)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
