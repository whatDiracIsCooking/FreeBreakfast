"""The carried step on the workstation's stand-ins (#7110), milestone 146's
harness: `ledger.py`'s `run`, `table`, `walks`, `rhs` and `solves` with
`--system <name>`, and its `plans`.

A system is a converged run at x0 and a carried step at x1; its path is
`ledger.path_configs`' (`earlier`, `previous`, `step`, `cold`, and `coupled`
when `--only` names it). Its CUDA runs are in `runs/<system>/`, another
card's in `runs/<system>/<card>/`, and each run leaves beside its log a
`<run>.meta.json`: the commit, the card, the box's load and the device's
sampled peak. Every run takes the card's lock itself, one run a hold, with
a pause between two holds (YIELD_S) so another session's waiter gets it. Never
wrap `run --system` or `plans` in `with_gpu_card`: it would wait on itself.

An importer needs `SYSTEMS`, `configs`, `run_config` and `Run`. Standard
library only.
"""

from __future__ import annotations

import array
import json
import math
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import ledger
from ledger import HERE, NS, ROOT

RUNS = HERE / "runs"
PATH = ("earlier", "previous", "step", "cold")
CARDS = {"cuda": "RTX 3080", "hip": "gfx1200"}
SYSTEMS = {
    "decapentaene": "Decapentaene SA2-CAS(10,10)",
    "lrsb-cas10": "The L-RSB geometry at SA2-CAS(10,10)",
    "lrsb-cas8": "The L-RSB geometry at SA2-CAS(8,8)",
    "psb3": "PSB3 SA3-CAS(6,6), QD states 0 and 1",
}
HOST_THREADS = 6  # this box is shared; ledger.py's own runs take 8
SAMPLE_S = 0.1
# Between two holds of the card: longer than the waiters' poll
# (GPU_POLL_SECONDS, devtools/config.sh, 5 s), or the next run retakes the
# lock before another session sees it free.
YIELD_S = 1.5 * float(os.environ.get("GPU_POLL_SECONDS", "5")) + 1
# `[resources] device_cap_mib` a system's runs on a card take without `--cap`: the
# 3080's default cap is the free memory less 4 GiB, under what the L-RSB
# geometry's plans hold.
CAPS = {("lrsb-cas10", "cuda"): 8000, ("lrsb-cas8", "cuda"): 8000}


# ---------------------------------------------------------------- the runs


def run_dir(system: str, card: str = "cuda") -> Path:
    into = RUNS / system
    return into if card == "cuda" else into / card


def binary_of(card: str) -> Path:
    return ROOT / "target" / card / "release" / "fbf"


def read_fortran(path: Path) -> tuple[list[int], array.array]:
    """A float64 Fortran-order .npy: its shape and its values, file order."""
    raw = path.read_bytes()
    at = 10 + int.from_bytes(raw[8:10], "little")
    head = raw[10:at].decode()
    if "'<f8'" not in head or "'fortran_order': True" not in head:
        sys.exit(f"{path}: not a Fortran-order float64 array: {head}")
    shape = re.search(r"'shape': \(([^)]*)\)", head).group(1)
    return [int(n) for n in shape.split(",") if n.strip()], array.array("d", raw[at:])


def write_fortran(path: Path, shape: tuple[int, ...], values: array.array) -> None:
    head = f"{{'descr': '<f8', 'fortran_order': True, 'shape': {shape}, }}"
    head += " " * (-(len(head) + 11) % 64) + "\n"
    path.write_bytes(
        b"\x93NUMPY\x01\x00"
        + len(head).to_bytes(2, "little")
        + head.encode()
        + values.tobytes()
    )


def eigh(a: list[list[float]]) -> tuple[list[float], list[list[float]]]:
    """A small symmetric matrix's eigenvalues, largest first, and its
    eigenvectors v[k], by cyclic Jacobi."""
    n = len(a)
    a = [row[:] for row in a]
    v = [[float(i == j) for j in range(n)] for i in range(n)]
    for _ in range(60):
        if max(abs(a[i][j]) for i in range(n) for j in range(i)) < 1e-14:
            break
        for p in range(n):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-300:
                    continue
                t = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
                c, s = math.cos(t), math.sin(t)
                for k in range(n):
                    x, y = a[k][p], a[k][q]
                    a[k][p], a[k][q] = c * x - s * y, s * x + c * y
                for k in range(n):
                    x, y = a[p][k], a[q][k]
                    a[p][k], a[q][k] = c * x - s * y, s * x + c * y
                for k in range(n):
                    x, y = v[p][k], v[q][k]
                    v[p][k], v[q][k] = c * x - s * y, s * x + c * y
    order = sorted(range(n), key=lambda k: -a[k][k])
    return [a[k][k] for k in order], [v[k] for k in order]


def smaller_start(full: Path, ncas: int, into: Path) -> None:
    """A CAS(ncas, ncas) start from the converged CAS(12,12) run in `full`:
    its active orbitals turned to the state-averaged 1-RDM's natural
    orbitals, largest occupation first, so the frontier `ncas` are the most
    fractional; and as the two roots' CI guess, the closed-shell determinant
    and the singlet HOMO to LUMO single."""
    record = json.loads((full / "casscf.json").read_text())
    n_core, n_act = record["n_core"], record["ncas"]
    # casscf_rdm1.npy is nroots x ncas x ncas; each root's is symmetric.
    gamma = ledger.read_npy(full / "casscf_rdm1.npy")
    roots, size = len(gamma) // n_act**2, n_act**2
    mean = [
        [
            sum(gamma[r * size + i * n_act + j] for r in range(roots)) / roots
            for j in range(n_act)
        ]
        for i in range(n_act)
    ]
    occupations, vectors = eigh(mean)
    (rows, _), c = read_fortran(full / "casscf_orbitals.npy")
    old = [c[(n_core + k) * rows : (n_core + k + 1) * rows] for k in range(n_act)]
    for k, v in enumerate(vectors):
        c[(n_core + k) * rows : (n_core + k + 1) * rows] = array.array(
            "d", (sum(v[j] * old[j][i] for j in range(n_act)) for i in range(rows))
        )
    into.mkdir(parents=True, exist_ok=True)
    write_fortran(into / "casscf_orbitals.npy", (rows, rows), c)
    # Strings are in order of their bits' value: 0 is the lowest orbitals
    # filled, 1 its highest electron moved up by one.
    m = math.comb(ncas, ncas // 2)
    ci = array.array("d", bytes(8 * m * m * 2))
    ci[0] = 1.0
    ci[m * m + 1] = ci[m * m + m] = math.sqrt(0.5)
    write_fortran(into / "casscf_ci.npy", (m * m, 2), ci)
    (into / "start.json").write_text(
        json.dumps({"from": str(full), "occupations": occupations}, indent=1) + "\n"
    )


def carried_tables() -> dict:
    """The solver settings and requests of ../step_tolerances/carried_step.toml."""
    c = tomllib.loads(ledger.CARRIED.read_text())
    return {k: c[k] for k in ("gradient", "nac", "nevpt2_response")} | {
        "casscf": {k: c["casscf"][k] for k in ("conv_tol", "response_tolerance")}
    }


def definition(system: str, lrsb: str | None) -> dict:
    """A system: its converged run's config and the start it needs, its
    step's config, x0 and x1."""
    if system == "decapentaene":
        return {
            "converged": tomllib.loads((HERE / "converged.toml").read_text()),
            "step": tomllib.loads((HERE / "step.toml").read_text()),
            "x0": ROOT / "tests" / "data" / "decapentaene.xyz",
            "x1": HERE / "moved.xyz",
        }
    if system == "psb3":
        geoms = HERE.parent / "invariant_nevpt2" / "systems" / "psb3_meci" / "geoms"
        return {
            "converged": tomllib.loads((HERE / "psb3_converged.toml").read_text()),
            "step": tomllib.loads((HERE / "psb3_step.toml").read_text()),
            "x0": geoms / "close0.xyz",
            "x1": geoms / "close1.xyz",
        }
    if not lrsb:
        sys.exit(f"--system {system} needs --lrsb DIR, .temp/nevpt2/rsb/sim/")
    sim = Path(lrsb).resolve()
    cas = system.removeprefix("lrsb-")
    probe = tomllib.loads((sim / "261213" / "probe" / f"{cas}_energy.toml").read_text())
    converged = {k: v for k, v in probe.items() if k != "nevpt2"}
    converged["casscf"] = {**probe["casscf"], "start": "input"}
    carried = carried_tables()
    step = {k: v for k, v in probe.items() if k != "scf"} | {
        k: carried[k] for k in ("gradient", "nac", "nevpt2_response")
    }
    step["casscf"] = {
        k: v for k, v in converged["casscf"].items() if k != "write"
    } | carried["casscf"]
    return {
        "converged": converged,
        "step": step,
        "x0": sim / "261213" / "LRSB_S1_trans.xyz",
        "x1": sim / "md_step" / "lrsb_md.xyz",
        "start": (sim / "261213" / "02_energy" / "out", probe["casscf"]["ncas"]),
    }


def configs(
    system: str,
    lrsb: str | None,
    into: Path,
    cap: int | None = None,
    card: str = "cuda",
) -> list[tuple[str, dict]]:
    """The converged run's config and the path's, in run order, each output
    under `into`. `cap` is every run's `[resources] device_cap_mib`, the
    system's in CAPS when None."""
    cap = cap or CAPS.get((system, card))
    into.mkdir(parents=True, exist_ok=True)
    d = definition(system, lrsb)
    first = d["converged"]
    first["output"] = str(into / "converged")
    first["molecule"]["xyz"] = str(d["x0"])
    if "start" in d:
        full, ncas = d["start"]
        if not (into / "start" / "start.json").exists():
            smaller_start(full, ncas, into / "start")
        first["input"] = str(into / "start")
    out = [
        ("converged", first),
        *ledger.path_configs(d["step"], into / "converged", d["x0"], d["x1"], into),
    ]
    for _, c in out:
        r = c.setdefault("resources", {})
        r["host_compute_threads"] = HOST_THREADS
        if cap:
            r["device_cap_mib"] = cap
    return out


def vram_mib(card: str) -> int:
    """The card's memory in use, MiB, the desktop's included."""
    if card == "cuda":
        q = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        return int(subprocess.check_output(q, text=True).split()[0])
    # The discrete AMD card is the one with the most VRAM.
    cards = Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")
    whole = max(cards, key=lambda p: int(p.read_text()))
    return int((whole.parent / "mem_info_vram_used").read_text()) >> 20


def locked_call(card: str, command: list[str], **kwargs):
    """`subprocess.run` of `command` under the card's lock, YIELD_S after
    this directory's last hold of the same card, so a waiter gets it
    between. The last hold's end is a file's mtime: two invocations of
    ledger.py in a row pause between them too."""
    released = RUNS / f".released-{card}"
    if released.exists():
        left = released.stat().st_mtime + YIELD_S - time.time()
        time.sleep(min(max(left, 0.0), YIELD_S))
    try:
        return subprocess.run(locked(card, command), cwd=ROOT, check=False, **kwargs)
    finally:
        RUNS.mkdir(exist_ok=True)
        released.touch()


def locked(card: str, command: list[str]) -> list[str]:
    inner = f". devtools/lib.sh && with_gpu_card {card} {shlex.join(command)}"
    return ["bash", "-c", inner]


def head() -> str:
    """This checkout's commit."""
    ask = ["git", "-C", str(ROOT), "rev-parse", "--short=9", "HEAD"]
    return subprocess.check_output(ask, text=True).strip()


def run_config(
    card: str, binary: Path, config: Path, log: Path, commit: str | None = None
) -> None:
    """One run of `config` under the card's lock, its log and its
    `.meta.json` beside it; exits when it fails. `commit` is the binary's,
    the checkout's when None."""
    print(f"running {config} -> {log}", flush=True)
    me = [sys.executable, str(HERE / "ledger.py"), "exec", commit or head(), card]
    code = locked_call(card, [*me, str(binary), str(config), str(log)]).returncode
    if code != 0:
        sys.exit(f"{config} failed ({code}); see {log}")


def exec_one(commit: str, card: str, binary: Path, config: Path, log: Path) -> int:
    """`run_config`'s inside, the lock held: the run, and its memory
    sampled every SAMPLE_S."""
    base = peak = vram_mib(card)
    load, began = os.getloadavg(), time.time()
    done = threading.Event()

    def sample() -> None:
        nonlocal peak
        while not done.wait(SAMPLE_S):
            peak = max(peak, vram_mib(card))

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        with log.open("w") as out:
            code = subprocess.call(
                [str(binary), str(config)], stdout=out, stderr=subprocess.STDOUT
            )
    finally:
        done.set()
        sampler.join()
    meta = {
        "card": CARDS[card],
        "commit": commit,
        "binary": str(binary),
        "began": began,
        "seconds": time.time() - began,
        "exit": code,
        "load_start": load[0],
        "load_end": os.getloadavg()[0],
        "vram_before_mib": base,
        "vram_peak_mib": peak,
    }
    log.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return code


def cmd_run(args) -> None:
    into = run_dir(args.system, args.card)
    binary = Path(args.binary).resolve() if args.binary else binary_of(args.card)
    only = {"converged", *(args.only.split(",") if args.only else PATH)}
    for name, config in configs(args.system, args.lrsb, into, args.cap, args.card):
        if name not in only:
            continue
        if (into / name / "timing.json").exists():
            print(f"{into / name} is in runs/ already: not run again")
            continue
        path = into / f"{name}.toml"
        path.write_text(
            ledger.toml_text(config, f"# {name} of {args.system}: written by ledger.py")
        )
        run_config(args.card, binary, path, into / f"{name}.log", args.commit)


# ---------------------------------------------------------------- reading

# What the pages are written from: a system's rows a card, as its runs gave
# them, so a card's column outlives its runs/.
RECORD = HERE / "workstation.json"
PAGES = {
    "table": HERE / "workstation.md",
    "walks": HERE / "workstation_walks.md",
    "rhs": HERE / "workstation_rhs.md",
    "solves": HERE / "workstation_solves.md",
}
READ = ("cold", "step")
SIGMAS = re.compile(r"sigmas (\d+) in the solves \+ (\d+) for")
USED = re.compile(r"^cap used +(\S+ \S+)", re.M)
CLAIM = re.compile(
    r"remainder device 0: (\w+), (\w+) takes (\d+) of (\d+) units(?: of (\d+) bytes)?"
    r"[^,]*, (.+)"
)
TOTAL = re.compile(r"^total +(\S+ \S+)", re.M)


class Run:
    """One finished run: its timing, its log and the counts they hold."""

    def __init__(self, into: Path, name: str):
        self.name, self.dir, self.log = name, into / name, into / f"{name}.log"
        self.timing = ledger.load(self.dir)
        self.meta = json.loads((into / f"{name}.meta.json").read_text())
        self.steps = {s["name"]: s for s in self.timing["steps"]}
        self.runs_s = sum(s["run"] for s in self.timing["steps"]) * NS

    def counts(self) -> dict:
        """The counts and the headline seconds, by the summary's keys. A
        launch is not among them: no layer of the binary counts one."""
        casscf = json.loads((self.dir / "casscf.json").read_text())
        probe, products = ledger.zvector_calls(self.log)
        sigmas = {"macro": 0, "Z-vector": 0}
        for line in self.log.read_text().splitlines():
            if m := SIGMAS.search(line):
                where = "Z-vector" if "the Z-vector:" in line else "macro"
                sigmas[where] += int(m.group(1)) + int(m.group(2))
        tops = [c for s in self.timing["steps"] for c in s.get("scopes", [])]
        budget = (self.dir / "budget.txt").read_text()
        return {
            "runs_s": self.runs_s,
            "execute_s": self.timing["execute"] * NS,
            "write_s": sum(s["write"] for s in self.timing["steps"]) * NS,
            "blocked_s": sum(c["blocked"] for c in tops) * NS,
            "syncs": sum(c["syncs"] for c in tops),
            "jk_total": sum(count(s, "contract") for s in self.timing["steps"]),
            "macro": casscf["macro_iterations"],
            "jk": casscf["jk_passes"],
            "hessian": casscf["hessian_products"],
            "casscf_sigmas": sigmas["macro"],
            "z_sigmas": sigmas["Z-vector"],
            "probe": probe,
            "products": products,
            "planned": TOTAL.search(budget).group(1),
            "cap": USED.search(budget).group(1),
            "claims": [
                [rank, int(got), int(most), size]
                for rank, _, got, most, _, size in CLAIM.findall(budget)
            ],
            **{
                k: self.meta[k]
                for k in ("commit", "load_start", "vram_before_mib", "vram_peak_mib")
            },
        }


def count(scope: dict, name: str) -> int:
    """The closes of every scope `name` under `scope`."""
    return sum(
        (c["count"] if c["name"] == name else 0) + count(c, name)
        for c in scope.get("scopes", [])
    )


def stage_rows(run: Run) -> list:
    """The ledger's stages: [label, calls, s, blocked s]."""
    total = ledger.measure(run.timing)
    waits = ledger.measure_by(run.timing, "blocked")
    return [
        [label, per[0][0], per[0][1], per[1][1]]
        for label, per in ledger.merged([total, waits])
    ]


def walk_page_rows(run: Run) -> list:
    root = ledger.node(run.steps["nevpt2_response"], ledger.WALKS)
    rows = [
        [
            " › ".join((*r["path"][:-1], ledger.OWN.get(r["path"][-1], r["path"][-1]))),
            r["calls"],
            r["own"],
            r["waits"],
        ]
        for r in ledger.walk_rows(root)
    ]
    rest = root["total"] * NS - sum(r[2] for r in rows)
    return [*rows, ["rest: no scope", 1, rest, 0.0]]


def rhs_page_rows(run: Run) -> list:
    rows, _, rest = ledger.rhs_rows(run.steps["nevpt2_response"])
    out = [[" › ".join(r["path"]), r["calls"], r["own"], r["waits"]] for r in rows]
    return [*out, ["rest: no scope", 1, rest, 0.0]]


def solves_page_rows(run: Run) -> list:
    out = []
    for label, step, path in ledger.SOLVES:
        root = ledger.node(run.steps[step], path)
        rows, jk, rest = ledger.solve_rows(root)
        passes = sum(count(root, n) for n in ("contract",))
        out.append([f"{label} › the J/K pass", passes, *jk])
        out += [[f"{label} › {n}", r[0], r[1], r[2]] for n, r in rows.items()]
        out.append([f"{label} › no scope", 1, *rest])
    return out


ROWS_OF = {
    "table": stage_rows,
    "walks": walk_page_rows,
    "rhs": rhs_page_rows,
    "solves": solves_page_rows,
}


def checks(runs: list[Run]) -> list[str]:
    """`ledger.acceptance`'s lines over the runs: the rows' sums, the pass's
    split, and the step against `cold`."""
    got: dict = {k: [] for k in ("gaps", "pass_rest", "pass")}
    for r in runs:
        rest = sum(row[2] for row in stage_rows(r) if row[0].startswith("rest:"))
        split = ledger.pass_split(r.timing)
        got["gaps"].append(abs(rest))
        got["pass_rest"].append(split["rest"])
        got["pass"].append(split["total"])
    got["energies"] = [ledger.qd_energies(r.dir) for r in runs]
    got["gradients"] = [ledger.read_npy(r.dir / "gradient.npy") for r in runs]
    got["couplings"] = [ledger.read_npy(r.dir / "nac.npy") for r in runs]
    return ledger.acceptance(got, tuple(r.name for r in runs))


def across(system: str) -> list[str]:
    """The gfx1200's `cold` and `step` against the 3080's same run: the
    gradients and the coupling at `ledger.acceptance`'s bars (#7115)."""
    lines = []
    for n in READ:
        a, b = (run_dir(system, card) / n for card in ("cuda", "hip"))
        de = ledger.largest_delta(ledger.qd_energies(a), ledger.qd_energies(b))
        dg = ledger.largest_delta(
            *(ledger.read_npy(r / "gradient.npy") for r in (a, b))
        )
        d0, d = (ledger.read_npy(r / "nac.npy") for r in (a, b))
        sign = 1.0 if sum(x * y for x, y in zip(d, d0, strict=True)) >= 0 else -1.0
        dd = ledger.largest_delta([sign * x for x in d], d0) / max(map(abs, d0))
        ok = dg <= ledger.GRADIENT_BAR and dd <= ledger.COUPLING_BAR
        lines.append(
            f"- `{n}`, gfx1200 against RTX 3080: max |Δg| {dg:.2e} hartree/bohr "
            f"against {ledger.GRADIENT_BAR:.0e}, the coupling's largest |Δ| "
            f"{dd:.2e} of its largest component against {ledger.COUPLING_BAR:.0e}"
            f"; max |ΔE| {de:.2e} hartree, not gated: {'pass' if ok else 'FAIL'}"
        )
    return lines


# ---------------------------------------------------------------- the pages


def put(page: Path, key: str, lines: list[str]) -> None:
    """The page's block `key`, between its two markers, replaced; appended
    where the page has none. The prose outside the blocks is by hand."""
    first, last = f"<!-- ledger.py: {key} -->", f"<!-- end: {key} -->"
    text = page.read_text() if page.exists() else ""
    block = "\n".join([first, "", *lines, "", last])
    if first in text:
        a, b = text.index(first), text.index(last) + len(last)
        text = text[:a] + block + text[b:]
    else:
        text = text.rstrip("\n") + ("\n\n" if text else "") + block + "\n"
    page.write_text(text)


def rows_table(cards: dict, share: bool) -> list[str]:
    """Rows down, a card's `cold` and `step` across: calls, seconds and the
    seconds blocked in a sync; with `share`, the step's share of its runs."""
    head, rule = "| Row |", "|---|"
    for card in cards:
        for n in READ:
            head += f" {CARDS[card]} `{n}` calls | s | blocked s |"
            rule += "---:|---:|---:|"
        head += " share |" if share else ""
        rule += "---:|" if share else ""
    labels: list[str] = []
    per = {}
    for card, runs in cards.items():
        for n in READ:
            per[card, n] = {r[0]: r[1:] for r in runs[n]}
            labels += [r[0] for r in runs[n] if r[0] not in labels]
    lines, sums = [head, rule], "| **Sum** |"
    for label in labels:
        line = f"| {label} |"
        for card in cards:
            whole = sum(r[1] for r in per[card, "step"].values())
            for n in READ:
                calls, s, w = per[card, n].get(label, (0, 0.0, 0.0))
                line += f" {calls} | {s:.3f} | {w:.3f} |" if calls else " | | |"
            if share:
                s = per[card, "step"].get(label, (0, 0.0))[1]
                line += f" {100 * s / whole:.1f} % |"
        lines.append(line)
    for card in cards:
        for n in READ:
            s, w = (sum(r[k] for r in per[card, n].values()) for k in (1, 2))
            sums += f" | **{s:.3f}** | **{w:.3f}** |"
        sums += " |" if share else ""
    return [*lines, sums]


SUMMARY = (
    ("The steps' runs, s", lambda c: f"{c['runs_s']:.2f}"),
    ("`execute`, s", lambda c: f"{c['execute_s']:.2f}"),
    ("Blocked in a sync, s", lambda c: f"{c['blocked_s']:.2f}"),
    (
        "Device peak, planned (the plan's total) of the cap",
        lambda c: f"{c['planned']} of {c['cap']}",
    ),
    (
        "Device peak, sampled, MiB (in use before the run)",
        lambda c: f"{c['vram_peak_mib']} ({c['vram_before_mib']})",
    ),
    ("CASSCF macro iterations", lambda c: str(c["macro"])),
    ("CASSCF orbital Hessian products", lambda c: str(c["hessian"])),
    ("CASSCF J/K calls", lambda c: str(c["jk"])),
    ("CASSCF sigmas in its CI-response solves", lambda c: str(c["casscf_sigmas"])),
    (
        "Z-vector products, state 0, state 1, h_PQ (probe)",
        lambda c: ", ".join(map(str, c["products"])) + f" ({c['probe']})",
    ),
    ("Z-vector sigmas in its CI-response solves", lambda c: str(c["z_sigmas"])),
    ("J/K passes, the whole run", lambda c: str(c["jk_total"])),
    ("Syncs, the whole run", lambda c: str(c["syncs"])),
    ("Load average at the start", lambda c: f"{c['load_start']:.1f}"),
    (
        "Claims granted, of the units asked",
        lambda c: "<br>".join(f"`{r}` {g} of {m}, {b}" for r, g, m, b in c["claims"]),
    ),
    ("Commit", lambda c: f"`{c['commit']}`"),
)


def summary(record: dict) -> list[str]:
    """Every system's `step`, a column a system and card."""
    cols = [
        (f"{SYSTEMS[s]}, {CARDS[card]}", got["counts"]["step"])
        for s in SYSTEMS
        for card, got in record.get(s, {}).items()
        if "counts" in got
    ]
    lines = [
        "| `step` | " + " | ".join(name for name, _ in cols) + " |",
        "|---|" + "---:|" * len(cols),
    ]
    for label, cell in SUMMARY:
        lines.append(f"| {label} | " + " | ".join(cell(c) for _, c in cols) + " |")
    return lines


def record_text(record: dict) -> str:
    """workstation.json's text, one row a line, so a card's column is a
    readable diff."""
    text = json.dumps(record, indent=1, ensure_ascii=False)
    text = re.sub(
        r"\[\s+(\"[^\"]*\"),\s+([-\d.e]+),\s+([-\d.e]+),\s+([-\d.e]+|\"[^\"]*\")\s+\]",
        r"[\1, \2, \3, \4]",
        text,
    )
    return text + "\n"


def cmd_page(page: str, args) -> None:
    """`table`, `walks`, `rhs` or `solves` of one system: every card whose
    `cold` and `step` are in runs/ is read into workstation.json, and the
    page's section written from it. `table` exits 1 on a failed line."""
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    mine = record.setdefault(args.system, {})
    for card in CARDS:
        into = run_dir(args.system, card)
        if not all((into / n / "timing.json").exists() for n in READ):
            continue
        runs = [Run(into, n) for n in READ]
        got = mine.setdefault(card, {})
        got[page] = {
            r.name: [
                [label, calls, round(s, 4), round(w, 4)]
                for label, calls, s, w in ROWS_OF[page](r)
            ]
            for r in runs
        }
        if page == "table":
            got["counts"] = {r.name: r.counts() for r in runs}
            got["acceptance"] = checks(runs)
    both = [run_dir(args.system, c) / n for c in CARDS for n in READ]
    if page == "table" and all((r / "timing.json").exists() for r in both):
        mine["hip"]["acceptance"] += across(args.system)
    cards = {c: mine[c][page] for c in CARDS if page in mine.get(c, {})}
    if not cards:
        sys.exit(f"{args.system}: no `cold` and `step` in {run_dir(args.system)}")
    RECORD.write_text(record_text(record))
    lines = [f"### {SYSTEMS[args.system]}", "", *rows_table(cards, page == "table")]
    failed = False
    if page == "table":
        for card in cards:
            accepted = mine[card]["acceptance"]
            lines += ["", f"Acceptance, {CARDS[card]}:", "", *accepted]
            failed |= any("FAIL" in line for line in accepted)
            print("\n".join([f"{SYSTEMS[args.system]}, {CARDS[card]}", *accepted]))
        put(PAGES[page], "summary", summary(record))
    put(PAGES[page], args.system, lines)
    if failed:
        sys.exit(1)


# ---------------------------------------------------------------- the plans

# Full L-RSB's step: (card, device_cap_mib or None for the default).
PLANS = (("cuda", None), ("cuda", 8000), ("hip", None), ("hip", 8000))


def plan_text(card: str, cap: int | None, source: dict, into: Path) -> str:
    """`--budget-only` of `source` on the card, under its lock. The text is
    a refusal's where the plan is refused."""
    config = json.loads(json.dumps(source))
    if cap:
        config.setdefault("resources", {})["device_cap_mib"] = cap
    name = f"{card}-{cap or 'default'}"
    path = into / f"{name}.toml"
    path.write_text(ledger.toml_text(config, f"# {name}: written by ledger.py plans"))
    run = locked_call(
        card,
        [str(binary_of(card)), str(path), "--budget-only"],
        capture_output=True,
        text=True,
    )
    text = run.stdout + run.stderr
    (into / f"{name}.txt").write_text(text)
    if "memory budget:" not in text:
        sys.exit(f"{name}: no plan ({run.returncode}): {text[-2000:]}")
    return text


def plan_lines(texts: list[tuple[str, int | None, str]]) -> list[str]:
    """The plans' two tables: the verdict and the totals, then each ranked
    claim's grant. A refused plan's grants are the table's all the same."""
    names = [f"{CARDS[c]}, {cap or 'default'}" for c, cap, _ in texts]

    def cell(text: str, label: str) -> str:
        m = re.search(rf"^{re.escape(label)} {{2,}}(\S+(?: [KMGT]?i?B)?)", text, re.M)
        return m.group(1) if m else ""

    verdicts = [re.search(r"memory budget: (\w+)", t).group(1) for _, _, t in texts]
    lines = [
        "| Device 0 | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
        "| **The plan** | " + " | ".join(f"**{v}**" for v in verdicts) + " |",
    ]
    for label in (
        "outputs (sum)",
        "scratch (packed)",
        "blas workspace",
        "remainder",
        "total",
        "cap used",
    ):
        lines.append(
            f"| {label} | " + " | ".join(cell(t, label) for _, _, t in texts) + " |"
        )
    grants = [{m[0]: m[1:] for m in CLAIM.findall(t)} for _, _, t in texts]
    lines += [
        "",
        "| Claim, in rank order | Step | " + " | ".join(names) + " |",
        "|---|---|" + "---:|" * len(names),
    ]
    for rank in dict.fromkeys(r for g in grants for r in g):
        step = next(g[rank][0] for g in grants if rank in g)
        cells = [
            f"{g[rank][1]} of {g[rank][2]}, {g[rank][4]}" if rank in g else "none"
            for g in grants
        ]
        lines.append(f"| `{rank}` | {step} | " + " | ".join(cells) + " |")
    return lines


def cmd_plans(args) -> None:
    """Full L-RSB's `step` planned on each card at each cap. Its two earlier
    points are not run here: device_lambda/sizing.py's zero-filled stand-ins
    at the shapes setup names take their place, which no byte of the plan
    reads."""
    sys.path.insert(0, str(HERE.parent / "device_lambda"))
    import sizing

    if not args.lrsb:
        sys.exit("plans needs --lrsb DIR, .temp/nevpt2/rsb/sim/")
    into = RUNS / "plans"
    into.mkdir(parents=True, exist_ok=True)
    source = tomllib.loads(ledger.CARRIED.read_text())
    xyz = Path(args.lrsb).resolve() / "md_step" / "lrsb_md.xyz"
    source["molecule"]["xyz"] = str(xyz)
    source["input"] = str(into / "none")
    source["casscf"]["earlier_input"] = str(into / "none")
    source["resources"] = {"host_compute_threads": HOST_THREADS}
    (into / "source.toml").write_text(ledger.toml_text(source, "# plans' source"))
    sizing.plan(binary_of(args.card or "cuda"), into / "source.toml", into)
    staged = tomllib.loads((into / "config.toml").read_text())
    for card, cap in PLANS:
        if args.card in (None, card):
            plan_text(card, cap, staged, into)
    # Every plan on disk, the other card's of an earlier call among them.
    files = [(c, cap, into / f"{c}-{cap or 'default'}.txt") for c, cap in PLANS]
    texts = [(c, cap, f.read_text()) for c, cap, f in files if f.exists()]
    lines = plan_lines(texts)
    put(HERE / "workstation.md", "plans", lines)
    print("\n".join(lines))
