"""The carried step towards the CASSCF intersection (#7118): its counts and
its error at points of a line on which the CASSCF gap closes.

    gap.py scan  --system psb3        the CASSCF gap along the line
    gap.py plan  --system psb3        --budget-only of a point's step
    gap.py run   --system psb3 --space uniform --walk halving
    gap.py read                       every run in runs/ into gap.json
    gap.py page                       gap.json into tables.md

A geometry is x(s) = x_end + s (x_start - x_end), s = 1 at the line's start.
A walk is a list of points in run order; at each, `step` carries from the two
points before it. `halving` takes one walk of gaps falling by two; `fixed`
takes, at each gap, a walk of its own of three points one MD step apart.

`scan`, `plan` and `run` take the card's lock themselves, several short runs a
hold: never wrap them in with_gpu_card. A finished run is not run again, and
the first run that times out stops the whole call. numpy for `read`.

`--card cuda` runs `target/cuda`'s binary into `runs/<system>/cuda/`, each
walk's first CASSCF converged there again from the stored scan's, so every
state a run starts from is that card's. `STEP_GAP_HOLD_S=0` is one run a hold.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step_redundancy"))
import ledger  # noqa: E402 (the harness beside this directory)
import workstation as ws  # noqa: E402

ROOT = ledger.ROOT
RUNS = HERE / "runs"
POINTS = HERE / "points.json"
RECORD = HERE / "gap.json"
PLAIN = ("step", "carried", "fresh", "cold")
VARIANTS = (*PLAIN, "step_tight", "cold_tight")
FD_STEPS = [4e-5, 2e-5, 1e-5, 5e-6, 2.5e-6]  # bohr
TIGHT = 1e-9  # conv_tol_grad of the `_tight` runs
CARD = "hip"  # the card of the runs in runs/<system>/ itself
# A card's name in its runs' timing.json, as the pages label it.
LABELS = {"NVIDIA GH200 480GB": "GH200 480GB, 97.9 GiB, CUDA"}
FIRST_CARD = "RX 9060 XT (gfx1200), 16 GB, HIP"
SPACES = {"ss": "state_specific", "uniform": "uniform"}
# A hold ends before a run that would pass this; 0 is one run a hold.
HOLD_S = float(os.environ.get("STEP_GAP_HOLD_S", "1700"))
# The L-RSB geometry's MD step moves its fastest atom this far (#7110).
MD_STEP = 0.0263  # Angstrom
BOHR = 0.529177210903  # Angstrom
TIMEOUT = {"psb3": 150, "lrsb": 2700}
# The scan's point `cold` and a walk's first point start their CASSCF from, by
# the walk's last s: the line's start, but for the L-RSB geometry's 2.9 A line
# the scan's next point, so `cold` cannot fall into another solution on the way.
FAR = {"psb3": {}, "lrsb": {0.0: 0.1, 0.34: 0.4, 1.0: 0.85}}
PSB3 = HERE.parent / "invariant_nevpt2" / "systems" / "psb3_meci" / "geoms"


# ---------------------------------------------------------------- the points


def ends(system: str, lrsb: Path | None) -> tuple[Path, Path]:
    if system == "psb3":
        return PSB3 / "close0.xyz", PSB3 / "close5.xyz"
    return lrsb / "xyz" / "LRSB_S1_trans.xyz", lrsb / "xyz" / "LRSB_CI.xyz"


def write_point(system: str, lrsb: Path | None, s: float, into: Path) -> None:
    a, b = ends(system, lrsb)
    names, start = ledger.read_xyz(a)
    other, end = ledger.read_xyz(b)
    if names != other:
        sys.exit(f"{a} and {b} hold other atoms")
    out = [str(len(names)), f"{system}, s = {s!r} (gap.py)"]
    for n, p, q in zip(names, start, end, strict=True):
        xyz = " ".join(f"{v + s * (u - v):.12f}" for u, v in zip(p, q, strict=True))
        out.append(f"{n} {xyz}")
    into.write_text("\n".join(out) + "\n")


def md_ds(system: str, lrsb: Path | None) -> float:
    """The s of one MD step: the fastest atom moves MD_STEP."""
    a, b = (ledger.read_xyz(p)[1] for p in ends(system, lrsb))
    return MD_STEP / max(math.dist(p, q) for p, q in zip(a, b, strict=True))


# ---------------------------------------------------------------- the configs


def base(system: str, lrsb: Path | None) -> tuple[dict, dict]:
    """The CASSCF-only config and the carried step's, the harness's own."""
    if system == "psb3":
        d = ws.definition("psb3", None)
    else:
        d = ws.definition("lrsb-cas10", str(lrsb / "sim"))
        full, ncas = d["start"]
        if not (RUNS / system / "start" / "start.json").exists():
            ws.smaller_start(full, ncas, RUNS / system / "start")
        d["converged"]["input"] = str(RUNS / system / "start")
    for c in (d["converged"], d["step"]):
        c.setdefault("resources", {})["host_compute_threads"] = ws.HOST_THREADS
    return d["converged"], d["step"]


def variants(
    step: dict, space: str, xyz: Path, into: Path, before: list[Path], far: Path
) -> dict[str, dict]:
    """A point's configs. `before` is the walk's earlier `step` outputs, the
    last one first; `far` the CASSCF at the line's start, `cold`'s start."""
    c = copy.deepcopy(step)
    for key in ("input", "output"):
        c.pop(key, None)
    c = {"log_level": "debug", "sync_stages": True, **c}
    c["molecule"]["xyz"] = str(xyz)
    c["nevpt2"]["perturbers"] = SPACES[space]
    c["casscf"].pop("earlier_input", None)
    c["nevpt2_response"].pop("start", None)
    c["nevpt2_response"].pop("write", None)

    def made(name: str, source: Path) -> dict:
        return {"input": str(source), "output": str(into / name), **copy.deepcopy(c)}

    out = {"step": made("step", before[0] if before else far)}
    out["step"]["nevpt2_response"]["write"] = True
    if before:
        out["step"]["nevpt2_response"]["start"] = "input"
        out["fresh"] = made("fresh", before[0])
    if len(before) > 1:
        out["step"]["casscf"]["earlier_input"] = str(before[1])
        out["carried"] = made("carried", before[0])
        out["carried"]["nevpt2_response"]["start"] = "input"
    out["cold"] = made("cold", far)
    del out["cold"]["nevpt2_response"]
    out["cold"]["casscf"].pop("response_tolerance", None)
    # The two again with the CASSCF converged a hundred times further: which
    # of them the CASSCF's own stop moved. Only where --only names them.
    for v in ("step", "cold"):
        tight = copy.deepcopy(out[v]) | {"output": str(into / f"{v}_tight")}
        tight["casscf"]["conv_tol_grad"] = TIGHT
        out[f"{v}_tight"] = tight
    return out


# ---------------------------------------------------------------- running


def top(system: str, card: str) -> Path:
    """A system's runs on a card: the first card's in runs/<system>/."""
    return RUNS / system if card == CARD else RUNS / system / card


def name_card(job: dict) -> None:
    """The run's own name of its card into its `.meta.json`: the harness
    writes the workstation's name for the backend."""
    meta = Path(job["log"]).with_suffix(".meta.json")
    timing = Path(job["out"]) / "timing.json"
    if meta.exists() and timing.exists():
        got = json.loads(meta.read_text())
        got["card"] = ", ".join(json.loads(timing.read_text())["cards"])
        meta.write_text(json.dumps(got, indent=1) + "\n")


def held(command: list[str], card: str = CARD, **kwargs):
    """`command` under the card's lock, then a pause longer than a waiter's
    poll, so another session gets the card between two holds."""
    inner = f". devtools/lib.sh && with_gpu_card {card} {shlex.join(command)}"
    try:
        return subprocess.run(["bash", "-c", inner], cwd=ROOT, check=False, **kwargs)
    finally:
        time.sleep(ws.YIELD_S)


def done(job: dict) -> bool:
    return (Path(job["out"]) / "timing.json").exists() or Path(
        job["log"] + ".failed"
    ).exists()


def hold(jobs_file: Path) -> int:
    """Inside one hold: the jobs not done yet, in order, while the hold has
    time. 0 when none is left, 75 when some are, else the failure."""
    began, longest = time.time(), 0.0
    job_list = json.loads(jobs_file.read_text())
    for job in job_list:
        if done(job):
            continue
        if longest and time.time() - began + longest > HOLD_S:
            return 75
        t = time.time()
        lost = [d for d in job["needs"] if not (Path(d) / "timing.json").exists()]
        if lost:
            Path(job["log"] + ".failed").write_text(f"not run: needs {lost}\n")
            continue
        print(f"{job['log']}", flush=True)
        command = ["timeout", "-k", "30", str(job["timeout"]), sys.executable]
        command += [str(ws.HERE / "ledger.py"), "exec", ws.head(), job["card"]]
        command += [str(ws.binary_of(job["card"])), job["config"], job["log"]]
        code = subprocess.call(command)
        name_card(job)
        longest = max(longest, time.time() - t)
        if code in (124, 137):
            print(f"timed out after {job['timeout']} s: suspect the card")
            return 1
        if code == 3:  # the binary found no card: not the case's failure
            print("no device: suspect the card")
            return 1
        if code != 0:
            tail = Path(job["log"]).read_text().splitlines()[-6:]
            print("\n".join([f"exit {code}", *tail]), flush=True)
            Path(job["log"] + ".failed").write_text(f"exit {code}\n" + "\n".join(tail))
            if not job["may_fail"]:
                return 1
    return 0


def run_jobs(jobs: list[dict], name: str) -> None:
    file = RUNS / f"jobs-{name}.json"
    file.write_text(json.dumps(jobs, indent=1))
    while not all(done(j) for j in jobs):
        inside = [sys.executable, str(Path(__file__)), "hold", str(file)]
        code = held(inside, card=jobs[0]["card"]).returncode
        if code not in (0, 75):
            sys.exit(f"stopped ({code})")


def job(
    config: dict, into: Path, name: str, system: str, may_fail: bool, card: str = CARD
) -> dict:
    into.mkdir(parents=True, exist_ok=True)
    path = into / f"{name}.toml"
    path.write_text(ledger.toml_text(config, f"# {path.name}: written by gap.py"))
    needs = [config.get("input"), config["casscf"].get("earlier_input")]
    start = str(RUNS / system / "start")
    return {
        "config": str(path),
        "out": config["output"],
        "log": str(into / f"{name}.log"),
        "timeout": TIMEOUT[system],
        "needs": [n for n in needs if n and n != start],
        "may_fail": may_fail,
        "card": card,
    }


def cmd_scan(args) -> None:
    converged, _ = base(args.system, args.lrsb)
    into = top(args.system, args.card) / "scan"
    into.mkdir(parents=True, exist_ok=True)
    jobs, last = [], None
    for s in args.at:
        name = f"s{s:.8g}"
        write_point(args.system, args.lrsb, s, into / f"{name}.xyz")
        c = copy.deepcopy(converged)
        c["output"] = str(into / name)
        c["molecule"]["xyz"] = str(into / f"{name}.xyz")
        if last:
            c["input"] = str(last)
            c["casscf"]["start"] = "input"
        jobs.append(job(c, into, name, args.system, False, args.card))
        last = into / name
    run_jobs(jobs, "-".join((args.system, *tag(args.card), "scan")))
    for s in args.at:
        got = json.loads((into / f"s{s:.8g}" / "casscf.json").read_text())
        e = got["energies"]
        print(
            f"s {s:.8g}  gap {e[1] - e[0]:.4e}  E {e}  macro {got['macro_iterations']}"
        )


def tag(card: str) -> tuple[str, ...]:
    return () if card == CARD else (card,)


def far_here(converged: dict, system: str, card: str, name: str) -> dict:
    """The stored scan's CASSCF at point `name`, converged again on `card`."""
    stored = RUNS / system / "scan"
    c = copy.deepcopy(converged)
    c["input"] = str(stored / name)
    c["output"] = str(top(system, card) / "scan" / name)
    c["molecule"]["xyz"] = str(stored / f"{name}.xyz")
    c["casscf"]["start"] = "input"
    return job(c, top(system, card) / "scan", name, system, False, card)


def walks(system: str, walk: str, lrsb: Path | None) -> list[tuple[str, list[float]]]:
    """[(name, its s in run order)] from points.json: a halving walk is one
    list, a fixed walk three points for each of its s."""
    listed = json.loads(POINTS.read_text())[system][walk]
    if walk == "halving":
        return [("halving", listed)]
    ds = md_ds(system, lrsb)
    return [(f"fixed-{s:.6g}", [s + 2 * ds, s + ds, s]) for s in listed]


def cmd_run(args) -> None:
    converged, step = base(args.system, args.lrsb)
    here = top(args.system, args.card)
    jobs = []
    for name, points in walks(args.system, args.walk, args.lrsb):
        if args.end and points[-1] not in args.end:
            continue
        first = f"s{FAR[args.system].get(points[-1], 1.0):.8g}"
        far = here / "scan" / first
        if args.card != CARD and not any(j["out"] == str(far) for j in jobs):
            jobs.append(far_here(converged, args.system, args.card, first))
        before: list[Path] = []
        for k, s in enumerate(points):
            into = here / args.space / name / f"p{k:02d}"
            into.mkdir(parents=True, exist_ok=True)
            xyz = into / "point.xyz"
            write_point(args.system, args.lrsb, s, xyz)
            (into / "point.json").write_text(json.dumps({"s": s}))
            made = variants(step, args.space, xyz, into, before[:2], far)
            lead_in = args.walk == "fixed" and k < len(points) - 1
            for v, c in made.items():
                if (lead_in and v != "step") or v not in (args.only or PLAIN):
                    continue
                if args.at_points and k not in args.at_points:
                    continue
                jobs.append(job(c, into, v, args.system, True, args.card))
            before.insert(0, into / "step")
    run_jobs(
        jobs,
        "-".join(
            (
                args.system,
                *tag(args.card),
                args.space,
                args.walk,
                *(args.only or ()),
                *map(str, args.end or ()),
            )
        ),
    )


def cmd_plan(args) -> None:
    """`--budget-only` of a zero-started step in each space at s = 1."""
    _, step = base(args.system, args.lrsb)
    far = RUNS / args.system / "scan" / "s1"
    into = top(args.system, args.card) / "plan"
    into.mkdir(parents=True, exist_ok=True)
    write_point(args.system, args.lrsb, 1.0, into / "point.xyz")
    for space in SPACES:
        c = variants(step, space, into / "point.xyz", into, [], far)["step"]
        path = into / f"{space}.toml"
        path.write_text(ledger.toml_text(c, "# written by gap.py plan"))
        command = [str(ws.binary_of(args.card)), str(path), "--budget-only"]
        got = held(command, card=args.card, capture_output=True, text=True)
        text = got.stdout + got.stderr
        (into / f"{space}.txt").write_text(text)
        keep = ("memory budget", "total ", "cap used", "outputs (sum)", "scratch (p")
        print(
            space,
            *(x for x in text.splitlines() if any(k in x for k in keep)),
            sep="\n",
        )


def cmd_fd(args) -> None:
    """Central differences of the tight QD energies at one geometry of PSB3's
    halving walk, against the analytic gradients there: a set of its own on
    `--card`, from its own first CASSCF. The direction u is the one in which
    the gfx1200's state-specific `carried` gradient is furthest off its tight
    `cold`'s, and the state is that one's."""
    ss = RUNS / "psb3" / "ss" / "halving" / f"p{args.point:02d}"
    off = np.load(ss / "carried" / "gradient.npy")
    off = off - np.load(ss / "cold_tight" / "gradient.npy")
    state = int(np.argmax(np.abs(off).max(axis=(1, 2))))
    u = off[state] / np.linalg.norm(off[state])
    names, x = ledger.read_xyz(ss / "point.xyz")

    top = RUNS / f"fd-{args.card}"
    top.mkdir(exist_ok=True)
    converged, _ = base("psb3", None)
    converged["output"] = str(top / "converged")
    converged["molecule"]["xyz"] = str(ends("psb3", None)[0])
    jobs = [job(converged, top, "converged", "psb3", False, args.card)]
    moves = {k * h: f"d{k * h:+.3e}" for h in args.h for k in (-1, 1)} | {0.0: "d0"}
    for space, steps in (("ss", args.h), ("uniform", args.uniform)):
        into = top / space
        into.mkdir(exist_ok=True)
        cold = tomllib.loads((ss / "cold_tight.toml").read_text())
        cold["nevpt2"]["perturbers"] = SPACES[space]
        cold |= {"input": str(top / "converged"), "output": str(into / "tight")}
        jobs.append(job(cold, into, "tight", "psb3", False, args.card))
        for d, name in moves.items():
            if abs(d) not in (*steps, 0.0):
                continue
            rows = zip(names, np.array(x) + d * BOHR * u, strict=True)
            lines = [f"{n} " + " ".join(f"{v:.14f}" for v in r) for n, r in rows]
            xyz = into / f"{name}.xyz"
            head = [str(len(names)), f"{d} bohr along u"]
            xyz.write_text("\n".join([*head, *lines]) + "\n")
            c = copy.deepcopy(cold)
            for table in ("gradient", "nac"):
                c.pop(table)
            c |= {"input": str(into / "tight"), "output": str(into / name)}
            c["molecule"]["xyz"] = str(xyz)
            jobs.append(job(c, into, name, "psb3", False, args.card))
    run_jobs(jobs, f"fd-{args.card}")
    out = {"card": ws.CARDS[args.card], "state": state}
    for space, steps in (("ss", args.h), ("uniform", args.uniform)):
        into, rows = top / space, []
        for d in sorted(d for d in moves if abs(d) in (*steps, 0.0)):
            got = json.loads((into / moves[d] / "nevpt2.json").read_text())
            casscf = json.loads((into / moves[d] / "casscf.json").read_text())
            rows.append(
                {
                    "d": d,
                    "energy": got["quasi_degenerate"]["energies"][state],
                    "gradient_norm": casscf["gradient_norm"],
                    "root_gap": casscf["energies"][1] - casscf["energies"][0],
                    "dropped": [
                        sum(c["dropped"] for c in r["classes"]) for r in got["roots"]
                    ],
                }
            )
        energy = {r["d"]: r["energy"] for r in rows}
        tight = into / "tight"
        out[space] = {
            "analytic": float((np.load(tight / "gradient.npy")[state] * u).sum()),
            "energy_there": ledger.qd_energies(tight)[state],
            "slopes": [
                [h, (energy[h] - energy[-h]) / (2 * h)]
                for h in sorted(steps, reverse=True)
            ],
            "rows": rows,
        }
    (top / "fd.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- reading


FIRST = re.compile(
    r"CP-CASSCF's columns 0\.\.\d+, pass 0: column 0's unreduced residual (\S+) "
    r".* after 0 products"
)
STARTED = re.compile(r"\|g\| = \S+ from (\S+);")


def states_of(out: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """A run's MOs in the Loewdin basis, its CI vectors, H_eff's eigenvectors
    (a column a QD state) and its core count."""
    c = np.load(out / "casscf_orbitals.npy")
    w, v = np.linalg.eigh(c @ c.T)  # C C^T = S^-1
    c = (v / np.sqrt(w)) @ v.T @ c
    record = json.loads((out / "casscf.json").read_text())
    ci = np.load(out / "casscf_ci.npy")
    n = ci.shape[1]
    r = np.array(json.loads((out / "nac.json").read_text())["eigenvectors"])
    return c, ci, r.reshape(n, n).T, record["n_core"], record["ncas"]


def overlaps(a: Path, b: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """<root of a|root of b>, <QD reference state of a|of b> and the core
    block's |det|. Two geometries are compared by their orthogonalized AOs.
    The strings' overlaps are minors of the active orbitals', in the order of
    their bits' value (as `workstation.smaller_start`)."""
    (ca, va, ra, core, act), (cb, vb, rb, _, _) = states_of(a), states_of(b)
    u = ca.T @ cb
    frame = abs(np.linalg.det(u[:core, :core]))
    u = u[core : core + act, core : core + act]
    strings = sorted(
        itertools.combinations(range(act), act // 2),
        key=lambda s: sum(1 << i for i in s),
    )
    at = np.array(strings)
    m = np.linalg.det(u[at[:, None, :, None], at[None, :, None, :]])
    k = len(strings)
    left = va.T.reshape(-1, k, k)
    right = np.stack([m @ x @ m.T for x in vb.T.reshape(-1, k, k)])
    roots = np.einsum("rij,sij->rs", left, right)
    return roots, ra.T @ roots @ rb, frame


def against(out: Path, cold: Path) -> dict:
    """A run against its point's `cold`: the states matched by overlap, each
    gradient against its match's, the coupling up to its sign."""
    roots, qd, frame = overlaps(out, cold)
    match = [int(np.argmax(np.abs(qd[k]))) for k in range(2)]
    if sorted(match) != [0, 1]:
        return {"match": match, "qd_overlap": np.abs(qd[:2]).max(axis=1).tolist()}
    e, e0 = (json.loads((x / "casscf.json").read_text())["energy"] for x in (out, cold))
    g, g0 = (np.load(x / "gradient.npy") for x in (out, cold))
    d, d0 = (np.load(x / "nac.npy") for x in (out, cold))
    sign = 1.0 if (d * d0).sum() >= 0 else -1.0
    h, h0 = (ledger.qd_energies(x) for x in (out, cold))
    return {
        "match": match,
        "root_overlap": np.abs(roots).max(axis=1).tolist(),
        "qd_overlap": [abs(qd[k, match[k]]) for k in range(2)],
        "core_overlap": float(frame),
        "turn": float(abs(roots[0, 1])),
        "sa_energy": e - e0,
        "qd_energy": max(abs(h[k] - h0[match[k]]) for k in range(2)),
        "gradient": max(float(np.abs(g[k] - g0[match[k]]).max()) for k in range(2)),
        "coupling": float(np.abs(sign * d - d0).max()),
        "coupling_size": float(np.abs(d0).max()),
        "sign": sign,
    }


def read_run(into: Path, name: str) -> dict | None:
    log = into / f"{name}.log"
    failed = Path(f"{log}.failed")
    if failed.exists():
        got = {"failed": failed.read_text()}
        roots = (
            re.findall(r"root \d+: weight \S+, E = (\S+) Eh", log.read_text())
            if log.exists()
            else []
        )
        if roots:
            got["root_gap"] = float(roots[1]) - float(roots[0])
        return got
    if not (into / name / "timing.json").exists():
        return None
    run = ws.Run(into, name)
    got = run.counts()
    keep = ("runs_s", "macro", "jk", "hessian", "casscf_sigmas", "z_sigmas")
    keep += ("probe", "products", "jk_total", "load_start", "commit", "planned", "cap")
    text = log.read_text()
    casscf = json.loads((into / name / "casscf.json").read_text())
    nac = json.loads((into / name / "nac.json").read_text())
    return {k: got[k] for k in keep} | {
        "first_residual": [float(x) for x in FIRST.findall(text)],
        "z_residual": nac["residuals"],
        "start_gradient": casscf["start_gradient_norm"],
        "gradient_norm": casscf["gradient_norm"],
        "casscf": casscf["energies"],
        "qd": ledger.qd_energies(into / name),
        "root_gap": casscf["energies"][1] - casscf["energies"][0],
        "qd_gap": nac["heff_gap"],
    }


def cmd_read(args) -> None:
    """`--card`'s runs into gap.json, the other cards' rows left as they are.
    A walk of another card than the first is under `<card>:<space>`, each of
    its points with the card's name, and each run against the first card's
    at the same point where that one was made."""
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    card = args.card
    for system in ("psb3", "lrsb"):
        for space in SPACES:
            key = ":".join((*tag(card), space))
            for walk in sorted((top(system, card) / space).glob("*")):
                points, last = [], None
                for into in sorted(walk.glob("p*")):
                    s = json.loads((into / "point.json").read_text())["s"]
                    runs = {n: read_run(into, n) for n in VARIANTS}
                    runs = {n: r for n, r in runs.items() if r}
                    good = [n for n, r in runs.items() if "failed" not in r]
                    if "cold" in good:
                        for n in good:
                            if n != "cold":
                                runs[n]["against"] = against(into / n, into / "cold")
                    point = {"s": s, "runs": runs}
                    if card != CARD and good:
                        timing = json.loads(
                            (into / good[0] / "timing.json").read_text()
                        )
                        point["card"] = ", ".join(timing["cards"])
                        first = RUNS / system / space / walk.name / into.name
                        for n in good:
                            if (first / n / "timing.json").exists():
                                runs[n]["first_card"] = against(into / n, first / n)
                    if "cold_tight" in good:
                        point["pairs"] = {}
                        for pair in PAIRS:
                            a, b = (into / n for n in pair.split())
                            x = against(a, b)
                            point["pairs"][pair] = [
                                x[k] for k in ("gradient", "coupling", "turn")
                            ]
                    if "step" in good:
                        if last:
                            roots, qd, _ = overlaps(last, into / "step")
                            point["from_last"] = {
                                "roots": roots.round(4).tolist(),
                                "qd": qd[:2, :2].round(4).tolist(),
                            }
                        last = into / "step"
                    points.append(point)
                if any(p["runs"] for p in points):
                    record.setdefault(system, {}).setdefault(key, {})[walk.name] = (
                        points
                    )
        if card == CARD:
            scan = RUNS / system / "scan" / "s1" / "casscf.json"
            e = json.loads(scan.read_text())["energies"]
            record.setdefault("start_gap", {})[system] = e[1] - e[0]
    if card == CARD:
        for fd in sorted(RUNS.glob("fd-*/fd.json")):
            record.setdefault("fd", {})[fd.parent.name] = json.loads(fd.read_text())
    # A point a line, so another point is a readable diff.
    RECORD.write_text(json.dumps(record).replace(', {"s": ', ',\n{"s": ') + "\n")


# ---------------------------------------------------------------- the tables

PREFACE = """\
# The runs behind `step_gap`

Written by `gap.py page` from `gap.json`; [`README.md`](README.md) reads them.

- **Energies and gaps** are hartree. |Δg| is the largest difference over both
  states' gradients, hartree/bohr, against a bar of 1e-6.
- **A coupling's error** is relative to `cold`'s largest component, after its
  sign is aligned, with its bar in brackets: 1e-6 times the CASSCF gap at the
  line's start over the gap here. Bold is over its bar.
- **CASSCF** cells are macro iterations, J/K calls and sigmas in its
  CI-response solves. **Z-vectors** are the products of state 0's, state 1's
  and the coupling's column, `+ n` a probe column's.
- **The first residual** is a carried Z-vector column's before any product.
  `fresh` and `cold` start from zero and log none.
- **The roots' turn** is the overlap of `step`'s root 0 with `cold`'s root 1.
- **Refused** is the run's own error, with the residual it stopped at against
  its limit of 1e-6. "No start" is a run whose earlier point was refused.
"""
TITLES = {
    ("psb3", "ss"): "PSB3 SA3-CAS(6,6), each state's own perturber space",
    ("psb3", "uniform"): "PSB3 SA3-CAS(6,6), the uniform perturber space",
    ("lrsb", "ss"): "The L-RSB geometry, SA2-CAS(10,10), each state's own space",
    ("lrsb", "uniform"): "The L-RSB geometry, SA2-CAS(10,10), the uniform space",
}
PAIRS = ("step cold", "step cold_tight", "cold cold_tight", "step_tight cold_tight")


def ok(run: dict | None) -> bool:
    return bool(run) and "failed" not in run


def gap_of(point: dict) -> float | None:
    """A point's CASSCF gap: `cold`'s, or another run's where it failed."""
    got = [point["runs"].get(n, {}).get("root_gap") for n in ("cold", *VARIANTS)]
    return next((g for g in got if g), None)


def cell(run: dict | None, of) -> str:
    if run is None:
        return ""
    if ok(run):
        return of(run)
    if "needs" in run["failed"]:
        return "no start"
    m = re.search(r"unreduced residual (\S+) is above", run["failed"])
    return f"refused, {m.group(1)}" if m else "failed"


def casscf_of(run: dict) -> str:
    return f"{run['macro']}, {run['jk']}, {run['casscf_sigmas']}"


def products_of(run: dict) -> str:
    probe = f" + {run['probe']}" if run["probe"] else ""
    return ", ".join(map(str, run["products"])) + probe


def first_of(run: dict) -> str:
    return ", ".join(f"{v:.0e}" for v in run["first_residual"]) or "zero start"


def error_cells(run: dict | None, bar: float) -> list[str]:
    if not ok(run) or "against" not in run:
        return ["", ""]
    a = run["against"]
    if "gradient" not in a:
        return ["states not matched", ""]
    d = a["coupling"] / a["coupling_size"]
    cells = [(a["gradient"], ledger.GRADIENT_BAR, ""), (d, bar, f" ({bar:.1e})")]
    return [f"**{x:.1e}**{b}" if x > top else f"{x:.1e}{b}" for x, top, b in cells]


def md(head: list[str], rows: list[list[str]]) -> list[str]:
    rule = "|---|" + "---:|" * (len(head) - 1)
    return [f"| {' | '.join(r)} |" if r else rule for r in (head, [], *rows)]


def walk_tables(points: list[dict], start: float, lead: str) -> list[str]:
    counts, errors = [], []
    for p in points:
        step, carried, fresh, cold = (p["runs"].get(n) for n in PLAIN)
        gap = gap_of(p)
        name = f"{gap:.2e}" if gap else f"s = {p['s']:.1e}"
        got = [r for r in (cold, step, carried, fresh) if ok(r)]
        counts.append(
            [
                name,
                f"{got[0]['qd_gap']:.2e}" if got else "",
                *(cell(r, casscf_of) for r in (step, carried, cold)),
                *(
                    products_of(r) if ok(r) else ""
                    for r in (step, carried, fresh, cold)
                ),
                *(first_of(r) if ok(r) else "" for r in (step, carried)),
            ]
        )
        bar = ledger.COUPLING_BAR * max(1.0, start / gap) if gap else 0.0
        held = [r["against"] for r in got if "gradient" in r.get("against", {})]
        if held:
            line = [name]
            for r in (step, carried, fresh):
                line += error_cells(r, bar)
            errors.append(
                [*line, f"{held[0]['coupling_size']:.2e}", f"{held[0]['turn']:.1e}"]
            )
    return [
        f"{lead} The counts:",
        "",
        *md(
            [
                "CASSCF gap",
                "QD gap",
                "CASSCF: `step`",
                "`carried`",
                "`cold`",
                "Z-vectors: `step`",
                "`carried`",
                "`fresh`",
                "`cold`",
                "First residual: `step`",
                "`carried`",
            ],
            counts,
        ),
        "",
        "The errors against `cold`:",
        "",
        *md(
            [
                "CASSCF gap",
                "`step`: gradient",
                "coupling (bar)",
                "`carried`: gradient",
                "coupling (bar)",
                "`fresh`: gradient",
                "coupling (bar)",
                "`cold`'s coupling",
                "Roots' turn",
            ],
            errors,
        ),
        "",
    ]


def reached(name: str, points: list[dict]) -> bool:
    """Whether a walk's last point with a run is its end: a fixed walk's
    directory is named by its end's s."""
    if not name.startswith("fixed-"):
        return True
    end = float(name.removeprefix("fixed-"))
    return math.isclose(points[-1]["s"], end, rel_tol=1e-5, abs_tol=1e-12)


def lead_lines(walks_: dict) -> list[str]:
    """The lead-in `step` runs of the fixed walks that have under four
    points' rows: what each end point's `step` was carried from."""
    rows = []
    for points in walks_.values():
        for k, p in enumerate(points[:-1]):
            if ok(run := p["runs"].get("step")):
                rows.append(
                    [
                        f"{run['root_gap']:.2e}",
                        f"{gap_of(points[-1]):.2e}",
                        str(len(points) - 1 - k),
                        casscf_of(run),
                        products_of(run),
                        first_of(run),
                    ]
                )
    if not rows:
        return []
    head = ["CASSCF gap", "Towards the point at", "MD-sized moves before it"]
    head += ["CASSCF", "Z-vectors", "First residual"]
    return [
        "The lead-in `step` runs each of those was carried from:",
        "",
        *md(head, rows),
        "",
    ]


def card_lines(walks_: dict) -> list[str]:
    """Each run of another card's against the first card's at the same
    point: its counts and the largest differences."""
    rows = []
    for p in (p for points in walks_.values() for p in points):
        for n, run in p["runs"].items():
            if "gradient" not in run.get("first_card", {}):
                continue
            a = run["first_card"]
            rows.append(
                [
                    f"{run['root_gap']:.2e}",
                    f"`{n}`",
                    casscf_of(run),
                    products_of(run),
                    f"{a['sa_energy']:+.1e}",
                    f"{a['qd_energy']:.1e}",
                    f"{a['gradient']:.1e}",
                    f"{a['coupling'] / a['coupling_size']:.1e}",
                ]
            )
    if not rows:
        return []
    head = ["CASSCF gap", "Run", "CASSCF", "Z-vectors", "SA energy less that one's"]
    head += ["QD energies", "Gradients", "Coupling, relative"]
    lead = f"Each run here against the {FIRST_CARD} one's at the same point:"
    return [lead, "", *md(head, rows), ""]


def fit_lines(points: list[dict]) -> list[str]:
    """Each Z-vector column's products as a + b log2(1 / gap), by least
    squares under a gap of 3e-4 hartree."""
    rows = []
    for n in PLAIN:
        runs = [p["runs"][n] for p in points if ok(p["runs"].get(n))]
        runs = [r for r in runs if r["root_gap"] < 3e-4]
        if len(runs) < 4:
            continue
        x = np.array([-math.log2(r["root_gap"]) for r in runs])
        for k, what in enumerate(("state 0", "state 1", "the coupling")):
            y = np.array([r["products"][k] for r in runs], dtype=float)
            b, a = np.polyfit(x, y, 1)
            off = float(np.abs(a + b * x - y).max())
            rows.append([f"`{n}`", what, str(len(runs)), f"{b:+.1f}", f"{off:.1f}"])
    head = ["Run", "Column", "Points", "Products a halving", "Largest misfit"]
    return md(head, rows) if rows else []


def tight_lines(points: list[dict]) -> list[str]:
    rows = [
        [f"{gap_of(p):.2e}"]
        + [", ".join(f"{v:.1e}" for v in p["pairs"][k]) for k in PAIRS]
        for p in points
        if "pairs" in p
    ]
    head = ["CASSCF gap", "`step`, `cold`", "`step`, tight `cold`"]
    head += ["`cold`, tight `cold`", "tight `step`, tight `cold`"]
    return md(head, rows) if rows else []


def fd_lines(fd: dict) -> list[str]:
    out = [
        f"## PSB3's central difference, on the {fd['card']} alone",
        "",
        f"QD state {fd['state']}'s energy at the state-specific halving walk's 1.6e-5 "
        f"hartree point, along one direction, `conv_tol_grad` {TIGHT:.0e}. No "
        "other table here holds a run of this card.",
        "",
    ]
    for space, name in (("ss", "State-specific"), ("uniform", "Uniform")):
        got = fd[space]
        slopes = [
            [f"{h:.1e}", f"{v:+.7f}", f"{v - got['analytic']:+.1e}"]
            for h, v in got["slopes"]
        ]
        raw = [
            [
                f"{r['d']:+.1e}",
                f"{r['energy']:.12f}",
                f"{r['gradient_norm']:.1e}",
                f"{r['root_gap']:.4e}",
                ", ".join(map(str, r["dropped"])),
            ]
            for r in got["rows"]
        ]
        out += [
            f"{name}: the analytic slope is {got['analytic']:+.7f} hartree/bohr.",
            "",
            *md(["Step, bohr", "Slope", "Less the analytic"], slopes),
            "",
            *md(
                [
                    "Displacement, bohr",
                    "Energy",
                    "CASSCF \\|g\\|",
                    "CASSCF gap",
                    "Dropped modes, a root",
                ],
                raw,
            ),
            "",
        ]
    return out


def cmd_page(args) -> None:
    record = json.loads(RECORD.read_text())
    out = [PREFACE]
    sections = [(*k, CARD, t) for k, t in TITLES.items()]
    sections += [(*k, c, t) for c in ws.CARDS if c != CARD for k, t in TITLES.items()]
    for system, space, card, title in sections:
        got = record.get(system, {}).get(":".join((*tag(card), space)))
        got = {n: [p for p in w if p["runs"]] for n, w in (got or {}).items()}
        got = {n: w for n, w in got.items() if w and reached(n, w)}
        if not got:
            continue
        start = record["start_gap"][system]
        name = next(iter(got.values()))[-1].get("card")
        out += [f"## {title}, on the {LABELS[name] if name else FIRST_CARD}", ""]
        if halving := got.get("halving"):
            out += walk_tables(halving, start, "**One walk, the gap halved a point.**")
            if fits := fit_lines(halving):
                out += ["Products against the gap, under 3e-4 hartree:", "", *fits, ""]
            if tight := tight_lines(halving):
                out += [
                    f"The CASSCF's `conv_tol_grad` at {TIGHT:.0e} (tight) and 1e-7. "
                    "A pair of runs' largest gradient difference, largest coupling "
                    "difference, and roots' turn:",
                    "",
                    *tight,
                    "",
                ]
        fixed = [p[-1] for n, p in got.items() if n.startswith("fixed")]
        if fixed:
            fixed.sort(key=lambda p: -p["s"])
            out += walk_tables(fixed, start, "**One MD-sized move into each point.**")
            if system == "lrsb":
                out += lead_lines(got)
            out += card_lines(got)
    for fd in record.get("fd", {}).values():
        out += fd_lines(fd)
    (HERE / "tables.md").write_text("\n".join(out).rstrip("\n") + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("scan", "plan", "run"):
        q = sub.add_parser(name)
        q.add_argument("--system", choices=("psb3", "lrsb"), required=True)
        q.add_argument(
            "--lrsb", type=lambda x: Path(x).resolve(), help=".temp/nevpt2/rsb"
        )
        q.add_argument("--card", choices=tuple(ws.CARDS), default=CARD)
        if name == "scan":
            q.add_argument("--at", type=float, nargs="+", required=True)
        if name == "run":
            q.add_argument("--space", choices=SPACES, required=True)
            q.add_argument("--walk", choices=("halving", "fixed"), required=True)
            q.add_argument("--only", nargs="*")
            q.add_argument("--end", type=float, nargs="*", help="the walks' last s")
            q.add_argument("--at-points", type=int, nargs="*", help="k of p<k>")
    sub.add_parser("hold").add_argument("jobs", type=Path)
    q = sub.add_parser("read")
    q.add_argument("--card", choices=tuple(ws.CARDS), default=CARD)
    sub.add_parser("page")
    q = sub.add_parser("fd")
    q.add_argument("--card", choices=tuple(ws.CARDS), required=True)
    q.add_argument("--point", type=int, default=12, help="k of p<k>")
    q.add_argument("--h", type=float, nargs="+", default=FD_STEPS, help="bohr")
    q.add_argument("--uniform", type=float, nargs="*", default=[1e-5, 5e-6])
    args = p.parse_args()
    if args.cmd == "hold":
        sys.exit(hold(args.jobs))
    os.environ.setdefault("RAYON_NUM_THREADS", str(ws.HOST_THREADS))
    {
        "page": cmd_page,
        "scan": cmd_scan,
        "plan": cmd_plan,
        "run": cmd_run,
        "read": cmd_read,
        "fd": cmd_fd,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
