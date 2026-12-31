"""The carried step's `cold` run over four auxiliary sets (#7117).
`README.md` says what it found.

    aux.py sets                              write the generated sets to sets/
    aux.py plans --lrsb DIR                  full L-RSB's plans, no card
    aux.py run --system S [--sets a,b] [--lrsb DIR] [--timeout S]
               [--card cuda] [--runs a,b] [--held]
    aux.py read --system S [--card cuda]     the runs into aux.json
    aux.py page                              write tables.md from it

A system is ../step_redundancy's (`workstation.py`). Each set makes its own
`converged` at x0 and its `cold` at x1, on the gfx1200, one hold of the
card's lock a run, under runs/aux/<system>/<set>/ of that harness's runs/.
`--runs earlier,previous,step` are the carried start's: that harness's path
from the same `converged`. `--card cuda` is a target card (#7746), at its
default cap, under runs/aux/<system>/cuda/; `--held` is for a caller that
holds the lock over several runs.
Needs numpy: `uv run --group numeric python experimental/step_aux/aux.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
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
import ledger  # noqa: E402
import workstation as ws  # noqa: E402

RUNS = ws.RUNS / "aux"
SETS_DIR = HERE / "sets"
RECORD, PAGE = HERE / "aux.json", HERE / "tables.md"
CARD = "hip"
JKFIT = "jkfit"
# A set's name here: its thresholds, or None for a set the binary carries.
GENERATED = {"accd-5": "1e-5", "accd-8": "1e-8"}
SETS = {
    JKFIT: "cc-pVDZ-JKFIT",
    "accd-6": "cc-pVDZ-acCD-6-6",
    "accd-5": "acCD, 1e-5",
    "accd-4": "cc-pVDZ-acCD-4-4",
    "accd-8": "acCD, 1e-8",
}
MEASURED = (JKFIT, "accd-6", "accd-5", "accd-4")
SYSTEMS = ("psb3", "decapentaene", "lrsb-cas10")
# The two cards' caps for full L-RSB, MiB: each card's defaulted cap, as
# ../step_redundancy's plans read it from the card (4.87 and 11.65 GiB), and
# the 8000 MiB that page writes for both.
CAPS = {"RTX 3080, default": 4987, "either, 8000": 8000, "gfx1200, default": 11930}
LRSB = (("6", 24), ("7", 1), ("1", 36))  # C24H36N+, an atomic number and a count
EV = 27.211386245988
# acCD-4-4 against JKFIT on a target card (#7746): the bars of the `cold`
# pair, #7430's. meV, hartree/bohr, a part of the largest component.
PAIR = (JKFIT, "accd-4")
GAP_BAR, GRADIENT_BAR, COUPLING_BAR, OVERLAP_BAR = 1.5, 7e-5, 1e-3, 0.999999
STARTS = {"cold": "`cold`", "step": "the carried start, `step`"}


def runs_dir(system: str, card: str) -> Path:
    into = RUNS / system
    return into if card == CARD else into / card


def record_key(system: str, card: str, run: str) -> str:
    return system if card == CARD else f"{system} {card} {run}"


def card_name(card: str) -> str:
    if card != "cuda":
        return ws.CARDS[card]
    ask = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    return subprocess.check_output(ask, text=True).splitlines()[0].strip()


def aux_basis(name: str) -> str:
    """The set as `[eri] aux_basis` names it: a path where it is generated."""
    if name in GENERATED:
        return str(SETS_DIR / f"cc-pVDZ-{name}.json")
    return SETS[name].lower()


def cmd_sets(_args) -> None:
    SETS_DIR.mkdir(exist_ok=True)
    tool = ws.binary_of(CARD).with_name("fbf-accd")
    for name, tau in GENERATED.items():
        path = aux_basis(name)
        command = [str(tool), "cc-pvdz", f"cc-pVDZ-{name}", "-o", path]
        command += ["--primitive-candidate-threshold", tau]
        command += ["--contraction-threshold", tau]
        subprocess.run(command, check=True, capture_output=True)
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        print(f"{path}  sha256 {digest[:16]}")


def functions(name: str, element: str) -> int:
    """The set's functions on one atom of atomic number `element`."""
    path = Path(aux_basis(name))
    if name not in GENERATED:
        path = ledger.ROOT / "data" / "aux_basis" / f"{SETS[name]}.json"
    total = 0
    shells = json.loads(path.read_text())["elements"][element]["electron_shells"]
    for shell in shells:
        momenta = shell["angular_momentum"]
        for k in range(len(shell["coefficients"])):
            total += 2 * momenta[k if len(momenta) > 1 else 0] + 1
    return total


# ---------------------------------------------------------------- the runs


def cmd_run(args) -> None:
    card, wanted = args.card, args.runs.split(",")
    binary = Path(args.binary).resolve() if args.binary else ws.binary_of(card)
    for name in args.sets.split(","):
        into = runs_dir(args.system, card) / name
        for run, config in ws.configs(args.system, args.lrsb, into, None, card):
            if run not in wanted:
                continue
            if (into / run / "timing.json").exists():
                print(f"{into / run} is there already: not run again")
                continue
            config["eri"]["aux_basis"] = aux_basis(name)
            # The harness's cap for a CUDA card is the RTX 3080's.
            config["resources"].pop("device_cap_mib", None)
            path, log = into / f"{run}.toml", into / f"{run}.log"
            head = f"# {run} of {args.system} over {SETS[name]}: written by aux.py"
            path.write_text(ledger.toml_text(config, head))
            if args.dry:
                print(plan_only(binary, path))
                continue
            # Inside the lock: a wedged card (#477) ends the run, not the queue.
            me = ["timeout", "-k", "30", str(args.timeout), sys.executable]
            me += [str(HERE.parent / "step_redundancy" / "ledger.py"), "exec"]
            me += [args.commit or ws.head(), card, str(binary), str(path), str(log)]
            if args.held:
                code = subprocess.run(me, check=False).returncode
            else:
                code = ws.locked_call(card, me).returncode
            if code != 0:
                sys.exit(f"{path} failed ({code}); see {log}")
            told = log.with_suffix(".meta.json")
            meta = json.loads(told.read_text()) | {"card": card_name(card)}
            told.write_text(json.dumps(meta, indent=1) + "\n")
            print(f"{args.system} {name} {run}: {meta['seconds']:.1f} s", flush=True)


def plan_only(binary: Path, path: Path) -> str:
    """The first lines of `--budget-only`, whatever its verdict."""
    ask = [str(binary), str(path), "--budget-only"]
    run = subprocess.run(ask, capture_output=True, text=True, check=False)
    text = run.stdout + run.stderr
    told = [k for k in text.splitlines() if REFUSAL_LINE.search(k)]
    return "\n".join([f"{path}: exit {run.returncode}", *told])


REFUSAL_LINE = re.compile(r"^(total|cap used|remainder)|aux functions|error|refus")


# ---------------------------------------------------------------- the plans


def plan(source: dict, name: str, cap: int, into: Path) -> str:
    """`--budget-only` with no card visible: its text, refused or accepted."""
    config = json.loads(json.dumps(source))
    config["eri"]["aux_basis"] = aux_basis(name)
    config["resources"]["device_cap_mib"] = cap
    path = into / f"{name}.toml"
    path.write_text(ledger.toml_text(config, f"# {name} at {cap}: written by aux.py"))
    run = subprocess.run(
        [str(ws.binary_of(CARD)), str(path), "--budget-only"],
        env={**os.environ, "HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    text = run.stdout + run.stderr
    if "memory budget:" not in text:
        sys.exit(f"{name} at {cap}: no plan ({run.returncode}): {text[-2000:]}")
    (into / f"{name}-{cap}.txt").write_text(text)
    return text


def fits(text: str) -> bool:
    """The device side of the plan's verdict: its host side is what the box
    has free at that moment, not the plan's."""
    return "device cap" not in REFUSAL.search(text).group(1)


REFUSAL = re.compile(r"(.*)\nmemory budget:")


def device_cell(text: str, label: str, column: int = 0) -> str:
    row = re.search(rf"^{re.escape(label)} {{2,}}(.+)$", text, re.M).group(1)
    return re.findall(r"[\d.]+ (?:B|KiB|MiB|GiB)|-(?= |$)", row)[column]


def cmd_plans(args) -> None:
    """Full L-RSB's carried step, from the staged config and zero-filled
    starts ../step_redundancy's `plans` left in runs/plans/."""
    into = RUNS / "plans"
    into.mkdir(parents=True, exist_ok=True)
    source = tomllib.loads((ws.RUNS / "plans" / "config.toml").read_text())
    source["input"] = str((ws.RUNS / "plans" / "input").resolve())
    source["casscf"]["earlier_input"] = str((ws.RUNS / "plans" / "earlier").resolve())
    source["molecule"]["xyz"] = str(
        Path(args.lrsb).resolve() / "md_step" / "lrsb_md.xyz"
    )
    got = {}
    for name in MEASURED:
        low, high = 1, 1 << 15
        while high - low > 1:
            mid = (low + high) // 2
            accepted = fits(plan(source, name, mid, into))
            low, high = (low, mid) if accepted else (mid, high)
        plans = {}
        for label, cap in CAPS.items():
            text = plan(source, name, cap, into)
            plans[label] = {
                "accepted": fits(text),
                "total": device_cell(text, "total"),
                "remainder": device_cell(text, "remainder"),
                "claims": {
                    rank: [int(units), int(most), size]
                    for rank, _, units, most, _, size in ws.CLAIM.findall(text)
                },
            }
        got[name] = {
            "naux": sum(functions(name, z) * n for z, n in LRSB),
            "least_mib": high,
            "scratch": device_cell(text, "scratch (packed)"),
            "outputs": device_cell(text, "outputs (sum)"),
            "heap": device_cell(text, "outputs (sum)", 2),
            "host": re.search(r"heap \+ pinned (\S+ \S+)", text).group(1),
            "plans": plans,
        }
        for path in into.glob(f"{name}-*.txt"):
            if int(path.stem.rsplit("-", 1)[1]) not in CAPS.values():
                path.unlink()  # the bisection's own
        print(name, json.dumps(got[name], indent=1))
    save("plans", got)


# ---------------------------------------------------------------- reading


def state_overlaps(a: Path, b: Path) -> np.ndarray:
    """<state i of a | state j of b> over the QD states, both runs at one
    geometry in one orbital basis: S from a's orbitals, each spin's
    determinant overlaps from the active block's minors, the core folded
    into it by its Schur complement."""
    record = json.loads((a / "casscf.json").read_text())
    n_core, n_act = record["n_core"], record["ncas"]
    n_occ, half = n_core + n_act, record["nelecas"] // 2
    ca, cb = (np.load(r / "casscf_orbitals.npy") for r in (a, b))
    o = np.linalg.solve(ca, cb)[:n_occ, :n_occ]  # Ca^-1 = Ca^T S
    core, rest = o[:n_core, :n_core], o[:n_core, n_core:]
    m = o[n_core:, n_core:] - o[n_core:, :n_core] @ np.linalg.solve(core, rest)
    bits = [sum(1 << k for k in c) for c in itertools.combinations(range(n_act), half)]
    strings = [[k for k in range(n_act) if s >> k & 1] for s in sorted(bits)]
    at = np.array(strings)
    minors = np.linalg.det(m[at[:, None, :, None], at[None, :, None, :]])
    n = len(strings)
    x, y = (np.load(r / "casscf_ci.npy") for r in (a, b))
    x, y = (v.reshape(n, n, -1, order="F") for v in (x, y))
    moved = np.einsum("ik,klj,ml->imj", minors, y, minors, optimize=True)
    roots = np.linalg.det(core) ** 2 * np.einsum("kli,klj->ij", x, moved)
    ua, ub = (eigenvectors(r) for r in (a, b))
    return ua.T @ roots @ ub


def eigenvectors(run: Path) -> np.ndarray:
    """U[root, QD state], from nac.json's flat list, column-major."""
    u = np.array(json.loads((run / "nac.json").read_text())["eigenvectors"])
    n = round(len(u) ** 0.5)
    return u.reshape(n, n, order="F")


def compare(run: Path, ref: Path) -> dict:
    """`run` less `ref`: energies in hartree, gradients in hartree/bohr, the
    coupling as a part of ref's largest component, its sign aligned."""
    e, e0 = (np.array(ledger.qd_energies(r)) for r in (run, ref))
    g, g0 = (np.load(r / "gradient.npy") for r in (run, ref))
    d, d0 = (np.load(r / "nac.npy") for r in (run, ref))
    sign = 1.0 if np.vdot(d, d0) >= 0 else -1.0
    gap, gap0 = e[1] - e[0], e0[1] - e0[0]
    h, h0 = sign * d * gap, d0 * gap0
    s = state_overlaps(ref, run)
    return {
        "energy": (e - e0)[:2].tolist(),
        "gap_ev": float((gap - gap0) * EV),
        "gradient_max": np.abs(g - g0).max(axis=(1, 2)).tolist(),
        "gradient_rms": np.sqrt(((g - g0) ** 2).mean(axis=(1, 2))).tolist(),
        "difference_max": float(np.abs((g[1] - g[0]) - (g0[1] - g0[0])).max()),
        "coupling_max": float(np.abs(sign * d - d0).max() / np.abs(d0).max()),
        "coupling_norm": float(np.linalg.norm(d) / np.linalg.norm(d0) - 1),
        "coupling_cos": float(
            sign * np.vdot(d, d0) / np.linalg.norm(d) / np.linalg.norm(d0)
        ),
        "h_max": float(np.abs(h - h0).max() / np.abs(h0).max()),
        "flipped": sign < 0,
        "overlap": np.abs(s[:2, :2]).tolist(),
    }


AUX = re.compile(r"(\d+) aux functions, (\d+) aux shells, (\d+) aux primitives")

# A Z-vector's last sweep, not a carried start's residual before its first
# product; the run's last three are states 0 and 1's and h_PQ's.
RESIDUAL = re.compile(
    r"'s unreduced residual (\S+) .* after [1-9]\d* products, against (\S+)"
)


def jk_seconds(timing: dict) -> dict:
    """Each step's seconds in the J/K passes' own scopes, the derivative
    pass's six among them."""

    def under(node: dict) -> float:
        return sum(
            c["total"] * ledger.NS if c["name"] in ledger.JK_SCOPES else under(c)
            for c in node.get("scopes", [])
        )

    got = {s["name"]: under(s) for s in timing["steps"]}
    return {k: v for k, v in got.items() if v}


def read_run(into: Path, name: str) -> dict:
    run = ws.Run(into, name)
    log = run.log.read_text()
    e = ledger.qd_energies(run.dir)
    g, d = np.load(run.dir / "gradient.npy"), np.load(run.dir / "nac.npy")
    casscf = json.loads((run.dir / "casscf.json").read_text())
    first = json.loads((into / "converged" / "casscf.json").read_text())
    split = ledger.pass_split(run.timing)
    naux, shells, primitives = map(int, AUX.search(log).groups())
    return {
        "naux": naux,
        "shells": shells,
        "primitives": primitives,
        "energies": e,
        "gap_ev": (e[1] - e[0]) * EV,
        "gradient_max": np.abs(g).max(axis=(1, 2)).tolist(),
        "gradient_rms": np.sqrt((g**2).mean(axis=(1, 2))).tolist(),
        "coupling_max": float(np.abs(d).max()),
        "casscf_gradient": casscf["gradient_norm"],
        "z_residuals": [[float(a), float(b)] for a, b in RESIDUAL.findall(log)[-3:]],
        "converged_macro": first["macro_iterations"],
        "dropped": json.loads((run.dir / "gradient.json").read_text())["dropped"],
        "counts": run.counts(),
        "seconds": run.meta["seconds"],
        "card": run.meta["card"],
        "jk_s": jk_seconds(run.timing),
        "pass_s": {
            "its kernels": split["kernels"][1],
            "the fit": sum(s for _, _, s in split["fit"]),
            "Γ and the rest": sum(s for _, _, s in split["gamma"]) + split["rest"],
        },
        "budget_s": run.timing["budget"] * ledger.NS,
        "rows": {r[0]: r[2] for r in ws.stage_rows(run)},
    }


def save(key: str, got: dict) -> None:
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    record[key] = got
    # One set a line, so a set's change is one line of a diff.
    text = ",\n".join(
        f" {json.dumps(k)}: {{\n"
        + ",\n".join(f"  {json.dumps(n)}: {json.dumps(v)}" for n, v in part.items())
        + "\n }"
        for k, part in record.items()
    )
    RECORD.write_text("{\n" + text + "\n}\n")


def best_of(names) -> str:
    """The tightest acCD set a system ran."""
    return "accd-8" if "accd-8" in names else "accd-6"


def cmd_read(args) -> None:
    into = runs_dir(args.system, args.card)
    for run in ("cold",) if args.card == CARD else STARTS:
        names = [n for n in SETS if (into / n / run / "timing.json").exists()]
        got = {n: read_run(into / n, run) for n in names}
        best = best_of(names)
        for n in names:
            for key, ref in (("jkfit", JKFIT), ("best", best)):
                if n != ref and ref in names:
                    got[n][key] = compare(into / n / run, into / ref / run)
        save(record_key(args.system, args.card, run), got)
        for n in names:
            print(run, n, got[n]["naux"], json.dumps(got[n].get("jkfit"), indent=1))


# ---------------------------------------------------------------- the page


def table(head: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    return lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def two(values: list[float]) -> str:
    return ", ".join(f"{v:.1e}" for v in values)


def errors(sets: dict, key: str) -> list[str]:
    rows = []
    for name, r in sets.items():
        if (c := r.get(key)) is None:
            continue
        rows.append(
            [
                SETS[name],
                f"{1000 * c['gap_ev']:+.2f}",
                two(c["energy"]),
                two(c["gradient_max"]),
                two(c["gradient_rms"]),
                f"{100 * c['coupling_max']:.2f} %",
                f"{100 * c['coupling_norm']:+.2f} %",
                f"{100 * c['h_max']:.2f} %",
                f"{c['overlap'][0][0]:.6f}, {c['overlap'][1][1]:.6f}",
                "flipped" if c["flipped"] else "same",
            ]
        )
    head = ["Set", "Δgap, meV", "ΔE, states 0, 1, hartree"]
    head += ["max \\|Δg\\|, states 0, 1, hartree/bohr", "rms Δg, states 0, 1"]
    head += ["Coupling, largest \\|Δ\\|", "Its norm", "Coupling × gap, largest \\|Δ\\|"]
    head += ["State overlaps, 0 and 1", "Coupling's sign"]
    return table(head, rows)


COUNTS = (
    ("Aux functions", lambda r: r["naux"]),
    ("Aux shells", lambda r: r["shells"]),
    ("Their primitives", lambda r: r["primitives"]),
    ("QD gap, eV", lambda r: f"{r['gap_ev']:.5f}"),
    ("Largest gradient component, states 0, 1", lambda r: two(r["gradient_max"])),
    ("Largest coupling component, 1/bohr", lambda r: f"{r['coupling_max']:.4f}"),
    ("CASSCF macros, `converged`", lambda r: r["converged_macro"]),
    ("CASSCF macros, this run", lambda r: r["counts"]["macro"]),
    ("Its orbital gradient at the end", lambda r: f"{r['casscf_gradient']:.1e}"),
    ("Its Hessian products", lambda r: r["counts"]["hessian"]),
    ("Its J/K calls", lambda r: r["counts"]["jk"]),
    ("Its sigmas", lambda r: r["counts"]["casscf_sigmas"]),
    (
        "Z-vector products (probe)",
        lambda r: (
            ", ".join(map(str, r["counts"]["products"])) + f" ({r['counts']['probe']})"
        ),
    ),
    ("Z-vector sigmas", lambda r: r["counts"]["z_sigmas"]),
    (
        "Z-vector residuals, states 0, 1 and h_PQ, each over its tolerance",
        lambda r: ", ".join(f"{a / b:.2f}" for a, b in r["z_residuals"]),
    ),
    ("J/K passes, the whole run", lambda r: r["counts"]["jk_total"]),
    ("Syncs, the whole run", lambda r: r["counts"]["syncs"]),
    ("Device peak, planned", lambda r: r["counts"]["planned"]),
    (
        "Device peak, sampled, less what was in use, MiB",
        lambda r: r["counts"]["vram_peak_mib"] - r["counts"]["vram_before_mib"],
    ),
    (
        "Claims granted",
        lambda r: "<br>".join(
            f"`{k}` {g} of {m}, {b}" for k, g, m, b in r["counts"]["claims"]
        ),
    ),
    ("The steps' runs, s", lambda r: f"{r['counts']['runs_s']:.1f}"),
    ("Blocked in a sync, s", lambda r: f"{r['counts']['blocked_s']:.1f}"),
    ("Load average at the start", lambda r: f"{r['counts']['load_start']:.1f}"),
)


def acceptance(sets: dict) -> list[str]:
    """The `cold` pair's lines (#7430, #7746), each against its bar."""
    ref, new = (sets[n]["counts"] for n in PAIR)
    c = sets[PAIR[1]]["jkfit"]
    least = min(c["overlap"][k][k] for k in (0, 1))
    lines = [
        (f"{what}: {ref[k]} and {new[k]}", ref[k] == new[k])
        for what, k in (
            ("CASSCF macro iterations", "macro"),
            ("Hessian products", "hessian"),
            ("Z-vector products", "products"),
        )
    ]
    gap, gradient = 1000 * c["gap_ev"], max(c["gradient_max"])
    lines += [
        (f"the gap: {gap:+.3f} meV against {GAP_BAR}", abs(gap) <= GAP_BAR),
        (
            f"max |Δg|: {gradient:.2e} hartree/bohr against {GRADIENT_BAR:.0e}",
            gradient <= GRADIENT_BAR,
        ),
        (
            f"the coupling: {100 * c['coupling_max']:.3f} % "
            f"against {100 * COUPLING_BAR:.1f} %",
            c["coupling_max"] <= COUPLING_BAR,
        ),
        (
            f"the smaller state overlap: {least:.8f} against {OVERLAP_BAR}",
            least >= OVERLAP_BAR,
        ),
    ]
    return [f"- {text}: {'pass' if ok else '**FAIL**'}" for text, ok in lines]


def split_rows(sets: dict) -> list[str]:
    """The J/K passes and the derivative pass apart, and the run's time
    outside the steps."""
    steps = list(dict.fromkeys(s for r in sets.values() for s in r["jk_s"]))
    body = [
        [f"J/K passes in `{s}`", *(f"{r['jk_s'].get(s, 0):.2f}" for r in sets.values())]
        for s in steps
    ]
    for piece in sets[JKFIT]["pass_s"]:
        cells = (f"{r['pass_s'][piece]:.2f}" for r in sets.values())
        body.append([f"The derivative pass: {piece}", *cells])
    for label, cell in (
        ("**J/K passes, all**", lambda r: sum(r["jk_s"].values())),
        ("`execute`", lambda r: r["counts"]["execute_s"]),
        ("The steps' writes, in `execute`", lambda r: r["counts"]["write_s"]),
        ("The plan and its allocations, before `execute`", lambda r: r["budget_s"]),
        ("The process, wall", lambda r: r["seconds"]),
    ):
        body.append([label, *(f"{cell(r):.2f}" for r in sets.values())])
    return table(["Of the same seconds", *(SETS[n] for n in sets)], body)


def moved_rows(sets: dict, share: float = 0.02) -> list[str]:
    """The stages that take `share` of the reference's run or more."""
    ref = sets[JKFIT]["rows"]
    whole = sum(ref.values())
    labels = [k for k in ref if ref[k] and ref[k] >= share * whole]
    body = [[k, *(f"{r['rows'].get(k, 0):.2f}" for r in sets.values())] for k in labels]
    sums = (f"**{sum(r['rows'].values()):.2f}**" for r in sets.values())
    return table(["Stage, s", *(SETS[n] for n in sets)], [*body, ["**Sum**", *sums]])


def plan_tables(plans: dict) -> list[str]:
    names = [SETS[n] for n in plans]
    rows = [
        [label, *(cell(p) for p in plans.values())]
        for label, cell in (
            ("Aux functions", lambda p: p["naux"]),
            ("Smallest accepted device cap, MiB", lambda p: p["least_mib"]),
            ("Device outputs", lambda p: p["outputs"]),
            ("Device scratch, packed", lambda p: p["scratch"]),
            ("Host heap and pinned, 11930 MiB cap", lambda p: p["host"]),
        )
    ]
    for label, cap in CAPS.items():
        for key in ("accepted", "total", "remainder"):
            cells = (p["plans"][label][key] for p in plans.values())
            if key == "accepted":
                cells = ("accepted" if c else "**refused**" for c in cells)
            rows.append([f"{label} ({cap} MiB): {key}", *cells])
        for rank in ("EriRows", "LambdaCore"):
            got = (p["plans"][label]["claims"][rank] for p in plans.values())
            cells = (f"{g} of {m}, {b}" for g, m, b in got)
            rows.append([f"{label}: `{rank}`", *cells])
    return table(["Full L-RSB's carried step", *names], rows)


def cmd_page(_args) -> None:
    record = json.loads(RECORD.read_text())
    lines = ["# The tables", "", "Written by `aux.py page` from `aux.json`;"]
    lines += ["[`README.md`](README.md) reads them.", "", "## The sets", ""]
    rows = [
        [
            SETS[n],
            *(functions(n, z) for z in ("1", "6", "7")),
            sum(functions(n, z) * k for z, k in LRSB),
        ]
        for n in SETS
    ]
    lines += table(["Set", "on H", "on C", "on N", "Full L-RSB"], rows)
    for system in SYSTEMS:
        if system not in record:
            continue
        got = record[system]
        lines += ["", f"## {ws.SYSTEMS[system]}", ""]
        lines += [f"Against {SETS[JKFIT]}:", "", *errors(got, "jkfit"), ""]
        lines += [f"Against {SETS[best_of(got)]}:", "", *errors(got, "best"), ""]
        lines += table(
            ["`cold`", *(SETS[n] for n in got)],
            [[k, *(f(r) for r in got.values())] for k, f in COUNTS],
        )
        lines += ["", *moved_rows(got)]
    for key, got in record.items():
        system, _, run = key.partition(" cuda ")
        if not run:
            continue
        card = got[JKFIT]["card"]
        lines += ["", f"## {ws.SYSTEMS[system]}, {card}: {STARTS[run]}", ""]
        commit = got[JKFIT]["counts"]["commit"]
        lines += [f"At commit `{commit}`, against {SETS[JKFIT]}:", ""]
        lines += [*errors(got, "jkfit"), ""]
        if run == "cold":
            lines += ["Acceptance (#7746):", "", *acceptance(got), ""]
        lines += table(
            [STARTS[run], *(SETS[n] for n in got)],
            [[k, *(f(r) for r in got.values())] for k, f in COUNTS],
        )
        lines += ["", *moved_rows(got, 0.0005), "", *split_rows(got)]
    if "plans" in record:
        lines += ["", "## Full L-RSB's plans", "", *plan_tables(record["plans"])]
    PAGE.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("sets", "plans", "run", "read", "page"):
        q = sub.add_parser(name)
        if name in ("plans", "run", "read"):
            q.add_argument("--lrsb")
        if name in ("run", "read"):
            q.add_argument("--system", choices=SYSTEMS, required=True)
            q.add_argument("--card", choices=("hip", "cuda"), default=CARD)
        if name == "run":
            q.add_argument("--runs", default="converged,cold")
            q.add_argument("--binary", help="the release fbf, when not target/'s")
            q.add_argument("--commit", help="the binary's commit, when not HEAD's")
            q.add_argument("--held", action="store_true")
            q.add_argument("--dry", action="store_true", help="--budget-only alone")
            q.add_argument("--sets", default=",".join(MEASURED))
            q.add_argument("--timeout", type=int, default=600)
    args = p.parse_args()
    globals()[f"cmd_{args.command}"](args)


if __name__ == "__main__":
    main()
