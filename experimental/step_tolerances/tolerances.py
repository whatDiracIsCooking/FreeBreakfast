"""The carried step's gradient and coupling against its two solver tolerances
(milestone 91, #4852; the τ = 1e-6 row #4927;
L-RSB's rows #4969).

Run 0 of `step_redundancy`'s carried step (`[gradient] root = 0`, `[nac]
states = [0, 1]`, PC, `quasi_degenerate = true`, `sync_stages = true`) at
`[casscf] response_tolerance` 1e-10 to 1e-6, `conv_tol_grad` at the step's
own value, and at `conv_tol_grad` 1e-8 to 1e-5, `response_tolerance` at its
default (1e-10). `table` writes `tolerances.md`: per run the largest |Δ| of
the gradient and of the coupling against the tightest run of its sweep, the
QD energies' |Δ|, the Z-vectors' counts, the CASSCF's macro iterations and
the stages' seconds, and the verdict. The τ = 1e-6 row runs with
`[nevpt2_response] symmetry_gate = false` (GATE_OFF), every other row with
the gate on. L-RSB (`--lrsb`, #4969) runs response_tolerance 1e-10, 1e-7
and 1e-6 alone (LRSB_RESPONSE), its ‖b^x‖ over BX_ATOMS atoms' coordinates.

    tolerances.py run [--binary B] [--lrsb DIR]   # under the card's lock
    tolerances.py table                           # writes tolerances.md

The response_tolerance rows' bar is τ ‖b^x‖ / μ_min: μ_min is the Z-vector
probe's Rayleigh quotient ρ (its debug line, an upper bound on H̃'s lowest
eigenvalue that the probe drives down to it), and ‖b^x‖ the largest
derivative right-hand side's norm over the 3N coordinates. Nothing in the
binary prints b^x, so `run` measures it by a forward difference: one CASSCF
per coordinate at the tightest run's point moved H bohr, started from that
run's orbitals and CI, whose first macro iteration's ‖g‖ is the CI-relaxed
orbital gradient there, H ‖b̃^x‖ to first order (‖g‖ at the point itself is
the step's conv_tol_grad or under). Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REDUNDANCY = ROOT / "experimental" / "step_redundancy"
RUNS = HERE / "runs"

BOHR = 0.529177210903  # Å per bohr, CODATA 2018
# The forward difference's step for b^x, bohr: the second-order term is
# H ‖∂²g‖ / 2 against ‖b‖, about 1 % here, and the converged point's own
# ‖g‖ (≤ 1e-6) is 1e-4 of H ‖b‖ at ‖b‖ ~ 1.
H_BX = 0.01

RESPONSE = (1e-10, 1e-9, 1e-8, 1e-7, 1e-6)
GRAD = (1e-8, 1e-7, 1e-6, 1e-5)
RESPONSE_DEFAULT = 1e-10
# The response_tolerance rows run with `[nevpt2_response] symmetry_gate =
# false`: at 1e-6 the Lagrangian's symmetry gate refuses X^L (2.68e-8 past
# its 1e-8, #4921), so the row has no gradient to compare with the gate on.
GATE_OFF = (1e-6,)
# L-RSB's rows (#4969): the issue's three settings, about 30 minutes of the
# card. No conv_tol_grad sweep: decapentaene's shows it no lever.
LRSB_RESPONSE = (1e-10, 1e-7, 1e-6)
# L-RSB's ‖b^x‖ is taken over the coordinates of the BX_ATOMS atoms with the
# loosest row's largest |Δg|, not all 3N (183 CASSCFs): Δg_x = Δλ · b^x, so
# they are where b^x is large along Δλ, and a subset's largest is under the
# whole set's, so its bar is the tighter side.
BX_ATOMS = 4
# The Z-vectors' products at the chosen setting against the tightest run's
# (#4969's acceptance): decapentaene's 69 / 88 = 0.78 less a margin.
PRODUCTS_RATIO = 0.85

# The verdict's bars (#4852): the gradient's error in hartree/bohr, a chosen
# stand-in for what a 0.5 fs integrator needs, and the coupling's relative.
GRADIENT_BAR = 1e-6
COUPLING_BAR = 1e-6
# The tightest run's QD energies against redundancy.md's `cold`, hartree.
ENERGY_BAR = 1e-10

NS = 1e-9
# `[resources] host_compute_threads` in every config `run` writes.
THREADS = 8


class System:
    def __init__(
        self,
        name,
        title,
        base,
        converged,
        xyz,
        carried_grad,
        units,
        response=RESPONSE,
        grads=GRAD,
    ):
        self.name = name  # runs/<name>/
        self.title = title
        self.base = base  # run 0's config text, minus input/output/xyz
        self.converged = converged  # the converged run it is carried from
        self.xyz = xyz  # the step's geometry
        self.carried_grad = carried_grad  # the step's conv_tol_grad
        self.units = units  # the xyz's units: "angstrom" or "bohr"
        self.response = response  # the response_tolerance sweep
        self.grads = grads  # the conv_tol_grad sweep, () for none

    def runs(self) -> dict[str, tuple[float, float]]:
        """Each distinct run's name and (response_tolerance, conv_tol_grad).
        The response sweep's tightest run is the conv_tol_grad sweep's run
        at the step's value, so the two share it."""
        out = {}
        for tau in self.response:
            out[run_name(tau, self.carried_grad)] = (tau, self.carried_grad)
        for grad in self.grads:
            out.setdefault(run_name(RESPONSE_DEFAULT, grad), (RESPONSE_DEFAULT, grad))
        return out


def run_name(tau: float, grad: float) -> str:
    return f"rt{tau:.0e}_ctg{grad:.0e}"


def body_of(text: str) -> list[str]:
    """`text`'s lines from its first table, with no `xyz`, and no `[casscf]`
    `response_tolerance` or `conv_tol_grad` (each run sets its own)."""
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("["))
    return [
        line
        for line in lines[first:]
        if not line.startswith(("xyz", "response_tolerance", "conv_tol_grad"))
    ]


def config(system: System, out: str, xyz: Path, casscf: dict, extra: str) -> str:
    lines = []
    for line in body_of(system.base):
        if line.split("=")[0].strip() in casscf:
            continue  # the run's own value (L-RSB's step sets max_cycle)
        lines.append(line)
        if line.startswith("[molecule]"):
            lines.append(f'xyz = "{xyz}"')
        if line.startswith("[casscf]"):
            lines += [f"{k} = {v}" for k, v in casscf.items()]
    lines = [
        f"host_compute_threads = {THREADS}"
        if line.startswith("host_compute_threads")
        else line
        for line in lines
    ]
    head = (
        f"# {system.title}: written by tolerances.py\n"
        f'input = "{system.converged}"\noutput = "{out}"\n'
    )
    return head + extra + "\n".join(lines) + "\n"


def decapentaene() -> System:
    step = (REDUNDANCY / "step_0.toml").read_text()
    return System(
        "decapentaene",
        "Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT",
        step,
        RUNS / "decapentaene" / "converged",
        REDUNDANCY / "moved.xyz",
        1e-6,  # step_0.toml sets none: the default
        "angstrom",
    )


def lrsb(sim: Path) -> System:
    md = sim / "md_step"
    carried = (md / "lrsb_carried.toml").read_text()
    step = (
        carried
        + "\n[gradient]\nroot = 0\n\n[nac]\nstates = [0, 1]\n"
        + "\n[resources]\nhost_compute_threads = 8\n"
    )
    grad = float(re.search(r"conv_tol_grad\s*=\s*(\S+)", carried).group(1))
    return System(
        "lrsb",
        "L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT (not gated)",
        step,
        (sim / "261213" / "02_energy" / "out").resolve(),
        (md / "lrsb_md.xyz").resolve(),
        grad,
        "angstrom",
        LRSB_RESPONSE,
        (),
    )


STEP_HEAD = 'log_level = "debug"\nsync_stages = true\n\n'
GATE_OFF_TABLE = "[nevpt2_response]\nsymmetry_gate = false\n\n"


def gate_off(tau: float, grad: float, system: System) -> bool:
    """Whether the run at (tau, grad) is a response row run with the
    Lagrangian's symmetry gate off."""
    return tau in GATE_OFF and grad == system.carried_grad


# ---------------------------------------------------------------- the runs


def run_one(binary: Path, config_path: Path) -> bool:
    log = config_path.with_suffix(".log")
    print(f"running {config_path} -> {log}", flush=True)
    with log.open("w") as out:
        code = subprocess.call(
            [str(binary), str(config_path)], stdout=out, stderr=subprocess.STDOUT
        )
    if code != 0:
        print(f"  {config_path.name} exited {code}; see {log}", flush=True)
    return code == 0


def read_xyz(path: Path) -> tuple[list[str], list[str], list[list[float]]]:
    lines = path.read_text().splitlines()
    n = int(lines[0])
    head = lines[:2]
    symbols, coords = [], []
    for line in lines[2 : 2 + n]:
        f = line.split()
        symbols.append(f[0])
        coords.append([float(x) for x in f[1:4]])
    return head, symbols, coords


def displaced(path: Path, atom: int, axis: int, into: Path) -> Path:
    head, symbols, coords = read_xyz(path)
    coords[atom][axis] += H_BX * BOHR
    into.write_text(
        f"{len(symbols)}\n{head[1]} (atom {atom} axis {'xyz'[axis]} +{H_BX} bohr)\n"
        + "".join(
            f"{s} {c[0]:.10f} {c[1]:.10f} {c[2]:.10f}\n"
            for s, c in zip(symbols, coords, strict=True)
        )
    )
    return into


def cmd_run(args: argparse.Namespace) -> None:
    binary = Path(args.binary).resolve()
    global THREADS
    THREADS = args.threads
    systems = [decapentaene()]
    if args.lrsb:
        systems.append(lrsb(Path(args.lrsb)))
    else:
        print("L-RSB skipped: no --lrsb <dir>")
    for system in systems:
        here = RUNS / system.name
        here.mkdir(parents=True, exist_ok=True)
        if system.name == "decapentaene" and not system.converged.exists():
            text = (REDUNDANCY / "converged.toml").read_text()
            text = re.sub(
                r"^output = .*$", f'output = "{system.converged}"', text, flags=re.M
            )
            text = re.sub(
                r"^xyz = .*$",
                f'xyz = "{(ROOT / "tests" / "data" / "decapentaene.xyz")}"',
                text,
                flags=re.M,
            )
            path = here / "converged.toml"
            path.write_text(text)
            if not run_one(binary, path):
                sys.exit("the converged run failed")
        for name, (tau, grad) in system.runs().items():
            if (here / name / "timing.json").exists():
                print(f"{system.name}/{name} is in runs/ already: not run again")
                continue
            path = here / f"{name}.toml"
            casscf = {
                "response_tolerance": f"{tau:.0e}",
                "conv_tol_grad": f"{grad:.0e}",
            }
            head = STEP_HEAD + (GATE_OFF_TABLE if gate_off(tau, grad, system) else "")
            path.write_text(config(system, str(here / name), system.xyz, casscf, head))
            run_one(binary, path)
        bx_runs(binary, system, here)


def bx_runs(binary: Path, system: System, here: Path) -> None:
    """b^x by forward difference, one CASSCF a coordinate (the module's
    docstring), started from the tightest run's files."""
    tight = here / run_name(system.response[0], system.carried_grad)
    if not (tight / "casscf.json").exists():
        print("b^x skipped: the tightest run has no files")
        return
    bx = here / "bx"
    bx.mkdir(exist_ok=True)
    _, symbols, _ = read_xyz(system.xyz)
    atoms = range(len(symbols))
    if system.name == "lrsb":
        atoms = bx_atoms(system, here)
        if atoms is None:
            print("b^x skipped: the loosest run has no gradient")
            return
        print(f"b^x over atoms {atoms} (the loosest row's largest |Δg|)")
    start = System(
        system.name, system.title, system.base, tight, system.xyz, 1.0, system.units
    )
    # Energy only: no [nevpt2], [gradient] or [nac]; two macro iterations,
    # the loop's least, under bars that the first one meets.
    base = "\n".join(
        line
        for line in system.base.splitlines()
        if not line.startswith(("log_level", "sync_stages"))
    )
    base = base.split("[nevpt2]")[0]
    start.base = base + "\n[resources]\nhost_compute_threads = 8\n"
    for atom in atoms:
        for axis in range(3):
            name = f"{atom:02d}{'xyz'[axis]}"
            if (bx / f"{name}.log").exists() and first_gradient(bx / f"{name}.log"):
                continue
            xyz = displaced(system.xyz, atom, axis, bx / f"{name}.xyz")
            casscf = {"conv_tol": "1.0", "conv_tol_grad": "1.0", "max_cycle": "2"}
            path = bx / f"{name}.toml"
            path.write_text(config(start, str(bx / name), xyz, casscf, "\n"))
            run_one(binary, path)


def bx_atoms(system: System, here: Path) -> list[int] | None:
    """The BX_ATOMS atoms with the largest |Δg| of the loosest response row
    against the tightest, by their largest component."""
    tight = here / run_name(system.response[0], system.carried_grad)
    loose = here / run_name(system.response[-1], system.carried_grad)
    if not (tight / "gradient.npy").exists() or not (loose / "gradient.npy").exists():
        return None
    a, b = npy(loose / "gradient.npy"), npy(tight / "gradient.npy")
    per = [
        max(abs(a[3 * i + k] - b[3 * i + k]) for k in range(3))
        for i in range(len(a) // 3)
    ]
    return sorted(sorted(range(len(per)), key=lambda i: -per[i])[:BX_ATOMS])


# ---------------------------------------------------------------- reading


def npy(path: Path) -> list[float]:
    """A little-endian float64 .npy's values, flat, in its own order."""
    data = path.read_bytes()
    if data[:6] != b"\x93NUMPY":
        sys.exit(f"{path}: not a .npy")
    major = data[6]
    if major == 1:
        hlen = struct.unpack("<H", data[8:10])[0]
        start = 10 + hlen
    else:
        hlen = struct.unpack("<I", data[8:12])[0]
        start = 12 + hlen
    header = data[start - hlen : start].decode("latin1")
    if "'<f8'" not in header:
        sys.exit(f"{path}: {header} is not <f8")
    body = data[start:]
    return list(struct.unpack(f"<{len(body) // 8}d", body))


def first_gradient(log: Path) -> float | None:
    """The first macro iteration's ‖g‖ in a CASSCF's log."""
    for line in log.read_text().splitlines():
        if m := re.search(r"macro\s+1\s+E = \S+\s+dE = \S+\s+\|g\| = (\S+)", line):
            return float(m.group(1))
    return None


def node(step: dict, path: tuple[str, ...]) -> dict | None:
    for name in path:
        kids = [c for c in step.get("scopes", []) if c["name"] == name]
        if not kids:
            return None
        step = kids[0]
    return step


ZVECTORS = (
    ("lagrangian", "Z-vector"),
    ("lagrangian", "h_PQ lagrangian", "Z-vector"),
    ("lagrangian", "d^CAS and d^PT2"),
)


def read_run(run: Path) -> dict:
    """One run's numbers, or {"failed": why} when it has no result."""
    log = run.with_suffix(".log")
    if not (run / "timing.json").exists() or not (run / "nac.npy").exists():
        tail = ""
        if log.exists():
            lines = log.read_text().splitlines()
            errors = [line for line in lines if "] [error] [" in line]
            tail = errors[-1].split("] ", 4)[-1] if errors else lines[-1]
        return {"failed": tail[:300]}
    text = log.read_text()
    timing = json.loads((run / "timing.json").read_text())
    steps = {s["name"]: s for s in timing["steps"]}
    response = steps["nevpt2_response"]
    jk, zsec = 0, 0.0
    for path in ZVECTORS:
        here = node(response, path)
        if here is None:
            sys.exit(f"{run}: no scope {path}")
        zsec += here["total"] * NS
        jk += sum(c["count"] for c in here.get("scopes", []) if c["name"] == "contract")
    probes = [
        (float(m.group(1)), int(m.group(2)))
        for m in re.finditer(
            r"probe column: ρ (\S+) over .* after (\d+) products", text
        )
    ]
    own = [
        int(m) for m in re.findall(r"CP-CASSCF's columns .* after (\d+) products", text)
    ]
    sigmas = [
        int(a) + int(b)
        for a, b in re.findall(
            r"the Z-vector: .*sigmas (\d+) in the solves \+ (\d+) for H'c", text
        )
    ]
    macro = re.search(r"casscf: .*; (\d+) macro iterations", text)
    gradient = json.loads((run / "gradient.json").read_text())
    nac = json.loads((run / "nac.json").read_text())
    return {
        "gradient": npy(run / "gradient.npy"),
        "coupling": npy(run / "nac.npy"),
        "energies": gradient["eigenvalues"],
        "rho": min(p[0] for p in probes),
        "products": sum(p[1] for p in probes) + sum(own),
        "own": own,
        "probes": [p[1] for p in probes],
        "solve_products": nac["products"],
        "jk": jk,
        "sigmas": sigmas,
        "macro": int(macro.group(1)),
        "casscf_s": steps["casscf"]["run"] * NS,
        "response_s": response["run"] * NS,
        "zvector_s": zsec,
        "steps_s": sum(s["run"] for s in timing["steps"]) * NS,
    }


def max_delta(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def coupling_delta(a: list[float], ref: list[float]) -> tuple[float, int]:
    """The coupling's largest |Δ| over max |ref|, a's sign aligned to ref's
    (a state's phase is free between runs), and that sign."""
    sign = 1 if sum(x * y for x, y in zip(a, ref, strict=True)) >= 0 else -1
    scale = max(abs(y) for y in ref)
    return max(abs(sign * x - y) for x, y in zip(a, ref, strict=True)) / scale, sign


def redundancy_energies() -> list[float]:
    """redundancy.md's `cold` QD energies, decapentaene's acceptance line:
    run 0's input (#4981's settings, cold, at 1e-10) in one run (#4986)."""
    text = (REDUNDANCY / "redundancy.md").read_text()
    m = re.search(r"QD energies \[[^\]]*\] against `cold`'s (\[[^\]]*\])", text)
    if m is None:
        sys.exit("redundancy.md quotes no `cold` QD energies")
    return json.loads(m.group(1))


def bx_norm(here: Path) -> tuple[float, str, int] | None:
    """The largest ‖b̃^x‖ over the coordinates, its coordinate, and how
    many coordinates were read; None with none."""
    bx = here / "bx"
    best, count = None, 0
    for log in sorted(bx.glob("*.log")) if bx.exists() else []:
        g = first_gradient(log)
        if g is None:
            continue
        count += 1
        if best is None or g / H_BX > best[0]:
            best = (g / H_BX, log.stem)
    return None if best is None else (best[0], best[1], count)


def fmt(x: float) -> str:
    return f"{x:.2e}"


def table(system: System) -> tuple[list[str], list[str], bool]:
    """The system's section, its acceptance lines, and whether every gated
    line passed (L-RSB's lines are not gated)."""
    here = RUNS / system.name
    runs = {name: read_run(here / name) for name in system.runs()}
    lines = [f"### {system.title}", ""]
    acc: list[str] = []
    ok = True
    tight = run_name(system.response[0], system.carried_grad)
    bx = bx_norm(here)
    gated = system.name == "decapentaene"

    def row(label: str, name: str, ref: dict) -> tuple[str, dict]:
        r = runs[name]
        if "failed" in r:
            why = r["failed"].replace("|", "\\|")
            return f"| {label} | refused: {why} |" + " |" * 11, r
        dg = max_delta(r["gradient"], ref["gradient"])
        dc, sign = coupling_delta(r["coupling"], ref["coupling"])
        de = max_delta(r["energies"], ref["energies"])
        r.update(dg=dg, dc=dc, de=de)
        sig = sum(r["sigmas"])
        flip = "" if sign > 0 else " (−)"
        return (
            f"| {label} | {fmt(dg)} | {fmt(dc)}{flip} | {fmt(de)} "
            f"| {r['products']} ({'+'.join(map(str, r['own']))}) | {r['jk']} "
            f"| {sig} | {r['macro']} | {r['rho']:.4e} "
            f"| {r['casscf_s']:.2f} | {r['zvector_s']:.2f} | {r['response_s']:.2f} "
            f"| {r['steps_s']:.2f} |",
            r,
        )

    header = (
        "| {} | max \\|Δg\\| Eh/bohr | max \\|Δd\\| / max \\|d\\| | max \\|ΔE\\| Eh "
        "| H̃ products (the solves' own) | J/K | sigmas (two solves) | macro | ρ "
        "| CASSCF s | Z-vectors s | nevpt2_response s | steps s |"
    )
    rule = "|---" * 13 + "|"
    verdict = {}
    sweeps = [("response_tolerance", system.response, tight, "tau")]
    if system.grads:
        sweeps.append(
            (
                "conv_tol_grad",
                system.grads,
                run_name(RESPONSE_DEFAULT, system.grads[0]),
                "grad",
            )
        )
    for sweep, values, ref_name, key in sweeps:
        ref = runs[ref_name]
        other = (
            f"conv_tol_grad {system.carried_grad:.0e}"
            if key == "tau"
            else f"response_tolerance {RESPONSE_DEFAULT:.0e}"
        )
        lines += [
            f"`[casscf] {sweep}`, {other}, against the {ref_name} run:",
            "",
            header.format(sweep),
            rule,
        ]
        if "failed" in ref:
            lines += [f"| the reference failed: {ref['failed']} |", ""]
            ok = False
            continue
        loosest = None
        for v in values:
            name = (
                run_name(v, system.carried_grad)
                if key == "tau"
                else run_name(RESPONSE_DEFAULT, v)
            )
            off = key == "tau" and gate_off(v, system.carried_grad, system)
            label = f"{v:.0e}" + (" (gate off)" if off else "")
            text, r = row(label, name, ref)
            lines.append(text)
            if (
                "failed" not in r
                and r["dg"] <= GRADIENT_BAR
                and r["dc"] <= COUPLING_BAR
            ):
                loosest = (v, off, name)
            if key == "tau" and v != system.response[0]:
                if bx is None:
                    acc.append(f"- response_tolerance {v:.0e}: no ‖b^x‖: FAIL")
                    ok &= not gated
                    continue
                if "failed" in r:
                    # The binary's own refusal, not a wrong gradient: the
                    # row has no gradient to hold to the bar.
                    acc.append(
                        f"- response_tolerance {v:.0e}: refused by the binary, "
                        f"no gradient to hold to the bar: {r['failed']}"
                    )
                    continue
                bar = v * bx[0] / ref["rho"]
                good = r["dg"] <= bar
                ok &= good or not gated
                acc.append(
                    f"- response_tolerance {label}: max |Δg| {fmt(r['dg'])} Eh/bohr "
                    "against "
                    f"τ ‖b^x‖ / μ_min = {v:.0e} × {bx[0]:.3e} / {ref['rho']:.4e} = "
                    f"{fmt(bar)}: {'pass' if good else 'FAIL'}"
                )
        verdict[key] = loosest
        lines.append("")
    rt, ct = verdict.get("tau"), verdict.get("grad")
    says = (
        f"the loosest `response_tolerance` is {rt[0]:.0e}"
        + (" (with `[nevpt2_response] symmetry_gate = false`)" if rt[1] else "")
        if rt
        else "no `response_tolerance` meets them"
    )
    says += (
        f", and the loosest `conv_tol_grad` {ct[0]:.0e}"
        if ct
        else ", and no `conv_tol_grad`"
        if system.grads
        else ""
    )
    lines.append(
        f"**Verdict:** against a gradient error at or under {GRADIENT_BAR:.0e} "
        f"hartree/bohr and a coupling error at or under {COUPLING_BAR:.0e} relative, "
        f"{says}."
    )
    lines.append("")
    if rt and not gated and "failed" not in runs[tight]:
        # #4969: the chosen setting's products against the tightest run's.
        ref, r = runs[tight], runs[rt[2]]
        ratio = r["products"] / ref["products"]
        acc.append(
            f"- the Z-vectors' H̃ products at {rt[0]:.0e}: {r['products']} against "
            f"{ref['products']} at {system.response[0]:.0e}, {ratio:.2f} of it, "
            f"against at most {PRODUCTS_RATIO}: "
            f"{'pass' if ratio <= PRODUCTS_RATIO else 'FAIL'}"
        )
    if bx:
        what = (
            f"the largest of {bx[2]} coordinates' forward differences"
            if gated
            else f"the largest of the {bx[2]} coordinates of the {BX_ATOMS} atoms "
            "with the loosest row's largest |Δg|, forward differences"
        )
        acc.insert(
            0,
            f"- ‖b^x‖: {what} at {H_BX} bohr, {bx[0]:.4e} "
            f"(atom {int(bx[1][:2])} {bx[1][2]}); "
            f"μ_min, the probe's ρ, {runs[tight].get('rho', float('nan')):.4e}",
        )
    else:
        acc.insert(0, "- ‖b^x‖: no forward-difference run in runs/: FAIL")
        ok &= not gated
    if gated:
        ref = runs[tight]
        if "failed" not in ref:
            want = redundancy_energies()
            de = max_delta(ref["energies"], want)
            good = de <= ENERGY_BAR
            ok &= good
            acc.append(
                f"- the tightest run's QD energies {ref['energies']} against "
                "redundancy.md's "
                f"`cold` {want}: max |ΔE| {fmt(de)} hartree against {ENERGY_BAR:.0e}: "
                f"{'pass' if good else 'FAIL'}"
            )
    return lines, acc, ok


HEADER = """# The carried step's solver tolerances

Written by `tolerances.py table` from `runs/` (`README.md` says how they were
run). Each row is run 0 of the carried step (state 0's gradient and the
coupling ⟨0|d1/dR⟩) at one `[casscf] response_tolerance` or `conv_tol_grad`,
against its sweep's tightest run: the gradient's largest |Δ| (hartree/bohr),
the coupling's largest |Δ| over its largest element ("(−)": its sign flipped
against the reference's, a state's phase, and aligned before the
difference), and the QD energies' largest |Δ|. The counts are the three
Z-vectors' (the state's Lagrangian, h_PQ's and d^CAS + d^PT2's): products of
H̃, the probes' 11 or 20 each among them and the solves' own in brackets;
the J/K passes (the `contract` scopes under the three Z-vector scopes); and
the sigmas of the two solves the log counts (the state's and h_PQ's; the
d^CAS + d^PT2 solve logs none). ρ is the probe column's Rayleigh quotient,
μ_min in the bar. The seconds are `timing.json`'s, under `sync_stages`.
"(gate off)" marks a row run with `[nevpt2_response] symmetry_gate = false`,
the Lagrangian's symmetry gate off; every other row has it on."""


def cmd_table(args: argparse.Namespace) -> None:
    body, acc, ok = table(decapentaene())
    text = [
        HEADER,
        "",
        *body,
        "Acceptance (`tolerances.py table`'s check):",
        "",
        *acc,
        "",
    ]
    if (RUNS / "lrsb").exists():
        sim = Path(args.lrsb) if args.lrsb else None
        if sim is None:
            sys.exit("runs/lrsb exists: name its inputs with --lrsb")
        lbody, lacc, _ = table(lrsb(sim))
        text += [*lbody, "Acceptance (#4969's, not gated):", "", *lacc, ""]
    else:
        text += ["### L-RSB", "", "Not run: no `--lrsb <dir>` run in `runs/lrsb/`.", ""]
    (HERE / "tolerances.md").write_text("\n".join(text))
    print("\n".join(acc))
    if not ok:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run the sweeps' configs")
    run.add_argument(
        "--binary", default=str(ROOT / "target" / "release" / "free-breakfast")
    )
    run.add_argument("--lrsb", help="L-RSB's inputs, .temp/nevpt2/rsb/sim/")
    run.add_argument(
        "--threads", type=int, default=8, help="[resources] host_compute_threads"
    )
    run.set_defaults(func=cmd_run)
    tab = sub.add_parser("table", help="write tolerances.md from runs/")
    tab.add_argument("--lrsb", help="L-RSB's inputs, as run was given them")
    tab.set_defaults(func=cmd_table)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
