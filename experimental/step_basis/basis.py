"""The carried step over three orbital sets (#7697): cc-pVDZ, cc-pVDZ with no
p on hydrogen, and 6-31G*. `README.md` says what it found.

    basis.py sets                              write the cut set beside this file
    basis.py run --system S [--sets a,b] [--lrsb DIR] [--timeout S]
    basis.py plans --lrsb DIR                  full L-RSB's plans, both cards
    basis.py read --system S [--lrsb DIR]      the runs into basis.json
    basis.py page                              write tables.md from it

A system is ../step_redundancy's (`workstation.py`), its cc-pVDZ configs
unchanged. PSB3 and decapentaene run the path to `step`, the L-RSB geometry
`converged` and `cold`, on the gfx1200, one hold of the card's lock a run,
under runs/basis/<system>/<set>/ of that harness's runs/. Needs numpy and
PySCF: `uv run --group tools python experimental/step_basis/basis.py`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / n) for n in ("step_redundancy", "device_lambda")]
sys.path.append(str(HERE.parent / "step_aux"))
import aux  # noqa: E402
import ledger  # noqa: E402
import sizing  # noqa: E402
import workstation as ws  # noqa: E402

RUNS = ws.RUNS / "basis"
RECORD, PAGE = HERE / "basis.json", HERE / "tables.md"
CARD = "hip"
REF, CUT, POPLE = "dz", "dz-no-hp", "6-31gs"
CARRIED = ledger.ROOT / "data" / "basis"
# A set's title, what `[basis] name` says, and its document.
SETS = {
    REF: ("cc-pVDZ", "cc-pvdz", CARRIED / "cc-pVDZ.json"),
    CUT: (
        "cc-pVDZ, no p on H",
        str(HERE / "cc-pVDZ-no-H-p.json"),
        HERE / "cc-pVDZ-no-H-p.json",
    ),
    POPLE: ("6-31G* (5D)", "6-31g*", CARRIED / "6-31gstar.json"),
}
PATH = ("converged", "earlier", "previous", "step")
RUNS_OF = {"psb3": PATH, "decapentaene": PATH, "lrsb-cas10": ("converged", "cold")}
ODD = ("z", "xz", "yz")  # the functions odd in z
Z = {"H": "1", "C": "6", "N": "7"}
# The GH200's step by stage, ../step_redundancy/README.md's "The measured state".
TARGET = {
    "The class walks backwards": 20.0,
    "The CASSCF": 17.0,
    "The Z-vectors": 16.6,
    "The derivative pass": 9.4,
    "The right-hand sides (orbital sources, z^c and Φ)": 8.3,
}


def cmd_sets(_args) -> None:
    """cc-pVDZ's H, C and N, hydrogen's p shell left out."""
    source = json.loads(SETS[REF][2].read_text())
    elements = {z: source["elements"][z] for z in Z.values()}
    hydrogen = elements[Z["H"]]
    hydrogen["electron_shells"] = [
        s for s in hydrogen["electron_shells"] if s["angular_momentum"] == [0]
    ]
    source |= {
        "name": SETS[CUT][0],
        "names": [SETS[CUT][0]],
        "description": "cc-pVDZ without hydrogen's p shell (step_basis, #7697)",
        "elements": elements,
    }
    SETS[CUT][2].write_text(json.dumps(source, indent=1) + "\n")


# ------------------------------------------------------- the sets' overlaps


def molecule(name: str, xyz: Path):
    """PySCF's molecule over the set's own document, and each of the crates'
    AOs' place in it: PySCF sorts an atom's shells by l, the crates keep the
    document's order. A function's norm is within 3e-6 of theirs. The charge
    does not matter to an overlap."""
    from pyscf import gto

    names, at = ledger.read_xyz(xyz)
    elements = json.loads(SETS[name][2].read_text())["elements"]
    shells = {}
    for symbol in set(names):
        shells[symbol] = []
        for s in elements[Z[symbol]]["electron_shells"]:
            momenta, powers = s["angular_momentum"], map(float, s["exponents"])
            powers = list(powers)
            for k, c in enumerate(s["coefficients"]):
                rows = zip(powers, map(float, c), strict=True)
                shell = [momenta[k if len(momenta) > 1 else 0]]
                shells[symbol].append(shell + [[e, x] for e, x in rows if x])
    mol = gto.M(
        atom=list(zip(names, at, strict=True)), basis=shells, unit="Angstrom", spin=None
    )
    order, start = [], 0
    for symbol in names:
        momenta = [s[0] for s in shells[symbol]]
        place = [0] * len(momenta)
        for k in sorted(range(len(momenta)), key=momenta.__getitem__):
            place[k], start = start, start + 2 * momenta[k] + 1
        for momentum, first in zip(momenta, place, strict=True):
            order += range(first, first + 2 * momentum + 1)
    return mol, order


def overlap(a: str, b: str, xyz: Path) -> np.ndarray:
    """<a's AO | b's AO>, both in the crates' order."""
    from pyscf import gto

    (m, rows), (n, columns) = molecule(a, xyz), molecule(b, xyz)
    return gto.intor_cross("int1e_ovlp", m, n)[np.ix_(rows, columns)]


def check_order(name: str, xyz: Path, c: np.ndarray) -> None:
    """`c`, a run's orbitals, orthonormal in this file's overlap: a wrong AO
    order fails here."""
    s = overlap(name, name, xyz)
    off = np.abs(c.T @ s @ c - np.eye(c.shape[1])).max()
    if off > 1e-4:
        sys.exit(f"{name}: C^T S C is {off:.1e} off 1")


def orthonormal(c: np.ndarray, s: np.ndarray) -> np.ndarray:
    """c's columns by Löwdin in the metric s."""
    w, u = np.linalg.eigh(c.T @ s @ c)
    return c @ (u / np.sqrt(w)) @ u.T


# --------------------------------------------------- the active space, a set


def pi_orbitals(name: str, xyz: Path, run: Path, ncas: int) -> list[int]:
    """The planar polyene's active list in an SCF's order: every occupied π
    orbital and the lowest virtual ones, π by the weight on the functions odd
    in z, the molecule's plane being z = 0. Over cc-pVDZ it is
    converged.toml's list."""
    mol, order = molecule(name, xyz)
    labels = mol.ao_labels(fmt=False)
    odd = [k for k, at in enumerate(order) if labels[at][3] in ODD]
    c = np.load(run / "orbitals.npy")
    check_order(name, xyz, c)
    s = overlap(name, name, xyz)[np.ix_(odd, odd)]
    weight = np.einsum("pi,pq,qi->i", c[odd], s, c[odd])
    return np.flatnonzero(weight > 0.5)[:ncas].tolist()


def projected_start(name: str, xyz: Path, source: Path, sizes, into: Path) -> dict:
    """The reference's start written over another set: its core, then its
    active orbitals, each projected onto the set and orthonormalized with the
    blocks before it projected out; the virtuals are the rest of the set. The
    CI guess is the reference's. Returns each block's smallest overlap with
    the orbitals it came from."""
    into.mkdir(parents=True, exist_ok=True)
    n_core, n_act = sizes
    s, sx = overlap(name, name, xyz), overlap(name, REF, xyz)
    old = np.load(source / "casscf_orbitals.npy")
    new, kept = np.zeros((len(s), 0)), {}
    for block, a, b in (("core", 0, n_core), ("active", n_core, n_core + n_act)):
        c = np.linalg.solve(s, sx @ old[:, a:b])
        c = orthonormal(c - new @ (new.T @ s @ c), s)
        kept[block] = float(np.linalg.svd(c.T @ sx @ old[:, a:b])[1].min())
        new = np.hstack([new, c])
    half = np.linalg.cholesky(s)  # s = half half^T
    rest = np.linalg.svd(half.T @ new, full_matrices=True)[0][:, new.shape[1] :]
    new = np.hstack([new, np.linalg.solve(half.T, rest)])
    np.save(into / "casscf_orbitals.npy", np.asfortranarray(new))
    shutil.copy(source / "casscf_ci.npy", into / "casscf_ci.npy")
    (into / "start.json").write_text(json.dumps(kept) + "\n")
    return kept


# ---------------------------------------------------------------- the runs


def one(into: Path, run: str, config: dict, timeout: int) -> None:
    """One run under the card's lock, `timeout` inside it: a wedged card
    (#477) ends the run, not the queue."""
    if (into / run / "timing.json").exists():
        print(f"{into / run} is there already: not run again")
        return
    path, log = into / f"{run}.toml", into / f"{run}.log"
    path.write_text(ledger.toml_text(config, f"# {run}: written by basis.py"))
    me = ["timeout", "-k", "30", str(timeout), sys.executable]
    me += [str(Path(ledger.__file__)), "exec", ws.head(), CARD]
    me += [str(ws.binary_of(CARD)), str(path), str(log)]
    code = ws.locked_call(CARD, me).returncode
    if code != 0:
        sys.exit(f"{path} failed ({code}); see {log}")
    meta = json.loads(log.with_suffix(".meta.json").read_text())
    print(f"{into.name} {run}: {meta['seconds']:.1f} s", flush=True)


def cmd_run(args) -> None:
    for name in args.sets.split(","):
        into = RUNS / args.system / name
        configs = dict(ws.configs(args.system, args.lrsb, into, None, CARD))
        first = configs["converged"]
        if name != REF:
            for config in configs.values():
                config["basis"]["name"] = SETS[name][1]
            xyz = Path(first["molecule"]["xyz"])
            if args.system == "decapentaene":
                scf = {k: first[k] for k in ("molecule", "basis", "eri", "resources")}
                scf |= {"output": str(into / "scf"), "scf": {"write": True}}
                one(into, "scf", scf, args.timeout)
                ncas = first["casscf"]["ncas"]
                first["casscf"]["active"] = pi_orbitals(name, xyz, into / "scf", ncas)
                print(name, "active", first["casscf"]["active"])
            if args.system == "lrsb-cas10":
                full, ncas = ws.definition(args.system, args.lrsb)["start"]
                record = json.loads((full / "casscf.json").read_text())
                electrons = 2 * record["n_core"] + record["nelecas"]
                sizes = (electrons - first["casscf"]["nelecas"]) // 2, ncas
                source = into / "reference_start"
                if not (source / "start.json").exists():
                    ws.smaller_start(full, ncas, source)
                kept = projected_start(name, xyz, source, sizes, into / "start")
                print(name, "start", kept)
        for run in RUNS_OF[args.system]:
            one(into, run, configs[run], args.timeout)


# ---------------------------------------------------------------- the plans


def cmd_plans(args) -> None:
    """Full L-RSB's carried step: as `ledger.py plans` a set, on each card at
    its default cap and at 8000 MiB, and the smallest cap accepted, no card
    visible."""
    got = {}
    for name in SETS:
        into = RUNS / "plans" / name
        into.mkdir(parents=True, exist_ok=True)
        source = tomllib.loads(ledger.CARRIED.read_text())
        xyz = Path(args.lrsb).resolve() / "md_step" / "lrsb_md.xyz"
        source["molecule"]["xyz"] = str(xyz)
        source["basis"]["name"] = SETS[name][1]
        source["input"] = source["casscf"]["earlier_input"] = str(into / "none")
        source["resources"] = {"host_compute_threads": ws.HOST_THREADS}
        (into / "source.toml").write_text(ledger.toml_text(source, "# plans' source"))
        dims = sizing.parse_table(
            sizing.plan(ws.binary_of(CARD), into / "source.toml", into)
        )
        staged = tomllib.loads((into / "config.toml").read_text())
        plans = {}
        for card, cap in ws.PLANS:
            text = ws.plan_text(card, cap, staged, into)
            plans[f"{ws.CARDS[card]}, {f'{cap} MiB' if cap else 'default cap'}"] = {
                "accepted": fits(text),
                "cap": aux.device_cell(text, "cap used"),
                "total": aux.device_cell(text, "total"),
                "claims": {
                    rank: [int(units), int(most), size]
                    for rank, _, units, most, _, size in ws.CLAIM.findall(text)
                },
            }
        low, high = 1, 1 << 15
        while high - low > 1:
            mid = (low + high) // 2
            accepted = fits(dry_plan(staged, mid, into))
            low, high = (low, mid) if accepted else (mid, high)
        got[name] = {
            "n_ao": dims["n_ao"],
            "n_aux": dims["n_aux"],
            "least_mib": high,
            "scratch": aux.device_cell(text, "scratch (packed)"),
            "outputs": aux.device_cell(text, "outputs (sum)"),
            "host": re.search(r"heap \+ pinned (\S+ \S+)", text).group(1),
            "plans": plans,
        }
        print(name, json.dumps(got[name], indent=1), flush=True)
    save("plans", got)


def fits(text: str) -> bool:
    """The plan's device side: its host side is what the box has free then."""
    return "device cap" not in text.split("memory budget:")[0]


def dry_plan(staged: dict, cap: int, into: Path) -> str:
    config = json.loads(json.dumps(staged))
    config["resources"]["device_cap_mib"] = cap
    path = into / "dry.toml"
    path.write_text(ledger.toml_text(config, "# the least cap: written by basis.py"))
    env = {**os.environ, "HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": ""}
    run = subprocess.run(
        [str(ws.binary_of(CARD)), str(path), "--budget-only"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return run.stdout + run.stderr


# ---------------------------------------------------------------- reading


def active_block(run: Path) -> np.ndarray:
    record = json.loads((run / "casscf.json").read_text())
    n_core, n_act = record["n_core"], record["ncas"]
    c = np.load(run / "casscf_orbitals.npy")
    return c[:, n_core : n_core + n_act]


# A Z-vector's residual by its pass; a solve starts at pass 0 and ends at its last.
RESIDUAL = re.compile(
    r"pass (\d+): .*'s unreduced residual (\S+) .* products, against (\S+)"
)


def last_residuals(log: str) -> list[list[float]]:
    """The run's last three solves', states 0 and 1's and h_PQ's."""
    ends: list[list[float]] = []
    for at, residual, bar in RESIDUAL.findall(log):
        if at != "0" and ends:
            ends.pop()
        ends.append([float(residual), float(bar)])
    return ends[-3:]


def state_overlaps(run: Path, ref: Path, m: np.ndarray) -> np.ndarray:
    """|<QD state i of ref | QD state j of run>| for i, j in 0, 1, over the
    active orbitals alone: `m`, the two actives' overlap, turned orthogonal,
    so the part outside the other set's active space is left out."""
    u, _, v = np.linalg.svd(m)
    m, n_act = u @ v, len(m)
    electrons = json.loads((run / "casscf.json").read_text())["nelecas"]
    bits = itertools.combinations(range(n_act), electrons // 2)
    at = np.array(sorted(bits, key=lambda c: sum(1 << k for k in c)))
    minors = np.linalg.det(m[at[:, None, :, None], at[None, :, None, :]])
    n = len(at)
    x, y = (
        np.load(r / "casscf_ci.npy").reshape(n, n, -1, order="F") for r in (ref, run)
    )
    moved = np.einsum("ik,klj,ml->imj", minors, y, minors, optimize=True)
    roots = np.einsum("kli,klj->ij", x, moved)
    s = aux.eigenvectors(ref).T @ roots @ aux.eigenvectors(run)
    return np.abs(s[:2, :2])


def along_hydrogens(dg: np.ndarray, xyz: Path) -> tuple[list, list]:
    """Δg against the X-H stretches, a state: its mean over the hydrogens of
    the H's component along its bond, outward (positive pulls the bond in),
    and the part of |Δg|^2 in the stretches' span."""
    names, at = ledger.read_xyz(xyz)
    at, along, stretches = np.array(at), [], []
    hydrogens = [k for k, n in enumerate(names) if n == "H"]
    for h in hydrogens:
        away = np.linalg.norm(at - at[h], axis=1)
        away[hydrogens] = np.inf
        heavy = away.argmin()
        bond = (at[h] - at[heavy]) / away[heavy]
        along.append(dg[:, h] @ bond)
        stretch = np.zeros(at.shape)
        stretch[h], stretch[heavy] = bond, -bond
        stretches.append(stretch.ravel())
    q = np.linalg.qr(np.array(stretches).T)[0]
    flat = dg.reshape(len(dg), -1)
    part = ((flat @ q) ** 2).sum(axis=1) / (flat**2).sum(axis=1)
    return np.mean(along, axis=0).tolist(), part.tolist()


def compare(names: tuple[str, str], run: Path, ref: Path, xyz: Path) -> dict:
    """`run` less `ref`, the reference: hartree, hartree/bohr, and the
    coupling as a part of ref's largest component, its sign aligned."""
    e, e0 = (np.array(ledger.qd_energies(r)) for r in (run, ref))
    g, g0 = (np.load(r / "gradient.npy") for r in (run, ref))
    d, d0 = (np.load(r / "nac.npy") for r in (run, ref))
    sign = 1.0 if np.vdot(d, d0) >= 0 else -1.0
    gap, gap0 = e[1] - e[0], e0[1] - e0[0]
    h, h0 = sign * d * gap, d0 * gap0
    a, a0 = active_block(run), active_block(ref)
    check_order(names[0], xyz, a)
    check_order(names[1], xyz, a0)
    m = a0.T @ overlap(names[1], names[0], xyz) @ a
    along, part = along_hydrogens(g - g0, xyz)
    norms = np.linalg.norm(d), np.linalg.norm(d0)
    return {
        "energy": (e - e0)[:2].tolist(),
        "gap_ev": float((gap - gap0) * aux.EV),
        "gradient_max": np.abs(g - g0).max(axis=(1, 2)).tolist(),
        "gradient_rms": np.sqrt(((g - g0) ** 2).mean(axis=(1, 2))).tolist(),
        "difference_max": float(np.abs((g[1] - g[0]) - (g0[1] - g0[0])).max()),
        "along_xh": along,
        "stretch_part": part,
        "coupling_max": float(np.abs(sign * d - d0).max() / np.abs(d0).max()),
        "coupling_norm": float(norms[0] / norms[1] - 1),
        "coupling_cos": float(sign * np.vdot(d, d0) / norms[0] / norms[1]),
        "h_max": float(np.abs(h - h0).max() / np.abs(h0).max()),
        "active": np.linalg.svd(m)[1].tolist(),
        "states": state_overlaps(run, ref, m).tolist(),
    }


def read_run(into: Path, last: str) -> dict:
    run = ws.Run(into, last)
    log = run.log.read_text()
    e = ledger.qd_energies(run.dir)
    g, d = np.load(run.dir / "gradient.npy"), np.load(run.dir / "nac.npy")
    casscf, first = (
        json.loads((into / r / "casscf.json").read_text()) for r in (last, "converged")
    )
    n_ao = len(np.load(run.dir / "casscf_orbitals.npy"))
    config = tomllib.loads((into / f"{last}.toml").read_text())
    return {
        "n_ao": n_ao,
        "n_virtual": n_ao - casscf["n_core"] - casscf["ncas"],
        "n_aux": int(aux.AUX.search(log).group(1)),
        "energies": e,
        "gap_ev": (e[1] - e[0]) * aux.EV,
        "gradient_max": np.abs(g).max(axis=(1, 2)).tolist(),
        "coupling_max": float(np.abs(d).max()),
        "casscf_gradient": casscf["gradient_norm"],
        "casscf_bar": config["casscf"].get("conv_tol_grad", 1e-6),
        "z_residuals": last_residuals(log),
        "converged_macro": first["macro_iterations"],
        "converged_gradient": first["gradient_norm"],
        "counts": run.counts(),
        "seconds": run.meta["seconds"],
        "guess": run.steps["guess"]["run"] * ledger.NS,
        "rows": {r[0]: r[2] for r in ws.stage_rows(run)},
    }


def active_list(into: Path) -> list[int]:
    config = tomllib.loads((into / "converged.toml").read_text())
    return config["casscf"].get("active", [])


def save(key: str, got: dict) -> None:
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    record[key] = got
    RECORD.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")


def cmd_read(args) -> None:
    into, last = RUNS / args.system, RUNS_OF[args.system][-1]
    xyz = ws.definition(args.system, args.lrsb)["x1"]
    got = {}
    for name in SETS:
        if not (into / name / last / "timing.json").exists():
            print(f"{name}: no `{last}`")
            continue
        got[name] = read_run(into / name, last)
        if active := active_list(into / name):
            got[name]["active"] = active
            rule = pi_orbitals(name, xyz, into / name / last, len(active))
            print(f"{name}: active {active}, the rule at `{last}` {rule}")
        if name != REF:
            pair = into / name / last, into / REF / last
            got[name]["against"] = compare((name, REF), *pair, xyz)
            print(name, json.dumps(got[name]["against"], indent=1))
    save(args.system, got)


# ---------------------------------------------------------------- the page


def errors(sets: dict) -> list[str]:
    rows = []
    for name, r in sets.items():
        if (c := r.get("against")) is None:
            continue
        rows.append(
            [
                SETS[name][0],
                f"{1000 * c['gap_ev']:+.1f}",
                aux.two(c["energy"]),
                aux.two(c["gradient_max"]),
                aux.two(c["gradient_rms"]),
                f"{c['difference_max']:.1e}",
                aux.two(c["along_xh"]),
                ", ".join(f"{100 * x:.0f} %" for x in c["stretch_part"]),
                f"{100 * c['coupling_max']:.2f} %",
                f"{100 * c['coupling_norm']:+.2f} %",
                f"{c['coupling_cos']:.5f}",
                f"{100 * c['h_max']:.2f} %",
                f"{min(c['active']):.4f}",
                f"{c['states'][0][0]:.5f}, {c['states'][1][1]:.5f}",
            ]
        )
    head = ["Set", "Δgap, meV", "ΔE, states 0, 1, hartree"]
    head += ["max \\|Δg\\|, states 0, 1, hartree/bohr", "rms Δg, states 0, 1"]
    head += ["max \\|Δ(g₁ - g₀)\\|", "Mean Δg along X-H, states 0, 1"]
    head += ["X-H stretches' part of \\|Δg\\|², states 0, 1"]
    head += ["Coupling, largest \\|Δ\\|", "Its norm", "Its cosine"]
    head += ["Coupling × gap, largest \\|Δ\\|", "Active orbitals, least overlap"]
    return aux.table([*head, "State overlaps, 0 and 1"], rows)


COUNTS = (
    ("AOs", lambda r: r["n_ao"]),
    ("Virtual orbitals", lambda r: r["n_virtual"]),
    (
        "Active, by SCF index",
        lambda r: ", ".join(map(str, r["active"])) if "active" in r else "frontier",
    ),
    ("Aux functions", lambda r: r["n_aux"]),
    ("QD gap, eV", lambda r: f"{r['gap_ev']:.5f}"),
    (
        "Largest gradient component, states 0, 1",
        lambda r: aux.two(r["gradient_max"]),
    ),
    ("Largest coupling component, 1/bohr", lambda r: f"{r['coupling_max']:.4f}"),
    (
        "CASSCF orbital gradient, `converged` and this run, each against its bar",
        lambda r: (
            f"{r['converged_gradient']:.1e}, {r['casscf_gradient']:.1e}"
            f" ({r['casscf_bar']:.0e})"
        ),
    ),
    ("CASSCF macros, `converged`", lambda r: r["converged_macro"]),
    ("CASSCF macros", lambda r: r["counts"]["macro"]),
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
        "Claims granted",
        lambda r: "<br>".join(
            f"`{k}` {g} of {m}, {b}" for k, g, m, b in r["counts"]["claims"]
        ),
    ),
    ("The steps' runs, s", lambda r: f"{r['counts']['runs_s']:.1f}"),
    ("Blocked in a sync, s", lambda r: f"{r['counts']['blocked_s']:.1f}"),
    ("`guess`, the SAD in it, ms", lambda r: f"{1000 * r['guess']:.1f}"),
    ("Load average at the start", lambda r: f"{r['counts']['load_start']:.1f}"),
)


def moved_rows(sets: dict) -> list[str]:
    """The stages that take 2 % of the reference's run or more: seconds, and
    the share of the reference's run."""
    ref = sets[REF]["rows"]
    whole = sum(ref.values())
    body = []
    for k in (k for k in ref if ref[k] >= 0.02 * whole):
        cells = (f"{r['rows'].get(k, 0):.2f}" for r in sets.values())
        body.append([k, f"{100 * ref[k] / whole:.1f} %", *cells])
    sums = (f"**{sum(r['rows'].values()):.2f}**" for r in sets.values())
    head = ["Stage, s", f"Share, {SETS[REF][0]}", *(SETS[n][0] for n in sets)]
    return aux.table(head, [*body, ["**Sum**", "", *sums]])


def stage_ratio(rows: dict, ref: dict, stage: str) -> float:
    per = [
        sum(s for k, s in r.items() if ledger.stage_of(k) == stage) for r in (rows, ref)
    ]
    return per[0] / per[1]


def projected(sets: dict) -> list[str]:
    """Computed: this system's stage ratios on the target card's shares."""
    others = [n for n in sets if n != REF]
    body, saved = [], dict.fromkeys(others, 0.0)
    for stage, share in TARGET.items():
        cells = []
        for n in others:
            ratio = stage_ratio(sets[n]["rows"], sets[REF]["rows"], stage)
            saved[n] += share * (1 - ratio)
            cells.append(f"× {ratio:.2f}, {share * (1 - ratio):.1f} %")
        body.append([stage, f"{share:.1f} %", *cells])
    total = (f"**{saved[n]:.1f} %**" for n in others)
    head = ["Stage", "Share of the GH200's step", *(SETS[n][0] for n in others)]
    covered = f"**{sum(TARGET.values()):.1f} %**"
    return aux.table(head, [*body, ["**The five stages**", covered, *total]])


def plan_tables(plans: dict) -> list[str]:
    rows = [
        [label, *(p[key] for p in plans.values())]
        for label, key in (
            ("AOs", "n_ao"),
            ("Aux functions", "n_aux"),
            ("Smallest accepted device cap, MiB", "least_mib"),
            ("Device outputs", "outputs"),
            ("Device scratch, packed", "scratch"),
            ("Host heap and pinned", "host"),
        )
    ]
    n_occ = 93 + 6  # C24H36N+: 87 core and 12 active orbitals
    rows.insert(1, ["Virtual orbitals", *(p["n_ao"] - n_occ for p in plans.values())])
    for where in plans[REF]["plans"]:
        got = [p["plans"][where] for p in plans.values()]
        verdicts = ("accepted" if p["accepted"] else "**refused**" for p in got)
        rows.append([f"{where} ({got[0]['cap']})", *verdicts])
        rows.append(["its total", *(p["total"] for p in got)])
        for rank in dict.fromkeys(r for p in got for r in p["claims"]):
            claims = [p["claims"][rank] for p in got]
            if not any(c[0] for c in claims):
                continue  # held by no set
            cells = (f"{c[0]} of {c[1]}, {c[2]}" for c in claims)
            rows.append([f"its `{rank}`", *cells])
    head = ["Full L-RSB's carried step", *(SETS[n][0] for n in plans)]
    return aux.table(head, rows)


def cmd_page(_args) -> None:
    record = json.loads(RECORD.read_text())
    lines = ["# The tables", "", "Written by `basis.py page` from `basis.json`;"]
    lines += ["[`README.md`](README.md) reads them. Seconds are the gfx1200's."]
    for system, path in RUNS_OF.items():
        if system not in record:
            continue
        got, last = record[system], path[-1]
        lines += ["", f"## {ws.SYSTEMS[system]}", ""]
        lines += [f"`{last}`, against {SETS[REF][0]}:", "", *errors(got), ""]
        lines += aux.table(
            [f"`{last}`", *(SETS[n][0] for n in got)],
            [[k, *(f(r) for r in got.values())] for k, f in COUNTS],
        )
        lines += ["", *moved_rows(got)]
        if system == "lrsb-cas10":
            lines += ["", "Computed, not measured: these stages' ratios on"]
            lines += ["the shares of full L-RSB's step on a GH200:", ""]
            lines += projected(got)
    if "plans" in record:
        lines += ["", "## Full L-RSB's plans", ""]
        lines += ["A claim no set's plan grants at that cap is left out.", ""]
        lines += plan_tables(record["plans"])
    PAGE.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("sets", "run", "plans", "read", "page"):
        q = sub.add_parser(name)
        if name in ("run", "plans", "read"):
            q.add_argument("--lrsb")
        if name in ("run", "read"):
            q.add_argument("--system", choices=RUNS_OF, required=True)
        if name == "run":
            q.add_argument("--sets", default=",".join(SETS))
            q.add_argument("--timeout", type=int, default=150)
    args = p.parse_args()
    globals()[f"cmd_{args.command}"](args)


if __name__ == "__main__":
    main()
