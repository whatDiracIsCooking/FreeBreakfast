"""What cc-pVDZ without hydrogen's p shell costs in bond lengths and through
the auxiliary set not made for it (#7757). `README.md` says what it found.

    bonds_fit.py start                    PSB3's start geometry, on the host
    bonds_fit.py optimize --set S [--most N]   state 0's minimum over one set
    bonds_fit.py fit                      the auxiliary sets, at close1
    bonds_fit.py read                     the runs into bonds_fit.json
    bonds_fit.py page                     write bonds_fit.md from it

Every `fbf` run is on the RTX 3080, one hold of the card's lock a run, under
runs/bonds_fit/ of ../step_redundancy; one that is there is not run again, so
a stopped optimization goes on where it was. Needs numpy and PySCF:
`uv run --group tools python experimental/step_basis/bonds_fit.py`.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import tomllib
from pathlib import Path

import numpy as np

import basis
from basis import CUT, REF, aux, ledger, ws

HERE = Path(__file__).resolve().parent
RUNS = ws.RUNS / "bonds_fit"
RECORD, PAGE = HERE / "bonds_fit.json", HERE / "bonds_fit.md"
START = HERE / "psb3_start.xyz"
CARD = "cuda"
NAMES = {REF: "cc-pvdz", CUT: "cc-pvdz-no-h-p"}
TITLES = {REF: "cc-pVDZ", CUT: "cc-pVDZ-no-H-p"}
JKFIT, UNIVERSAL, EXACT = "cc-pvdz-jkfit", "def2-universal-jkfit", "conventional"
BOHR = 0.529177210903  # Angstrom
BAR = 1e-4  # hartree/bohr, the largest gradient component at a minimum
LONGEST = 0.15  # bohr, the largest component of one step
OFF_PLANE = 0.01  # Angstrom, the start's displacement out of the plane


# ------------------------------------------------------------ the geometry


def write_xyz(path: Path, names: list[str], at: np.ndarray, title: str) -> None:
    rows = (
        f"{n} " + " ".join(f"{v:.12f}" for v in x)
        for n, x in zip(names, at, strict=True)
    )
    path.write_text("\n".join([str(len(names)), title, *rows]) + "\n")


def read_xyz(path: Path) -> tuple[list[str], np.ndarray]:
    names, at = ledger.read_xyz(path)
    return names, np.array(at)


def bonds(names: list[str], at: np.ndarray) -> list[tuple[int, int]]:
    """The bonded pairs, by distance in Angstrom."""
    return [
        (i, j)
        for i, j in itertools.combinations(range(len(names)), 2)
        if np.linalg.norm(at[i] - at[j]) < (1.3 if "H" in (names[i], names[j]) else 1.7)
    ]


def all_trans() -> tuple[list[str], np.ndarray]:
    """Planar all-trans CH2=CH-CH=CH-CH=NH2+, every angle 120 degrees, the
    atoms in close0.xyz's order."""
    length = (1.34, 1.46, 1.36, 1.43, 1.30)
    turn = [np.array([np.cos(a), np.sin(a), 0.0]) for a in (np.pi / 6, -np.pi / 6)]
    heavy = [np.zeros(3)]
    for k, r in enumerate(length):
        heavy.append(heavy[-1] + r * turn[k % 2])
    up = np.array([0.0, 1.0, 0.0])
    hydrogens = [heavy[0] - 1.08 * up, heavy[0] - 1.08 * turn[1]]
    hydrogens += [heavy[k] + 1.08 * (up if k % 2 else -up) for k in range(1, 5)]
    hydrogens += [heavy[5] + 1.0 * up, heavy[5] + 1.0 * turn[1]]
    return list("CCCCCN" + "H" * 8), np.array(heavy + hydrogens)


# ----------------------------------------------------------- the optimizer


def rows_of_b(at: np.ndarray, pairs) -> tuple[np.ndarray, np.ndarray]:
    """The stretches', bends' and torsions' derivatives by the Cartesians
    (central differences), and each one's model force constant, atomic
    units: typical values, only the first step's shape rests on them."""
    n = len(at)
    beside = {k: [i + j - k for i, j in pairs if k in (i, j)] for k in range(n)}
    bends = [
        (i, k, j) for k in range(n) for i, j in itertools.combinations(beside[k], 2)
    ]
    torsions = [
        (i, j, k, m)
        for j, k in pairs
        for i in beside[j]
        for m in beside[k]
        if i != k and m != j
    ]

    def value(x: np.ndarray, c: tuple[int, ...]) -> float:
        if len(c) == 2:
            return np.linalg.norm(x[c[0]] - x[c[1]])
        if len(c) == 3:
            u, v = x[c[0]] - x[c[1]], x[c[2]] - x[c[1]]
            return np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
        p, q, r = x[c[1]] - x[c[0]], x[c[2]] - x[c[1]], x[c[3]] - x[c[2]]
        a, b = np.cross(p, q), np.cross(q, r)
        return np.arctan2(np.linalg.norm(q) * (p @ b), a @ b)

    rows, constants = [], []
    for c in [*pairs, *bends, *torsions]:
        row = np.zeros((n, 3))
        for atom, axis in itertools.product(c, range(3)):
            x = at.copy()
            x[atom, axis] += 1e-4
            plus = value(x, c)
            x[atom, axis] -= 2e-4
            d = plus - value(x, c)
            row[atom, axis] = (d + np.pi) % (2 * np.pi) - np.pi if len(c) == 4 else d
        rows.append(row.ravel() / 2e-4)
        constants.append({2: 0.4, 3: 0.15, 4: 0.01}[len(c)])
    return np.array(rows), np.array(constants)


def model_hessian(names: list[str], at: np.ndarray) -> np.ndarray:
    """B^T k B at `at` (bohr): zero on translations and rotations."""
    b, k = rows_of_b(at, bonds(names, at * BOHR))
    return b.T @ (k[:, None] * b)


def newton(h: np.ndarray, g: np.ndarray) -> np.ndarray:
    """-H^-1 g within H's span, its curvatures taken positive."""
    w, u = np.linalg.eigh(h)
    keep = np.abs(w) > 1e-4
    return -(u[:, keep] / np.abs(w[keep])) @ (u[:, keep].T @ g.ravel())


def minimize(names, at, gradient, most: int) -> list[dict]:
    """BFGS in Cartesians from the model Hessian, `gradient(k, at)` giving
    (energy, gradient) at point k, bohr. Stops at BAR; returns its points."""
    h, points, last = model_hessian(names, at), [], None
    for k in range(most):
        e, g = gradient(k, at)
        if last is not None:
            s, y = (at - last[0]).ravel(), (g - last[1]).ravel()
            if s @ y > 0:
                hs = h @ s
                h = h + np.outer(y, y) / (s @ y) - np.outer(hs, hs) / (s @ hs)
        step = newton(h, g).reshape(at.shape)
        points.append(
            {
                "energy": e,
                "gradient_max": float(np.abs(g).max()),
                "newton_max": float(np.abs(step).max()),
            }
        )
        sizes = f"{np.abs(g).max():.2e} {np.abs(step).max():.2e}"
        print(k, f"{e:.9f}", sizes, flush=True)
        if np.abs(g).max() <= BAR:
            points[-1]["left"] = (at + step).tolist()
            break
        last = at, g
        at = at + step * min(1.0, LONGEST / np.abs(step).max())
    return points


def cmd_start(_args) -> None:
    """The all-trans chain at PySCF's DF-RHF/cc-pVDZ minimum, then each atom
    put OFF_PLANE out of the plane, by a seeded sign: a planar start could
    only end at a planar stationary point."""
    from pyscf import gto, scf

    names, at = all_trans()

    def gradient(_k, x):
        mol = gto.M(
            atom=list(zip(names, x, strict=True)),
            unit="Bohr",
            basis="cc-pvdz",
            charge=1,
            verbose=0,
        )
        mf = scf.RHF(mol).density_fit().run(conv_tol=1e-10)
        gradient.at = x
        return mf.e_tot, mf.nuc_grad_method().kernel()

    if "left" not in minimize(names, at / BOHR, gradient, 60)[-1]:
        raise SystemExit("no RHF minimum in 60 steps")
    at = gradient.at * BOHR
    at[:, 2] += OFF_PLANE * np.random.default_rng(7757).choice([-1.0, 1.0], len(at))
    title = "PSB3, all-trans: the DF-RHF/cc-pVDZ minimum, 0.01 off its plane, Angstrom"
    write_xyz(START, names, at, title)


# ---------------------------------------------------------------- the runs


def run(config: dict, into: Path, name: str) -> Path:
    """One run under the lock, unless it is there: its output directory."""
    into.mkdir(parents=True, exist_ok=True)
    out = into / name
    if (out / "timing.json").exists():
        return out
    config = {"output": str(out), **config}
    config["resources"] = {"host_compute_threads": ws.HOST_THREADS}
    path = into / f"{name}.toml"
    path.write_text(ledger.toml_text(config, f"# {name}: written by bonds_fit.py"))
    ws.run_config(CARD, ws.binary_of(CARD), path, into / f"{name}.log")
    return out


def scf_config(name: str, xyz: Path, fit: str) -> dict:
    eri = {"mode": EXACT} if fit == EXACT else {"aux_basis": fit}
    return {
        "molecule": {"xyz": str(xyz), "charge": 1},
        "basis": {"name": NAMES[name]},
        "eri": eri,
        "scf": {"write": True},
    }


def step_config(name: str, xyz: Path, fit: str) -> dict:
    """../step_redundancy/psb3_step.toml, the carried step, over a set."""
    c = copy.deepcopy(tomllib.loads((ws.HERE / "psb3_step.toml").read_text()))
    c["molecule"]["xyz"] = str(xyz)
    c["basis"]["name"], c["eri"]["aux_basis"] = NAMES[name], fit
    return c


def cmd_optimize(args) -> None:
    into = RUNS / "optimize" / args.set
    names, at = read_xyz(START)
    scf = run(scf_config(args.set, START, JKFIT), into, "scf")
    # basis.py's rule for a planar polyene, the start's plane being z = 0.
    active = basis.pi_orbitals(args.set, START, scf, 6)
    print(args.set, "active", active)

    def gradient(k: int, x: np.ndarray):
        xyz = into / f"{k:02}.xyz"
        write_xyz(xyz, names, x * BOHR, f"PSB3, {args.set}, point {k}, Angstrom")
        c = step_config(args.set, xyz, JKFIT)
        del c["nac"]
        c["gradient"] = {"root": 0}
        if k == 0:
            del c["casscf"]["start"], c["nevpt2_response"]["start"]
            c["casscf"]["active"] = active
        else:
            c = {"input": str(into / f"{k - 1:02}"), **c}
        out = run(c, into, f"{k:02}")
        g = np.load(out / "gradient.npy").reshape(-1, len(names), 3)
        return ledger.qd_energies(out)[0], g[0]

    points = minimize(names, at / BOHR, gradient, args.most)
    (into / "points.json").write_text(json.dumps(points, indent=1) + "\n")


def cmd_fit(_args) -> None:
    """At close1, for each orbital set: the RHF energy over the exact ERI and
    each auxiliary set's, and each auxiliary set's `converged` run at close0
    and `cold` step at close1, ../step_aux/'s two."""
    system = ws.definition("psb3", None)
    for name in NAMES:
        into = RUNS / "fit" / name
        for fit in (EXACT, JKFIT, UNIVERSAL):
            run(scf_config(name, system["x1"], fit), into, f"rhf-{fit}")
        for fit in (JKFIT, UNIVERSAL):
            first = copy.deepcopy(system["converged"])
            first["molecule"]["xyz"] = str(system["x0"])
            first["basis"]["name"], first["eri"]["aux_basis"] = NAMES[name], fit
            start = run(first, into, f"converged-{fit}")
            c = step_config(name, system["x1"], fit)
            del c["nevpt2_response"]
            for key in ("conv_tol", "response_tolerance"):
                del c["casscf"][key]
            run({"input": str(start), **c}, into, f"cold-{fit}")


# ---------------------------------------------------------------- reading


def lengths(names: list[str], at: np.ndarray) -> dict[str, float]:
    """Each bond's length, Angstrom, by its atoms' names and numbers from 1."""
    return {
        f"{names[i]}{i + 1}-{names[j]}{j + 1}": float(np.linalg.norm(at[i] - at[j]))
        for i, j in bonds(names, at)
    }


def read_optimized(name: str) -> dict:
    into = RUNS / "optimize" / name
    points = json.loads((into / "points.json").read_text())
    end = len(points) - 1
    names, at = read_xyz(into / f"{end:02}.xyz")
    left = np.array(points[-1].pop("left")) * BOHR
    plane = np.linalg.svd(at - at.mean(axis=0))[2][2]
    here, there = lengths(names, at), lengths(names, left)
    seconds = [
        json.loads((into / f"{k:02}.meta.json").read_text())["seconds"]
        for k in range(end + 1)
    ]
    return {
        "points": points,
        "active": tomllib.loads((into / "00.toml").read_text())["casscf"]["active"],
        "bonds": here,
        # One more Newton step's change of a bond: what BAR leaves.
        "left": max(abs(there[k] - here[k]) for k in here),
        "off_plane": float(np.abs((at - at.mean(axis=0)) @ plane).max()),
        "gap_ev": gap(into / f"{end:02}"),
        "seconds": seconds,
        "geometry": at.tolist(),
    }


def gap(run: Path) -> float:
    e = ledger.qd_energies(run)
    return (e[1] - e[0]) * aux.EV


def rhf_energy(run: Path) -> float:
    return json.loads((run / "scf.json").read_text())["energy"]


def read_fit(name: str) -> dict:
    into = RUNS / "fit" / name
    exact = rhf_energy(into / f"rhf-{EXACT}")
    jk, universal = (into / f"cold-{fit}" for fit in (JKFIT, UNIVERSAL))
    g, g0 = (np.load(r / "gradient.npy") for r in (universal, jk))
    d, d0 = (np.load(r / "nac.npy") for r in (universal, jk))
    sign = 1.0 if np.vdot(d, d0) >= 0 else -1.0
    e, e0 = (np.array(ledger.qd_energies(r)) for r in (universal, jk))
    n_aux = {
        fit: int(aux.AUX.search((into / f"cold-{fit}.log").read_text()).group(1))
        for fit in (JKFIT, UNIVERSAL)
    }
    return {
        "n_aux": n_aux,
        "rhf_exact": exact,
        "rhf_error": {
            fit: rhf_energy(into / f"rhf-{fit}") - exact for fit in (JKFIT, UNIVERSAL)
        },
        "gap_ev": {JKFIT: gap(jk), UNIVERSAL: gap(universal)},
        "energy": (e - e0)[:2].tolist(),
        "gradient_max": np.abs(g - g0).max(axis=(1, 2)).tolist(),
        "difference_max": float(np.abs((g[1] - g[0]) - (g0[1] - g0[0])).max()),
        "coupling_max": float(np.abs(sign * d - d0).max() / np.abs(d0).max()),
    }


def between_sets(fit: str) -> dict:
    """The cut set less cc-pVDZ at close1, both by `fit`."""
    a, b = (RUNS / "fit" / name / f"cold-{fit}" for name in (CUT, REF))
    g, g0 = (np.load(r / "gradient.npy") for r in (a, b))
    return {
        "gap_ev": gap(a) - gap(b),
        "gradient_max": np.abs(g - g0).max(axis=(1, 2)).tolist(),
    }


def cmd_read(_args) -> None:
    record = {
        "commit": ws.head(),
        "optimized": {name: read_optimized(name) for name in NAMES},
        "fit": {name: read_fit(name) for name in NAMES},
        "between": {fit: between_sets(fit) for fit in (JKFIT, UNIVERSAL)},
    }
    RECORD.write_text(json.dumps(record, indent=1) + "\n")


# ---------------------------------------------------------------- the page


def cmd_page(_args) -> None:
    r = json.loads(RECORD.read_text())
    opt, fit = r["optimized"], r["fit"]
    lines = ["# The bonds and the fit", ""]
    lines += ["Written by `bonds_fit.py page` from `bonds_fit.json`;"]
    lines += ["[`README.md`](README.md) reads it. Every number is one run on the"]
    lines += [f"RTX 3080, the release binary at {r['commit']}.", ""]
    lines += ["## PSB3's state 0, optimized", ""]
    head = ["", *(TITLES[n] for n in NAMES)]
    rows = [
        ["Gradients", *(len(o["points"]) for o in opt.values())],
        [
            "Largest gradient component, start and end, hartree/bohr",
            *(
                f"{o['points'][0]['gradient_max']:.1e},"
                f" {o['points'][-1]['gradient_max']:.1e}"
                for o in opt.values()
            ),
        ],
        [
            "A bond's largest change by one more Newton step, Å",
            *(f"{o['left']:.1e}" for o in opt.values()),
        ],
        [
            "Farthest atom from the mean plane, Å",
            *(f"{o['off_plane']:.4f}" for o in opt.values()),
        ],
        ["QD gap at the end, eV", *(f"{o['gap_ev']:.4f}" for o in opt.values())],
        ["Active, by SCF index", *(str(o["active"])[1:-1] for o in opt.values())],
        [
            "One run, median, s",
            *(f"{np.median(o['seconds']):.1f}" for o in opt.values()),
        ],
    ]
    lines += [*aux.table(head, rows), ""]
    a, b = (opt[n]["bonds"] for n in NAMES)
    rows = [[k, f"{a[k]:.5f}", f"{b[k]:.5f}", f"{b[k] - a[k]:+.5f}"] for k in a]
    lines += [*aux.table(["Bond, Å", *head[1:], "Change"], rows), ""]
    lines += ["## The auxiliary set, at close1", ""]
    label = {JKFIT: "cc-pVDZ-JKFIT", UNIVERSAL: "def2-universal-JKFIT"}
    rows = [
        ["RHF, exact ERI, hartree", *(f"{f['rhf_exact']:.8f}" for f in fit.values())]
    ]
    for k, title in label.items():
        cells = (f"{1e6 * f['rhf_error'][k]:+.1f}" for f in fit.values())
        rows.append([f"RHF, {title} less exact, µhartree", *cells])
    for k, title in label.items():
        rows.append([f"{title}, functions", *(f["n_aux"][k] for f in fit.values())])
        rows.append(
            [f"QD gap, {title}, eV", *(f"{f['gap_ev'][k]:.6f}" for f in fit.values())]
        )
    moved = [
        (
            "gap, meV",
            lambda f: f"{1000 * (f['gap_ev'][UNIVERSAL] - f['gap_ev'][JKFIT]):+.3f}",
        ),
        ("energy, states 0, 1, hartree", lambda f: aux.two(f["energy"])),
        (
            "gradient, largest \\|Δ\\|, states 0, 1, hartree/bohr",
            lambda f: aux.two(f["gradient_max"]),
        ),
        ("g₁ - g₀, largest \\|Δ\\|", lambda f: f"{f['difference_max']:.1e}"),
        ("coupling, largest \\|Δ\\|", lambda f: f"{100 * f['coupling_max']:.3f} %"),
    ]
    rows += [
        [f"Universal less cc-pVDZ-JKFIT: {t}", *map(cell, fit.values())]
        for t, cell in moved
    ]
    lines += [*aux.table(head, rows), ""]
    lines += ["cc-pVDZ-no-H-p less cc-pVDZ, each auxiliary set used for both:", ""]
    rows = [
        [
            title,
            f"{1000 * r['between'][k]['gap_ev']:+.2f}",
            aux.two(r["between"][k]["gradient_max"]),
        ]
        for k, title in label.items()
    ]
    lines += aux.table(
        ["Auxiliary set", "Δgap, meV", "max \\|Δg\\|, states 0, 1"], rows
    )
    PAGE.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("start", "optimize", "fit", "read", "page"):
        q = sub.add_parser(name)
        if name == "optimize":
            q.add_argument("--set", choices=NAMES, required=True)
            q.add_argument("--most", type=int, default=40)
    args = p.parse_args()
    globals()[f"cmd_{args.command}"](args)


if __name__ == "__main__":
    main()
