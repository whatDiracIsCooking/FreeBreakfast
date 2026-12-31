"""The QD states' overlap across a carried step, from two runs' written files,
and the coupling it gives (#7699). `README.md` says what it found.

    overlap.py run --base DIR [--systems a,b]    the new points, on the card
    overlap.py table --base DIR                  overlap.json and tables.md

DIR holds ../step_redundancy's unmodified path, one directory a system
(`previous` at x0, `step` at x1, `converged` and `cold`). `run` takes the
card's lock itself, one run a hold. `table` is host work: numpy and PySCF,
`uv run --group tools python experimental/step_state_overlap/overlap.py`.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pyscf import gto
from pyscf.fci import direct_spin1

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for home in ("experimental/step_redundancy", "experimental/aims-pyscf/src"):
    sys.path.insert(0, str(ROOT / home))
sys.path.insert(0, str(ROOT / "tools" / "emit"))
import ledger  # noqa: E402
import sa_casscf  # noqa: E402
import workstation  # noqa: E402
from casscf_reference import molecule_reference, tree_rows  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

RUNS, RECORD, PAGE = HERE / "runs", HERE / "overlap.json", HERE / "tables.md"
BOHR = 0.529177210903  # core/host/src/constants.rs, the runs' own
NAMES = {"psb3": "PSB3 SA3-CAS(6,6)", "decapentaene": "Decapentaene SA2-CAS(10,10)"}
# A new point: its place t on x0 + t (x1 - x0), and the base run it starts from.
POINTS = {
    "psb3": {
        "half": (0.5, "previous"),
        "quarter": (0.25, "previous"),
        "eighth": (0.125, "previous"),
        "back-quarter": (0.75, "step"),
        "back-eighth": (0.875, "step"),
    },
    "decapentaene": {"half": (0.5, "previous")},
}
# The pairs compared: a series is one bra and the kets at h, h/2, ...
SERIES = {
    "psb3": {
        "from x0": ("previous", ("step", "half", "quarter", "eighth")),
        "from x1": ("step", ("previous", "half", "back-quarter", "back-eighth")),
    },
    "decapentaene": {
        "from x0": ("previous", ("step", "half")),
        "from x1": ("step", ("previous", "half")),
    },
}


# ------------------------------------------------------------------ the runs


def read_xyz(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text().splitlines()
    rows = [line.split() for line in lines[2 : 2 + int(lines[0])]]
    return [r[0] for r in rows], np.array([r[1:4] for r in rows], dtype=float)


def xyz_of(run: Path) -> Path:
    (found,) = run.glob("*.xyz")
    return found


def config(base: Path, source: str, xyz: Path, out: Path) -> dict:
    """The base path's `step` config at another geometry, carried from one
    point alone and with a cold response."""
    c = tomllib.loads((base / "step.toml").read_text())
    c["input"], c["output"] = str(base / source), str(out)
    c["molecule"]["xyz"] = str(xyz)
    c["casscf"].pop("earlier_input")
    for key in ("start", "write"):
        c["nevpt2_response"].pop(key)
    return c


def cmd_run(args) -> None:
    for system in args.systems.split(","):
        base, into = Path(args.base).resolve() / system, RUNS / system
        into.mkdir(parents=True, exist_ok=True)
        symbols, x0 = read_xyz(xyz_of(base / "previous"))
        _, x1 = read_xyz(xyz_of(base / "step"))
        todo = {}
        for name, (t, source) in POINTS[system].items():
            xyz = into / f"{name}.xyz"
            x = x0 + t * (x1 - x0)
            rows = [
                f"{s} {a:.12f} {b:.12f} {c:.12f}"
                for s, (a, b, c) in zip(symbols, x, strict=True)
            ]
            xyz.write_text("\n".join([str(len(rows)), f"x0 + {t} (x1 - x0)", *rows]))
            todo[name] = config(base, source, xyz, into / name)
        todo["half"]["nac"]["pieces"] = True
        # The step again as it is, and without its coupling on its own path: a
        # carried response refuses a start with another set of couplings.
        c = tomllib.loads((base / "step.toml").read_text())
        c["input"], c["output"] = str(base / "previous"), str(into / "coupled")
        c["casscf"]["earlier_input"] = str(base / "earlier")
        c["molecule"]["xyz"] = str(xyz_of(base / "step"))
        todo["coupled"] = c
        for name, of, source in (
            ("uncoupled-earlier", "earlier", base / "converged"),
            ("uncoupled-previous", "previous", into / "uncoupled-earlier"),
            ("uncoupled", "step", into / "uncoupled-previous"),
        ):
            c = tomllib.loads((base / f"{of}.toml").read_text())
            c["input"], c["output"] = str(source), str(into / name)
            c["molecule"]["xyz"] = str(xyz_of(base / of))
            if "earlier_input" in c["casscf"]:
                c["casscf"]["earlier_input"] = str(into / "uncoupled-earlier")
            del c["nac"]
            todo[name] = c
        for name, c in todo.items():
            if (into / name / "timing.json").exists():
                continue
            path = into / f"{name}.toml"
            path.write_text(ledger.toml_text(c, f"# {name}: written by overlap.py"))
            binary = workstation.binary_of("cuda")
            workstation.run_config(
                "cuda", binary, path, into / f"{name}.log", args.commit
            )


# --------------------------------------------------------------- the overlap


class Point:
    """One run's molecule, orbitals in PySCF's AO order and norms, CI vectors
    and QD eigenvectors (a row a state, over the CASSCF roots)."""

    def __init__(self, run: Path, charge: int):
        symbols, x = read_xyz(xyz_of(run))
        self.x = x / BOHR
        atoms = list(zip(symbols, self.x.tolist(), strict=True))
        shells = pyscf_basis("cc-pVDZ.json", set(symbols))
        self.mol = gto.M(
            atom=atoms, basis=shells, charge=charge, unit="Bohr", verbose=0
        )
        norms_of = molecule_reference().contraction_norms
        norms = np.array([d for s in symbols for d in norms_of(shells[s])])
        tree = np.load(run / "casscf_orbitals.npy")
        self.c = np.empty_like(tree)
        self.c[tree_rows(self.mol, atoms, shells)] = tree * norms[:, None]
        record = json.loads((run / "casscf.json").read_text())
        self.n_core, self.n_act = record["n_core"], record["ncas"]
        self.electrons = (record["nelecas"] // 2,) * 2
        self.gradient, self.energies = record["gradient_norm"], record["energies"]
        ci = np.load(run / "casscf_ci.npy")
        m = round(ci.shape[0] ** 0.5)
        self.ci = [v.reshape(m, m) for v in ci.T]
        self.r = np.eye(len(self.ci))
        if (run / "nac.json").exists():
            self.nac = json.loads((run / "nac.json").read_text())
            self.d = np.load(run / "nac.npy").reshape(-1, 3)
            self.r = np.array(self.nac["eigenvectors"]).reshape(self.r.shape)

    def off(self) -> dict:
        """How far the files are from what they should be: C^T S C and the CI
        vectors from orthonormal, and the 1-RDMs from the run's own."""
        s = self.mol.intor("int1e_ovlp")
        v = np.array([c.ravel() for c in self.ci])
        return {
            "orbitals": float(np.abs(self.c.T @ s @ self.c - np.eye(len(s))).max()),
            "ci": float(np.abs(v @ v.T - np.eye(len(v))).max()),
            "eigenvectors": float(np.abs(self.r @ self.r.T - np.eye(len(v))).max()),
        }


def rdm_off(run: Path, p: Point) -> float:
    """The CI vectors' 1-RDMs by PySCF against the run's: the determinants'
    order and phases are PySCF's."""
    ours = [direct_spin1.make_rdm1(c, p.n_act, p.electrons) for c in p.ci]
    return float(np.abs(np.array(ours) - np.load(run / "casscf_rdm1.npy")).max())


def casscf_overlap(a: Point, b: Point, frame: str) -> np.ndarray:
    s = sa_casscf._mo_overlap(a.mol, a.c, b.mol, b.c, frame)
    return sa_casscf._states(s, a.n_core, a.n_act, a.electrons, a.ci, b.ci)["states"]


def signs(s: np.ndarray) -> np.ndarray:
    """The kets' signs: of those that make the overlap a proper rotation
    (det > 0), the ones with the largest trace."""
    choices = [np.array(c) for c in itertools.product((1.0, -1.0), repeat=len(s))]
    proper = [c for c in choices if np.linalg.det(s * c) > 0]
    return max(proper, key=lambda c: np.trace(s * c))


def pairs(m: np.ndarray) -> list[float]:
    return [float(m[i, j]) for i, j in itertools.combinations(range(len(m)), 2)]


def measure(a: Point, b: Point, frame: str = "follow") -> dict:
    began = time.perf_counter()
    cas = casscf_overlap(a, b, frame)
    s = a.r @ cas @ b.r.T
    seconds = time.perf_counter() - began
    sign = signs(s)
    s = s * sign
    cas = cas * signs(cas)
    u, sv, vt = np.linalg.svd(s)
    turn = u @ vt
    out = {
        "S": s.tolist(),
        "signs": sign.tolist(),
        "singular": sv.tolist(),
        "loss": float(np.linalg.norm(s.T @ s - np.eye(len(s)))),
        "symmetric": pairs((s + s.T) / 2),
        "coupling": pairs((s - s.T) / 2),
        "casscf_symmetric": pairs((cas + cas.T) / 2),
        # The rotation's angle, degrees, over all the states.
        "angle": float(np.degrees(rotation_angle(turn))),
        "seconds": seconds,
    }
    if hasattr(a, "d") and hasattr(b, "d"):
        dx = b.x - a.x
        out["length"] = float(np.linalg.norm(dx))
        p, q = a.nac["states"]
        phase = sign[p] * sign[q]
        out["ends"] = [float((a.d * dx).sum()), float(phase * (b.d * dx).sum())]
        out["vector"] = sum(out["ends"]) / 2
    return out


def rotation_angle(r: np.ndarray) -> float:
    """A proper rotation's largest angle, from its eigenvalues' phases."""
    return float(np.abs(np.angle(np.linalg.eigvals(r))).max())


def turned(a: Point, b: Point) -> Point:
    """`a` with its states 0 and 1 turned among themselves by the angle
    their overlap with b turns: the pair's other basis, where the two are all
    but degenerate at a."""
    s = np.array(measure(a, b)["S"])[:2, :2]
    angle = np.arctan2(s[0, 1] - s[1, 0], s[0, 0] + s[1, 1])
    out = copy.copy(a)
    turn = np.eye(len(a.r))
    turn[:2, :2] = [
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)],
    ]
    out.r = turn @ a.r
    return out


def at_middle(a: Point, b: Point, half: Point) -> dict:
    """The coupling at the middle along the whole displacement, by piece,
    its states' signs a's."""
    sign = signs(half.r @ casscf_overlap(half, a, "follow") @ a.r.T)
    p, q = half.nac["states"]
    dx = (b.x - a.x) * sign[p] * sign[q]
    pick = {k: float((np.array(half.nac[k]) * dx).sum()) for k in ("cas", "pt2")}
    pick["nev"] = float((np.array(half.nac["numerator"]) * dx).sum())
    pick["nev"] /= half.nac["ediff"]
    pick["total"] = float((half.d * dx).sum())
    return pick


def carried_term(p: Point, i: int, j: int) -> np.ndarray:
    """What the AOs' own motion gives <I|dJ>, the CASSCF coupling's CSF term:
    sum_pq g_pq [C^T (s - s^T) C]_pq / 2, s the overlap of an AO with another's
    derivative (experimental/aims/note.md, "Orbitals that follow the
    nuclei")."""
    gamma = direct_spin1.trans_rdm1(p.ci[i], p.ci[j], p.n_act, p.electrons).T
    c = p.c[:, p.n_core : p.n_core + p.n_act]
    g = c @ gamma @ c.T
    # <m|dn/dR> = -<m|grad n> for R the centre of n.
    s = -p.mol.intor("int1e_ipovlp", comp=3).transpose(0, 2, 1)
    by_ao = np.einsum("xmn,mn->nx", s, (g - g.T) / 2)
    return np.array(
        [by_ao[at:to].sum(axis=0) for _, _, at, to in p.mol.aoslice_by_atom()]
    )


def frame_piece(a: Point, b: Point, half: Point) -> float:
    """(d - d_followed) . (x1 - x0) at the middle, computed: the CASSCF
    coupling's CSF term, less the followed overlap's own (`_frame_term`), at
    the pair's T^PQ."""
    sign = signs(half.r @ casscf_overlap(half, a, "follow") @ a.r.T)
    p, q = half.nac["states"]
    dx = (b.x - a.x) * sign[p] * sign[q]
    t = np.outer(half.r[p], half.r[q])
    mc = SimpleNamespace(
        mol=half.mol,
        ncore=half.n_core,
        ncas=half.n_act,
        nelecas=half.electrons,
        mo_coeff=half.c,
        ci=half.ci,
    )
    return sum(
        float((t[i, j] - t[j, i]) * (term * dx).sum())
        for i, j in itertools.combinations(range(len(half.ci)), 2)
        for term in [carried_term(half, i, j) - sa_casscf._frame_term(mc, i, j)]
    )


def cmd_table(args) -> None:
    got = {}
    for system in NAMES:
        base, mine = Path(args.base).resolve() / system, RUNS / system
        charge = 1 if system == "psb3" else 0
        where = {n: base / n for n in ("converged", "previous", "step", "cold")}
        where |= {n: mine / n for n in POINTS[system]}
        points = {n: Point(run, charge) for n, run in where.items()}
        row = got[system] = {
            "points": {
                n: p.off()
                | {
                    "rdm1": rdm_off(where[n], p),
                    "gradient_norm": p.gradient,
                    "root_gap": p.energies[1] - p.energies[0],
                    "qd_gap": p.nac["ediff"] if hasattr(p, "nac") else None,
                    "d_norm": float(np.linalg.norm(p.d)) if hasattr(p, "d") else None,
                }
                for n, p in points.items()
            },
            "itself": {
                n: float(np.abs(np.array(measure(p, p)["S"]) - np.eye(len(p.r))).max())
                for n, p in points.items()
            },
        }
        # One geometry solved twice: what the convergence leaves in S.
        for name, a, b in (("x0", "converged", "previous"), ("x1", "step", "cold")):
            one, two = points[a], points[b]
            cas = casscf_overlap(one, two, "follow")
            cas = cas * signs(cas)
            row[f"solved twice, {name}"] = {
                "casscf": float(np.abs(cas - np.eye(len(cas))).max()),
                "loss": float(np.linalg.norm(cas.T @ cas - np.eye(len(cas)))),
            }
        row["series"] = {
            name: {
                ket: {f: measure(points[bra], points[ket], f) for f in args.frames}
                for ket in kets
            }
            for name, (bra, kets) in SERIES[system].items()
        }
        if system == "psb3":
            kets = SERIES[system]["from x0"][1]
            bra = turned(points["previous"], points[kets[-1]])
            row["x0 turned"] = {k: {"follow": measure(bra, points[k])} for k in kets}
        ends = points["previous"], points["step"], points["half"]
        row["middle"] = at_middle(*ends) | {"frame": frame_piece(*ends)}
        row["runs"] = {
            n: workstation.Run(mine, n).counts() for n in ("coupled", "uncoupled")
        }
    RECORD.write_text(json.dumps(got, indent=1) + "\n")
    PAGE.write_text(page(got))


# ---------------------------------------------------------------- the page

FRAMES = ("follow", "space")
SHARES = ("h", "h/2", "h/4", "h/8")


def table(head: list, rows: list) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines) + "\n"


def by_halves(kets: dict, frame: str, which: str) -> list[list]:
    """A series' rows, each number with its factor from the row above;
    `which` is the symmetric part's key, the QD states' or the roots'."""
    rows, last = [], None
    for share, got in zip(SHARES, (k[frame] for k in kets.values()), strict=False):
        now = [got["loss"], *map(abs, got[which])]
        cells = [
            f"{x:.3e}" + (f" (÷ {y / x:.2f})" if y is not None else "")
            for x, y in zip(now, last or [None] * len(now), strict=True)
        ]
        rows.append([share, f"{got['length']:.4f}", f"{got['angle']:.2f}", *cells])
        last = now
    return rows


def page(got: dict) -> str:
    out = ["# `step_state_overlap`: the tables\n"]
    out.append("Written by `overlap.py table` from the runs, with `overlap.json`.\n")
    out.append("## The files\n")
    out.append(
        table(
            [
                "Run",
                "Cᵀ S C − 1",
                "CI − 1",
                "1-RDM against the run's",
                "S against itself − 1",
                "Orbital gradient",
                "CASSCF gap, hartree",
                "QD gap, hartree",
                "norm of d, 1/bohr",
            ],
            [
                [f"{NAMES[s]}, `{n}`"]
                + [f"{p[k]:.1e}" for k in ("orbitals", "ci", "rdm1")]
                + [f"{row['itself'][n]:.1e}", f"{p['gradient_norm']:.1e}"]
                + [f"{p['root_gap']:.2e}"]
                + [f"{p[k]:.3g}" if p[k] else "" for k in ("qd_gap", "d_norm")]
                for s, row in got.items()
                for n, p in row["points"].items()
            ],
        )
    )
    for s, row in got.items():
        n = len(next(iter(row["series"].values()))["half"]["follow"]["S"])
        named = [f"{i}{j}" for i, j in itertools.combinations(range(n), 2)]
        for name, kets in row["series"].items():
            for frame, which, title in (
                ("follow", "symmetric", "the QD states, following the nuclei"),
                ("follow", "casscf_symmetric", "the CASSCF states, following"),
                ("space", "symmetric", "the QD states, orbitals in space"),
            ):
                out.append(f"## {NAMES[s]}, {name}: {title}\n")
                head = ["Displacement", "bohr", "QD turn, degrees", "‖SᵀS − 1‖"]
                head += [f"symmetric {x}" for x in named]
                out.append(table(head, by_halves(kets, frame, which)))
            out.append(f"## {NAMES[s]}, {name}: the coupling's step element, 01\n")
            out.append(
                table(
                    [
                        "Displacement",
                        "(S₀₁ − S₁₀)/2, following",
                        "in space",
                        "½(d + d)·Δx",
                    ],
                    [
                        [h]
                        + [f"{k[f]['coupling'][0]:+.4e}" for f in FRAMES]
                        + [f"{k['follow']['vector']:+.4e}"]
                        for h, k in zip(SHARES, kets.values(), strict=False)
                    ],
                )
            )
        if "x0 turned" in row:
            out.append(f"## {NAMES[s]}, from x0: x0's states 0 and 1 turned\n")
            out.append("By the turn of the overlap at h/8, one angle for every row.\n")
            out.append(table(head, by_halves(row["x0 turned"], "follow", "symmetric")))
    out.append("## d at the middle, along x₁ − x₀, by piece\n")
    keys = ("nev", "cas", "pt2", "total", "frame")
    out.append(
        table(
            ["System", "h₀₁/ΔE", "d^CAS", "d^PT2", "total", "the frame's, computed"],
            [
                [NAMES[s], *(f"{row['middle'][k]:+.4e}" for k in keys)]
                for s, row in got.items()
            ],
        )
    )
    out.append("## The step with its coupling and without\n")
    keys = ("runs_s", "macro", "jk_total", "products", "z_sigmas", "load_start")
    names = ("Runs, s", "Macro iterations", "J/K passes", "Z-vector products")
    names += ("Z-vector sigmas", "Load at the start")
    out.append(
        table(
            ["System, run", *names, "One overlap on the host, s"],
            [
                [f"{NAMES[s]}, `{n}`"]
                + [round(c[k], 2) if isinstance(c[k], float) else c[k] for k in keys]
                + [f"{row['series']['from x0']['step']['follow']['seconds']:.2f}"]
                for s, row in got.items()
                for n, c in row["runs"].items()
            ],
        )
    )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--base", required=True)
    run.add_argument("--systems", default=",".join(NAMES))
    run.add_argument("--commit", help="the binary's, where the checkout moved on")
    run.set_defaults(do=cmd_run)
    table = sub.add_parser("table")
    table.add_argument("--base", required=True)
    table.set_defaults(do=cmd_table, frames=("follow", "space"))
    args = parser.parse_args()
    args.do(args)


if __name__ == "__main__":
    main()
