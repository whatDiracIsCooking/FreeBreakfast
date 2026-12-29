"""Ethylene's DF-SA3-CASSCF S1/S0 intersection, the PC-QD-NEVPT2 gap around it.

Issue #4332.

Subcommands, each run from the repository root:

  close   confirm the intersection at tests/data/ethylene_meci856.xyz, and step
          along g (the S1 - S0 gradient difference) until the CASSCF gap is
          under 1e-5 Eh; writes meci.xyz and plane.json (g, h, the plane's x, y)
  geoms   the two 24-point loops (0.002 and 0.02 Angstrom) and the two cuts
          through the point along x (g) and y (h), into geoms/
  sweep   the PC-QD-NEVPT2 over the three roots at every geometry of geoms/
  tables  tables/*.csv and plots/*.svg from the sweep's outputs

`close` and `sweep` call the `free-breakfast` binary once per run, in turn; run
them under the card's lock, e.g.

  bash -c 'source devtools/lib.sh && with_gpu_card cuda \
      uv run --frozen --group tools python \
      experimental/invariant_nevpt2/systems/ethylene_meci/driver.py sweep'

`--cas 4` selects the CAS(4,4) fallback (its own meci, plane and geometries,
under cas44/).  Each run's config is runs/<point>.<kind>.toml; its output
directory and log beside it are not committed.

`--system psb3` runs the same over PSB3's DF-SA3-CASSCF(6,6) (#4354), its files
under ../psb3_meci/, its start `--start`.
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BINARY = ROOT / "target" / "release" / "free-breakfast"
BOHR = 0.529177210903  # Angstrom, CODATA 2018
GAP_BAR = 1e-5
RADII = (0.002, 0.02)  # Angstrom
NPOINT = 24
CUT = np.linspace(-0.02, 0.02, 21)  # Angstrom along each unit vector

# Each system: its directory a CAS, its default start, charge and name.
SYSTEMS = {
    "ethylene": {
        "dirs": {2: HERE, 4: HERE / "cas44"},
        "start": ROOT / "tests" / "data" / "ethylene_meci856.xyz",
        "charge": 0,
        "name": "ethylene",
        "gap_bar": GAP_BAR,
    },
    "psb3": {
        "dirs": {6: HERE.parent / "psb3_meci"},
        "start": HERE.parent / "psb3_meci" / "park_13_14.xyz",
        "charge": 1,
        "name": "PSB3",
        "gap_bar": 1e-6,  # #4354's acceptance
    },
}
SYSTEM = SYSTEMS["ethylene"]


def system_dir(cas):
    return SYSTEM["dirs"][cas]


def read_xyz(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[0])
    symbols, coords = [], []
    for line in lines[2 : 2 + n]:
        s, x, y, z = line.split()
        symbols.append(s)
        coords.append([float(x), float(y), float(z)])
    return symbols, np.array(coords)


def write_xyz(path, symbols, coords, comment):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = [str(len(symbols)), comment]
    body += [
        f"{s} {x:.12f} {y:.12f} {z:.12f}"
        for s, (x, y, z) in zip(symbols, coords, strict=True)
    ]
    path.write_text("\n".join(body) + "\n")


def casscf_table(cas, start):
    ncas, nelecas = cas, cas
    return (
        "[casscf]\n"
        + (
            'start = "input"        # the orbitals and CI of the input run, carried\n'
            if start
            else ""
        )
        + f"ncas = {ncas}\n"
        f"nelecas = {nelecas}\n"
        "nroots = 3             # three singlets, equal weights (the default)\n"
        "conv_tol_grad = 1e-8\n"
        "response_tolerance = 1e-10\n"
    )


TAILS = {
    "energy": (
        '[nevpt2]\ncontraction = "pc"\nquasi_degenerate = true\nfrozen_core = false\n'
    ),
    "grad0": "[gradient]\nroot = 0\nwrite = true\n",
    "grad1": "[gradient]\nroot = 1\nwrite = true\n",
    "nac": (
        "[nac]\n"
        "states = [0, 1]\n"
        "mult_ediff = true      # h = (E1 - E0) <0|d1/dR>, finite at the intersection\n"
        "write = true\n"
    ),
}


def run(cas, kind, name, xyz, start=None):
    """One binary run; returns its output directory (reused if already complete).

    `start`, a run directory, starts the CASSCF from its orbitals and CI
    (`[casscf] start = "input"`), so neighbouring geometries keep one solution.
    """
    runs = system_dir(cas) / "runs"
    out = runs / f"{name}.{kind}"
    if (out / "done").exists():
        return out
    if out.exists():
        subprocess.run(["rm", "-rf", str(out)], check=True)
    runs.mkdir(parents=True, exist_ok=True)
    cfg = runs / f"{name}.{kind}.toml"
    cfg.write_text(
        f'output = "{out.name}"\n'
        + (f'input = "{os.path.relpath(start, runs)}"\n' if start else "")
        + "\n"
        f'[molecule]\nxyz = "{os.path.relpath(xyz, runs)}"\n'
        + (f"charge = {SYSTEM['charge']}\n" if SYSTEM["charge"] else "")
        + "\n"
        '[basis]\nname = "cc-pvdz"\n\n'
        '[eri]\naux_basis = "cc-pvdz-jkfit"\n\n'
        f"{casscf_table(cas, start)}\n{TAILS[kind]}"
    )
    t0 = time.time()
    log = runs / f"{name}.{kind}.log"
    with log.open("w") as f:
        r = subprocess.run(
            [str(BINARY), str(cfg)], stdout=f, stderr=subprocess.STDOUT, check=False
        )
    dt = time.time() - t0
    print(f"{name}.{kind}: exit {r.returncode}, {dt:.1f} s", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"run failed, see {log}")
    (out / "done").write_text(f"{dt:.2f}\n")
    return out


def casscf_energies(out):
    return np.array(json.loads((out / "casscf.json").read_text())["energies"])


def close(args):
    """Newton on the gap along g, each step's CASSCF started from the last
    accepted point's; a step that opens the gap is halved, from that point."""
    sysd = system_dir(args.cas)
    symbols, r = read_xyz(SYSTEM["start"] if args.start is None else args.start)
    history = []
    best = None  # (r, gap, energies, g, run dir) of the last accepted point
    scale = 1.0
    for it in range(args.steps + 1):
        name = f"close{it}"
        xyz = sysd / "geoms" / f"{name}.xyz"
        write_xyz(
            xyz, symbols, r, f"{SYSTEM['name']} MECI tightening step {it}, Angstrom"
        )
        seed = None if best is None else best[4]
        g0o = run(args.cas, "grad0", name, xyz, seed)
        g1o = run(args.cas, "grad1", name, xyz, seed)
        g = (
            np.load(g1o / "gradient.npy") - np.load(g0o / "gradient.npy")
        ).ravel()  # hartree/bohr
        e = casscf_energies(g1o)
        gap = float(e[1] - e[0])
        accepted = bool(best is None or gap < best[1])
        history.append(
            {
                "step": it,
                "energies": e.tolist(),
                "gap": gap,
                "norm_g": float(np.linalg.norm(g)),
                "accepted": accepted,
            }
        )
        print(
            f"step {it}: E = {e}, gap = {gap:.3e} Eh, "
            f"|g| = {np.linalg.norm(g):.3e}, {'accepted' if accepted else 'rejected'}",
            flush=True,
        )
        if accepted:
            best, scale = (r, gap, e, g, g0o), 1.0
        else:
            scale /= 2
        if best[1] < SYSTEM["gap_bar"] or it == args.steps:
            break
        # Newton on the gap along g: d(gap) = g . dR, so dR = -gap g / |g|^2 (bohr)
        r0, gap0, _, gb, _ = best
        r = r0 - scale * (gap0 * gb / (gb @ gb)).reshape(-1, 3) * BOHR
    r, gap, e, g, seed = best
    name = seed.name.split(".")[0]
    xyz = sysd / "geoms" / f"{name}.xyz"
    h = np.load(run(args.cas, "nac", name, xyz, seed) / "nac.npy").ravel()
    x = g / np.linalg.norm(g)
    y = h - (h @ x) * x
    y /= np.linalg.norm(y)
    write_xyz(
        sysd / "meci.xyz",
        symbols,
        r,
        f"{SYSTEM['name']} DF-SA3-CASSCF({args.cas},{args.cas})/cc-pVDZ S1/S0 "
        "intersection "
        f"(closed along g), gap {gap:.2e} Eh, Angstrom",
    )
    plane = {
        "point": str((sysd / "meci.xyz").relative_to(ROOT)),
        "run": name,
        "energies": e.tolist(),
        "gap": float(gap),
        "g": g.tolist(),
        "h": h.tolist(),
        "norm_g": float(np.linalg.norm(g)),
        "norm_h": float(np.linalg.norm(h)),
        "g_dot_h_over_norms": float(g @ h / np.linalg.norm(g) / np.linalg.norm(h)),
        "x": x.tolist(),
        "y": y.tolist(),
        "units": "g, h hartree/bohr; x, y unit vectors over the 3N Cartesians "
        "(atom order of the xyz)",
        "history": history,
    }
    (sysd / "plane.json").write_text(json.dumps(plane, indent=1) + "\n")


def geometries(cas):
    """(set, label, parameter, coords) for every geometry of the loops and cuts."""
    sysd = system_dir(cas)
    plane = json.loads((sysd / "plane.json").read_text())
    symbols, r0 = read_xyz(sysd / "meci.xyz")
    x = np.array(plane["x"]).reshape(-1, 3)
    y = np.array(plane["y"]).reshape(-1, 3)
    out = []
    for radius in RADII:
        tag = f"loop{radius:g}"
        for k in range(NPOINT):
            th = 2 * math.pi * k / NPOINT
            out.append(
                (
                    tag,
                    f"{tag}_{k:02d}",
                    math.degrees(th),
                    r0 + radius * (math.cos(th) * x + math.sin(th) * y),
                )
            )
    for tag, v in (("cutg", x), ("cuth", y)):
        for k, t in enumerate(CUT):
            out.append((tag, f"{tag}_{k:02d}", float(t), r0 + t * v))
    return symbols, out


def geoms(args):
    symbols, out = geometries(args.cas)
    for tag, label, p, c in out:
        unit = "degrees" if tag.startswith("loop") else "Angstrom along the unit vector"
        write_xyz(
            system_dir(args.cas) / "geoms" / f"{label}.xyz",
            symbols,
            c,
            f"{tag} {p:.6f} {unit}, Angstrom",
        )
    print(f"{len(out)} geometries")


def sweep(args):
    """Every point's CASSCF starts from the intersection's own (its grad0 run's
    orbitals and CI), so all points follow one solution."""
    sysd = system_dir(args.cas)
    seed = (
        sysd / "runs" / f"{json.loads((sysd / 'plane.json').read_text())['run']}.grad0"
    )
    _, out = geometries(args.cas)
    sel = [o for o in out if args.only is None or o[0] in args.only]
    for _, label, _, _ in sel:
        run(args.cas, "energy", label, sysd / "geoms" / f"{label}.xyz", seed)


def nevpt2_record(out):
    return json.loads((out / "nevpt2.json").read_text())


def tables(args):
    sysd = system_dir(args.cas)
    _, out = geometries(args.cas)
    rows = {}
    for tag, label, p, _ in out:
        o = sysd / "runs" / f"{label}.energy"
        if not (o / "done").exists():
            continue
        e_cas = casscf_energies(o)
        rec = nevpt2_record(o)
        e_qd = np.array(rec["quasi_degenerate"]["energies"])
        heff = np.array(rec["quasi_degenerate"]["effective_hamiltonian"])
        drop = [[c["dropped"] for c in ro["classes"]] for ro in rec["roots"]]
        rows.setdefault(tag, []).append((label, p, e_cas, e_qd, heff, drop))
    (sysd / "tables").mkdir(exist_ok=True)
    summary = {}
    for tag, rs in rows.items():
        with (sysd / "tables" / f"{tag}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["label", "theta_deg" if tag.startswith("loop") else "t_angstrom"]
                + [f"e_cas{i}" for i in range(3)]
                + [f"e_qd{i}" for i in range(3)]
                + ["gap_cas", "gap_qd"]
                + [f"heff{i}{j}" for i in range(3) for j in range(3)]
                + [f"sir_dropped{i}" for i in range(3)]
            )
            for label, p, ec, eq, h, drop in rs:
                w.writerow(
                    [label, f"{p:.6f}"]
                    + [f"{v:.12f}" for v in ec]
                    + [f"{v:.12f}" for v in eq]
                    + [f"{ec[1] - ec[0]:.12e}", f"{eq[1] - eq[0]:.12e}"]
                    + [f"{v:.12f}" for v in h.ravel()]
                    + [str(d[CLASSES.index("Sir")]) for d in drop]
                )
        gc = np.array([r[2][1] - r[2][0] for r in rs])
        gq = np.array([r[3][1] - r[3][0] for r in rs])
        corr = np.array(
            [np.diag(r[4]) - r[2] for r in rs]
        )  # each root's PC-NEVPT2 correlation, H_eff's diagonal
        summary[tag] = {
            "points": len(rs),
            "gap_cas_min": gc.min(),
            "gap_cas_max": gc.max(),
            "gap_qd_min": gq.min(),
            "gap_qd_max": gq.max(),
            "gap_cas_oscillation": gc.max() - gc.min(),
            "gap_qd_oscillation": gq.max() - gq.min(),
            "dropped_sets": len({str(r[5]) for r in rs}),
        }
        if tag.startswith("loop"):
            # the part of each curve no smooth function of the angle holds
            # (Fourier order <= 4)
            summary[tag]["gap_cas_rough"] = np.ptp(rough(gc))
            summary[tag]["gap_qd_rough"] = np.ptp(rough(gq))
            for i in range(3):
                summary[tag][f"corr{i}_rough"] = np.ptp(rough(corr[:, i]))
        plot(sysd / "plots" / f"{tag}.svg", tag, [p for _, p, *_ in rs], gc, gq)
    (sysd / "tables" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


CLASSES = ["Sr", "Si", "Sijrs", "Sijr", "Srsi", "Srs", "Sij", "Sir"]


def rough(y, order=4):
    """y less its least-squares Fourier series to `order` over equally spaced angles."""
    n = len(y)
    th = 2 * np.pi * np.arange(n) / n
    a = np.column_stack(
        [np.ones(n)]
        + [f(k * th) for k in range(1, order + 1) for f in (np.cos, np.sin)]
    )
    c, *_ = np.linalg.lstsq(a, y, rcond=None)
    return y - a @ c


def plot(path, tag, xs, gc, gq):
    """A plain SVG line plot of the two gaps (no plotting library in the lock)."""
    path.parent.mkdir(exist_ok=True)
    W, H, L, R, T, B = 640, 400, 90, 20, 40, 50
    xs = np.array(xs)
    ys = np.concatenate([gc, gq]) * 1e3  # mEh
    y0, y1 = min(0.0, ys.min()), ys.max() * 1.05 or 1.0
    x0, x1 = xs.min(), xs.max()

    def px(v):
        return L + (v - x0) / (x1 - x0) * (W - L - R)

    def py(v):
        return H - B - (v - y0) / (y1 - y0) * (H - T - B)

    def el(name, text="", **attrs):
        a = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in attrs.items())
        return f"<{name} {a}>{text}</{name}>"

    def line(vals, color):
        pairs = list(zip(xs, vals * 1e3, strict=True))
        pts = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in pairs)
        dots = "".join(
            el("circle", cx=f"{px(a):.1f}", cy=f"{py(b):.1f}", r=2.5, fill=color)
            for a, b in pairs
        )
        poly = el("polyline", fill="none", stroke=color, stroke_width=1.5, points=pts)
        return poly + dots

    xl = (
        "loop angle (degrees)"
        if tag.startswith("loop")
        else "displacement along the unit vector (Angstrom)"
    )
    ticks = ""
    for v in np.linspace(y0, y1, 5):
        y = f"{py(v):.1f}"
        ticks += el("line", x1=L, x2=W - R, y1=y, y2=y, stroke="#ddd")
        ticks += el(
            "text", f"{v:.4g}", x=L - 6, y=f"{py(v) + 4:.1f}", text_anchor="end"
        )
    for v in np.linspace(x0, x1, 5):
        ticks += el(
            "text", f"{v:.4g}", x=f"{px(v):.1f}", y=H - B + 16, text_anchor="middle"
        )
    mid = "middle"
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        'font-family="sans-serif" font-size="12">'
        + el("rect", width=W, height=H, fill="white")
        + ticks
        + el(
            "rect",
            x=L,
            y=T,
            width=W - L - R,
            height=H - T - B,
            fill="none",
            stroke="#444",
        )
        + line(gc, "#1f77b4")
        + line(gq, "#d62728")
        + el(
            "text", f"{tag}: S1 - S0 gap", x=W / 2, y=22, text_anchor=mid, font_size=14
        )
        + el("text", xl, x=W / 2, y=H - 12, text_anchor=mid)
        + el(
            "text",
            "gap (mEh)",
            x=16,
            y=H / 2,
            text_anchor=mid,
            transform=f"rotate(-90 16 {H / 2})",
        )
        + el("text", "CASSCF", x=L + 10, y=T + 16, fill="#1f77b4")
        + el("text", "PC-QD-NEVPT2", x=L + 10, y=T + 32, fill="#d62728")
        + "</svg>\n"
    )
    path.write_text(svg)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=["close", "geoms", "sweep", "tables"])
    p.add_argument("--system", choices=sorted(SYSTEMS), default="ethylene")
    p.add_argument("--cas", type=int, choices=[2, 4, 6], default=None)
    p.add_argument(
        "--steps", type=int, default=4, help="close: at most this many steps along g"
    )
    p.add_argument(
        "--start",
        default=None,
        help="close: the starting xyz (default the tree's #856 point)",
    )
    p.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="sweep: only these sets (loop0.002 loop0.02 cutg cuth)",
    )
    args = p.parse_args()
    global SYSTEM
    SYSTEM = SYSTEMS[args.system]
    if args.cas is None:
        args.cas = min(SYSTEM["dirs"])
    if args.cas not in SYSTEM["dirs"]:
        p.error(f"--cas {args.cas} is not one of {args.system}'s")
    {"close": close, "geoms": geoms, "sweep": sweep, "tables": tables}[args.command](
        args
    )


if __name__ == "__main__":
    sys.exit(main())
