#!/usr/bin/env python3
"""The conventional PC-QD-NEVPT2's rotation artifact at PSB3's CASSCF S1/S0
intersection, and the uniform theory beside it (#4331, steps 1 to 3).

The point, loops and cuts are #4354's (`systems/psb3_meci/`): DF-SA3-CASSCF
(6,6)/cc-pVDZ over the pi space, cc-pVDZ-JKFIT, three singlets at equal
weights, charge +1. Each geometry's state is this file's own PySCF SA-CASSCF
(PySCF's default mc1step with the spin fixed to a singlet, then the
generator's `casscf`, mc1step at conv_tol_grad 1e-8; each geometry started
from the previous one's orbitals), made SA-canonical by the generator's
`sa_canonical`, with its integral blocks (`integral_blocks`) and every
ordered pair's transition RDMs (`transition_rdms`). Both theories come from
`uniform.effective_hamiltonian`: `block=True` is the conventional one.

Subcommands, run from the repository root on the host:

    OMP_NUM_THREADS=2 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/artifact.py rotation
    ... artifact.py sweep --only loop0.002 [--only loop0.02 ...]
    ... artifact.py report

- `rotation`: at the point (`meci.xyz`), the reference pair (roots 0 and 1)
  rotated by theta = 0, 5, ..., 90 degrees; the transition RDMs rotated
  (`uniform.rotate_rdms`) and both theories evaluated in the rotated frame.
  The model-space Hamiltonian h = W^T diag(E) W is carried whole: the
  uniform theory takes it as is (its frame-covariant form), the conventional
  one takes its diagonal in the denominators (`block=True` over diag(h)) and
  its off-diagonal added to H_eff, which is what Park's QD does with a
  non-eigen frame. `results/rotation.csv`.
- `sweep`: each named set of #4354's geometries in order, each CASSCF from
  the previous point's orbitals; both theories' energies beside #4354's
  conventional ones from the Rust code. `results/<set>.csv`.
- `report`: the tables' summaries, `systems/fit.py`'s measure over
  `results/` (as for #4354's tables) and the SVG plots, into
  `results/summary.json` and `results/*.svg`.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import pathlib
import signal
import time
import types

import numpy
import states
import uniform

ref = states.ref
HERE = pathlib.Path(__file__).resolve().parent
PSB3 = HERE / "systems" / "psb3_meci"
RESULTS = HERE / "results"
SETS = ("loop0.002", "loop0.02", "cutg", "cuth")
CAS = (6, 6)  # (nelecas, ncas), the generator's order
THIRD = [1 / 3, 1 / 3, 1 / 3]
CONV_TOL_GRAD = 1e-8  # #4354's `[casscf] conv_tol_grad`
# The sweep's: the generator's own CONV_TOL_GRAD. At 1e-8 the tight mc1step
# stalls on the loops' first point (|g| floors just above it, as on LiF);
# the energies' error goes as |g|^2, far under the 1e-6 bar against Rust.
SWEEP_GRAD = 1e-7
POINT_SECONDS = 900  # a point that takes longer is recorded as failed
RESTARTS = 3  # beyond the generator's own two in `optimize`
AUX = "cc-pVDZ-JKFIT"  # data/aux_basis's stem
ANGLES = numpy.arange(0.0, 90.0 + 1e-9, 5.0)


# ------------------------------------------------------------ the states


def read_xyz(path: pathlib.Path) -> list:
    lines = path.read_text().splitlines()
    count = int(lines[0])
    return [
        (f[0], tuple(float(x) for x in f[1:4]))
        for f in map(str.split, lines[2 : 2 + count])
    ]


def molecule(atoms: list, charge: int = 0, unit: str = "Angstrom"):
    """The molecule over this tree's data/basis cc-pVDZ (spherical)."""
    symbols = {s for s, _ in atoms}
    return ref.gto.M(
        atom=[[s, c] for s, c in atoms],
        unit=unit,
        basis=ref.pyscf_basis("cc-pVDZ.json", symbols),
        charge=charge,
        cart=False,
        verbose=0,
    )


def build_state(
    name: str,
    mol,
    cas: tuple,
    weights: list,
    mo0: numpy.ndarray | None = None,
    aux: str = AUX,
    conv_tol_grad: float = CONV_TOL_GRAD,
    loose: bool | None = None,
) -> tuple:
    """A case's `ref.State` and transition RDMs from a DF-SA-CASSCF at
    `weights` over the data/aux_basis set `aux`, started from mo0 (the
    RHF's orbitals when None): the
    generator's `casscf`, `sa_canonical`, `integral_blocks` and
    `transition_rdms`, at `conv_tol_grad` without the polish. `loose`
    (default: only from the RHF) runs PySCF's own mc1step first.
    Returns (state, rdms, the CASSCF's orbitals, seconds per part)."""
    nelecas, ncas = cas
    symbols = {mol.atom_symbol(i) for i in range(mol.natm)}
    auxbasis = ref.pyscf_basis(f"../aux_basis/{aux}.json", symbols)
    seconds = {}
    start = time.perf_counter()
    if loose is None:
        loose = mo0 is None
    if mo0 is None:
        mf = ref.scf.RHF(mol)
        mf.conv_tol, mf.max_cycle, mf.verbose = 1e-10, 200, 0
        mf.kernel()
        assert mf.converged, f"{name}: RHF did not converge"
        mo0 = mf.mo_coeff
    else:
        # Another geometry's orbitals are not orthonormal in this one's AO
        # metric, and mc1step does not re-orthonormalise its start: from
        # them it reaches an energy 1.7e-3 Eh below #4354's. Loewdin, in
        # the new metric.
        m = mo0.T @ mol.intor("int1e_ovlp") @ mo0
        w, v = numpy.linalg.eigh(m)
        mo0 = mo0 @ (v * w**-0.5) @ v.T
    seconds["rhf"] = time.perf_counter() - start
    start = time.perf_counter()
    # PySCF's own SA-CASSCF at its default step controls first: the
    # generator's tight augmented-Hessian tolerances take 1-micro steps of
    # 30 JK each from an RHF start and stall short of the minimum.
    if loose:
        first = ref.mcscf.CASSCF(ref.fitted_scf(mol, auxbasis, mo0), ncas, nelecas)
        first = first.density_fit(auxbasis=auxbasis)
        first.fix_spin_(ss=0)
        first = first.state_average_(weights)
        first.conv_tol, first.max_cycle_macro, first.verbose = 1e-9, 100, 0
        first.kernel(mo0)
        assert first.converged, f"{name}: the loose SA-CASSCF did not converge"
        mo0 = first.mo_coeff
    seconds["casscf_loose"] = time.perf_counter() - start
    start = time.perf_counter()
    mc = ref.casscf(
        ref.fitted_scf(mol, auxbasis, mo0), ncas, nelecas, weights, auxbasis
    )
    mc.conv_tol_grad = conv_tol_grad
    mc.max_cycle_macro = 50
    ref.optimize(mc, mc.kernel, mo0)
    # mc1step at these tolerances can stop a step short of conv_tol_grad;
    # a restart from its own orbitals and CI resets its step and finishes.
    for _ in range(RESTARTS):
        if mc.converged:
            break
        mc.kernel(mc.mo_coeff, mc.ci)
    assert mc.converged, f"{name}: the SA-CASSCF did not converge"
    orbitals = mc.mo_coeff
    energies = list(mc.e_states)
    seconds["casscf"] = time.perf_counter() - start
    start = time.perf_counter()
    casci, roots, _ = ref.sa_canonical(
        name, mol, auxbasis, orbitals, energies, weights, cas
    )
    blocks = ref.integral_blocks(name, casci, casci.mo_coeff, casci.mo_energy)
    state = ref.State(
        name=name,
        record={},
        casci=types.SimpleNamespace(
            ncore=casci.ncore, ncas=casci.ncas, nelecas=casci.nelecas
        ),
        mo=casci.mo_coeff,
        mo_energy=casci.mo_energy,
        ci=list(casci.ci),
        energies=numpy.asarray(roots),
        weights=weights,
        blocks=blocks,
    )
    seconds["canonical"] = time.perf_counter() - start
    start = time.perf_counter()
    rdms, _, _ = ref.transition_rdms(state)
    seconds["rdms"] = time.perf_counter() - start
    return state, rdms, orbitals, seconds


# ------------------------------------------------------------ the theories


def theories(state, rdms, h: numpy.ndarray | None = None) -> dict:
    """Both theories over the frame of `rdms`, whose model-space Hamiltonian
    is h (diag(state.energies) when None). The conventional one with a
    non-diagonal h: `block=True` over diag(h), h's off-diagonal added to
    H_eff. Timed: the pair blocks once, then each solve."""
    n = len(state.ci)
    h = numpy.diag(state.energies) if h is None else h
    start = time.perf_counter()
    pairs = uniform.all_pair_blocks(state.blocks, rdms, n)
    t_pairs = time.perf_counter() - start
    start = time.perf_counter()
    uni = uniform.effective_hamiltonian(state, rdms, h=h, pairs=pairs)
    t_uni = time.perf_counter() - start
    start = time.perf_counter()
    conv = uniform.effective_hamiltonian(
        state, rdms, h=numpy.diag(numpy.diag(h)), block=True, pairs=pairs
    )
    t_conv = time.perf_counter() - start
    off = h - numpy.diag(numpy.diag(h))
    if numpy.any(off):
        conv["heff"] = conv["heff"] + off
        conv["eigenvalues"] = numpy.linalg.eigvalsh(conv["heff"])
    return {
        "uniform": uni,
        "conventional": conv,
        "seconds": {"pairs": t_pairs, "uniform": t_uni, "conventional": t_conv},
    }


def dropped(out: dict, key: str = "Sir") -> list:
    """The class's dropped count per solve (per ket with the block switch)."""
    return [r.get("dropped") for r in out["report"][key]]


# ------------------------------------------------------------ the runs


def rotation(args) -> None:
    atoms = read_xyz(PSB3 / "meci.xyz")
    state, rdms, _, seconds = build_state("psb3_meci", molecule(atoms, 1), CAS, THIRD)
    print("built", {k: round(v, 1) for k, v in seconds.items()}, flush=True)
    e = state.energies
    print(f"CASSCF roots {e.tolist()}, pair gap {e[1] - e[0]:.3e}", flush=True)
    rows = []
    for theta in ANGLES:
        t = math.radians(theta)
        w = numpy.eye(3)
        w[:2, :2] = [[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]
        h = w.T @ numpy.diag(e) @ w
        h = 0.5 * (h + h.T)
        out = theories(state, uniform.rotate_rdms(rdms, w), h)
        row = {"theta_deg": theta}
        for label in ("conventional", "uniform"):
            for i, v in enumerate(out[label]["eigenvalues"]):
                row[f"{label}{i}"] = float(v)
            row[f"{label}_refusals"] = len(out[label]["refusals"])
        row["sir_dropped_conventional"] = " ".join(
            map(str, dropped(out["conventional"]))
        )
        row["sir_dropped_uniform"] = " ".join(map(str, dropped(out["uniform"])))
        rows.append(row)
        print(
            f"theta {theta:4.0f}: conv {row['conventional0']:.9f} "
            f"{row['conventional1']:.9f} uni {row['uniform0']:.9f} "
            f"{row['uniform1']:.9f}",
            flush=True,
        )
    write_csv(RESULTS / "rotation.csv", rows)
    meta = {
        "casscf_roots": e.tolist(),
        "pair_gap": float(e[1] - e[0]),
        "seconds": seconds,
    }
    (RESULTS / "rotation.json").write_text(json.dumps(meta, indent=1) + "\n")


def rust_table(name: str) -> dict:
    with (PSB3 / "tables" / f"{name}.csv").open() as f:
        return {r["label"]: r for r in csv.DictReader(f)}


def sweep(args) -> None:
    # The first point starts from the point's own SA-CASSCF, from its RHF
    # (as the rotation test's): the loops' first point from its RHF stalls.
    # Each later point starts from the previous one's orbitals,
    # orthonormalised in its own metric (`build_state`).
    atoms = read_xyz(PSB3 / "meci.xyz")
    _, _, mo, _ = build_state("psb3_meci", molecule(atoms, 1), CAS, THIRD)
    print("start orbitals from the point's RHF", flush=True)
    for name in args.only:
        rust = rust_table(name)
        rows = []
        for label, r in rust.items():
            atoms = read_xyz(PSB3 / "geoms" / f"{label}.xyz")
            start = time.perf_counter()
            signal.alarm(POINT_SECONDS)
            try:
                state, rdms, mo_next, seconds = build_state(
                    label,
                    molecule(atoms, 1),
                    CAS,
                    THIRD,
                    mo,
                    conv_tol_grad=SWEEP_GRAD,
                )
            except (TimeoutError, AssertionError) as error:
                print(f"{label}: FAILED ({error})", flush=True)
                continue
            finally:
                signal.alarm(0)
            mo = mo_next
            out = theories(state, rdms)
            coord = r["theta_deg"] if "theta_deg" in r else r["t_angstrom"]
            row = {"label": label, "coord": float(coord)}
            for i in range(3):
                row[f"e_cas{i}"] = float(state.energies[i])
                row[f"rust_cas{i}"] = float(r[f"e_cas{i}"])
                row[f"rust_qd{i}"] = float(r[f"e_qd{i}"])
                row[f"conv{i}"] = float(out["conventional"]["eigenvalues"][i])
                row[f"uni{i}"] = float(out["uniform"]["eigenvalues"][i])
            row["conv_vs_rust"] = max(
                abs(row[f"conv{i}"] - row[f"rust_qd{i}"]) for i in range(3)
            )
            row["cas_vs_rust"] = max(
                abs(row[f"e_cas{i}"] - row[f"rust_cas{i}"]) for i in range(3)
            )
            row["sir_dropped_conventional"] = " ".join(
                map(str, dropped(out["conventional"]))
            )
            row["sir_dropped_uniform"] = " ".join(map(str, dropped(out["uniform"])))
            row["refusals"] = len(out["conventional"]["refusals"]) + len(
                out["uniform"]["refusals"]
            )
            row["seconds"] = time.perf_counter() - start
            rows.append(row)
            print(
                f"{label}: cas-rust {row['cas_vs_rust']:.1e} conv-rust "
                f"{row['conv_vs_rust']:.1e} uni-conv gap "
                f"{(row['uni1'] - row['uni0']) - (row['conv1'] - row['conv0']):+.3e}"
                f" ({row['seconds']:.0f} s: "
                + ", ".join(f"{k} {v:.0f}" for k, v in seconds.items())
                + ")",
                flush=True,
            )
            write_csv(RESULTS / f"{name}.csv", rows)


def write_csv(path: pathlib.Path, rows: list) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: number(v) for k, v in row.items()})


def number(v):
    """An energy to 1e-12 Eh, a difference to seven digits."""
    if not isinstance(v, float):
        return v
    return f"{v:.12f}" if abs(v) >= 1 else f"{v:.7e}"


def _timeout(signum, frame):
    raise TimeoutError(f"over {POINT_SECONDS} s")


def main() -> None:
    signal.signal(signal.SIGALRM, _timeout)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("rotation")
    p = sub.add_parser("sweep")
    p.add_argument("--only", action="append", choices=SETS, required=True)
    sub.add_parser("report")
    args = parser.parse_args()
    {"rotation": rotation, "sweep": sweep, "report": report}[args.command](args)


# ------------------------------------------------------------ the report


def read_csv(path: pathlib.Path) -> list:
    with path.open() as f:
        return list(csv.DictReader(f))


def column(rows: list, key: str) -> numpy.ndarray:
    return numpy.array([float(r[key]) for r in rows])


def rough(y: numpy.ndarray, order: int = 4) -> numpy.ndarray:
    """y less its least-squares Fourier series to `order` over equally
    spaced angles: #4332's non-smooth part (its driver's `rough`)."""
    th = 2 * numpy.pi * numpy.arange(len(y)) / len(y)
    a = numpy.column_stack(
        [numpy.ones(len(y))]
        + [f(k * th) for k in range(1, order + 1) for f in (numpy.cos, numpy.sin)]
    )
    c, *_ = numpy.linalg.lstsq(a, y, rcond=None)
    return y - a @ c


def fit_module():
    spec = importlib.util.spec_from_file_location("fit", HERE / "systems" / "fit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def svg(path: pathlib.Path, title: str, xlabel: str, ylabel: str, xs, series):
    """A plain SVG line plot of (label, values, colour) series."""
    w, h, left, right, top, bottom = 640, 400, 90, 20, 40, 50
    xs = numpy.asarray(xs, dtype=float)
    ys = numpy.concatenate([v for _, v, _ in series])
    y0, y1 = ys.min(), ys.max()
    if y1 - y0 < 1e-30:
        y0, y1 = y0 - 1, y1 + 1
    pad = 0.05 * (y1 - y0)
    y0, y1 = y0 - pad, y1 + pad
    x0, x1 = xs.min(), xs.max()

    def px(v):
        return left + (v - x0) / (x1 - x0) * (w - left - right)

    def py(v):
        return h - bottom - (v - y0) / (y1 - y0) * (h - top - bottom)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        'font-family="sans-serif" font-size="12">',
        f'<rect width="{w}" height="{h}" fill="white"/>',
    ]
    for v in numpy.linspace(y0, y1, 5):
        out.append(
            f'<line x1="{left}" x2="{w - right}" y1="{py(v):.1f}" y2="{py(v):.1f}" '
            f'stroke="#ddd"/><text x="{left - 6}" y="{py(v) + 4:.1f}" '
            f'text-anchor="end">{v:.4g}</text>'
        )
    for v in numpy.linspace(x0, x1, 5):
        out.append(
            f'<text x="{px(v):.1f}" y="{h - bottom + 16}" '
            f'text-anchor="middle">{v:.4g}</text>'
        )
    out.append(
        f'<rect x="{left}" y="{top}" width="{w - left - right}" '
        f'height="{h - top - bottom}" fill="none" stroke="#444"/>'
    )
    for k, (label, values, colour) in enumerate(series):
        pts = " ".join(
            f"{px(a):.1f},{py(b):.1f}" for a, b in zip(xs, values, strict=True)
        )
        out.append(
            f'<polyline fill="none" stroke="{colour}" stroke-width="1.5" '
            f'points="{pts}"/>'
        )
        out.append(
            f'<text x="{left + 10}" y="{top + 16 + 16 * k}" '
            f'fill="{colour}">{label}</text>'
        )
    out.append(
        f'<text x="{w / 2}" y="22" text-anchor="middle" font-size="14">{title}</text>'
    )
    out.append(f'<text x="{w / 2}" y="{h - 12}" text-anchor="middle">{xlabel}</text>')
    out.append(
        f'<text x="16" y="{h / 2}" text-anchor="middle" '
        f'transform="rotate(-90 16 {h / 2})">{ylabel}</text>'
    )
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


BLUE, RED, GREEN, GREY = "#1f77b4", "#d62728", "#2ca02c", "#7f7f7f"


def report(args) -> None:
    summary = {}
    path = RESULTS / "rotation.csv"
    if path.exists():
        rows = read_csv(path)
        theta = column(rows, "theta_deg")
        rot = {}
        for label in ("conventional", "uniform"):
            e = numpy.column_stack([column(rows, f"{label}{i}") for i in range(3)])
            spread = e.max(axis=0) - e.min(axis=0)
            rot[label] = {
                "spread_per_root": spread.tolist(),
                "spread": float(spread.max()),
                "sum01_spread": float(numpy.ptp(e[:, 0] + e[:, 1])),
            }
        rot |= json.loads((RESULTS / "rotation.json").read_text())
        summary["rotation"] = rot
        svg(
            RESULTS / "rotation.svg",
            "PSB3 at the point: eigenvalues against the pair's rotation",
            "theta (degrees)",
            "E(theta) - E(0) (micro-Eh)",
            theta,
            [
                (
                    f"{label} S{i}",
                    1e6 * (column(rows, f"{label}{i}") - float(rows[0][f"{label}{i}"])),
                    colour,
                )
                for label, i, colour in (
                    ("conventional", 0, RED),
                    ("conventional", 1, "#ff9896"),
                    ("uniform", 0, BLUE),
                    ("uniform", 1, "#aec7e8"),
                )
            ],
        )
    fit = fit_module()
    for name in SETS:
        path = RESULTS / f"{name}.csv"
        if not path.exists():
            continue
        rows = read_csv(path)
        x = column(rows, "coord")
        gaps = {
            k: column(rows, f"{k}1") - column(rows, f"{k}0")
            for k in ("e_cas", "rust_qd", "conv", "uni")
        }
        entry = {
            "points": len(rows),
            "conv_vs_rust_max": float(column(rows, "conv_vs_rust").max()),
            "cas_vs_rust_max": float(column(rows, "cas_vs_rust").max()),
            "uni_minus_conv_gap": [
                float((gaps["uni"] - gaps["conv"]).min()),
                float((gaps["uni"] - gaps["conv"]).max()),
            ],
            "gap_range": {k: [float(v.min()), float(v.max())] for k, v in gaps.items()},
            "sir_dropped_uniform": sorted({r["sir_dropped_uniform"] for r in rows}),
            "sir_dropped_conventional": sorted(
                {r["sir_dropped_conventional"] for r in rows}
            ),
            "refusals": int(column(rows, "refusals").sum()),
            "seconds_per_point": float(column(rows, "seconds").mean()),
        }
        if name.startswith("loop") and len(rows) == 24:
            entry["gap_nonsmooth"] = {
                k: float(numpy.ptp(rough(v))) for k, v in gaps.items()
            }
        summary[name] = entry
        svg(
            RESULTS / f"{name}.svg",
            f"PSB3 {name}: S1 - S0",
            "loop angle (degrees)"
            if name.startswith("loop")
            else "displacement (Angstrom)",
            "gap (mEh)",
            x,
            [
                ("CASSCF", 1e3 * gaps["e_cas"], GREY),
                ("conventional, Rust (#4354)", 1e3 * gaps["rust_qd"], GREEN),
                ("conventional, this prototype", 1e3 * gaps["conv"], RED),
                ("uniform", 1e3 * gaps["uni"], BLUE),
            ],
        )
    # The two loops fitted jointly, as #4354 measured its own tables, once
    # per theory: each theory's QD energies in the e_qd columns.
    loops = [
        n for n in SETS if n.startswith("loop") and (RESULTS / f"{n}.csv").exists()
    ]
    if len(loops) == 2:
        for label, key in (
            ("conventional", "conv"),
            ("uniform", "uni"),
            ("rust", "rust_qd"),
        ):
            tables = RESULTS / "fit" / label
            tables.mkdir(parents=True, exist_ok=True)
            for name in loops:
                rows = read_csv(RESULTS / f"{name}.csv")
                out = []
                for r in rows:
                    o = {"label": r["label"], "theta_deg": r["coord"]}
                    for i in range(2):
                        o[f"e_cas{i}"] = r[f"e_cas{i}"]
                        o[f"e_qd{i}"] = r[f"{key}{i}"]
                    o["gap_cas"] = repr(float(r["e_cas1"]) - float(r["e_cas0"]))
                    o["gap_qd"] = repr(float(r[f"{key}1"]) - float(r[f"{key}0"]))
                    out.append(o)
                with (tables / f"{name}.csv").open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(out[0]))
                    writer.writeheader()
                    writer.writerows(out)
            summary.setdefault("fit", {})[label] = fit.measure(tables)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
