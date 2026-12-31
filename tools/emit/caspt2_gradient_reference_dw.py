#!/usr/bin/env python3
"""Write mrpt/gpu/tests/data/caspt2_gradient_dw/: the CASPT2 gradient's
references (docs/caspt2_gradient.md, "The decisions") at dynamic weights,
of the XDW and RMS forms and of a doublet, five-point differences of this
tree's own `[caspt2]` total energy along every Cartesian component. One
file a CASSCF (`cases`), over cc-pVDZ-JKFIT:

- `h2co_skew_ccpvdz_sa3`: the skew H2CO, CAS(4,3), cc-pVDZ, three roots at
  equal weights: `xdw` (zeta = 50) and `rms`, each state's energy.
- `h2co_skew_ccpvdz_sa3_dw`: that at `dynamic_weights_beta = 3`: `xms`,
  `xdw`, `rms` and `ss`, each root's state-specific energy, unshifted.
- `h2o_skew_cation_sto3g`: the skew water cation, a doublet, CAS(5,4),
  STO-3G, one root: `ss`, unshifted.
- `h2o_skew_cation_sto3g_sa3`: its three lowest doublets at equal weights:
  `xms`.

They are the points of `mrpt/gpu/tests/common/caspt2_point.rs` but the one
root. **Every average's rotated states are taken at `shift = 0.2`**, that file's
`SHIFT`: unshifted, the H2CO's third XMS state has an Si denominator near
zero, refused as an intruder at equal weights.

**A point** is one run of the `fbf` binary a method: the first runs the
SCF, the CASSCF and its CASPT2, the others load that SCF and CASSCF
(`[scf] load`, `[casscf] load`), so a point's methods share one CASSCF.
Every point runs its own SCF, and its CASSCF starts there, but the
doublet's two: each of their other points starts from R0's converged CASSCF
(`[casscf] start = "input"`). A second solution, its active space another,
lies within 1e-4 hartree of R0's, and the SCF's start reaches it with the
oxygen's x moved by -0.01 bohr.

**Convergence, from the bar.** A state's energy is first order in the
orbitals' and the CI vectors' error, the gradient's norm over the
Hessian's least eigenvalue, about 0.1 hartree: at CONV_TOL_GRAD that is
1e-10 hartree, which the five-point rule's weights, 3/2 in sum, make 6e-8
hartree/bohr at STEP, under ERROR_BAR. The CI solver's residual bar is
relative to its largest diagonal element and is no key of the config: the
CASSCF holds it to a hundredth of `conv_tol_grad` over the energy, down to
1e-14 (`fb_mcscf::solve::ci_tolerance_for`).

**The noise** is the spread of each energy over R0 and TRANSLATIONS seeded
rigid translations of it, which move no energy but give every integral,
start and solve another rounding. It must be under NOISE.

**The states** are told apart by their order. No two can swap between R0
and a point where no energy moves by half the least gap: every root and
every state is held to that at every point, the largest move and the least
gap recorded, and the tool stops otherwise. **The CASSCF's solution** is
held beside them, one root's too: each point's active space overlaps R0's
by at least OVERLAP, the least singular value of the two spaces' overlap in
R0's metric, or the tool stops.

**Its error estimate** is the disagreement of the rule at STEP and at
twice it, which bounds the h^4 truncation, plus NOISE / STEP. A file is
written only with every estimate under ERROR_BAR and every sum over the
atoms under TRANSLATION. **The doublet's average has a step and a noise
bound of its own**, STEP / 16 and NOISE / 10: beside the second solution its
roots' energies are so anharmonic along the oxygen's x that the rule at STEP
and at twice it disagree by 1e-4 hartree/bohr. A sixteenth of the step makes
the truncation 16^4 times less, and the measured noise is under the bound.

Built from the commit the file's `revision` names, with the kernel
libraries of the same checkout, on one card under its lock:

    cmake --preset cuda && cmake --build build-cuda
    FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \\
        --target-dir target/cuda -p fb-steps --bin fbf
    bash -c '. devtools/lib.sh && with_gpu_card cuda \\
        env OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/caspt2_gradient_reference_dw.py \\
        --binary target/cuda/release/fbf'

`--runs DIR` keeps each finished run and reuses one of the same config,
geometry and binary; with it, `--seconds N` starts no run after N seconds
and exits 75, so that a set is made in several holds of the card, by the
same command until it exits 0. `--case` takes one file; `--time` runs R0
alone and prints the set's estimate. `--check` makes one component of a
file (CHECKED) again and holds it to the committed one, writing nothing.
Re-run it to regenerate; the files are never hand-edited.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dw_qd_nevpt2_derivative_reference import MRPT, ROOT, backend, git, moved, xyz_text

COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/caspt2_gradient_reference_dw.py --binary target/cuda/release/fbf"
)
OUT = MRPT / "caspt2_gradient_dw"
CONV_TOL_GRAD = 1e-11
CONV_TOL = 1e-13
BETA = 3.0
# The finer step (bohr) and the points of both, in units of it.
STEP = 2.5e-3
POINTS = (-4, -2, -1, 1, 2, 4)
# The least overlap of a point's active space with R0's.
OVERLAP = 0.95
# The bound on an energy's noise (hartree), the largest error estimate and
# the largest sum over atoms (hartree/bohr).
NOISE = 1e-10
ERROR_BAR = 1e-7
TRANSLATION = 1e-7
# The noise's rigid translations: their count, seed and range (bohr).
TRANSLATIONS = 3
SEED = 7237
RANGE = 0.5
# R0's energies in `--check` against the file's (hartree): the energy's own
# bar (docs/caspt2.md, "The bars").
GUARD = 1e-8
# The component `--check` makes again: the atom and the axis.
CHECKED = (1, 2)
# `--seconds`' exit status when runs are left, sysexits' EX_TEMPFAIL.
HOLD_OVER = 75


@dataclass(frozen=True)
class Case:
    """One CASSCF and the `[caspt2]` methods over it: the file's name, R0
    (symbol, bohr), the `[casscf]` lines but the convergence's, and each
    method's `[caspt2]` lines. With `from_r0`, of one method, every other
    point's CASSCF starts from R0's. `step` and `noise` are the case's."""

    name: str
    atoms: tuple
    basis: str
    casscf: str
    methods: dict[str, str]
    charge: int = 0
    multiplicity: int = 1
    from_r0: bool = False
    step: float = STEP
    noise: float = NOISE


def cases() -> list[Case]:
    """The set's cases."""
    h2co = json.loads(
        (MRPT / "qd_nevpt2_gradient" / "h2co_skew_ccpvdz_sa3.json").read_text()
    )
    h2co = tuple((a["symbol"], tuple(a["coord"])) for a in h2co["atoms"])
    opened = json.loads((MRPT / "qd_nevpt2" / "qd_nevpt2_open_shell.json").read_text())
    (cation,) = (
        tuple((symbol, tuple(at)) for symbol, at in case["atoms_bohr"])
        for case in opened["cases"]
        if case["name"] == "h2o_skew_cation_sto3g_sa3"
    )
    forms = {
        "xms": 'multistate = "xms"\nshift = 0.2\n',
        "xdw": 'multistate = "xdw"\nzeta = 50.0\nshift = 0.2\n',
        "rms": 'multistate = "rms"\nshift = 0.2\n',
    }
    sa3 = "ncas = 3\nnelecas = 4\nnroots = 3\n"
    cation_sa3 = Case(
        name="h2o_skew_cation_sto3g_sa3",
        atoms=cation,
        basis="sto-3g",
        casscf="ncas = 4\nnelecas = 5\nnroots = 3\n",
        methods={"xms": forms["xms"]},
        charge=1,
        multiplicity=2,
        from_r0=True,
        step=STEP / 16,
        noise=NOISE / 10,
    )
    return [
        Case(
            name="h2co_skew_ccpvdz_sa3",
            atoms=h2co,
            basis="cc-pvdz",
            casscf=sa3,
            methods={form: forms[form] for form in ("xdw", "rms")},
        ),
        Case(
            name="h2co_skew_ccpvdz_sa3_dw",
            atoms=h2co,
            basis="cc-pvdz",
            casscf=f"{sa3}dynamic_weights_beta = {BETA!r}\n",
            methods={**forms, "ss": ""},
        ),
        replace(
            cation_sa3,
            name="h2o_skew_cation_sto3g",
            casscf="ncas = 4\nnelecas = 5\n",
            methods={"ss": ""},
            step=STEP,
            noise=NOISE,
        ),
        cation_sa3,
    ]


def config_text(case: Case, method: str, label: str = "r0") -> str:
    """The config of a run at the point `label`: the case's first method
    runs the chain, the others load its SCF and CASSCF."""
    first = next(iter(case.methods))
    load = "" if method == first else "load = true\n"
    head = "" if method == first else f'input = "../{first}/fbf_output"\n'
    start = ""
    if case.from_r0 and label != "r0":
        head = f'input = "../../r0/{first}/fbf_output"\n'
        start = 'start = "input"\n'
    return (
        f'{head}output = "fbf_output"\n\n'
        f'[molecule]\nxyz = "molecule.xyz"\ncharge = {case.charge}\n'
        f"multiplicity = {case.multiplicity}\n\n"
        f'[basis]\nname = "{case.basis}"\n\n'
        f'[eri]\naux_basis = "cc-pvdz-jkfit"\nschwarz_threshold = 0.0\n\n'
        f"[scf]\n{load}commutator_tolerance = 1e-11\nenergy_tolerance = 1e-13\n"
        f"max_iterations = 200\n\n"
        f"[casscf]\n{load}{start}{case.casscf}conv_tol = {CONV_TOL!r}\n"
        f"conv_tol_grad = {CONV_TOL_GRAD!r}\nmax_cycle = 200\n\n"
        f"[caspt2]\n{case.methods[method]}"
    )


class HoldOver(Exception):
    """`--seconds` have passed with runs left."""


class Runs:
    """The binary's runs, each kept under `root` as `done.json` once it
    exits 0, and reused where the config, the geometry and the binary are
    the kept one's. No run starts once `seconds` have passed."""

    def __init__(
        self, binary: pathlib.Path, root: pathlib.Path, seconds: float | None = None
    ) -> None:
        self.binary = binary.resolve()
        self.digest = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        self.root = root.resolve()
        self.began = time.monotonic()
        self.seconds = seconds
        self.count = 0
        self.spent = 0.0
        self.card: str | None = None

    def run(self, where: pathlib.Path, config: str, xyz: str) -> dict:
        """One run's record: its energies, its CASSCF's, the coupled
        solves' largest residual and least denominator, its card and its
        seconds."""
        done = where / "done.json"
        key = {"config": config, "xyz": xyz, "binary": self.digest}
        if done.is_file():
            kept = json.loads(done.read_text())
            if kept["key"] == key:
                self.card = kept["card"]
                self.spent += kept["seconds"]
                return kept
        if self.seconds is not None and time.monotonic() - self.began > self.seconds:
            raise HoldOver
        shutil.rmtree(where, ignore_errors=True)
        where.mkdir(parents=True)
        (where / "molecule.xyz").write_text(xyz)
        (where / "run.toml").write_text(config)
        start = time.monotonic()
        ran = subprocess.run(
            [str(self.binary), str(where / "run.toml")],
            capture_output=True,
            text=True,
            check=False,
        )
        seconds = time.monotonic() - start
        if ran.returncode != 0:
            raise SystemExit(
                f"{where}: exit {ran.returncode}\n{ran.stderr or ran.stdout[-2000:]}"
            )
        out = where / "fbf_output"
        casscf = json.loads((out / "casscf.json").read_text())
        caspt2 = json.loads((out / "caspt2.json").read_text())
        states = caspt2["roots"]
        multistate = caspt2.get("multistate")
        record = {
            "key": key,
            "energies": multistate["energies"]
            if multistate
            else [state["energy"] for state in states],
            "casscf_energies": casscf["energies"],
            "weights": casscf["weights"],
            "gradient_norm": casscf["gradient_norm"],
            "residual": max(state["residual"] for state in states),
            "least_denominator": min(
                (state["least_denominator"] for state in states), key=abs
            ),
            "card": json.loads((out / "timing.json").read_text())["cards"][0],
            "seconds": seconds,
        }
        done.write_text(json.dumps(record) + "\n")
        self.count += 1
        self.spent += seconds
        self.card = record["card"]
        return record

    def point(self, case: Case, label: str, atoms: tuple) -> dict:
        """Every method's record at `atoms`, and the CASSCF's as `casscf`."""
        found = {
            method: self.run(
                self.root / case.name / label / method,
                config_text(case, method, label),
                xyz_text(atoms),
            )
            for method in case.methods
        }
        first = next(iter(found.values()))
        for method, record in found.items():
            assert record["casscf_energies"] == first["casscf_energies"], (
                f"{case.name} {label} {method}: not the point's CASSCF"
            )
        assert first["gradient_norm"] < CONV_TOL_GRAD, f"{case.name} {label}"
        casscf = {**first, "energies": first["casscf_energies"]}
        casscf["overlap"] = self.active_overlap(case, label)
        assert casscf["overlap"] > OVERLAP, (
            f"{case.name} {label}: another CASSCF solution than R0's, their active "
            f"spaces' overlap {casscf['overlap']:.3f}"
        )
        return {"casscf": casscf, **found}

    def active_overlap(self, case: Case, label: str) -> float:
        """The least singular value of the overlap of `label`'s active space
        with R0's, in R0's metric (C C^T)^-1."""
        first = next(iter(case.methods))
        r0, out = (
            self.root / case.name / at / first / "fbf_output" for at in ("r0", label)
        )
        shape = json.loads((r0 / "casscf.json").read_text())
        c0, c = (numpy.load(at / "casscf_orbitals.npy") for at in (r0, out))
        active = slice(shape["n_core"], shape["n_core"] + shape["ncas"])
        # C0^T (C0 C0^T)^-1 is C0's inverse.
        overlap = numpy.linalg.solve(c0, c)[active, active]
        return float(numpy.linalg.svd(overlap, compute_uv=False).min())


def displaced(case: Case, atom: int, axis: int, k: int) -> tuple:
    """R0 with one coordinate moved by k of the case's steps."""
    step = numpy.zeros((len(case.atoms), 3))
    step[atom, axis] = k * case.step
    return tuple(moved(case.atoms, step))


def five_point(series: dict, spacing: int, step: float) -> numpy.ndarray:
    """The five-point central difference of `series`, keyed by k, at
    `spacing` times `step`."""
    one, two = spacing, 2 * spacing
    return (series[-two] - 8 * series[-one] + 8 * series[one] - series[two]) / (
        12 * spacing * step
    )


def order_kept(name: str, r0: numpy.ndarray, points: numpy.ndarray) -> dict:
    """The largest move of an energy from R0 and R0's least gap, a move of
    half the gap or more refused: the order names a state only within that."""
    moves = float(numpy.abs(points - r0).max())
    if len(r0) == 1:
        return {"largest_move": moves, "least_gap": None}
    gap = float(numpy.diff(r0).min())
    assert moves < gap / 2, f"{name}: a state moved {moves}, the least gap {gap}"
    return {"largest_move": moves, "least_gap": gap}


def gradient_entry(case: Case, name: str, reference: dict, points: dict) -> dict:
    """One method's gradient from `points`, keyed (atom, axis, k):
    `gradient`, the value at twice the step and the error estimate, each a
    state's n_atom x 3, and the energies they are differences of."""
    energies = {
        at: numpy.array(record[name]["energies"]) for at, record in points.items()
    }
    r0 = numpy.array(reference[name]["energies"])
    shape = (len(case.atoms), 3)
    fine, coarse = (numpy.zeros((len(r0), *shape)) for _ in range(2))
    for atom, axis in numpy.ndindex(shape):
        series = {k: energies[atom, axis, k] for k in POINTS}
        fine[:, atom, axis] = five_point(series, 1, case.step)
        coarse[:, atom, axis] = five_point(series, 2, case.step)
    estimate = numpy.abs(fine - coarse) + case.noise / case.step
    translation = fine.sum(axis=1)
    return {
        "energies": r0.tolist(),
        "gradient": fine.tolist(),
        "five_point_2h": coarse.tolist(),
        "error_estimate": estimate.tolist(),
        "translation": translation.tolist(),
        "max_disagreement": float(numpy.abs(fine - coarse).max()),
        "max_error_estimate": float(estimate.max()),
        "max_translation": float(numpy.abs(translation).max()),
        **order_kept(name, r0, numpy.array(list(energies.values()))),
        "displaced": [
            [
                [energies[atom, axis, k].tolist() for k in POINTS]
                for axis in range(shape[1])
            ]
            for atom in range(shape[0])
        ],
    }


def refused(entries: dict, noise: dict, bound: float) -> list[str]:
    """Each bar a method misses."""
    found = []
    for name, entry in entries.items():
        measured = (
            ("error estimate", entry["max_error_estimate"], ERROR_BAR),
            ("sum over atoms", entry["max_translation"], TRANSLATION),
            ("noise", noise[name], bound),
        )
        print(
            f"  {name}: " + ", ".join(f"{what} {x:.1e}" for what, x, _ in measured),
            flush=True,
        )
        found += [
            f"{name}: {what} {x:.2e} over {bar:.0e}"
            for what, x, bar in measured
            if x > bar
        ]
    return found


def case_document(runs: Runs, case: Case) -> dict:
    """The case's file, every run made or reused."""
    reference = runs.point(case, "r0", case.atoms)
    rng = numpy.random.default_rng(SEED)
    shifts = rng.uniform(-RANGE, RANGE, (TRANSLATIONS, 3))
    rigid = [
        runs.point(
            case,
            f"translated{i}",
            tuple(moved(case.atoms, numpy.tile(shift, (len(case.atoms), 1)))),
        )
        for i, shift in enumerate(shifts)
    ]
    shape = (len(case.atoms), 3)
    points = {
        (atom, axis, k): runs.point(
            case, f"atom{atom}{'xyz'[axis]}{k:+d}", displaced(case, atom, axis, k)
        )
        for atom, axis in numpy.ndindex(shape)
        for k in POINTS
    }
    every = [reference, *rigid, *points.values()]
    print(f"{case.name}: {len(every)} points", flush=True)
    names = ["casscf", *case.methods]
    entries = {n: gradient_entry(case, n, reference, points) for n in names}
    noise = {
        n: float(
            numpy.ptp([p[n]["energies"] for p in (reference, *rigid)], axis=0).max()
        )
        for n in names
    }
    problems = refused(entries, noise, case.noise)
    if problems:
        raise SystemExit(f"{case.name}: nothing written:\n" + "\n".join(problems))
    methods = {
        method: {
            "config": config_text(case, method),
            "max_residual": max(p[method]["residual"] for p in every),
            "least_denominator": min(
                (p[method]["least_denominator"] for p in every), key=abs
            ),
            **entries[method],
        }
        for method in case.methods
    }
    return {
        "description": (
            "Nuclear gradients (hartree/bohr) of this tree's [caspt2] total "
            "energy by five-point differences at `step`, a state's n_atom x 3 "
            "each, with the value at twice the step and the error estimate "
            "|difference of the two| + noise.bound / step; `displaced` the "
            "energies at `points` steps of each component; `casscf` the same "
            "of the CASSCF's roots; `weights` R0's"
        ),
        "molecule": case.name,
        "atoms": [{"symbol": s, "coord": list(r)} for s, r in case.atoms],
        "charge": case.charge,
        "multiplicity": case.multiplicity,
        "basis": case.basis,
        "aux_basis": "cc-pvdz-jkfit",
        "weights": reference["casscf"]["weights"],
        "step": case.step,
        "points": list(POINTS),
        "error_bar": ERROR_BAR,
        "translation_bar": TRANSLATION,
        "noise": {"bound": case.noise, "translations": TRANSLATIONS, "measured": noise},
        "max_gradient_norm": max(p["casscf"]["gradient_norm"] for p in every),
        "least_active_overlap": min(p["casscf"]["overlap"] for p in every),
        "casscf": entries["casscf"],
        "methods": methods,
        "provenance": {
            "command": COMMAND,
            "backend": backend(runs.card),
            "card": runs.card,
            "revision": git("rev-parse", "--short=12", "HEAD"),
            "binary_sha256": runs.digest,
        },
    }


def check(case: Case, path: pathlib.Path, runs: Runs) -> float:
    """CHECKED's component of the case's first method, made again and held
    to the file at `path` within its error estimate, R0's energies within
    GUARD. The largest miss over its estimate."""
    method = next(iter(case.methods))
    entry = json.loads(path.read_text())["methods"][method]
    alone = replace(case, methods={method: case.methods[method]})
    r0 = runs.point(alone, "r0", case.atoms)[method]["energies"]
    miss = float(numpy.abs(numpy.subtract(r0, entry["energies"])).max())
    assert miss < GUARD, f"{path}: R0's energies moved by {miss}: regenerate it"
    atom, axis = CHECKED
    series = {
        k: numpy.array(
            runs.point(alone, f"{k:+d}", displaced(case, atom, axis, k))[method][
                "energies"
            ]
        )
        for k in (-2, -1, 1, 2)
    }
    fresh = five_point(series, 1, case.step)
    want = numpy.array(entry["gradient"])[:, atom, axis]
    bar = numpy.array(entry["error_estimate"])[:, atom, axis]
    ratio = float((numpy.abs(fresh - want) / bar).max())
    assert ratio < 1, f"{path}: {method} atom {atom} axis {axis}: {fresh}, not {want}"
    return ratio


def estimate(runs: Runs, chosen: list[Case]) -> None:
    """R0 of each case timed, and the set's seconds from it."""
    total = 0.0
    for case in chosen:
        before = runs.spent
        found = runs.point(case, "r0", case.atoms)
        for method in case.methods:
            print(
                f"  {method}: {found[method]['seconds']:.2f} s, least denominator "
                f"{found[method]['least_denominator']:.3f}, "
                f"energies {found[method]['energies']}"
            )
        points = 1 + TRANSLATIONS + 3 * len(case.atoms) * len(POINTS)
        seconds = runs.spent - before
        total += seconds * points
        print(f"{case.name}: {seconds:.2f} s a point, {points} points", flush=True)
    print(f"the set: about {total / 60:.1f} min of card")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--case", choices=[case.name for case in cases()])
    parser.add_argument(
        "--binary", type=pathlib.Path, default=ROOT / "target/cuda/release/fbf"
    )
    parser.add_argument("--runs", type=pathlib.Path, help="keep and reuse the runs")
    parser.add_argument("--seconds", type=float, help="start no run after this many")
    parser.add_argument("--time", action="store_true", help="time R0 alone")
    parser.add_argument("--check", action="store_true", help="hold one component")
    args = parser.parse_args()
    if args.seconds is not None and args.runs is None:
        parser.error("--seconds needs --runs, where the finished runs are kept")
    chosen = [case for case in cases() if args.case in (None, case.name)]
    with tempfile.TemporaryDirectory(prefix="caspt2_gradient_dw_") as scratch:
        runs = Runs(args.binary, args.runs or pathlib.Path(scratch), args.seconds)
        try:
            if args.time:
                estimate(runs, chosen)
                return
            for case in chosen:
                path = OUT / f"{case.name}.json"
                if args.check:
                    print(f"{path}: {check(case, path, runs):.2f} of its estimate")
                    continue
                document = case_document(runs, case)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(document, indent=1) + "\n")
                print(f"wrote {path}", flush=True)
        except HoldOver:
            print(f"the hold is over after {runs.count} runs; run it again")
            raise SystemExit(HOLD_OVER) from None
        print(f"{runs.count} runs made; every run used took {runs.spent:.0f} s")


if __name__ == "__main__":
    main()
