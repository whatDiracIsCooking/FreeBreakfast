#!/usr/bin/env python3
"""Write mrpt/gpu/tests/data/caspt2_gradient/: the CASPT2 gradient's
references (docs/caspt2_gradient.md, "The decisions"), five-point
differences of this tree's own `[caspt2]` total energy along every
Cartesian component. One file a CASSCF (`cases`), cc-pVDZ over
cc-pVDZ-JKFIT, all-electron and unshifted unless a method says otherwise:

- `h2o_skew_ccpvdz`: the skew water, CAS(4,4), one root: `ss`;
  `frozen_core` (the O 1s); `shift` and `imaginary_shift`, each 0.2.
- `h2co_skew_ccpvdz_sa3`: the skew H2CO, CAS(4,3), three roots at equal
  weights: `ss`, each root's state-specific energy, unshifted, and
  `xms_shift`, each XMS state's at `shift = 0.2`.
- `h2co_skew_ccpvdz_sa3_w532`: the same at weights (0.5, 0.3, 0.2): `ss`
  and `xms_shift`.

The geometries are the NEVPT2 gradient's, `qd_nevpt2_gradient/`'s
`single_state_h2o_skew_ccpvdz.json` and `h2co_skew_ccpvdz_sa3.json`.
**XMS is taken at the real shift alone.** Unshifted, the third rotated
state has an intruder: Si's least denominator is -3.0e-3 hartree at equal
weights, which the energy refuses, and 9.2e-3 at the unequal ones, where a
displacement would cross the pole. Every state-specific root's is over
0.1. A method whose least denominator over its points is under POLE is
refused; each file records it.

**A point** is one run of the `fbf` binary a method: the first
runs the SCF, the CASSCF and its CASPT2, the others load that SCF and
CASSCF (`[scf] load`, `[casscf] load`), so a point's methods share one
CASSCF. Every point starts from its own SCF.

**Convergence.** `[casscf] conv_tol_grad` is CONV_TOL_GRAD: the energy is
first order in the orbitals' error. The CI solver's residual bar is
relative to its largest diagonal element and is no key of the config; the
CASSCF derives it from `conv_tol_grad`, 1e-2 of it over |E|, floored at
1e-14 (`fb_mcscf::solve::ci_tolerance_for`), so the one key sets both. The
coupled solve stops at a residual of 1e-8, which has no key either; each
file records its largest.

**What is differenced.** Along s = k h, the five-point central difference
at h = STEP (k = -2, -1, 1, 2), the value, and at 2 h (k = -4, -2, 2, 4).
A component's `error_estimate` is |the first - the second|, sixteen times
the h^4 truncation it bounds, plus NOISE / h. The tool refuses to write one
over ERROR_BAR, or a gradient whose sum over atoms is over TRANSLATION.
The CASSCF's own root energies are differenced beside, as `casscf`, and
held to PySCF's analytic gradient where the NEVPT2 gradient's file carries
it (`golden`): that checks the geometry, the root order and the stencil.

**The noise** is the spread of each energy over R0 and TRANSLATIONS seeded
rigid translations of it, which move no energy but give every integral,
start and solve another rounding. It must be under NOISE.

**The states** are told apart by their order: at every point no root and
no state may move from R0 by half its gap to the next, or the tool stops.

Built from the commit the file's `revision` names, with the kernel
libraries of the same checkout, on one card under its lock:

    cmake --preset cuda && cmake --build build-cuda
    FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \\
        --target-dir target/cuda -p fb-steps --bin fbf
    bash -c '. devtools/lib.sh && with_gpu_card cuda \\
        env OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/caspt2_gradient_reference.py \\
        --binary target/cuda/release/fbf'

`--runs DIR` keeps each finished run and reuses one of the same config,
geometry and binary; with it, `--seconds N` starts no run after N seconds
and exits 75, so that a set is made in several holds of the card, by the
same command until it exits 0. `--case` writes one file; `--time` runs R0
alone and prints the set's estimate. `--check` regenerates one component
of a file (CHECKED) and holds it to the committed one, writing nothing.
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
from dataclasses import dataclass

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dw_qd_nevpt2_derivative_reference import MRPT, ROOT, backend, git, moved, xyz_text

COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/caspt2_gradient_reference.py --binary target/cuda/release/fbf"
)
OUT = MRPT / "caspt2_gradient"
CONV_TOL_GRAD = 1e-10
CONV_TOL = 1e-12
# The finer step (bohr) and the points of both, in units of it.
STEP = 2.5e-3
POINTS = (-4, -2, -1, 1, 2, 4)
# The bound on an energy's noise (hartree), the largest error estimate and
# the largest sum over atoms (hartree/bohr).
NOISE = 1e-10
ERROR_BAR = 1e-7
TRANSLATION = 1e-7
# The noise's rigid translations: their count, seed and range (bohr).
TRANSLATIONS = 3
SEED = 7236
RANGE = 0.5
# R0's CASSCF energies against the golden's (hartree), and R0's energies in
# `--check` against the file's: the energy's own bar (docs/caspt2.md, "The
# bars").
GOLDEN = 1e-7
GUARD = 1e-8
# The least denominator, shift included, a method may have (hartree).
POLE = 0.02
# The component `--check` regenerates: the atom and the axis.
CHECKED = (0, 2)
# `--seconds`' exit status when runs are left, sysexits' EX_TEMPFAIL.
HOLD_OVER = 75


@dataclass(frozen=True)
class Case:
    """One CASSCF and the `[caspt2]` methods over it: the file's name, R0
    (symbol, bohr), the `[casscf]` lines but the convergence's, and each
    method's `[caspt2]` lines. `golden` is the CASSCF's own reference,
    `casscf_energies` and `casscf_gradient` a root."""

    name: str
    atoms: tuple
    casscf: str
    methods: dict[str, str]
    basis: str = "cc-pvdz"
    aux_basis: str = "cc-pvdz-jkfit"
    charge: int = 0
    multiplicity: int = 1
    golden: dict | None = None


def carried(name: str) -> dict:
    """`qd_nevpt2_gradient/<name>.json`, whose R0 and CASSCF reference a
    case takes."""
    return json.loads((MRPT / "qd_nevpt2_gradient" / f"{name}.json").read_text())


def atoms_of(document: dict) -> tuple:
    return tuple((a["symbol"], tuple(a["coord"])) for a in document["atoms"])


def cases() -> list[Case]:
    """The set's cases."""
    water = carried("single_state_h2o_skew_ccpvdz")
    h2co = carried("h2co_skew_ccpvdz_sa3")
    sa3 = "ncas = 3\nnelecas = 4\nnroots = 3\n"
    xms = {"xms_shift": 'multistate = "xms"\nshift = 0.2\n'}
    return [
        Case(
            name="h2o_skew_ccpvdz",
            atoms=atoms_of(water),
            casscf="ncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\n",
            methods={
                "ss": "",
                "frozen_core": "frozen_core = true\n",
                "shift": "shift = 0.2\n",
                "imaginary_shift": "imaginary_shift = 0.2\n",
            },
            golden=water["reference"],
        ),
        Case(
            name="h2co_skew_ccpvdz_sa3",
            atoms=atoms_of(h2co),
            casscf=sa3,
            methods={"ss": "", **xms},
            golden=h2co["reference"],
        ),
        Case(
            name="h2co_skew_ccpvdz_sa3_w532",
            atoms=atoms_of(h2co),
            casscf=sa3 + "weights = [0.5, 0.3, 0.2]\n",
            methods={"ss": "", **xms},
        ),
    ]


def config_text(case: Case, method: str) -> str:
    """A run's config: the case's first method runs the chain, the others
    load its SCF and CASSCF."""
    first = next(iter(case.methods))
    load = "" if method == first else "load = true\n"
    head = "" if method == first else f'input = "../{first}/fbf_output"\n'
    spin = (
        f"charge = {case.charge}\nmultiplicity = {case.multiplicity}\n"
        if case.charge or case.multiplicity > 1
        else ""
    )
    return (
        f'{head}output = "fbf_output"\n\n'
        f'[molecule]\nxyz = "molecule.xyz"\n{spin}\n'
        f'[basis]\nname = "{case.basis}"\n\n'
        f'[eri]\naux_basis = "{case.aux_basis}"\nschwarz_threshold = 0.0\n\n'
        f"[scf]\n{load}commutator_tolerance = 1e-10\nenergy_tolerance = 1e-12\n\n"
        f"[casscf]\n{load}{case.casscf}conv_tol = {CONV_TOL!r}\n"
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
        self.root = root
        self.began = time.monotonic()
        self.seconds = seconds
        self.count = 0
        self.spent = 0.0
        self.card: str | None = None

    def run(self, where: pathlib.Path, config: str, xyz: str) -> dict:
        """One run's record: its energies, its CASSCF's, and its coupled
        solves' largest residual and least denominator."""
        done = where / "done.json"
        key = {"config": config, "xyz": xyz, "binary": self.digest}
        if done.is_file():
            kept = json.loads(done.read_text())
            if kept["key"] == key:
                self.spent += kept["seconds"]
                return self.record(where / "fbf_output")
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
        done.write_text(json.dumps({"key": key, "seconds": seconds}) + "\n")
        self.count += 1
        self.spent += seconds
        return self.record(where / "fbf_output")

    def record(self, out: pathlib.Path) -> dict:
        """A finished run's record, from its files."""
        casscf = json.loads((out / "casscf.json").read_text())
        caspt2 = json.loads((out / "caspt2.json").read_text())
        self.card = json.loads((out / "timing.json").read_text())["cards"][0]
        multistate, roots = caspt2.get("multistate"), caspt2["roots"]
        return {
            "energies": multistate["energies"]
            if multistate
            else [root["energy"] for root in roots],
            "casscf_energies": casscf["energies"],
            "weights": casscf["weights"],
            "gradient_norm": casscf["gradient_norm"],
            "residual": max(root["residual"] for root in roots),
            "least_denominator": min(abs(root["least_denominator"]) for root in roots),
        }

    def point(self, case: Case, label: str, atoms: tuple) -> dict:
        """Every method's record at `atoms`, and the CASSCF's as `casscf`."""
        found = {
            method: self.run(
                self.root / case.name / label / method,
                config_text(case, method),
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
        return {"casscf": {**first, "energies": first["casscf_energies"]}, **found}


def displaced(case: Case, atom: int, axis: int, k: int) -> tuple:
    """R0 with one coordinate moved by k STEP."""
    step = numpy.zeros((len(case.atoms), 3))
    step[atom, axis] = k * STEP
    return tuple(moved(case.atoms, step))


def five_point(series: dict, spacing: int) -> numpy.ndarray:
    """The five-point central difference of `series`, keyed by k, at
    `spacing` STEP."""
    one, two = spacing, 2 * spacing
    return (series[-two] - 8 * series[-one] + 8 * series[one] - series[two]) / (
        12 * spacing * STEP
    )


def state_guard(name: str, reference: numpy.ndarray, points: numpy.ndarray) -> None:
    """Refuses an energy half a gap or more from R0's: the order names a
    state only within that."""
    if len(reference) > 1:
        moves = numpy.abs(points - reference).max()
        gap = numpy.diff(reference).min()
        assert moves < gap / 2, f"{name}: a state moved {moves}, the least gap {gap}"


def gradient_entry(name: str, reference: dict, points: dict, shape: tuple) -> dict:
    """One method's gradient from `points`, keyed (atom, axis, k), held to
    its bars: `gradient`, the value at 2 h and the error estimate, each a
    state's n_atom x 3, and the energies they are differences of."""
    energies = {
        at: numpy.array(record[name]["energies"]) for at, record in points.items()
    }
    r0 = numpy.array(reference[name]["energies"])
    state_guard(name, r0, numpy.array(list(energies.values())))
    fine, coarse = (numpy.zeros((len(r0), *shape)) for _ in range(2))
    for atom, axis in numpy.ndindex(shape):
        series = {k: energies[atom, axis, k] for k in POINTS}
        fine[:, atom, axis] = five_point(series, 1)
        coarse[:, atom, axis] = five_point(series, 2)
    estimate = numpy.abs(fine - coarse) + NOISE / STEP
    translation = fine.sum(axis=1)
    entry = {
        "energies": r0.tolist(),
        "gradient": fine.tolist(),
        "five_point_2h": coarse.tolist(),
        "error_estimate": estimate.tolist(),
        "translation": translation.tolist(),
        "max_disagreement": float(numpy.abs(fine - coarse).max()),
        "max_error_estimate": float(estimate.max()),
        "max_translation": float(numpy.abs(translation).max()),
        "displaced": [
            [
                [energies[atom, axis, k].tolist() for k in POINTS]
                for axis in range(shape[1])
            ]
            for atom in range(shape[0])
        ],
    }
    print(
        f"  {name}: error estimate {entry['max_error_estimate']:.1e} (steps apart "
        f"{entry['max_disagreement']:.1e}), sum over atoms "
        f"{entry['max_translation']:.1e}",
        flush=True,
    )
    return entry


def refused(entries: dict, noise: dict) -> list[str]:
    """Each bar a method misses."""
    found = []
    for name, entry in entries.items():
        for key, bar in (
            ("max_error_estimate", ERROR_BAR),
            ("max_translation", TRANSLATION),
        ):
            if entry[key] > bar:
                found.append(f"{name}: {key} {entry[key]:.2e} over {bar:.0e}")
        if noise[name] > NOISE:
            found.append(f"{name}: noise {noise[name]:.2e} over {NOISE:.0e}")
    return found


def golden_checks(case: Case, casscf: dict) -> dict:
    """The CASSCF's energies and differenced gradient against the
    golden's."""
    if case.golden is None:
        return {}
    energies = numpy.array(case.golden["casscf_energies"])
    gradient = numpy.array(case.golden["casscf_gradient"])
    checks = {
        "casscf_energies": float(numpy.abs(energies - casscf["energies"]).max()),
        "casscf_gradient": float(numpy.abs(gradient - casscf["gradient"]).max()),
    }
    assert checks["casscf_energies"] < GOLDEN, f"{case.name}: {checks}"
    assert checks["casscf_gradient"] < ERROR_BAR, f"{case.name}: {checks}"
    return checks


def case_document(runs: Runs, case: Case, command: str) -> dict:
    """The case's file, every run made or reused."""
    reference = runs.point(case, "r0", case.atoms)
    # The set's largest solve residual and gradient norm are of all these.
    rng = numpy.random.default_rng(SEED)
    rigid = [
        runs.point(
            case,
            f"translated{i}",
            tuple(
                moved(
                    case.atoms,
                    numpy.tile(rng.uniform(-RANGE, RANGE, 3), (len(case.atoms), 1)),
                )
            ),
        )
        for i in range(TRANSLATIONS)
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
    entries = {n: gradient_entry(n, reference, points, shape) for n in names}
    noise = {
        n: float(
            numpy.ptp([p[n]["energies"] for p in (reference, *rigid)], axis=0).max()
        )
        for n in names
    }
    print("  noise: " + ", ".join(f"{n} {x:.1e}" for n, x in noise.items()), flush=True)
    least = {m: min(p[m]["least_denominator"] for p in every) for m in case.methods}
    print(
        "  least denominator: " + ", ".join(f"{m} {x:.3f}" for m, x in least.items()),
        flush=True,
    )
    problems = refused(entries, noise)
    problems += [f"{m}: a pole near, {x}" for m, x in least.items() if x < POLE]
    if problems:
        raise SystemExit(f"{case.name}: nothing written:\n" + "\n".join(problems))
    checks = golden_checks(case, entries["casscf"])
    for method in case.methods:
        entries[method] = {
            "config": config_text(case, method),
            "max_residual": max(p[method]["residual"] for p in every),
            "least_denominator": least[method],
            **entries[method],
        }
    card = runs.card
    return {
        "description": (
            "Nuclear gradients (hartree/bohr) of this tree's [caspt2] total "
            "energy by five-point differences at `step`, a state's n_atom x 3 "
            "each, with the value at twice the step and the error estimate "
            "|difference of the two| + noise.bound / step; `displaced` the "
            "energies at `points` steps of each component; `casscf` the same "
            "of the CASSCF's roots"
        ),
        "molecule": case.name,
        "atoms": [{"symbol": s, "coord": list(r)} for s, r in case.atoms],
        "charge": case.charge,
        "multiplicity": case.multiplicity,
        "basis": case.basis,
        "aux_basis": case.aux_basis,
        "weights": reference["casscf"]["weights"],
        "step": STEP,
        "points": list(POINTS),
        "error_bar": ERROR_BAR,
        "translation_bar": TRANSLATION,
        "noise": {"bound": NOISE, "translations": TRANSLATIONS, "measured": noise},
        "max_gradient_norm": max(p["casscf"]["gradient_norm"] for p in every),
        "casscf": entries.pop("casscf"),
        "methods": entries,
        "checks": checks,
        "provenance": {
            "command": command,
            "backend": backend(card),
            "card": card,
            "revision": git("rev-parse", "--short=12", "HEAD"),
            "binary_sha256": runs.digest,
        },
    }


def check(case: Case, path: pathlib.Path, runs: Runs) -> float:
    """CHECKED's component of the case's first method, made again and held
    to the file at `path` within its error estimate, R0's energies within
    GUARD. The largest miss over its estimate."""
    committed = json.loads(path.read_text())
    method = next(iter(case.methods))
    entry = committed["methods"][method]
    alone = Case(**{**vars(case), "methods": {method: case.methods[method]}})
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
    fresh = five_point(series, 1)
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
        runs.point(case, "r0", case.atoms)
        points = 1 + TRANSLATIONS + 3 * len(case.atoms) * len(POINTS)
        seconds = runs.spent - before
        total += seconds * points
        print(f"{case.name}: {seconds:.1f} s a point, {points} points")
    print(f"the set: about {total / 60:.0f} min of card")


def main(every: list[Case], out: pathlib.Path, command: str, summary: str) -> None:
    """A generator's command line over `every`, its files under `out`."""
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("--case", choices=[case.name for case in every])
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
    chosen = [case for case in every if args.case in (None, case.name)]
    with tempfile.TemporaryDirectory(prefix=f"{out.name}_") as scratch:
        runs = Runs(args.binary, args.runs or pathlib.Path(scratch), args.seconds)
        try:
            if args.time:
                estimate(runs, chosen)
                return
            for case in chosen:
                path = out / f"{case.name}.json"
                if args.check:
                    print(f"{path}: {check(case, path, runs):.2f} of its estimate")
                    continue
                document = case_document(runs, case, command)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(document, indent=1) + "\n")
                print(f"wrote {path}", flush=True)
        except HoldOver:
            print(f"the hold is over after {runs.count} runs; run it again")
            raise SystemExit(HOLD_OVER) from None
        print(f"{runs.count} runs made; every run used took {runs.spent:.0f} s")


if __name__ == "__main__":
    main(cases(), OUT, COMMAND, __doc__.split("\n")[0])
