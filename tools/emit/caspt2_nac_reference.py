#!/usr/bin/env python3
"""Write mrpt/gpu/tests/data/caspt2_nac/: the CASPT2 derivative coupling's
references, its first set (docs/caspt2_gradient.md, "The coupling"). Three
of the coupling's pieces, each on its own; no total d_PQ, which has no
reference of its own.

**`heff_coupling` and `rotation_coupling`**, one file a case (`CASES`),
differences of this tree's own `[caspt2]` multistate run along every
Cartesian component:

- `h2co_skew_ccpvdz_sa3`: XMS over the skew H2CO's SA-3 CAS(4,3) at equal
  weights, cc-pVDZ over cc-pVDZ-JKFIT, all-electron, at `shift = 0.2`, the
  geometry `qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3.json`'s. Unshifted the
  energy is refused: the third rotated state has an intruder, Si's least
  denominator -0.003 hartree. The geometry, the space, the weights, the
  shift and the convergence are `sa3_equal`'s of
  `mrpt/gpu/tests/common/caspt2_point.rs`. U, and so `rotation_coupling`,
  reads no shift; H_eff's diagonal takes each state's reported E2, its
  off-diagonals the shifted amplitudes.

With H_eff over the rotated states, R its eigenvectors by columns and U the
rotation by columns over the CASSCF's roots (`caspt2.json`'s `heff`,
`vectors` and `rotation`), the subscript 0 at R0:

    heff_coupling      h_PQ = R0_P^T (dH_eff) R0_Q          P < Q, h_QP = h_PQ
    rotation_coupling  (U^T dU)_IJ = U0_I^T (dU)_J          I < J, antisymmetric

h_PQ is no division by E_Q - E_P. I and J are rotated states, U^T dU is of
U's components over the roots alone: the roots' own overlaps are d^CAS.

**The signs.** A root and a rotated state are each fixed up to a sign,
which each run chooses anew. At a displaced point S_IJ = <I(R0)|J(R)> is
the roots' overlap in determinants over the mixed AO overlap (core
included): root J takes the sign of S_JJ and rotated state J that of
(U0^T S U)_JJ, and U, H_eff and nothing else are carried into them. The
tool stops at a point where any of those diagonals is under `MATCH`: there
the sign, or which state it is, is not read off the overlap. R0's own
signs are the binary's, each column's largest component positive, so a
reader compares h_PQ up to s_P s_Q and (U^T dU)_IJ up to s_I s_J.

**What is differenced.** Along s = k h, the five-point central difference
at h = STEP (k = -2, -1, 1, 2), the value, and at 2 h (k = -4, -2, 2, 4),
of the aligned H_eff and U. A component's `error_estimate` is |the first -
the second|, sixteen times the h^4 truncation it bounds, plus NOISE / h.
The tool writes nothing where one is over ERROR_BAR; where h_PQ - h_QP,
(U^T dU)_IJ + (U^T dU)_JI or the Hellmann-Feynman miss R0_K^T (dH_eff) R0_K
- dE_K is; or where a sum over the atoms, zero by translation, is over
TRANSLATION.

**Convergence.** `[casscf] conv_tol_grad` is CONV_TOL_GRAD: U is first
order in the orbitals' and roots' error, and so is H_eff. The CI solver's
residual bar is relative to its largest diagonal element and is no key of
the config; the CASSCF derives it from `conv_tol_grad`, 1e-2 of it over
|E|, floored at 1e-14 (`fb_mcscf::solve::ci_tolerance_for`), so the one key
sets both. The coupled solve stops at a residual of 1e-8, which has no key
either; each file records its largest.

**The noise** is the spread of each element of the aligned H_eff and U
over R0 and TRANSLATIONS seeded rigid translations of it, which move
neither but give every integral, start and solve another rounding. It must
be under NOISE.

**`pt2_transition_density`** (`--pt2-density`), D[M, N, x, y] =
<Psi1_M|E_xy|N>, bra M, ket N, both XMS rotated states, E_xy spin summed,
every ordered pair with M = N, x and y over all n_mo orbitals: from
`caspt2_reference.py`'s determinant-space first-order functions, no RDM
(`caspt2_transition_density.py`). Its case, `DENSITY_CASE`, is the oracle's
size: the skew water's SA-3 CAS(4,4) in 6-31G over cc-pVDZ-JKFIT at equal
weights, unshifted. Under `pt2_transition_density/`, `'<f8'`, Fortran
order:

- `<case>/h1.npy` (n_mo, n_mo), `b.npy` (n_aux, n_mo, n_mo), `ci.npy`
  (n_roots, n_alpha, n_beta): the inputs, `caspt2/`'s layout, in the
  SA-CASSCF's orbitals with the core and virtuals canonical over the
  average's Fock.
- `<case>/pt2_density.npy` (n, n, n_mo, n_mo): D in the same orbitals.
- `pt2_transition_density.json`: the space, U, each state's E2, the gates.

It is written from the inputs as they were saved, and its gates are: every
pass of the oracle its own; D zero outside (t, i), (a, t) and (a, i) to
OUTSIDE, and each of those from its one class, Si, Sr and Sir; and D
covariant under a seeded rotation of the active orbitals, the CI carried
along, to `caspt2_reference.INVARIANCE`. M's and N's signs are U's
columns'.

Built from the commit the file's `revision` names, with the kernel
libraries of the same checkout, on one card under its lock:

    cmake --preset cuda && cmake --build build-cuda
    FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \\
        --target-dir target/cuda -p fb-steps --bin fbf
    bash -c '. devtools/lib.sh && with_gpu_card cuda \\
        env OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/caspt2_nac_reference.py \\
        --binary target/cuda/release/fbf'
    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/caspt2_nac_reference.py --pt2-density

`--pt2-density` needs no card and writes the density alone; the other
writes the differences alone. `--runs DIR` keeps each finished run and
reuses one of the same config, geometry and binary; with it, `--seconds N`
starts no run after N seconds and exits 75, so that a set is made in
several holds of the card, by the same command until it exits 0. `--time`
runs R0 alone and prints the set's estimate. `--check` makes one component
of one pair (CHECKED) again and holds it to the committed one, writing
nothing. `--pt2-density --committed --out DIR` makes the density again
from the committed inputs, bitwise on one machine; without `--committed` the
state average runs anew and its orbitals take other signs, so the inputs and
the density are replaced together. Re-run it to regenerate; the files are
never hand-edited.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dw_qd_nevpt2_derivative_reference import (
    MRPT,
    ROOT,
    backend,
    git,
    moved,
    overlaps,
    xyz_text,
)

COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/caspt2_nac_reference.py"
)
OUT = MRPT / "caspt2_nac"
CONV_TOL_GRAD = 1e-11
CONV_TOL = 1e-13
# The finer step (bohr) and the points of both, in units of it.
STEP = 2.5e-3
POINTS = (-4, -2, -1, 1, 2, 4)
# The bound on the noise of an element of H_eff (hartree) and of U, the
# largest error estimate and the largest sum over atoms (hartree/bohr,
# 1/bohr).
NOISE = 1e-10
ERROR_BAR = 1e-7
TRANSLATION = 1e-7
# The noise's rigid translations: their count, seed and range (bohr).
TRANSLATIONS = 3
SEED = 7238
RANGE = 0.5
# The least |overlap| of a matched root or rotated state with its own at R0.
MATCH = 0.99
# The orbitals and roots at R0 against themselves: the overlaps are the
# identity.
SELF = 1e-8
# R0's energies in `--check` against the file's: the energy's own bar
# (docs/caspt2.md, "The bars").
GUARD = 1e-8
# What `--check` makes again: the atom, the axis and the pair.
CHECKED = (0, 2)
CHECKED_PAIR = (0, 2)
# `--seconds`' exit status when runs are left, sysexits' EX_TEMPFAIL.
HOLD_OVER = 75

# The transition density's directory, case and gates.
DENSITY = "pt2_transition_density"
DENSITY_CASE = "h2o_skew_631g_cas44_sa3"
OUTSIDE = 1e-12


def carried_atoms(name: str) -> list:
    """The geometry of `qd_nevpt2_gradient/<name>.json`, (symbol, bohr)."""
    path = MRPT / "qd_nevpt2_gradient" / f"{name}.json"
    atoms = json.loads(path.read_text())["atoms"]
    return [(a["symbol"], tuple(a["coord"])) for a in atoms]


# Each case: its file's name, R0, the molecule, the basis (its config name
# and this tree's file), the active space, and its `[casscf]` lines beyond
# the space's and the convergence's and its `[caspt2]` lines. The keys
# `dw_qd_nevpt2_derivative_reference.overlaps` reads are that tool's.
CASES = [
    {
        "name": "h2co_skew_ccpvdz_sa3",
        "atoms": carried_atoms("h2co_skew_ccpvdz_sa3"),
        "charge": 0,
        "multiplicity": 1,
        "basis": ("cc-pvdz", "cc-pVDZ.json"),
        "aux_basis": "cc-pvdz-jkfit",
        "ncas": 3,
        "nelecas": 4,
        "nroots": 3,
        "casscf": "",
        "caspt2": 'multistate = "xms"\nshift = 0.2\n',
    }
]


def config_text(case: dict) -> str:
    """A point's config: the whole chain from its own SCF, unscreened, so
    that no shell pair enters or leaves between points."""
    spin = (
        f"charge = {case['charge']}\nmultiplicity = {case['multiplicity']}\n"
        if case["charge"] or case["multiplicity"] > 1
        else ""
    )
    return (
        'output = "fbf_output"\n\n'
        f'[molecule]\nxyz = "molecule.xyz"\n{spin}\n'
        f'[basis]\nname = "{case["basis"][0]}"\n\n'
        f'[eri]\naux_basis = "{case["aux_basis"]}"\nschwarz_threshold = 0.0\n\n'
        "[scf]\nmax_iterations = 200\nenergy_tolerance = 1e-13\n"
        "commutator_tolerance = 1e-11\n\n"
        f"[casscf]\nncas = {case['ncas']}\nnelecas = {case['nelecas']}\n"
        f"nroots = {case['nroots']}\n{case['casscf']}conv_tol = {CONV_TOL!r}\n"
        f"conv_tol_grad = {CONV_TOL_GRAD!r}\nmax_cycle = 200\n\n"
        f"[caspt2]\n{case['caspt2']}"
    )


class HoldOver(Exception):
    """`--seconds` have passed with runs left."""


class Runs:
    """The binary's runs, each kept under `root` as `done.json` beside its
    output once it exits 0, and reused where the config, the geometry and
    the binary are the kept one's. No run starts once `seconds` have
    passed."""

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

    def point(self, case: dict, label: str, atoms: list) -> dict:
        """The point's CASSCF orbitals and roots, U, H_eff, its eigenvalues
        and vectors, each vector a column."""
        where = self.root / case["name"] / label
        kept = self.run(where, config_text(case), xyz_text(atoms))
        self.spent += kept["seconds"]
        self.card = kept["card"]
        out = where / "fbf_output"
        casscf = json.loads((out / "casscf.json").read_text())
        caspt2 = json.loads((out / "caspt2.json").read_text())
        multistate = caspt2["multistate"]
        assert casscf["gradient_norm"] < CONV_TOL_GRAD, where
        point = {
            "atoms": atoms,
            "ncore": casscf["n_core"],
            "mo": numpy.load(out / "casscf_orbitals.npy"),
            "ci": numpy.load(out / "casscf_ci.npy"),
            "casscf_energies": casscf["energies"],
            "weights": casscf["weights"],
            "gradient_norm": casscf["gradient_norm"],
            "residual": max(root["residual"] for root in caspt2["roots"]),
            "rotation": numpy.array(multistate["rotation"]),
            "heff": numpy.array(multistate["heff"]),
            "energies": numpy.array(multistate["energies"]),
            "vectors": numpy.array(multistate["vectors"]),
        }
        # The columns' convention, held at every point.
        h, r = point["heff"], point["vectors"]
        assert numpy.abs(h @ r - r * point["energies"]).max() < SELF, where
        return point

    def run(self, where: pathlib.Path, config: str, xyz: str) -> dict:
        """One finished run's record, made or reused."""
        done = where / "done.json"
        key = {"config": config, "xyz": xyz, "binary": self.digest}
        if done.is_file():
            kept = json.loads(done.read_text())
            if kept["key"] == key:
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
        if ran.returncode != 0:
            raise SystemExit(
                f"{where}: exit {ran.returncode}\n{ran.stdout}{ran.stderr}"
            )
        timing = json.loads((where / "fbf_output" / "timing.json").read_text())
        record = {
            "key": key,
            "card": timing["cards"][0],
            "seconds": time.monotonic() - start,
        }
        done.write_text(json.dumps(record) + "\n")
        self.count += 1
        return record


def aligned(case: dict, reference: dict, point: dict, label: str) -> dict:
    """The point's U and H_eff in R0's signs (the module docstring's "The
    signs"), its energies and the least overlap; a point whose overlaps do
    not name each root and each rotated state is refused."""
    s = overlaps(case, reference, point, reference["ncore"])
    roots = numpy.diag(s)
    u = point["rotation"]
    states = numpy.diag(reference["rotation"].T @ s @ u)
    for what, found in (("root", roots), ("rotated state", states)):
        if numpy.abs(found).min() < MATCH:
            raise SystemExit(
                f"{case['name']} {label}: ambiguous signs: each {what}'s overlap "
                f"with its own at R0 is {found.tolist()}, the least allowed {MATCH}"
            )
    d, e = numpy.sign(roots), numpy.sign(states)
    return {
        "rotation": d[:, None] * u * e,
        "heff": e[:, None] * point["heff"] * e,
        "energies": point["energies"],
        "match": float(min(numpy.abs(roots).min(), numpy.abs(states).min())),
    }


def displaced(case: dict, atom: int, axis: int, k: int) -> list:
    """R0 with one coordinate moved by k STEP."""
    step = numpy.zeros((len(case["atoms"]), 3))
    step[atom, axis] = k * STEP
    return moved(case["atoms"], step)


def five_point(series: dict, spacing: int) -> numpy.ndarray:
    """The five-point central difference of `series`, keyed by k, at
    `spacing` STEP."""
    one, two = spacing, 2 * spacing
    return (series[-two] - 8 * series[-one] + 8 * series[one] - series[two]) / (
        12 * spacing * STEP
    )


def projected(reference: dict, points: dict, spacing: int) -> dict:
    """R0^T (dH_eff) R0, U0^T dU and dE at `spacing`, from the aligned
    `points` keyed by k."""
    r0, u0 = reference["vectors"], reference["rotation"]
    d = {
        key: five_point({k: p[key] for k, p in points.items()}, spacing)
        for key in ("heff", "rotation", "energies")
    }
    return {
        "heff_coupling": r0.T @ d["heff"] @ r0,
        "rotation_coupling": u0.T @ d["rotation"],
        "energies": d["energies"],
    }


def pairs(n: int) -> list:
    return list(itertools.combinations(range(n), 2))


def noise_of(case: dict, reference: dict, runs: Runs) -> dict:
    """The largest spread of an element of the aligned H_eff and U over R0
    and its seeded rigid translations."""
    rng = numpy.random.default_rng(SEED)
    found = [reference]
    for i in range(TRANSLATIONS):
        shift = numpy.tile(rng.uniform(-RANGE, RANGE, 3), (len(case["atoms"]), 1))
        # Its overlaps with R0 are taken with it moved back: a rigid
        # translation is the same state.
        point = runs.point(case, f"translated{i}", moved(case["atoms"], shift))
        found.append(
            aligned(case, reference, {**point, "atoms": case["atoms"]}, f"shift {i}")
        )
    return {
        key: float(numpy.ptp([p[key] for p in found], axis=0).max())
        for key in ("heff", "rotation")
    }


def reference_point(runs: Runs, case: dict) -> dict:
    """R0's point, its orbitals and roots orthonormal over themselves."""
    reference = runs.point(case, "r0", case["atoms"])
    n = case["nroots"]
    self_overlap = overlaps(case, reference, reference, reference["ncore"])
    miss = float(numpy.abs(self_overlap - numpy.eye(n)).max())
    assert miss < SELF, f"{case['name']}: <I(R0)|J(R0)> off the identity by {miss}"
    return reference


def case_document(runs: Runs, case: dict, command: str) -> dict:
    """The case's file, every run made or reused, every bar held."""
    name, n, n_atoms = case["name"], case["nroots"], len(case["atoms"])
    reference = reference_point(runs, case)
    # Every run first, so that a hold's time is the card's alone.
    raw = {
        (atom, axis, k): runs.point(
            case, f"atom{atom}{'xyz'[axis]}{k:+d}", displaced(case, atom, axis, k)
        )
        for atom, axis in numpy.ndindex(n_atoms, 3)
        for k in POINTS
    }
    noise = noise_of(case, reference, runs)
    points = {at: aligned(case, reference, p, str(at)) for at, p in raw.items()}
    fine, coarse = {}, {}
    for spacing, into in ((1, fine), (2, coarse)):
        for atom, axis in numpy.ndindex(n_atoms, 3):
            series = {k: points[atom, axis, k] for k in POINTS}
            for key, value in projected(reference, series, spacing).items():
                shape = (n_atoms, 3, *value.shape)
                into.setdefault(key, numpy.zeros(shape))[atom, axis] = value
    h, x = fine["heff_coupling"], fine["rotation_coupling"]
    estimate = {
        key: numpy.abs(fine[key] - coarse[key]) + NOISE / STEP
        for key in ("heff_coupling", "rotation_coupling")
    }
    off = ~numpy.eye(n, dtype=bool)
    bars = {
        "heff_noise": (noise["heff"], NOISE),
        "rotation_noise": (noise["rotation"], NOISE),
        "heff_error_estimate": (estimate["heff_coupling"][:, :, off].max(), ERROR_BAR),
        "rotation_error_estimate": (
            estimate["rotation_coupling"][:, :, off].max(),
            ERROR_BAR,
        ),
        "heff_asymmetry": (numpy.abs(h - h.swapaxes(2, 3)).max(), ERROR_BAR),
        "rotation_symmetry": (numpy.abs(x + x.swapaxes(2, 3)).max(), ERROR_BAR),
        "hellmann_feynman": (
            numpy.abs(numpy.einsum("axkk->axk", h) - fine["energies"]).max(),
            ERROR_BAR,
        ),
        "heff_translation": (numpy.abs(h.sum(axis=0)).max(), TRANSLATION),
        "rotation_translation": (numpy.abs(x.sum(axis=0)).max(), TRANSLATION),
    }
    checks = {key: float(value) for key, (value, _) in bars.items()}
    print(f"{name}: {checks}", flush=True)
    missed = [f"{k}: {v:.2e} over {bar:.0e}" for k, (v, bar) in bars.items() if v > bar]
    if missed:
        raise SystemExit(f"{name}: nothing written:\n" + "\n".join(missed))
    entries = {
        key: [
            {
                "bra": p,
                "ket": q,
                "value": fine[key][:, :, p, q].tolist(),
                "five_point_2h": coarse[key][:, :, p, q].tolist(),
                "error_estimate": estimate[key][:, :, p, q].tolist(),
            }
            for p, q in pairs(n)
        ]
        for key in estimate
    }
    every = [reference, *raw.values()]
    return {
        "description": (
            "The derivative coupling's pieces of this tree's multistate "
            "[caspt2] by five-point differences at `step`, a pair's n_atom x 3 "
            "each: heff_coupling h_PQ = R_P^T (dH_eff) R_Q (hartree/bohr), R "
            "H_eff's eigenvectors at R0, and rotation_coupling (U^T dU)_IJ "
            "(1/bohr); with the value at twice the step and the error estimate "
            "|difference of the two| + noise_bound / step; `displaced` H_eff "
            "and U at `points` steps of each component in R0's signs; every "
            "matrix by rows, every vector a column; "
            "tools/emit/caspt2_nac_reference.py's docstring has the signs"
        ),
        "molecule": name,
        "atoms": [{"symbol": s, "coord": list(r)} for s, r in case["atoms"]],
        "charge": case["charge"],
        "multiplicity": case["multiplicity"],
        "basis": case["basis"][0],
        "aux_basis": case["aux_basis"],
        "config": config_text(case),
        "ncore": reference["ncore"],
        "weights": reference["weights"],
        "casscf_energies": reference["casscf_energies"],
        "rotation": reference["rotation"].tolist(),
        "heff": reference["heff"].tolist(),
        "energies": reference["energies"].tolist(),
        "vectors": reference["vectors"].tolist(),
        "step": STEP,
        "points": list(POINTS),
        "error_bar": ERROR_BAR,
        "translation_bar": TRANSLATION,
        "noise_bound": NOISE,
        **entries,
        "displaced": [
            [
                {
                    key: [points[atom, axis, k][key].tolist() for k in POINTS]
                    for key in ("heff", "rotation")
                }
                for axis in range(3)
            ]
            for atom in range(n_atoms)
        ],
        "least_match": min(p["match"] for p in points.values()),
        "max_gradient_norm": max(p["gradient_norm"] for p in every),
        "max_residual": max(p["residual"] for p in every),
        "checks": checks,
        "provenance": {
            "command": command,
            "backend": backend(runs.card),
            "card": runs.card,
            "revision": git("rev-parse", "--short=12", "HEAD"),
            "binary_sha256": runs.digest,
        },
    }


def check(case: dict, path: pathlib.Path, runs: Runs) -> float:
    """CHECKED's component of CHECKED_PAIR's h_PQ and U^T dU made again and
    held to the file at `path` within each error estimate, up to the pair's
    signs, R0's energies within GUARD. The larger miss over its estimate."""
    committed = json.loads(path.read_text())
    reference = reference_point(runs, case)
    miss = float(numpy.abs(reference["energies"] - committed["energies"]).max())
    assert miss < GUARD, f"{path}: R0's energies moved by {miss}: regenerate it"
    atom, axis = CHECKED
    points = {}
    for k in (-2, -1, 1, 2):
        point = runs.point(case, f"{k:+d}", displaced(case, atom, axis, k))
        points[k] = aligned(case, reference, point, f"{k:+d}")
    fresh = projected(reference, points, 1)
    worst = 0.0
    p, q = CHECKED_PAIR
    for key in ("heff_coupling", "rotation_coupling"):
        (entry,) = [r for r in committed[key] if (r["bra"], r["ket"]) == (p, q)]
        want, bar = (entry[x][atom][axis] for x in ("value", "error_estimate"))
        # The pair's two signs are this run's own.
        got = float(numpy.copysign(fresh[key][p, q], want))
        assert abs(got - want) < bar, f"{path}: {key} {(p, q)}: {got}, not {want}"
        worst = max(worst, abs(got - want) / bar)
    return worst


def estimate_time(runs: Runs, chosen: list) -> None:
    """R0 of each case timed, and the set's seconds from it."""
    total = 0.0
    for case in chosen:
        before = runs.spent
        runs.point(case, "r0", case["atoms"])
        count = 1 + TRANSLATIONS + 3 * len(case["atoms"]) * len(POINTS)
        seconds = runs.spent - before
        total += seconds * count
        print(f"{case['name']}: {seconds:.1f} s a point, {count} points")
    print(f"the set: about {total / 60:.0f} min of card")


# ------------------------------------------------ the PT2 transition density


def density_inputs() -> tuple[dict, dict]:
    """DENSITY_CASE's h1, b and ci and its record, from a fresh state
    average."""
    import caspt2_reference as oracle

    case = {
        "molecule": "water_skew",
        "basis": "6-31g.json",
        "aux": oracle.AUX[0],
        "cas": (4, 4),
        "weights": [1 / 3, 1 / 3, 1 / 3],
        "nfrozen": 0,
    }
    # Past the cache, which cannot key a dict.
    ref, cis, _, w, record, checks = oracle.sa_reference.__wrapped__(DENSITY_CASE, case)
    average = sum(
        x * oracle.density(c, ref["ncore"], ref["nact"], len(ref["h"]), ref["nelecas"])
        for x, c in zip(w, cis, strict=True)
    )
    base = oracle.canonical(ref, average)
    arrays = {"h1": base["h"], "b": base["b"], "ci": numpy.array(cis)}
    return arrays, record | {"nfrozen": 0, "casscf_checks": checks}


def density_of(ref: dict, cis: list, w: list) -> tuple:
    """XMS over `cis` and its transition density by class."""
    import caspt2_reference as oracle
    from caspt2_transition_density import pt2_transition_density

    result = oracle.multistate(ref, cis, w, {"xms": oracle.FORMS["xms"]})
    return result, pt2_transition_density(ref, result)


def density_gates(ref: dict, cis: list, w: list) -> tuple:
    """The XMS result of the inputs, its density and the gates' misses."""
    import caspt2_reference as oracle
    from pyscf.fci import addons

    result, by_class = density_of(ref, cis, w)
    checks = {}
    for m, (ref_m, state) in enumerate(result["passes"]):
        for key, miss in oracle.state_checks(f"state {m}", ref_m, state).items():
            if key != "zero_shift_bitwise":
                checks[key] = max(checks.get(key, 0.0), float(miss))
    nc, nact, nmo = ref["ncore"], ref["nact"], len(ref["h"])
    core, act = slice(0, nc), slice(nc, nc + nact)
    virt = slice(nc + nact, nmo)
    blocks = {"Si": (act, core), "Sr": (virt, act), "Sir": (virt, core)}
    outside = 0.0
    for k, name in enumerate(oracle.CLASSES):
        rest = by_class[k].copy()
        if name in blocks:
            rest[:, :, *blocks[name]] = 0.0
        outside = max(outside, float(numpy.abs(rest).max()))
    checks["outside"] = outside
    assert outside < OUTSIDE, f"the density outside its classes' blocks: {outside}"
    density = by_class.sum(axis=0)

    rng = numpy.random.default_rng(oracle.ROTATION_SEED)
    q, _ = numpy.linalg.qr(rng.standard_normal((nact, nact)))
    turn = numpy.eye(nmo)
    turn[act, act] = q
    turned = ref | {
        "h": turn.T @ ref["h"] @ turn,
        "b": turn.T @ ref["b"] @ turn,
    }
    nelec = oracle.nelec_of(ref)
    turned_cis = [addons.transform_ci(c, nelec, q) for c in cis]
    again, other = density_of(turned | {"ci": turned_cis[0]}, turned_cis, w)
    # U's columns are signed by their largest component over the same roots,
    # so the two runs' rotated states have one sign.
    back = turn @ other.sum(axis=0) @ turn.T
    checks["rotation"] = float(numpy.abs(again["rotation"] - result["rotation"]).max())
    checks["active_rotation"] = float(numpy.abs(back - density).max())
    for key in ("rotation", "active_rotation"):
        assert checks[key] < oracle.INVARIANCE, f"{key}: {checks}"
    return result, density, checks


def pt2_density(out: pathlib.Path, *, committed: bool) -> None:
    """DENSITY_CASE's directory and manifest under `out`, or with
    `committed` the density alone, made again from the committed inputs."""
    import caspt2_reference as oracle

    manifest = f"{DENSITY}.json"
    source = OUT / DENSITY if committed else out
    if committed:
        record = json.loads((source / manifest).read_text())["cases"][DENSITY_CASE]
    else:
        arrays, record = density_inputs()
        oracle.write_case(out, DENSITY_CASE, arrays)
    arrays = {
        k: numpy.load(source / DENSITY_CASE / f"{k}.npy") for k in ("h1", "b", "ci")
    }
    cis, nelec = list(arrays["ci"]), tuple(record["nelecas"])
    ref = {
        "h": arrays["h1"],
        "b": arrays["b"],
        "mo": numpy.eye(len(arrays["h1"])),
        "ci": cis[0],
        "ncore": record["ncore"],
        "nact": record["nact"],
        "nfrozen": record["nfrozen"],
        "nelectron": 2 * record["ncore"] + sum(nelec),
        "nelecas": nelec,
        "e_nuc": record["e_nuc"],
    }
    result, density, checks = density_gates(ref, cis, record["weights"])
    oracle.write_case(out, DENSITY_CASE, {"pt2_density": density})
    largest = numpy.abs(density).max(axis=(2, 3))
    print(f"{DENSITY_CASE}: largest elements {largest.tolist()}, checks {checks}")
    xms = result["forms"]["xms"]["shifts"]["none"]
    record |= {
        "rotation": result["rotation"].tolist(),
        "model_fock_eigenvalues": result["phi"].tolist(),
        "e2": [state["corrected"] for state in xms["states"]],
        "heff": xms["heff"],
        "largest": largest.tolist(),
        "checks": checks,
    }
    document = {
        "description": "The PT2 transition density <Psi1_M|E_xy|N> of XMS's "
        "rotated states by the determinant-space oracle "
        "(tools/emit/caspt2_reference.py): per case the directory of h1, b, "
        "ci (its inputs) and pt2_density, [M, N, x, y], bra M, ket N, and here "
        "its space, U by rows, each state's E2, H_eff (hartree) and the gates' "
        "misses; tools/emit/caspt2_nac_reference.py's docstring has the layouts",
        "provenance": oracle.provenance() | {"command": f"{COMMAND} --pt2-density"},
        "geometry_bohr": oracle.geometry(["water_skew"]),
        "tolerances": {k: oracle.tolerances()[k] for k in oracle.STATE_BARS}
        | {
            "outside": OUTSIDE,
            "rotation": oracle.INVARIANCE,
            "active_rotation": oracle.INVARIANCE,
        },
        "cases": {DENSITY_CASE: record},
    }
    oracle.write_manifest(out / manifest, document)


def differences(
    args: argparse.Namespace, cases: list, out: pathlib.Path, command: str
) -> None:
    """Every chosen case's file, or `--time`'s or `--check`'s answer."""
    chosen = [case for case in cases if args.case in (None, case["name"])]
    with tempfile.TemporaryDirectory(prefix=f"{out.name}_") as scratch:
        runs = Runs(args.binary, args.runs or pathlib.Path(scratch), args.seconds)
        try:
            if args.time:
                estimate_time(runs, chosen)
                return
            for case in chosen:
                path = out / f"{case['name']}.json"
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


def parser(cases: list, summary: str) -> argparse.ArgumentParser:
    """The differences' command line over `cases`."""
    found = argparse.ArgumentParser(description=summary)
    found.add_argument("--case", choices=[case["name"] for case in cases])
    found.add_argument(
        "--binary", type=pathlib.Path, default=ROOT / "target/cuda/release/fbf"
    )
    found.add_argument("--runs", type=pathlib.Path, help="keep and reuse the runs")
    found.add_argument("--seconds", type=float, help="start no run after this many")
    found.add_argument("--time", action="store_true", help="time R0 alone")
    found.add_argument("--check", action="store_true", help="hold one component")
    found.add_argument("--out", type=pathlib.Path, help="directory")
    return found


def main() -> None:
    command_line = parser(CASES, __doc__.split("\n")[0])
    command_line.add_argument(
        "--pt2-density", action="store_true", help="the transition density alone"
    )
    command_line.add_argument(
        "--committed", action="store_true", help="the density from its committed inputs"
    )
    args = command_line.parse_args()
    if args.seconds is not None and args.runs is None:
        command_line.error("--seconds needs --runs, where the finished runs are kept")
    if args.committed and not (args.pt2_density and args.out):
        command_line.error("--committed goes with --pt2-density and --out")
    if args.pt2_density:
        pt2_density(args.out or OUT / DENSITY, committed=args.committed)
        return
    differences(args, CASES, args.out or OUT, COMMAND)


if __name__ == "__main__":
    main()
