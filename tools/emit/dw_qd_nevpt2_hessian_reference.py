#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/nevpt2_hessian_dw/h2co_skew_ccpvdz_sa3_dw.json:
the dynamically weighted QD-NEVPT2 Hessian's references (#3343;
docs/nevpt2_hessian.md, "The bars"), directional second derivatives H . v
of this tree's own analytic dynamically weighted QD-NEVPT2 gradient
(#3333), differenced.

**The system** is #3310's: `qd_nevpt2.json`'s `h2co_skew_ccpvdz_sa3_dw`
(its `atoms_bohr`), the skew H2CO, CAS(4,3), three singlets, cc-pVDZ over
cc-pVDZ-JKFIT, `[casscf] dynamic_weights_beta = 3` under `[nevpt2]
quasi_degenerate = true`, the state `[gradient] root` = K (H_eff's
eigenvalues ascending), SC and PC.

**The runs.** The `free-breakfast` binary, unscreened (`[eri]
schwarz_threshold = 0`), the CASSCF to ||g|| < CONV_TOL_GRAD and every
Z-vector to RESPONSE_TOLERANCE (`[casscf] response_tolerance`, the C++
ladders' 3e-12). At each point the first quantity's run is the whole
chain, its CASSCF started from R0's files (`[casscf] start = "input"`:
R0's orbitals carried into the point's overlap by Loewdin, and R0's CI);
every other quantity's run loads that run's SCF and CASSCF (`[scf]` and
`[casscf] load`), so every quantity at a point reads one CASSCF. R0 itself
starts from its SCF.

**The guard.** At every point, against R0: the CASSCF roots by their CI
overlaps <I(R0)|J(R)> over the mixed AO overlap (`casscf_nac_reference`'s
`ci_overlap`), each |S_II| over MATCH (a root swapped is refused), and the
active space's overlap, the least singular value of C_act(R0)^T S(R0, R)
C_act(R), over MATCH; under QD, state K is H_eff's K-th eigenvalue, so
each state's eigenvalue must stay within a quarter of R0's least H_eff gap
of R0's, its mix within MIX of R0's, and PC's dropped counts of each
root's classes R0's (a rank change of its cut). A refused point fails the
run and nothing is written. The worst values are recorded.

**The differences.** For s = h, h/2 and h/4 (h the scheme's) the
fourth-order central stencil (g(-2s) - 8 g(-s) + 8 g(s) - g(2s)) / 12 s
over the gradients at R0 + o s v (eight points, `displacements`), one
H . v per rung; the recorded H . v is the finest rung's. Per element the
ladder D(h), D(h/2), D(h/4) is judged as the C++ tree's
`tools/nevpt2_hessian/stencil.py` judged it (`judge`): above the noise
floor the ratio (D(h) - D(h/2)) / (D(h/2) - D(h/4)) must lie in
RATIO_WINDOW about 16 and the element's error estimate is |D(h/2) -
D(h/4)|; at or below it the ratio is not judged, the estimate is the
floor, and |D(h) - D(h/2)| must stay under RATIO_WINDOW[1] times it. An
element that fails is recorded in `failures` and printed, never trimmed;
every estimate must be under ERROR_BAR.

**The noise floor** per quantity is measured, as the C++ ladders measured
it: R0 re-converged from the +-h points' files along the first
NOISE_DIRECTIONS directions, sigma_g the RMS of every gradient component's
change against R0's own; the floor is FLOOR_FACTOR times sigma_g
(gain(h/2) + gain(h/4)), gain(s) the stencil's noise gain sqrt(sum w^2) / s.

**What is differenced** (`VARIANTS`):

- `dw`: every state K = 0, 1, 2 under SC and PC along NDIRECTIONS
  orthonormal random directions (a QR of a Gaussian matrix seeded by
  SEED, on the host), at beta = 3;
- `full`: the whole Cartesian Hessian of PC's state 0 at beta = 3, column
  j along e_j, symmetrized after its asymmetry is checked against the
  larger of the two elements' bars (`stencil.symmetry_misses`'s rule);
  its noise floor is `dw`'s for the same quantity at the same R0;
- `zero`: SC's state 0 along the first direction at beta = BETA_ZERO, the
  dynamic path at weights 1/3 to (beta dE)^2 ~ 1e-20 with W' of order
  beta, so its H . v is the fixed equal-weight Hessian's, checked against
  #3342's golden `nevpt2_hessian/h2co_skew_ccpvdz_sa3.json` (SC state 0,
  the same geometry and space at equal weights, its step SC's 3.125e-4):
  the golden's H v within the sum of the two recorded bars, mine and
  sum_j bar_ij |v_j| (`checks.golden`); the binary refuses beta = 0.

**The steps** (`STEPS`) are a scheme's: SC's h = 3.125e-4 is the
golden's SC step; PC's is 1e-2, since PC's state 1 carries restart noise
near 1e-11 (root 1's thin kept Sijr mode, #4028), whose floor is under
ERROR_BAR only at a step over 2.6e-3, and the golden's PC ladder at 2.5e-3
moved 2e-9 between rungs, so the truncation at 1e-2 stays small. At each
point a scheme's states read one CASSCF.

Inputs are backend-independent: the geometry is the golden's, the
directions seeded on the host, and the gradient of a state is invariant
under the roots' and the eigenvectors' signs; no eigensolver's or RNG's
output of the card is an input.

Run on one CUDA card holding its lock, the binary built release:

    cmake --preset cuda && cmake --build --preset cuda
    FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \\
        --target-dir target/cuda -p fb-steps --bin free-breakfast
    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/dw_qd_nevpt2_hessian_reference.py \\
        --binary target/cuda/release/free-breakfast

**The uniform space** (`--uniform`, #4882; docs/nevpt2.md, "The uniform
perturber space") writes nevpt2_hessian_uniform/h2co_skew_ccpvdz_sa3.json
instead: the same skew H2CO SA-3 under `[nevpt2] perturbers = "uniform"`,
PC alone (the uniform space is PC's), H . v of every QD state K = 0, 1, 2
along the NDIRECTIONS seeded directions (`UNIFORM_VARIANTS`): `equal` at
equal weights, `beta3` at `dynamic_weights_beta = 3`, each its own R0 and
its own noise floor, at PC's step. At equal weights one run at a point
gives all three states' gradients (`[gradient] roots = [0, 1, 2]`); the
binary takes `roots` at fixed weights alone, so at beta = 3 a point runs a
state a run, the first the chain and the others loading its SCF and
CASSCF, as above. Either way a point's states read one CASSCF. The guard
is the one above, H_eff's eigenvalues and each state's mix from the run's
records, PC's dropped counts the union solve's. At R0 the QD energies are
`qd_nevpt2_uniform/qd_nevpt2_uniform.json`'s eigenvalues of the case
within GOLDEN_ENERGIES, its weights `qd_nevpt2.json`'s, and each state's
analytic gradient contracted with `qd_nevpt2_uniform_gradient/`'s
direction d that file's differenced d . grad E_K within its `error_bar`.
A ladder that fails or an estimate over ERROR_BAR fails the run before
anything is written. No frozen core: the Hessian refuses it.

    OMP_NUM_THREADS=6 uv run --frozen --group tools python \\
        tools/emit/dw_qd_nevpt2_hessian_reference.py --uniform \\
        --binary target/cuda/release/free-breakfast

`--time` times R0 and one displaced point's runs and writes nothing;
`--runs DIR` keeps each run's output there and reuses one already there.
Re-run it to regenerate; the file is never hand-edited. The card's sums
reassociate run to run, so a rerun agrees to its noise, not byte for byte.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy
from pyscf import gto

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import casscf_nac_reference as nac  # noqa: E402
import dw_qd_nevpt2_derivative_reference as derivative  # noqa: E402
from casscf_reference import molecule_reference, tree_rows  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
MRPT = ROOT / "mrpt" / "gpu" / "tests" / "data"
OUT = DATA / "nevpt2_hessian_dw" / "h2co_skew_ccpvdz_sa3_dw.json"
GOLDEN = ("qd_nevpt2/qd_nevpt2.json", "h2co_skew_ccpvdz_sa3_dw")
FIXED = "nevpt2_hessian/h2co_skew_ccpvdz_sa3.json"
# The uniform space's file, its QD energies' golden and its gradients'.
OUT_UNIFORM = DATA / "nevpt2_hessian_uniform" / "h2co_skew_ccpvdz_sa3.json"
UNIFORM_GOLDEN = "qd_nevpt2_uniform/qd_nevpt2_uniform.json"
UNIFORM_GRADIENTS = "qd_nevpt2_uniform_gradient/h2co_skew_ccpvdz_sa3.json"
COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/dw_qd_nevpt2_hessian_reference.py"
)
UNIFORM_COMMAND = (
    "OMP_NUM_THREADS=6 uv run --frozen --group tools python "
    "tools/emit/dw_qd_nevpt2_hessian_reference.py --uniform"
)

# The case, in `dw_qd_nevpt2_derivative_reference`'s form (its helpers
# read it).
CASE = {
    "charge": 0,
    "multiplicity": 1,
    "basis": ("cc-pvdz", "cc-pVDZ.json"),
    "aux_basis": "cc-pvdz-jkfit",
    "ncas": 3,
    "nelecas": 4,
}
NROOTS = 3
BETA = 3.0
# The `zero` variant's beta: the binary refuses 0, and at 1e-9 the weights
# are 1/3 to (beta dE)^2 ~ 1e-20 and W' and its corrections of order 1e-9.
BETA_ZERO = 1e-9
SCHEMES = ("sc", "pc")
# The CASSCF's ||g|| and |dE| at convergence, and every Z-vector's.
CONV_TOL_GRAD = 1e-11
CONV_TOL = 1e-13
RESPONSE_TOLERANCE = 3e-12
# The directions' seed and count, and each scheme's step h (bohr). SC's is
# the golden's SC h. PC's state 1 carries noise 40 times its other
# states' (sigma_g 1.1e-11 at h = 3.125e-4, its finest difference 1.9e-6,
# its floor 4.1e-6; not the CASSCF's: at conv_tol_grad 1e-12 it is no
# smaller), root 1's thin kept Sijr mode at 1.27e-8 of its metric's
# largest (docs/nevpt2_gradient.md, "The bars", #4028), so PC's floor
# is under ERROR_BAR only at a step over 2.6e-3; the golden's PC ladder at
# 2.5e-3 moved 1.9e-9 between rungs, so its truncation at 1e-2 is near
# 256 times that, and the floor there 4 times under the bar.
SEED = 3343
NDIRECTIONS = 6
STEPS = {"sc": 3.125e-4, "pc": 1e-2}
# The fourth-order central stencil, its offsets and weights, and the
# ladder's halvings: h, h/2, h/4, a fourth-order error 16 times smaller a
# halving.
OFFSETS = (-2.0, -1.0, 1.0, 2.0)
WEIGHTS = (1.0 / 12.0, -8.0 / 12.0, 8.0 / 12.0, -1.0 / 12.0)
HALVINGS = 2
TARGET = 16.0
RATIO_WINDOW = (0.8 * TARGET, 1.2 * TARGET)
FLOOR_FACTOR = 20.0
NOISE_DIRECTIONS = 2
# The most a recorded error estimate may be (hartree/bohr^2).
ERROR_BAR = 5e-7
# The least |S_II| of a matched root and singular value of the active
# overlap, and the most a QD state's mix may move from R0's.
MATCH = 0.99
MIX = 0.05
# R0's CI and orbitals against themselves.
SELF = 1e-8
# The uniform space's R0 QD energies against its golden's (hartree).
GOLDEN_ENERGIES = 1e-7

# Each variant: its beta, its quantities (scheme, state), its directions
# ("random": the seeded set, its first `count`; "cartesian": e_j), whether
# it measures its own noise (else `noise_from`'s), and its R0's directory.
VARIANTS = {
    "dw": {
        "beta": BETA,
        "quantities": [(c, k) for c in SCHEMES for k in range(NROOTS)],
        "directions": ("random", NDIRECTIONS),
        "noise_from": None,
        "r0": "dw",
    },
    "full": {
        "beta": BETA,
        "quantities": [("pc", 0)],
        "directions": ("cartesian", None),
        "noise_from": "dw",
        "r0": "dw",
    },
    "zero": {
        "beta": BETA_ZERO,
        "quantities": [("sc", 0)],
        "directions": ("random", 1),
        "noise_from": None,
        "r0": "zero",
    },
}
# The uniform space's (`--uniform`): every QD state under PC, at equal
# weights (`beta` None) and at beta = 3, each with its R0, its noise and
# the golden cases its R0 is checked against (`qd_nevpt2.json`'s and
# `qd_nevpt2_uniform.json`'s name, `qd_nevpt2_uniform_gradient/`'s
# variant).
UNIFORM_VARIANTS = {
    name: {
        "beta": beta,
        "quantities": [("pc", k) for k in range(NROOTS)],
        "directions": ("random", NDIRECTIONS),
        "noise_from": None,
        "r0": name,
        "golden": golden,
        "gradients": name,
    }
    for name, beta, golden in (
        ("equal", None, "h2co_skew_ccpvdz_sa3"),
        ("beta3", BETA, "h2co_skew_ccpvdz_sa3_dw"),
    )
}


def steps(h: float) -> list[float]:
    """The ladder's steps, coarsest first."""
    return [h / 2.0**k for k in range(HALVINGS + 1)]


def displacements(h: float) -> list[float]:
    """Every displacement the three stencils read, ascending: eight."""
    return sorted({o * s for s in steps(h) for o in OFFSETS})


def noise_gain(s: float) -> float:
    return math.sqrt(sum(w * w for w in WEIGHTS)) / s


def floor_of(sigma: float, h: float) -> float:
    _, half, quarter = steps(h)
    return FLOOR_FACTOR * sigma * (noise_gain(half) + noise_gain(quarter))


def ladder_of(points: dict, h: float) -> numpy.ndarray:
    """[rung, component]: the stencil at each step over gradients keyed by
    displacement."""
    return numpy.array(
        [
            sum(w * points[o * s] for o, w in zip(OFFSETS, WEIGHTS, strict=True)) / s
            for s in steps(h)
        ]
    )


def judge(ladder, floor: float) -> dict:
    """One element's ladder D(h), D(h/2), D(h/4): the C++ tree's
    `stencil.judge`."""
    coarse, middle, fine = (float(x) for x in ladder)
    upper, lower = coarse - middle, middle - fine
    if abs(lower) <= floor:
        settled = None if abs(upper) < RATIO_WINDOW[1] * floor else False
        return {"ratio": None, "settled": settled, "bar": floor}
    ratio = upper / lower
    settled = RATIO_WINDOW[0] < ratio < RATIO_WINDOW[1]
    return {"ratio": ratio, "settled": settled, "bar": abs(lower)}


def random_directions(n: int) -> numpy.ndarray:
    """NDIRECTIONS orthonormal directions in R^n, [direction, n]."""
    g = numpy.random.default_rng(SEED).standard_normal((n, NDIRECTIONS))
    q, r = numpy.linalg.qr(g)
    return (q * numpy.sign(numpy.diag(r))[None, :]).T


def config_text(
    beta: float | None,
    scheme: str,
    state: int,
    first: bool,
    start: bool,
    uniform: bool = False,
) -> str:
    """A run's config. The first run of a point runs the chain, its CASSCF
    from `input`'s files when `start`; every other loads the first's SCF
    and CASSCF from `input`. `beta` None is equal weights; `uniform` the
    uniform perturber space, every state's gradient in the one run."""
    load = "" if first else "load = true\n"
    begin = 'start = "input"\n' if first and start else ""
    weights = "" if beta is None else f"dynamic_weights_beta = {beta!r}\n"
    space = 'perturbers = "uniform"\n' if uniform else ""
    # Every state in one run at fixed weights; the binary takes `roots`
    # at fixed weights alone, so under dynamic weights a run a state.
    every = uniform and beta is None
    roots = f"roots = {list(range(NROOTS))}\n" if every else f"root = {state}\n"
    return (
        f'output = "fbf_output"\n\n'
        f'[molecule]\nxyz = "molecule.xyz"\n\n'
        f'[basis]\nname = "{CASE["basis"][0]}"\n\n'
        f'[eri]\naux_basis = "{CASE["aux_basis"]}"\nschwarz_threshold = 0.0\n\n'
        f"[scf]\n{load}commutator_tolerance = 1e-10\nenergy_tolerance = 1e-12\n\n"
        f"[casscf]\n{load}{begin}ncas = {CASE['ncas']}\nnelecas = {CASE['nelecas']}\n"
        f"nroots = {NROOTS}\n{weights}"
        f"conv_tol = {CONV_TOL!r}\nconv_tol_grad = {CONV_TOL_GRAD!r}\n"
        f"response_tolerance = {RESPONSE_TOLERANCE!r}\nmax_cycle = 200\n\n"
        f'[nevpt2]\nquasi_degenerate = true\ncontraction = "{scheme}"\n{space}\n'
        f"[gradient]\n{roots}\n"
        f"[nevpt2_response]\nwrite = true\n"
    )


class Runner:
    """Runs the binary at a point, a run a quantity, keeping each run's
    output under `runs` and reusing one already there; under the
    `uniform` space one run a point, every state's gradient in it."""

    def __init__(
        self, binary: pathlib.Path, runs: pathlib.Path, uniform: bool = False
    ) -> None:
        self.binary = binary
        self.runs = runs
        self.uniform = uniform
        self.count = 0
        self.seconds = 0.0
        self.card: str | None = None

    def saw(self, out: pathlib.Path) -> pathlib.Path:
        """`out`, the card its run used kept: its `timing.json` `cards[0]`,
        the runtime's name (a run kept from before #4350 records none)."""
        timing = out / "timing.json"
        cards = json.loads(timing.read_text()).get("cards") if timing.exists() else None
        if cards:
            self.card = cards[0]
        return out

    def run(self, where: pathlib.Path, atoms, text: str, start: pathlib.Path | None):
        out = where / "fbf_output"
        if (out / "gradient.json").is_file():
            return self.saw(out)
        where.mkdir(parents=True, exist_ok=True)
        if out.exists():
            subprocess.run(["rm", "-rf", str(out)], check=True)
        (where / "molecule.xyz").write_text(derivative.xyz_text(atoms))
        head = f'input = "{start}"\n' if start is not None else ""
        config = where / "run.toml"
        config.write_text(head + text)
        began = time.monotonic()
        done = subprocess.run(
            [str(self.binary), str(config)], capture_output=True, text=True, check=False
        )
        if done.returncode != 0:
            raise SystemExit(
                f"{config}: exit {done.returncode}\n{done.stdout}\n{done.stderr}"
            )
        self.seconds += time.monotonic() - began
        self.count += 1
        return self.saw(out)

    def point(self, label: str, atoms, beta: float, quantities, start) -> dict:
        """Every quantity's gradient at `atoms`, the first run's CASSCF
        started from `start` (an output directory) or from the SCF."""
        where = self.runs / label
        first = None
        found = {"atoms": atoms, "gradients": {}, "states": {}}
        if self.uniform and beta is None:
            return self.uniform_point(where, found, beta, quantities, start)
        for scheme, state in quantities:
            name = f"{scheme}{state}"
            if first is None:
                text = config_text(
                    beta, scheme, state, True, start is not None, self.uniform
                )
                out = self.run(where / name, atoms, text, start)
                first = out
            else:
                text = config_text(beta, scheme, state, False, False, self.uniform)
                out = self.run(where / name, atoms, text, first.resolve())
            record = json.loads((out / "gradient.json").read_text())
            response = json.loads((out / "nevpt2_response.json").read_text())
            assert record["state"] == state and record["contraction"] == scheme
            found["gradients"][scheme, state] = numpy.load(out / "gradient.npy").ravel()
            found["states"][scheme, state] = {
                "eigenvalues": record["eigenvalues"],
                "mix": record["mix"],
                "weights": record["weights"],
                "response_residuals": record["response_residuals"],
                "dropped": [c.get("dropped") for c in response["classes"]],
            }
        cas = json.loads((first / "casscf.json").read_text())
        found |= {
            "casscf": cas,
            "mo": numpy.load(first / "casscf_orbitals.npy"),
            "ci": numpy.load(first / "casscf_ci.npy"),
            "output": first,
        }
        return found

    def uniform_point(self, where, found: dict, beta, quantities, start) -> dict:
        """`point` under the uniform space: one PC run, named for the first
        quantity, every QD state's gradient from it."""
        scheme, state = quantities[0]
        text = config_text(beta, scheme, state, True, start is not None, True)
        out = self.run(where / f"{scheme}{state}", found["atoms"], text, start)
        record = json.loads((out / "gradient.json").read_text())
        response = json.loads((out / "nevpt2_response.json").read_text())
        assert response["perturbers"] == "uniform" and record["contraction"] == "pc"
        assert record["state"] == list(range(NROOTS))
        qd = response["quasi_degenerate"]
        gradients = numpy.load(out / "gradient.npy")
        for c, k in quantities:
            assert c == "pc"
            found["gradients"][c, k] = gradients[k].ravel()
            found["states"][c, k] = {
                "eigenvalues": qd["eigenvalues"],
                "mix": qd["mix"][k],
                "weights": record["weights"],
                "response_residuals": [response["residual"][k]],
                "dropped": record["dropped"][k],
            }
        found |= {
            "casscf": json.loads((out / "casscf.json").read_text()),
            "mo": numpy.load(out / "casscf_orbitals.npy"),
            "ci": numpy.load(out / "casscf_ci.npy"),
            "output": out,
        }
        return found


def overlaps(
    p0: dict, p: dict, ncore: int, case: dict = CASE
) -> tuple[numpy.ndarray, float]:
    """<I(R0)|J(R)> over every root pair, and the least singular value of
    the active spaces' overlap C_act(R0)^T S(R0, R) C_act(R), over `case`'s
    space (`open_shell_nevpt2_hessian_reference` passes its own)."""
    atoms = p0["atoms"]
    shells = pyscf_basis(case["basis"][1], {symbol for symbol, _ in atoms})
    mols = [derivative.pyscf_molecule(case, q["atoms"], shells) for q in (p0, p)]
    order = tree_rows(mols[0], atoms, shells)
    contraction_norms = molecule_reference().contraction_norms
    norms = numpy.array(
        [d for symbol, _ in atoms for d in contraction_norms(shells[symbol])]
    )
    mo0, mo = (derivative.pyscf_orbitals(q["mo"], order, norms) for q in (p0, p))
    ci0, ci = (derivative.ci_matrices(case, q["ci"]) for q in (p0, p))
    s = nac.ci_overlap(
        mols[0], mo0, ci0, mols[1], mo, ci, ncore, case["ncas"], derivative.spins(case)
    )
    active = slice(ncore, ncore + case["ncas"])
    mixed = mo0[:, active].T @ gto.intor_cross("int1e_ovlp", *mols) @ mo[:, active]
    return s, float(numpy.linalg.svd(mixed, compute_uv=False).min())


def guarded(p0: dict, p: dict, quantities, name: str) -> dict:
    """The point's guard against R0's, a swap or a jump refused."""
    ncore = p0["casscf"]["n_core"]
    assert p["casscf"]["n_core"] == ncore, f"{name}: the core moved"
    s, active = overlaps(p0, p, ncore)
    roots = float(numpy.abs(numpy.diag(s)).min())
    assert roots > MATCH, f"{name}: a root swapped: {numpy.diag(s)}"
    assert active > MATCH, f"{name}: the active space turned: {active}"
    found = {
        "root_match": roots,
        "active_overlap": active,
        "gradient_norm": p["casscf"]["gradient_norm"],
        "state_move": 0.0,
        "mix_move": 0.0,
    }
    assert found["gradient_norm"] < CONV_TOL_GRAD, f"{name}: ||g|| {found}"
    for q in quantities:
        a, b = p0["states"][q], p["states"][q]
        e0, e = numpy.array(a["eigenvalues"]), numpy.array(b["eigenvalues"])
        gap = float(numpy.diff(e0).min())
        move = float(numpy.abs(e - e0).max())
        mix = float(numpy.abs(numpy.subtract(b["mix"], a["mix"])).max())
        assert move < gap / 4, f"{name} {q}: H_eff's eigenvalues moved {move}"
        assert mix < MIX, f"{name} {q}: the mix moved {mix}"
        if q[0] == "pc":
            assert b["dropped"] == a["dropped"], f"{name} {q}: PC's cut moved"
        found["state_move"] = max(found["state_move"], move)
        found["mix_move"] = max(found["mix_move"], mix)
    return found


def directions_of(variant: dict, n: int) -> numpy.ndarray:
    kind, count = variant["directions"]
    if kind == "cartesian":
        return numpy.eye(n)
    return random_directions(n)[:count]


def sigma_of(runner, p0: dict, beta: float, quantities, name: str, v, atoms) -> dict:
    """Each quantity's sigma_g: R0 re-converged from the +-h points' files
    along the first NOISE_DIRECTIONS directions (`name` the scheme's
    points)."""
    spread = {q: [] for q in quantities}
    restarts = []
    first = quantities[0]
    for j in range(min(NOISE_DIRECTIONS, len(v))):
        for sign in (-1, 1):
            start = runner.runs / name / f"d{j}" / f"{sign * 4:+d}"
            p = runner.point(
                f"{name}/noise/d{j}{'+' if sign > 0 else '-'}",
                atoms,
                beta,
                quantities,
                (start / f"{first[0]}{first[1]}" / "fbf_output").resolve(),
            )
            restarts.append(guarded(p0, p, quantities, f"{name} restart"))
            for q in quantities:
                spread[q].append(p["gradients"][q] - p0["gradients"][q])
    sigma = {
        q: float(numpy.sqrt(numpy.mean(numpy.square(numpy.array(d)))))
        for q, d in spread.items()
    }
    return {"sigma": sigma, "spread": spread, "restarts": restarts}


def entry_of(name: str, q, ladder: numpy.ndarray, floor: float) -> dict:
    """One quantity along one direction: its ladder judged element by
    element."""
    verdicts = [judge(ladder[:, i], floor) for i in range(ladder.shape[1])]
    failures = [
        f"{name} {q[0]} state {q[1]}: element {i} ladder {ladder[:, i].tolist()} "
        f"ratio {v['ratio']}, floor {floor:.2e}"
        for i, v in enumerate(verdicts)
        if v["settled"] is False
    ]
    judged = [v["ratio"] for v in verdicts if v["ratio"] is not None]
    return {
        "hessian_direction": ladder[-1].tolist(),
        "ladder": ladder.tolist(),
        "ratios": [v["ratio"] for v in verdicts],
        "error_estimate": [v["bar"] for v in verdicts],
        "ratios_judged": len(judged),
        "ratio_range": [min(judged), max(judged)] if judged else None,
        "failures": failures,
    }


def variant_case(
    runner: Runner, name: str, atoms, r0s: dict, noises: dict, variants=VARIANTS
) -> dict:
    variant = variants[name]
    quantities = variant["quantities"]
    beta = variant["beta"]
    x0 = numpy.array([r for _, r in atoms])
    n = x0.size
    if variant["r0"] not in r0s:
        every = [v for v in variants.values() if v["r0"] == variant["r0"]]
        wanted = sorted({q for v in every for q in v["quantities"]})
        r0s[variant["r0"]] = runner.point(
            f"{variant['r0']}/r0", atoms, beta, wanted, None
        )
    p0 = r0s[variant["r0"]]
    self_s, self_active = overlaps(p0, p0, p0["casscf"]["n_core"])
    self_miss = max(
        float(numpy.abs(self_s - numpy.eye(NROOTS)).max()), abs(1 - self_active)
    )
    assert self_miss < SELF, f"{name}: R0 against itself off by {self_miss}"
    v = directions_of(variant, n)
    start = p0["output"].resolve()
    guards, restarts = [], []
    entries = []
    failures = []
    for scheme in SCHEMES:
        ours = [q for q in quantities if q[0] == scheme]
        if not ours:
            continue
        step = STEPS[scheme]
        disps = displacements(step)
        where = f"{name}/{scheme}"
        grads = []
        for j, d in enumerate(v):
            at = {}
            for o in disps:
                k = round(o / step * 4)
                moved = derivative.moved(atoms, (o * d).reshape(-1, 3))
                p = runner.point(f"{where}/d{j}/{k:+d}", moved, beta, ours, start)
                guards.append(guarded(p0, p, ours, f"{where} d{j} {k:+d}"))
                at[o] = p
            grads.append(at)
            print(f"{where}: direction {j} done, {runner.count} runs", flush=True)
        if variant["noise_from"] is None:
            noises[where] = sigma_of(runner, p0, beta, ours, where, v, atoms)
        noise = noises[f"{variant['noise_from'] or name}/{scheme}"]
        restarts += noise["restarts"]
        for q in ours:
            sigma = noise["sigma"][q]
            floor = floor_of(sigma, step)
            along = []
            for j in range(len(v)):
                points = {o: grads[j][o]["gradients"][q] for o in disps}
                e = entry_of(f"{name} d{j}", q, ladder_of(points, step), floor)
                e["direction"] = j
                e["points"] = [points[o].tolist() for o in disps]
                failures += e["failures"]
                along.append(e)
            est = max(x for e in along for x in e["error_estimate"])
            print(
                f"{name} {q}: sigma_g {sigma:.1e}, floor {floor:.1e}, worst "
                f"estimate {est:.2e}, ratios judged "
                f"{sum(e['ratios_judged'] for e in along)}",
                flush=True,
            )
            entries.append(
                {
                    "scheme": q[0],
                    "state": q[1],
                    "step": step,
                    "gradient": p0["gradients"][q].tolist(),
                    "noise": {
                        "sigma_g": sigma,
                        "floor": floor,
                        "differences": [x.tolist() for x in noise["spread"][q]],
                    },
                    "directions": along,
                }
            )
    worst = {
        key: (min if key in ("root_match", "active_overlap") else max)(
            g[key] for g in guards + restarts
        )
        for key in guards[0]
    }
    out = {
        "variant": name,
        "beta": beta,
        "config": config_text(beta, *quantities[0], True, True, runner.uniform),
        "casscf_energies": p0["casscf"]["energies"],
        "weights": p0["casscf"]["weights"],
        "gradient_norm": p0["casscf"]["gradient_norm"],
        "ncore": p0["casscf"]["n_core"],
        "states": {
            f"{c}{k}": {
                key: p0["states"][c, k][key]
                for key in ("eigenvalues", "mix", "response_residuals", "dropped")
            }
            for c, k in quantities
        },
        "directions": v.tolist(),
        "quantities": entries,
        "guard": worst,
        "checks": {
            "self_overlap": self_miss,
            "error_estimate": max(
                x for e in entries for d in e["directions"] for x in d["error_estimate"]
            ),
        },
        "failures": failures,
    }
    if name == "full":
        out["checks"] |= symmetry(entries[0])
        failures += out["checks"].pop("misses")
    return out


def symmetry(entry: dict) -> dict:
    """The full Hessian's columns: its asymmetry against the larger of the
    two elements' bars, and the symmetrized Hessian with its bar."""
    h = numpy.array([d["hessian_direction"] for d in entry["directions"]]).T
    bar = numpy.array([d["error_estimate"] for d in entry["directions"]]).T
    asym = numpy.abs(h - h.T)
    allowed = numpy.maximum(bar, bar.T)
    misses = [
        f"full: |H[{i}][{j}] - H[{j}][{i}]| {asym[i, j]:.3e} > {allowed[i, j]:.3e}"
        for i in range(len(h))
        for j in range(i + 1, len(h))
        if asym[i, j] > allowed[i, j]
    ]
    return {
        "hessian": (0.5 * (h + h.T)).tolist(),
        "bar": allowed.tolist(),
        "max_asymmetry": float(asym.max()),
        "translation": float(numpy.abs(h.reshape(len(h), -1, 3).sum(1)).max()),
        "misses": misses,
    }


def golden_check(zero: dict) -> dict:
    """The `zero` variant's H . v against #3342's equal-weight golden's
    H v, within the two recorded bars; R0's gradient beside."""
    golden = json.loads((DATA / FIXED).read_text())
    assert golden["coordinates"]["vectors"] == numpy.eye(12).tolist()
    (state,) = [s for s in golden["sc"]["states"] if s["state"] == 0]
    (entry,) = zero["quantities"]
    (along,) = entry["directions"]
    v = numpy.array(zero["directions"][0])
    want = numpy.array(state["hessian"]) @ v
    want_bar = numpy.array(state["bar"]) @ numpy.abs(v)
    got = numpy.array(along["hessian_direction"])
    allowed = numpy.array(along["error_estimate"]) + want_bar
    miss = numpy.abs(got - want)
    gradient = float(
        numpy.abs(numpy.subtract(entry["gradient"], state["gradient"])).max()
    )
    print(
        f"zero: H v off the golden's by {miss.max():.2e}, the worst ratio to the "
        f"two bars {(miss / allowed).max():.2f}; R0's gradient off by {gradient:.1e}",
        flush=True,
    )
    return {
        "golden": FIXED,
        "hessian_direction": want.tolist(),
        "bar": want_bar.tolist(),
        "miss": miss.tolist(),
        "worst_ratio": float((miss / allowed).max()),
        "gradient": gradient,
        "passes": bool((miss <= allowed).all()),
    }


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def uniform_checks(case: dict, variant: dict) -> dict:
    """A uniform variant's R0 against its goldens: the QD energies
    `qd_nevpt2_uniform.json`'s within GOLDEN_ENERGIES, the weights
    `qd_nevpt2.json`'s within 1e-7, and each state's analytic gradient
    along `qd_nevpt2_uniform_gradient/`'s d that file's differenced
    d . grad E_K within its `error_bar`."""
    uniform = json.loads((MRPT / UNIFORM_GOLDEN).read_text())
    (energies,) = [c for c in uniform["cases"] if c["name"] == variant["golden"]]
    got = case["states"]["pc0"]["eigenvalues"]
    energy = max(abs(a - b) for a, b in zip(got, energies["eigenvalues"], strict=True))
    assert energy < GOLDEN_ENERGIES, f"{case['variant']}: QD energies off by {energy}"
    goldens = json.loads((MRPT / GOLDEN[0]).read_text())
    (golden,) = [c for c in goldens["cases"] if c["name"] == variant["golden"]]
    weights = max(
        abs(a - b) for a, b in zip(case["weights"], golden["weights"], strict=True)
    )
    assert weights < 1e-7, f"{case['variant']}: weights off by {weights}"
    reference = json.loads((MRPT / UNIFORM_GRADIENTS).read_text())
    (along,) = [c for c in reference["cases"] if c["variant"] == variant["gradients"]]
    d = numpy.array(reference["direction"]).ravel()
    directional = {}
    for entry in case["quantities"]:
        (want,) = [x for x in along["pc"]["gradient"] if x["state"] == entry["state"]]
        miss = abs(float(numpy.array(entry["gradient"]) @ d) - want["directional"])
        assert miss < reference["error_bar"], (
            f"{case['variant']} state {entry['state']}: d . grad off by {miss}"
        )
        directional[f"pc{entry['state']}"] = miss
    print(
        f"{case['variant']}: R0's QD energies off the golden's by {energy:.1e}, "
        f"weights by {weights:.1e}, d . grad by {max(directional.values()):.1e}",
        flush=True,
    )
    return {
        "golden_energies": energy,
        "golden_weights": weights,
        "gradient_file": UNIFORM_GRADIENTS,
        "directional": directional,
    }


def uniform_main(args, atoms) -> None:
    """`--uniform`: the uniform space's variants, checked and judged whole
    before the file is written."""
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="uniform_qd_nevpt2_hessian_") as scratch:
        runs = args.runs if args.runs else pathlib.Path(scratch)
        runner = Runner(args.binary.resolve(), runs.resolve(), uniform=True)
        if args.time:
            equal = UNIFORM_VARIANTS["equal"]
            p0 = runner.point("equal/r0", atoms, None, equal["quantities"], None)
            r0 = (runner.seconds, runner.count)
            d = random_directions(len(atoms) * 3)[0]
            runner.point(
                "equal/pc/d0/+4",
                derivative.moved(atoms, (STEPS["pc"] * d).reshape(-1, 3)),
                None,
                equal["quantities"],
                p0["output"].resolve(),
            )
            one = runner.seconds - r0[0]
            whole = sum(
                (1 if v["beta"] is None else NROOTS)
                * (8 * NDIRECTIONS + 2 * NOISE_DIRECTIONS + 1)
                for v in UNIFORM_VARIANTS.values()
            )
            print(
                f"R0: {r0[0]:.1f} s; a displaced run {one:.2f} s; about {whole} "
                f"runs: {whole * one / 60:.1f} min"
            )
            return
        r0s, noises = {}, {}
        cases = [
            variant_case(runner, k, atoms, r0s, noises, UNIFORM_VARIANTS)
            for k in UNIFORM_VARIANTS
        ]
        print(f"{runner.count} runs, {runner.seconds:.0f} s", flush=True)
    for case in cases:
        case["checks"] |= uniform_checks(case, UNIFORM_VARIANTS[case["variant"]])
    failures = [f for c in cases for f in c["failures"]]
    worst = max(c["checks"]["error_estimate"] for c in cases)
    for f in failures:
        print("FAILED", f, flush=True)
    print(f"worst error estimate {worst:.2e} (bar {ERROR_BAR:.0e})", flush=True)
    assert not failures, f"{len(failures)} ladders failed: nothing written"
    assert worst < ERROR_BAR, f"an error estimate {worst} over {ERROR_BAR}"
    if runner.card is None:
        raise SystemExit("no run recorded its card: rerun without the kept runs")
    out = {
        "description": "Directional second derivatives H . v of the uniform "
        "PC-QD-NEVPT2 states (one perturber space for every root) of the skew "
        "H2CO SA-3, CAS(4,3), cc-pVDZ / cc-pVDZ-JKFIT, at equal weights and at "
        "beta = 3, by a fourth-order central stencil at h, h/2 and h/4 over "
        "this tree's analytic uniform gradient, every point re-converged from "
        "R0's files through the guard; H . v the finest rung's, each element "
        "with the ladder's error estimate. Hartree, bohr; gradients and H . v "
        "flattened atom-major",
        "molecule": "h2co_skew_ccpvdz_sa3",
        "perturbers": "uniform",
        "atoms": [[s, list(r)] for s, r in atoms],
        "basis": CASE["basis"][0],
        "aux_basis": CASE["aux_basis"],
        "ncas": CASE["ncas"],
        "nelecas": CASE["nelecas"],
        "nroots": NROOTS,
        "seed": SEED,
        "steps": {"pc": STEPS["pc"]},
        "ladders": {"pc": steps(STEPS["pc"])},
        "displacements": {"pc": displacements(STEPS["pc"])},
        "stencil": {"offsets": list(OFFSETS), "weights": list(WEIGHTS)},
        "ratio_window": list(RATIO_WINDOW),
        "floor_factor": FLOOR_FACTOR,
        "noise_directions": NOISE_DIRECTIONS,
        "error_bar": ERROR_BAR,
        "conv_tol_grad": CONV_TOL_GRAD,
        "response_tolerance": RESPONSE_TOLERANCE,
        "match": MATCH,
        "golden_energies": GOLDEN_ENERGIES,
        "cases": cases,
        "failures": failures,
        "runs": {"count": runner.count, "seconds": round(runner.seconds, 1)},
        "provenance": {
            "command": UNIFORM_COMMAND,
            "card": runner.card,
            "backend": derivative.backend(runner.card),
            "revision": git("rev-parse", "--short=12", "HEAD"),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out} in {time.monotonic() - began:.0f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--binary", type=pathlib.Path, default=ROOT / "target/release/free-breakfast"
    )
    parser.add_argument("--runs", type=pathlib.Path, help="keep and reuse the runs")
    parser.add_argument(
        "--time", action="store_true", help="time one point and write nothing"
    )
    parser.add_argument("--out", type=pathlib.Path, help="the file")
    parser.add_argument(
        "--uniform", action="store_true", help="the uniform perturber space's file"
    )
    args = parser.parse_args()
    if args.uniform:
        args.out = args.out or OUT_UNIFORM
        goldens = json.loads((MRPT / GOLDEN[0]).read_text())
        name = UNIFORM_VARIANTS["equal"]["golden"]
        (golden,) = [c for c in goldens["cases"] if c["name"] == name]
        atoms = [(symbol, tuple(r)) for symbol, r in golden["atoms_bohr"]]
        uniform_main(args, atoms)
        return
    args.out = args.out or OUT
    goldens = json.loads((MRPT / GOLDEN[0]).read_text())
    (golden,) = [c for c in goldens["cases"] if c["name"] == GOLDEN[1]]
    assert golden["dynamic_weights_beta"] == BETA
    atoms = [(symbol, tuple(r)) for symbol, r in golden["atoms_bohr"]]
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="dw_qd_nevpt2_hessian_") as scratch:
        runs = args.runs if args.runs else pathlib.Path(scratch)
        runner = Runner(args.binary.resolve(), runs.resolve())
        if args.time:
            dw = VARIANTS["dw"]
            p0 = runner.point("dw/r0", atoms, BETA, dw["quantities"], None)
            r0 = (runner.seconds, runner.count)
            d = random_directions(len(atoms) * 3)[0]
            runner.point(
                "dw/sc/d0/+4",
                derivative.moved(atoms, (STEPS["sc"] * d).reshape(-1, 3)),
                BETA,
                dw["quantities"],
                p0["output"].resolve(),
            )
            one = (runner.seconds - r0[0]) / (runner.count - r0[1])
            per = {
                key: 8
                * (12 if v["directions"][0] == "cartesian" else v["directions"][1])
                * len(v["quantities"])
                for key, v in VARIANTS.items()
            }
            whole = sum(per.values()) + 2 * 2 * 6 + 2 * 1 + 7
            print(
                f"R0: {r0[0]:.1f} s over {r0[1]} runs; a displaced run "
                f"{one:.2f} s; {per} displaced runs, about {whole} in all: "
                f"{whole * one / 60:.1f} min"
            )
            return
        r0s, noises = {}, {}
        cases = [variant_case(runner, k, atoms, r0s, noises) for k in VARIANTS]
        print(f"{runner.count} runs, {runner.seconds:.0f} s", flush=True)
    by = {c["variant"]: c for c in cases}
    by["zero"]["checks"]["golden"] = golden_check(by["zero"])
    found = max(
        abs(a - b) for a, b in zip(by["dw"]["weights"], golden["weights"], strict=True)
    )
    by["dw"]["checks"]["golden_weights"] = found
    assert found < 1e-7, f"R0's weights off the golden's by {found}"
    failures = [f for c in cases for f in c["failures"]]
    worst = max(c["checks"]["error_estimate"] for c in cases)
    for f in failures:
        print("FAILED", f, flush=True)
    print(f"worst error estimate {worst:.2e} (bar {ERROR_BAR:.0e})", flush=True)
    if runner.card is None:
        raise SystemExit("no run recorded its card: rerun without the kept runs")
    card = runner.card
    out = {
        "description": "Directional second derivatives H . v of the dynamically "
        "weighted SC- and PC-QD-NEVPT2 states of the skew H2CO SA-3, CAS(4,3), "
        "cc-pVDZ / cc-pVDZ-JKFIT, by a fourth-order central stencil at h, h/2 "
        "and h/4 over this tree's analytic dynamically weighted QD-NEVPT2 "
        "gradient, every point re-converged from R0's files through the "
        "guard; H . v the finest rung's, each element with the ladder's error "
        "estimate. Hartree, bohr; gradients and H . v flattened atom-major",
        "molecule": GOLDEN[1],
        "atoms": [[s, list(r)] for s, r in atoms],
        "basis": CASE["basis"][0],
        "aux_basis": CASE["aux_basis"],
        "ncas": CASE["ncas"],
        "nelecas": CASE["nelecas"],
        "nroots": NROOTS,
        "seed": SEED,
        "steps": STEPS,
        "ladders": {c: steps(h) for c, h in STEPS.items()},
        "displacements": {c: displacements(h) for c, h in STEPS.items()},
        "stencil": {"offsets": list(OFFSETS), "weights": list(WEIGHTS)},
        "ratio_window": list(RATIO_WINDOW),
        "floor_factor": FLOOR_FACTOR,
        "noise_directions": NOISE_DIRECTIONS,
        "error_bar": ERROR_BAR,
        "conv_tol_grad": CONV_TOL_GRAD,
        "response_tolerance": RESPONSE_TOLERANCE,
        "match": MATCH,
        "cases": cases,
        "failures": failures,
        "runs": {"count": runner.count, "seconds": round(runner.seconds, 1)},
        "provenance": {
            "command": COMMAND,
            "card": card,
            "revision": git("rev-parse", "--short=12", "HEAD"),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out} in {time.monotonic() - began:.0f} s")
    assert worst < ERROR_BAR, f"an error estimate {worst} over {ERROR_BAR}"


if __name__ == "__main__":
    main()
