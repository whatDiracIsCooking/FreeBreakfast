#!/usr/bin/env python3
"""Write the NEVPT2 cubic's end-to-end references
(`docs/nevpt2_cubic.md`, "The bars": the total, each case, against
these), Richardson central differences of this tree's own analytic
NEVPT2 Hessian, the `free-breakfast` binary's `[hessian]` beside
`[nevpt2]` at displaced geometries, the CASSCF reconverged from the
SCF's orbitals at every one, as `casscf_cubic_reference.py` does for the
CASSCF's. Every case is unscreened (`[eri] schwarz_threshold = 0`, so no
shell pair enters or leaves between displacements), over cc-pVDZ-JKFIT,
every electron correlated, PC at `[hessian] pc_floor`'s default; its
name is its contraction, a QD case's prefixed by its regime.

**One root**, `sc` and `pc`, at the harness's point (#5208's decision
(i)): the skew water `h2o_skew_ccpvdz` (WATER_SKEW, bohr,
`adjoint_xy_device.rs`'s `SKEW_WATER`), CAS(4,4) over the RHF orbitals
[2, 3, 5, 6], cc-pVDZ.

**A QD state** (#5209), `qd_unequal_<contraction>` and
`qd_equal_<contraction>`: the SA-3 over the skew formaldehyde
(`casscf_nac_reference.FORMALDEHYDE_SKEW`, C1, so no SC perturber is
empty by symmetry), CAS(4,3) frontier, cc-pVDZ, at the weights (0.5,
0.3, 0.2) of `casscf_nac.json`'s `h2co_skew_ccpvdz_sa3_unequal`, the
harness's QD point (#5605), and at equal weights; and (#5224)
`qd_dynamic_<contraction>`, the same at `[casscf] dynamic_weights_beta =
3`, the weights following every displaced geometry. The state is the one whose
smallest gap |E_P − E_Q| is largest (#5684's rule), checked at the centre;
it is followed along the ladder by its H_eff eigenvalue order, and
refused where that order changes: at every displacement the state's
W^P = R_P R_Pᵀ must overlap the centre's, max_D tr(D W^P(s) D W^P(0)) =
max_D (R_P(s)·D R_P(0))², past ½, so R_P(s) is nearest R_P(0) of the
centre's eigenvectors; D runs over the roots' sign patterns, since each
run's CASSCF returns its CI vectors in a sign of its own, and H_eff's
off-diagonal row of a root flipped flips with it (#5941).

**A doublet** (#5224): the skew water cation of `qd_nevpt2_open_shell.
json`'s `h2o_skew_cation_sto3g_sa3` (the water's geometry), CAS(5,4) at
N_α = 3, N_β = 2 from the DF-ROHF, STO-3G, at one root, `doublet_sc` and
`doublet_pc`, and as a QD state of the SA-3 of its three lowest doublets
at equal weights, `qd_doublet_sc`. Every run's CASSCF is gated at a
minimum (#4157's, `open_shell_nevpt2_hessian_reference.minimum_gate`: the
coupled orbital-CI Hessian's least eigenvalue over 1e-4), the least
recorded. A triatomic is planar, so Cs: under SC its v is the seeded
direction's in-plane part, which keeps the symmetry, as the harness's
SC v (`total.rs`'s `in_plane`), so no perturber empty by symmetry is
populated along it (#5335).

Each is directional: `Σ_z E[x, y, z] v_z` along one seeded unit
direction v of all the atoms at once (DIRECTION_SEED, the same for every
case and recorded in the json for the total's test), a `3 n_atom`
square, symmetric by construction (each Hessian is symmetrized before it
is differenced).

Along v, `D(s) = (H(+s v) − H(−s v)) / 2s` at s = h, 2h and 4h (h of
the case, STEPS), and the reference is `R(h) = (4 D(h) − D(2h)) /
3`, whose truncation is the h⁴ term.

**The ratio check.** `D(s) = E + a s² + b s⁴ + …`, so
`(D(4h) − D(2h)) / (D(2h) − D(h))` is 4 while the h² term rules. The
case's ratio is that of the two differences' largest elements, and it
must lie within RATIO_WINDOW, 4 within a fifth, or the case is not smooth
and nothing is written.

**The bound** each case's json states, an element's error:

- *Truncation*: `|R(h) − R(2h)| / 15`, its largest element.
- *Rounding*: a Hessian error `ε` reaches `R(h)` as at most `1.5 ε / h`.
  `ε` is the Hessian's error at the run's tolerances, first order in the
  CASSCF's ‖g‖ and the NEVPT2 Lagrangian's Z-vector residual
  (`docs/nevpt2_cubic.md`, "The residuals"), measured: the centre's
  Hessian against one at tolerances TIGHT times tighter, scaled by the
  largest residual sum (‖g‖ plus the Z-vector's residual) of the runs
  the difference reads over the centre's own, and never under the
  measured difference itself; nor under the response tolerance's bound
  `2 max ‖z^y‖ τ` (`docs/casscf_hessian.md`, "The bound on the response
  tolerance"), ‖z^y‖ taken at `hessian.json`'s `max_lambda`, the CP
  columns' largest norm: where the CP and Z-vector solves stop within τ
  moves from run to run, and a single tight run does not sample it
  (`qd_equal_sc`'s two runs at one geometry differ by 1.8e-10, its
  `hvp` and `skeleton` parts by 5.7e-10 and 4.2e-10, against a measured
  ε of 8.5e-11; #5941).
- *Cross-check of ε*: the Hessians at ± TINY bohr along v, their
  difference less 2 TINY times the reference: two Hessians' errors and a
  third-order term under 1e-11, asserted under `2 ε`. Central, since
  SC's fourth derivative along v puts a one-sided step's second-order
  term at 5e-9, past 2 ε.
- *The kept span's repeatability*, under PC: at a QD state, fixed or
  dynamic weights (`docs/nevpt2_hessian.md`, "The bars"), a run's
  Hessian differs from another's by `η max_N |R_NP| Σ_M |R_MP| / kept_N`
  of the parts' largest element (the centre's `[hessian] terms`), η =
  ETA, kept_N ket N's least kept metric eigenvalue over its largest; at
  one root by `η / kept` of the Hessian's largest element
  (`docs/nevpt2_cubic.md`, "The bars": "under PC plus ε / kept of the
  largest element"; `doublet_pc`'s two runs at ± TINY read 8.8e-11 of
  noise against a measured ε of 3.8e-11 without it). It joins
  ε, the measured part apart, so it reaches R(h) as rounding and the
  cross-check reads it. At `qd_unequal_pc` the parts reach 610, the
  `hvp` and `skeleton` parts cancelling to a largest element of 1.1, and
  two runs at one geometry differ by 3.5e-9 to 8.3e-9, under the term's
  8.2e-8 (#5941).

**Each displaced solve is the centre's**: `[casscf] conv_tol_grad` met,
and under PC every class's smallest kept metric eigenvalue within a
factor KEPT_DRIFT of the centre's (a class with none, 0, stays so), so
no mode crosses the floor inside the ladder; under SC the ladder within
MIX_REACH of the centre's mixing step; at a QD state the state followed;
at a doublet the CASSCF at a minimum. The largest drift of E_CASSCF and
E_corr from the centre's is recorded, at a QD state the least overlap,
and at a doublet the least curvature.

**The guard.** `inputs.hash` is FNV-1a (64-bit) over this script's bytes,
then each case's orbital and aux basis files and its `xyz` and `config`
text, in that order, cases by name; `mcscf/gpu/tests/host/
nevpt2_cubic_reference_guard.rs` recomputes it. Each case also stores
the centre's Hessian, `hessian`, and its energies.

Run on a card holding its lock, the binary built release against that
backend's library, here CUDA's:

    cmake --preset cuda && cmake --build --preset cuda
    FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \\
        --target-dir target/cuda -p fb-steps --bin free-breakfast
    bash -c '. devtools/lib.sh && with_gpu_card cuda \\
        uv run --frozen --group tools python tools/emit/nevpt2_cubic_reference.py \\
        --binary target/cuda/release/free-breakfast'

writes `mcscf/gpu/tests/data/nevpt2_cubic/directional.json`, and per
case `directional_<case>.npy`, R(h), and `directional_<case>_differences.
npy`, D(h), D(2h) and D(4h) on its first axis. `--time` times one
Hessian of each case, prints a QD case's state by the rule, and writes
nothing. Hartree and bohr throughout.
"""

from __future__ import annotations

import os

# Before numpy loads its BLAS: one thread, the sums in one order.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import numpy  # noqa: E402
from casscf_cubic_reference import RATIO_WINDOW, moved  # noqa: E402
from casscf_nac_reference import FORMALDEHYDE_SKEW  # noqa: E402
from open_shell_nevpt2_hessian_reference import minimum_gate  # noqa: E402
from rhf_cubic_reference import ANGSTROM_PER_BOHR, backend, fnv1a64, git  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "nevpt2_cubic"
STEM = "directional"
COMMAND = (
    "bash -c '. devtools/lib.sh && with_gpu_card {backend} uv run --frozen "
    "--group tools python tools/emit/nevpt2_cubic_reference.py{binary}'"
)

# Bohr: `adjoint_xy_device.rs`'s SKEW_WATER, `steps/tests/data/runs/
# h2o_skew_ccpvdz.xyz` in Angstrom.
WATER_SKEW = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]
BASIS = ("cc-pvdz", "data/basis/cc-pVDZ.json")
AUX_BASIS = ("cc-pvdz-jkfit", "data/aux_basis/cc-pVDZ-JKFIT.json")
ACTIVE = [2, 3, 5, 6]
# The run's tolerances: the SCF's commutator, the CASSCF's |g| and every
# Z-vector's and CP column's residual, and how much tighter the centre's
# error is measured against.
SCF_TOLERANCE = 1e-10
GRADIENT_TOLERANCE = 1e-10
RESPONSE_TOLERANCE = 1e-10
TIGHT = 30.0
# The step h of each case (bohr; the points are ± h, ± 2h, ± 4h) and the
# cross-check's. SC's ladder stays within a twentieth of the centre's
# mixing step (MIX_REACH), past which SC's surface is another branch's
# (`docs/nevpt2_hessian.md`, "Where there is no Hessian"): the water's
# virtual pair 3.0e-3 Eh apart turns within t_mix = 1.36e-2 bohr, and its
# ratio is 1.9, 3.2 and 3.75 at 4h = 1.5, 0.24 and 0.12 t_mix, its
# truncation 1.4e-4 of a largest element 26.5 at the last. The
# formaldehyde's t_mix is 3.2e-2 at equal weights and 1.9e-2 at unequal,
# and its h is the least of the ladder 1e-4 · 2^k whose ratio settled: at
# h = 1e-4, 2e-4 and 4e-4 it is 1.39, 3.06 and 4.05 at equal weights (the
# differences' rounding, 1.5 ε / h, over their h² term), 3.90, 3.99 and
# 3.96 at unequal. At dynamic weights (t_mix 1.36e-2) it is 3.97 at
# 1e-4, 3.87 at 2e-4. The doublet's one root, whose virtual pair is far
# apart (t_mix 35 bohr), settles only at 8e-4 (3.52, 3.61 and 4.03 at
# 2e-4, 4e-4 and 8e-4), its QD state at 1e-4 (4.001; t_mix 72 bohr).
# PC, invariant to inactive rotations, has none: 5e-3 as the water's
# (3.98 at dynamic weights), the doublet's one root 2.5e-3 (4.00), so 4h
# stays under the 1e-2 bohr past which its SA-3 meets another minimum
# (`open_shell_nevpt2_hessian_reference.py`'s STEPS).
STEPS = {
    "pc": 5e-3,
    "sc": 1e-4,
    "qd_equal_pc": 5e-3,
    "qd_equal_sc": 4e-4,
    "qd_unequal_pc": 5e-3,
    "qd_unequal_sc": 2e-4,
    "qd_dynamic_pc": 5e-3,
    "qd_dynamic_sc": 1e-4,
    "doublet_pc": 2.5e-3,
    "doublet_sc": 8e-4,
    "qd_doublet_sc": 1e-4,
}
MIX_REACH = 1 / 20
TINY = 1e-6
DIRECTION_SEED = 0x5202_0001
# Under PC, how far a class's smallest kept eigenvalue may move along the
# ladder, as a factor either way.
KEPT_DRIFT = 2.0
# A QD state is followed while its W^P overlaps the centre's past this.
FOLLOW = 0.5
# The kept span's repeatability (`docs/nevpt2_hessian.md`, "The bars"):
# the GPU sums' order, a metric's rounding from one run to another.
ETA = 1e-15

# Each case's contraction, its molecule's atoms, orbital basis, charge
# and multiplicity lines and `[casscf]` lines, and at a QD state the
# weights (None: equal, or dynamic at `beta`) and the state.
WATER = {
    "atoms": WATER_SKEW,
    "basis": BASIS,
    "casscf": f"ncas = 4\nnelecas = 4\nactive = {ACTIVE!r}\n",
}
FORMALDEHYDE = {
    "atoms": FORMALDEHYDE_SKEW,
    "basis": BASIS,
    "casscf": "ncas = 3\nnelecas = 4\nnroots = 3\n",
}
# `qd_nevpt2_open_shell.json`'s `h2o_skew_cation_sto3g_sa3`, whose
# `atoms_bohr` are the skew water's.
CATION = {
    "atoms": WATER_SKEW,
    "basis": ("sto-3g", "data/basis/sto-3g.json"),
    "molecule": "charge = 1\nmultiplicity = 2\n",
    "casscf": "ncas = 4\nnelecas = 5\n",
    "doublet": True,
}
BETA = 3.0
STATES = {"equal": 2, "unequal": 2, "dynamic": 2, "doublet": 2}
WEIGHTS = {"equal": None, "unequal": [0.5, 0.3, 0.2], "dynamic": None}
CASES = (
    {c: {"contraction": c, **WATER} for c in ("pc", "sc")}
    | {
        f"qd_{w}_{c}": {
            "contraction": c,
            **FORMALDEHYDE,
            "weights": WEIGHTS[w],
            "state": STATES[w],
        }
        | ({"beta": BETA} if w == "dynamic" else {})
        for w in ("equal", "unequal", "dynamic")
        for c in ("pc", "sc")
    }
    | {f"doublet_{c}": {"contraction": c, **CATION} for c in ("pc", "sc")}
    | {
        "qd_doublet_sc": {
            "contraction": "sc",
            **CATION,
            "casscf": CATION["casscf"] + "nroots = 3\n",
            "weights": None,
            "state": STATES["doublet"],
        }
    }
)


def xyz_text(atoms: list[tuple[str, tuple[float, ...]]]) -> str:
    """The xyz document of `atoms` (bohr), in Angstrom, every digit kept."""
    lines = [str(len(atoms)), "nevpt2_cubic_reference.py"]
    for symbol, position in atoms:
        lines.append(
            " ".join([symbol, *(repr(c * ANGSTROM_PER_BOHR) for c in position)])
        )
    return "\n".join(lines) + "\n"


def config_text(case: dict, scale: float = 1.0) -> str:
    """The run's config less its request table, the tolerances divided by
    `scale`: the total's test appends `[cubic]`, this script `[hessian]`
    (with a QD state's `root`)."""
    weights = case.get("weights")
    beta = case.get("beta")
    qd = "state" in case
    return (
        'output = "fbf_output"\n\n'
        f'[molecule]\nxyz = "molecule.xyz"\n{case.get("molecule", "")}\n'
        f'[basis]\nname = "{case["basis"][0]}"\n\n'
        f'[eri]\naux_basis = "{AUX_BASIS[0]}"\nschwarz_threshold = 0.0\n\n'
        f"[scf]\ncommutator_tolerance = {SCF_TOLERANCE / scale!r}\n"
        f"energy_tolerance = {1e-12 / scale!r}\nmax_iterations = 200\n\n"
        f"[casscf]\n{case['casscf']}"
        + (f"weights = {weights!r}\n" if weights else "")
        + (f"dynamic_weights_beta = {beta!r}\n" if beta else "")
        + f"conv_tol = {1e-12 / scale!r}\n"
        f"conv_tol_grad = {GRADIENT_TOLERANCE / scale!r}\n"
        f"response_tolerance = {RESPONSE_TOLERANCE / scale!r}\n\n"
        f'[nevpt2]\ncontraction = "{case["contraction"]}"\n'
        + ("quasi_degenerate = true\n" if qd else "")
    )


def rule_state(eigenvalues: list[float]) -> int:
    """The QD state whose smallest gap |E_P − E_Q| is largest (#5684's)."""
    e = numpy.array(eigenvalues)
    gaps = numpy.abs(e[:, None] - e[None, :])
    numpy.fill_diagonal(gaps, numpy.inf)
    return int(numpy.argmax(gaps.min(axis=1)))


class Runner:
    """Runs the binary's NEVPT2 Hessian, keeping the largest residuals it
    saw at the production tolerances."""

    def __init__(self, binary: pathlib.Path, scratch: pathlib.Path) -> None:
        self.binary = binary
        self.scratch = scratch
        self.count = 0
        self.seconds = 0.0
        self.gradient = 0.0
        self.response = 0.0
        self.residual = 0.0
        self.curvature = numpy.inf
        self.card: str | None = None

    def hessian(
        self, case: dict, atoms: list, scale: float = 1.0, terms: bool = False
    ) -> tuple[numpy.ndarray, dict, float]:
        """The symmetrized Hessian at `atoms`, its `hessian.json` (with
        `terms`, its parts) and the residual sum; a run at the production
        tolerances joins the maxima."""
        run = self.scratch / f"run{self.count}"
        run.mkdir()
        (run / "molecule.xyz").write_text(xyz_text(atoms))
        config = run / "run.toml"
        root = f"root = {case['state']}\n" if "state" in case else ""
        root += "terms = true\n" if terms else ""
        config.write_text(config_text(case, scale) + f"\n[hessian]\n{root}")
        start = time.monotonic()
        done = subprocess.run(
            [str(self.binary), str(config)], capture_output=True, text=True
        )
        if done.returncode != 0:
            raise SystemExit(
                f"{config}: exit {done.returncode}\n{done.stdout}\n{done.stderr}"
            )
        self.seconds += time.monotonic() - start
        self.count += 1
        out = run / "fbf_output"
        # The runtime's name of the card the run used.
        self.card = json.loads((out / "timing.json").read_text())["cards"][0]
        h = numpy.load(out / "hessian.npy")
        casscf = json.loads((out / "casscf.json").read_text())
        gradient = casscf["gradient_norm"]
        record = json.loads((out / "hessian.json").read_text())
        record["gradient_norm"] = gradient
        record["casscf_energies"] = casscf["energies"]
        if case.get("doublet"):
            # Every run's CASSCF at a minimum, not a saddle (#4157).
            mo = numpy.load(out / "casscf_orbitals.npy")
            nroots = len(casscf["energies"])
            least = minimum_gate(str(run), {"atoms": atoms, "mo": mo}, nroots)
            self.curvature = min(self.curvature, least)
        if gradient > GRADIENT_TOLERANCE / scale:
            raise SystemExit(f"{config}: |g| {gradient:.3e} over its tolerance")
        response = record["residual"]
        residual = gradient + response
        if scale == 1.0:
            self.gradient = max(self.gradient, gradient)
            self.response = max(self.response, response)
            self.residual = max(self.residual, residual)
        for path in sorted(run.rglob("*"), reverse=True):
            path.rmdir() if path.is_dir() else path.unlink()
        run.rmdir()
        return 0.5 * (h + h.T), record, residual


def direction(case: dict) -> numpy.ndarray:
    """The seeded unit displacement of every case; under SC at the doublet
    its part in the plane of the three atoms, normalized."""
    atoms = case["atoms"]
    v = numpy.random.default_rng(DIRECTION_SEED).standard_normal(3 * len(atoms))
    if case.get("doublet") and case["contraction"] == "sc":
        r = numpy.array([p for _, p in atoms])
        normal = numpy.cross(r[1] - r[0], r[2] - r[0])
        normal /= numpy.linalg.norm(normal)
        v = (v.reshape(-1, 3) - numpy.outer(v.reshape(-1, 3) @ normal, normal)).ravel()
    return v / numpy.linalg.norm(v)


def follows(w: numpy.ndarray, w0: numpy.ndarray) -> float:
    """max_D tr(D W D W0) over the roots' sign patterns D, W and W0 rank-one
    projectors flattened: (R·D R0)² at R R0's best signs."""
    n = int(round(len(w) ** 0.5))
    w, w0 = w.reshape(n, n), w0.reshape(n, n)
    signs = (
        numpy.array([1, *bits]) for bits in itertools.product((1, -1), repeat=n - 1)
    )
    return max(float((numpy.outer(d, d) * w * w0).sum()) for d in signs)


def kept_repeatability(record: dict, top: float) -> float:
    """`η max_N |R_NP| Σ_M |R_MP| / kept_N` of `top`, at the record's state
    (`docs/nevpt2_hessian.md`, "The bars"); at one root, R = 1 and its
    kept, `η / kept` (`docs/nevpt2_cubic.md`, "The bars")."""
    if "w" not in record:
        return ETA / min(k for k in record["kept"] if k and k > 0) * top
    w = numpy.array(record["w"])
    r = numpy.sqrt(numpy.abs(numpy.diag(w.reshape(int(len(w) ** 0.5), -1))))
    kept = numpy.array(
        [min(k for k in ket if k and k > 0) for ket in record["ket_kept"]]
    )
    return ETA * float((r / kept).max()) * float(r.sum()) * top


def reference(runner: Runner, name: str) -> tuple[dict, numpy.ndarray]:
    """One case's json entry and its three differences."""
    case = CASES[name]
    contraction, atoms = case["contraction"], case["atoms"]
    v = direction(case)
    h = STEPS[name]
    centre, record, r_centre = runner.hessian(case, atoms, terms=True)
    if contraction == "sc":
        t_mix = record["mix_step"]
        assert t_mix is None or 4 * h <= MIX_REACH * t_mix, f"{name}: t_mix {t_mix}"
    if "state" in case:
        rule = rule_state(record["eigenvalues"])
        assert rule == case["state"], f"{name}: the rule's state is {rule}"
        w_centre = numpy.array(record["w"])
    energies = numpy.array([record["e_casscf"], record["e_corr"]])
    tight, _, _ = runner.hessian(case, atoms, TIGHT)
    drift = 0.0
    follow = 1.0

    def displaced(s: float) -> numpy.ndarray:
        nonlocal drift, follow
        hess, r, _ = runner.hessian(case, moved(atoms, s * v))
        e = numpy.array([r["e_casscf"], r["e_corr"]])
        drift = max(drift, float(numpy.abs(e - energies).max()))
        if contraction == "pc":
            # A class with no kept mode reports 0, and stays empty.
            kept, at = numpy.array(r["kept"]), numpy.array(record["kept"])
            ratio = numpy.where(at > 0, kept / numpy.where(at > 0, at, 1), 1)
            assert numpy.all((kept > 0) == (at > 0)), f"{name}: kept {kept}"
            assert numpy.all((1 / KEPT_DRIFT < ratio) & (ratio < KEPT_DRIFT)), (
                f"{name}: kept {kept} against {at} at {s}"
            )
        if "state" in case:
            overlap = follows(numpy.array(r["w"]), w_centre)
            assert overlap > FOLLOW, f"{name}: state order changed at {s}: {overlap}"
            follow = min(follow, overlap)
        return hess

    d = numpy.array(
        [(displaced(s) - displaced(-s)) / (2.0 * s) for s in (h, 2 * h, 4 * h)]
    )
    r1 = (4.0 * d[0] - d[1]) / 3.0
    r2 = (4.0 * d[1] - d[2]) / 3.0
    ratio = float(numpy.abs(d[2] - d[1]).max() / numpy.abs(d[1] - d[0]).max())
    assert RATIO_WINDOW[0] < ratio < RATIO_WINDOW[1], f"{name}: ratio {ratio}"
    truncation = float(numpy.abs(r1 - r2).max()) / 15.0
    # The centre's error to first order in its residuals, scaled to the
    # largest of the runs the difference reads.
    measured = float(numpy.abs(centre - tight).max())
    # Never under the response tolerance's own bound, 2 max ‖z^y‖ τ
    # (`docs/casscf_hessian.md`, "The bound on the response tolerance"),
    # ‖z^y‖ taken at the CP columns' largest norm: where the solves stop
    # within τ differs run to run, which one tight run cannot sample.
    tolerance = 2.0 * record["max_lambda"] * RESPONSE_TOLERANCE
    epsilon = max(measured * max(1.0, runner.residual / r_centre), tolerance)
    # Under PC, the kept span's repeatability: at a QD state of the parts'
    # largest element, at one root of the Hessian's.
    pc = contraction == "pc"
    parts = max(
        numpy.abs(numpy.array(p, dtype=float)).max() for p in record["terms"].values()
    )
    top = float(parts) if "state" in case else float(numpy.abs(centre).max())
    kept = kept_repeatability(record, top) if pc else 0.0
    epsilon += kept
    rounding = 1.5 * epsilon / h
    plus, _, _ = runner.hessian(case, moved(atoms, TINY * v))
    minus, _, _ = runner.hessian(case, moved(atoms, -TINY * v))
    noise = float(numpy.abs(plus - minus - 2.0 * TINY * r1).max())
    assert noise <= 2.0 * epsilon, f"{name}: noise {noise:.3e}, ε {epsilon:.3e}"
    entry = {
        "atoms": [[s, list(p)] for s, p in atoms],
        "basis": case["basis"][0],
        "aux_basis": AUX_BASIS[0],
        "contraction": contraction,
        "xyz": xyz_text(atoms),
        "config": config_text(case),
        "h": h,
        "seed": DIRECTION_SEED,
        "direction": v.tolist(),
        "e_casscf": record["e_casscf"],
        "e_corr": record["e_corr"],
        "energy_drift": drift,
        "min_inactive_gap": record["min_inactive_gap"],
        "max_zc": record["max_zc"],
        "hessian": centre.tolist(),
        "max_abs": float(numpy.abs(r1).max()),
        "ratio": ratio,
        "ratio_window": list(RATIO_WINDOW),
        "truncation": truncation,
        "epsilon": epsilon,
        "epsilon_measured": measured,
        "epsilon_tolerance": tolerance,
        "max_lambda": record["max_lambda"],
        "epsilon_cross_check": noise,
        "residual_centre": r_centre,
        "rounding": rounding,
        "bound": truncation + rounding,
        "parts_max": float(parts),
    }
    if pc:
        entry["kept_repeatability"] = kept
    if contraction == "pc":
        for key in ("pc_floor", "kept", "lift_step"):
            entry[key] = record[key]
    else:
        entry["mix_step"] = record["mix_step"]
    if "beta" in case:
        entry["dynamic_weights_beta"] = case["beta"]
        entry["weights"] = record["weights"]
    elif "state" in case:
        entry["weights"] = case["weights"] or [1 / 3] * 3
    if "state" in case:
        entry["casscf_energies"] = record["casscf_energies"]
        for key in ("state", "eigenvalues", "w", "rho", "gaps", "term_ii_share"):
            entry[key] = record[key]
        entry["follow"] = follow
    return entry, d


def inputs_hash(cases: dict) -> tuple[list[str], str]:
    """The files the hash reads and the hash, the guard test's order."""
    files = [str(pathlib.Path(__file__).resolve().relative_to(ROOT))]
    chunks = [(ROOT / files[0]).read_bytes()]
    for name in sorted(cases):
        for path in (CASES[name]["basis"][1], AUX_BASIS[1]):
            files.append(path)
            chunks.append((ROOT / path).read_bytes())
        chunks.append(cases[name]["xyz"].encode())
        chunks.append(cases[name]["config"].encode())
    return files, fnv1a64(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--binary", type=pathlib.Path, default=ROOT / "target/release/free-breakfast"
    )
    parser.add_argument(
        "--time",
        action="store_true",
        help="time one Hessian of each case and write nothing",
    )
    args = parser.parse_args()
    out: dict = {"cases": {}}
    card = None
    arrays = {}
    total = 0.0
    with tempfile.TemporaryDirectory(prefix="nevpt2_cubic_") as scratch:
        for name in sorted(CASES):
            runner = Runner(args.binary, pathlib.Path(scratch))
            if args.time:
                _, record, _ = runner.hessian(CASES[name], CASES[name]["atoms"])
                state = (
                    f", the rule's state {rule_state(record['eigenvalues'])}"
                    if "state" in CASES[name]
                    else ""
                )
                print(f"{name}: one Hessian {runner.seconds:.1f} s{state}", flush=True)
                continue
            entry, d = reference(runner, name)
            entry["hessians"] = runner.count
            entry["seconds"] = round(runner.seconds, 1)
            entry["gradient_norm"] = runner.gradient
            if CASES[name].get("doublet"):
                entry["curvature"] = runner.curvature
            entry["response_residual"] = runner.response
            card = runner.card
            total += runner.seconds
            out["cases"][name] = entry
            arrays[name] = d
            print(
                f"{name}: {runner.count} Hessians, {runner.seconds:.0f} s, "
                f"ratio {entry['ratio']:.3f}, bound {entry['bound']:.3e} "
                f"(truncation {entry['truncation']:.3e}, rounding "
                f"{entry['rounding']:.3e}), max |R| {entry['max_abs']:.3f}",
                flush=True,
            )
    if args.time:
        return
    DATA.mkdir(exist_ok=True)
    for name, d in arrays.items():
        numpy.save(DATA / f"{STEM}_{name}.npy", (4.0 * d[0] - d[1]) / 3.0)
        numpy.save(DATA / f"{STEM}_{name}_differences.npy", d)
    files, digest = inputs_hash(out["cases"])
    out["inputs"] = {"files": files, "hash": digest}
    out["provenance"] = {
        "command": COMMAND.format(
            backend=backend(card),
            binary=""
            if args.binary == parser.get_default("binary")
            else f" --binary {args.binary.resolve().relative_to(ROOT)}",
        ),
        "card": card,
        "revision": git("rev-parse", "--short=12", "HEAD"),
        "seconds": round(total, 1),
    }
    (DATA / f"{STEM}.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
