#!/usr/bin/env python3
"""Write the NEVPT2 gradient's and coupling's references that are
differences of this tree's own energy (docs/nevpt2_gradient.md): per case
(`CASES`, `--case`) one file under mcscf/gpu/tests/data/,

- `dw` (the default; #3310): `dw_qd_nevpt2/dw_qd_nevpt2.json`, the
  dynamically weighted QD-NEVPT2's. The skew H2CO SA-3 of
  `qd_nevpt2.json`'s `h2co_skew_ccpvdz_sa3_dw` (its `atoms_bohr`),
  CAS(4,3), cc-pVDZ over cc-pVDZ-JKFIT, `[casscf] dynamic_weights_beta`
  under `[nevpt2] quasi_degenerate = true`, at beta = 3 and 10 Eh^-1.
- `open_shell` (#3761): `nevpt2_gradient_open_shell/
  nevpt2_gradient_open_shell.json`, an open-shell doublet's. The skew
  water cation of `qd_nevpt2_open_shell.json`'s `h2o_skew_cation_sto3g_sa3`
  (its `atoms_bohr`), CAS(5,4) at N_alpha = 3, N_beta = 2 from the DF-ROHF,
  STO-3G over cc-pVDZ-JKFIT: state-specific over one root (`ss`), and QD
  over the golden's SA-3 of the three lowest doublets at equal weights
  (`qd`). A triatomic is planar, so its roots are A' or A'': the lowest
  two doublets are of different ones, H_eff_01 vanishes, and a QD over
  them alone would difference two state-specific energies; the third
  root shares the second's, and their coupling is ~2e-3 Eh. The binary
  refuses `[gradient]` beside an open-shell `[nevpt2]` until #3335; this
  tool runs the energy alone.
- `frozen_core` (#3794): `qd_nevpt2_gradient/
  h2co_skew_ccpvdz_sa3_frozen_core.json`, the QD-NEVPT2's with a frozen
  core. The skew H2CO SA-3 of `qd_nevpt2.json`'s `h2co_skew_ccpvdz_sa3`
  (its `atoms_bohr`), CAS(4,3), cc-pVDZ over cc-pVDZ-JKFIT, three roots
  at equal weights under `[nevpt2] quasi_degenerate = true` and
  `frozen_core = true`, the C and O 1s frozen; R0's QD energies are
  `qd_nevpt2_frozen_core.json`'s at that count (`auto`).
- `uniform`, `uniform_open_shell`, `uniform_psb3` (#4870):
  `qd_nevpt2_uniform_gradient/<molecule>.json`, the uniform PC-QD-NEVPT2's
  (`[nevpt2] perturbers = "uniform"`, docs/nevpt2.md "The uniform
  perturber space"), the physical points the uniform gradient and coupling
  are checked at. `uniform`: the skew H2CO SA-3 as above at equal weights
  (`equal`), at beta = 3 (`beta3`) and with the C and O 1s frozen
  (`frozen`); `uniform_open_shell`: the skew water cation's SA-3 as above
  (`qd`); `uniform_psb3`: PSB3 at its CASSCF S1/S0 intersection
  (`experimental/invariant_nevpt2/systems/psb3_meci/meci.xyz`, charge +1,
  CAS(6,6) SA-3 at equal weights, cc-pVDZ over cc-pVDZ-JKFIT; its
  CASSCF gap ~3e-7 Eh), `gradient` alone. The uniform space is PC's, so
  each point is one PC run, no SC.

**The runs.** The `free-breakfast` binary at R0 and at R0 + k h d, k = -4,
-2, -1, 1, 2, 4, unscreened (`[eri] schwarz_threshold = 0`, so no shell
pair enters or leaves between points), the CASSCF converged to
||g|| < 1e-10 (`CONV_TOL_GRAD`; PSB3's 5e-10, `PSB3_TOL_GRAD`, past which
its CI solve stalls beside the degenerate pair). Each point runs the chain once with SC,
then once more with PC over the first run's SCF and CASSCF (`[scf] load`
and `[casscf] load`): SC and PC share the CASSCF. A displaced run starts
from its own SCF, the frontier orbitals active, as R0's does; the matching
guard below catches a different space.

**The direction** d is a seeded random unit displacement of all the atoms
(`SEED`) with the rigid motions projected out (the three translations and
the three rotations about the centroid), so it moves no energy by
translation or rotation alone.

**Matching and signs.** At each point the CASSCF roots are matched to
R0's by the CI overlaps S_IJ = <I(R0)|J(R)> (`casscf_nac_reference`'s
`ci_overlap`, over the mixed AO overlap, the binary's orbitals and CI put
in PySCF's AO order): the tool refuses a point where |S_II| < `MATCH`
(a root swapped), and phases each root J by the sign of S_JJ. Under QD,
H_eff is carried into those phases (D H_eff D), its eigenvectors with it,
and each eigenvector K is signed and matched to R0's by R_K(R0) . R_K(R),
refused under `MATCH` (an H_eff state swapped). PC's dropped counts of
each root's classes must equal R0's at every point (a rank change); under
the uniform space they are the union solve's.

**At a degeneracy** (`uniform_psb3`) the CASSCF roots turn freely within
the degenerate pair between points, so they are not matched: the uniform
energies are invariant to that turn and need no root match. There the
QD states are matched over the span, by M_KK = R_K(R0)^T S R_K(R), refused
under `MATCH`; H_eff is carried into R0's roots as S H_eff S^T (its
eigenvalues and first derivative unmoved: S's departure from orthogonal is
second order in the step), so the Hellmann-Feynman check holds there too;
and no coupling is written, its frame being R0's roots. Under the uniform
space elsewhere the roots are matched as above and the QD states by the
same M_KK.

**What is differenced**, along s = k h, by the five-point central
difference at h (k = -2, -1, 1, 2), beside it the three-point one at h and
the five-point one at 2h (k = -4, -2, 2, 4):

- `gradient`: each state's energy, so d . grad E_K: the root's total
  (reference plus correction) state-specific, each QD state's E_K under
  QD, and beside it then R_K^T (d . grad H_eff) R_K, the Hellmann-Feynman
  form of the same number, checked within `ERROR_BAR`.
- Under QD, `heff_coupling`: d . h_PQ = R_P^T (d . grad H_eff) R_Q at
  R0's R, for P < Q, the coupling's numerator (H_eff is symmetric, so
  h_PQ = h_QP), as `cpp-final:tools/qd_nevpt2_gradient`'s `--coupling`
  takes it.
- Under QD, `overlap_coupling`: d . (d^NEV + d^CAS)_PQ, the difference of
  the zeroth-order states' overlaps M_PQ(s) = R_P(R0)^T S(s) R_Q(s), for
  every ordered pair P != Q: R_P^T (d S) R_Q is d^CAS and R_P^T d R_Q is
  d^NEV. Checked antisymmetric within `ERROR_BAR`.

d^PT2 has no difference oracle without a brute-force first-order wave
function: no d^PT2 is written (`brute_force_pt2: null`).

**Error estimates.** Each value's estimate is |five-point at h -
five-point at 2h|, sixteen times the h^4 truncation it bounds, plus
NOISE / h, the energies', H_eff's and overlaps' 1e-10 over the step, as
`cpp-final:tools/qd_nevpt2_gradient`'s `richardson` takes it; the tool
refuses to write one over `ERROR_BAR` (hartree/bohr, bohr^-1): a larger
one means a displaced run did not converge. The three-point value is
recorded beside it, not used in it: the H2CO's SC overlap coupling of
states 0 and 1 at beta = 10 has a third derivative near 80 bohr^-3 (SC's
H_eff_01, ~3e-5 Eh, curves over 1e-3 bohr), so |five - three| is 3.5e-6
at h = 5e-4 and cannot fall under 1e-6 at any step before NOISE / h
rises over it, though its five-point values at 5e-4 and 1e-3 agree to
2.5e-6, 1.6e-7 of truncation. The step is 2.5e-4 bohr, not 5e-3: that
coupling's five-point values at 5e-4 and 1e-3 already part by 2.5e-6, so
at 5e-3 and 1e-2 the estimate would be far past its bar. At 2.5e-4 the
truncation term is a few 1e-7 at most and the noise floor 4e-7. The runs
take seconds, so the stencil is never cut.

**At R0** the weights and SC's and PC's QD energies are checked against
the golden's within `GOLDEN`: the H2CO's at beta = 3 (beta = 10 has no
golden), the water cation's SA-3 (its SS has none), the frozen-core
H2CO's (its QD energies the frozen-core golden's, `GOLDEN_ENERGIES`).
Under the uniform space the weights are the same goldens', and the QD
energies `qd_nevpt2_uniform/qd_nevpt2_uniform.json`'s where it has the
case (`UNIFORM_GOLDEN`): the H2CO at equal weights and beta = 3, the
water cation; the frozen core and PSB3 have none.

Run on one card holding its locks (CUDA for the sets; the fixed point on
either backend), the binary built release:

    cmake --preset cuda && cmake --build --preset cuda
    cargo build --release --locked -p fb-steps --bin free-breakfast
    OMP_NUM_THREADS=6 uv run --frozen --group tools python \\
        tools/emit/dw_qd_nevpt2_derivative_reference.py \\
        [--case <case> | --fixed-point]

**The fixed point** (`--fixed-point`, the `dw` case alone; #4397):
`dw_qd_nevpt2/dw_qd_nevpt2_fixed_point.json` and the arrays beside it,
R0's converged CASSCF at beta = 3 from one SC run as above, so that a
test reads the CASSCF the references were differenced around rather than
converging it again: its orbitals C, n_ao x n_mo in the tree's AO order
(`casscf_orbitals.npy`), and its roots, a CI vector of the full
determinant space a column (`casscf_ci.npy`), each '<f8' Fortran-order,
beside the energies, weights, ||g|| and the core and active counts. The
row's own check: R0's CASSCF energies are `dw_qd_nevpt2.json`'s at
beta = 3 within `FIXED` (the ||g|| < 1e-10 convergence moves an energy
second order in it, so two cards' runs agree far inside it), and its
orbitals and CI against themselves the identity within `SELF`.

`--time` times one displaced point (SC and PC) and writes nothing;
`--runs DIR` keeps each run's output there and reuses one already there,
so a set can be run a variant at a time (`--variant`) and assembled after.
Re-run it to regenerate; the files are never hand-edited.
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
from casscf_reference import molecule_reference, tree_rows  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
MRPT = ROOT / "mrpt" / "gpu" / "tests" / "data"


def under(relative: str) -> pathlib.Path:
    """A case's `out` under the `tests/data` that holds its directory:
    fb-mrpt's, else fb-mcscf's (`dw_qd_nevpt2/`, which its cases read too)."""
    home = MRPT if (MRPT / relative.split("/")[0]).is_dir() else DATA
    return home / relative


COMMAND = (
    "OMP_NUM_THREADS=6 uv run --frozen --group tools python "
    "tools/emit/dw_qd_nevpt2_derivative_reference.py"
)
# Angstrom per bohr, CODATA 2018: the inverse of fb_core::constants'
# BOHR_PER_ANGSTROM, which the xyz reader multiplies by.
ANGSTROM_PER_BOHR = 0.529177210903

# The CASSCF's ||g|| and |dE| at convergence; PSB3's ||g||, where the CI
# solve's residual, scaled to it, stalls near 5e-12 beside the degenerate
# pair and 1e-10's 2.5e-12 is not reached.
CONV_TOL_GRAD = 1e-10
PSB3_TOL_GRAD = 5e-10
CONV_TOL = 1e-12
# The `[nevpt2]` line of the uniform perturber space.
UNIFORM = 'perturbers = "uniform"\n'
# Per case: its file, the golden whose `atoms_bohr` are R0 (or none, and
# R0 the `xyz`'s), the molecule's charge and multiplicity, the basis (its
# config name and this tree's file), the active space, and its variants:
# each one's head in the file, its directory under `--runs`, its roots,
# its `[casscf]` lines beyond the space's and its `[nevpt2]` lines beyond
# the contraction (none where absent), whether it is QD, and whether R0 is
# the golden's (under the uniform space, the golden case's name, or none);
# under the uniform space `uniform`, and `degenerate` where the CASSCF
# roots are degenerate at R0 and are not matched.
CASES = {
    "dw": {
        "out": "dw_qd_nevpt2/dw_qd_nevpt2.json",
        "golden": ("qd_nevpt2/qd_nevpt2.json", "h2co_skew_ccpvdz_sa3_dw"),
        "charge": 0,
        "multiplicity": 1,
        "basis": ("cc-pvdz", "cc-pVDZ.json"),
        "aux_basis": "cc-pvdz-jkfit",
        "ncas": 3,
        "nelecas": 4,
        "variants": [
            {
                "head": {"beta": beta},
                "dir": f"beta{beta:g}",
                "nroots": 3,
                "casscf": f"dynamic_weights_beta = {beta!r}\n",
                "qd": True,
                "golden": beta == 3.0,
            }
            for beta in (3.0, 10.0)
        ],
    },
    "open_shell": {
        "out": "nevpt2_gradient_open_shell/nevpt2_gradient_open_shell.json",
        "golden": ("qd_nevpt2/qd_nevpt2_open_shell.json", "h2o_skew_cation_sto3g_sa3"),
        "charge": 1,
        "multiplicity": 2,
        "basis": ("sto-3g", "sto-3g.json"),
        "aux_basis": "cc-pvdz-jkfit",
        "ncas": 4,
        "nelecas": 5,
        "variants": [
            {
                "head": {"variant": name, "nroots": nroots},
                "dir": name,
                "nroots": nroots,
                "casscf": "",
                "qd": nroots > 1,
                "golden": nroots > 1,
            }
            for name, nroots in (("ss", 1), ("qd", 3))
        ],
    },
    "frozen_core": {
        "out": "qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3_frozen_core.json",
        "golden": ("qd_nevpt2/qd_nevpt2.json", "h2co_skew_ccpvdz_sa3"),
        "charge": 0,
        "multiplicity": 1,
        "basis": ("cc-pvdz", "cc-pVDZ.json"),
        "aux_basis": "cc-pvdz-jkfit",
        "ncas": 3,
        "nelecas": 4,
        "variants": [
            {
                "head": {"frozen_core": True, "n_frozen": 2},
                "dir": "frozen",
                "nroots": 3,
                "casscf": "",
                "nevpt2": "frozen_core = true\n",
                "qd": True,
                "golden": True,
            }
        ],
    },
    "uniform": {
        "out": "qd_nevpt2_uniform_gradient/h2co_skew_ccpvdz_sa3.json",
        "golden": ("qd_nevpt2/qd_nevpt2.json", "h2co_skew_ccpvdz_sa3"),
        "charge": 0,
        "multiplicity": 1,
        "basis": ("cc-pvdz", "cc-pVDZ.json"),
        "aux_basis": "cc-pvdz-jkfit",
        "ncas": 3,
        "nelecas": 4,
        "variants": [
            {
                "head": head,
                "dir": name,
                "nroots": 3,
                "casscf": casscf,
                "nevpt2": UNIFORM + nevpt2,
                "qd": True,
                "uniform": True,
                "golden": golden,
            }
            for name, head, casscf, nevpt2, golden in (
                ("equal", {"variant": "equal"}, "", "", "h2co_skew_ccpvdz_sa3"),
                (
                    "beta3",
                    {"variant": "beta3", "beta": 3.0},
                    "dynamic_weights_beta = 3.0\n",
                    "",
                    "h2co_skew_ccpvdz_sa3_dw",
                ),
                (
                    "frozen",
                    {"variant": "frozen", "frozen_core": True, "n_frozen": 2},
                    "",
                    "frozen_core = true\n",
                    None,
                ),
            )
        ],
    },
    "uniform_open_shell": {
        "out": "qd_nevpt2_uniform_gradient/h2o_skew_cation_sto3g_sa3.json",
        "golden": ("qd_nevpt2/qd_nevpt2_open_shell.json", "h2o_skew_cation_sto3g_sa3"),
        "charge": 1,
        "multiplicity": 2,
        "basis": ("sto-3g", "sto-3g.json"),
        "aux_basis": "cc-pvdz-jkfit",
        "ncas": 4,
        "nelecas": 5,
        "variants": [
            {
                "head": {"variant": "qd", "nroots": 3},
                "dir": "qd",
                "nroots": 3,
                "casscf": "",
                "nevpt2": UNIFORM,
                "qd": True,
                "uniform": True,
                "golden": "h2o_skew_cation_sto3g_sa3",
            }
        ],
    },
    "uniform_psb3": {
        "out": "qd_nevpt2_uniform_gradient/psb3_meci_ccpvdz_sa3.json",
        # No golden: R0 is the xyz's, in Angstrom.
        "golden": None,
        "molecule": "psb3_meci_ccpvdz_sa3",
        "xyz": "experimental/invariant_nevpt2/systems/psb3_meci/meci.xyz",
        "charge": 1,
        "multiplicity": 1,
        "basis": ("cc-pvdz", "cc-pVDZ.json"),
        "aux_basis": "cc-pvdz-jkfit",
        "ncas": 6,
        "nelecas": 6,
        "conv_tol_grad": PSB3_TOL_GRAD,
        "variants": [
            {
                "head": {"variant": "equal"},
                "dir": "equal",
                "nroots": 3,
                "casscf": "",
                "nevpt2": UNIFORM,
                "qd": True,
                "uniform": True,
                "degenerate": True,
                "golden": None,
            }
        ],
    },
}
# A case whose R0 QD energies are checked against another file's than its
# golden's: the file and its variant's `frozen_core`, whose SC and PC
# `eigenvalues` stand in for the golden's. `true` freezes the H2CO's C and
# O 1s, the file's `auto`.
GOLDEN_ENERGIES = {
    "frozen_core": ("qd_nevpt2_gradient/qd_nevpt2_frozen_core.json", "auto"),
}
# The uniform QD energies' golden: its `eigenvalues` per case by name.
UNIFORM_GOLDEN = "qd_nevpt2_uniform/qd_nevpt2_uniform.json"
# The direction's seed, the step (bohr) and the stencil's points.
SEED = 3310
STEP = 2.5e-4
POINTS = (-4, -2, -1, 1, 2, 4)
# The energies', H_eff's and overlaps' error, and the most a recorded
# estimate may be.
NOISE = 1e-10
ERROR_BAR = 1e-6
# The least |overlap| of a matched root or QD state with its own at R0.
MATCH = 0.99
# R0's weights and QD energies against the golden's.
GOLDEN = 1e-7
# The tree's orbitals and CI at R0 against themselves: C^T S C and the CI
# overlaps are the identity.
SELF = 1e-8
# The fixed point's file, its beta, and its CASSCF energies against the
# reference's at that beta (hartree).
FIXED_POINT = "dw_qd_nevpt2/dw_qd_nevpt2_fixed_point.json"
FIXED_BETA = 3.0
FIXED = 1e-8


def spins(case: dict) -> tuple[int, int]:
    """The active space's (N_alpha, N_beta): M_S = S."""
    n, unpaired = case["nelecas"], case["multiplicity"] - 1
    return (n + unpaired) // 2, (n - unpaired) // 2


def rigid_free_direction(atoms: list) -> numpy.ndarray:
    """The seeded random unit displacement, n_atom x 3, translations and
    rotations about the centroid projected out."""
    coords = numpy.array([r for _, r in atoms], dtype=float)
    n = coords.size
    d = numpy.random.default_rng(SEED).standard_normal(n)
    centred = coords - coords.mean(axis=0)
    rigid = []
    for axis in numpy.eye(3):
        rigid.append(numpy.tile(axis, len(atoms)))
        rigid.append(numpy.cross(axis, centred).ravel())
    q, _ = numpy.linalg.qr(numpy.array(rigid).T)
    d -= q @ (q.T @ d)
    return (d / numpy.linalg.norm(d)).reshape(-1, 3)


def xyz_text(atoms: list) -> str:
    """The xyz document of `atoms` (bohr), in Angstrom, every digit kept."""
    lines = [str(len(atoms)), "dw_qd_nevpt2_derivative_reference.py"]
    for symbol, position in atoms:
        lines.append(
            " ".join([symbol, *(repr(c * ANGSTROM_PER_BOHR) for c in position)])
        )
    return "\n".join(lines) + "\n"


def contractions(variant: dict) -> tuple[str, ...]:
    """The contractions a point runs: the uniform space is PC's alone."""
    return ("pc",) if variant.get("uniform") else ("sc", "pc")


def config_text(case: dict, variant: dict, contraction: str) -> str:
    """A point's config: SC runs the chain, PC loads SC's SCF and CASSCF
    from `../sc/fbf_output`; under the uniform space PC runs it alone."""
    pc = contraction == "pc" and not variant.get("uniform")
    load = "load = true\n" if pc else ""
    head = 'input = "../sc/fbf_output"\n' if pc else ""
    spin = (
        f"charge = {case['charge']}\nmultiplicity = {case['multiplicity']}\n"
        if case["charge"] or case["multiplicity"] > 1
        else ""
    )
    qd = "true" if variant["qd"] else "false"
    return (
        f'{head}output = "fbf_output"\n\n'
        f'[molecule]\nxyz = "molecule.xyz"\n{spin}\n'
        f'[basis]\nname = "{case["basis"][0]}"\n\n'
        f'[eri]\naux_basis = "{case["aux_basis"]}"\nschwarz_threshold = 0.0\n\n'
        f"[scf]\n{load}commutator_tolerance = 1e-10\nenergy_tolerance = 1e-12\n\n"
        f"[casscf]\n{load}ncas = {case['ncas']}\nnelecas = {case['nelecas']}\n"
        f"nroots = {variant['nroots']}\n{variant['casscf']}conv_tol = {CONV_TOL!r}\n"
        f"conv_tol_grad = {case.get('conv_tol_grad', CONV_TOL_GRAD)!r}\n"
        f"max_cycle = 200\n\n"
        f'[nevpt2]\nquasi_degenerate = {qd}\ncontraction = "{contraction}"\n'
        f"{variant.get('nevpt2', '')}"
    )


def moved(atoms: list, step: numpy.ndarray) -> list:
    """`atoms` moved by `step` (bohr, n_atom x 3)."""
    return [
        (symbol, tuple(float(c) for c in numpy.add(position, step[a])))
        for a, (symbol, position) in enumerate(atoms)
    ]


def backend(card: str) -> str:
    """The backend that ran on `card`, the runtime's name of it (the run's
    `timing.json` `cards[0]`): CUDA's runtime names an NVIDIA card, and the
    tree's HIP build (ROCm) an AMD one (#4363)."""
    for vendor, name in (("NVIDIA", "CUDA"), ("AMD", "HIP")):
        if vendor in card:
            return name
    raise SystemExit(f"no backend of the tree runs on {card!r}")


class Runner:
    """Runs the binary at a point, SC then PC, keeping each run's output
    under `runs` and reusing one already there."""

    def __init__(self, binary: pathlib.Path, runs: pathlib.Path, case: dict) -> None:
        self.binary = binary
        self.runs = runs
        self.case = case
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

    def run(self, where: pathlib.Path, atoms: list, variant: dict, contraction: str):
        out = where / contraction / "fbf_output"
        if (out / "nevpt2.json").is_file():
            return self.saw(out)
        (where / contraction).mkdir(parents=True, exist_ok=True)
        if out.exists():
            subprocess.run(["rm", "-rf", str(out)], check=True)
        (where / contraction / "molecule.xyz").write_text(xyz_text(atoms))
        config = where / contraction / "run.toml"
        config.write_text(config_text(self.case, variant, contraction))
        start = time.monotonic()
        done = subprocess.run(
            [str(self.binary), str(config)], capture_output=True, text=True, check=False
        )
        if done.returncode != 0:
            raise SystemExit(
                f"{config}: exit {done.returncode}\n{done.stdout}\n{done.stderr}"
            )
        self.seconds += time.monotonic() - start
        self.count += 1
        return self.saw(out)

    def point(self, variant: dict, k: int, atoms: list) -> dict:
        """The point's CASSCF and both contractions' results. State-specific,
        H_eff is the diagonal of the roots' totals and its vectors the
        identity, so one path serves both."""
        where = self.runs / f"h{STEP:g}" / variant["dir"] / f"k{k:+d}"
        outs = {c: self.run(where, atoms, variant, c) for c in contractions(variant)}
        first = next(iter(outs.values()))
        cas = json.loads((first / "casscf.json").read_text())
        point = {
            "atoms": atoms,
            "casscf": cas,
            "mo": numpy.load(first / "casscf_orbitals.npy"),
            "ci": numpy.load(first / "casscf_ci.npy"),
        }
        for name, out in outs.items():
            record = json.loads((out / "nevpt2.json").read_text())
            if variant["qd"]:
                qd = record["quasi_degenerate"]
                heff = numpy.array(qd["effective_hamiltonian"])
                energies = numpy.array(qd["energies"])
                # Row K is state K's components over the roots.
                vectors = numpy.array(qd["vectors"]).T
            else:
                energies = numpy.array([root["energy"] for root in record["roots"]])
                heff, vectors = numpy.diag(energies), numpy.eye(len(energies))
            point[name] = {
                "heff": heff,
                "energies": energies,
                "vectors": vectors,
                "dropped": [
                    [c.get("dropped") for c in root["classes"]]
                    for root in record["roots"]
                ],
            }
        pc_cas = json.loads((outs["pc"] / "casscf.json").read_text())
        assert pc_cas["energies"] == cas["energies"], "PC's CASSCF is not SC's"
        return point


def pyscf_molecule(case: dict, atoms: list, shells: dict) -> gto.Mole:
    """The molecule over `shells` (only its AO integrals are read, and they
    do not see the charge; it is given so an odd neutral count is not
    refused)."""
    return gto.M(
        atom=[[symbol, coord] for symbol, coord in atoms],
        unit="Bohr",
        basis=shells,
        charge=case["charge"],
        spin=case["multiplicity"] - 1,
        cart=False,
        verbose=0,
    )


def pyscf_orbitals(c: numpy.ndarray, order, norms) -> numpy.ndarray:
    """The tree's orbitals `c` in PySCF's AO order and normalization."""
    out = numpy.empty_like(c)
    out[order, :] = c * norms[:, None]
    return out


def ci_matrices(case: dict, ci: numpy.ndarray) -> list:
    """`casscf_ci.npy`'s columns as (alpha string, beta string) matrices."""
    shape = tuple(math.comb(case["ncas"], n) for n in spins(case))
    assert ci.shape[0] == shape[0] * shape[1]
    return [ci[:, r].reshape(shape) for r in range(ci.shape[1])]


def overlaps(case: dict, p0: dict, p: dict, ncore: int) -> numpy.ndarray:
    """<I(R0)|J(R)> over every root pair."""
    atoms = p0["atoms"]
    shells = pyscf_basis(case["basis"][1], {symbol for symbol, _ in atoms})
    mols = [pyscf_molecule(case, q["atoms"], shells) for q in (p0, p)]
    # For each of the tree's AOs its PySCF row and its contraction norm: a
    # tree AO is its PySCF one times the norm (`nac.tree_orbitals`).
    order = tree_rows(mols[0], atoms, shells)
    contraction_norms = molecule_reference().contraction_norms
    norms = numpy.array(
        [d for symbol, _ in atoms for d in contraction_norms(shells[symbol])]
    )
    mo0, mo = (pyscf_orbitals(q["mo"], order, norms) for q in (p0, p))
    ci0, ci = (ci_matrices(case, q["ci"]) for q in (p0, p))
    return nac.ci_overlap(
        mols[0], mo0, ci0, mols[1], mo, ci, ncore, case["ncas"], spins(case)
    )


def stencil(series: dict) -> tuple:
    """The five-point central difference of `series` (keyed by k) at h,
    the three-point one at h, the five-point one at 2h, and the error
    estimate."""
    five = (series[-2] - 8 * series[-1] + 8 * series[1] - series[2]) / (12 * STEP)
    three = (series[1] - series[-1]) / (2 * STEP)
    coarse = (series[-4] - 8 * series[-2] + 8 * series[2] - series[4]) / (24 * STEP)
    return five, three, coarse, numpy.abs(five - coarse) + NOISE / STEP


def record(five, three, coarse, estimate, **keys) -> dict:
    return {
        **keys,
        "directional": float(five),
        "three_point": float(three),
        "five_point_2h": float(coarse),
        "error_estimate": float(estimate),
    }


def matched(
    case: dict, variant: dict, p0: dict, p: dict, ncore: int, name: str
) -> dict:
    """The point's overlaps, H_eff and QD vectors in R0's phases (at a
    degeneracy, carried into R0's roots by S), a swap refused."""
    s = overlaps(case, p0, p, ncore)
    diagonal = numpy.diag(s)
    if variant.get("degenerate"):
        carry = s
        out = {"s": s, "match": None}
    else:
        assert numpy.abs(diagonal).min() > MATCH, f"{name}: a root swapped: {diagonal}"
        sign = numpy.sign(diagonal)
        carry = numpy.diag(sign)
        out = {"s": s * sign[None, :], "match": float(numpy.abs(diagonal).min())}
    for c in contractions(variant):
        heff = carry @ p[c]["heff"] @ carry.T
        vectors = carry @ p[c]["vectors"]
        # Under the uniform space a state is matched over the span, by
        # M_KK = R_K(R0)^T S R_K(R).
        span = s @ p[c]["vectors"] if variant.get("uniform") else vectors
        dots = numpy.einsum("ik,ik->k", p0[c]["vectors"], span)
        assert numpy.abs(dots).min() > MATCH, f"{name} {c}: an H_eff state swapped"
        vectors = vectors * numpy.sign(dots)[None, :]
        assert p[c]["dropped"] == p0[c]["dropped"], f"{name} {c}: PC's cut moved"
        out[c] = {
            "heff": heff,
            "energies": p[c]["energies"],
            "vectors": vectors,
            "match": float(numpy.abs(dots).min()),
        }
    return out


def variant_case(
    runner: Runner, case: dict, variant: dict, atoms: list, d: numpy.ndarray
) -> dict:
    """One variant's entry."""
    name = variant["dir"]
    qd = variant["qd"]
    p0 = runner.point(variant, 0, atoms)
    cas = p0["casscf"]
    ncore = cas["n_core"]
    # The tree's orbitals and CI against themselves.
    self_overlap = overlaps(case, p0, p0, ncore)
    self_miss = float(numpy.abs(self_overlap - numpy.eye(variant["nroots"])).max())
    assert self_miss < SELF, f"{name}: <I(R0)|J(R0)> off the identity by {self_miss}"
    points = {k: runner.point(variant, k, moved(atoms, k * STEP * d)) for k in POINTS}
    match = {
        k: matched(case, variant, p0, p, ncore, f"{name} k {k}")
        for k, p in points.items()
    }
    displaced = []
    for k in POINTS:
        found = {
            "k": k,
            "casscf_energies": points[k]["casscf"]["energies"],
            "weights": points[k]["casscf"]["weights"],
            "gradient_norm": points[k]["casscf"]["gradient_norm"],
            "root_match": match[k]["match"],
        }
        if qd:
            found["state_match"] = {
                c: match[k][c]["match"] for c in contractions(variant)
            }
        displaced.append(found)
    entry = {
        **variant["head"],
        "configs": {c: config_text(case, variant, c) for c in contractions(variant)},
        "casscf_energies": cas["energies"],
        "weights": cas["weights"],
        "gradient_norm": cas["gradient_norm"],
        "ncore": ncore,
        "displaced": displaced,
        "checks": {"self_overlap": self_miss},
    }
    worst = 0.0
    for c in contractions(variant):
        r0 = p0[c]["vectors"]
        energies = {k: match[k][c]["energies"] for k in POINTS}
        heff = {k: match[k][c]["heff"] for k in POINTS}
        # In R0's QD basis: R^T H_eff R and R0^T S R.
        projected = {k: r0.T @ heff[k] @ r0 for k in POINTS}
        zeroth = {k: r0.T @ match[k]["s"] @ match[k][c]["vectors"] for k in POINTS}
        e5, e3, e10, ee = stencil(energies)
        h5, h3, h10, he = stencil(projected)
        m5, m3, m10, me = stencil(zeroth)
        n = variant["nroots"]
        dropped = p0[c]["dropped"] if c == "pc" else None
        if not qd:
            gradient = [record(e5[k], e3[k], e10[k], ee[k], state=k) for k in range(n)]
            worst = max([worst, *(r["error_estimate"] for r in gradient)])
            entry[c] = {
                "energies": p0[c]["energies"].tolist(),
                "dropped": dropped,
                "gradient": gradient,
            }
            continue
        hf = float(numpy.abs(e5 - numpy.diag(h5)).max())
        assert hf < ERROR_BAR, f"{name} {c}: Hellmann-Feynman miss {hf}"
        entry["checks"][f"{c}_hellmann_feynman"] = hf
        gradient = [
            record(
                e5[k], e3[k], e10[k], ee[k], state=k, hellmann_feynman=float(h5[k, k])
            )
            for k in range(n)
        ]
        entry[c] = {
            "heff": p0[c]["heff"].tolist(),
            "energies": p0[c]["energies"].tolist(),
            "vectors": r0.T.tolist(),
            "dropped": dropped,
            "gradient": gradient,
        }
        worst = max([worst, *(r["error_estimate"] for r in gradient)])
        if variant.get("degenerate"):
            # The couplings' frame is R0's roots, which turn freely here.
            continue
        antisymmetry = float(numpy.abs(m5 + m5.T).max())
        assert antisymmetry < ERROR_BAR, f"{name} {c}: antisymmetry {antisymmetry}"
        heff_coupling = [
            record(h5[p, q], h3[p, q], h10[p, q], he[p, q], bra=p, ket=q)
            for p in range(n)
            for q in range(p + 1, n)
        ]
        overlap_coupling = [
            record(m5[p, q], m3[p, q], m10[p, q], me[p, q], bra=p, ket=q)
            for p in range(n)
            for q in range(n)
            if p != q
        ]
        for r in heff_coupling + overlap_coupling:
            worst = max(worst, r["error_estimate"])
        entry[c]["heff_coupling"] = heff_coupling
        entry[c]["overlap_coupling"] = overlap_coupling
        entry["checks"][f"{c}_antisymmetry"] = antisymmetry
    entry["checks"]["error_estimate"] = worst
    assert worst < ERROR_BAR, f"{name}: an error estimate {worst} over {ERROR_BAR}"
    return entry


def fixed_point(runner: Runner, case: dict, atoms: list) -> None:
    """R0's converged CASSCF at `FIXED_BETA`, from one SC run, written to
    `FIXED_POINT` and its arrays beside it, its energies checked against
    the reference's."""
    (variant,) = [v for v in case["variants"] if v["head"]["beta"] == FIXED_BETA]
    where = runner.runs / "fixed_point" / variant["dir"]
    out = runner.run(where, atoms, variant, "sc")
    cas = json.loads((out / "casscf.json").read_text())
    point = {
        "atoms": atoms,
        "mo": numpy.load(out / "casscf_orbitals.npy"),
        "ci": numpy.load(out / "casscf_ci.npy"),
    }
    ncore = cas["n_core"]
    nroots = variant["nroots"]
    assert point["ci"].shape[1] == nroots, "a CI vector a root"
    self_overlap = overlaps(case, point, point, ncore)
    self_miss = float(numpy.abs(self_overlap - numpy.eye(nroots)).max())
    assert self_miss < SELF, f"<I(R0)|J(R0)> off the identity by {self_miss}"
    reference = json.loads(under(case["out"]).read_text())
    (at,) = [c for c in reference["cases"] if c["beta"] == FIXED_BETA]
    miss = max(
        abs(a - b) for a, b in zip(cas["energies"], at["casscf_energies"], strict=True)
    )
    assert miss < FIXED, f"R0's CASSCF energies {miss} off the reference's"
    path = DATA / FIXED_POINT
    stem = f"dw_qd_nevpt2_beta{FIXED_BETA:g}"
    arrays = {"c": f"{stem}_c.npy", "ci": f"{stem}_ci.npy"}
    for key, name in arrays.items():
        array = point["mo" if key == "c" else "ci"].astype("<f8")
        numpy.save(path.parent / name, numpy.asfortranarray(array))
    (nao, nmo) = point["mo"].shape
    doc = {
        "description": (
            "R0's converged dynamically weighted CASSCF of dw_qd_nevpt2.json "
            "at beta, from this tree's own `free-breakfast` run (its SC config "
            "there): the orbitals C, n_ao x n_mo in the tree's AO order, and the "
            "roots, a CI vector of the full determinant space (alpha strings "
            "major) a column, '<f8' Fortran-order .npy beside this file; the "
            "energies (hartree), the weights and ||g||; checked against "
            "dw_qd_nevpt2.json's CASSCF energies at beta"
        ),
        "source": f"mcscf/gpu/tests/data/{case['out']}",
        "molecule": reference["molecule"],
        "atoms": [{"symbol": s, "coord": list(r)} for s, r in atoms],
        "basis": case["basis"][0],
        "aux_basis": case["aux_basis"],
        "nao": nao,
        "nmo": nmo,
        "ncore": ncore,
        "ncas": case["ncas"],
        "nelecas": case["nelecas"],
        "nroots": nroots,
        "cases": [
            {
                "beta": FIXED_BETA,
                "config": config_text(case, variant, "sc"),
                "energies": cas["energies"],
                "weights": cas["weights"],
                "gradient_norm": cas["gradient_norm"],
                "arrays": arrays,
                "checks": {"casscf_energies": miss, "self_overlap": self_miss},
            }
        ],
        "provenance": {
            "command": COMMAND + " --fixed-point",
            "card": runner.card,
            "revision": git("rev-parse", "--short=12", "HEAD"),
        },
    }
    path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {path}: R0's CASSCF energies off the reference's by {miss:.2e}")


def golden_checks(golden: dict, entry: dict) -> dict:
    """R0's weights and QD energies against the golden case's, each
    contraction the entry has."""
    found = {
        "weights": max(
            abs(a - b) for a, b in zip(entry["weights"], golden["weights"], strict=True)
        )
    }
    for c in [c for c in ("sc", "pc") if c in entry]:
        found[f"{c}_energies"] = max(
            abs(a - b)
            for a, b in zip(entry[c]["energies"], golden[c]["eigenvalues"], strict=True)
        )
    for key, miss in found.items():
        assert miss < GOLDEN, f"R0's {key} {miss} off the golden's"
    return found


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--case", choices=sorted(CASES), default="dw")
    parser.add_argument(
        "--binary", type=pathlib.Path, default=ROOT / "target/release/free-breakfast"
    )
    parser.add_argument("--runs", type=pathlib.Path, help="keep and reuse the runs")
    parser.add_argument("--variant", help="run one variant's points alone, by dir")
    parser.add_argument(
        "--time", action="store_true", help="time one point and write nothing"
    )
    parser.add_argument("--out", type=pathlib.Path, help="the file to write")
    parser.add_argument(
        "--fixed-point",
        action="store_true",
        help="write R0's converged CASSCF at beta = 3 alone (the dw case)",
    )
    args = parser.parse_args()
    case = CASES[args.case]
    variants = case["variants"]
    if case["golden"] is None:
        golden_name = case["molecule"]
        lines = (ROOT / case["xyz"]).read_text().splitlines()
        atoms = [
            (symbol, tuple(float(c) / ANGSTROM_PER_BOHR for c in coords))
            for symbol, *coords in (line.split() for line in lines[2:] if line.strip())
        ]
        assert len(atoms) == int(lines[0]), f"{case['xyz']}: its atom count"
    else:
        golden_file, golden_name = case["golden"]
        goldens = json.loads((MRPT / golden_file).read_text())
        (golden,) = [c for c in goldens["cases"] if c["name"] == golden_name]
        atoms = [(symbol, tuple(r)) for symbol, r in golden["atoms_bohr"]]
    if "beta" in variants[0]["head"]:
        assert golden["dynamic_weights_beta"] == variants[0]["head"]["beta"]
    if args.case in GOLDEN_ENERGIES:
        energies_file, frozen_core = GOLDEN_ENERGIES[args.case]
        doc = json.loads((MRPT / energies_file).read_text())
        (other,) = [c for c in doc["cases"] if c["name"] == golden_name]
        (found,) = [v for v in other["variants"] if v["frozen_core"] == frozen_core]
        assert found["n_frozen"] == variants[0]["head"]["n_frozen"]
        golden = {**golden, "sc": found["sc"], "pc": found["pc"]}
    d = rigid_free_direction(atoms)
    with tempfile.TemporaryDirectory(prefix="dw_qd_nevpt2_") as scratch:
        runs = args.runs / args.case if args.runs else pathlib.Path(scratch)
        runner = Runner(args.binary, runs, case)
        if args.fixed_point:
            assert args.case == "dw", "the fixed point is the dw case's"
            fixed_point(runner, case, atoms)
            return
        if args.time:
            runner.point(variants[-1], 1, moved(atoms, STEP * d))
            whole = sum(len(contractions(v)) for v in variants) * (len(POINTS) + 1)
            print(
                f"one point (SC and PC): {runner.seconds:.1f} s over {runner.count} "
                f"runs; the set's {whole} runs about "
                f"{runner.seconds * whole / max(runner.count, 1) / 60:.1f} min"
            )
            return
        if args.variant is not None:
            variants = [v for v in variants if v["dir"] == args.variant]
            assert variants, f"no variant {args.variant}"
        cases = [variant_case(runner, case, v, atoms, d) for v in variants]
        print(f"{runner.count} runs, {runner.seconds:.0f} s", flush=True)
        if args.variant is not None:
            return
    uniform = json.loads((MRPT / UNIFORM_GOLDEN).read_text())["cases"]
    for entry, variant in zip(cases, variants, strict=True):
        if variant.get("uniform") and variant["golden"]:
            # The weights the golden case's, the energies the uniform one's.
            (weights,) = [c for c in goldens["cases"] if c["name"] == variant["golden"]]
            (energies,) = [c for c in uniform if c["name"] == variant["golden"]]
            at = {"weights": weights["weights"], "pc": energies}
            entry["checks"]["golden"] = golden_checks(at, entry)
        elif variant["golden"] and not variant.get("uniform"):
            entry["checks"]["golden"] = golden_checks(golden, entry)
    if runner.card is None:
        raise SystemExit("no run recorded its card: rerun without the kept runs")
    card = runner.card
    nelecas = case["nelecas"] if case["multiplicity"] == 1 else list(spins(case))
    spin = (
        {"charge": case["charge"], "multiplicity": case["multiplicity"]}
        if case["multiplicity"] > 1
        else {}
    )
    nroots = {v["nroots"] for v in variants}
    out = {
        "molecule": golden_name,
        "atoms": [[s, list(r)] for s, r in atoms],
        **spin,
        "basis": case["basis"][0],
        "aux_basis": case["aux_basis"],
        "ncas": case["ncas"],
        "nelecas": nelecas,
        **({"nroots": nroots.pop()} if len(nroots) == 1 else {}),
        "seed": SEED,
        "direction": d.tolist(),
        "step": STEP,
        "points": list(POINTS),
        "noise": NOISE,
        "error_bar": ERROR_BAR,
        "brute_force_pt2": None,
        "cases": cases,
        "provenance": {
            "command": COMMAND + ("" if args.case == "dw" else f" --case {args.case}"),
            **({"xyz": case["xyz"]} if "xyz" in case else {}),
            "card": card,
            "revision": git("rev-parse", "--short=12", "HEAD"),
        },
    }
    path = args.out or under(case["out"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
