#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/nevpt2_hessian_open_shell/
h2o_skew_cation_sto3g.json: a doublet's NEVPT2 Hessian references (#4157;
docs/nevpt2_hessian.md, "Open shells"), second derivatives of this tree's
own analytic open-shell NEVPT2 gradient (#3335), differenced by
`dw_qd_nevpt2_hessian_reference`'s stencil, ladder and judge (#3343).

**The system** is #3335's (`nevpt2_gradient_open_shell.json`'s): the skew
water cation of `qd_nevpt2_open_shell.json`'s `h2o_skew_cation_sto3g_sa3`
(its `atoms_bohr`), a doublet, CAS(5,4) at N_alpha = 3, N_beta = 2 from
the DF-ROHF, STO-3G over cc-pVDZ-JKFIT, SC and PC.

**What is differenced** (`VARIANTS`):

- `ss`: the state-specific one-root SC and PC Hessians, whole: column j
  along e_j, each symmetrized after its asymmetry is checked against the
  larger of the two elements' bars (`stencil.symmetry`'s rule);
- `qd`: each QD state K = 0, 1, 2 of the SA-3 of the three lowest
  doublets at equal weights, SC and PC, H . v along NDIRECTIONS
  orthonormal random directions seeded by SEED. Three roots, not two: a
  triatomic is planar, so its roots are A' or A'' at every geometry, the
  lowest two doublets are of different ones and their H_eff_01 vanishes
  identically, and a QD over them alone would difference two
  state-specific gradients; the third root shares the second's irrep and
  couples to it by ~2e-3 Eh, as #3335's references take it.

**The runs** are `stencil`'s: the `free-breakfast` binary unscreened, the
CASSCF to ||g|| < CONV_TOL_GRAD, every Z-vector to RESPONSE_TOLERANCE
(1e-11, `stencil`'s 3e-12 out of the solve's reach here); at
each point the first quantity's run is the whole chain, its CASSCF
started from R0's files (`[casscf] start = "input"`), and every other
quantity's run loads that run's SCF and CASSCF. R0 starts from its SCF.

**The guard** is `stencil.guarded`'s at each point against R0 (roots and
active space by overlap over MATCH, H_eff's eigenvalues within a quarter
of R0's least gap and its mix within MIX under QD, PC's dropped counts
R0's), and **every point's CASSCF is gated at a minimum** (#3712): the
binary's orbitals put in PySCF's AO order, the coupled orbital-CI Hessian
of PySCF's DF-CASSCF over the same fit (`nevpt2_reference.coupled_minimum`,
the CI the lowest roots of spin S re-solved densely) has its least
eigenvalue over STABLE_CURVATURE (1e-4), or the point refuses, so a
saddle never enters the differences. The least of them is recorded.

**At R0** each state's analytic gradient contracted with #3335's
direction d is that file's differenced d . grad E_K within its bar, and
the QD energies are the golden's within GOLDEN_ENERGIES.

**The differences** are `stencil`'s: the fourth-order central stencil at
h, h/2 and h/4 over the eight displaced gradients, the finest rung
recorded, each element judged by the ladder's ratio (in RATIO_WINDOW about
16, its estimate |D(h/2) - D(h/4)|) above the noise floor, the floor
(FLOOR_FACTOR sigma_g (gain(h/2) + gain(h/4)), sigma_g from R0
re-converged from the +-h points' files along the first NOISE_DIRECTIONS
directions) its estimate at or under it; every estimate under ERROR_BAR.
The step h (`STEPS`) is 1e-2 bohr for the one-root Hessians, as
`stencil`'s PC step: the floor is ~1.1e4 sigma_g there, and sigma_g is
under 1e-12 (SC's 6.5e-13, a floor of 7.4e-9), while a STO-3G
triatomic's fourth-order truncation at h/4 is under that floor. The QD's
is 6.25e-4, past a soft mode of the SA-3 (`STEPS`).

Run on one CUDA card holding its lock, the binary built release:

    cmake --preset cuda && cmake --build --preset cuda
    FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \\
        --target-dir target/cuda -p fb-steps --bin free-breakfast
    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/open_shell_nevpt2_hessian_reference.py \\
        --binary target/cuda/release/free-breakfast

**The uniform space** (`--uniform`, #4882; docs/nevpt2.md, "The uniform
perturber space") writes nevpt2_hessian_uniform/h2o_skew_cation_sto3g_sa3.json
instead: the variant `uniform`, the `qd` SA-3 above under `[nevpt2]
perturbers = "uniform"`, PC alone (the uniform space is PC's), each QD
state K = 0, 1, 2 along the same seeded directions at the QD's step, one
run a point giving all three states' gradients (`[gradient] roots = [0,
1, 2]`). The guard and the minimum gate are the ones above, PC's dropped
counts the union solve's. At R0 each state's analytic gradient along
`qd_nevpt2_uniform_gradient/h2o_skew_cation_sto3g_sa3.json`'s d is that
file's differenced d . grad E_K within its bar, and the QD energies
`qd_nevpt2_uniform/qd_nevpt2_uniform.json`'s within GOLDEN_ENERGIES. A
ladder that fails or an estimate over the bar fails the run before
anything is written. No frozen core: the Hessian refuses it.

    OMP_NUM_THREADS=6 uv run --frozen --group tools python \\
        tools/emit/open_shell_nevpt2_hessian_reference.py --uniform \\
        --binary target/cuda/release/free-breakfast

`--time` times R0 and one displaced point's runs and writes nothing;
`--runs DIR` keeps each run's output there and reuses one already there.
Re-run it to regenerate; the file is never hand-edited. The card's sums
reassociate run to run, so a rerun agrees to its noise, not byte for byte.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import time

import numpy
from pyscf import gto

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dw_qd_nevpt2_derivative_reference as derivative  # noqa: E402
import dw_qd_nevpt2_hessian_reference as stencil  # noqa: E402
from casscf_gradient_reference import casscf, fitted_scf  # noqa: E402
from casscf_reference import (  # noqa: E402
    STABLE_CURVATURE,
    molecule_reference,
    tree_rows,
)
from nevpt2_reference import coupled_minimum  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

ROOT = stencil.ROOT
DATA = stencil.DATA
MRPT = stencil.MRPT
OUT = DATA / "nevpt2_hessian_open_shell" / "h2o_skew_cation_sto3g.json"
GOLDEN = ("qd_nevpt2/qd_nevpt2_open_shell.json", "h2o_skew_cation_sto3g_sa3")
GRADIENTS = "nevpt2_gradient_open_shell/nevpt2_gradient_open_shell.json"
COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/open_shell_nevpt2_hessian_reference.py"
)
AUX = "../aux_basis/cc-pVDZ-JKFIT.json"
# The uniform space's file, its QD energies' golden and its gradients'.
OUT_UNIFORM = DATA / "nevpt2_hessian_uniform" / "h2o_skew_cation_sto3g_sa3.json"
UNIFORM_GOLDEN = "qd_nevpt2_uniform/qd_nevpt2_uniform.json"
UNIFORM_GRADIENTS = "qd_nevpt2_uniform_gradient/h2o_skew_cation_sto3g_sa3.json"
UNIFORM_COMMAND = (
    "OMP_NUM_THREADS=6 uv run --frozen --group tools python "
    "tools/emit/open_shell_nevpt2_hessian_reference.py --uniform"
)

# The case, in `dw_qd_nevpt2_derivative_reference`'s form (its helpers
# read it).
CASE = {
    "charge": 1,
    "multiplicity": 2,
    "basis": ("sto-3g", "sto-3g.json"),
    "aux_basis": "cc-pvdz-jkfit",
    "ncas": 4,
    "nelecas": 5,
}
SCHEMES = ("sc", "pc")
SEED = 4157
NDIRECTIONS = 6
# Each variant's step h (bohr), both schemes'. The QD's is the one-root's
# over 16: along its second direction the SA-3 meets another minimum
# between 0.01 and 0.02 bohr (at -0.02 its active space has turned by 33
# degrees into the virtual, the least singular value 0.84, its root 0
# 9e-5 Eh under the branch, the coupled Hessian's least eigenvalue falling
# from 4.8e-3 at R0 to 2.6e-3 at -0.01), and the soft mode bends the
# gradient near it: at h = 5e-3 SC state 0's ladder along that direction
# moved 8.9e-3 and then 3.6e-4 (a ratio ~25, not yet 16), so at h / 8 the
# truncation is about 3.6e-4 / 8^4 ~ 9e-8, under the floor there (~3e-7
# at sigma_g 1.7e-12). The uniform space's is the QD's over 2: its
# gradient's noise is ~50 times smaller (sigma_g 2-4e-14), so its floor at
# 6.25e-4 (4-7e-9; it scales as sigma_g / h) no longer hides the
# truncation, and there d1's and d2's ratios (12.3-12.8 and 22-31) showed
# it not yet in the h^4 regime; halving the step cuts it 16 times and
# doubles the floor.
STEPS = {"ss": 1e-2, "qd": 6.25e-4, "uniform": 3.125e-4}
# The uniform variant's CASSCF ||g||, `stencil`'s 1e-11 over 100: sigma_g
# follows where the noise restarts' CASSCF stops. At 3.125e-4 under 1e-11
# the restarts from the +-h points (1.25e-3 bohr out) stopped after 3-4
# macro-iterations at ||g|| 1.3e-12, 1.6e-13, 3.3e-12 and 4.2e-13, the
# gradient moving 2.6e-12, 1.5e-13, 8.3e-12 and 8.9e-14 against R0's
# (||g|| 7.5e-14), so sigma_g 1.4-2.0e-12 and a floor of 5-7e-7, over
# ERROR_BAR; at 6.25e-4 the restarts started 2.5e-3 out, ran longer and
# stopped near 1e-13 (sigma_g 2-4e-14), by luck of the stop. At 1e-12
# the restarts stopped at 1e-14 to 1.5e-13 but the displaced points
# anywhere under 1e-12, so state 2's sigma_g (1.1e-14) was under its
# points' noise and six of its ladders failed the judge (ratios 7.5-8.6,
# and -0.4 along d5); at 1e-13 (R0 reaches 7.4e-14 in 9 iterations) the
# points and the restarts stop alike, every ladder under its floor.
UNIFORM_CONV_TOL_GRAD = 1e-13
# Every Z-vector's residual: not `stencil`'s 3e-12, the C++ ladders',
# which the one-root SC Z-vector at a restart of R0 stops 3.5e-12 short of
# (its unreduced residual flat at the rounding of a 7-orbital space); its
# stopping point enters sigma_g, so the floor carries it.
RESPONSE_TOLERANCE = 1e-11
# R0's QD energies against the golden's.
GOLDEN_ENERGIES = 1e-7
UNIFORM_DESCRIPTION = (
    "Directional second derivatives H . v of the skew water cation's uniform "
    "PC-QD-NEVPT2 states (one perturber space for every root), the SA-3 of the "
    "three lowest doublets at equal weights, CAS(5,4), STO-3G / cc-pVDZ-JKFIT, "
    "along seeded directions; a fourth-order central stencil at h, h/2 and h/4 "
    "over this tree's analytic uniform gradient, every point re-converged from "
    "R0's files through the guard and its CASSCF gated at a coupled-Hessian "
    "minimum; H . v the finest rung's, each element with the ladder's error "
    "estimate. Hartree, bohr; gradients and H . v flattened atom-major"
)
# Each variant: its roots, whether it is QD, its quantities (scheme,
# state) and its directions ("cartesian": e_j, the whole Hessian;
# "random": the seeded set).
VARIANTS = {
    "ss": {
        "nroots": 1,
        "qd": False,
        "quantities": [("sc", 0), ("pc", 0)],
        "directions": "cartesian",
    },
    "qd": {
        "nroots": 3,
        "qd": True,
        "quantities": [(c, k) for c in SCHEMES for k in range(3)],
        "directions": "random",
    },
}
# The uniform space's (`--uniform`): the `qd` SA-3 under one perturber
# space, PC alone, every state from one run.
UNIFORM_VARIANTS = {
    "uniform": {
        "nroots": 3,
        "qd": True,
        "uniform": True,
        "quantities": [("pc", k) for k in range(3)],
        "directions": "random",
        "conv_tol_grad": UNIFORM_CONV_TOL_GRAD,
    },
}


def config_text(variant: dict, scheme: str, state: int, first: bool, start: bool):
    """A run's config, `stencil.config_text`'s at an open shell's charge
    and multiplicity, fixed weights and the variant's roots."""
    load = "" if first else "load = true\n"
    begin = 'start = "input"\n' if first and start else ""
    qd = "true" if variant["qd"] else "false"
    uniform = variant.get("uniform", False)
    space = 'perturbers = "uniform"\n' if uniform else ""
    roots = (
        f"roots = {list(range(variant['nroots']))}\n"
        if uniform
        else f"root = {state}\n"
    )
    return (
        f'output = "fbf_output"\n\n'
        f'[molecule]\nxyz = "molecule.xyz"\n'
        f"charge = {CASE['charge']}\nmultiplicity = {CASE['multiplicity']}\n\n"
        f'[basis]\nname = "{CASE["basis"][0]}"\n\n'
        f'[eri]\naux_basis = "{CASE["aux_basis"]}"\nschwarz_threshold = 0.0\n\n'
        f"[scf]\n{load}commutator_tolerance = 1e-10\nenergy_tolerance = 1e-12\n\n"
        f"[casscf]\n{load}{begin}ncas = {CASE['ncas']}\nnelecas = {CASE['nelecas']}\n"
        f"nroots = {variant['nroots']}\n"
        f"conv_tol = {stencil.CONV_TOL!r}\nconv_tol_grad = {tol_of(variant)!r}\n"
        f"response_tolerance = {RESPONSE_TOLERANCE!r}\nmax_cycle = 200\n\n"
        f'[nevpt2]\nquasi_degenerate = {qd}\ncontraction = "{scheme}"\n{space}\n'
        f"[gradient]\n{roots}\n"
        f"[nevpt2_response]\nwrite = true\n"
    )


class Runner(stencil.Runner):
    """`stencil.Runner` over this case's configs, each point's CASSCF gated
    at a minimum."""

    def point(self, label: str, atoms, variant: dict, quantities, start) -> dict:
        where = self.runs / label
        first = None
        found = {"atoms": atoms, "gradients": {}, "states": {}}
        if variant.get("uniform"):
            first = self.uniform_run(where, found, variant, quantities, start)
            quantities = []
        for scheme, state in quantities:
            name = f"{scheme}{state}"
            text = config_text(variant, scheme, state, first is None, start is not None)
            if first is None:
                first = self.run(where / name, atoms, text, start)
                out = first
            else:
                out = self.run(where / name, atoms, text, first.resolve())
            record = json.loads((out / "gradient.json").read_text())
            response = json.loads((out / "nevpt2_response.json").read_text())
            assert record["root"] == state and record["contraction"] == scheme
            found["gradients"][scheme, state] = numpy.load(out / "gradient.npy").ravel()
            qd = response.get("quasi_degenerate") or {}
            found["states"][scheme, state] = {
                "energy": record["energy"],
                "eigenvalues": qd.get("eigenvalues"),
                "mix": qd.get("mix"),
                "response_residual": response["residual"],
                "dropped": [c.get("dropped") for c in response["classes"]],
            }
        cas = json.loads((first / "casscf.json").read_text())
        found |= {
            "casscf": cas,
            "mo": numpy.load(first / "casscf_orbitals.npy"),
            "ci": numpy.load(first / "casscf_ci.npy"),
            "output": first,
        }
        found["curvature"] = minimum_gate(label, found, variant["nroots"])
        return found

    def uniform_run(self, where, found: dict, variant: dict, quantities, start):
        """`point`'s run under the uniform space: one PC run, named for the
        first quantity, every QD state's gradient from it."""
        scheme, state = quantities[0]
        text = config_text(variant, scheme, state, True, start is not None)
        out = self.run(where / f"{scheme}{state}", found["atoms"], text, start)
        record = json.loads((out / "gradient.json").read_text())
        response = json.loads((out / "nevpt2_response.json").read_text())
        assert response["perturbers"] == "uniform" and record["contraction"] == "pc"
        assert record["root"] == list(range(variant["nroots"]))
        qd = response["quasi_degenerate"]
        gradients = numpy.load(out / "gradient.npy")
        for c, k in quantities:
            assert c == "pc"
            found["gradients"][c, k] = gradients[k].ravel()
            found["states"][c, k] = {
                "energy": record["energy"][k],
                "eigenvalues": qd["eigenvalues"],
                "mix": qd["mix"][k],
                "response_residual": response["residual"][k],
                "dropped": record["dropped"][k],
            }
        return out


def pyscf_molecule(atoms) -> gto.Mole:
    shells = pyscf_basis(CASE["basis"][1], {symbol for symbol, _ in atoms})
    return gto.M(
        atom=[[symbol, coord] for symbol, coord in atoms],
        unit="Bohr",
        basis=shells,
        charge=CASE["charge"],
        spin=CASE["multiplicity"] - 1,
        cart=False,
        verbose=0,
    )


def minimum_gate(label: str, p: dict, nroots: int) -> float:
    """The point's CASSCF at a minimum (#3712): the binary's orbitals in
    PySCF's AO order, Loewdin-orthonormalized in PySCF's overlap (they are
    already, to the integrals' rounding), and the coupled orbital-CI
    Hessian of PySCF's DF-CASSCF over the same fit at them, its least
    eigenvalue over STABLE_CURVATURE (`coupled_minimum` asserts it)."""
    atoms = p["atoms"]
    symbols = {symbol for symbol, _ in atoms}
    mol = pyscf_molecule(atoms)
    shells = pyscf_basis(CASE["basis"][1], symbols)
    order = tree_rows(mol, atoms, shells)
    norms = numpy.array(
        [
            d
            for symbol, _ in atoms
            for d in molecule_reference().contraction_norms(shells[symbol])
        ]
    )
    mo = derivative.pyscf_orbitals(p["mo"], order, norms)
    s = mo.T @ mol.intor("int1e_ovlp") @ mo
    values, vectors = numpy.linalg.eigh(s)
    mo = mo @ (vectors * values**-0.5) @ vectors.T
    auxbasis = pyscf_basis(AUX, symbols)
    mf = fitted_scf(mol, auxbasis, mo)
    mc = casscf(mf, CASE["ncas"], CASE["nelecas"], [1.0 / nroots] * nroots, auxbasis)
    return coupled_minimum(label, mc, mo)


def tol_of(variant: dict) -> float:
    """The variant's CASSCF ||g||: its own, else `stencil`'s."""
    return variant.get("conv_tol_grad", stencil.CONV_TOL_GRAD)


def guarded(p0: dict, p: dict, quantities, name: str, tol: float) -> dict:
    """`stencil.guarded`'s guard over this case, a swap or a jump refused:
    the roots and the active space by overlap, and under QD H_eff's
    eigenvalues and the mix (nevpt2_response.json's) continuous; PC's
    dropped counts R0's; the point's least curvature beside them."""
    ncore = p0["casscf"]["n_core"]
    assert p["casscf"]["n_core"] == ncore, f"{name}: the core moved"
    s, active = stencil.overlaps(p0, p, ncore, CASE)
    roots = float(numpy.abs(numpy.diag(s)).min())
    assert roots > stencil.MATCH, f"{name}: a root swapped: {numpy.diag(s)}"
    assert active > stencil.MATCH, f"{name}: the active space turned: {active}"
    found = {
        "root_match": roots,
        "active_overlap": active,
        "gradient_norm": p["casscf"]["gradient_norm"],
        "state_move": 0.0,
        "mix_move": 0.0,
        "curvature": p["curvature"],
    }
    assert found["gradient_norm"] < tol, f"{name}: ||g|| {found}"
    for q in quantities:
        a, b = p0["states"][q], p["states"][q]
        if a["eigenvalues"] is not None:
            e0, e = numpy.array(a["eigenvalues"]), numpy.array(b["eigenvalues"])
            gap = float(numpy.diff(e0).min())
            move = float(numpy.abs(e - e0).max())
            mix = float(numpy.abs(numpy.subtract(b["mix"], a["mix"])).max())
            assert move < gap / 4, f"{name} {q}: H_eff's eigenvalues moved {move}"
            assert mix < stencil.MIX, f"{name} {q}: the mix moved {mix}"
            found["state_move"] = max(found["state_move"], move)
            found["mix_move"] = max(found["mix_move"], mix)
        if q[0] == "pc":
            assert b["dropped"] == a["dropped"], f"{name} {q}: PC's cut moved"
    return found


def directions_of(variant: dict, n: int) -> numpy.ndarray:
    if variant["directions"] == "cartesian":
        return numpy.eye(n)
    g = numpy.random.default_rng(SEED).standard_normal((n, NDIRECTIONS))
    q, r = numpy.linalg.qr(g)
    return (q * numpy.sign(numpy.diag(r))[None, :]).T


def sigma_of(runner, p0, variant, quantities, name: str, v, atoms) -> dict:
    """`stencil.sigma_of`'s sigma_g: R0 re-converged from the +-h points'
    files along the first NOISE_DIRECTIONS directions."""
    spread = {q: [] for q in quantities}
    restarts = []
    first = quantities[0]
    for j in range(min(stencil.NOISE_DIRECTIONS, len(v))):
        for sign in (-1, 1):
            start = runner.runs / name / f"d{j}" / f"{sign * 4:+d}"
            p = runner.point(
                f"{name}/noise/d{j}{'+' if sign > 0 else '-'}",
                atoms,
                variant,
                quantities,
                (start / f"{first[0]}{first[1]}" / "fbf_output").resolve(),
            )
            restarts.append(
                guarded(p0, p, quantities, f"{name} restart", tol_of(variant))
            )
            for q in quantities:
                spread[q].append(p["gradients"][q] - p0["gradients"][q])
    sigma = {
        q: float(numpy.sqrt(numpy.mean(numpy.square(numpy.array(d)))))
        for q, d in spread.items()
    }
    return {"sigma": sigma, "spread": spread, "restarts": restarts}


def r0_checks(name: str, p0: dict, variant: dict) -> dict:
    """R0's analytic gradients against #3335's differences along its d, and
    under QD the QD energies against the golden's."""
    uniform = variant.get("uniform", False)
    gradients = UNIFORM_GRADIENTS if uniform else GRADIENTS
    reference = json.loads((MRPT / gradients).read_text())
    (case,) = [
        c for c in reference["cases"] if c["variant"] == ("qd" if uniform else name)
    ]
    d = numpy.array(reference["direction"]).ravel()
    found = {"gradient_file": gradients, "directional": {}}
    for (scheme, state), g in p0["gradients"].items():
        (want,) = [x for x in case[scheme]["gradient"] if x["state"] == state]
        miss = abs(float(g @ d) - want["directional"])
        bar = reference["error_bar"]
        assert miss < bar, f"{name} {scheme}{state}: d . grad off by {miss}"
        found["directional"][f"{scheme}{state}"] = miss
    if uniform:
        goldens = json.loads((MRPT / UNIFORM_GOLDEN).read_text())
        (golden,) = [c for c in goldens["cases"] if c["name"] == GOLDEN[1]]
        got = p0["states"]["pc", 0]["eigenvalues"]
        miss = max(abs(a - b) for a, b in zip(got, golden["eigenvalues"], strict=True))
        assert miss < GOLDEN_ENERGIES, f"{name}: uniform QD energies off by {miss}"
        found["golden_energies"] = miss
    elif variant["qd"]:
        goldens = json.loads((MRPT / GOLDEN[0]).read_text())
        (golden,) = [c for c in goldens["cases"] if c["name"] == GOLDEN[1]]
        miss = 0.0
        for scheme in SCHEMES:
            got = p0["states"][scheme, 0]["eigenvalues"]
            want = golden[scheme]["eigenvalues"]
            miss = max(miss, max(abs(a - b) for a, b in zip(got, want, strict=True)))
        assert miss < GOLDEN_ENERGIES, f"{name}: QD energies off by {miss}"
        found["golden_energies"] = miss
    return found


def variant_case(runner: Runner, name: str, atoms, variants=VARIANTS) -> dict:
    variant = variants[name]
    quantities = variant["quantities"]
    n = 3 * len(atoms)
    p0 = runner.point(f"{name}/r0", atoms, variant, quantities, None)
    self_s, self_active = stencil.overlaps(p0, p0, p0["casscf"]["n_core"], CASE)
    self_miss = max(
        float(numpy.abs(self_s - numpy.eye(variant["nroots"])).max()),
        abs(1 - self_active),
    )
    assert self_miss < stencil.SELF, f"{name}: R0 against itself off by {self_miss}"
    checks = {"self_overlap": self_miss, "r0": r0_checks(name, p0, variant)}
    v = directions_of(variant, n)
    start = p0["output"].resolve()
    guards, restarts, entries, failures = [], [], [], []
    for scheme in SCHEMES:
        ours = [q for q in quantities if q[0] == scheme]
        if not ours:
            continue
        step = STEPS[name]
        disps = stencil.displacements(step)
        where = f"{name}/{scheme}"
        grads = []
        for j, d in enumerate(v):
            at = {}
            for o in disps:
                k = round(o / step * 4)
                moved = derivative.moved(atoms, (o * d).reshape(-1, 3))
                p = runner.point(f"{where}/d{j}/{k:+d}", moved, variant, ours, start)
                guards.append(
                    guarded(p0, p, ours, f"{where} d{j} {k:+d}", tol_of(variant))
                )
                at[o] = p
            grads.append(at)
            print(f"{where}: direction {j} done, {runner.count} runs", flush=True)
        noise = sigma_of(runner, p0, variant, ours, where, v, atoms)
        restarts += noise["restarts"]
        for q in ours:
            sigma = noise["sigma"][q]
            floor = stencil.floor_of(sigma, step)
            along = []
            for j in range(len(v)):
                points = {o: grads[j][o]["gradients"][q] for o in disps}
                ladder = stencil.ladder_of(points, step)
                e = stencil.entry_of(f"{name} d{j}", q, ladder, floor)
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
            entry = {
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
            if variant["directions"] == "cartesian":
                entry["symmetry"] = stencil.symmetry(entry)
                failures += entry["symmetry"].pop("misses")
            entries.append(entry)
    worst = {
        key: (min if key in ("root_match", "active_overlap", "curvature") else max)(
            g[key] for g in guards + restarts
        )
        for key in guards[0]
    }
    worst["curvature"] = min(worst["curvature"], p0["curvature"])
    checks["error_estimate"] = max(
        x for e in entries for d in e["directions"] for x in d["error_estimate"]
    )
    return {
        "variant": name,
        "nroots": variant["nroots"],
        "quasi_degenerate": variant["qd"],
        "config": config_text(variant, *quantities[0], True, True),
        "casscf_energies": p0["casscf"]["energies"],
        "weights": p0["casscf"]["weights"],
        "gradient_norm": p0["casscf"]["gradient_norm"],
        "ncore": p0["casscf"]["n_core"],
        "states": {
            f"{c}{k}": {
                key: p0["states"][c, k][key]
                for key in (
                    "energy",
                    "eigenvalues",
                    "mix",
                    "response_residual",
                    "dropped",
                )
            }
            for c, k in quantities
        },
        "directions": v.tolist(),
        "quantities": entries,
        "guard": worst,
        "checks": checks,
        "failures": failures,
    }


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
    variants = UNIFORM_VARIANTS if args.uniform else VARIANTS
    args.out = args.out or (OUT_UNIFORM if args.uniform else OUT)
    goldens = json.loads((MRPT / GOLDEN[0]).read_text())
    (golden,) = [c for c in goldens["cases"] if c["name"] == GOLDEN[1]]
    atoms = [(symbol, tuple(r)) for symbol, r in golden["atoms_bohr"]]
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="open_shell_nevpt2_hessian_") as scratch:
        runs = args.runs if args.runs else pathlib.Path(scratch)
        runner = Runner(args.binary.resolve(), runs.resolve())
        if args.time:
            total = 0.0
            for name, variant in variants.items():
                quantities = variant["quantities"]
                p0 = runner.point(f"{name}/r0", atoms, variant, quantities, None)
                before = (runner.seconds, runner.count)
                v = directions_of(variant, 3 * len(atoms))[0]
                moved = derivative.moved(atoms, (STEPS[name] * v).reshape(-1, 3))
                p = runner.point(
                    f"{name}/sc/d0/+4",
                    moved,
                    variant,
                    quantities,
                    p0["output"].resolve(),
                )
                one = (runner.seconds - before[0]) / (runner.count - before[1])
                ndir = len(directions_of(variant, 3 * len(atoms)))
                per_point = 1 if variant.get("uniform") else len(quantities)
                runs_needed = per_point * (8 * ndir + 4 + 1)
                total += runs_needed * one
                change = max(
                    float(numpy.abs(p["gradients"][q] - p0["gradients"][q]).max())
                    for q in quantities
                )
                print(
                    f"{name}: a displaced run {one:.2f} s, about {runs_needed} runs, "
                    f"{runs_needed * one / 60:.1f} min; the gradient moved "
                    f"{change:.1e} at {STEPS[name]} bohr; least curvature "
                    f"{p['curvature']:.2e}",
                    flush=True,
                )
            print(f"about {total / 60:.1f} min in all")
            return
        cases = [variant_case(runner, k, atoms, variants) for k in variants]
        print(f"{runner.count} runs, {runner.seconds:.0f} s", flush=True)
    failures = [f for c in cases for f in c["failures"]]
    worst = max(c["checks"]["error_estimate"] for c in cases)
    for f in failures:
        print("FAILED", f, flush=True)
    print(f"worst error estimate {worst:.2e} (bar {stencil.ERROR_BAR:.0e})", flush=True)
    if args.uniform:
        # Under the uniform space nothing is written past a failure.
        assert not failures, f"{len(failures)} ladders failed: nothing written"
        assert worst < stencil.ERROR_BAR, f"an error estimate {worst} over the bar"
    if runner.card is None:
        raise SystemExit("no run recorded its card: rerun without the kept runs")
    card = runner.card
    steps = {k: STEPS[k] for k in variants}
    description = (
        UNIFORM_DESCRIPTION
        if args.uniform
        else (
            "Second derivatives of the skew water cation's open-shell "
            "SC- and PC-NEVPT2 states, a doublet, CAS(5,4), STO-3G / cc-pVDZ-JKFIT: "
            "`ss` the one-root state-specific Hessians whole, `qd` each QD state of "
            "the SA-3 at equal weights along seeded directions; a fourth-order "
            "central stencil at h, h/2 and h/4 over this tree's analytic open-shell "
            "NEVPT2 gradient, every point re-converged from R0's files through the "
            "guard and its CASSCF gated at a coupled-Hessian minimum; H . v the "
            "finest rung's, each element with the ladder's error estimate. Hartree, "
            "bohr; gradients and H . v flattened atom-major"
        )
    )
    out = {
        "description": description,
        "molecule": GOLDEN[1],
        "atoms": [[s, list(r)] for s, r in atoms],
        "charge": CASE["charge"],
        "multiplicity": CASE["multiplicity"],
        "basis": CASE["basis"][0],
        "aux_basis": CASE["aux_basis"],
        "ncas": CASE["ncas"],
        "nelecas": list(derivative.spins(CASE)),
        "seed": SEED,
        "steps": steps,
        "ladders": {c: stencil.steps(h) for c, h in steps.items()},
        "displacements": {c: stencil.displacements(h) for c, h in steps.items()},
        "stencil": {"offsets": list(stencil.OFFSETS), "weights": list(stencil.WEIGHTS)},
        "ratio_window": list(stencil.RATIO_WINDOW),
        "floor_factor": stencil.FLOOR_FACTOR,
        "noise_directions": stencil.NOISE_DIRECTIONS,
        "error_bar": stencil.ERROR_BAR,
        "conv_tol_grad": max(tol_of(v) for v in variants.values()),
        "response_tolerance": RESPONSE_TOLERANCE,
        "match": stencil.MATCH,
        "stable_curvature": STABLE_CURVATURE,
        **(
            {"perturbers": "uniform", "golden_energies": GOLDEN_ENERGIES}
            if args.uniform
            else {}
        ),
        "cases": cases,
        "failures": failures,
        "runs": {"count": runner.count, "seconds": round(runner.seconds, 1)},
        "provenance": {
            "command": UNIFORM_COMMAND if args.uniform else COMMAND,
            "card": card,
            "backend": derivative.backend(card),
            "revision": stencil.git("rev-parse", "--short=12", "HEAD"),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out} in {time.monotonic() - began:.0f} s")
    assert not failures, f"{len(failures)} ladders failed"
    assert worst < stencil.ERROR_BAR, f"an error estimate {worst} over the bar"


if __name__ == "__main__":
    main()
