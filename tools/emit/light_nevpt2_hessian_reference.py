#!/usr/bin/env python3
"""Write steps/tests/data/nevpt2_hessian_light/: the light NEVPT2 Hessian
references the push gate's chain cases read (#5574; docs/nevpt2_hessian.md,
"The bars"), whole Cartesian Hessians of this tree's own analytic SC- and
PC-NEVPT2 gradients, differenced by `dw_qd_nevpt2_hessian_reference`'s
stencil, ladder and judge, with an independent anchor at R0.

**The systems** (`CASES`), each a fixture `<name>.toml` beside its file and
the `<name>.xyz` this script writes, over cc-pVDZ-JKFIT, CAS(2,2):

- `h4_skew_sto3g`: `h4_631g_sa2`'s geometry in STO-3G, one root, SC and
  PC: one core and one virtual orbital, so no inactive pair to be
  degenerate. A one-root NEVPT2 run takes a core (#6068), and skew H3- in
  6-31G, the cheaper core-bearing triatomic, stops at a saddle of its
  coupled Hessian at its HOMO-LUMO space.
- `h3p_skew_631g_sa2`: skew H3+ in 6-31G, the SA-2 at equal weights, QD
  state 0 under SC and PC (the gradient's PC at the energy's floor, 0, the
  QD cases' `[hessian] pc_floor`). A planar
  triatomic's in-plane roots share an irrep, so H_eff couples them and term
  (ii) is live (two singlets of H2 are g and u, and never couple).

**What is differenced.** Each scheme's Hessian whole: column j is the
stencil along e_j of the gradient re-converged at R0 +- s e_j, every point's
CASSCF started from R0's files (`[casscf] start = "input"`), its first run
the chain. Each element's ladder D(h), D(h/2), D(h/4) is judged by
`stencil.judge` (its ratio in RATIO_WINDOW about 16, or under the noise
floor, FLOOR_FACTOR sigma_g (gain(h/2) + gain(h/4)), sigma_g from R0
re-converged from the +-h points' files along the first NOISE_DIRECTIONS
columns); the Hessian is the finest rung symmetrized, its asymmetry under
the larger of the two elements' estimates (`stencil.symmetry`). Each
element's `bar` is the page's for a stencil over this tree's own gradient,
BAR_FACTOR times the estimate plus BAR_FLOOR (the doublet's and the
dynamic weights' row): the difference's error and the analytic Hessian's
solves.

**The guard** is `open_shell_nevpt2_hessian_reference`'s at each point
against R0: the roots and the active space by overlap over MATCH, under QD
H_eff's eigenvalues within a quarter of R0's least gap and the mix within
MIX, PC's dropped counts R0's, the CASSCF under CONV_TOL_GRAD, and every
point's CASSCF a minimum of PySCF's coupled orbital-CI Hessian over the same
fit (`nevpt2_reference.coupled_minimum`, its least eigenvalue over
STABLE_CURVATURE).

**The anchor** (`anchor`, the one-root case): the stencil checks the
Hessian against this tree's gradient, so R0's analytic SC and PC gradients
are themselves held to an independent difference. Along a seeded unit
direction d (`derivative.rigid_free_direction`'s construction at SEED,
rigid motions projected out), PySCF's re-converged DF-CASSCF (polished to
|g| < POLISH_GRAD, at R0 from the binary's orbitals, the minimum the gate
passed, and at each point from R0's carried), its SC-NEVPT2
(`nevpt2_reference.sc_classes`) and block2's PC-NEVPT2
(`nevpt2_reference.block2`), the total energies' central differences at
ANCHOR_STEPS, one Richardson step over the two finest and its error
estimate, its distance from the step over the two coarser. Each displaced
point keeps R0's active space and CI (`SUBSPACE_TOL`, `CI_TOL`) and PC's
kept modes. g . d is within ANCHOR_FACTOR times the estimate plus
ANCHOR_FLOOR of the Richardson value, the estimate under ANCHOR_BAR: the
difference's truncation and rounding (E to 1e-14 over 2 s, under 1e-11),
and the analytic gradient's solves at RESPONSE_TOLERANCE. The binary's
R0 energies are PySCF's and block2's within SAME_ENERGY: the same state.

Run on one CUDA card holding its lock, the binary built release:

    cmake --preset cuda && cmake --build --preset cuda
    FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \\
        --target-dir target/cuda -p fb-steps --bin free-breakfast
    OMP_NUM_THREADS=16 uv run --frozen --group tools python \\
        tools/emit/light_nevpt2_hessian_reference.py \\
        --binary target/cuda/release/free-breakfast

`--time` times R0 and one displaced point of each case and writes nothing;
`--runs DIR` keeps each run's output there and reuses one already there.
A ladder that fails, an estimate over ERROR_BAR or an anchor off its bar
fails the run before anything is written. Re-run it to regenerate; the
files are never hand-edited. The card's sums reassociate run to run, so a
rerun agrees to its noise, not byte for byte.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import time
from importlib.metadata import version

import numpy
import pyscf
from pyscf import fci, gto

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dw_qd_nevpt2_derivative_reference as derivative  # noqa: E402
import dw_qd_nevpt2_hessian_reference as stencil  # noqa: E402
from casscf_gradient_reference import casscf, fitted_scf  # noqa: E402
from casscf_reference import (  # noqa: E402
    STABLE_CURVATURE,
    molecule_reference,
    tree_rows,
)
from nevpt2_gradient_reference import (  # noqa: E402
    CI_TOL,
    SUBSPACE_TOL,
    carried,
    nevpt2_at,
    polished,
    run_rhf,
)
from nevpt2_reference import coupled_minimum  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

ROOT = stencil.ROOT
OUT = ROOT / "steps" / "tests" / "data" / "nevpt2_hessian_light"
COMMAND = (
    "OMP_NUM_THREADS=16 uv run --frozen --group tools python "
    "tools/emit/light_nevpt2_hessian_reference.py"
)
AUX = ("cc-pvdz-jkfit", "../aux_basis/cc-pVDZ-JKFIT.json")
# The files each case's json records the hash of, beside this script.
INPUTS = ("data/aux_basis/cc-pVDZ-JKFIT.json",)

# Each case: its geometry (bohr), basis (the tree's name and file),
# charge, roots, whether it is QD, its step h (bohr) and whether R0 is
# anchored. The step is `open_shell`'s one-root one: sigma_g near 1e-12
# puts the floor near 1e-8 there, and the fourth-order truncation of a
# few hydrogens at h/4 is under it.
CASES = {
    "h4_skew_sto3g": {
        "atoms": [
            ("H", (0.0, 0.0, -0.85)),
            ("H", (0.05, 0.1, 0.85)),
            ("H", (2.9, 0.4, -0.3)),
            ("H", (3.1, 1.6, 0.6)),
        ],
        "basis": ("sto-3g", "sto-3g.json"),
        "charge": 0,
        "nroots": 1,
        "qd": False,
        "step": 1e-2,
        "anchor": True,
    },
    "h3p_skew_631g_sa2": {
        "atoms": [
            ("H", (0.0, 0.0, 0.0)),
            ("H", (1.66, 0.09, 0.0)),
            ("H", (0.76, 1.57, 0.13)),
        ],
        "basis": ("6-31g", "6-31g.json"),
        "charge": 1,
        "nroots": 2,
        "qd": True,
        "step": 1e-2,
        "anchor": False,
    },
}
SCHEMES = ("sc", "pc")
NCAS, NELECAS = 2, 2
# Every Z-vector's residual, `open_shell`'s: its stopping point enters
# sigma_g, so the floor carries it.
RESPONSE_TOLERANCE = 1e-11
# The CASSCF's ||g||, `open_shell`'s uniform one: at `stencil`'s 1e-11 the
# restarts of R0 from the +-h points stop within 2e-15 of it (a floor of
# 2.3e-11) while the displaced points scatter by 3e-11 at h/4, and 25 of
# h4_skew_sto3g's ladders failed the judge; at 1e-13 the points and the
# restarts stop alike.
CONV_TOL_GRAD = 1e-13
# Each element's bar: the page's for a stencil over this tree's gradient.
BAR_FACTOR = 2.0
BAR_FLOOR = 1e-7
# The anchor's seed, steps (bohr, coarsest first) and bars (hartree/bohr).
SEED = 5574
ANCHOR_STEPS = (2e-3, 1e-3, 5e-4)
ANCHOR_FACTOR = 2.0
ANCHOR_FLOOR = 1e-8
ANCHOR_BAR = 1e-7
# The binary's R0 energies against PySCF's and block2's (hartree).
SAME_ENERGY = 1e-8


def spin_case(case: dict) -> dict:
    """`case` in `dw_qd_nevpt2_derivative_reference`'s form (`stencil`'s
    and `derivative`'s helpers read it)."""
    return {
        "charge": case["charge"],
        "multiplicity": 1,
        "basis": case["basis"],
        "aux_basis": AUX[0],
        "ncas": NCAS,
        "nelecas": NELECAS,
    }


def config_text(case: dict, scheme: str, first: bool, start: bool) -> str:
    """A run's config: the first run of a point runs the chain, its CASSCF
    from `input`'s files when `start`; the other loads its SCF and CASSCF."""
    load = "" if first else "load = true\n"
    begin = 'start = "input"\n' if first and start else ""
    qd = "true" if case["qd"] else "false"
    return (
        f'output = "fbf_output"\n\n'
        f'[molecule]\nxyz = "molecule.xyz"\ncharge = {case["charge"]}\n'
        f"multiplicity = 1\n\n"
        f'[basis]\nname = "{case["basis"][0]}"\n\n'
        f'[eri]\naux_basis = "{AUX[0]}"\nschwarz_threshold = 0.0\n\n'
        f"[scf]\n{load}commutator_tolerance = 1e-10\nenergy_tolerance = 1e-12\n\n"
        f"[casscf]\n{load}{begin}ncas = {NCAS}\nnelecas = {NELECAS}\n"
        f"nroots = {case['nroots']}\n"
        f"conv_tol = {stencil.CONV_TOL!r}\nconv_tol_grad = {CONV_TOL_GRAD!r}\n"
        f"response_tolerance = {RESPONSE_TOLERANCE!r}\nmax_cycle = 200\n\n"
        f'[nevpt2]\nquasi_degenerate = {qd}\ncontraction = "{scheme}"\n\n'
        f"[gradient]\nroot = 0\n\n"
        f"[nevpt2_response]\nwrite = true\n"
    )


def pyscf_molecule(case: dict, atoms) -> gto.Mole:
    shells = pyscf_basis(case["basis"][1], {symbol for symbol, _ in atoms})
    return gto.M(
        atom=[[symbol, coord] for symbol, coord in atoms],
        unit="Bohr",
        basis=shells,
        charge=case["charge"],
        spin=0,
        cart=False,
        verbose=0,
    )


def pyscf_mo(case: dict, p: dict) -> numpy.ndarray:
    """The point's binary orbitals in PySCF's AO order, Loewdin-orthonormalized
    in PySCF's overlap (they are already, to the integrals' rounding)."""
    atoms = p["atoms"]
    mol = pyscf_molecule(case, atoms)
    shells = pyscf_basis(case["basis"][1], {symbol for symbol, _ in atoms})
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
    return mo @ (vectors * values**-0.5) @ vectors.T


def minimum_gate(label: str, case: dict, p: dict) -> float:
    """The point's CASSCF at a minimum (#3712): the coupled orbital-CI
    Hessian of PySCF's DF-CASSCF over the same fit at its orbitals
    (`pyscf_mo`), its least eigenvalue over STABLE_CURVATURE."""
    mol = pyscf_molecule(case, p["atoms"])
    mo = pyscf_mo(case, p)
    auxbasis = pyscf_basis(AUX[1], {symbol for symbol, _ in p["atoms"]})
    mf = fitted_scf(mol, auxbasis, mo)
    nroots = case["nroots"]
    mc = casscf(mf, NCAS, NELECAS, [1.0 / nroots] * nroots, auxbasis)
    return coupled_minimum(label, mc, mo)


class Runner(stencil.Runner):
    """`stencil.Runner` over this script's configs, a run a scheme, each
    point's CASSCF gated at a minimum."""

    def point(self, label: str, atoms, case: dict, schemes, start) -> dict:
        where = self.runs / label
        first = None
        found = {"atoms": atoms, "gradients": {}, "states": {}}
        for scheme in schemes:
            text = config_text(case, scheme, first is None, start is not None)
            out = self.run(
                where / scheme,
                atoms,
                text,
                start if first is None else first.resolve(),
            )
            first = first or out
            record = json.loads((out / "gradient.json").read_text())
            response = json.loads((out / "nevpt2_response.json").read_text())
            assert record["root"] == 0 and record["contraction"] == scheme
            found["gradients"][scheme] = numpy.load(out / "gradient.npy").ravel()
            qd = response.get("quasi_degenerate") or {}
            found["states"][scheme] = {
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
        found["curvature"] = minimum_gate(label, case, found)
        return found


def guarded(case: dict, p0: dict, p: dict, schemes, name: str) -> dict:
    """`open_shell_nevpt2_hessian_reference.guarded`'s guard over `case`."""
    ncore = p0["casscf"]["n_core"]
    assert p["casscf"]["n_core"] == ncore, f"{name}: the core moved"
    s, active = stencil.overlaps(p0, p, ncore, spin_case(case))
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
    assert found["gradient_norm"] < CONV_TOL_GRAD, f"{name}: ||g|| {found}"
    for scheme in schemes:
        a, b = p0["states"][scheme], p["states"][scheme]
        if a["eigenvalues"] is not None:
            e0, e = numpy.array(a["eigenvalues"]), numpy.array(b["eigenvalues"])
            gap = float(numpy.diff(e0).min())
            move = float(numpy.abs(e - e0).max())
            mix = float(numpy.abs(numpy.subtract(b["mix"], a["mix"])).max())
            assert move < gap / 4, f"{name} {scheme}: H_eff's eigenvalues moved {move}"
            assert mix < stencil.MIX, f"{name} {scheme}: the mix moved {mix}"
            found["state_move"] = max(found["state_move"], move)
            found["mix_move"] = max(found["mix_move"], mix)
        if scheme == "pc":
            assert b["dropped"] == a["dropped"], f"{name} {scheme}: PC's cut moved"
    return found


def scheme_hessian(runner: Runner, name: str, case: dict, p0: dict, scheme: str):
    """`scheme`'s Hessian at R0: every column's ladder, its noise, the
    judged entries and the symmetrized Hessian with its bars."""
    atoms, step = case["atoms"], case["step"]
    n = 3 * len(atoms)
    disps = stencil.displacements(step)
    start = p0["output"].resolve()
    where = f"{name}/{scheme}"
    guards, columns = [], []
    for j in range(n):
        at = {}
        for o in disps:
            k = round(o / step * 4)
            d = numpy.zeros(n)
            d[j] = o
            moved = derivative.moved(atoms, d.reshape(-1, 3))
            p = runner.point(f"{where}/d{j}/{k:+d}", moved, case, [scheme], start)
            guards.append(guarded(case, p0, p, [scheme], f"{where} d{j} {k:+d}"))
            at[o] = p["gradients"][scheme]
        columns.append(at)
        print(f"{where}: column {j} done, {runner.count} runs", flush=True)
    spread, restarts = [], []
    for j in range(min(stencil.NOISE_DIRECTIONS, n)):
        for sign in (-1, 1):
            began = runner.runs / where / f"d{j}" / f"{sign * 4:+d}" / scheme
            p = runner.point(
                f"{where}/noise/d{j}{'+' if sign > 0 else '-'}",
                atoms,
                case,
                [scheme],
                (began / "fbf_output").resolve(),
            )
            restarts.append(guarded(case, p0, p, [scheme], f"{where} restart"))
            spread.append(p["gradients"][scheme] - p0["gradients"][scheme])
    sigma = float(numpy.sqrt(numpy.mean(numpy.square(numpy.array(spread)))))
    floor = stencil.floor_of(sigma, step)
    entries, failures = [], []
    for j, at in enumerate(columns):
        e = stencil.entry_of(
            f"{name} d{j}", (scheme, 0), stencil.ladder_of(at, step), floor
        )
        e["direction"] = j
        e["points"] = [at[o].tolist() for o in disps]
        failures += e["failures"]
        entries.append(e)
    entry = {"directions": entries}
    symmetry = stencil.symmetry(entry)
    failures += symmetry.pop("misses")
    estimate = numpy.array(symmetry["bar"])
    worst = max(x for e in entries for x in e["error_estimate"])
    print(
        f"{name} {scheme}: sigma_g {sigma:.1e}, floor {floor:.1e}, worst estimate "
        f"{worst:.2e}, asymmetry {symmetry['max_asymmetry']:.1e}, translation "
        f"{symmetry['translation']:.1e}",
        flush=True,
    )
    return (
        {
            "hessian": symmetry["hessian"],
            "bar": (BAR_FACTOR * estimate + BAR_FLOOR).tolist(),
            "error_estimate": estimate.tolist(),
            "max_asymmetry": symmetry["max_asymmetry"],
            "translation": symmetry["translation"],
            "step": step,
            "gradient": p0["gradients"][scheme].tolist(),
            "noise": {
                "sigma_g": sigma,
                "floor": floor,
                "differences": [x.tolist() for x in spread],
            },
            "columns": entries,
            "worst_estimate": worst,
        },
        guards + restarts,
        failures,
    )


def anchor_direction(atoms) -> numpy.ndarray:
    """The seeded unit direction, rigid motions about the centroid
    projected out, `derivative.rigid_free_direction`'s at SEED."""
    coords = numpy.array([r for _, r in atoms], dtype=float)
    d = numpy.random.default_rng(SEED).standard_normal(coords.size)
    centred = coords - coords.mean(axis=0)
    rigid = []
    for axis in numpy.eye(3):
        rigid.append(numpy.tile(axis, len(atoms)))
        rigid.append(numpy.cross(axis, centred).ravel())
    q, _ = numpy.linalg.qr(numpy.array(rigid).T)
    d -= q @ (q.T @ d)
    return d / numpy.linalg.norm(d)


def anchor(name: str, case: dict, p0: dict) -> dict:
    """R0's analytic SC and PC gradients along a seeded direction against
    the Richardson central difference of PySCF's and block2's re-converged
    energies (the module's "The anchor")."""
    atoms = case["atoms"]
    symbols = {symbol for symbol, _ in atoms}
    auxbasis = pyscf_basis(AUX[1], symbols)
    mol0 = pyscf_molecule(case, atoms)
    mf0 = run_rhf(name, mol0)
    start = pyscf_mo(case, p0)
    _, mo0, e0, ci0 = polished(name, mf0, start, NCAS, NELECAS, auxbasis)
    ref = nevpt2_at(name, mol0, auxbasis, mo0, NCAS, NELECAS, 0, e0, False)
    ncore = (mol0.nelectron - NELECAS) // 2
    energies = {"casscf": e0, "sc": e0 + ref["sc"], "pc": e0 + ref["pc"]}
    same = {
        "casscf": abs(p0["casscf"]["energies"][0] - e0),
        **{s: abs(p0["states"][s]["energy"] - energies[s]) for s in SCHEMES},
    }
    print(f"{name}: R0 against PySCF and block2 {same}", flush=True)
    for key, miss in same.items():
        assert miss < SAME_ENERGY, f"{name}: R0's {key} energy off by {miss}"
    d = anchor_direction(atoms)
    coords = numpy.array([r for _, r in atoms], dtype=float)
    central = {s: [] for s in SCHEMES}
    worst = {"subspace": 0.0, "ci": 0.0}
    act = slice(ncore, ncore + NCAS)
    for h in ANCHOR_STEPS:
        pair = {}
        for sign in (-1, 1):
            moved = [
                (symbol, tuple(r))
                for (symbol, _), r in zip(
                    atoms, coords + sign * h * d.reshape(-1, 3), strict=True
                )
            ]
            mol = pyscf_molecule(case, moved)
            mf = run_rhf(name, mol)
            _, mo, e, ci = polished(
                name, mf, carried(mo0, mol), NCAS, NELECAS, auxbasis
            )
            cross = gto.intor_cross("int1e_ovlp", mol0, mol)
            s = mo0[:, act].T @ cross @ mo[:, act]
            subspace = 1 - numpy.linalg.svd(s, compute_uv=False).min()
            ci_miss = 1 - abs(float(fci.addons.overlap(ci0, ci, NCAS, (1, 1), s)))
            assert subspace < SUBSPACE_TOL, f"{name}: active subspace by {subspace}"
            assert ci_miss < CI_TOL, f"{name}: CI overlap off 1 by {ci_miss}"
            worst["subspace"] = max(worst["subspace"], float(subspace))
            worst["ci"] = max(worst["ci"], float(ci_miss))
            at = nevpt2_at(name, mol, auxbasis, mo, NCAS, NELECAS, 0, e, False)
            assert at["kept"] == ref["kept"], f"{name}: PC keeps {at['kept']} modes"
            pair[sign] = {"sc": e + at["sc"], "pc": e + at["pc"]}
        for s in SCHEMES:
            central[s].append((pair[1][s] - pair[-1][s]) / (2 * h))
    found = {
        "direction": d.tolist(),
        "steps": list(ANCHOR_STEPS),
        "energies": energies,
        "same_energy": same,
        "guard": worst,
    }
    for s in SCHEMES:
        coarse, middle, fine = central[s]
        richardson = (4 * fine - middle) / 3
        estimate = abs(richardson - (4 * middle - coarse) / 3)
        analytic = float(numpy.dot(p0["gradients"][s], d))
        miss = abs(analytic - richardson)
        bar = ANCHOR_FACTOR * estimate + ANCHOR_FLOOR
        print(
            f"{name} {s}: g . d {analytic:.12f}, difference {richardson:.12f}, "
            f"miss {miss:.2e}, estimate {estimate:.2e}, bar {bar:.2e}",
            flush=True,
        )
        assert estimate < ANCHOR_BAR, f"{name} {s}: anchor estimate {estimate}"
        assert miss < bar, f"{name} {s}: g . d off the difference by {miss}"
        found[s] = {
            "central": central[s],
            "richardson": richardson,
            "estimate": estimate,
            "analytic": analytic,
            "miss": miss,
            "bar": bar,
        }
    return found


def fnv1a64(paths) -> str:
    """FNV-1a (64-bit) over the files' bytes in order, as 16 hex digits:
    `rhf_cubic_reference.fnv1a64`'s, which the host guard recomputes."""
    value = 0xCBF29CE484222325
    for path in paths:
        for byte in (ROOT / path).read_bytes():
            value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def xyz_text(name: str, atoms) -> str:
    """`<name>.xyz`, in Angstrom, every digit kept."""
    lines = [str(len(atoms)), f"{name}: light_nevpt2_hessian_reference.py's, bohr"]
    for symbol, position in atoms:
        a = derivative.ANGSTROM_PER_BOHR
        lines.append(" ".join([symbol, *(repr(c * a) for c in position)]))
    return "\n".join(lines) + "\n"


def case_file(runner: Runner, name: str, case: dict) -> dict:
    atoms = case["atoms"]
    p0 = runner.point(f"{name}/r0", atoms, case, list(SCHEMES), None)
    found, guards, failures = {}, [], []
    for scheme in SCHEMES:
        h, g, f = scheme_hessian(runner, name, case, p0, scheme)
        h["state"] = 0
        found[scheme] = h
        guards += g
        failures += f
    worst = {
        key: (min if key in ("root_match", "active_overlap", "curvature") else max)(
            g[key] for g in guards
        )
        for key in guards[0]
    }
    worst["curvature"] = min(worst["curvature"], p0["curvature"])
    estimate = max(found[s]["worst_estimate"] for s in SCHEMES)
    for f in failures:
        print("FAILED", f, flush=True)
    assert not failures, f"{name}: {len(failures)} ladders failed: nothing written"
    assert estimate < stencil.ERROR_BAR, f"{name}: an estimate {estimate} over the bar"
    out = {
        "description": (
            f"{name}: the whole Cartesian Hessian of this tree's analytic "
            f"{'QD state 0 ' if case['qd'] else 'one-root '}SC- and PC-NEVPT2 "
            f"gradient, CAS(2,2), {case['basis'][0]} / cc-pVDZ-JKFIT, by a "
            "fourth-order central "
            "stencil at h, h/2 and h/4, every point re-converged from R0's files "
            "through the guard and gated at a coupled-Hessian minimum; the finest "
            "rung symmetrized, each element's bar twice its ladder's error "
            "estimate plus 1e-7. Hartree, bohr; flattened atom-major"
        ),
        "name": name,
        "basis": case["basis"][0],
        "aux_basis": AUX[0],
        "charge": case["charge"],
        "atoms": [[s, list(r)] for s, r in atoms],
        "ncas": NCAS,
        "nelecas": NELECAS,
        "nroots": case["nroots"],
        "quasi_degenerate": case["qd"],
        "weights": p0["casscf"]["weights"],
        "energies": {"casscf": p0["casscf"]["energies"][0]},
        "reference": {"casscf_energies": p0["casscf"]["energies"]},
        "gradient_norm": p0["casscf"]["gradient_norm"],
        "ncore": p0["casscf"]["n_core"],
        "config": config_text(case, "sc", True, True),
        "states": {s: p0["states"][s] for s in SCHEMES},
        "guard": worst,
        "worst_estimate": estimate,
    }
    for s in SCHEMES:
        out[s] = {"states": [found[s]]} if case["qd"] else found[s]
    if case["anchor"]:
        out["anchor"] = anchor(name, case, p0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--binary", type=pathlib.Path, default=ROOT / "target/release/free-breakfast"
    )
    parser.add_argument("--runs", type=pathlib.Path, help="keep and reuse the runs")
    parser.add_argument(
        "--time", action="store_true", help="time one point a case, write nothing"
    )
    args = parser.parse_args()
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="light_nevpt2_hessian_") as scratch:
        runs = args.runs if args.runs else pathlib.Path(scratch)
        runner = Runner(args.binary.resolve(), runs.resolve())
        if args.time:
            total = 0.0
            for name, case in CASES.items():
                p0 = runner.point(
                    f"{name}/r0", case["atoms"], case, list(SCHEMES), None
                )
                before = (runner.seconds, runner.count, time.monotonic())
                d = numpy.zeros(3 * len(case["atoms"]))
                d[0] = case["step"]
                moved = derivative.moved(case["atoms"], d.reshape(-1, 3))
                p = runner.point(
                    f"{name}/sc/d0/+4", moved, case, ["sc"], p0["output"].resolve()
                )
                one = time.monotonic() - before[2]
                n = 3 * len(case["atoms"])
                points = len(SCHEMES) * (8 * n + 2 * stencil.NOISE_DIRECTIONS)
                total += points * one
                change = float(
                    numpy.abs(p["gradients"]["sc"] - p0["gradients"]["sc"]).max()
                )
                print(
                    f"{name}: a displaced point {one:.2f} s with its gate, {points} "
                    f"points, {points * one / 60:.1f} min; the gradient moved "
                    f"{change:.1e} at {case['step']} bohr",
                    flush=True,
                )
            print(f"about {total / 60:.1f} min in all, the anchor apart")
            return
        files = {name: case_file(runner, name, case) for name, case in CASES.items()}
        print(f"{runner.count} runs, {runner.seconds:.0f} s", flush=True)
    if runner.card is None:
        raise SystemExit("no run recorded its card: rerun without the kept runs")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, doc in files.items():
        (OUT / f"{name}.xyz").write_text(xyz_text(name, CASES[name]["atoms"]))
        inputs = [
            "tools/emit/light_nevpt2_hessian_reference.py",
            *INPUTS,
            f"data/basis/{CASES[name]['basis'][1]}",
            f"steps/tests/data/nevpt2_hessian_light/{name}.toml",
        ]
        doc["inputs"] = {"files": inputs, "hash": fnv1a64(inputs)}
        doc["stencil"] = {
            "offsets": list(stencil.OFFSETS),
            "weights": list(stencil.WEIGHTS),
            "ratio_window": list(stencil.RATIO_WINDOW),
            "floor_factor": stencil.FLOOR_FACTOR,
            "noise_directions": stencil.NOISE_DIRECTIONS,
            "error_bar": stencil.ERROR_BAR,
            "bar_factor": BAR_FACTOR,
            "bar_floor": BAR_FLOOR,
            "conv_tol_grad": CONV_TOL_GRAD,
            "response_tolerance": RESPONSE_TOLERANCE,
            "match": stencil.MATCH,
            "stable_curvature": STABLE_CURVATURE,
        }
        doc["provenance"] = {
            "command": COMMAND,
            "card": runner.card,
            "backend": derivative.backend(runner.card),
            "revision": stencil.git("rev-parse", "--short=12", "HEAD"),
            "pyscf": pyscf.__version__,
            "block2": version("block2"),
        }
        (OUT / f"{name}.json").write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {OUT / name}.json", flush=True)
    print(f"{time.monotonic() - began:.0f} s in all")


if __name__ == "__main__":
    main()
