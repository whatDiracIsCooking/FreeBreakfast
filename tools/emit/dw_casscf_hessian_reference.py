#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/dw_casscf_hessian.json: the dynamically
weighted DF-CASSCF Hessian's references (docs/casscf_hessian.md, "Dynamic
weights"), each root's H_I . d along two committed random unit
displacements d, of `dw_casscf_derivatives.json`'s skew H2CO, CAS(4,3),
two singlets, cc-pVDZ over cc-pVDZ-JKFIT, at beta = 3 and 10 Eh^-1.

PySCF has no dynamically weighted method, and a second difference of
energies at 1e-10 is only good to 4e-6 at h = 5e-3, so H_I . d is a first
difference of an analytic gradient from other code: the dense dynamically
weighted relaxed gradient of `casscf_hessian_prototype.py` (its `Solver`
at sech^2 weights, `relaxed_gradient`: the mix v = e_I + u, z by Woodbury
over Y = A^-1 G), whose pieces are imported, not copied.

**R0.** Each beta's fixed point is `dw_casscf_derivatives.json`'s: its
orbitals (the .npy, read back from the tree's AO order and normalization
into PySCF's), its signed CI and its weights start the prototype's Newton
on F = sum_r w_r(E) grad E_r, the weights re-set from the roots at every
step, to max |F| < 1e-12. Its energies and weights must be the file's to
1e-9 (`checks.start`).

**The guard.** At R0, each root's d . grad E_I from the analytic gradient
against the file's five-point difference along its one direction, within
that record's own error estimate, or nothing is written
(`checks.gradient_guard`, the largest miss over the estimate).

**The differences.** Along `casscf_nac_reference.direction`'s
displacement (read from the source file) and a second seeded by
DIRECTION_SEED (read from this file when it is in the tree, both checked
to their seeds to SEED_AGREEMENT: the normalization rounds differently
across platforms), Newton
is re-converged at R0 + k h d, k = -2, -1, 1, 2, from R0's orbitals
(Lowdin) and CI with R0's dynamic Jacobian A + G W' G^T, to max |F| <
1e-11 (the weights are the roots' sech^2 at every point by construction),
each root checked to be R0's; the analytic gradient there gives, per root,

- H_I . d, the Richardson (five-point) difference over h and 2h, and
- the three-point value over +-h, recorded beside it.

**Error estimates.** Each root and direction's estimate is
max |five-point - three-point| over the 3 n_atom components (the
`casscf_stretched_reference.py --part directional` convention), the
three-point value's h^2 truncation, which bounds the five-point one's. The
tool refuses to write one over ERROR_BAR = 1e-7 hartree/bohr^2, the
gradient's 1e-10 over h = 1e-3 (`docs/mp2_hessian.md`'s bar for the same
construction). At h = 1e-3 and at 2.5e-4 an estimate was over it, so h
is 6.25e-5 (STEP's comment), as `casscf_stretched_reference.py` halved
its own.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/dw_casscf_hessian_reference.py

Re-run it to regenerate; the file is never hand-edited. A rerun agrees to
threaded rounding, not byte for byte.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pyscf
from pyscf import lib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import casscf_hessian_prototype as proto  # noqa: E402
import casscf_nac_reference as nac  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
SOURCE = "dw_casscf_derivatives.json"
STEM = "dw_casscf_hessian"
COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/dw_casscf_hessian_reference.py"
)

# The prototype's case form of the skew H2CO (its atoms are the same).
CASE = {
    "name": "h2co_skew_ccpvdz_dw2",
    "atoms": nac.FORMALDEHYDE_SKEW,
    "basis": "cc-pVDZ.json",
    "ncas": 3,
    "nelecas": (2, 2),
}
# casscf_nac_reference's case keys, for its `direction` and `tree_orbitals`.
NAC_CASE = {"atoms": nac.FORMALDEHYDE_SKEW, "basis": "cc-pvdz"}
NROOTS = 2
BETAS = [3.0, 10.0]
DIRECTION_SEED = 3101
# The Richardson step h (bohr; the points are +-h, +-2h). At 1e-3 root 0's
# estimate at beta 3 along the first direction is 2.1e-7, and at 2.5e-4
# root 1's at beta 10 along the second 5.1e-7 (its H . d the largest,
# 1.5), both over ERROR_BAR: the plain difference's h^2 truncation, the
# points' |F| under 1e-12 and H . d's sum over atoms 1e-10. So h is a
# quarter of that again: the truncation 16 times less, the rounding, |F|
# over h, near 1e-8.
STEP = 6.25e-5
# Newton's stopping rule on max |F|, at R0 and at a displaced point.
R0_GRADIENT = 1e-12
DISPLACED_GRADIENT = 1e-11
# The most a recorded estimate may be (hartree/bohr^2), the start's
# agreement with the source file, and a displaced point's |F| (2-norm).
ERROR_BAR = 1e-7
START_AGREEMENT = 1e-9
GRADIENT_BAR = 1e-10


# How far a direction read from a committed file may be from its seed's
# recomputation: the normalization's rounding, a few ulp of a unit vector's
# components, which differs across platforms (aarch64's is 1.1e-16 off the
# x86-written source file's, #6779).
SEED_AGREEMENT = 1e-15


def directions(source: dict) -> list[np.ndarray]:
    """The source file's direction, then one seeded by DIRECTION_SEED, both
    read from committed files: the second from this tool's own output when
    it is in the tree, so a rerun on another platform takes the same bits.
    Each is checked against its seed's recomputation to SEED_AGREEMENT."""
    first = np.array(source["direction"])
    assert np.abs(first - nac.direction(NAC_CASE)).max() < SEED_AGREEMENT
    d = np.random.default_rng(DIRECTION_SEED).standard_normal(first.shape)
    second = d / np.linalg.norm(d)
    committed = DATA / f"{STEM}.json"
    if committed.is_file():
        doc = json.loads(committed.read_text())
        if doc.get("direction_seed") == DIRECTION_SEED:
            read = np.array(doc["cases"][0]["directions"][1]["direction"])
            assert np.abs(read - second).max() < SEED_AGREEMENT
            second = read
    return [first, second]


def pyscf_orbitals(geom, c_tree: np.ndarray) -> np.ndarray:
    """The tree's orbitals back in PySCF's AO order and normalization:
    `tree_orbitals` is a fixed row map P (rows permuted, scaled), P c."""
    p = nac.tree_orbitals(NAC_CASE, geom.mol, np.eye(geom.nao))
    return np.linalg.solve(p, c_tree)


def reference_point(source: dict, record: dict, x0: np.ndarray):
    """R0 from the source's orbitals, CI and weights; the solver, the point
    (its derivative integrals made) and its start check."""
    geom = proto.Geometry(CASE, x0, 1)
    c = pyscf_orbitals(geom, np.load(DATA / record["arrays"]["c"]))
    model = proto.Model(CASE, geom.nao, geom.mol.nelectron, record["weights"])
    assert model.thetas == [(0, 1)], model.thetas
    v = model.basis([np.array(ci) for ci in record["ci"]])
    solver = proto.Solver(model, record["beta"])
    ref = proto.newton(solver, geom, c, v, None, R0_GRADIENT, refresh=True)
    model.weights = solver.weights(ref)
    energies = np.diag(ref.hmat())
    start = max(
        float(np.abs(energies - record["energies"]).max()),
        float(np.abs(model.weights - record["weights"]).max()),
    )
    assert start < START_AGREEMENT, f"beta {record['beta']}: start {start}"
    ref.derivatives()
    return solver, ref, start


def gradients(solver, point) -> np.ndarray:
    """Every root's analytic dynamically weighted gradient, [root, 3 n]: the
    coordinates' components of the prototype's perturbations, whose three
    field components follow them (51ad783cc) and are not this file's."""
    a = point.hessian(np.diag(solver.weights(point)))
    n = point.geom.n
    return np.array(
        [proto.relaxed_gradient(solver, point, r, a)[0][:n] for r in range(NROOTS)]
    )


def displaced_point(solver, ref, coords, jac):
    """`relaxed` (R0's orbitals carried by Lowdin, the roots checked and
    phased) with its |F| and weights."""
    point = proto.relaxed(solver, ref, coords, jac)
    point.derivatives()
    f = float(np.linalg.norm(solver.residual(point)))
    assert f < GRADIENT_BAR, f"a displaced point's |F| {f}"
    return point, f


def beta_reference(source: dict, record: dict, step: float) -> dict:
    beta = record["beta"]
    x0 = np.array([r for _, r in CASE["atoms"]], dtype=float)
    began = time.perf_counter()
    solver, ref, start = reference_point(source, record, x0)
    g0 = gradients(solver, ref)
    print(
        f"beta {beta}: R0 in {time.perf_counter() - began:.0f} s, "
        f"weights {solver.weights(ref)}",
        flush=True,
    )

    # The guard: d . grad E_I against the source's differences.
    d0 = np.array(source["direction"])
    guard = 0.0
    for r, want in enumerate(record["gradient"]):
        miss = abs(float(g0[r] @ d0.ravel()) - want["directional"])
        print(
            f"beta {beta}: root {r}'s d . grad E off the source by {miss:.2e} "
            f"(its estimate {want['error_estimate']:.2e})",
            flush=True,
        )
        assert miss < want["error_estimate"], f"beta {beta} root {r}: guard {miss}"
        guard = max(guard, miss / want["error_estimate"])

    jac = solver.jacobian(ref)
    n_atom = len(CASE["atoms"])
    found = []
    worst_f = 0.0
    for j, d in enumerate(directions(source)):
        grads = {}
        for k in (-2, -1, 1, 2):
            t1 = time.perf_counter()
            point, f = displaced_point(solver, ref, x0 + k * step * d, jac)
            grads[k] = gradients(solver, point)
            worst_f = max(worst_f, f)
            print(
                f"beta {beta}: direction {j} point {k:+d}h in "
                f"{time.perf_counter() - t1:.0f} s, |F| {f:.1e}",
                flush=True,
            )
        five = (grads[-2] - 8 * grads[-1] + 8 * grads[1] - grads[2]) / (12 * step)
        three = (grads[1] - grads[-1]) / (2 * step)
        roots = []
        for r in range(NROOTS):
            estimate = float(np.abs(five[r] - three[r]).max())
            translation = float(np.abs(five[r].reshape(n_atom, 3).sum(0)).max())
            print(
                f"beta {beta}: direction {j} root {r}: max |H d| "
                f"{np.abs(five[r]).max():.3e}, error estimate {estimate:.2e}, "
                f"sum over atoms {translation:.1e}",
                flush=True,
            )
            assert estimate < ERROR_BAR, f"beta {beta} root {r}: estimate {estimate}"
            roots.append(
                {
                    "root": r,
                    "hessian_direction": five[r].reshape(n_atom, 3).tolist(),
                    "three_point": three[r].reshape(n_atom, 3).tolist(),
                    "error_estimate": estimate,
                    "translation": translation,
                }
            )
        found.append({"direction": d.tolist(), "roots": roots})

    weights = solver.weights(ref)
    energies = np.diag(ref.hmat())
    checks = {
        "start": start,
        "gradient_guard": guard,
        "r0_residual": float(np.linalg.norm(solver.residual(ref))),
        "displaced_residual": worst_f,
        "error_estimate": max(r["error_estimate"] for f in found for r in f["roots"]),
    }
    print(f"beta {beta}:", json.dumps(checks), flush=True)
    return {
        "beta": beta,
        "weights": weights.tolist(),
        "energies": energies.tolist(),
        "gradient": [g.reshape(n_atom, 3).tolist() for g in g0],
        "directions": found,
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=DATA, help="directory")
    parser.add_argument("--beta", type=float, action="append", help="only these")
    parser.add_argument("--step", type=float, default=STEP, help="bohr")
    args = parser.parse_args()
    betas = args.beta or BETAS
    if (args.beta or args.step != STEP) and args.out == DATA:
        raise SystemExit("a subset of the betas or a step: pass --out")
    args.out.mkdir(parents=True, exist_ok=True)
    # As the prototype's main: PySCF's OpenMP over the CI's tiny strings is
    # all thread start-up; numpy's BLAS keeps OMP_NUM_THREADS.
    lib.num_threads(1)
    began = time.perf_counter()

    source = json.loads((DATA / SOURCE).read_text())
    by_beta = {c["beta"]: c for c in source["cases"]}
    written = [beta_reference(source, by_beta[b], args.step) for b in betas]
    doc = {
        "description": "Dynamically weighted DF-CASSCF Hessian references of "
        "the skew H2CO, CAS(4,3), two singlets (w_r = sech^2(beta (E_r - "
        "E_0)) / sum_s sech^2(beta (E_s - E_0))), over this tree's "
        "data/basis and data/aux_basis files. Per beta, the fixed point of "
        "dw_casscf_derivatives.json re-converged by the dense prototype's "
        "Newton, each root's analytic gradient there, and, along each "
        "direction d, each root's H_I . d by a Richardson central "
        "difference (h, 2h) of the dense analytic dynamically weighted "
        "gradient, re-converged at each point, with the three-point value "
        "and the error estimate max |five - three|. Hartree, bohr; "
        "orbitals are dw_casscf_derivatives_beta<b>_c.npy",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "command": COMMAND,
        },
        "name": CASE["name"],
        "from": SOURCE,
        "basis": source["basis"],
        "aux_basis": source["aux_basis"],
        "atoms": source["atoms"],
        "ncore": source["ncore"],
        "ncas": source["ncas"],
        "nelecas": source["nelecas"],
        "direction_seed": DIRECTION_SEED,
        "step": args.step,
        "error_bar": ERROR_BAR,
        "cases": written,
    }
    manifest = args.out / f"{STEM}.json"
    manifest.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {manifest} in {time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main()
