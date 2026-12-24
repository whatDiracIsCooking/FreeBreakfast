#!/usr/bin/env python3
"""Write fb-grid's Kohn-Sham response goldens (.../tests/data/ks_response*).

The response of `reference_ks_scf.py`'s density-fitted closed-shell SCFs
(its molecules, functionals, SSF grid at level 1 and cutoffs), at the
converged D it stored, `ks_scf_<name>_<functional>_level1_dm.npy`. Per
molecule and functional:

- the static dipole polarizability, a dense solve of the coupled-perturbed
  equations;
- the lowest singlet excitation energies, Tamm-Dancoff (TDA) and full
  (TDDFT), by dense diagonalizations;
- the nuclear Hessian: the five-point difference of the DF-RKS gradient with
  the grid's and the fitting set's responses (`grid_response`,
  `auxbasis_response`), the SCF reconverged and the grid rebuilt at every
  displaced geometry;
- PySCF's analytic Hessian, `fixed_grid_hessian`, which is no reference.

**The analytic Hessian is not the derivative of the gradient.** At 2.14.0
the `grid_response` of `pyscf.hessian.rks` covers the VV10 term alone: the
semilocal part holds the points and their weights fixed.
`grid_response_gap` is its largest difference from the golden.

**A and B are PySCF's, over the fitted integrals.** `tdscf.rhf.get_ab`
transforms the exact four-index integrals whatever the SCF's, which are not
the integrals of a density-fitted response; its `ao2mo` is replaced here by
the fitting's own. `ab_error` holds the two against PySCF's fitted response
(`TDDFT.gen_vind`) on a seeded random vector.

**The analytic Hessian's Krylov solver** (`lib.krylov`) stops short of its
tolerance, so it is restarted on its true residual until that is under
`KRYLOV_TOL`.

**The checks**, each refused past its bar and recorded in the header:

- `energy`, one evaluation at the stored D, is `ks_scf.json`'s to 1e-12.
- `ab_error`, relative to the product's largest element (`AB_BAR`).
- `field_error`: the polarizability, every element, against the five-point
  difference of the SCF's dipole in a field, at `FIELD_STEP` and twice it
  (`FIELD_BAR`).
- `asymmetry` and `translation`: the Hessian golden's largest `H - H^T` and
  its rows' largest sum over the atoms (`HESSIAN_BAR`).

    uv run --group tools python tools/grid/reference_ks_response.py          # write
    uv run --group tools python tools/grid/reference_ks_response.py --check  # compare

`--check` regenerates every `ks_response*` file into a temporary directory,
every check above included, and compares it with the committed one: the
energies at 1e-12 relative, the polarizabilities and excitations at
`RESPONSE_BAR`, the two Hessians at `HESSIAN_BAR` and `ANALYTIC_BAR`, and
the rest as `reference.py` does; the checks' own errors are rounding and are not
compared. Each process runs one thread, `--processes` of them (2 by
default); either mode is 360 displaced SCFs with their gradients and 108 in
a field. `--only NAME` takes one molecule, and only prints.
experimental/grid/tests/data/README.md documents every file.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import pathlib
import sys
import tempfile
import time
import types

# Before numpy loads its BLAS: one thread to a process, the processes in
# parallel; a caller's own setting wins.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np  # noqa: E402
import pyscf  # noqa: E402
import reference  # noqa: E402
import reference_ks_scf as ks_scf  # noqa: E402
from pyscf import lib  # noqa: E402
from pyscf.dft import libxc  # noqa: E402
from pyscf.tdscf import rhf as tdrhf  # noqa: E402
from pyscf.tdscf import rks as tdrks  # noqa: E402

OUT = reference.OUT
PREFIX = "ks_response"
LEVEL = 1

# The excitations kept: at least this many of each kind, and on to the first
# gap over MULTIPLET_GAP (hartree), so that no multiplet is cut.
MIN_STATES = 10
MULTIPLET_GAP = 1e-4

# The Hessian's step (bohr). The five-point rule multiplies a gradient's
# error by at most (1 + 8 + 8 + 1) / 12h = 750 bohr^-1; the SCFs stop at a
# commutator of 1e-10, which leaves their gradients good to 1e-9.
HESSIAN_STEP = 2e-3
HESSIAN_BAR = 1e-6
# The field's step (a.u.). The same rule is 1500 there, over dipoles good to
# about 6e-9 (D's error, `reference_ks_scf.py`'s DM_BAR's 3e-9, over its
# trace with r); the truncation is h^4, 1e-12 times a fourth derivative.
FIELD_STEP = 1e-3
FIELD_BAR = 1e-5
OFFSETS = [-2, -1, 1, 2]
# A and B against PySCF's fitted response, relative.
AB_BAR = 1e-10
# The dense eigensolve of (A-B)^1/2 (A+B) (A-B)^1/2: its eigenvalues are
# omega^2, to n eps of its norm. The worst is H2S' (n = 171, the norm sulfur's
# 1s at 89 hartree squared), 3e-10 hartree^2; over 2 omega, omega >= 0.22,
# 7e-10 hartree. TDA and the polarizability's solve are better conditioned.
RESPONSE_BAR = 1e-9
# The analytic Hessian's coupled-perturbed residual, and the bar on a rerun:
# the residual over the smallest gap (0.126 hartree), times the right-hand
# side it contracts with, of order 10.
KRYLOV_TOL = 1e-10
ANALYTIC_BAR = 1e-8
SEED = 6044

# Rounding over a step, or of a residual: held by a bar, never compared.
UNCOMPARED = {
    "ab_error",
    "field_error",
    "asymmetry",
    "translation",
    "grid_response_gap",
}
RESPONSES = {"polarizability", "tda", "tddft"}

KRYLOV = lib.krylov


def krylov(aop, b, *args, **kwargs):
    """`lib.krylov` for `(1 + aop) x = b`, restarted on its residual, each
    time scaled to 1: the solver drops a vector by its absolute norm."""
    x = np.zeros_like(b)
    residual = b
    for _ in range(20):
        size = np.abs(residual).max()
        step = KRYLOV(aop, residual / size, *args, **kwargs)
        x = x + size * step.reshape(b.shape)
        residual = b - x - aop(x).reshape(b.shape)
        if np.abs(residual).max() <= KRYLOV_TOL:
            return x
    raise SystemExit(f"the Krylov solver stalls at {np.abs(residual).max()!r}")


def start() -> None:
    """A process's one-time setup: `reference_ks_scf.py`'s, and the solver."""
    ks_scf.start()
    lib.krylov = krylov


# ---- The tasks, each run in a process of its own ----------------------------


def at_density(name: str, functional: str, dm_tree: np.ndarray, level: int = LEVEL):
    """The RKS object at a stored D as if just converged: its energy, and
    D's own occupied and virtual spaces, each canonical in F[D]."""
    mf, layout = ks_scf.mean_field(name, functional, level)
    scale = ks_scf.ks.ao_scale(layout)
    dm = dm_tree * np.outer(scale, scale)
    veff = mf.get_veff(mf.mol, dm)
    fock = mf.get_hcore() + veff
    s, u = np.linalg.eigh(mf.get_ovlp())
    root, inverse = (u * s**0.5) @ u.T, (u * s**-0.5) @ u.T
    natural = inverse @ np.linalg.eigh(root @ dm @ root)[1]
    nocc = mf.mol.nelectron // 2
    spaces = []
    for c in (natural[:, -nocc:], natural[:, :-nocc]):
        energies, rotation = np.linalg.eigh(c.T @ fock @ c)
        spaces.append((energies, c @ rotation))
    mf.mo_energy = np.concatenate([e for e, _ in spaces])
    mf.mo_coeff = np.hstack([c for _, c in spaces])
    mf.mo_occ = np.array([2.0] * nocc + [0.0] * (len(s) - nocc))
    mf.e_tot = float(mf.energy_tot(dm, vhf=veff))
    mf.converged = True
    return mf


def fitted_ab(mf, what: str) -> tuple[np.ndarray, np.ndarray, float]:
    """PySCF's singlet A and B over the fitted integrals, each over the
    pairs `ia` (i outermost), and their error against its fitted response."""

    def general(_mol, orbitals, compact):
        return mf.with_df.ao2mo(orbitals, compact=compact)

    exact = tdrhf.ao2mo
    tdrhf.ao2mo = types.SimpleNamespace(general=general)
    try:
        a, b = tdrhf.get_ab(mf)
    finally:
        tdrhf.ao2mo = exact
    n = a.shape[0] * a.shape[1]
    a, b = a.reshape(n, n), b.reshape(n, n)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise SystemExit(f"{what}: A or B is not finite")
    x, y = np.random.default_rng(SEED).uniform(-1.0, 1.0, (2, n))
    want = tdrks.TDDFT(mf).gen_vind()[0](np.concatenate([x, y])[None])[0]
    got = np.concatenate([a @ x + b @ y, -(b @ x + a @ y)])
    error = float(np.abs(got - want).max() / np.abs(want).max())
    if not error <= AB_BAR:
        raise SystemExit(f"{what}: A and B are off PySCF's response by {error!r}")
    return (a + a.T) / 2, (b + b.T) / 2, error


def lowest(energies: np.ndarray) -> list[float]:
    """The lowest MIN_STATES, and on to the end of the last one's multiplet."""
    count = MIN_STATES
    while energies[count] - energies[count - 1] <= MULTIPLET_GAP:
        count += 1
    return energies[:count].tolist()


def respond(task) -> dict:
    """Everything that is a function of the stored D."""
    name, functional, dm_tree = task
    what = f"{name} {functional}"
    mf = at_density(name, functional, dm_tree)
    a, b, ab_error = fitted_ab(mf, what)

    tda = np.linalg.eigvalsh(a)
    root = np.linalg.cholesky(a - b)
    squared = np.linalg.eigvalsh(root.T @ (a + b) @ root)
    if not (tda[0] > 0.0 and squared[0] > 0.0):
        raise SystemExit(f"{what}: an excitation energy is not positive")

    # A field E enters as h + E . r: (A + B) U = -r, and
    # alpha = -tr(r dD), dD = 2 (C_vir U C_occ^T + h.c.).
    nocc = mf.mol.nelectron // 2
    occupied, virtual = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
    r = np.einsum("xmn,mi,na->xia", mf.mol.intor("int1e_r"), occupied, virtual)
    r = r.reshape(3, -1)
    alpha = 4.0 * r @ np.linalg.solve(a + b, r.T)

    hessian = mf.Hessian()
    if hessian.auxbasis_response != 2 or hessian.grid_response:
        raise SystemExit("PySCF's analytic Hessian has other defaults")
    hessian.max_cycle = 200
    n = 3 * mf.mol.natm
    analytic = hessian.kernel().transpose(0, 2, 1, 3).reshape(n, n)
    return {
        "energy": mf.e_tot,
        "pairs": a.shape[0],
        "ab_error": ab_error,
        "polarizability": ((alpha + alpha.T) / 2).tolist(),
        "tda": lowest(tda),
        "tddft": lowest(np.sqrt(squared)),
        "analytic": analytic,
    }


def displaced_gradient(task) -> np.ndarray:
    """dE/dR, 3N, of the SCF reconverged with one coordinate moved."""
    name, functional, dm_tree, atom, axis, offset = task
    by = offset * HESSIAN_STEP
    mf, layout = ks_scf.mean_field(name, functional, LEVEL, (atom, axis, by))
    scale = ks_scf.ks.ao_scale(layout)
    what = f"{name} {functional} atom {atom} axis {axis} {offset:+d}h"
    ks_scf.converge(mf, what, dm_tree * np.outer(scale, scale))
    gradient = mf.nuc_grad_method()
    gradient.grid_response = True
    gradient.auxbasis_response = True
    return gradient.kernel().ravel()


def field_dipole(task) -> np.ndarray:
    """-tr(D r) of the SCF in the field `offset * FIELD_STEP` along `axis`."""
    name, functional, dm_tree, axis, offset = task
    mf, layout = ks_scf.mean_field(name, functional, LEVEL)
    r = mf.mol.intor("int1e_r")
    core = mf.get_hcore() + offset * FIELD_STEP * r[axis]
    mf.get_hcore = lambda *_: core
    scale = ks_scf.ks.ao_scale(layout)
    what = f"{name} {functional} field {axis} {offset:+d}h"
    ks_scf.converge(mf, what, dm_tree * np.outer(scale, scale))
    return -np.einsum("xmn,nm->x", r, mf.make_rdm1())


def five_point(values: np.ndarray, step: float) -> np.ndarray:
    """The derivative from `values` at OFFSETS (axis 1) times `step`."""
    m2, m1, p1, p2 = np.moveaxis(values, 1, 0)
    return (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * step)


# ---- The goldens ------------------------------------------------------------


def write_all(out: pathlib.Path, processes: int, names: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    systems = {n: g for n, g in ks_scf.geometries().items() if n in names}
    keys = [(n, f) for n in systems for f in ks_scf.FUNCTIONALS]
    dms = {key: np.load(OUT / ks_scf.dm_name(*key, LEVEL)) for key in keys}
    scfs = json.loads((OUT / f"{ks_scf.PREFIX}.json").read_text())
    stored = {
        (case["name"], row["functional"]): row["energy"]
        for case in scfs["cases"]
        for row in case["scf"]
        if row["level"] == LEVEL
    }

    def timed(pool, function, tasks) -> list:
        clock = time.perf_counter()
        results = pool.map(function, tasks, chunksize=1)
        seconds = time.perf_counter() - clock
        print(f"{len(tasks)} {function.__name__}: {seconds:.0f} s", flush=True)
        return results

    with multiprocessing.get_context("spawn").Pool(processes, start) as pool:
        points = timed(pool, respond, [(*key, dms[key]) for key in keys])
        fields = [(*k, dms[k], a, o) for k in keys for a in range(3) for o in OFFSETS]
        dipoles = iter(timed(pool, field_dipole, fields))
        moves = [
            (*k, dms[k], atom, axis, offset)
            for k in keys
            for atom in range(len(systems[k[0]][0]))
            for axis in range(3)
            for offset in OFFSETS
        ]
        gradients = iter(timed(pool, displaced_gradient, moves))

    rows: dict[str, list] = {name: [] for name in systems}
    for (name, functional), row in zip(keys, points, strict=True):
        what = f"{name} {functional}"
        if not reference.close(row["energy"], stored[(name, functional)], 0.0):
            raise SystemExit(f"{what}: the energy at D is not ks_scf.json's")
        n = 3 * len(systems[name][0])
        moved = np.array([next(dipoles) for _ in range(12)]).reshape(3, 4, 3)
        alpha = np.array(row["polarizability"])
        field_error = float(np.abs(five_point(moved, FIELD_STEP).T - alpha).max())
        if not field_error <= FIELD_BAR:
            raise SystemExit(f"{what}: the field difference is off by {field_error!r}")
        moved = np.array([next(gradients) for _ in range(4 * n)]).reshape(n, 4, n)
        # Row i, column j: d/dR_j of dE/dR_i.
        hessian = five_point(moved, HESSIAN_STEP).T
        sums = hessian.reshape(n, n // 3, 3).sum(axis=1)
        asymmetry = float(np.abs(hessian - hessian.T).max())
        translation = float(np.abs(sums).max())
        if not max(asymmetry, translation) <= HESSIAN_BAR:
            raise SystemExit(f"{what}: asymmetry {asymmetry!r}, sums {translation!r}")
        analytic = row.pop("analytic")
        files = {}
        for key, array in (("hessian", hessian), ("fixed_grid_hessian", analytic)):
            file = f"{PREFIX}_{name}_{functional}_{key}.npy"
            np.save(out / file, np.ascontiguousarray(array))
            files[f"{key}_file"] = file
        gap = float(np.abs(hessian - analytic).max())
        rows[name].append(
            {
                "functional": functional,
                **row,
                "field_error": field_error,
                **files,
                "hessian_shape": [n, n],
                "asymmetry": asymmetry,
                "translation": translation,
                "grid_response_gap": gap,
            }
        )
        print(
            f"{what}: A, B {row['ab_error']:.1e}, field {field_error:.1e}, "
            f"asymmetry {asymmetry:.1e}, sums {translation:.1e}, "
            f"analytic Hessian off by {gap:.1e}; "
            f"{len(row['tda'])} TDA, {len(row['tddft'])} TDDFT",
            flush=True,
        )
    reference.write_json(
        out / f"{PREFIX}.json",
        {
            "pyscf_version": pyscf.__version__,
            "libxc_version": libxc.libxc_version(),
            "scf_file": f"{ks_scf.PREFIX}.json",
            "level": LEVEL,
            "min_states": MIN_STATES,
            "multiplet_gap": MULTIPLET_GAP,
            "hessian_step": HESSIAN_STEP,
            "field_step": FIELD_STEP,
            "bars": {
                "energy": reference.CHECK_RTOL,
                "ab": AB_BAR,
                "field": FIELD_BAR,
                "response": RESPONSE_BAR,
                "hessian": HESSIAN_BAR,
                "fixed_grid_hessian": ANALYTIC_BAR,
            },
            "cases": [
                {
                    "name": name,
                    **reference.geometry(z, xyz),
                    "responses": rows[name],
                }
                for name, (z, xyz) in systems.items()
            ],
        },
    )


# ---- --check ----------------------------------------------------------------


def off(a, b, bar: float, where: str) -> list[str]:
    """Where two arrays differ by more than `bar`, absolute."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return [f"{where}: {a.shape} != {b.shape}"]
    worst = float(np.abs(a - b).max())
    print(f"{where}: {worst:.1e} of a bar of {bar:.0e}")
    return [] if worst <= bar else [f"{where}: off by {worst!r}, over {bar!r}"]


def split(value, where: str = "", held=RESPONSES, uncompared=UNCOMPARED):
    """A header without its responses (`held`) and errors, and the responses
    by path."""
    if isinstance(value, list):
        parts = [
            split(v, f"{where}[{i}]", held, uncompared) for i, v in enumerate(value)
        ]
        return [p for p, _ in parts], {k: v for _, r in parts for k, v in r.items()}
    if not isinstance(value, dict):
        return value, {}
    plain, responses = {}, {}
    for key, v in value.items():
        if key in held:
            responses[f"{where}.{key}"] = v
        elif key not in uncompared:
            plain[key], inner = split(v, f"{where}.{key}", held, uncompared)
            responses.update(inner)
    return plain, responses


def check(processes: int) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        write_all(fresh, processes, list(ks_scf.geometries()))
        wanted = {p.name for p in fresh.iterdir()}
        have = {p.name for p in OUT.iterdir() if p.name.startswith(PREFIX)}
        diffs = [f"missing: {n}" for n in sorted(wanted - have)]
        diffs += [f"extra: {n}" for n in sorted(have - wanted)]
        for name in sorted(wanted & have):
            if name.endswith(".json"):
                a, got = split(json.loads((fresh / name).read_text()))
                b, want = split(json.loads((OUT / name).read_text()))
                diffs += reference.same_json(a, b, name)
                for path in sorted(got.keys() & want.keys()):
                    diffs += off(got[path], want[path], RESPONSE_BAR, path)
                diffs += [f"{p}: in one only" for p in sorted(got.keys() ^ want.keys())]
            else:
                bar = ANALYTIC_BAR if "fixed_grid" in name else HESSIAN_BAR
                diffs += off(np.load(fresh / name), np.load(OUT / name), bar, name)
    for d in diffs:
        print(d)
    print(f"{len(wanted)} files, {len(diffs)} difference(s)")
    return 1 if diffs else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temporary directory and compare",
    )
    parser.add_argument(
        "--processes", type=int, default=2, help="one-thread processes (default 2)"
    )
    parser.add_argument("--only", metavar="NAME", help="one molecule, nothing written")
    args = parser.parse_args()
    clock = time.perf_counter()
    status = 0
    if args.check:
        status = check(args.processes)
    elif args.only:
        with tempfile.TemporaryDirectory() as tmp:
            write_all(pathlib.Path(tmp), args.processes, [args.only])
    else:
        write_all(OUT, args.processes, list(ks_scf.geometries()))
        print(f"wrote the {PREFIX}* files in {OUT}")
    print(f"{time.perf_counter() - clock:.0f} s")
    return status


if __name__ == "__main__":
    sys.exit(main())
