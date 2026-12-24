#!/usr/bin/env python3
"""Write fb-grid's self-consistent Kohn-Sham goldens (.../tests/data/ks_scf*).

PySCF's density-fitted closed-shell Kohn-Sham, `dft.RKS(mol).density_fit`,
on `fb_host_scf::molecules`' water, formaldehyde and H2S (its geometries,
read from `experimental/host_scf/reference/data/molecules.json`) in the
tree's cc-pVDZ fitted in the tree's cc-pVDZ-JKFIT, for three functionals:
`lda,vwn` (Slater + VWN5), `pbe,pbe`, and B3LYP spelled by its components
(`B3LYP`), so no PySCF release can change which B3LYP it is. The molecule
builder, the AO conversion, the SSF grid and the cutoffs are
`reference_ks.py`'s. Per molecule and functional:

- at levels 1 and 3: the total energy, E_xc, the exact exchange energy, the
  electron count the grid integrates, the iteration count and the converged
  D, in the tree's AO order and normalisation;
- at level 1: the nuclear gradient with the grid's and the fitting set's
  responses (`grid_response`, `auxbasis_response`), the total and the
  semilocal xc part.

**Every number but the iteration count is a function of the stored D**: the
energies are one evaluation at it, and the gradient's orbitals are its own
occupied space, canonicalised in F[D]. So `--check`, which evaluates the
committed D, holds them to 1e-12 although two SCFs agree no better than
their stopping test.

**The checks**, each refused past its bar and recorded in the header:

- `b3lyp_error`: the energy under PySCF's own `b3lyp` at the same D,
  relative (`B3LYP_BAR`).
- `translation`: the largest component of the gradient's sum over atoms,
  the total's and the xc part's (`TRANSLATION_BAR`).
- `fd_error`: the total gradient, every component, against the central
  difference of the converged SCF energy, the grid and the fitting set
  moving with the atoms (`FD_BAR`). The difference is the five-point one,
  at `FD_STEP` and twice it. The three-point one at `FD_STEP` is recorded
  beside it, `three_point_error`: its own truncation, h^2 E'''/6, is
  2.6e-7 along water's O-H bond (E''' about 1.6 hartree/bohr^3), over the
  bar with an exact gradient; the five-point rule removes that term and
  leaves the SCF energies' rounding, about 1e-12 hartree over h.

    uv run --group tools python tools/grid/reference_ks_scf.py          # write
    uv run --group tools python tools/grid/reference_ks_scf.py --check  # compare

`--check` regenerates every `ks_scf*` file into a temporary directory, every
check above included, and compares it with the committed one at 1e-12
relative (`reference.py`'s comparison), the values from the committed D. It
reruns the SCFs too, from PySCF's own guess, and holds each rerun's energy to
1e-12 relative and its D to `DM_BAR` of the committed ones. Not compared: the
iteration count (the last iterations sit at the energy's rounding, so it
moves with the arithmetic) and the two differences' errors (rounding over a
step), which their bar holds. Each process runs one thread, `--processes` of
them (3 by default); either mode takes several minutes, nearly all of it the
360 displaced SCFs. experimental/grid/tests/data/README.md documents every
file.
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
from collections.abc import Callable
from dataclasses import dataclass, field

# Before numpy loads its BLAS: one thread to a process, the processes in
# parallel; a caller's own setting wins.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np  # noqa: E402
import pyscf  # noqa: E402
import reference  # noqa: E402
import reference_ks as ks  # noqa: E402
from pyscf import dft, gto  # noqa: E402
from pyscf.data import elements  # noqa: E402
from pyscf.dft import gen_grid, libxc  # noqa: E402

OUT = reference.OUT
PREFIX = "ks_scf"
GEOMETRIES = reference.REPO / "experimental/host_scf/reference/data/molecules.json"
AUX_JSON = reference.REPO / "data" / "aux_basis" / "cc-pVDZ-JKFIT.json"

# libxc's HYB_GGA_XC_B3LYP (402), by its components; `LDA` is Slater's.
B3LYP = ".2*HF + .08*LDA + .72*B88, .19*VWN_RPA + .81*LYP"
FUNCTIONALS = {**ks.FUNCTIONALS, "b3lyp": B3LYP}
# PySCF's own name for it, evaluated beside it and never written.
ALIAS = "b3lyp_alias"
LEVELS = [1, 3]
GRAD_LEVEL = 1
CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-10
MAX_CYCLE = 200

# The energy under PySCF's `b3lyp` against the components', relative.
B3LYP_BAR = 1e-12
# sum_A dE/dR_A, zero with every response in (absolute, hartree/bohr).
TRANSLATION_BAR = 1e-9
# The central difference: its step (bohr) and bar (absolute, hartree/bohr).
FD_STEP = 1e-3
FD_BAR = 1e-7
FD_OFFSETS = [-2, -1, 1, 2]
# trace(D S) - N, and D - 2 C C^T over D's own occupied space (absolute).
DM_CONSISTENCY_BAR = 1e-10
# --check's rerun of an SCF: D's largest element difference. D's error is
# first order in the commutator over the orbital gap: 4 CONV_TOL_GRAD over
# 0.126 hartree, the smallest here (formaldehyde's under LDA), is 3e-9.
DM_BAR = 1e-8

GRAD_COLUMNS = ["total_x", "total_y", "total_z", "xc_x", "xc_y", "xc_z"]
UNCOMPARED = {"cycles", "fd_error", "three_point_error"}

# Each process's registered codes, filled by `start`.
CODES: dict[str, str] = {}


def start() -> None:
    """A process's one-time setup: the functionals at `reference_ks.py`'s
    libxc thresholds, and the full-response path's AO mask at its cutoff."""
    CODES.update(ks.register_functionals({**FUNCTIONALS, ALIAS: "b3lyp"}))
    gen_grid.make_mask = ks.make_mask_tiny


@dataclass(frozen=True)
class Goldens:
    """One set of these files: this script's, or `reference_ks_breadth.py`'s
    for functionals of its own. `start` sets a process up, `header` is what
    its header adds, `density_threshold` is libxc's, `differenced` are the
    molecules whose gradients are held to the energy's difference, and
    `translation_bar` is the bar on a gradient's sum over the atoms."""

    prefix: str
    functionals: dict[str, str]
    start: Callable[[], None]
    header: dict = field(default_factory=dict)
    density_threshold: float = ks.DENS_THRESHOLD
    differenced: tuple[str, ...] = ("water", "formaldehyde", "h2s")
    translation_bar: float = TRANSLATION_BAR


GOLDENS = Goldens(PREFIX, FUNCTIONALS, start)


# ---- The system -------------------------------------------------------------


def geometries() -> dict[str, tuple[list[int], np.ndarray]]:
    """name -> (charges, positions in bohr), in the file's own order."""
    table = json.loads(GEOMETRIES.read_text())
    if table["units"] != "bohr":
        raise SystemExit(f"{GEOMETRIES} is in {table['units']}")
    out = {}
    for name in table["order"]:
        entry = table["molecules"][name]
        if (entry["charge"], entry["multiplicity"]) != (0, 1):
            raise SystemExit(f"{name} is not a neutral singlet")
        z = [int(gto.charge(symbol)) for symbol, _ in entry["atoms"]]
        out[name] = (z, np.array([r for _, r in entry["atoms"]]))
    return out


def aux_basis(z: list[int]) -> dict:
    """The tree's cc-pVDZ-JKFIT as an explicit PySCF basis."""
    document = json.loads(AUX_JSON.read_text())
    return {
        elements.ELEMENTS[q]: [
            [l_val, *([float(e), float(c)] for e, c in zip(ex, co, strict=True))]
            for l_val, ex, co in reference.basis_shells(document, q)
        ]
        for q in set(z)
    }


def mean_field(name: str, functional: str, level: int, displace=None):
    """The unconverged RKS object, and the tree-over-PySCF AO scale.
    `displace`: (atom, axis, bohr), or every atom's displacement, natm x 3."""
    z, xyz = geometries()[name]
    if isinstance(displace, np.ndarray):
        xyz += displace
    elif displace is not None:
        atom, axis, by = displace
        xyz[atom, axis] += by
    mol, layout = ks.tree_molecule(name, z, xyz, ks.tree_shells(set(z)))
    mf = dft.RKS(mol).density_fit(auxbasis=aux_basis(z))
    mf.xc = CODES[functional]
    mf._numint = ks.numint_tiny()
    mf.grids = ks.ssf_grids(mol, level)
    mf.small_rho_cutoff = 0
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.max_cycle = MAX_CYCLE
    return mf, layout


def converge(mf, what: str, dm0=None) -> float:
    energy = float(mf.kernel(dm0))
    if not mf.converged:
        raise RuntimeError(f"{what}: the SCF did not converge")
    return energy


# ---- The tasks, each run in a process of its own ----------------------------


# A pool's worker that raises SystemExit is gone without a word and its task
# never returns, so what the workers run raises RuntimeError.


def run_scf(task) -> dict:
    """One SCF from PySCF's own guess: its D over the tree's AOs, its energy
    and its iteration count."""
    name, functional, level = task
    mf, layout = mean_field(name, functional, level)
    energy = converge(mf, f"{name} {functional} level {level}")
    scale = ks.ao_scale(layout)
    dm = mf.make_rdm1() / np.outer(scale, scale)
    return {"dm": (dm + dm.T) / 2, "energy": energy, "cycles": int(mf.cycles)}


def occupied_orbitals(mf, dm: np.ndarray, fock: np.ndarray):
    """D's own occupied space, canonical in F: (energies, C), D = 2 C C^T."""
    s, u = np.linalg.eigh(mf.get_ovlp())
    root, inverse = (u * s**0.5) @ u.T, (u * s**-0.5) @ u.T
    nocc = mf.mol.nelectron // 2
    c = inverse @ np.linalg.eigh(root @ dm @ root)[1][:, -nocc:]
    energies, rotation = np.linalg.eigh(c.T @ fock @ c)
    return energies, c @ rotation


def evaluate(task) -> dict:
    """The energies at a stored D and, at GRAD_LEVEL, the gradient."""
    name, functional, level, dm_tree = task
    what = f"{name} {functional} level {level}"
    mf, layout = mean_field(name, functional, level)
    mol = mf.mol
    scale = np.outer(ks.ao_scale(layout), ks.ao_scale(layout))
    dm = dm_tree * scale
    trace = float(np.einsum("ij,ji->", dm, mf.get_ovlp()))
    if not abs(trace - mol.nelectron) <= DM_CONSISTENCY_BAR:
        raise RuntimeError(f"{what}: trace(D S) = {trace!r}")

    veff = mf.get_veff(mol, dm)
    energy = float(mf.energy_tot(dm, vhf=veff))
    nelec, exc, _ = ks.numint_tiny().nr_rks(mol, mf.grids, mf.xc, dm)
    # PySCF's own `exc` carries a hybrid's exact exchange; the two apart.
    row = {
        "functional": functional,
        "level": level,
        "n_points": int(mf.grids.weights.size),
        "energy": energy,
        "exc": float(exc),
        "exact_exchange_energy": float(veff.exc) - float(exc),
        "electrons": float(nelec),
        "trace_ds": trace,
    }
    if libxc.hybrid_coeff(mf.xc) == 0.0:
        if row["exact_exchange_energy"] != 0.0:
            raise RuntimeError(f"{what}: a pure functional's exact exchange")
    if functional == "b3lyp":
        mf.xc = CODES[ALIAS]
        alias = float(mf.energy_tot(dm, vhf=mf.get_veff(mol, dm)))
        mf.xc = CODES[functional]
        row["b3lyp_error"] = (alias - energy) / abs(energy)
        if not abs(row["b3lyp_error"]) <= B3LYP_BAR:
            raise RuntimeError(f"{what}: PySCF's b3lyp is {alias!r}, not {energy!r}")
    out = {
        "row": row,
        "nao": int(mol.nao),
        "naux": int(mf.with_df.auxmol.nao),
        "shells": [
            {"atom": s[0], "l": s[1], "first_ao": s[5], "norm": s[4]} for s in layout
        ],
    }
    if level != GRAD_LEVEL:
        return out

    # The molecule's AOs against closed form, H2S' too, whose sulfur
    # `reference_ks.py` never checks.
    points, _ = ks.strided_points(mol)
    ao = dft.numint.eval_ao(mol, points, deriv=2, cutoff=ks.TINY)
    out["ao_closed_form_worst"] = ks.check_ao(
        name, mol, layout, ao * ks.ao_scale(layout), points
    )

    mo_energy, mo_coeff = occupied_orbitals(mf, dm, mf.get_hcore() + veff)
    residue = float(np.abs(2.0 * mo_coeff @ mo_coeff.T - dm).max())
    if not residue <= DM_CONSISTENCY_BAR:
        raise RuntimeError(f"{what}: D is not 2 C C^T, by {residue!r}")
    gradient = mf.nuc_grad_method()
    gradient.grid_response = True
    gradient.auxbasis_response = True
    total = gradient.kernel(mo_energy, mo_coeff, np.full(len(mo_energy), 2.0))
    # Again after `xc_gradient`, which puts PySCF's mask back.
    _, xc = ks.xc_gradient(mol, level, mf.xc, dm, libxc.xc_type(mf.xc))
    gen_grid.make_mask = ks.make_mask_tiny
    table = np.hstack([total, xc])
    translation = float(np.abs(table.sum(axis=0)).max())
    out["gradient"] = table
    out["translation"] = translation
    return out


def displaced_energy(task) -> float:
    """The converged SCF energy with one coordinate moved, from D."""
    name, functional, level, dm_tree, atom, axis, offset = task
    mf, layout = mean_field(name, functional, level, (atom, axis, offset * FD_STEP))
    scale = ks.ao_scale(layout)
    what = f"{name} {functional} atom {atom} axis {axis} {offset:+d}h"
    return converge(mf, what, dm_tree * np.outer(scale, scale))


# ---- The goldens ------------------------------------------------------------


def dm_name(name: str, functional: str, level: int, prefix: str = PREFIX) -> str:
    return f"{prefix}_{name}_{functional}_level{level}_dm.npy"


def finite_differences(pool, dms: dict, gradients: dict) -> dict:
    """Per (molecule, functional): the largest error of the five-point and of
    the three-point central difference over every component."""
    tasks = [
        (*key, GRAD_LEVEL, dms[(*key, GRAD_LEVEL)], atom, axis, offset)
        for key, table in gradients.items()
        for atom in range(len(table))
        for axis in range(3)
        for offset in FD_OFFSETS
    ]
    energies = iter(pool.map(displaced_energy, tasks, chunksize=1))
    out = {}
    for key, table in gradients.items():
        e = np.array([next(energies) for _ in range(len(table) * 12)])
        m2, m1, p1, p2 = np.moveaxis(e.reshape(len(table), 3, 4), 2, 0)
        three = (p1 - m1) / (2.0 * FD_STEP)
        five = (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * FD_STEP)
        fd_error = float(np.abs(five - table[:, :3]).max())
        if not fd_error <= FD_BAR:
            raise SystemExit(f"{key}: the central difference is off by {fd_error!r}")
        three_error = float(np.abs(three - table[:, :3]).max())
        out[key] = {"fd_error": fd_error, "three_point_error": three_error}
    return out


def write_all(
    out: pathlib.Path, processes: int, dm_dir: pathlib.Path | None, goldens: Goldens
) -> list:
    """Every file, into `out`; from the D of `dm_dir` where given, and then
    each SCF's differences from it, as lines."""
    out.mkdir(parents=True, exist_ok=True)
    systems, functionals = geometries(), goldens.functionals
    keys = [(n, f, level) for n in systems for f in functionals for level in LEVELS]
    pairs = [(n, f) for n in systems for f in functionals]
    with multiprocessing.get_context("spawn").Pool(processes, goldens.start) as pool:
        clock = time.perf_counter()
        scfs = dict(zip(keys, pool.map(run_scf, keys, chunksize=1), strict=True))
        print(f"{len(keys)} SCFs: {time.perf_counter() - clock:.0f} s", flush=True)
        dms = {
            key: scfs[key]["dm"]
            if dm_dir is None
            else np.load(dm_dir / dm_name(*key, goldens.prefix))
            for key in keys
        }
        tasks = [(*key, dms[key]) for key in keys]
        points = dict(zip(keys, pool.map(evaluate, tasks, chunksize=1), strict=True))
        for key in keys:
            sum_a = points[key].get("translation", 0.0)
            if not sum_a <= goldens.translation_bar:
                raise SystemExit(f"{key}: sum_A dE/dR_A = {sum_a!r}")
        gradients = {pair: points[(*pair, GRAD_LEVEL)]["gradient"] for pair in pairs}
        clock = time.perf_counter()
        held = {k: v for k, v in gradients.items() if k[0] in goldens.differenced}
        differences = finite_differences(pool, dms, held)
        print(f"displaced SCFs: {time.perf_counter() - clock:.0f} s", flush=True)

    moved = []
    for key in keys:
        energy, gap = points[key]["row"]["energy"], scfs[key]["energy"]
        if not reference.close(gap, energy, 1.0):
            moved.append(f"{key}: the SCF gives {gap!r}, its D {energy!r}")
        worst = float(np.abs(scfs[key]["dm"] - dms[key]).max())
        if not worst <= DM_BAR:
            moved.append(f"{key}: the SCF's D is {worst!r} off")

    cases = []
    for name, (z, xyz) in systems.items():
        rows = []
        for functional in functionals:
            for level in LEVELS:
                key = (name, functional, level)
                file = dm_name(*key, goldens.prefix)
                np.save(out / file, dms[key])
                rows.append(
                    {
                        **points[key]["row"],
                        "cycles": scfs[key]["cycles"],
                        "dm_file": file,
                        "dm_shape": list(dms[key].shape),
                    }
                )
        tables = []
        for functional in functionals:
            table = gradients[(name, functional)]
            file = f"{goldens.prefix}_{name}_{functional}_level{GRAD_LEVEL}_grad.npy"
            np.save(out / file, table)
            tables.append(
                {
                    "functional": functional,
                    "level": GRAD_LEVEL,
                    "file": file,
                    "shape": list(table.shape),
                    "translation": points[(name, functional, GRAD_LEVEL)][
                        "translation"
                    ],
                    **differences.get((name, functional), {}),
                }
            )
        first = points[(name, next(iter(functionals)), GRAD_LEVEL)]
        cases.append(
            {
                "name": name,
                **reference.geometry(z, xyz),
                "nao": first["nao"],
                "naux": first["naux"],
                "shells": first["shells"],
                "ao_closed_form_worst": first["ao_closed_form_worst"],
                "scf": rows,
                "gradients": tables,
            }
        )
    reference.write_json(
        out / f"{goldens.prefix}.json",
        {
            "pyscf_version": pyscf.__version__,
            "libxc_version": libxc.libxc_version(),
            "basis_file": "data/basis/cc-pVDZ.json",
            "aux_basis_file": "data/aux_basis/cc-pVDZ-JKFIT.json",
            "geometry_file": str(GEOMETRIES.relative_to(reference.REPO)),
            "becke_scheme": "gen_grid.stratmann",
            "gradient_scheme": "gen_grid.stratmann",
            "levels": LEVELS,
            "grad_level": GRAD_LEVEL,
            "functionals": functionals,
            "exact_exchange": {
                name: float(libxc.hybrid_coeff(code))
                for name, code in functionals.items()
            },
            **goldens.header,
            "conv_tol": CONV_TOL,
            "conv_tol_grad": CONV_TOL_GRAD,
            "grad_columns": GRAD_COLUMNS,
            "cutoffs": {
                "grids.cutoff": ks.TINY,
                "ni.cutoff": ks.TINY,
                "non0tab": None,
                "make_mask_cutoff": ks.TINY,
                "small_rho_cutoff": 0,
                "libxc_density_threshold": goldens.density_threshold,
                "libxc_sigma_threshold": ks.TINY,
            },
            "bars": {
                "ao": ks.AO_BAR,
                "trace_ds": DM_CONSISTENCY_BAR,
                "b3lyp": B3LYP_BAR,
                "translation": goldens.translation_bar,
                "fd_step": FD_STEP,
                "fd": FD_BAR,
            },
            "cases": cases,
        },
    )
    return moved


# ---- --check ----------------------------------------------------------------


def comparable(value):
    """A header without the entries a rerun does not reproduce."""
    if isinstance(value, dict):
        return {k: comparable(v) for k, v in value.items() if k not in UNCOMPARED}
    if isinstance(value, list):
        return [comparable(v) for v in value]
    return value


def check(processes: int, goldens: Goldens) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        diffs = write_all(fresh, processes, OUT, goldens)
        wanted = {p.name for p in fresh.iterdir()}
        have = {p.name for p in OUT.iterdir() if p.name.startswith(goldens.prefix)}
        diffs += [f"missing: {n}" for n in sorted(wanted - have)]
        diffs += [f"extra: {n}" for n in sorted(have - wanted)]
        for name in sorted(wanted & have):
            if name.endswith(".json"):
                a = comparable(json.loads((fresh / name).read_text()))
                b = comparable(json.loads((OUT / name).read_text()))
                diffs += reference.same_json(a, b, name)
            else:
                a, b = np.load(fresh / name), np.load(OUT / name)
                diffs += reference.same_npy(a, b, name)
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
        "--processes", type=int, default=3, help="one-thread processes (default 3)"
    )
    args = parser.parse_args()
    clock = time.perf_counter()
    if args.check:
        status = check(args.processes, GOLDENS)
    else:
        for line in write_all(OUT, args.processes, None, GOLDENS):
            raise SystemExit(line)
        print(f"wrote the {PREFIX}* files in {OUT}")
        status = 0
    print(f"{time.perf_counter() - clock:.0f} s")
    return status


if __name__ == "__main__":
    sys.exit(main())
