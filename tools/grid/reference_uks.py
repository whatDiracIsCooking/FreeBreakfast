#!/usr/bin/env python3
"""Write fb-grid's open-shell Kohn-Sham goldens (.../tests/data/uks*).

PySCF's density-fitted unrestricted Kohn-Sham, `dft.UKS(mol).density_fit`,
on the two radicals of `experimental/host_scf/reference/data/molecules.json`'s
`open_shell_ks`, triplet methylene and the NH2 doublet, over
`reference_ks_scf.py`'s bases, functionals, SSF grid and cutoffs. Hydroxyl is
left out: its UKS does not converge on the degenerate pi orbitals. Per
radical and functional:

- at levels 1 and 3: the total energy, E_xc, the exact exchange energy, each
  spin's electron count on the grid, `<S^2>`, the lowest eigenvalues of
  A + B and A - B, the iteration count and both converged spin densities, in
  the tree's AO order and normalisation;
- at level 1: the nuclear gradient with the grid's and the fitting set's
  responses and its semilocal xc part, the static dipole polarizability, the
  lowest TDA and TDDFT excitation energies (spin-conserving), the nuclear
  Hessian, and PySCF's analytic one, `fixed_grid_hessian`.

And, for `ks_scf`'s closed-shell molecules at its converged D, the lowest
**triplet** TDA and TDDFT energies.

**Every number but the iteration count and the Hessian is a function of the
stored densities**: one evaluation at them, the orbitals each density's own
occupied and virtual spaces, canonical in F[D]. So `--check` holds the
energies to 1e-12.

**The Hessian is the five-point difference of the gradient**, the SCF
reconverged and the grid rebuilt at every displaced geometry. PySCF's
analytic one has no semilocal grid response at 2.14.0
(`reference_ks_response.py` has the detail) and is no reference;
`grid_response_gap` is its largest difference from the golden.

**A and B are PySCF's `tdscf.uhf.get_ab`, over the fitted integrals**, as in
`reference_ks_response.py`: get_ab transforms the exact four-index ones
whatever the SCF's, so its `ao2mo` is replaced by the fitting's. A closed
shell's triplets are A_aa - A_ab and B_aa - B_ab of the UKS object at D/2 a
spin, and its singlets, the sums, must be `ks_response.json`'s.

**The checks**, each refused past its bar and recorded in the header:

- `orbital_gradient`: the occupied-virtual block of F[D], the norm PySCF's
  SCF stops on (`ORBITAL_GRADIENT_BAR`).
- `a_plus_b_min`, `a_minus_b_min`: positive, so each SCF is stable against
  real and imaginary spin-conserving rotations.
- `ab_error`: A and B against PySCF's fitted response on a seeded random
  vector, relative (`ks_response.AB_BAR`).
- `b3lyp_error`, `translation`: as `reference_ks_scf.py`'s.
- `fd_error`: the gradient, every component, against the five-point
  difference of the SCF energy (`ks_scf.FD_BAR`), over the Hessian's
  displaced SCFs, so one set of them serves both.
- `field_error`: the polarizability against the five-point difference of the
  SCF's dipole in a field (`ks_response.FIELD_BAR`).
- `asymmetry`, `hessian_translation`: the Hessian's largest `H - H^T` and its
  rows' largest sum over the atoms (`ks_response.HESSIAN_BAR`).
- `rounding`: a bound on each dense solve's rounding, under the bar
  `--check` holds its results to (`ks_response.RESPONSE_BAR`).
- `singlet_error`: a closed shell's singlets against `ks_response.json`
  (`ks_response.RESPONSE_BAR`).

    uv run --group tools python tools/grid/reference_uks.py          # write
    uv run --group tools python tools/grid/reference_uks.py --check  # compare

`--check` regenerates every `uks*` file into a temporary directory from the
committed densities, every check above included, and compares it with the
committed one: energies, `<S^2>` and gradients at 1e-12 relative, the
polarizabilities, excitations and lowest eigenvalues at `RESPONSE_BAR`, the
Hessians at `HESSIAN_BAR` and `ANALYTIC_BAR`. It reruns the SCFs from PySCF's
own guess too, and holds each one's energy to 1e-12 relative and its
densities to `DM_BAR`. The checks' own errors and the iteration counts are
rounding and are not compared. Each process runs one thread, `--processes`
of them (2 by default). experimental/grid/tests/data/README.md documents
every file.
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
import reference_ks as ks  # noqa: E402
import reference_ks_response as ks_response  # noqa: E402
import reference_ks_scf as ks_scf  # noqa: E402
from pyscf import dft, gto  # noqa: E402
from pyscf.dft import libxc  # noqa: E402
from pyscf.grad import uks as uks_grad  # noqa: E402
from pyscf.tdscf import uhf as tduhf  # noqa: E402
from pyscf.tdscf import uks as tduks  # noqa: E402

OUT = reference.OUT
PREFIX = "uks"
LEVELS = ks_scf.LEVELS
RESPONSE_LEVEL = 1
# The two spin densities, and the columns of every per-spin pair.
SPINS = ["alpha", "beta"]

# The SCF stops under CONV_TOL_GRAD and takes one more step; PySCF accepts
# that step under three times it.
ORBITAL_GRADIENT_BAR = 3.0 * ks_scf.CONV_TOL_GRAD
# --check's rerun of an SCF: a density's largest element difference. An orbital
# gradient of CONV_TOL_GRAD leaves D = C C^T off by 2 (the two halves of
# delta D) times it over the lowest eigenvalue of A + B (`a_plus_b_min`, 0.081
# at the least), 2.5e-9, and the two SCFs' are twice that, 5e-9.
DM_BAR = 1e-8

# Rounding, a residual, or a record: held by a bar or by nothing, never
# compared.
UNCOMPARED = {
    "cycles",
    "orbital_gradient",
    "ab_error",
    "fd_error",
    "field_error",
    "asymmetry",
    "hessian_translation",
    "grid_response_gap",
    "rounding",
    "singlet_error",
}
RESPONSES = ks_response.RESPONSES | {"a_plus_b_min", "a_minus_b_min"}


# ---- The systems ------------------------------------------------------------


def radicals() -> dict[str, tuple[list[int], np.ndarray, int]]:
    """name -> (charges, positions in bohr, N_alpha - N_beta), in order."""
    table = json.loads(ks_scf.GEOMETRIES.read_text())
    if table["units"] != "bohr":
        raise SystemExit(f"{ks_scf.GEOMETRIES} is in {table['units']}")
    out = {}
    for name in table["open_shell_ks"]:
        entry = table["molecules"][name]
        if entry["charge"] != 0 or entry["multiplicity"] == 1:
            raise SystemExit(f"{name} is not a neutral open shell")
        z = [int(gto.charge(symbol)) for symbol, _ in entry["atoms"]]
        xyz = np.array([r for _, r in entry["atoms"]])
        out[name] = (z, xyz, entry["multiplicity"] - 1)
    return out


def system(name: str) -> tuple[list[int], np.ndarray, int]:
    """A radical, or one of `ks_scf`'s closed shells."""
    open_shells = radicals()
    return open_shells[name] if name in open_shells else (*closed()[name], 0)


def closed() -> dict[str, tuple[list[int], np.ndarray]]:
    return ks_scf.geometries()


def mean_field(name: str, functional: str, level: int, displace=None):
    """The unconverged UKS object, and the outer product of the tree-over-PySCF
    AO scale. `displace`: (atom, axis, bohr)."""
    z, xyz, spin = system(name)
    if displace is not None:
        atom, axis, by = displace
        xyz[atom, axis] += by
    mol, layout = ks.tree_molecule(name, z, xyz, ks.tree_shells(set(z)), spin)
    mf = dft.UKS(mol).density_fit(auxbasis=ks_scf.aux_basis(z))
    mf.xc = ks_scf.CODES[functional]
    mf._numint = ks.numint_tiny()
    mf.grids = ks.ssf_grids(mol, level)
    mf.small_rho_cutoff = 0
    mf.conv_tol = ks_scf.CONV_TOL
    mf.conv_tol_grad = ks_scf.CONV_TOL_GRAD
    mf.max_cycle = ks_scf.MAX_CYCLE
    scale = ks.ao_scale(layout)
    return mf, layout, np.outer(scale, scale)


def at_densities(name: str, functional: str, level: int, dms_tree: np.ndarray):
    """The UKS object at stored (D_a, D_b) as if just converged: its energy,
    and each density's own occupied and virtual spaces, canonical in F[D]."""
    what = f"{name} {functional} level {level}"
    mf, layout, scale = mean_field(name, functional, level)
    dms = dms_tree * scale
    s = mf.get_ovlp()
    for dm, n in zip(dms, mf.nelec, strict=True):
        if not abs(np.einsum("ij,ji->", dm, s) - n) <= ks_scf.DM_CONSISTENCY_BAR:
            raise SystemExit(f"{what}: trace(D S) is not {n}")
    veff = mf.get_veff(mf.mol, dms)
    fock = mf.get_hcore() + veff
    values, u = np.linalg.eigh(s)
    root, inverse = (u * values**0.5) @ u.T, (u * values**-0.5) @ u.T
    energies, orbitals, occupations, coupling = [], [], [], 0.0
    for dm, f, nocc in zip(dms, fock, mf.nelec, strict=True):
        natural = inverse @ np.linalg.eigh(root @ dm @ root)[1]
        occupied, virtual = natural[:, -nocc:], natural[:, :-nocc]
        if not np.abs(occupied @ occupied.T - dm).max() <= ks_scf.DM_CONSISTENCY_BAR:
            raise SystemExit(f"{what}: a density is not C C^T")
        coupling += np.sum((occupied.T @ f @ virtual) ** 2)
        spaces = []
        for c in (occupied, virtual):
            e, rotation = np.linalg.eigh(c.T @ f @ c)
            spaces.append((e, c @ rotation))
        energies.append(np.concatenate([e for e, _ in spaces]))
        orbitals.append(np.hstack([c for _, c in spaces]))
        occupations.append(np.array([1.0] * nocc + [0.0] * (len(values) - nocc)))
    mf.mo_energy = np.array(energies)
    mf.mo_coeff = np.array(orbitals)
    mf.mo_occ = np.array(occupations)
    mf.e_tot = float(mf.energy_tot(dms, vhf=veff))
    mf.converged = True
    return mf, layout, dms, veff, float(np.sqrt(coupling))


# ---- The response -----------------------------------------------------------


def fitted_ab(mf, what: str):
    """PySCF's A and B over the fitted integrals, each its (aa, ab, bb)
    blocks over the pairs `ia` (i outermost), and their error against its
    fitted response, relative."""

    def general(_mol, orbitals, compact):
        return mf.with_df.ao2mo(orbitals, compact=compact)

    exact = tduhf.ao2mo
    tduhf.ao2mo = types.SimpleNamespace(general=general)
    try:
        blocks = tduhf.get_ab(mf)
    finally:
        tduhf.ao2mo = exact
    a, b = (
        [m.reshape(m.shape[0] * m.shape[1], -1) for m in matrix] for matrix in blocks
    )
    whole_a, whole_b = whole(a), whole(b)
    if not (np.isfinite(whole_a).all() and np.isfinite(whole_b).all()):
        raise SystemExit(f"{what}: A or B is not finite")
    x, y = np.random.default_rng(ks_response.SEED).uniform(-1, 1, (2, len(whole_a)))
    want = tduks.TDDFT(mf).gen_vind()[0](np.concatenate([x, y])[None])[0]
    got = np.concatenate([whole_a @ x + whole_b @ y, -(whole_b @ x + whole_a @ y)])
    error = float(np.abs(got - want).max() / np.abs(want).max())
    if not error <= ks_response.AB_BAR:
        raise SystemExit(f"{what}: A and B are off PySCF's response by {error!r}")
    return a, b, error


def whole(blocks) -> np.ndarray:
    """The matrix over both spins' pairs from its (aa, ab, bb) blocks."""
    aa, ab, bb = blocks
    matrix = np.block([[aa, ab], [ab.T, bb]])
    return (matrix + matrix.T) / 2


def excitations(a: np.ndarray, b: np.ndarray, what: str) -> dict:
    """The lowest TDA and TDDFT energies by dense diagonalization, the lowest
    eigenvalues of A + B and A - B, and the solves' rounding."""
    plus, minus = np.linalg.eigvalsh(a + b), np.linalg.eigvalsh(a - b)
    if not (plus[0] > 0.0 and minus[0] > 0.0):
        raise SystemExit(f"{what}: unstable, {plus[0]!r} and {minus[0]!r}")
    root = np.linalg.cholesky(a - b)
    squared = np.linalg.eigvalsh(root.T @ (a + b) @ root)
    tddft = np.sqrt(squared)
    # An eigenvalue is good to n eps of the norm, omega^2 to that over 2 omega.
    rounding = len(a) * np.finfo(float).eps * squared[-1] / (2.0 * tddft[0])
    held(rounding, ks_response.RESPONSE_BAR, f"{what}: the eigensolve's rounding")
    return {
        "a_plus_b_min": float(plus[0]),
        "a_minus_b_min": float(minus[0]),
        "tda": ks_response.lowest(np.linalg.eigvalsh(a)),
        "tddft": ks_response.lowest(tddft),
        "rounding": float(rounding),
    }


def polarizability(mf, plus: np.ndarray, what: str) -> tuple[list, float]:
    """alpha_kl = -tr(r_k dD_l) in the field h + E . r, and its rounding:
    (A + B) U = -r over both spins' pairs, dD_s = C_vir U C_occ^T + h.c."""
    pairs = []
    integrals = mf.mol.intor("int1e_r")
    for c, nocc in zip(mf.mo_coeff, mf.nelec, strict=True):
        r = np.einsum("xmn,mi,na->xia", integrals, c[:, :nocc], c[:, nocc:])
        pairs.append(r.reshape(3, -1))
    r = np.hstack(pairs)
    solution = np.linalg.solve(plus, r.T)
    alpha = 2.0 * r @ solution
    # A backward-stable solve is the exact one of A + B moved by n eps of its
    # norm, which moves alpha by U^T (that) U.
    moved = len(plus) * np.finfo(float).eps * np.linalg.norm(plus, 2)
    rounding = 2.0 * float((solution**2).sum(axis=0).max()) * moved
    held(rounding, ks_response.RESPONSE_BAR, f"{what}: the linear solve's rounding")
    return ((alpha + alpha.T) / 2).tolist(), rounding


def held(value: float, bar: float, what: str) -> float:
    if not abs(value) <= bar:
        raise SystemExit(f"{what} is {value!r}, over {bar!r}")
    return float(value)


# ---- The tasks, each run in a process of its own ----------------------------


def run_scf(task) -> dict:
    """One SCF from PySCF's own guess."""
    name, functional, level = task
    mf, _, scale = mean_field(name, functional, level)
    energy = ks_scf.converge(mf, f"{name} {functional} level {level}")
    dms = mf.make_rdm1() / scale
    dms = (dms + dms.transpose(0, 2, 1)) / 2
    return {"dms": dms, "energy": energy, "cycles": int(mf.cycles)}


def evaluate(task) -> dict:
    """Everything that is a function of the stored densities."""
    name, functional, level, dms_tree = task
    what = f"{name} {functional} level {level}"
    mf, layout, dms, veff, coupling = at_densities(name, functional, level, dms_tree)
    mol = mf.mol
    nelec, exc, _ = ks.numint_tiny().nr_uks(mol, mf.grids, mf.xc, dms)
    s = mf.get_ovlp()
    n_a, n_b = mf.nelec
    ms = (n_a - n_b) / 2
    contamination = n_b - float(np.einsum("ij,ji->", dms[0] @ s, dms[1] @ s))
    # PySCF's own `exc` carries a hybrid's exact exchange; the two apart.
    row = {
        "functional": functional,
        "level": level,
        "n_points": int(mf.grids.weights.size),
        "energy": mf.e_tot,
        "exc": float(exc),
        "exact_exchange_energy": float(veff.exc) - float(exc),
        "electrons": [float(n) for n in nelec],
        "s_squared": ms * (ms + 1) + contamination,
        "orbital_gradient": held(
            coupling, ORBITAL_GRADIENT_BAR, f"{what}: the orbital gradient"
        ),
    }
    if libxc.hybrid_coeff(mf.xc) == 0.0 and row["exact_exchange_energy"] != 0.0:
        raise SystemExit(f"{what}: a pure functional's exact exchange")
    if functional == "b3lyp":
        mf.xc = ks_scf.CODES[ks_scf.ALIAS]
        alias = float(mf.energy_tot(dms, vhf=mf.get_veff(mol, dms)))
        mf.xc = ks_scf.CODES[functional]
        error = (alias - mf.e_tot) / abs(mf.e_tot)
        row["b3lyp_error"] = held(
            error, ks_scf.B3LYP_BAR, f"{what}: PySCF's b3lyp's error"
        )
    a, b, row["ab_error"] = fitted_ab(mf, what)
    pairs = [len(a[0]), len(a[2])]
    a, b = whole(a), whole(b)
    response = excitations(a, b, what)
    for key in ("a_plus_b_min", "a_minus_b_min"):
        row[key] = response.pop(key)
    out = {
        "row": row,
        "nao": int(mol.nao),
        "naux": int(mf.with_df.auxmol.nao),
        "electrons": [int(n_a), int(n_b)],
        "shells": [
            {"atom": s[0], "l": s[1], "first_ao": s[5], "norm": s[4]} for s in layout
        ],
    }
    if level != RESPONSE_LEVEL:
        return out

    points, _ = ks.strided_points(mol)
    ao = dft.numint.eval_ao(mol, points, deriv=2, cutoff=ks.TINY)
    out["ao_closed_form_worst"] = ks.check_ao(
        name, mol, layout, ao * ks.ao_scale(layout), points
    )

    gradient = np.hstack([full_gradient(mf), xc_gradient(mf, dms)])
    translation = held(
        np.abs(gradient.sum(axis=0)).max(),
        ks_scf.TRANSLATION_BAR,
        f"{what}: sum_A dE/dR_A",
    )
    alpha, rounding = polarizability(mf, a + b, what)
    hessian = mf.Hessian()
    if hessian.auxbasis_response != 2 or hessian.grid_response:
        raise SystemExit("PySCF's analytic Hessian has other defaults")
    hessian.max_cycle = 200
    n = 3 * mol.natm
    out["analytic"] = hessian.kernel().transpose(0, 2, 1, 3).reshape(n, n)
    out["gradient"] = gradient
    response["rounding"] = max(rounding, response["rounding"])
    out["response"] = {
        "translation": translation,
        "pairs": pairs,
        "polarizability": alpha,
        **response,
    }
    return out


def full_gradient(mf) -> np.ndarray:
    gradient = mf.nuc_grad_method()
    gradient.grid_response = True
    gradient.auxbasis_response = True
    return gradient.kernel()


def xc_gradient(mf, dms: np.ndarray) -> np.ndarray:
    """dE_xc/dR at fixed densities with the grid's response, (natm, 3), as
    `reference_ks.xc_gradient`'s total, per spin."""
    total, vxc = uks_grad.get_vxc_full_response(
        ks.numint_tiny(), mf.mol, mf.grids, mf.xc, dms
    )
    for atom, (_, _, p0, p1) in enumerate(mf.mol.aoslice_by_atom()):
        total[atom] += 2.0 * np.einsum("sxij,sij->x", vxc[:, :, p0:p1], dms[:, p0:p1])
    return total


def displaced(task) -> tuple[float, np.ndarray]:
    """The energy and dE/dR, 3N, of the SCF reconverged with one coordinate
    moved, from the stored densities."""
    name, functional, dms_tree, atom, axis, offset = task
    by = offset * ks_response.HESSIAN_STEP
    mf, _, scale = mean_field(name, functional, RESPONSE_LEVEL, (atom, axis, by))
    what = f"{name} {functional} atom {atom} axis {axis} {offset:+d}h"
    energy = ks_scf.converge(mf, what, dms_tree * scale)
    return energy, full_gradient(mf).ravel()


def field_dipole(task) -> np.ndarray:
    """-tr(D r) of the SCF in the field `offset * FIELD_STEP` along `axis`."""
    name, functional, dms_tree, axis, offset = task
    mf, _, scale = mean_field(name, functional, RESPONSE_LEVEL)
    r = mf.mol.intor("int1e_r")
    core = mf.get_hcore() + offset * ks_response.FIELD_STEP * r[axis]
    mf.get_hcore = lambda *_: core
    what = f"{name} {functional} field {axis} {offset:+d}h"
    ks_scf.converge(mf, what, dms_tree * scale)
    return -np.einsum("xmn,snm->x", r, mf.make_rdm1())


def triplets(task) -> dict:
    """A closed shell's lowest triplets at `ks_scf`'s D."""
    name, functional, dm_tree, singlets = task
    what = f"{name} {functional} triplets"
    halves = np.array([dm_tree, dm_tree]) / 2
    mf = at_densities(name, functional, RESPONSE_LEVEL, halves)[0]
    a, b, ab_error = fitted_ab(mf, what)
    (a_t, a_s), (b_t, b_s) = (
        [((m + m.T) / 2) for m in (x[0] - x[1], x[0] + x[1])] for x in (a, b)
    )
    row = {"functional": functional, "ab_error": ab_error}
    row |= excitations(a_t, b_t, what)
    got = excitations(a_s, b_s, what)
    row["singlet_error"] = max(
        held(
            np.abs(np.array(got[kind]) - singlets[kind]).max(),
            ks_response.RESPONSE_BAR,
            f"{what}: the singlet {kind} against ks_response.json",
        )
        for kind in ("tda", "tddft")
    )
    return row


# ---- The goldens ------------------------------------------------------------


def dm_name(name: str, functional: str, level: int) -> str:
    return f"{PREFIX}_{name}_{functional}_level{level}_dm.npy"


def closed_shell_tasks() -> list:
    """`triplets`' tasks, from the `ks_scf` and `ks_response` goldens."""
    header = json.loads((OUT / f"{ks_response.PREFIX}.json").read_text())
    return [
        (
            case["name"],
            row["functional"],
            np.load(OUT / ks_scf.dm_name(case["name"], row["functional"], 1)),
            {kind: row[kind] for kind in ("tda", "tddft")},
        )
        for case in header["cases"]
        for row in case["responses"]
    ]


def write_all(
    out: pathlib.Path,
    processes: int,
    dm_dir: pathlib.Path | None,
    names: list[str],
) -> list[str]:
    """Every file, into `out`; from the densities of `dm_dir` where given, and
    then each SCF's differences from them, as lines."""
    out.mkdir(parents=True, exist_ok=True)
    systems = {n: s for n, s in radicals().items() if n in names}
    pairs = [(n, f) for n in systems for f in ks_scf.FUNCTIONALS]
    keys = [(*pair, level) for pair in pairs for level in LEVELS]
    closed_tasks = [t for t in closed_shell_tasks() if t[0] in names]

    def timed(pool, function, tasks) -> list:
        clock = time.perf_counter()
        results = pool.map(function, tasks, chunksize=1)
        seconds = time.perf_counter() - clock
        print(f"{len(tasks)} {function.__name__}: {seconds:.0f} s", flush=True)
        return results

    with multiprocessing.get_context("spawn").Pool(
        processes, ks_response.start
    ) as pool:
        scfs = dict(zip(keys, timed(pool, run_scf, keys), strict=True))
        dms = {
            key: np.load(dm_dir / dm_name(*key)) if dm_dir else scfs[key]["dms"]
            for key in keys
        }
        points = timed(pool, evaluate, [(*key, dms[key]) for key in keys])
        points = dict(zip(keys, points, strict=True))
        triplet_rows = timed(pool, triplets, closed_tasks)
        at = {pair: dms[(*pair, RESPONSE_LEVEL)] for pair in pairs}
        offsets = ks_response.OFFSETS
        dipoles = iter(
            timed(
                pool,
                field_dipole,
                [
                    (*k, at[k], axis, o)
                    for k in pairs
                    for axis in range(3)
                    for o in offsets
                ],
            )
        )
        moved = iter(
            timed(
                pool,
                displaced,
                [
                    (*k, at[k], atom, axis, o)
                    for k in pairs
                    for atom in range(len(systems[k[0]][0]))
                    for axis in range(3)
                    for o in offsets
                ],
            )
        )

    diffs = []
    for key in keys:
        energy, again = points[key]["row"]["energy"], scfs[key]["energy"]
        if not reference.close(again, energy, 1.0):
            diffs.append(f"{key}: the SCF gives {again!r}, its densities {energy!r}")
        worst = float(np.abs(scfs[key]["dms"] - dms[key]).max())
        if not worst <= DM_BAR:
            diffs.append(f"{key}: the SCF's densities are {worst!r} off")

    responses = {
        pair: write_response(
            out, pair, len(systems[pair[0]][0]), points[(*pair, 1)], dipoles, moved
        )
        for pair in pairs
    }
    cases = []
    for name, (z, xyz, spin) in systems.items():
        rows = []
        for key in keys:
            if key[0] != name:
                continue
            np.save(out / dm_name(*key), dms[key])
            rows.append(
                {
                    **points[key]["row"],
                    "cycles": scfs[key]["cycles"],
                    "dm_file": dm_name(*key),
                    "dm_shape": list(dms[key].shape),
                }
            )
        first = points[(name, next(iter(ks_scf.FUNCTIONALS)), RESPONSE_LEVEL)]
        cases.append(
            {
                "name": name,
                "multiplicity": spin + 1,
                **reference.geometry(z, xyz),
                **{
                    key: first[key]
                    for key in (
                        "nao",
                        "naux",
                        "electrons",
                        "shells",
                        "ao_closed_form_worst",
                    )
                },
                "scf": rows,
                "responses": [responses[pair] for pair in pairs if pair[0] == name],
            }
        )
    rows = iter(triplet_rows)
    triplet_cases = [
        {
            "name": name,
            **reference.geometry(*geometry),
            "triplets": [next(rows) for _ in ks_scf.FUNCTIONALS],
        }
        for name, geometry in closed().items()
        if name in names
    ]
    reference.write_json(out / f"{PREFIX}.json", header(cases, triplet_cases))
    return diffs


def write_response(out, pair, natm: int, point: dict, dipoles, moved) -> dict:
    """The level-1 row of `pair`: its differences taken, checked and written."""
    name, functional = pair
    what = f"{name} {functional}"
    row, gradient = point["response"], point["gradient"]
    n = 3 * natm
    offsets = len(ks_response.OFFSETS)

    alpha = np.array(row["polarizability"])
    shifted = np.array([next(dipoles) for _ in range(3 * offsets)])
    shifted = shifted.reshape(3, offsets, 3)
    slope = ks_response.five_point(shifted, ks_response.FIELD_STEP).T
    field_error = held(
        np.abs(slope - alpha).max(),
        ks_response.FIELD_BAR,
        f"{what}: the field difference's error",
    )

    points = [next(moved) for _ in range(n * offsets)]
    energies = np.array([e for e, _ in points]).reshape(n, offsets)
    slope = ks_response.five_point(energies, ks_response.HESSIAN_STEP)
    fd_error = held(
        np.abs(slope.reshape(natm, 3) - gradient[:, :3]).max(),
        ks_scf.FD_BAR,
        f"{what}: the energy difference's error",
    )
    gradients = np.array([g for _, g in points]).reshape(n, offsets, n)
    # Row i, column j: d/dR_j of dE/dR_i.
    hessian = ks_response.five_point(gradients, ks_response.HESSIAN_STEP).T
    asymmetry = held(
        np.abs(hessian - hessian.T).max(),
        ks_response.HESSIAN_BAR,
        f"{what}: the Hessian's asymmetry",
    )
    translation = held(
        np.abs(hessian.reshape(n, natm, 3).sum(axis=1)).max(),
        ks_response.HESSIAN_BAR,
        f"{what}: the Hessian's rows' sum",
    )
    files = {}
    for key, array in (
        ("gradient", gradient),
        ("hessian", hessian),
        ("fixed_grid_hessian", point["analytic"]),
    ):
        file = f"{PREFIX}_{name}_{functional}_{key}.npy"
        np.save(out / file, np.ascontiguousarray(array))
        files[f"{key}_file"] = file
        files[f"{key}_shape"] = list(array.shape)
    gap = float(np.abs(hessian - point["analytic"]).max())
    print(
        f"{what}: energy difference {fd_error:.1e}, field {field_error:.1e}, "
        f"asymmetry {asymmetry:.1e}, sums {translation:.1e}, "
        f"rounding {row['rounding']:.1e}, analytic Hessian off by {gap:.1e}; "
        f"{len(row['tda'])} TDA, {len(row['tddft'])} TDDFT",
        flush=True,
    )
    return {
        "functional": functional,
        **row,
        "fd_error": fd_error,
        "field_error": field_error,
        **files,
        "asymmetry": asymmetry,
        "hessian_translation": translation,
        "grid_response_gap": gap,
    }


def header(cases: list, triplet_cases: list) -> dict:
    return {
        "pyscf_version": pyscf.__version__,
        "libxc_version": libxc.libxc_version(),
        "basis_file": "data/basis/cc-pVDZ.json",
        "aux_basis_file": "data/aux_basis/cc-pVDZ-JKFIT.json",
        "geometry_file": str(ks_scf.GEOMETRIES.relative_to(reference.REPO)),
        "closed_shell_scf_file": f"{ks_scf.PREFIX}.json",
        "becke_scheme": "gen_grid.stratmann",
        "gradient_scheme": "gen_grid.stratmann",
        "levels": LEVELS,
        "response_level": RESPONSE_LEVEL,
        "functionals": ks_scf.FUNCTIONALS,
        "exact_exchange": {
            name: float(libxc.hybrid_coeff(code))
            for name, code in ks_scf.FUNCTIONALS.items()
        },
        "spins": SPINS,
        "gradient_columns": ks_scf.GRAD_COLUMNS,
        "conv_tol": ks_scf.CONV_TOL,
        "conv_tol_grad": ks_scf.CONV_TOL_GRAD,
        "min_states": ks_response.MIN_STATES,
        "multiplet_gap": ks_response.MULTIPLET_GAP,
        "displacement_step": ks_response.HESSIAN_STEP,
        "field_step": ks_response.FIELD_STEP,
        "cutoffs": {
            "grids.cutoff": ks.TINY,
            "ni.cutoff": ks.TINY,
            "non0tab": None,
            "make_mask_cutoff": ks.TINY,
            "small_rho_cutoff": 0,
            "libxc_density_threshold": ks.DENS_THRESHOLD,
            "libxc_sigma_threshold": ks.TINY,
        },
        "bars": {
            "energy": reference.CHECK_RTOL,
            "density": DM_BAR,
            "ao": ks.AO_BAR,
            "trace_ds": ks_scf.DM_CONSISTENCY_BAR,
            "orbital_gradient": ORBITAL_GRADIENT_BAR,
            "b3lyp": ks_scf.B3LYP_BAR,
            "ab": ks_response.AB_BAR,
            "translation": ks_scf.TRANSLATION_BAR,
            "fd": ks_scf.FD_BAR,
            "field": ks_response.FIELD_BAR,
            "response": ks_response.RESPONSE_BAR,
            "hessian": ks_response.HESSIAN_BAR,
            "fixed_grid_hessian": ks_response.ANALYTIC_BAR,
        },
        "cases": cases,
        "closed_shells": triplet_cases,
    }


# ---- --check ----------------------------------------------------------------


def check(processes: int) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        diffs = write_all(fresh, processes, OUT, everyone())
        wanted = {p.name for p in fresh.iterdir()}
        have = {p.name for p in OUT.iterdir() if p.name.startswith(PREFIX)}
        diffs += [f"missing: {n}" for n in sorted(wanted - have)]
        diffs += [f"extra: {n}" for n in sorted(have - wanted)]
        for name in sorted(wanted & have):
            if name.endswith(".json"):
                a, got = split(json.loads((fresh / name).read_text()))
                b, want = split(json.loads((OUT / name).read_text()))
                diffs += reference.same_json(a, b, name)
                diffs += [f"{p}: in one only" for p in sorted(got.keys() ^ want.keys())]
                for path in sorted(got.keys() & want.keys()):
                    bar = ks_response.RESPONSE_BAR
                    diffs += ks_response.off(got[path], want[path], bar, path)
                continue
            a, b = np.load(fresh / name), np.load(OUT / name)
            if "fixed_grid" in name:
                diffs += ks_response.off(a, b, ks_response.ANALYTIC_BAR, name)
            elif "hessian" in name:
                diffs += ks_response.off(a, b, ks_response.HESSIAN_BAR, name)
            else:
                diffs += reference.same_npy(a, b, name)
    for d in diffs:
        print(d)
    print(f"{len(wanted)} files, {len(diffs)} difference(s)")
    return 1 if diffs else 0


def split(value):
    return ks_response.split(value, "", RESPONSES, UNCOMPARED)


def everyone() -> list[str]:
    return [*radicals(), *closed()]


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
            for line in write_all(pathlib.Path(tmp), args.processes, None, [args.only]):
                raise SystemExit(line)
            print((pathlib.Path(tmp) / f"{PREFIX}.json").read_text())
    else:
        for line in write_all(OUT, args.processes, None, everyone()):
            raise SystemExit(line)
        print(f"wrote the {PREFIX}* files in {OUT}")
    print(f"{time.perf_counter() - clock:.0f} s")
    return status


if __name__ == "__main__":
    sys.exit(main())
