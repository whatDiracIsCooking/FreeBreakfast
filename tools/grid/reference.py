#!/usr/bin/env python3
"""Write the goldens fb-grid's tests read (experimental/grid/tests/data/).

Every file is PySCF's default DFT grid (`pyscf.dft.gen_grid`), taken apart:
the Treutler-Ahlrichs radial rule (`radi.treutler_ahlrichs`, with PySCF's
atom-specific xi), the Lebedev angular rules, NWChem pruning
(`gen_grid.nwchem_prune` over `radi.BRAGG_RADII`), PySCF's levels 0 to 9,
and the original Becke partition (`gen_grid.original_becke`) with Treutler's
radius adjustment (`radi.treutler_atomic_radii_adjust` over
`radi.BRAGG_RADII`). Each scheme is passed by name, never taken from
`Grids`' configurable defaults, so a PySCF config file cannot move a golden.

The seventh golden, `ssf`, is the same `becke` and `molecular` cases (and
their `errors`) under Stratmann, Scuseria and Frisch's partition
(Chem. Phys. Lett. 257, 213 (1996)), `gen_grid.stratmann`, every other
argument unchanged. At PySCF 2.14.0 `get_partition` sends only
`original_becke` and `becke_lko` to its C partition; any other scheme takes
its Python path, which for each pair i > j forms
`g = (|r - R_i| - |r - R_j|) / R_ij`, applies the radius adjustment
**first**, `g = g + a_ij (1 - g^2)` (the `fadjust` that
`radi.treutler_atomic_radii_adjust(mol, radi.BRAGG_RADII)` returns), and
then `becke_scheme(g)`, multiplying P_i by (1 - g) / 2 and P_j by
(1 + g) / 2. So the SSF step `g = (35x - 35x^3 + 21x^5 - 5x^7) / 16`,
x = nu / 0.64, with g = -1 for nu <= -0.64 and 1 for nu >= 0.64, is taken
at the Treutler-adjusted nu, as `fb_grid::becke` adjusts it. PySCF's
`stratmann` is the cell function alone: no screening of the points the SSF
paper's eq. 15 drops is applied, and every weight is P_A / sum_B P_B.

The `errors` golden integrates the tree's own SAD densities: the basis is
read from `data/basis/cc-pVDZ.json` (never PySCF's builtin cc-pVDZ) and the
densities from `data/sad/cc-pVDZ/<Z>.npy`, both evaluated here in the tree's
normalisation (see `stamp_density`). experimental/grid/tests/data/README.md
documents every file's layout.

    uv run --group tools python tools/grid/reference.py          # write
    uv run --group tools python tools/grid/reference.py --check  # compare

`--check` writes into a temporary directory and compares every file with the
committed one at 1e-12 relative; it exits 1 on a difference or a missing or
extra file. The files are never hand-edited.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import tempfile

import numpy as np
import pyscf
from pyscf import gto
from pyscf.data import elements
from pyscf.dft import gen_grid, radi

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "experimental" / "grid" / "tests" / "data"
BASIS_JSON = REPO / "data" / "basis" / "cc-pVDZ.json"
STAMPS = REPO / "data" / "sad" / "cc-pVDZ"

# H to Kr: the elements the atomic tables cover.
ELEMENTS = list(range(1, 37))
RADIAL_ELEMENTS = [1, 6, 8, 16, 26, 36]
RADIAL_LEVELS = [0, 3, 9]
SHELL_LEVELS = [0, 3, 9]
POINT_CASES = [(1, 3), (6, 3), (8, 3), (26, 1)]
ERROR_LEVELS = [1, 3, 5]
MOLECULAR_LEVEL = 3

# The bar the stamp's trace(D S) is held to, and the bar on the level-5
# atomic integral, both absolute in electrons: the first shows the density
# here is the stamp's, the second that PySCF's grid integrates it.
TRACE_BAR = 1e-9
LEVEL5_BAR = 1e-5

# Becke points: a box `BOX_PAD` bohr beyond the nuclei, plus a Gaussian cloud
# of width `CLOUD_SIGMA` bohr about each nucleus.
BECKE_SEED = 5278
BECKE_BOX_POINTS = 160
BECKE_CLOUD_POINTS = 48
BOX_PAD = 3.0
CLOUD_SIGMA = 0.6
# The random molecule: 4 atoms of H, C, O in a cube of this side, no two
# nuclei nearer than MIN_SEPARATION bohr.
RANDOM_SEED = 52780
RANDOM_ATOMS = 4
RANDOM_CHOICES = [1, 6, 8]
RANDOM_CUBE = 4.0
MIN_SEPARATION = 1.5

# The bar every stored row of SSF weights over the atoms is held to: it sums
# to 1 to within it, absolute.
ROW_SUM_BAR = 1e-14

# The comparison bar of --check (relative), and the JSON keys it skips.
CHECK_RTOL = 1e-12
UNCOMPARED = {"pyscf_version"}

ANGSTROM = 1.0 / pyscf.lib.param.BOHR  # bohr per angstrom


def water() -> tuple[list[int], np.ndarray]:
    """tests/data/h2o.xyz, the tree's water, in bohr."""
    xyz = [
        [0.000000, 0.000000, 0.117300],
        [0.000000, 0.757200, -0.469200],
        [0.000000, -0.757200, -0.469200],
    ]
    return [8, 1, 1], np.array(xyz) * ANGSTROM


def formaldehyde() -> tuple[list[int], np.ndarray]:
    """Formaldehyde, C-O 1.205 A, C-H 1.111 A, H-C-O 121.8 degrees, in bohr."""
    theta = math.radians(121.8)
    ch = 1.111
    hx, hz = ch * math.sin(theta), ch * math.cos(theta)
    xyz = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.205], [hx, 0.0, hz], [-hx, 0.0, hz]]
    return [6, 8, 1, 1], np.array(xyz) * ANGSTROM


def random_molecule() -> tuple[list[int], np.ndarray]:
    """RANDOM_ATOMS seeded H/C/O atoms, no pair nearer than MIN_SEPARATION."""
    rng = np.random.default_rng(RANDOM_SEED)
    while True:
        z = [int(c) for c in rng.choice(RANDOM_CHOICES, RANDOM_ATOMS)]
        xyz = rng.uniform(0.0, RANDOM_CUBE, (RANDOM_ATOMS, 3))
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
        if d[np.triu_indices(RANDOM_ATOMS, 1)].min() >= MIN_SEPARATION:
            return z, xyz


MOLECULES = {
    "water": water,
    "formaldehyde": formaldehyde,
    "random4": random_molecule,
}
BECKE_MOLECULES = ["water", "formaldehyde", "random4"]
GRID_MOLECULES = ["water", "formaldehyde"]


def molecule(z: list[int], xyz: np.ndarray, labelled: bool = False) -> gto.Mole:
    """A PySCF molecule on these nuclei, in bohr.

    The basis is STO-3G only because PySCF wants one for every atom; no
    grid here reads it.

    `labelled` names each atom apart (`H1`, `H2`), so a per-symbol table
    (`gen_atomic_grids`', `get_partition`'s) holds one entry per atom.
    """
    atoms = []
    for i, (charge, r) in enumerate(zip(z, xyz, strict=True)):
        symbol = elements.ELEMENTS[charge]
        atoms.append([f"{symbol}{i + 1}" if labelled else symbol, tuple(r)])
    mol = gto.Mole()
    mol.build(atom=atoms, unit="Bohr", basis="sto-3g", spin=sum(z) % 2, verbose=0)
    return mol


def geometry(z: list[int], xyz: np.ndarray) -> dict:
    return {"z": z, "coords_bohr": xyz.tolist()}


def atomic_grid(z: int, level: int) -> tuple[np.ndarray, np.ndarray]:
    """`gen_atomic_grids`' coordinates (about the nucleus) and weights."""
    mol = molecule([z], np.zeros((1, 3)))
    table = gen_grid.gen_atomic_grids(
        mol,
        level=level,
        radi_method=radi.treutler_ahlrichs,
        prune=gen_grid.nwchem_prune,
    )
    return table[mol.atom_symbol(0)]


def shells(z: int, level: int) -> dict:
    """The per-radial-shell table `gen_atomic_grids` builds for (z, level)."""
    n_rad = int(gen_grid._default_rad(z, level))
    n_ang = int(gen_grid._default_ang(z, level))
    r, dr = radi.treutler_ahlrichs(n_rad, z)
    angs = np.asarray(gen_grid.nwchem_prune(z, r, n_ang))
    coords, _vol = atomic_grid(z, level)
    if coords.shape[0] != angs.sum():
        raise SystemExit(f"Z={z} level {level}: the pruned table is not the grid")
    return {"n_rad": n_rad, "n_ang": n_ang, "r": r, "dr": dr, "angs": angs}


def molecular_grid(
    mol: gto.Mole, level: int, scheme=gen_grid.original_becke
) -> tuple[list, list]:
    """`get_partition` per atom, unsorted, atoms in input order, under the
    partition `scheme` (`gen_grid.original_becke` or `gen_grid.stratmann`)."""
    table = gen_grid.gen_atomic_grids(
        mol,
        level=level,
        radi_method=radi.treutler_ahlrichs,
        prune=gen_grid.nwchem_prune,
    )
    return gen_grid.get_partition(
        mol,
        table,
        radii_adjust=radi.treutler_atomic_radii_adjust,
        atomic_radii=radi.BRAGG_RADII,
        becke_scheme=scheme,
        concat=False,
    )


def becke_weights(
    z: list[int],
    xyz: np.ndarray,
    points: np.ndarray,
    scheme=gen_grid.original_becke,
) -> np.ndarray:
    """Every atom's normalised partition weight at `points`, (points, natm).

    `get_partition` with each atom's "grid" the points themselves and unit
    volumes, so its weight is that atom's w_A = P_A / sum_B P_B, computed by
    PySCF's own partition under `scheme`: its C one for `original_becke`,
    its Python one for `stratmann`.
    """
    mol = molecule(z, xyz, labelled=True)
    table = {
        mol.atom_symbol(a): (points - xyz[a], np.ones(len(points)))
        for a in range(mol.natm)
    }
    _, weights = gen_grid.get_partition(
        mol,
        table,
        radii_adjust=radi.treutler_atomic_radii_adjust,
        atomic_radii=radi.BRAGG_RADII,
        becke_scheme=scheme,
        concat=False,
    )
    return np.stack(weights, axis=1)


def becke_points(xyz: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo, hi = xyz.min(axis=0) - BOX_PAD, xyz.max(axis=0) + BOX_PAD
    box = rng.uniform(lo, hi, (BECKE_BOX_POINTS, 3))
    clouds = [
        r + CLOUD_SIGMA * rng.standard_normal((BECKE_CLOUD_POINTS, 3)) for r in xyz
    ]
    return np.vstack([box, *clouds])


# ---- The tree's SAD density -------------------------------------------------


def basis_shells(document: dict, z: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Element z's shells as fb_io::basis reads them: (l, exponents, raw
    coefficients), in document order, a general contraction one shell per
    column and an sp block one shell per momentum."""
    out = []
    for block in document["elements"][str(z)]["electron_shells"]:
        momenta = block["angular_momentum"]
        exps = np.array([float(e) for e in block["exponents"]])
        columns = block["coefficients"]
        per_column = len(momenta) == len(columns)
        for c, column in enumerate(columns):
            l_val = momenta[c] if per_column else momenta[0]
            out.append((l_val, exps, np.array([float(x) for x in column])))
    return out


def radial_norm(l_val: int, a: np.ndarray) -> np.ndarray:
    """n with n^2 int_0^inf r^(2l+2) exp(-2 a r^2) dr = 1."""
    return np.sqrt(2.0 * (2.0 * a) ** (l_val + 1.5) / math.gamma(l_val + 1.5))


class StampDensity:
    """One element's spherically averaged SAD density, the tree's.

    The stamp D is over the atom's spherical AOs in fb-basis' order: shell
    by shell in document order, each shell's 2l+1 functions together. Each
    function is R_s(r) Y_lm with Y_lm a real harmonic of unit norm on the
    sphere and R_s = sum_k c_k n_l(a_k) r^l exp(-a_k r^2), the raw
    coefficients over unit-normalised primitives: fb-basis'
    `primitive_normalized`, which does not renormalise the contraction. The
    m-average of rho is then

        rho(r) = (1/4 pi) sum_l sum_{s,t of momentum l} T_st R_s(r) R_t(r),

    T_st = sum_m D[(s, m), (t, m)], with no harmonic evaluated, and
    trace(D S) = sum_l sum_st T_st S_st, S_st the radial overlap of R_s and
    R_t: the overlap the tree's S is, so this is Z for a stamp.
    """

    def __init__(self, document: dict, z: int) -> None:
        shells = basis_shells(document, z)
        d = np.load(STAMPS / f"{z:03d}.npy")
        n = sum(2 * l_val + 1 for l_val, _, _ in shells)
        if d.shape != (n, n):
            raise SystemExit(f"Z={z}: stamp is {d.shape}, the basis has {n} AOs")
        offsets = np.cumsum([0] + [2 * l_val + 1 for l_val, _, _ in shells])
        self.blocks = []
        trace = 0.0
        for l_val in sorted({s[0] for s in shells}):
            idx = [i for i, s in enumerate(shells) if s[0] == l_val]
            width = 2 * l_val + 1
            t = np.array(
                [
                    [
                        sum(d[offsets[i] + m, offsets[j] + m] for m in range(width))
                        for j in idx
                    ]
                    for i in idx
                ]
            )
            prims = [
                (shells[i][1], shells[i][2] * radial_norm(l_val, shells[i][1]))
                for i in idx
            ]
            s = np.array(
                [
                    [
                        np.sum(
                            np.outer(ci, cj)
                            * math.gamma(l_val + 1.5)
                            / (2.0 * np.add.outer(ai, aj) ** (l_val + 1.5))
                        )
                        for aj, cj in prims
                    ]
                    for ai, ci in prims
                ]
            )
            trace += float(np.sum(t * s))
            self.blocks.append((l_val, t, prims))
        self.trace = trace

    def __call__(self, r: np.ndarray) -> np.ndarray:
        rho = np.zeros_like(r)
        r2 = r * r
        for l_val, t, prims in self.blocks:
            radial = np.stack(
                [r**l_val * (np.exp(-np.outer(r2, a)) @ c) for a, c in prims],
                axis=1,
            )
            rho += np.einsum("ps,st,pt->p", radial, t, radial)
        return rho / (4.0 * math.pi)


# ---- The goldens -------------------------------------------------------------


def write_json(path: pathlib.Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, indent=1) + "\n")


def write_radial(out: pathlib.Path) -> None:
    rows, cases = [], []
    offset = 0
    for z in RADIAL_ELEMENTS:
        for level in RADIAL_LEVELS:
            n_rad = int(gen_grid._default_rad(z, level))
            r, dr = radi.treutler_ahlrichs(n_rad, z)
            rows.append(np.stack([r, dr], axis=1))
            cases.append(
                {
                    "z": z,
                    "level": level,
                    "n_rad": n_rad,
                    "xi": float(radi._treutler_ahlrichs_xi[z]),
                    "offset": offset,
                }
            )
            offset += n_rad
    data = np.vstack(rows)
    np.save(out / "radial.npy", data)
    write_json(
        out / "radial.json",
        {
            "file": "radial.npy",
            "shape": list(data.shape),
            "columns": ["r_bohr", "dr"],
            "cases": cases,
        },
    )


def write_atomic_shells(out: pathlib.Path) -> None:
    rows, cases = [], []
    offset = 0
    for z in ELEMENTS:
        for level in SHELL_LEVELS:
            t = shells(z, level)
            weight = 4.0 * np.pi * t["r"] ** 2 * t["dr"]
            rows.append(np.stack([t["r"], weight, t["angs"].astype(float)], axis=1))
            cases.append(
                {
                    "z": z,
                    "level": level,
                    "n_rad": t["n_rad"],
                    "n_ang": t["n_ang"],
                    "n_points": int(t["angs"].sum()),
                    "bragg_radius_bohr": float(radi.BRAGG_RADII[z]),
                    "offset": offset,
                }
            )
            offset += t["n_rad"]
    data = np.vstack(rows)
    np.save(out / "atomic_shells.npy", data)
    write_json(
        out / "atomic_shells.json",
        {
            "file": "atomic_shells.npy",
            "shape": list(data.shape),
            "columns": ["r_bohr", "radial_weight", "n_lebedev"],
            "cases": cases,
        },
    )


def write_atomic_points(out: pathlib.Path) -> None:
    rows, cases = [], []
    offset = 0
    for z, level in POINT_CASES:
        coords, vol = atomic_grid(z, level)
        rows.append(np.hstack([coords, vol[:, None]]))
        cases.append({"z": z, "level": level, "n_points": len(vol), "offset": offset})
        offset += len(vol)
    data = np.vstack(rows)
    np.save(out / "atomic_points.npy", data)
    write_json(
        out / "atomic_points.json",
        {
            "file": "atomic_points.npy",
            "shape": list(data.shape),
            "columns": ["x_bohr", "y_bohr", "z_bohr", "weight"],
            "cases": cases,
        },
    )


def write_becke(out: pathlib.Path) -> None:
    cases = []
    for i, name in enumerate(BECKE_MOLECULES):
        z, xyz = MOLECULES[name]()
        seed = BECKE_SEED + i
        points = becke_points(xyz, seed)
        weights = becke_weights(z, xyz, points)
        np.save(out / f"becke_{name}_points.npy", points)
        np.save(out / f"becke_{name}_weights.npy", weights)
        cases.append(
            {
                "name": name,
                **geometry(z, xyz),
                "seed": seed,
                "points_file": f"becke_{name}_points.npy",
                "points_shape": list(points.shape),
                "weights_file": f"becke_{name}_weights.npy",
                "weights_shape": list(weights.shape),
            }
        )
    write_json(
        out / "becke.json",
        {
            "box_points": BECKE_BOX_POINTS,
            "box_pad_bohr": BOX_PAD,
            "cloud_points_per_atom": BECKE_CLOUD_POINTS,
            "cloud_sigma_bohr": CLOUD_SIGMA,
            "random4": {
                "seed": RANDOM_SEED,
                "choices": RANDOM_CHOICES,
                "cube_bohr": RANDOM_CUBE,
                "min_separation_bohr": MIN_SEPARATION,
            },
            "cases": cases,
        },
    )


def write_molecular(out: pathlib.Path) -> None:
    cases = []
    for name in GRID_MOLECULES:
        z, xyz = MOLECULES[name]()
        coords, weights = molecular_grid(molecule(z, xyz), MOLECULAR_LEVEL)
        counts = [len(w) for w in weights]
        data = np.hstack([np.vstack(coords), np.hstack(weights)[:, None]])
        np.save(out / f"molecular_{name}.npy", data)
        cases.append(
            {
                "name": name,
                **geometry(z, xyz),
                "level": MOLECULAR_LEVEL,
                "file": f"molecular_{name}.npy",
                "shape": list(data.shape),
                "atom_counts": counts,
                "atom_offsets": np.cumsum([0, *counts[:-1]]).tolist(),
            }
        )
    write_json(
        out / "molecular.json",
        {"columns": ["x_bohr", "y_bohr", "z_bohr", "weight"], "cases": cases},
    )


def sad_densities() -> tuple[dict, dict, list[int]]:
    """The basis document, every carried element's StampDensity, and the
    elements H to Kr it does not carry; a stamp whose trace(D S) is off Z
    by more than TRACE_BAR is refused."""
    document = json.loads(BASIS_JSON.read_text())
    carried = {int(z) for z in document["elements"]}
    densities = {}
    missing = []
    for z in ELEMENTS:
        if z not in carried or not (STAMPS / f"{z:03d}.npy").exists():
            missing.append(z)
            continue
        densities[z] = StampDensity(document, z)
        if abs(densities[z].trace - z) > TRACE_BAR:
            raise SystemExit(f"Z={z}: trace(D S) = {densities[z].trace!r}")
    return document, densities, missing


def superposed_integral(
    densities: dict, z: list[int], xyz: np.ndarray, coords: list, weights: list
) -> float:
    """sum_g w_g sum_B rho_{Z_B}(|r_g - R_B|) over a molecular grid."""
    points = np.vstack(coords)
    w = np.hstack(weights)
    rho = sum(
        densities[zb](np.linalg.norm(points - rb, axis=1))
        for zb, rb in zip(z, xyz, strict=True)
    )
    return float(w @ rho)


def write_errors(out: pathlib.Path) -> None:
    document, densities, missing = sad_densities()

    atoms = []
    for z, rho in densities.items():
        row = {"z": z, "trace_ds": rho.trace, "levels": []}
        for level in ERROR_LEVELS:
            coords, vol = atomic_grid(z, level)
            integral = float(vol @ rho(np.linalg.norm(coords, axis=1)))
            if level == 5 and abs(integral - z) > LEVEL5_BAR:
                raise SystemExit(f"Z={z}: level 5 integrates to {integral!r}")
            row["levels"].append(
                {
                    "level": level,
                    "n_points": len(vol),
                    "integral": integral,
                    "error": integral - z,
                }
            )
        atoms.append(row)

    molecules = []
    for name in GRID_MOLECULES:
        z, xyz = MOLECULES[name]()
        mol = molecule(z, xyz)
        row = {"name": name, **geometry(z, xyz), "electrons": sum(z), "levels": []}
        for level in ERROR_LEVELS:
            coords, weights = molecular_grid(mol, level)
            integral = superposed_integral(densities, z, xyz, coords, weights)
            row["levels"].append(
                {
                    "level": level,
                    "n_points": sum(len(w) for w in weights),
                    "integral": integral,
                    "error": integral - sum(z),
                }
            )
        molecules.append(row)

    write_json(
        out / "errors.json",
        {
            "basis": document["name"],
            "basis_file": "data/basis/cc-pVDZ.json",
            "stamps": "data/sad/cc-pVDZ/<Z>.npy",
            "levels": ERROR_LEVELS,
            "missing": missing,
            "atoms": atoms,
            "molecules": molecules,
        },
    )


def write_ssf(out: pathlib.Path) -> None:
    """The `becke`, `molecular` and molecular `errors` cases under
    `gen_grid.stratmann`: the weights at `becke`'s points, the molecular
    grids' weights alone at ERROR_LEVELS, and each grid's error on the
    superposed SAD density."""
    becke_cases = []
    for i, name in enumerate(BECKE_MOLECULES):
        z, xyz = MOLECULES[name]()
        seed = BECKE_SEED + i
        points = becke_points(xyz, seed)
        weights = becke_weights(z, xyz, points, gen_grid.stratmann)
        worst = float(np.abs(weights.sum(axis=1) - 1.0).max())
        if not worst <= ROW_SUM_BAR:
            raise SystemExit(f"ssf {name}: a weight row sums to 1 within {worst!r}")
        np.save(out / f"ssf_becke_{name}_weights.npy", weights)
        becke_cases.append(
            {
                "name": name,
                **geometry(z, xyz),
                "seed": seed,
                "points_file": f"becke_{name}_points.npy",
                "points_shape": list(points.shape),
                "weights_file": f"ssf_becke_{name}_weights.npy",
                "weights_shape": list(weights.shape),
            }
        )

    _, densities, _ = sad_densities()
    grid_cases = []
    for name in GRID_MOLECULES:
        z, xyz = MOLECULES[name]()
        mol = molecule(z, xyz)
        for level in ERROR_LEVELS:
            coords, weights = molecular_grid(mol, level, gen_grid.stratmann)
            counts = [len(w) for w in weights]
            data = np.hstack(weights)
            integral = superposed_integral(densities, z, xyz, coords, weights)
            file = f"ssf_molecular_{name}_level{level}.npy"
            np.save(out / file, data)
            grid_cases.append(
                {
                    "name": name,
                    **geometry(z, xyz),
                    "level": level,
                    "file": file,
                    "shape": list(data.shape),
                    "atom_counts": counts,
                    "atom_offsets": np.cumsum([0, *counts[:-1]]).tolist(),
                    "electrons": sum(z),
                    "integral": integral,
                    "error": integral - sum(z),
                }
            )

    write_json(
        out / "ssf.json",
        {
            "becke_scheme": "gen_grid.stratmann",
            "a": 0.64,
            "row_sum_bar": ROW_SUM_BAR,
            "becke": {"cases": becke_cases},
            "molecular": {
                "levels": ERROR_LEVELS,
                "basis_file": "data/basis/cc-pVDZ.json",
                "stamps": "data/sad/cc-pVDZ/<Z>.npy",
                "cases": grid_cases,
            },
        },
    )


def write_all(out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_radial(out)
    write_atomic_shells(out)
    write_atomic_points(out)
    write_becke(out)
    write_molecular(out)
    write_errors(out)
    write_ssf(out)
    write_json(
        out / "index.json",
        {
            "pyscf_version": pyscf.__version__,
            "goldens": [
                "radial",
                "atomic_shells",
                "atomic_points",
                "becke",
                "molecular",
                "errors",
                "ssf",
            ],
        },
    )


# ---- --check -----------------------------------------------------------------


def close(a: float, b: float, scale: float) -> bool:
    return abs(a - b) <= CHECK_RTOL * max(abs(a), abs(b), scale)


def same_json(a, b, where: str, scale: float = 1.0) -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{where}: keys {sorted(a)} != {sorted(b)}"]
        return [
            d
            for k in a
            if k not in UNCOMPARED
            for d in same_json(a[k], b[k], f"{where}.{k}", scale)
        ]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{where}: length {len(a)} != {len(b)}"]
        return [
            d
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            for d in same_json(x, y, f"{where}[{i}]", scale)
        ]
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool | str) or isinstance(b, bool | str):
            return [f"{where}: {a!r} != {b!r}"]
        return [] if close(a, b, scale) else [f"{where}: {a!r} != {b!r}"]
    return [] if a == b else [f"{where}: {a!r} != {b!r}"]


def same_npy(a: np.ndarray, b: np.ndarray, where: str) -> list[str]:
    if a.shape != b.shape or a.dtype != b.dtype:
        return [f"{where}: {a.shape} {a.dtype} != {b.shape} {b.dtype}"]
    # Relative to each element, and to the array's largest, so an element
    # that is zero to rounding does not demand bitwise agreement.
    scale = max(np.abs(a).max(initial=0.0), np.abs(b).max(initial=0.0))
    bar = CHECK_RTOL * np.maximum(np.maximum(np.abs(a), np.abs(b)), scale)
    worst = np.abs(a - b) - bar
    if (worst > 0).any():
        i = int(np.argmax(worst))
        return [f"{where}: element {i} {a.flat[i]!r} != {b.flat[i]!r}"]
    return []


def check() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        write_all(fresh)
        wanted = {p.name for p in fresh.iterdir()}
        # xc* is reference_xc.py's, ks* reference_ks.py's and its siblings',
        # d3* reference_ks_breadth.py's, kohn_sham* reference_kohn_sham.py's
        # and uks* reference_uks.py's: not compared here.
        others = ("README", "xc", "ks", "d3", "kohn_sham", "uks")
        have = {p.name for p in OUT.iterdir() if not p.name.startswith(others)}
        diffs = [f"missing: {n}" for n in sorted(wanted - have)]
        diffs += [f"extra: {n}" for n in sorted(have - wanted)]
        for name in sorted(wanted & have):
            if name.endswith(".json"):
                a = json.loads((fresh / name).read_text())
                b = json.loads((OUT / name).read_text())
                diffs += same_json(a, b, name)
            else:
                diffs += same_npy(np.load(fresh / name), np.load(OUT / name), name)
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
    args = parser.parse_args()
    if args.check:
        return check()
    write_all(OUT)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
