#!/usr/bin/env python3
"""Write fb-grid's goldens of the functionals and the dispersion past B3LYP
(.../tests/data/ks_breadth* and d3.json).

**`ks_breadth*`**: `reference_ks_scf.py`'s files, by its own code, for TPSS,
r2SCAN, CAM-B3LYP and wB97X: PySCF's density-fitted closed-shell Kohn-Sham of
water, formaldehyde and H2S on the SSF grids of levels 1 and 3, and at level
1 the gradient with the grid's and the fitting set's responses, on
water held to the five-point difference of its own energy. That difference
is what says `grid_response` is whole for a meta-GGA and for a
range-separated hybrid. The two hybrids are spelled by libxc's own names:
their attenuated exchange has parameters PySCF's `xc` strings cannot set.
Their long-range K is fitted as the full one is, in the same cc-pVDZ-JKFIT,
over erf(omega r)/r in the three-centre integrals and the metric both, the
metric's near-null space dropped (`METRIC_CUTOFF`).

**`d3.json`**: Grimme's D3 with Becke-Johnson damping and no three-body term,
by the `dftd3` package (simple-dftd3), with B3LYP's and PBE's parameters, on
the three molecules and on a seeded 12-atom H/C/N/O/S cluster: the energy,
its gradient, the coordination numbers and every pair's C6. The package
returns neither of the last two. Its pairwise energies with the damping off
are -C6/R^6, so a pair's C6 is read from them; the coordination numbers are
computed here (`coordination_numbers`), from its own radii, and the C6 that
they give over its own reference table is held to the package's (`C6_BAR`).
Its gradient is held to the five-point difference of its energy
(`D3_FD_BAR`).

    uv run --group tools python tools/grid/reference_ks_breadth.py          # write
    uv run --group tools python tools/grid/reference_ks_breadth.py --check  # compare

`--check` is `reference_ks_scf.py`'s, and compares `d3.json` at 1e-12.
`--only d3` or `--only ks` takes one half. Some minutes either way, all but
a second of it the 144 displaced SCFs.
experimental/grid/tests/data/README.md documents every file.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import pathlib
import sys
import time
import tomllib

# First: it sets one thread to a process before numpy loads its BLAS.
import reference_ks_scf as ks_scf  # isort: skip

import dftd3
import numpy as np
import reference
from dftd3 import _libdftd3
from dftd3.interface import DispersionModel, RationalDampingParam
from pyscf import df

OUT = reference.OUT
FUNCTIONALS = {
    "tpss": "MGGA_X_TPSS, MGGA_C_TPSS",
    "r2scan": "MGGA_X_R2SCAN, MGGA_C_R2SCAN",
    "camb3lyp": "HYB_GGA_XC_CAM_B3LYP",
    "wb97x": "HYB_GGA_XC_WB97X",
}
# libxc's density threshold: a decade and more above the densities at which
# wB97X (3e-22) and TPSS turn NaN; the energy below it is under 1e-23 hartree
# a unit of the grid's weight.
DENSITY_THRESHOLD = 1e-18


def start() -> None:
    """A process's one-time setup: `reference_ks_scf.py`'s, with these
    functionals registered beside its own."""
    ks_scf.start()
    register = ks_scf.ks.register_functionals
    ks_scf.CODES.update(register(FUNCTIONALS, DENSITY_THRESHOLD))


# The long-range metric is singular to rounding in this fitting set, and
# PySCF drops its eigenvectors of eigenvalue at most this, over normalised
# fitting functions. Dropping at 1e-10 instead moves the exchange energy by up
# to 2e-8 hartree, over a self-consistent energy's bar, so the cutoff is part
# of what the energies are.
METRIC_CUTOFF = df.incore.LINEAR_DEP_THR
# And the gradient, which is not the derivative of what was dropped, sums to
# 7.5e-9 over H2S' atoms: a tenth of a gradient's bar, for `ks_scf`'s 1e-9.
TRANSLATION_BAR = 1e-8


def long_range() -> dict[str, dict[str, float]]:
    """Each range-separated functional's omega and its fraction of the
    long-range K, over and above `exact_exchange` of the full one."""
    out = {}
    for name, code in FUNCTIONALS.items():
        # libxc's (omega, alpha, beta): the long range's fraction is alpha,
        # the short range's alpha + beta.
        omega, _, beta = ks_scf.libxc.rsh_coeff(code)
        if omega != 0.0:
            out[name] = {
                "omega": float(omega),
                "fraction": float(-beta),
                "metric_cutoff": METRIC_CUTOFF,
            }
    return out


def exact_exchange() -> dict[str, float]:
    """Each functional's fraction of the full-range K, at every distance."""
    coefficients = ks_scf.dft.numint.NumInt().rsh_and_hybrid_coeff
    return {name: float(coefficients(code)[2]) for name, code in FUNCTIONALS.items()}


GOLDENS = ks_scf.Goldens(
    prefix="ks_breadth",
    functionals=FUNCTIONALS,
    start=start,
    header={"exact_exchange": exact_exchange(), "long_range": long_range()},
    density_threshold=DENSITY_THRESHOLD,
    differenced=("water",),
    translation_bar=TRANSLATION_BAR,
)

# ---- D3(BJ) -----------------------------------------------------------------

D3_FILE = "d3.json"


def damping(method: str) -> dict[str, float]:
    """`method`'s published parameters, from the package's own table."""
    path = pathlib.Path(dftd3.__file__).with_name("parameters.toml")
    table = tomllib.loads(path.read_text())["parameter"][method]["d3"]["bj"]
    # The table leaves out an s6 of 1.
    values = {"s6": 1.0, **table}
    return {key: float(values[key]) for key in ("s6", "s8", "a1", "a2")}


PARAMETERS = {method: damping(method) for method in ("b3lyp", "pbe")}
CLUSTER_SEED = 6524
CLUSTER = [1, 1, 1, 1, 6, 6, 6, 7, 7, 8, 8, 16]
# The cluster's cube and the least distance of two nuclei, bohr: close enough
# that coordination numbers are far from integers.
CLUSTER_BOX = 8.0
CLUSTER_GAP = 2.0
# The steepness of the counting function and of the C6 weights (Grimme's k1
# and k3).
K1 = 16.0
K3 = 4.0
# The C6 of these coordination numbers against the package's, relative.
C6_BAR = 1e-12
# The gradient against the energy's five-point difference: its step (bohr)
# and bar (hartree/bohr). Energies near 0.1 hartree are rounded at 1e-17,
# 1e-14 over the step; the truncation is h^4 E^(5) / 30.
D3_FD_STEP = 1e-3
D3_FD_BAR = 1e-11
D3_TRANSLATION_BAR = 1e-15


class Library:
    """What the package's own data say, read out of its Fortran modules: its
    interface returns none of it."""

    MAX_REFERENCES = 7
    MAX_ELEMENT = 103

    def __init__(self) -> None:
        self.lib = ctypes.CDLL(_libdftd3.__file__)
        getattr(self.lib, "__dftd3_reference_MOD_init_reference_c6")()
        counts = ctypes.c_int * self.MAX_ELEMENT
        numbers = ctypes.c_double * (self.MAX_ELEMENT * self.MAX_REFERENCES)
        module = "__dftd3_reference_MOD_"
        self.counts = np.array(counts.in_dll(self.lib, f"{module}number_of_references"))
        table = np.array(numbers.in_dll(self.lib, f"{module}reference_cn"))
        self.table = table.reshape(self.MAX_ELEMENT, self.MAX_REFERENCES)

    def call(self, name: str, *arguments: int) -> float:
        function = getattr(self.lib, name)
        function.restype = ctypes.c_double
        return function(*(ctypes.byref(ctypes.c_int(a)) for a in arguments))

    def references(self, z: int) -> np.ndarray:
        """The coordination numbers of element z's reference systems."""
        return self.table[z - 1, : self.counts[z - 1]]

    def c6(self, z: int, y: int) -> np.ndarray:
        """The C6 of each of z's references with each of y's, a.u."""
        name = "__dftd3_reference_MOD_get_c6"
        return np.array(
            [
                [self.call(name, i + 1, j + 1, z, y) for j in range(self.counts[y - 1])]
                for i in range(self.counts[z - 1])
            ]
        )

    def radius(self, z: int) -> float:
        """The covalent radius the coordination number counts with, bohr:
        Pyykko's, by the 4/3 of the D3 paper."""
        return self.call("__mctc_data_covrad_MOD_get_covalent_rad_num", z)

    def r4r2(self, z: int) -> float:
        """sqrt(Z^1/2 <r^4>/<r^2> / 2): C8_AB = 3 C6_AB q_A q_B."""
        return self.call("__dftd3_data_r4r2_MOD_get_r4r2_val_num", z)


def coordination_numbers(library: Library, z: list[int], xyz: np.ndarray) -> np.ndarray:
    radii = np.array([library.radius(q) for q in z])
    r = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    np.fill_diagonal(r, 1.0)
    counts = 1.0 / (1.0 + np.exp(-K1 * (np.add.outer(radii, radii) / r - 1.0)))
    np.fill_diagonal(counts, 0.0)
    return counts.sum(axis=1)


def interpolated_c6(library: Library, z: list[int], cn: np.ndarray) -> np.ndarray:
    weights = []
    for q, n in zip(z, cn, strict=True):
        w = np.exp(-K3 * (n - library.references(q)) ** 2)
        weights.append(w / w.sum())
    return np.array(
        [
            [u @ library.c6(p, q) @ v for q, v in zip(z, weights, strict=True)]
            for p, u in zip(z, weights, strict=True)
        ]
    )


def cluster() -> tuple[list[int], np.ndarray]:
    """The seeded cluster: each nucleus uniform in the cube, redrawn until it
    is CLUSTER_GAP from those before it."""
    rng = np.random.default_rng(CLUSTER_SEED)
    placed: list[np.ndarray] = []
    while len(placed) < len(CLUSTER):
        r = rng.uniform(0.0, CLUSTER_BOX, 3)
        if all(np.linalg.norm(r - s) >= CLUSTER_GAP for s in placed):
            placed.append(r)
    return CLUSTER, np.array(placed)


def d3_case(library: Library, name: str, z: list[int], xyz: np.ndarray) -> dict:
    charges = np.array(z)

    def dispersion(parameters, positions, grad=False) -> dict:
        return DispersionModel(charges, positions).get_dispersion(parameters, grad)

    cn = coordination_numbers(library, z, xyz)
    bare = RationalDampingParam(s6=1.0, s8=0.0, s9=0.0, a1=0.0, a2=0.0)
    pairs = DispersionModel(charges, xyz).get_pairwise_dispersion(bare)
    # Each pair's energy is halved between (A, B) and (B, A).
    r = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    package = -2.0 * pairs["additive pairwise energy"] * r**6
    c6 = interpolated_c6(library, z, cn)
    off = ~np.eye(len(z), dtype=bool)
    c6_error = float(np.abs(package / c6 - 1.0)[off].max())
    if not c6_error <= C6_BAR:
        raise SystemExit(f"{name}: a C6 is off the package's by {c6_error!r}")

    rows = []
    for method, values in PARAMETERS.items():
        # s9 = 0: no three-body term.
        parameters = RationalDampingParam(**values, s9=0.0)
        at = dispersion(parameters, xyz, grad=True)
        gradient = np.array(at["gradient"])
        moved = np.empty((*xyz.shape, 4))
        for index in np.ndindex(*moved.shape):
            atom, axis, offset = index
            positions = xyz.copy()
            positions[atom, axis] += ks_scf.FD_OFFSETS[offset] * D3_FD_STEP
            moved[index] = dispersion(parameters, positions)["energy"]
        m2, m1, p1, p2 = np.moveaxis(moved, 2, 0)
        five = (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * D3_FD_STEP)
        fd_error = float(np.abs(five - gradient).max())
        translation = float(np.abs(gradient.sum(axis=0)).max())
        if not fd_error <= D3_FD_BAR:
            raise SystemExit(f"{name} {method}: the difference is off by {fd_error!r}")
        if not translation <= D3_TRANSLATION_BAR:
            raise SystemExit(f"{name} {method}: sum_A dE/dR_A = {translation!r}")
        rows.append(
            {
                "method": method,
                "energy": float(at["energy"]),
                "gradient": gradient.tolist(),
                "fd_error": fd_error,
                "translation": translation,
            }
        )
    return {
        "name": name,
        **reference.geometry(z, xyz),
        "coordination_numbers": cn.tolist(),
        "c6": c6.tolist(),
        "c6_error": c6_error,
        "dispersion": rows,
    }


def d3_goldens() -> dict:
    library = Library()
    systems = {**ks_scf.geometries(), "cluster": cluster()}
    return {
        "dftd3_version": dftd3.__version__,
        "parameters": PARAMETERS,
        "cluster_seed": CLUSTER_SEED,
        "bars": {
            "c6": C6_BAR,
            "fd_step": D3_FD_STEP,
            "fd": D3_FD_BAR,
            "translation": D3_TRANSLATION_BAR,
        },
        "cases": [d3_case(library, name, *at) for name, at in systems.items()],
    }


def d3_comparable(value):
    """`d3.json` without its checks' own errors, which are rounding."""
    if isinstance(value, dict):
        dropped = {"c6_error", "fd_error", "translation", "dftd3_version"}
        return {k: d3_comparable(v) for k, v in value.items() if k not in dropped}
    if isinstance(value, list):
        return [d3_comparable(v) for v in value]
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare, write nothing")
    parser.add_argument("--only", choices=["ks", "d3"], help="one half")
    parser.add_argument(
        "--processes", type=int, default=3, help="one-thread processes (default 3)"
    )
    args = parser.parse_args()
    clock = time.perf_counter()
    status = 0
    if args.only != "ks":
        fresh = d3_goldens()
        if args.check:
            committed = json.loads((OUT / D3_FILE).read_text())
            diffs = reference.same_json(
                d3_comparable(fresh), d3_comparable(committed), D3_FILE
            )
            print("\n".join([*diffs, f"{D3_FILE}: {len(diffs)} difference(s)"]))
            status |= bool(diffs)
        else:
            reference.write_json(OUT / D3_FILE, fresh)
            print(f"wrote {OUT / D3_FILE}")
    if args.only != "d3":
        if args.check:
            status |= ks_scf.check(args.processes, GOLDENS)
        else:
            for line in ks_scf.write_all(OUT, args.processes, None, GOLDENS):
                raise SystemExit(line)
            print(f"wrote the {GOLDENS.prefix}* files in {OUT}")
    print(f"{time.perf_counter() - clock:.0f} s")
    return int(status)


if __name__ == "__main__":
    sys.exit(main())
