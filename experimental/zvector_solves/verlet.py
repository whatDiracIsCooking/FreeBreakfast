"""x₂ by one position-Verlet step from x₀, x₁ and the gradient at x₁ (#5982).

    x₂ = 2 x₁ − x₀ + a(x₁) Δt²,   a = −∇E / m

Usage (stdlib only, from the repository root)::

    python experimental/zvector_solves/verlet.py \
        --x0 x0.xyz --x1 x1.xyz --gradient gradient.npy --out x2.xyz [--dt-fs 0.5]

Units: the xyz files are in Ångström; the gradient is `free-breakfast`'s
`gradient.npy`, n_atom × 3 in hartree/bohr, in the xyz's atom order; the
masses are the tree's (`fb_core::constants::ISOTOPE_MASSES`, PySCF's common
isotope masses, in daltons), times `ELECTRON_MASSES_PER_DALTON`; Δt is in
femtoseconds, taken to atomic time units by 1 a.u. = 2.4188843265857e-2 fs.
a Δt² is then in bohr, and x₂ is written in Ångström. It prints
|x₂ − (2 x₁ − x₀)| = |a| Δt², the curvature the step adds to the straight
path, beside |x₁ − x₀|.
"""

from __future__ import annotations

import argparse
import ast
import math
import struct
import sys
from pathlib import Path

# core/host/src/constants.rs: BOHR_PER_ANGSTROM, ELECTRON_MASSES_PER_DALTON.
BOHR_PER_ANGSTROM = 1.0 / 0.529177210903
ELECTRON_MASSES_PER_DALTON = 1822.888486209
FS_PER_ATOMIC_TIME = 2.4188843265857e-2
# ISOTOPE_MASSES at the elements these paths carry (daltons).
MASSES = {"H": 1.007825, "C": 12.0, "N": 14.003074, "O": 15.994915}


def read_xyz(path: Path) -> tuple[list[str], list[list[float]]]:
    lines = path.read_text().splitlines()
    count = int(lines[0].split()[0])
    atoms = [line.split() for line in lines[2:] if line.strip()]
    if len(atoms) != count:
        sys.exit(f"{path}: {len(atoms)} atoms, its count says {count}")
    return [a[0] for a in atoms], [[float(v) for v in a[1:4]] for a in atoms]


def read_npy(path: Path) -> tuple[tuple[int, ...], list[float]]:
    """A little-endian f8 .npy, its values in C order."""
    data = path.read_bytes()
    if data[:6] != b"\x93NUMPY":
        sys.exit(f"{path}: not an .npy")
    major = data[6]
    if major == 1:
        (size,) = struct.unpack("<H", data[8:10])
        start = 10
    else:
        (size,) = struct.unpack("<I", data[8:12])
        start = 12
    header = ast.literal_eval(data[start : start + size].decode("latin1"))
    if header["descr"] != "<f8":
        sys.exit(f"{path}: {header['descr']}, not <f8")
    shape = tuple(header["shape"])
    n = math.prod(shape)
    values = list(struct.unpack(f"<{n}d", data[start + size : start + size + 8 * n]))
    if header["fortran_order"] and len(shape) == 2:
        rows, cols = shape
        values = [values[i + rows * j] for i in range(rows) for j in range(cols)]
    return shape, values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--x0", type=Path, required=True)
    parser.add_argument("--x1", type=Path, required=True)
    parser.add_argument("--gradient", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    args = parser.parse_args()

    e0, x0 = read_xyz(args.x0)
    e1, x1 = read_xyz(args.x1)
    if e0 != e1:
        sys.exit("x0 and x1: not the same atoms in the same order")
    shape, g = read_npy(args.gradient)
    if shape != (len(e1), 3):
        sys.exit(f"{args.gradient}: shape {shape}, not ({len(e1)}, 3)")
    unknown = sorted(set(e1) - MASSES.keys())
    if unknown:
        sys.exit(f"no mass for {unknown}")
    dt = args.dt_fs / FS_PER_ATOMIC_TIME

    x2, shift, step = [], [], []
    for i, element in enumerate(e1):
        m = MASSES[element] * ELECTRON_MASSES_PER_DALTON
        d = [-g[3 * i + c] / m * dt * dt / BOHR_PER_ANGSTROM for c in range(3)]
        x2.append([2 * x1[i][c] - x0[i][c] + d[c] for c in range(3)])
        shift.append(math.sqrt(sum(v * v for v in d)))
        step.append(math.sqrt(sum((x1[i][c] - x0[i][c]) ** 2 for c in range(3))))

    lines = [
        str(len(e1)),
        f"x2 = 2 x1 - x0 + a(x1) dt^2, dt {args.dt_fs} fs, x0 {args.x0.name}, "
        f"x1 {args.x1.name}, gradient {args.gradient} (Angstrom)",
    ]
    for e, p in zip(e1, x2, strict=True):
        lines.append(f"{e} {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}")
    args.out.write_text("\n".join(lines) + "\n")

    total = math.sqrt(sum(s * s for s in shift))
    moved = math.sqrt(sum(s * s for s in step))
    gnorm = math.sqrt(sum(v * v for v in g))
    worst = max(range(len(e1)), key=lambda i: shift[i])
    print(f"wrote {args.out}: {len(e1)} atoms, dt {args.dt_fs} fs = {dt:.6f} a.u.")
    print(f"|gradient| {gnorm:.6e} hartree/bohr")
    print(
        f"|x2 - (2 x1 - x0)| = |a| dt^2 {total:.6e} A "
        f"({total * BOHR_PER_ANGSTROM:.6e} bohr); "
        f"largest atom {e1[worst]}{worst} {shift[worst]:.6e} A"
    )
    print(
        f"|x1 - x0| {moved:.6e} A ({moved * BOHR_PER_ANGSTROM:.6e} bohr); "
        f"ratio {total / moved:.4e}"
    )


if __name__ == "__main__":
    main()
