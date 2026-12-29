#!/usr/bin/env python3
"""Regenerate the workspace's packed three-center kernels under
integrals/kernels/eri/density_fitting/three_center/spherical/kernels/.

The kernels are FelizJueves's (deps/FelizJueves), emitted here and committed,
so a build never runs Python. Run this after bumping that submodule:

    tools/emit/packed_three_center_kernels.py

`--out-root DIR` writes the same tree under DIR instead of
integrals/kernels/, each file at its path relative to it. The C++ tree
has no such kernels: this tool writes the workspace's alone, and its default
root is the workspace's (docs/build.md, "Build and test").

One family: FelizJueves's `Target.ERI3` built `packed=True,
spherical_aux=True, spherical_bra=True` (`eri/density_fit/kernel_eri3.py`,
"THE PACKED OUTPUT" and "THE SPHERICAL-AUX OUTPUT"; FelizJueves#745):
`ssperi3<la, lb, lP>`, the three-center `(mu nu|Q)` with the square
`eri3<la, lb, lP>`'s records and cells and all three indices real solid
harmonics, so the whole spherical transform is the kernel's,
`(2 la + 1)(2 lb + 1)(2 lP + 1)` elements a cell. Each cell's whole block
is stored at its cell table's destination offset `dst`, element
`(mu, nu, q)` at `dst + n_aux (mu (2 lb + 1) + nu) + q`, `n_aux` the aux
basis's spherical functions and the aux index fastest, a diagonal shell
pair (`diag = 1`) storing its full square. Every `la <= lb` with both at
most MAX_L (g), against every `lP` at most AUX_MAX_L (l = 8), 135 classes,
the top one (gg|8) at L = 16, each in FelizJueves's low-stack form, the only
one the mode has, so tools/emit/lowstack.py's choices do not apply. The
limits are this family's own (`FB_THREE_CENTER_MAX_MOMENTUM` and
`FB_THREE_CENTER_AUX_MAX_MOMENTUM`, three_center/three_center.h, which
three_center_launch.cu checks the table against), above the C++ tree's
`eri3` ladder (tools/emit/df_kernels.py, f and i), and equal to the
derivative families' (tools/emit/df_gradient_kernels.py), which reach g and
l = 8 too (#2385). The top classes' stack frames are large (about 19 KB
at `<4,4,8>` under nvcc, docs/memory.md, "Caps and margins"). The bra-Cartesian family,
`speri3`, is no longer carried: nothing called it (#2027).

As tools/emit/df_kernels.py does, each class is one explicit specialization
of the template `ssperi3`, and `ssperi3.h` declares the primary, every
class and `ssperi3_kernels`, the [la][lb][lP] table a launcher indexes. Every
[n, 3] record vector is split into three flat arrays
(`ir.passes.split_axes`), spelled as there, so a launcher hands the bra a
class's record rows as they are. The units include the device Boys routine
by bare name, the `eval_boys.h` integrals/kernels/shared/ carries;
this tool writes nothing there.

FelizJueves needs only the standard library to import, so this needs no
virtualenv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deps/FelizJueves/src"))

from df_kernels import AUX_AXES, BRA_AXES  # noqa: E402
from felizjueves.emit import gpu  # noqa: E402
from felizjueves.emit.gpu import Specialization  # noqa: E402
from felizjueves.eri.density_fit.kernel_eri3 import build_eri3_kernel  # noqa: E402
from felizjueves.ir.passes import split_axes  # noqa: E402
from felizjueves.performance.device import by_name  # noqa: E402

# With no shuffle the arch fixes nothing in the text; the gpu backend still
# takes one.
ARCH = "sm_86"
# The root of the workspace's emitted units.
KERNELS = ROOT / "integrals/kernels"
# The orbital limit, g: FB_THREE_CENTER_MAX_MOMENTUM (module docstring).
MAX_L = 4
# The aux limit, l = 8: FB_THREE_CENTER_AUX_MAX_MOMENTUM, above the orbital
# one on purpose (tools/emit/df_kernels.py says why).
AUX_MAX_L = 8

# Each family's name, its directory relative to the output root, and whether
# the kernel transforms the bra to real solid harmonics too.
FAMILIES = (
    ("ssperi3", Path("eri/density_fitting/three_center/spherical/kernels"), True),
)


def eri3_classes() -> list[tuple[int, int, int]]:
    ls = range(MAX_L + 1)
    return [
        (la, lb, lp)
        for la in ls
        for lb in ls
        if la <= lb
        for lp in range(AUX_MAX_L + 1)
    ]


def build(cls: tuple[int, int, int], spherical_bra: bool):
    return split_axes(
        build_eri3_kernel(
            cls, packed=True, spherical_aux=True, spherical_bra=spherical_bra
        ),
        {**BRA_AXES, **AUX_AXES},
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line's arguments (`argv`: in its place, for a test)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    roots = parser.add_mutually_exclusive_group()
    roots.add_argument(
        "--out-root",
        type=Path,
        help="the directory written in place of integrals/kernels/ (default: it)",
    )
    roots.add_argument(
        "--workspace-root",
        type=Path,
        metavar="DIR",
        help="write the workspace's units, the bare run's, under this directory "
        "in place of the checkout, each at its path relative to the checkout "
        "(DIR/integrals/kernels/...)",
    )
    roots.add_argument(
        "--inspect",
        action="store_const",
        const=ROOT / ".kernels",
        dest="workspace_root",
        help="--workspace-root <checkout>/.kernels, which git ignores: the "
        "units to read by hand",
    )
    return parser.parse_args(argv)


def workspace_kernels(workspace_root: Path | None) -> Path:
    """The directory the workspace's units go under: the checkout's
    integrals/kernels/, or the same path under `--workspace-root`."""
    if workspace_root is None:
        return KERNELS
    return workspace_root.resolve() / KERNELS.relative_to(ROOT)


def main() -> int:
    args = parse_args()
    if args.out_root is None:
        root = workspace_kernels(args.workspace_root)
    else:
        root = args.out_root.resolve()
    arch = by_name(ARCH)
    classes = eri3_classes()
    for name, rel, spherical_bra in FAMILIES:
        out = root / rel
        out.mkdir(parents=True, exist_ok=True)
        for cls in classes:
            kernel = build(cls, spherical_bra)
            spec = Specialization(name, cls)
            write(out / f"{kernel.name}.cu", gpu.emit(kernel, arch, spec))
        # Any class's kernel spells the primary: one family, one parameter
        # block.
        write(out / spec.header, gpu.emit_template(kernel, arch, spec, classes))
    return 0


def write(path: Path, text: str) -> None:
    path.write_text(text)
    print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


if __name__ == "__main__":
    sys.exit(main())
