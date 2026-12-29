#!/usr/bin/env python3
"""Regenerate the density-fitting cubic force constants' kernels under
integrals/kernels/eri/density_fitting/cubic/kernels/.

The kernels are FelizJueves's (deps/FelizJueves), emitted here and committed,
so a build never runs Python. Run this after bumping that submodule:

    tools/emit/df_cubic_kernels.py

It writes the fully spherical `ssd3eri3<la, lb, lP>`, FelizJueves's
`build_dneri3_kernel((3, la, lb, lP), spherical=True, two_centre=True)`:
per cell (an AO shell pair crossed with an aux shell)
`SUM_mnP Gam_mnP d3(mn|P)/dR dR dR`, Gamma read in real solid harmonics on
all three indices, its 165 components (the sorted slot multisets over the
three centres) scattered, every ordering of each, into the `(3 n_atom)^3`
accumulator, so the tensor it leaves is the full symmetric one. It is
tools/emit/df_hessian_kernels.py's `ssd2eri3` one order up, launched with
the same `block_dim`, one cell a warp, and its parameter block is
`ssd2eri3`'s with the Hessian's `H` replaced by `T`.

Its classes are every `la <= lb <= MAX_L` (g) against every
`lP <= AUX_MAX_L` (l = 8), 135, FelizJueves's `dn_eri3_classes`, called
here so the two cannot disagree; the limits are FelizJueves's
`DN_ERI3_L_MAX` and `DN_ERI3_AUX_L_MAX`, asserted here, and
cubic/cubic_launch.cu checks the emitted table against
`FB_THREE_CENTER_CUBIC_MAX_MOMENTUM` and
`FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM` (cubic/cubic.h) at compile time.

Every class is emitted in FelizJueves's two-centre form (FelizJueves#789;
tools/emit/lowstack.py's TWO_CENTRE): only the 56 components without an
aux slot are reduced across the warp, and the scatter forms each of the
165 as the sum of its terms by `d/dC = -(d/dA + d/dB)`, so the aux centre
is inferred from the bra's and the sum over the atoms on an index is zero
by construction (#2795's probe measured the form at 0.52x the
165-component one at `<3,3,4>`; docs/cubic.md, "The kernels"). Which
classes take the spanning windows is FelizJueves's default, `dneri3_span`:
`<3,4,8>` and every `<4,4,*>`, whose per-item stack passes the 41,120 B
bar, so lowstack.py forces no stack lever.

Every [n, 3] record vector is split into three flat arrays
(`ir.passes.split_axes`), named as tools/emit/df_gradient_kernels.py names
them. The device Boys routine the units include is shared/eval_boys.h,
written by the one-electron and Coulomb tools; this one writes nothing
there.

FelizJueves needs only the standard library to import, so this needs no
virtualenv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deps/FelizJueves/src"))
sys.path.insert(0, str(ROOT / "tools/emit"))

from df_gradient_kernels import (  # noqa: E402
    ARCH,
    AUX_AXES,
    BRA_AXES,
    DF,
    workspace_kernels,
    write,
)
from df_hessian_kernels import WARP_CELL  # noqa: E402
from felizjueves.emit import gpu  # noqa: E402
from felizjueves.emit.__main__ import (  # noqa: E402
    DN_ERI3_AUX_L_MAX,
    DN_ERI3_L_MAX,
    dn_eri3_classes,
)
from felizjueves.emit.gpu import Specialization  # noqa: E402
from felizjueves.hessian.kernel_dneri3 import build_dneri3_kernel  # noqa: E402
from felizjueves.ir.passes import split_axes  # noqa: E402
from felizjueves.performance.device import by_name  # noqa: E402
from lowstack import forced  # noqa: E402

# The orbital limit, g: FB_THREE_CENTER_CUBIC_MAX_MOMENTUM.
MAX_L = 4
# The aux limit, l = 8: FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM.
AUX_MAX_L = 8
# The derivative order.
ORDER = 3

OUT = DF / "cubic/kernels"


def ssd3eri3(cls: tuple[int, int, int]):
    return split_axes(
        build_dneri3_kernel((ORDER, *cls), spherical=True, **forced("dneri3", cls)),
        {**BRA_AXES, **AUX_AXES},
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line's arguments (`argv`: in its place, for a test)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    roots = parser.add_mutually_exclusive_group()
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


def main() -> int:
    args = parse_args()
    if (MAX_L, AUX_MAX_L) != (DN_ERI3_L_MAX, DN_ERI3_AUX_L_MAX):
        sys.exit(
            f"FelizJueves's d3 ladder reaches ({DN_ERI3_L_MAX}, "
            f"{DN_ERI3_AUX_L_MAX}), this tool writes ({MAX_L}, {AUX_MAX_L}): "
            "raise both, and cubic/cubic.h's limits with them"
        )
    arch = by_name(ARCH)
    out = workspace_kernels(args.workspace_root) / OUT
    out.mkdir(parents=True, exist_ok=True)
    classes = dn_eri3_classes(MAX_L, AUX_MAX_L, ORDER)
    for cls in classes:
        kernel = ssd3eri3(cls)
        spec = Specialization("ssd3eri3", cls)
        write(out / f"{kernel.name}.cu", gpu.emit(kernel, arch, spec, **WARP_CELL))
    # Any class's kernel spells the primary: one family, one parameter block.
    write(
        out / spec.header, gpu.emit_template(kernel, arch, spec, classes, **WARP_CELL)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
