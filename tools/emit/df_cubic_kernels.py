#!/usr/bin/env python3
"""Regenerate the density-fitting cubic force constants' kernels under
integrals/kernels/eri/density_fitting/cubic/kernels/.

The kernels are FelizJueves's (deps/FelizJueves), emitted here and committed,
so a build never runs Python. Run this after bumping that submodule:

    tools/emit/df_cubic_kernels.py

It writes the fully spherical `ssd3eri3<la, lb, lP>`, FelizJueves's
`build_dneri3_kernel((3, la, lb, lP), spherical=True)`: per cell (an AO
shell pair crossed with an aux shell) `SUM_mnP Gam_mnP d3(mn|P)/dR dR dR`,
Gamma read in real solid harmonics on all three indices, its 165 components
(the sorted slot multisets over the three centres) reduced across the warp
and scattered, every ordering of each, into the `(3 n_atom)^3` accumulator,
so the tensor it leaves is the full symmetric one. The bra centres are
differentiated by the Cartesian rule and the aux centre by the Hermite shift,
none inferred from the others, so the sum over the atoms on an index is a
check (docs/cubic.md, "The kernels"). It is tools/emit/df_hessian_kernels.py's
`ssd2eri3` one order up, launched with the same `block_dim`, one cell a warp,
and its parameter block is `ssd2eri3`'s with the Hessian's `H` replaced by
`T`.

Its classes are every `la <= lb <= MAX_L` (f) against every `lP <= AUX_MAX_L`
(i), 70, FelizJueves's `dn_eri3_classes`, called here so the two cannot
disagree; the limits are FelizJueves's `DN_ERI3_L_MAX` and
`DN_ERI3_AUX_L_MAX`, asserted here, and cubic/cubic_launch.cu checks the
emitted table against `FB_THREE_CENTER_CUBIC_MAX_MOMENTUM` and
`FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM` (cubic/cubic.h) at compile time.
FelizJueves offers one form at d3, the low-stack one; every class is under
the stack and compile bars in it (#2795; docs/cubic.md, "The kernels"), so
tools/emit/lowstack.py names none of them.

Every [n, 3] record vector is split into three flat arrays
(`ir.passes.split_axes`), named as tools/emit/df_gradient_kernels.py names
them. The device Boys routine the units include is shared/eval_boys.h,
written by the one-electron and Coulomb tools; this one writes nothing
there.

FelizJueves needs only the standard library to import, so this needs no
virtualenv.
"""

from __future__ import annotations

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
    KERNELS,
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

# The orbital limit, f: FB_THREE_CENTER_CUBIC_MAX_MOMENTUM.
MAX_L = 3
# The aux limit, i: FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM.
AUX_MAX_L = 6
# The derivative order.
ORDER = 3

OUT = DF / "cubic/kernels"


def ssd3eri3(cls: tuple[int, int, int]):
    return split_axes(
        build_dneri3_kernel((ORDER, *cls), spherical=True), {**BRA_AXES, **AUX_AXES}
    )


def main() -> int:
    if (MAX_L, AUX_MAX_L) != (DN_ERI3_L_MAX, DN_ERI3_AUX_L_MAX):
        sys.exit(
            f"FelizJueves's d3 ladder reaches ({DN_ERI3_L_MAX}, "
            f"{DN_ERI3_AUX_L_MAX}), this tool writes ({MAX_L}, {AUX_MAX_L}): "
            "raise both, and cubic/cubic.h's limits with them"
        )
    arch = by_name(ARCH)
    out = KERNELS / OUT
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
