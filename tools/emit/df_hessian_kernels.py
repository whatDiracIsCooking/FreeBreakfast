#!/usr/bin/env python3
"""Regenerate the density-fitting Hessian kernels under
integrals/kernels/eri/density_fitting/hessian/kernels/, and, under
`--out-root`, the C++ tree's.

The kernels are FelizJueves's (deps/FelizJueves), emitted here and committed,
so a build never runs Python. Run this after bumping that submodule:

    tools/emit/df_hessian_kernels.py

A bare run writes what the workspace carries from this tool and nothing else,
byte for byte the committed copy (tests/pytest/test_emit_defaults.py): the
fully spherical `ssd2eri3<la, lb, lP>`, FelizJueves's
`build_d2eri3_kernel(cls, spherical=True)`, `d2eri3` below with Gamma read
in real solid harmonics on all three indices, as
tools/emit/df_gradient_kernels.py's `ssgeri3` is `geri3`'s. Its classes are
`d2eri3`'s below, every one, in the low-stack form (the spherical input has
no other) with the levers tools/emit/lowstack.py forces for `d2eri3`
(compact tables, the warp-shared tower, the spanning windows), launched
with the same `block_dim`, one cell a warp; lowstack.py places every g and
l = 7, 8 class over its stack target (#2384, #2385; docs/hessian.md, "The
kernels"). Its classes and limits are df_gradient_kernels.py's CLASSES, g
and l = 8, the packed three-center integrals', which
hessian/hessian_launch.cu checks its table against at compile time, as
gradient/gradient_launch.cu does `ssgeri3`'s. Beside it, over the same
classes in the same forms, the several-density `ssd2eri3_d6<la, lb, lP>`,
FelizJueves's `build_d2eri3_kernel(cls, spherical=True,
max_dens=MAX_DENS)` (its SEVERAL DENSITIES): one launch adds up to
MAX_DENS densities' second derivatives, each `H[d]` from its own `M[d]`,
the element's contractions formed once (#2840; the cubic's first-order
explicit pass takes a run of coordinates' Gamma^z a launch,
docs/cubic.md, "The passes"). MAX_DENS is the gradient's, two atoms'
coordinates, and the launcher takes any count up to it
(FB_THREE_CENTER_HESSIAN_MAX_DENSITIES, hessian/hessian.h, which
hessian_launch.cu reads with the table named by it, so another MAX_DENS
fails to build).
No `d2metric` is written by default: the metric's second derivative is the
host's (docs/hessian.md, "The kernels").

`--out-root DIR` writes the C++ tree's two families below under DIR instead,
laid out as cpp-final:src/integrals/, whose families the crates port from;
the workspace carries neither of them.

Under `--out-root` it writes the ladders FelizJueves's `--hess-metric-l 6`
and `--hess-eri3-l 3 --hess-eri3-aux-l 6` do (`emit.__main__.hess_metric_classes` and
`hess_eri3_classes`, called here, so the two cannot disagree), as
specializations of two templates rather than as free kernels:

- `d2metric<lP, lQ>`, FelizJueves's `Target.METRIC` at derivative order 2
  (`hessian/kernel_d2metric.py`): SUM_PQ W_PQ d2(P|Q)/dR dR, one thread per
  aux shell pair, staged as the metric's energy kernel is. Every `lP <= lQ`
  with both at most CPP_AUX_MAX_L (i), 28 classes, the top one (i|i).
- `d2eri3<la, lb, lP>`, `Target.ERI3` at order 2
  (`hessian/kernel_d2eri3.py`): SUM_mnP Gam_mnP d2(mn|P)/dR dR, one warp
  per (AO shell pair, aux shell) cell (#632), staged as the three-center
  energy kernel is; emitted with `block_dim=(1, WAVEFRONT)`, so its header's
  `d2eri3_block_dim` is the block to launch it with, {1, FJ_WAVEFRONT}.
  Every `la <= lb` with both at most CPP_MAX_L (f), against every `lP` at
  most CPP_AUX_MAX_L (i), 70 classes, the top one (ff|i).

Each kernel's parameter block is its first-derivative twin's
(tools/emit/df_gradient_kernels.py), the n_atom x 3 G replaced by the
n_atom x 3 x n_atom x 3 H. The aux centre is differentiated by the Hermite
shift, not by the Cartesian rule: its single-center E does not depend on it,
so d/dC moves only [r]^(0), and the tower is read two indices up (L + 2, 14
at (ff|i)) instead of the aux E table raised to l = 8. No centre is inferred
from the others by translational invariance, so the sum rule is a check, not
an assumption (FelizJueves's docs/implementation/hessian.md).

Each builder picks its own form per class: from FelizJueves's measured `L`
floors (`kernel_d2metric.LOWSTACK_MIN_L`, `kernel_d2eri3.LOWSTACK_MIN_L`) the
low-stack one. tools/emit/lowstack.py's classes, those over the stack target
in that form, are emitted in a lower one instead (#1263): `d2metric<4,4>`
low-stack, and every `d2eri3` class there with COMPACT bra tables.

Every [n, 3] record vector is split into three flat arrays
(`ir.passes.split_axes`), named as df_gradient_kernels.py names them.
Under `--out-root` the limits are that tool's CPP_MAX_L and CPP_AUX_MAX_L,
f and i, the C++ tree's energy kernels', read from the bridge headers as it
reads them. A bare run's are its MAX_L and AUX_MAX_L, g and l = 8, which
hessian/hessian_launch.cu checks the emitted table against
(`FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM` and
`FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM`, gradient/gradient.h) at
compile time. The device Boys
routine the units include is shared/eval_boys.h, written by the
one-electron and Coulomb tools; this one writes nothing there.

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
    CLASSES,
    CPP_AUX_MAX_L,
    CPP_MAX_L,
    DF,
    MAX_DENS,
    check_limits,
    workspace_kernels,
    write,
)
from felizjueves.emit import gpu  # noqa: E402
from felizjueves.emit.__main__ import (  # noqa: E402
    hess_eri3_classes,
    hess_metric_classes,
)
from felizjueves.emit.gpu import WAVEFRONT, Specialization  # noqa: E402
from felizjueves.hessian.kernel_d2eri3 import build_d2eri3_kernel  # noqa: E402
from felizjueves.hessian.kernel_d2metric import (  # noqa: E402
    build_d2metric_kernel,
)
from felizjueves.ir.passes import split_axes  # noqa: E402
from felizjueves.performance.device import by_name  # noqa: E402
from lowstack import forced  # noqa: E402

OUT = DF / "hessian/kernels"


def d2metric(cls: tuple[int, int]):
    return split_axes(build_d2metric_kernel(cls, **forced("d2metric", cls)), AUX_AXES)


def d2eri3(cls: tuple[int, int, int]):
    return split_axes(
        build_d2eri3_kernel(cls, **forced("d2eri3", cls)), {**BRA_AXES, **AUX_AXES}
    )


def ssd2eri3(cls: tuple[int, int, int]):
    return split_axes(
        build_d2eri3_kernel(cls, spherical=True, **forced("d2eri3", cls)),
        {**BRA_AXES, **AUX_AXES},
    )


def ssd2eri3_dens(cls: tuple[int, int, int]):
    return split_axes(
        build_d2eri3_kernel(
            cls, spherical=True, max_dens=MAX_DENS, **forced("d2eri3", cls)
        ),
        {**BRA_AXES, **AUX_AXES},
    )


# One warp a cell: the block d2eri3 and ssd2eri3 are launched with.
WARP_CELL = {"block_dim": (1, WAVEFRONT), "any_wavefront": True}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line's arguments (`argv`: in its place, for a test)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    roots = parser.add_mutually_exclusive_group()
    roots.add_argument(
        "--out-root",
        type=Path,
        help="write the C++ tree's families under this directory, laid out as "
        "cpp-final:src/integrals/ (default: only ssd2eri3, under "
        "integrals/kernels/)",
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


def main() -> int:
    args = parse_args()
    out_root = args.out_root
    arch = by_name(ARCH)
    if out_root is None:
        out = workspace_kernels(args.workspace_root) / OUT
        families = (
            ("ssd2eri3", CLASSES, ssd2eri3, WARP_CELL),
            (f"ssd2eri3_d{MAX_DENS}", CLASSES, ssd2eri3_dens, WARP_CELL),
        )
    else:
        root = out_root.resolve()
        check_limits(root)
        out = root / OUT
        families = (
            ("d2metric", hess_metric_classes(CPP_AUX_MAX_L), d2metric, {}),
            ("d2eri3", hess_eri3_classes(CPP_MAX_L, CPP_AUX_MAX_L), d2eri3, WARP_CELL),
        )
    out.mkdir(parents=True, exist_ok=True)
    for family, classes, build, options in families:
        for cls in classes:
            kernel = build(cls)
            spec = Specialization(family, cls)
            write(out / f"{kernel.name}.cu", gpu.emit(kernel, arch, spec, **options))
        # Any class's kernel spells the primary: one family, one parameter block.
        write(
            out / spec.header, gpu.emit_template(kernel, arch, spec, classes, **options)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
