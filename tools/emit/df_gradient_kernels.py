#!/usr/bin/env python3
"""Regenerate the density-fitting gradient kernels under
integrals/kernels/eri/density_fitting/gradient/kernels/, and, under
`--out-root`, the C++ tree's.

The kernels are FelizJueves's (deps/FelizJueves), emitted here and committed,
so a build never runs Python. Run this after bumping that submodule:

    tools/emit/df_gradient_kernels.py

A bare run writes what the workspace carries from this tool and nothing else,
byte for byte the committed copy (tests/pytest/test_emit_defaults.py): the
fully spherical `ssgeri3<la, lb, lP>`, FelizJueves's
`build_geri3_kernel(cls, spherical=True)`, `geri3` below with Gamma read in
real solid harmonics on all three indices, so the gradient contracts the
spherical Gamma the fit leaves and no Cartesian one is formed. It is the
workspace's own, as tools/emit/packed_three_center_kernels.py's `ssperi3`
is: the C++ tree has no such kernels. Its classes and forms are `geri3`'s
below, every one, in the forms tools/emit/lowstack.py forces for `geri3`;
the spherical form adds the cell's spherical weights to the unrolled
kernels and one (2la+1)(2lb+1) block to the low-stack ones. Its limits are
the derivatives' own, g and l = 8 (`FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM`
and `FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM`, gradient/gradient.h), the
packed three-center energy's, which gradient_launch.cu checks its table
against at compile time, as three_center_launch.cu does `ssperi3`'s: 135
classes, the top one (gg|8). FelizJueves's own ladder
(`emit.__main__.grad_df_classes`) stops at its validated f and i, so the
classes are spelled here (CLASSES), in its order. Beside it, over the same
classes,
the uncontracted `ssxeri3<la, lb, lP>`, FelizJueves's
`build_xeri3_kernel(cls, spherical=True)`, `xeri3` below writing
`X[k, m, n, P] = (nabla_k m n|P)` in real solid harmonics on all three
indices, which the Hessian reads (docs/hessian.md), in the forms
tools/emit/lowstack.py forces for `xeri3`; gradient_launch.cu checks its
table against `ssgeri3`'s. Beside them, over the same classes, the
several-density `ssgeri3_d6<la, lb, lP>`, FelizJueves's
`build_geri3_kernel(cls, spherical=True, max_dens=MAX_DENS)` (its SEVERAL
DENSITIES): one launch adds up to MAX_DENS densities' gradients, each
`G[d]` from its own `M[d]`, the derivative sums formed once (#2780; the
MP2 Hessian's amplitudes contract a batch's coordinates in one pass,
docs/mp2_hessian.md). It is the per-thread low-stack form at every class,
compact where lowstack.py makes `geri3` compact; MAX_DENS is two atoms'
coordinates, the amplitudes' batch at gly3, and the launcher takes any
count up to it (FB_THREE_CENTER_GRADIENT_MAX_DENSITIES, gradient/gradient.h,
which gradient_launch.cu reads with the table named by it, so another
MAX_DENS fails to build). lowstack.py places every g and l = 7, 8 class
over its stack target in the lowest-stack form (#2384, #2385); the top
ones, `<4,4,7>` and `<4,4,8>`, stay over 20,560 B a thread in every form
(FelizJueves#779), under the RTX 3080's device margin since its floor
became 4 GiB (docs/hessian.md, "The kernels"; #2473). No `gmetric` is
written by default: the metric's derivative is not the workspace's yet.

`--out-root DIR` writes the C++ tree's four families below under DIR instead,
laid out as cpp-final:src/integrals/, whose families the crates port from;
the workspace carries none of them.

Under `--out-root` it writes the ladder FelizJueves's `--grad-df-l 3
--grad-df-aux-l 6` does (`emit.__main__.grad_df_classes`, called here, so
the two cannot disagree), as specializations of templates rather than as
free kernels:

- `gmetric<lP, lQ>`, FelizJueves's `Target.METRIC` at derivative order 1
  (`gradient/kernel_gmetric.py`): SUM_PQ W_PQ d(P|Q)/dR, one thread per aux
  shell pair, staged as the metric's energy kernel is. Every `lP <= lQ` with
  both at most CPP_AUX_MAX_L (i), 28 classes, the top one (i|i).
- `geri3<la, lb, lP>`, `Target.ERI3` at order 1
  (`gradient/kernel_geri3.py`): SUM_mnP Gam_mnP d(mn|P)/dR, one thread per
  (AO shell pair, aux shell), staged as the three-center energy kernel is.
  Every `la <= lb` with both at most CPP_MAX_L (f), against every `lP` at
  most CPP_AUX_MAX_L (i), 70 classes, the top one (ff|i).

Each builder picks its own form per class: from FelizJueves's measured `L`
floors (`kernel_gmetric.LOWSTACK_MIN_L`, `kernel_geri3.LOWSTACK_MIN_L`) the
low-stack one, which holds no density and keeps (ff|i) under its stack budget
(FelizJueves's docs/implementation/gradient.md, "The low-stack form").
tools/emit/lowstack.py's classes, over the stack target in their default form,
are emitted low-stack instead (#1263): `gmetric<3,6>`, `<4,5>`, `geri3<1,2,1>`,
`<2,2,0>`. Its COMPACT classes, the low-stack `geri3` and `xeri3` over the target
at f and g, keep only the reachable bra tables (#1265): bitwise the same values.

Every [n, 3] record vector is split into three flat arrays
(`ir.passes.split_axes`), named as tools/emit/df_kernels.py names the energy
kernels': the bra's `p_*`, `pa_*`, `pb_*`, the aux record's centre `a_*`.

Under `--out-root` the limits are the C++ tree's energy kernels', f and i
(CPP_MAX_L, CPP_AUX_MAX_L): CPP_MAX_L must equal
`kThreeCenterMaxMomentum` (three_center/three_center_bridge.h), CPP_AUX_MAX_L
`kThreeCenterAuxMaxMomentum` there and `kMetricMaxMomentum`
(metric/metric_bridge.h). This tool reads the three from those headers and
refuses to write a ladder that disagrees with them;
gradient/gradient_launch.cu checks the emitted tables against them at
compile time.

The kernels are FelizJueves's `gpu` spelling, compiled as emitted by both
backends. No family has a shuffle or a shared array (each ends in plain
`atomicAdd`s into G), so they are emitted with the default options. One header
per family, `ssgeri3.h`, `gmetric.h` and so on, declares the primary, each
class's specialization and the table a launcher indexes, as df_kernels.py's do. The
device Boys routine the units include is shared/eval_boys.h,
written by the one-electron and Coulomb tools; this one writes nothing there.

`--jobs N` emits the classes in N worker processes (default: the CPUs this
process may run on) and writes the same bytes as `--jobs 1`
(tools/emit/jobs.py; tests/pytest/test_emit_jobs.py).

FelizJueves needs only the standard library to import, so this needs no
virtualenv.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deps/FelizJueves/src"))

from felizjueves.emit.__main__ import grad_df_classes  # noqa: E402
from felizjueves.gradient.kernel_geri3 import build_geri3_kernel  # noqa: E402
from felizjueves.gradient.kernel_gmetric import (  # noqa: E402
    build_gmetric_kernel,
)
from felizjueves.gradient.kernel_ipmetric import (  # noqa: E402
    build_ipmetric_kernel,
)
from felizjueves.gradient.kernel_xeri3 import build_xeri3_kernel  # noqa: E402
from felizjueves.ir.passes import split_axes  # noqa: E402
from jobs import add_jobs_argument, family_units  # noqa: E402
from lowstack import forced  # noqa: E402

# The orbital limit, g: FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM, the
# energy's FB_THREE_CENTER_MAX_MOMENTUM (module docstring).
MAX_L = 4
# The aux limit, l = 8: FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM, the
# energy's FB_THREE_CENTER_AUX_MAX_MOMENTUM, above the orbital one on purpose
# (tools/emit/df_kernels.py). The acCD sets' cap (`fb_stamps::accd::MAX_L`)
# reads the energy's, which this now equals.
AUX_MAX_L = 8
# The three-center classes a bare run writes, `(la, lb, lP)` with
# `la <= lb <= MAX_L` and `lP <= AUX_MAX_L`, in `grad_df_classes`' order.
CLASSES = [
    (la, lb, lP)
    for la in range(MAX_L + 1)
    for lb in range(MAX_L + 1)
    for lP in range(AUX_MAX_L + 1)
    if la <= lb
]
# The densities one `ssgeri3_d<MAX_DENS>` launch takes at most, two atoms'
# coordinates (FB_THREE_CENTER_GRADIENT_MAX_DENSITIES; module docstring).
MAX_DENS = 6
# The C++ tree's limits, f and i: kThreeCenterMaxMomentum, and
# kThreeCenterAuxMaxMomentum and kMetricMaxMomentum, which `--out-root`
# writes its ladder through.
CPP_MAX_L = 3
CPP_AUX_MAX_L = 6
# With no shuffle the arch fixes nothing in the text; the gpu backend still
# takes one.
ARCH = "sm_86"

# Relative to the output root, as is everything below.
DF = Path("eri/density_fitting")
OUT = DF / "gradient/kernels"
METRIC_BRIDGE = DF / "metric/metric_bridge.h"
THREE_CENTER_BRIDGE = DF / "three_center/three_center_bridge.h"
# What a bare run writes into: the workspace's copy of the C++ tree's
# cpp-final:src/integrals/.
KERNELS = ROOT / "integrals/kernels"

# The record vectors (module docstring).
AUX_AXES = {"A": ("a_x", "a_y", "a_z")}
BRA_AXES = {
    "P": ("p_x", "p_y", "p_z"),
    "XPA": ("pa_x", "pa_y", "pa_z"),
    "XPB": ("pb_x", "pb_y", "pb_z"),
}


def gmetric(cls: tuple[int, int]):
    return split_axes(build_gmetric_kernel(cls, **forced("gmetric", cls)), AUX_AXES)


def geri3(cls: tuple[int, int, int]):
    return split_axes(
        build_geri3_kernel(cls, **forced("geri3", cls)), {**BRA_AXES, **AUX_AXES}
    )


def ssgeri3(cls: tuple[int, int, int]):
    return split_axes(
        build_geri3_kernel(cls, spherical=True, **forced("geri3", cls)),
        {**BRA_AXES, **AUX_AXES},
    )


def ssgeri3_dens(cls: tuple[int, int, int]):
    return split_axes(
        build_geri3_kernel(
            cls, spherical=True, max_dens=MAX_DENS, **forced("geri3", cls)
        ),
        {**BRA_AXES, **AUX_AXES},
    )


def ssxeri3(cls: tuple[int, int, int]):
    return split_axes(
        build_xeri3_kernel(cls, spherical=True, **forced("xeri3", cls)),
        {**BRA_AXES, **AUX_AXES},
    )


def ipmetric(cls: tuple[int, int]):
    return split_axes(build_ipmetric_kernel(cls), AUX_AXES)


def xeri3(cls: tuple[int, int, int]):
    return split_axes(
        build_xeri3_kernel(cls, **forced("xeri3", cls)), {**BRA_AXES, **AUX_AXES}
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line's arguments (`argv`: in its place, for a test)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    roots = parser.add_mutually_exclusive_group()
    roots.add_argument(
        "--out-root",
        type=Path,
        help="write the C++ tree's families under this directory, laid out as "
        "cpp-final:src/integrals/ (default: only ssgeri3 and ssxeri3, under "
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
    add_jobs_argument(parser)
    return parser.parse_args(argv)


def workspace_kernels(workspace_root: Path | None) -> Path:
    """The directory the workspace's units go under: the checkout's
    integrals/kernels/, or the same path under `--workspace-root`."""
    if workspace_root is None:
        return KERNELS
    return workspace_root.resolve() / KERNELS.relative_to(ROOT)


def main() -> int:
    args = parse_args()
    out_root = args.out_root
    jobs = args.jobs
    if out_root is None:
        out = workspace_kernels(args.workspace_root) / OUT
        emit_family(out, "ssgeri3", CLASSES, ssgeri3, jobs)
        emit_family(out, f"ssgeri3_d{MAX_DENS}", CLASSES, ssgeri3_dens, jobs)
        emit_family(out, "ssxeri3", CLASSES, ssxeri3, jobs)
        return 0
    root = out_root.resolve()
    check_limits(root)
    metric_classes, eri3_classes = grad_df_classes(CPP_MAX_L, CPP_AUX_MAX_L)
    for family, classes, build in (
        ("gmetric", metric_classes, gmetric),
        ("geri3", eri3_classes, geri3),
        ("ipmetric", metric_classes, ipmetric),
        ("xeri3", eri3_classes, xeri3),
    ):
        emit_family(root / OUT, family, classes, build, jobs)
    return 0


def emit_family(out: Path, family: str, classes, build, jobs: int, **options) -> None:
    """Write a family's classes and header under `out`, emitted with
    `options` in `jobs` processes (tools/emit/jobs.py)."""
    out.mkdir(parents=True, exist_ok=True)
    for unit, text in family_units(family, classes, build, ARCH, jobs, **options):
        write(out / unit, text)


def check_limits(root: Path) -> None:
    """Refuse a ladder the bridge headers under `root` disagree with."""
    wanted = {
        (METRIC_BRIDGE, "kMetricMaxMomentum"): CPP_AUX_MAX_L,
        (THREE_CENTER_BRIDGE, "kThreeCenterMaxMomentum"): CPP_MAX_L,
        (THREE_CENTER_BRIDGE, "kThreeCenterAuxMaxMomentum"): CPP_AUX_MAX_L,
    }
    for (rel, name), value in wanted.items():
        path = root / rel
        if not path.is_file():
            sys.exit(f"{path}: no bridge header to read {name} from")
        match = re.search(
            rf"inline constexpr int32_t {name} = (\d+);", path.read_text()
        )
        if match is None:
            sys.exit(f"{path}: no {name}")
        if int(match.group(1)) != value:
            sys.exit(
                f"{path}: {name} = {match.group(1)}, but this "
                f"tool writes its ladder through {value}"
            )


def write(path: Path, text: str) -> None:
    path.write_text(text)
    print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


if __name__ == "__main__":
    sys.exit(main())
