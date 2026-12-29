#!/usr/bin/env python3
"""Regenerate the workspace's conventional-ERI kernels under
integrals/kernels/eri/conventional/kernels/.

The kernels are FelizJueves's packed full ERI (deps/FelizJueves,
`eri/full_eri/kernel_eri.py`), emitted here for the build by
devtools/emit-kernels.py (docs/build.md). By hand, to read a unit:

    tools/emit/conventional_kernels.py --inspect

`--out-root DIR` writes the same tree under DIR instead of
integrals/kernels/, each file at its path relative to it. The C++ tree has
no such kernels: this tool writes the workspace's alone
(docs/build.md, "Build and test").

Two families over the same classes, both FelizJueves's `Target.ERI` built
`spherical=True` (FelizJueves#768, #770). `seri<la, lb, lc, ld>`, the A
pass, every `(mn|ls)` of a
class with all four indices real solid harmonics, written into a row
range `[row0, row0 + n_row)` of the packed lower triangle as the dense
`n_row x n_col` rectangle, element `(r, c)`, `c <= r`, at
`(r - row0) n_col + c` (docs/conventional_eri.md, "The layout"). Every
quartet of pair classes `la <= lb`, `lc <= ld`, both at most MAX_L (g), the
bra pair class not after the ket's in `(la, lb)` order: FelizJueves's
`emit.__main__.eri_classes`, 120 classes, the top one (gg|gg) at L = 16.
Each class takes FelizJueves's default form (`eri_lowstack`): one thread
per task through (pp|pp), one spherical bra row per thread from d. As
tools/emit/df_kernels.py does, each class is one explicit specialization
of the template `seri`, and `seri.h` declares the primary, every class and
`seri_kernels`, the [la][lb][lc][ld] table a launcher indexes, null where
a class is not emitted. `sxeri<la, lb, lc, ld>` is the same classes'
scatter pass (FelizJueves#772, `kernel_eri.build_scatter_kernel`): every
element of each task's whole block placed by the task's roles
(`task_role`, `[n_task, 5]`, task-major: the block positions of the
target's m, n, l and s, and whether its row block is its column block),
scaled by `scale` and added atomically into a zeroed batch (`kernel_eri`,
THE ACCUMULATION), the passes of `G` and `X`
(docs/conventional_eri.md, "The build"); `sxeri.h` is its template and
table, as `seri.h` is `seri`'s.

A launch needs each class's threads per task, which is the form's choice
and so FelizJueves's (`kernel_eri.task_threads`): `seri_threads.h` is
that table, `seri_task_threads[la][lb][lc][ld]`, written here from it, 0
where a class is not emitted, and `sxeri_threads.h` the scatter kernel's,
the low-stack form at every class (`task_threads(cls, True, True)`, as
FelizJueves's own driver launches it).

Every [n, 3] record vector is split into three flat arrays
(`ir.passes.split_axes`), the bra's as free_breakfast's records name their
fields, `p_*`, `pa_*`, `pb_*`, and the ket's the same with a `q` for the
`p`: `q_*` for Q, `qc_*` = Q - C and `qd_*` = Q - D, so a launcher hands
each side a class's record rows as they are. The units include the device
Boys routine by bare name, the `eval_boys.h` integrals/kernels/shared/
carries; this tool writes nothing there.

FelizJueves needs only the standard library to import, so this needs no
virtualenv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deps/FelizJueves/src"))

from felizjueves.emit import gpu  # noqa: E402
from felizjueves.emit.__main__ import eri_classes  # noqa: E402
from felizjueves.emit.gpu import Specialization  # noqa: E402
from felizjueves.eri.full_eri.kernel_eri import (  # noqa: E402
    build_eri_kernel,
    build_scatter_kernel,
    task_threads,
)
from felizjueves.ir.passes import split_axes  # noqa: E402
from felizjueves.performance.device import by_name  # noqa: E402

# The orbital limit, g: FelizJueves's ERI_L_MAX today, and
# FB_CONVENTIONAL_MAX_MOMENTUM in conventional.h, which
# conventional_launch.cu static_asserts against the emitted tables.
MAX_L = 4
# With no shuffle the arch fixes nothing in the text; the gpu backend still
# takes one.
ARCH = "sm_86"
# The root of the workspace's emitted units.
KERNELS = ROOT / "integrals/kernels"
# Each family: the template's name, its kernel builder, and its threads per
# task (module docstring).
FAMILIES = (
    ("seri", build_eri_kernel, lambda cls: task_threads(cls, spherical=True)),
    (
        "sxeri",
        build_scatter_kernel,
        lambda cls: task_threads(cls, lowstack=True, spherical=True),
    ),
)

# Relative to the output root.
OUT = Path("eri/conventional/kernels")

# The record vectors (module docstring).
AXES = {
    "P": ("p_x", "p_y", "p_z"),
    "XPA": ("pa_x", "pa_y", "pa_z"),
    "XPB": ("pb_x", "pb_y", "pb_z"),
    "Q": ("q_x", "q_y", "q_z"),
    "XQC": ("qc_x", "qc_y", "qc_z"),
    "XQD": ("qd_x", "qd_y", "qd_z"),
}


def threads_header(name: str, threads, classes: list[tuple[int, int, int, int]]) -> str:
    """`<name>_threads.h`: each emitted class's threads per task, 0 for a
    class not emitted (module docstring)."""
    n = MAX_L + 1
    table = {cls: threads(cls) for cls in classes}
    rows = []
    for la in range(n):
        for lb in range(n):
            for lc in range(n):
                cells = ", ".join(
                    str(table.get((la, lb, lc, ld), 0)) for ld in range(n)
                )
                rows.append(f"    {{{cells}}}, // [{la}][{lb}][{lc}][..]")
    return "\n".join(
        [
            f"// {name}_threads: generated by felizjueves's"
            " kernel_eri.task_threads -- do not edit.",
            "// Written by tools/emit/conventional_kernels.py: each class's"
            " threads per",
            f"// task, 0 where {name}.h's table holds no kernel.",
            "#pragma once",
            "#include <stdint.h>",
            "",
            f"static const int32_t {name}_task_threads[{n}][{n}][{n}][{n}] = {{",
            *_nest(rows, n),
            "};",
            "",
        ]
    )


def _nest(rows: list[str], n: int) -> list[str]:
    """The flat [la][lb][lc] rows grouped into [la][lb] braces."""
    out = []
    for la in range(n):
        out.append("  {")
        for lb in range(n):
            out.append("   {")
            out += rows[(la * n + lb) * n : (la * n + lb + 1) * n]
            out.append("   },")
        out.append("  },")
    return out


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
        out = workspace_kernels(args.workspace_root) / OUT
    else:
        out = args.out_root.resolve() / OUT
    out.mkdir(parents=True, exist_ok=True)
    arch = by_name(ARCH)
    classes = eri_classes(MAX_L)
    for name, build, threads in FAMILIES:
        for cls in classes:
            kernel = split_axes(build(cls, spherical=True), AXES)
            spec = Specialization(name, cls)
            write(out / f"{kernel.name}.cu", gpu.emit(kernel, arch, spec))
        # Any class's kernel spells the primary: one family, one parameter
        # block.
        write(out / spec.header, gpu.emit_template(kernel, arch, spec, classes))
        write(out / f"{name}_threads.h", threads_header(name, threads, classes))
    return 0


def write(path: Path, text: str) -> None:
    path.write_text(text)
    print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


if __name__ == "__main__":
    sys.exit(main())
