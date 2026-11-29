#!/usr/bin/env python3
"""Regenerate kernels/ssgeri3/: FelizJueves's three-center DF gradient
kernels with Gamma read in real solid harmonics on all three indices,
`build_geri3_kernel(cls, spherical=True)` (`ssgeri3_`).

    python3 experimental/rust/rhf_gradient/kernels/emit.py

Run it after bumping deps/FelizJueves. The units are committed, so a build
never runs Python. The ladder is tools/emit/df_gradient_kernels.py's geri3
one, the same classes (`emit.__main__.grad_df_classes` through f and i)
in the same forms: each class is low-stack or compact exactly when
tools/emit/lowstack.py forces it for `geri3`. The Cartesian kernels'
measured stack rule holds for these as well: the spherical form adds the
cell's spherical weights to the unrolled kernels (L <= 4, a few dozen
doubles) and one (2la+1)(2lb+1) block to the low-stack ones.

Written as specializations of one template, `ssgeri3<la, lb, lP>`, with
`ssgeri3.h` declaring the primary, each class and the dispatch table
`launch.cu` indexes. FelizJueves needs only the standard library to import.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "deps/FelizJueves/src"))
sys.path.insert(0, str(ROOT / "tools/emit"))

from felizjueves.emit import gpu  # noqa: E402
from felizjueves.emit.__main__ import grad_df_classes  # noqa: E402
from felizjueves.emit.gpu import Specialization  # noqa: E402
from felizjueves.gradient.kernel_geri3 import build_geri3_kernel  # noqa: E402
from felizjueves.ir.passes import split_axes  # noqa: E402
from felizjueves.performance.device import by_name  # noqa: E402
from lowstack import forced  # noqa: E402

MAX_L = 3  # orbital shells through f
AUX_MAX_L = 6  # aux shells through i
ARCH = "sm_86"  # no shuffle or shared array: the arch fixes nothing in the text
OUT = HERE / "ssgeri3"
AXES = {
    "P": ("p_x", "p_y", "p_z"),
    "XPA": ("pa_x", "pa_y", "pa_z"),
    "XPB": ("pb_x", "pb_y", "pb_z"),
    "A": ("a_x", "a_y", "a_z"),
}


def main() -> int:
    arch = by_name(ARCH)
    _, classes = grad_df_classes(MAX_L, AUX_MAX_L)
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("ssgeri3*"):  # .clang-format stays
        old.unlink()
    for cls in classes:
        kernel = split_axes(
            build_geri3_kernel(cls, spherical=True, **forced("geri3", cls)), AXES
        )
        spec = Specialization("ssgeri3", cls)
        write(OUT / f"{kernel.name}.cu", gpu.emit(kernel, arch, spec))
    write(OUT / spec.header, gpu.emit_template(kernel, arch, spec, classes))
    return 0


def write(path: Path, text: str) -> None:
    path.write_text(text)
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    sys.exit(main())
