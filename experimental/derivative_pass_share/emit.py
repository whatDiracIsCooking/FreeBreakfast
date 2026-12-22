#!/usr/bin/env python3
"""Emit the derivative-pass-share prototype's kernels into kernels/gen/.

For each of CLASSES, four free kernels (no template, so the one launch unit,
kernels/launch.cu, includes them all and needs no relocatable device code),
each named `dps_<form>_<la><lb><lP>` so no symbol is the workspace's:

- `one`: today's kernel, the workspace's `ssgeri3<la, lb, lP>` as
  tools/emit/df_gradient_kernels.py builds it (`build_geri3_kernel(cls,
  spherical=True, **forced("geri3", cls))`), one adjoint a launch.
- `d3`: the several-density form at MAX_DENS = 3
  (`build_geri3_kernel(..., max_dens=3)`): three adjoints contracted in one
  evaluation of the derivative integrals. FelizJueves offers it in the
  per-thread low-stack spherical form alone.
- `d6`: the same form at the workspace's MAX_DENS = 6
  (`ssgeri3_d6<la, lb, lP>`), launched at three adjoints: what the tree
  already carries.
- `floor`: `one`'s text with every read of the adjoint `M[...]` replaced by
  `1.0`, so the kernel forms the derivative integrals and sums them,
  weighted only by the spherical transform, reading no adjoint. At an
  adjoint of ones it is `one`'s sum.

FelizJueves needs only the standard library to import. Run from anywhere:

    experimental/derivative_pass_share/emit.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "deps/FelizJueves/src"))
sys.path.insert(0, str(ROOT / "tools/emit"))

from felizjueves.emit import gpu  # noqa: E402
from felizjueves.gradient.kernel_geri3 import build_geri3_kernel  # noqa: E402
from felizjueves.ir.passes import split_axes  # noqa: E402
from felizjueves.performance.device import by_name  # noqa: E402
from lowstack import forced  # noqa: E402

# (pp|f), (pd|d), (pp|d), orbital pair then aux shell: the three that lead
# gly5's kernels in cc-pVDZ / cc-pVDZ-JKFIT (README.md, "The sweep").
CLASSES = [(1, 1, 3), (1, 2, 2), (1, 1, 2)]
# tools/emit/df_gradient_kernels.py's: no shuffle, so the arch fixes nothing.
ARCH = "sm_86"
AXES = {
    "P": ("p_x", "p_y", "p_z"),
    "XPA": ("pa_x", "pa_y", "pa_z"),
    "XPB": ("pb_x", "pb_y", "pb_z"),
    "A": ("a_x", "a_y", "a_z"),
}
# One read of the adjoint: `M[` up to its bracket, one level of nested
# brackets allowed (the low-stack form indexes by a table).
READ = re.compile(r"\bM\[(?:[^\[\]]|\[[^\[\]]*\])*\]")
OUT = HERE / "kernels/gen"


def kernel(cls, form: str):
    tag = "".join(map(str, cls))
    name = f"dps_{'one' if form == 'floor' else form}_{tag}"
    dens = {"one": 1, "floor": 1, "d3": 3, "d6": 6}[form]
    k = build_geri3_kernel(
        cls, name=name, spherical=True, max_dens=dens, **forced("geri3", cls)
    )
    text = gpu.emit(split_axes(k, AXES), by_name(ARCH))
    if form == "floor":
        text, n = READ.subn("1.0", text.replace(name, f"dps_floor_{tag}"))
        if n == 0 or "M[" in text:
            sys.exit(f"{name}: the floor found {n} reads of M, and M[ left")
    return f"dps_{form}_{tag}", text


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for cls in CLASSES:
        for form in ("one", "d3", "d6", "floor"):
            name, text = kernel(cls, form)
            path = OUT / f"{name}.cuh"
            path.write_text(text)
            print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
