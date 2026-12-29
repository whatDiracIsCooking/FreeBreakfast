#!/usr/bin/env python3
"""Regenerate the device Boys routine integrals/kernels/shared/ carries,
and, under `--out-root`, the one-electron kernels and the mmd pair bound.

The kernels are FelizJueves's (deps/FelizJueves), emitted here and committed,
so a build never runs Python. Run this after bumping that submodule:

    tools/emit/one_electron_kernels.py

A bare run writes what the workspace carries from this tool and nothing else: the
Boys routine, under integrals/kernels/shared/, byte for byte the
committed copy (tests/pytest/test_emit_defaults.py). `--out-root DIR` writes
the whole tree under DIR instead, each file at its path relative to the C++
tree's cpp-final:src/integrals/: the families below that the workspace does
not carry yet are emitted there, for the C++ tree or for a port to start
from.

They are FelizJueves's `gpu` spelling, written as a `.cu` that both backends
compile as emitted: nvcc under CUDA and clang `-x hip` under HIP. Each file
includes FelizJueves's own `felizjueves/runtime.h` (deps/FelizJueves/include,
the `felizjueves::headers` target), which pulls in whichever vendor runtime
the compiling front end needs. Nothing is added to the text here.

Each class is written as one explicit specialization of the family's kernel
template, `overlap<la, lb>` (FelizJueves's `gpu.Specialization`), never as a
C name per class. Every unit's banner names its specialization. Beside the
units, each family's `kernels/` gets one header, `<family>.h`
(`gpu.emit_template`), which every unit includes by that name: the template's
primary (`template <uint8_t La, uint8_t Lb>`, defined nowhere), each class's
specialization declared, and `<family>_kernels`, the `[la][lb]` table the
launcher indexes, null where `la > lb`. Each unit is a source of the family's
device library, compiled on its own; the launcher includes only the header.

Only the classes `la <= lb` are written. The host pair builder
(free_breakfast.integrals.mmd) swaps every shell pair into that order, so a
`(1, 0)` kernel would be `(0, 1)`'s mirror and nothing would launch it.

The mixed overlap `overlap_mixed<la, lb>` (FelizJueves's Target.SX) is the
one family written for every ORDERED class: its rows and columns are two
different bases, so nothing relates (la, lb) to (lb, la), its table is full,
and its records (free_breakfast.integrals.mmd's mixed_primitive_pair_classes)
are never swapped.

The dipole `dipole<la, lb>` (FelizJueves's Target.DIPOLE, `kernel_mu`) is
the one family emitted below f: FelizJueves validates it through (dd) only,
and its own CLI refuses `--mu-l 3`, so it is written for la <= lb <= MU_MAX_L
and its table is 3 x 3. One kernel per class writes all three components
x, y, z into one [3, n_ao, n_ao] array, the origin C and the charge q runtime
arguments.

One more family is not a one-electron integral but rides along because it
is per pair class, keyed and laid out the same way: `pair_bound<la, lb>`
(FelizJueves's Target.PAIR_BOUND), each record's pair-factor-free Schwarz
bound I = ao.pairs.pair_bound(zeta, la + lb). It is a field of every
free_breakfast.integrals.mmd record, computed once per basis after the zeta
sort, so it is written to mmd/kernels/pair_bound/; the J and K
screens read it as Ip (a bra) and Iq (a ket).

The device Boys routine the units with a fundamental include, `eval_boys.h`,
and the per-order `eval_boys_{M}.h` it includes for M in 0..20 (all of
`gpu.emit_boys()`), are written once, to shared/, by this tool
and tools/emit/coulomb_kernels.py alike: they are one text, so either leaves
them as the other would.

FelizJueves imports nothing outside the standard library, so this needs no
virtualenv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deps/FelizJueves/src"))

from felizjueves.emit import gpu  # noqa: E402
from felizjueves.emit.gpu import Specialization  # noqa: E402
from felizjueves.eri.kernel_pair_bound import build_pair_bound_kernel  # noqa: E402
from felizjueves.one_electron.kernel_mu import build_mu_kernel  # noqa: E402
from felizjueves.one_electron.kernel_s import build_s_kernel  # noqa: E402
from felizjueves.one_electron.kernel_sx import build_sx_kernel  # noqa: E402
from felizjueves.one_electron.kernel_t import build_t_kernel  # noqa: E402
from felizjueves.one_electron.kernel_v import build_v_kernel  # noqa: E402
from felizjueves.performance.device import by_name  # noqa: E402

# The kernels' L limit: f, for every family here, mmd's pair_bound included.
# Each launcher reads its limit from its own table, so this may sit above the
# tree-wide kMaxAngularMomentum (cpp-final:src/basis/angular_momentum.h). Two
# host limits must equal it: kOneElectronMaxL
# (cpp-final:src/integrals/one_electron/launch/launch.cppm, the one-electron
# checks) and device::kPairBoundMaxMomentum
# (cpp-final:src/integrals/mmd/mmd_bridge.h, static_asserted against the table).
MAX_L = 3
# The dipole's L limit: d, FelizJueves's own (its emit CLI's MU_L_MAX), the
# highest class it validates kernel_mu against libcint. f is an FelizJueves
# follow-up. kDipoleMaxL (cpp-final:src/integrals/one_electron/dipole/dipole.cppm) must
# equal it.
MU_MAX_L = 2
# The gpu backend reads only the arch's wavefront, and these kernels have no
# shuffle, so their text names neither: any wave32 arch writes the same files.
ARCH = "sm_86"

# What a bare run writes into: the workspace's copy of the C++ tree's
# cpp-final:src/integrals/.
KERNELS = ROOT / "integrals/kernels"

# One directory per family: the overlap S, the kinetic energy T and the
# electron-nuclear potential V (potential_en). T + V is the core Hamiltonian.
# The kernels go in the family's kernels/ subdirectory, whose .clang-format
# turns formatting off without reaching the hand-written code beside it. The
# family's name is its kernel template's name, and its class list's prefix.
FAMILIES = {
    "overlap": build_s_kernel,
    "kinetic": build_t_kernel,
    "potential_en": build_v_kernel,
}

# The families emitted below MAX_L, each with its own limit (module docstring).
LIMITED_FAMILIES = {"dipole": (build_mu_kernel, MU_MAX_L)}

# The ordered families: every (la, lb), la > lb included (module docstring).
ORDERED_FAMILIES = {"overlap_mixed": build_sx_kernel}

# The mmd section: the record bound, one directory of its own under mmd's
# kernels/ (whose .clang-format is the same DisableFormat). One record vector,
# the exponent, so no [n, 3] array to split.
MMD_FAMILIES = {"pair_bound": build_pair_bound_kernel}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line's arguments (`argv`: in its place, for a test)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    roots = parser.add_mutually_exclusive_group()
    roots.add_argument(
        "--out-root",
        type=Path,
        help="write the whole tree under this directory, laid out as the C++ "
        "tree's cpp-final:src/integrals/ (default: only the Boys routine, under "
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


def workspace_kernels(workspace_root: Path | None) -> Path:
    """The directory the workspace's units go under: the checkout's
    integrals/kernels/, or the same path under `--workspace-root`."""
    if workspace_root is None:
        return KERNELS
    return workspace_root.resolve() / KERNELS.relative_to(ROOT)


def main() -> int:
    args = parse_args()
    out_root = args.out_root
    if out_root is None:
        write_boys(workspace_kernels(args.workspace_root))
        return 0
    root = out_root.resolve()
    arch = by_name(ARCH)
    for family, build in FAMILIES.items():
        out = root / "one_electron" / family / "kernels"
        emit_family(arch, family, build, out)
    for family, (build, max_l) in LIMITED_FAMILIES.items():
        out = root / "one_electron" / family / "kernels"
        emit_family(arch, family, build, out, max_l=max_l)
    for family, build in ORDERED_FAMILIES.items():
        out = root / "one_electron" / family / "kernels"
        emit_family(arch, family, build, out, ordered=True)
    for family, build in MMD_FAMILIES.items():
        emit_family(arch, family, build, root / "mmd/kernels" / family)
    write_boys(root)
    return 0


def write_boys(root: Path) -> None:
    for name, text in gpu.emit_boys().items():
        write(root / "shared" / name, text)


def emit_family(
    arch, family: str, build, out: Path, *, ordered: bool = False, max_l: int = MAX_L
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ls = range(max_l + 1)
    if ordered:
        classes = [(la, lb) for la in ls for lb in ls]
    else:
        classes = [(la, lb) for la in ls for lb in range(la, max_l + 1)]
    for cls in classes:
        kernel = build(cls)
        spec = Specialization(family, cls)
        write(out / f"{kernel.name}.cu", gpu.emit(kernel, arch, spec))
    # Any class's kernel spells the primary: one family, one parameter block.
    write(out / spec.header, gpu.emit_template(kernel, arch, spec, classes))


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


if __name__ == "__main__":
    sys.exit(main())
