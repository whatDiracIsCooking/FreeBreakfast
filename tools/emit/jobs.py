"""`--jobs N` of the slow kernel generators: a family's classes emitted in
worker processes, the same bytes as one process writes.

A FelizJueves class is built and emitted from its angular momenta alone:
nothing one class's emit leaves behind reaches another's text, so the classes
of a family are independent work, and each is seconds of one core at the top
of a ladder (tools/emit/packed_three_center_kernels.py's `<4,4,8>`).
tests/pytest/test_emit_jobs.py holds the claim: each generator that takes
`--jobs` writes under `--jobs 4` what it writes under `--jobs 1`, byte for
byte.

`family_units` is the one loop the four generators share. It yields a
family's units in the order a single process writes them, each class's `.cu`
and then the family's header, so what a generator prints does not depend on
`--jobs`. The header is emitted by the worker that holds the last class's
kernel, since any class's kernel spells the primary and building the top one
a second time would be the longest single piece of the run.

The workers are forked, whatever the interpreter's default start method:
a family's work (its builder, and options that hold FelizJueves's
`gpu.WAVEFRONT`, a sentinel the emitter knows by identity, which a pickle
would copy) is set in `_WORK` before the pool starts and inherited, and only
a class's momenta go to a worker and its texts come back. The fork is of a
process with one thread, which builds and emits nothing itself.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deps/FelizJueves/src"))

from felizjueves.emit import gpu  # noqa: E402
from felizjueves.emit.gpu import Specialization  # noqa: E402
from felizjueves.performance.device import by_name  # noqa: E402


def default_jobs() -> int:
    """The CPUs this process may run on: the affinity mask's count where the
    platform has one (a container's or `taskset`'s bound), else the
    machine's."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _jobs(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text}: at least one job")
    return value


def add_jobs_argument(parser: argparse.ArgumentParser) -> None:
    """`--jobs N` on a generator's parser, `default_jobs()` without it."""
    parser.add_argument(
        "--jobs",
        type=_jobs,
        default=default_jobs(),
        metavar="N",
        help="the worker processes the classes are emitted in, 1 for none "
        "(default: the CPUs this process may run on); the bytes written do "
        "not depend on it",
    )


# The family being emitted, `_class_units` bound to all but the class: set by
# `family_units` before it forks its workers, which inherit it (module
# docstring).
_WORK: Callable[[tuple[int, ...]], list[tuple[str, str]]] | None = None


def _class_units(
    family: str,
    classes: Sequence[tuple[int, ...]],
    build: Callable,
    arch_name: str,
    options: dict,
    cls: tuple[int, ...],
) -> list[tuple[str, str]]:
    """One class's `.cu` as `(file name, text)`, and after the last class's
    the family's header."""
    arch = by_name(arch_name)
    kernel = build(cls)
    spec = Specialization(family, cls)
    units = [(f"{kernel.name}.cu", gpu.emit(kernel, arch, spec, **options))]
    if cls == classes[-1]:
        # Any class's kernel spells the primary: one family, one parameter
        # block.
        units.append(
            (spec.header, gpu.emit_template(kernel, arch, spec, classes, **options))
        )
    return units


def _work(cls: tuple[int, ...]) -> list[tuple[str, str]]:
    """`_WORK(cls)`, in a worker."""
    # INVARIANT: a worker is forked by `family_units` after it sets `_WORK`.
    assert _WORK is not None
    return _WORK(cls)


def family_units(
    family: str,
    classes: Sequence[tuple[int, ...]],
    build: Callable,
    arch_name: str,
    jobs: int,
    **options,
) -> Iterator[tuple[str, str]]:
    """A family's units as `(file name, text)`, in the order one process
    writes them: each class's `.cu` built by `build(cls)` and emitted with
    `options`, then the header. `jobs` worker processes emit the classes, or
    this one when it is 1."""
    global _WORK
    one = partial(_class_units, family, classes, build, arch_name, options)
    if jobs == 1:
        for cls in classes:
            yield from one(cls)
        return
    _WORK = one
    try:
        with ProcessPoolExecutor(
            max_workers=min(jobs, len(classes)),
            mp_context=multiprocessing.get_context("fork"),
        ) as pool:
            # One class a task: the classes' costs span three orders of
            # magnitude, and a chunk would pin the top ones to one worker.
            for units in pool.map(_work, classes):
                yield from units
    finally:
        _WORK = None
