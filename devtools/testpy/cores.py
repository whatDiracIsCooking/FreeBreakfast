"""The night's cores: cut between the cargo half and the legs beside it,
and a thread pinned to its side (docs/testing.md, "Beside the cargo half").
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

from .shared import (
    say,
)


class NightCores(NamedTuple):
    """The night's cores, split between its two sides (split_cores)."""

    # The cargo half's, tier 4's test processes among them.
    cargo: frozenset[int]
    # Those of the legs beside it, pytest and the cross-backend compile.
    beside: frozenset[int]


def core_of(cpu: int) -> tuple[int, int]:
    """The physical core `cpu` is a thread of, as sysfs names it (package,
    core); a core of its own where sysfs does not say."""
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    try:
        return (
            int((topology / "physical_package_id").read_text()),
            int((topology / "core_id").read_text()),
        )
    except (OSError, ValueError):
        return (-1, cpu)


def split_cores(
    cpus: Iterable[int], core: Callable[[int], object] | None = None
) -> NightCores | None:
    """`cpus` cut in two by whole physical cores (`core` names a
    CPU's, core_of unless given), so
    no core has a thread on each side: the first half, the larger of an
    odd count, the cargo half's, the rest the legs' beside it. None where
    there is one core, which cannot be split."""
    by_core: dict[object, list[int]] = {}
    for cpu in sorted(cpus):
        by_core.setdefault((core or core_of)(cpu), []).append(cpu)
    groups = list(by_core.values())
    if len(groups) < 2:
        return None
    half = (len(groups) + 1) // 2
    return NightCores(
        frozenset(c for g in groups[:half] for c in g),
        frozenset(c for g in groups[half:] for c in g),
    )


def capped(jobs: str, cores: int) -> str:
    """A job count held to `cores`: `jobs`, or `cores` where it is larger
    or not given."""
    return str(min(int(jobs), cores) if jobs else cores)


def cpu_list(cpus: Iterable[int]) -> str:
    """`cpus` as taskset writes a list: `0-3,8,10-11`."""
    runs: list[list[int]] = []
    for cpu in sorted(cpus):
        if runs and cpu == runs[-1][1] + 1:
            runs[-1][1] = cpu
        else:
            runs.append([cpu, cpu])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def pin(cpus: Iterable[int], log: Path) -> None:
    """The calling thread, and so every process it starts from here on,
    held to `cpus` (sched_setaffinity, taskset's call). A thread that
    cannot be pinned says so and runs on: the night's verdict does not
    rest on it."""
    try:
        os.sched_setaffinity(0, cpus)
    except OSError as e:
        say(f"nightly: cores: not pinned to {cpu_list(cpus)}: {e}", err=True, log=log)


def pytest_workers(cfg: dict[str, str], cores: NightCores | None) -> str:
    """The pytest leg's worker count: JOBS, held beside the cargo half to
    half its side's cores, the other half left to the one generator rerun
    whose pools run beside the workers (docs/testing.md, "The generator
    reruns"). Empty where JOBS is, a suite with no xdist."""
    jobs = cfg.get("JOBS", "")
    if cores is None or not jobs:
        return jobs
    return capped(jobs, max(1, len(cores.beside) // 2))


def say_split(cores: NightCores, jobs: str, cfg: dict[str, str], log: Path) -> None:
    """The split's line: each side's cores and its job counts, the night's
    `jobs` held to them."""
    say(
        f"nightly: cores: the cargo half on {cpu_list(cores.cargo)}"
        f" (-j {capped(jobs, len(cores.cargo))}); beside it, on"
        f" {cpu_list(cores.beside)}, pytest"
        f" (-n {pytest_workers(cfg, cores) or 'none'}) and then the"
        f" cross-backend compile (-j {capped(jobs, len(cores.beside))})",
        log=log,
    )
