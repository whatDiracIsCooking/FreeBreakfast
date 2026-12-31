"""The weekly's generator leg: every PySCF generator rerun, whatever the
store of their passes holds (docs/testing.md, "The generator reruns", "The
weekly run").
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

from .pytest_half import (
    PytestLines,
    pytest_command,
    pytest_env,
    pytest_lines,
)
from .shared import (
    REPO_ROOT,
    find_pytest,
    run_logged,
    say,
)

# A reference test's import of the runner: what makes its module one of the
# leg's.
RERUN_IMPORT = re.compile(r"^from rerun import rerun$", re.MULTILINE)


class GeneratorsLeg(NamedTuple):
    """What the generator leg brings back for the summary line."""

    rc: int
    # The modules' cases passed, and the cases that ran a generator.
    passed: int
    reran: int
    # Each case that failed, skipped or never finished, and each module none
    # of whose cases ran a generator.
    failed: list[str]


def rerun_modules(root: Path = REPO_ROOT) -> list[str]:
    """The test modules that rerun a generator, from `root`."""
    return [
        str(path.relative_to(root))
        for path in sorted((root / "tests" / "pytest").glob("test_*.py"))
        if RERUN_IMPORT.search(path.read_text())
    ]


def generators_verdict(modules: list[str], lines: PytestLines) -> list[str]:
    """What fails the leg, by name. A case skipped (the virtualenv without
    the `tools` group) reran nothing and is no pass, and neither is a module
    with no case that ran its generator."""
    failed = [
        f"{node}: {outcome}"
        for node, (outcome, _) in lines.finished.items()
        if outcome != "passed"
    ]
    failed += [f"{node}: started and never finished" for node in lines.unfinished]
    ran = {node.split("::")[0] for node in lines.waits}
    failed += [f"{m}: no generator ran" for m in modules if m not in ran]
    return failed


def weekly_generators(tag: str, cfg: dict[str, str], log: Path) -> GeneratorsLeg:
    """The generator leg: pytest over every module that reruns a generator
    (rerun_modules), the store's answers off (pytest_env), so each generator
    runs and its pass is stored for the nights after. Needs no card."""
    pytest = find_pytest(cfg)
    if pytest is None:
        say(f"{tag}: generators: no pytest in {cfg['VENV_PATHS']}", err=True, log=log)
        return GeneratorsLeg(2, 0, 0, [])
    modules = rerun_modules()
    say(f"{tag}: generators: {len(modules)} module(s), none answered", log=log)
    mark = log.stat().st_size
    cmd = pytest_command(cfg, pytest, *modules)
    rc = run_logged(cmd, pytest_env(answer=False), log)
    lines = pytest_lines(log, mark)
    failed = generators_verdict(modules, lines)
    passed = len(lines.named("passed"))
    say(
        f"{tag}:   generators: {passed} passed, {len(lines.waits)} case(s) ran a"
        " generator",
        log=log,
    )
    for f in failed:
        say(f"{tag}: generators FAILED: {f}", err=True, log=log)
    if rc:
        say(f"{tag}: generators FAILED: pytest exited {rc}", err=True, log=log)
    return GeneratorsLeg(rc or (1 if failed else 0), passed, len(lines.waits), failed)
