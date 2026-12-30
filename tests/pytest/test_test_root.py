"""One test root: `tests/`, holding `tests/data/` (the crates' shared
geometries) and `tests/pytest/` (this suite). A second root `test/` beside it
is a trap for every reader, so nothing may be tracked under it, and nothing
outside `deps/` may cite the suite at its old path.

A citation at the C++ tree's tag (`cpp-final:` and the path) names a path that
really is there, and is not one.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Split so that this file does not cite the path it forbids.
OLD_ROOT = "test" + "/"
CITATION = re.compile(r"(^|[^a-z_./:-])" + OLD_ROOT + "pytest")
# Files another change in flight owns, whose citation moves when it lands;
# each one leaves this set with its fix.
NOT_YET_MOVED: tuple[str, ...] = ()


def stray_paths(paths: list[str]) -> list[str]:
    """The paths among `paths` under a root `test/`."""
    return [p for p in paths if p.startswith(OLD_ROOT)]


def git(*args: str) -> subprocess.CompletedProcess[str]:
    # The pre-push hook exports GIT_DIR and friends; -C names the repository.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_nothing_is_tracked_under_a_root_test_directory() -> None:
    ls = git("ls-files", "-z")
    if ls.returncode != 0:
        pytest.skip(f"not a git checkout: {ls.stderr.strip()}")
    assert stray_paths(ls.stdout.split("\0")) == []


def test_nothing_cites_the_old_pytest_root() -> None:
    skip = [f":!{p}" for p in NOT_YET_MOVED]
    # The literal over the tree's text files, a fixed-string scan, then the
    # regex over each hit's own line (`path:line:text`, the text alone).
    grep = git("grep", "-nIF", OLD_ROOT + "pytest", "--", ":!deps", *skip)
    # git grep exits 1 when nothing matches, 128 outside a repository.
    if grep.returncode == 128:
        pytest.skip(f"not a git checkout: {grep.stderr.strip()}")
    hits = grep.stdout.splitlines()
    assert [x for x in hits if CITATION.search(x.split(":", 2)[2])] == []


def test_a_planted_file_under_test_is_a_stray() -> None:
    planted = ["tests/pytest/test_x.py", OLD_ROOT + "foo.py", "tests/data/a.xyz"]
    assert stray_paths(planted) == [OLD_ROOT + "foo.py"]


@pytest.mark.parametrize(
    ("line", "cites"),
    [
        ("`" + OLD_ROOT + "pytest/test_x.py` checks it", True),
        (OLD_ROOT + "pytest/          The Python tests", True),
        ('testpaths = ["' + OLD_ROOT + 'pytest"]', True),
        ("`tests/pytest/test_x.py` checks it", False),
        ("went with the fixtures (`cpp-final:" + OLD_ROOT + "pytest/`)", False),
    ],
)
def test_a_citation_of_the_old_root_is_found(line: str, cites: bool) -> None:
    assert bool(CITATION.search(line)) is cites
