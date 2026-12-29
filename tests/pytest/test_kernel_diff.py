"""devtools/kernel-diff.sh: the emitted kernels of two revisions compared
(docs/build.md, "Build and test"; docs/rules/devtools.md).

Each case runs the script in a scratch repository holding it, the driver with
its generator list cut to the stub set of `data/emit_kernels/`, and a
deps/FelizJueves that is a repository of its own, pinned as a submodule is.
Nothing real is emitted and nothing is fetched.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_DEVTOOLS = Path(__file__).resolve().parents[2] / "devtools"
_FIXTURE = Path(__file__).resolve().parent / "data/emit_kernels"
_STUBS = (
    'GENERATORS = (("alpha_kernels.py", ()), ("beta_kernels.py", ("--scale", "2")))\n'
)


class Scratch:
    """The scratch repository, its generation cache and its commits."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "repo"
        self.fj = self.root / "deps/FelizJueves"
        self.temporary = tmp_path / "tmp"
        self.temporary.mkdir()
        # Without the caller's GIT_*: a pre-push hook exports GIT_DIR (#694).
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {
            "FB_EMIT_CACHE_DIR": str(tmp_path / "cache"),
            "STUB_EMIT_LOG": str(tmp_path / "log"),
            "TMPDIR": str(self.temporary),
            # `python3` is this interpreter: the host's may be too old.
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        }
        shutil.copytree(_FIXTURE / "emit", self.root / "tools/emit")
        shutil.copytree(_FIXTURE / "fj", self.fj / "src")
        alpha = self.root / "tools/emit/alpha_kernels.py"
        text = alpha.read_text()
        assert text.count('/ "fj"') == 1
        alpha.write_text(text.replace('/ "fj"', '/ "../deps/FelizJueves/src"'))
        (self.root / "devtools").mkdir()
        for name in ("kernel-diff.sh", "lib.sh", "config.sh"):
            shutil.copy2(_DEVTOOLS / name, self.root / "devtools" / name)
        for repo in (self.fj, self.root):
            self.git(repo, "init", "-q", "-b", "main")
        self.commit(self.fj)
        self.before_the_driver = self.commit()
        driver, n = re.subn(
            r"^GENERATORS: .*?^\)\n",
            _STUBS,
            (_DEVTOOLS / "emit-kernels.py").read_text(),
            flags=re.DOTALL | re.MULTILINE,
        )
        assert n == 1
        (self.root / "devtools/emit-kernels.py").write_text(driver)
        self.base = self.commit()

    def git(self, repo: Path, *args: str) -> str:
        identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
        return subprocess.run(
            ["git", *identity, *args],
            cwd=repo,
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    def commit(self, repo: Path | None = None) -> str:
        """Everything in `repo`, the scratch repository unless given, as a
        commit: its hash."""
        repo = repo or self.root
        self.git(repo, "add", "-A")
        self.git(repo, "commit", "-q", "--no-verify", "-m", "x")
        return self.git(repo, "rev-parse", "HEAD")

    def edit(self, rel: str, old: str, new: str) -> None:
        path = self.root / rel
        text = path.read_text()
        assert text.count(old) == 1, text
        path.write_text(text.replace(old, new))

    def diff(self, *revs: str) -> tuple[int, str, str]:
        """The script's exit status, stdout and stderr, having left no
        worktree and no temporary directory."""
        proc = subprocess.run(
            [str(self.root / "devtools/kernel-diff.sh"), *revs],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert len(self.git(self.root, "worktree", "list").splitlines()) == 1
        assert list(self.temporary.iterdir()) == []
        return proc.returncode, proc.stdout, proc.stderr


@pytest.fixture
def scratch(tmp_path: Path) -> Scratch:
    return Scratch(tmp_path)


def _lines(out: str) -> list[str]:
    """The diff's changed lines and the files it names, without their times."""
    return [
        line.split("\t")[0] for line in out.splitlines() if line.startswith(("-", "+"))
    ]


def _alpha(old: str, new: str) -> list[str]:
    unit = "integrals/kernels/alpha/a.cu"
    return [f"--- a/{unit}", f"+++ b/{unit}", f"-{old}", f"+{new}"]


def test_one_emitted_line_is_printed_and_exits_1(scratch: Scratch) -> None:
    scratch.edit("tools/emit/shared.py", "// stub", "// stuc")
    edited = scratch.commit()
    rc, out, err = scratch.diff(scratch.base, edited)
    assert rc == 1, err
    assert _lines(out) == _alpha("// stub alpha 2", "// stuc alpha 2")
    assert err.count("emit-kernels: miss") == 2
    # Each revision has an entry of its own: a second look emits nothing.
    again = scratch.diff(scratch.base, edited)
    assert again[:2] == (1, out)
    assert again[2].count("emit-kernels: hit") == 2


def test_the_same_units_print_nothing_and_exit_0(scratch: Scratch) -> None:
    # Another key, the same bytes emitted.
    with (scratch.root / "tools/emit/shared.py").open("a") as f:
        f.write("# a comment\n")
    commented = scratch.commit()
    rc, out, err = scratch.diff(scratch.base, commented)
    assert (rc, out) == (0, ""), err
    assert err.count("emit-kernels: miss") == 2
    assert scratch.diff(commented, commented)[:2] == (0, "")


def test_the_second_side_defaults_to_the_working_tree(scratch: Scratch) -> None:
    assert scratch.diff("HEAD")[:2] == (0, "")
    scratch.edit("tools/emit/shared.py", "// stub", "// stuc")
    rc, out, err = scratch.diff("HEAD")
    assert rc == 1, err
    assert _lines(out) == _alpha("// stub alpha 2", "// stuc alpha 2")


def test_each_revision_is_emitted_from_the_felizjueves_it_pins(
    scratch: Scratch,
) -> None:
    table = "deps/FelizJueves/src/stubfj/table.py"
    text = (scratch.root / table).read_text()
    (scratch.root / table).write_text(f"{text}VALUE = 7\n")
    scratch.commit(scratch.fj)
    bumped = scratch.commit()
    # The checkout's own submodule is at neither pin when it is read.
    (scratch.root / table).write_text(f"{text}VALUE = 9\n")
    rc, out, err = scratch.diff(scratch.base, bumped)
    assert rc == 1, err
    assert _lines(out) == _alpha("// stub alpha 2", "// stub alpha 7")


def test_what_cannot_be_compared_exits_2(scratch: Scratch) -> None:
    """Never 1, which is a difference, nor 0."""
    (scratch.root / "tools/emit/beta_kernels.py").write_text("raise SystemExit(1)\n")
    broken = scratch.commit()
    tree = scratch.git(scratch.root, "rev-parse", "HEAD:deps/FelizJueves")
    scratch.git(
        scratch.root,
        "update-index",
        "--cacheinfo",
        f"160000,{tree[::-1]},deps/FelizJueves",
    )
    scratch.git(scratch.root, "commit", "-q", "--no-verify", "-m", "unheld pin")
    for revs, said in (
        ((scratch.before_the_driver,), "has no devtools/emit-kernels.py"),
        ((scratch.base, "no-such-revision"), "no-such-revision is no commit"),
        ((scratch.base, broken), "the driver of side b failed"),
        (("HEAD",), "deps/FelizJueves does not hold"),
        (("--stat",), "unknown flag"),
        ((), "kernel-diff.sh <rev-a>"),
    ):
        rc, out, err = scratch.diff(*revs)
        assert (rc, out) == (2, ""), (revs, err)
        assert said in err, revs
