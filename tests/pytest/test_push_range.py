"""The range the push gate's tier 4 is selected over (docs/testing.md,
"Gates", the range rule): the pushed head's commits not on origin/main,
and the pushed range where origin/main cannot be read. Nothing here
builds or needs a GPU."""

from __future__ import annotations

from pathlib import Path

import pytest
import test_test_py


def _rebased(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """A clone whose `topic` branch (one commit, recipes/gpu/) is rebased onto
    a main another clone moved (one commit, integrals/sys/), and the env of its
    force-push. The clone's origin/main is left stale, at the old base."""
    origin, work, other = tmp_path / "origin.git", tmp_path / "work", tmp_path / "o"
    test_test_py._git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    test_test_py._git(tmp_path, "clone", "-q", str(origin), str(work))
    (work / "README.md").write_text("base\n")
    test_test_py._git(work, "add", "-A")
    test_test_py._git(work, "commit", "-q", "-m", "base")
    test_test_py._git(work, "push", "-q", "origin", "HEAD:main")
    base = test_test_py._git(work, "rev-parse", "HEAD")
    test_test_py._git(work, "checkout", "-q", "-b", "topic")
    (work / "recipes" / "gpu").mkdir(parents=True)
    (work / "recipes" / "gpu" / "lib.rs").write_text("// the branch's\n")
    test_test_py._git(work, "add", "-A")
    test_test_py._git(work, "commit", "-q", "-m", "topic")
    old_head = test_test_py._git(work, "rev-parse", "HEAD")
    test_test_py._git(tmp_path, "clone", "-q", str(origin), str(other))
    (other / "integrals" / "sys").mkdir(parents=True)
    (other / "integrals" / "sys" / "lib.rs").write_text("// another session's\n")
    test_test_py._git(other, "add", "-A")
    test_test_py._git(other, "commit", "-q", "-m", "main moves")
    test_test_py._git(other, "push", "-q", "origin", "HEAD:main")
    test_test_py._git(work, "fetch", "-q", "origin", "main")
    test_test_py._git(work, "rebase", "-q", "origin/main")
    test_test_py._git(work, "update-ref", "refs/remotes/origin/main", base)
    env = test_test_py._clean_env(
        PRE_COMMIT="1",
        PRE_COMMIT_FROM_REF=old_head,
        PRE_COMMIT_TO_REF=test_test_py._git(work, "rev-parse", "HEAD"),
        # The hook's own: the gate's git must not act on it.
        GIT_DIR="/nowhere",
    )
    return work, env


def test_a_rebased_force_push_selects_by_its_own_commits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The pushed range of a rebase's force-push runs from the old head's
    # base, so it holds the commits of main the branch was rebased over.
    # The gate fetches origin/main and reads the head's commits not on it.
    work, env = _rebased(tmp_path)
    pushed = test_test_py._git(
        work,
        "diff",
        "--name-only",
        f"{env['PRE_COMMIT_FROM_REF']}...{env['PRE_COMMIT_TO_REF']}",
    )
    assert pushed.split() == ["integrals/sys/lib.rs", "recipes/gpu/lib.rs"]
    files = test_test_py.gates.changed_files(env, work)
    assert files == ["recipes/gpu/lib.rs"]
    out = capsys.readouterr().out
    assert f"push: range origin/main...{env['PRE_COMMIT_TO_REF']}" in out
    # main's crate is selected only as the branch's crate's graph gives
    # it: fb-integrals-sys is no dependent of fb-recipes.
    assert test_test_py.gates.affected_crates(files, test_test_py._META) == {
        "fb-recipes",
        "fb-steps",
    }
    assert "fb-integrals-sys" in test_test_py.gates.affected_crates(
        pushed.split(), test_test_py._META
    )


def test_without_origin_main_a_push_selects_over_the_pushed_range(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    work, env = _rebased(tmp_path)
    test_test_py._git(work, "remote", "remove", "origin")
    assert test_test_py.gates.changed_files(env, work) == [
        "integrals/sys/lib.rs",
        "recipes/gpu/lib.rs",
    ]
    out = capsys.readouterr().out
    assert "push: cannot read origin/main..." in out and "the pushed range" in out
    # A pushed range git cannot read either is tested in full.
    env["PRE_COMMIT_FROM_REF"] = "1" * 40
    assert test_test_py.gates.changed_files(env, work) is None


def test_a_push_to_main_selects_its_own_commits(tmp_path: Path) -> None:
    # A push of main itself: origin/main is the range's old end, so the
    # two ranges are one.
    work, env = _rebased(tmp_path)
    test_test_py._git(work, "fetch", "-q", "origin", "main")
    env["PRE_COMMIT_FROM_REF"] = test_test_py._git(work, "rev-parse", "origin/main")
    assert test_test_py.gates.changed_files(env, work) == ["recipes/gpu/lib.rs"]
    # A head already on origin/main brings nothing of its own.
    env["PRE_COMMIT_TO_REF"] = env["PRE_COMMIT_FROM_REF"]
    assert test_test_py.gates.changed_files(env, work) == []


def test_a_branch_with_no_base_on_main_selects_over_the_pushed_range(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The nightly's `badges` branch shares no commit with main: its later
    # pushes are read as pre-commit ranges them.
    work, env = _rebased(tmp_path)
    test_test_py._git(work, "checkout", "-q", "--orphan", "badges")
    test_test_py._git(work, "rm", "-rqf", ".")
    for n in ("one", "two"):
        (work / "coverage.json").write_text(f'"{n}"\n')
        test_test_py._git(work, "add", "-A")
        test_test_py._git(work, "commit", "-q", "-m", n)
    env["PRE_COMMIT_FROM_REF"] = test_test_py._git(work, "rev-parse", "HEAD~1")
    env["PRE_COMMIT_TO_REF"] = test_test_py._git(work, "rev-parse", "HEAD")
    assert test_test_py.gates.changed_files(env, work) == ["coverage.json"]
    assert "the pushed range" in capsys.readouterr().out


def test_a_branch_stacked_on_an_unmerged_one_selects_both(tmp_path: Path) -> None:
    # A push whose target is not main: every commit of the head not on
    # origin/main is read, the lower branch's too. More, never fewer.
    work, env = _rebased(tmp_path)
    lower = env["PRE_COMMIT_TO_REF"]
    test_test_py._git(work, "checkout", "-q", "-b", "upper")
    (work / "steps").mkdir()
    (work / "steps" / "lib.rs").write_text("// stacked\n")
    test_test_py._git(work, "add", "-A")
    test_test_py._git(work, "commit", "-q", "-m", "upper")
    env["PRE_COMMIT_FROM_REF"] = lower
    env["PRE_COMMIT_TO_REF"] = test_test_py._git(work, "rev-parse", "HEAD")
    assert test_test_py.gates.changed_files(env, work) == [
        "recipes/gpu/lib.rs",
        "steps/lib.rs",
    ]
