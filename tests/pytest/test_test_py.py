"""devtools/test.py: argument parsing, push and pr dispatch, tiers 1 to 3
(CI's link-free job) and tier 4 (the push gate), the nightly's cargo half,
config.sh reading and the card lock; and which check lives where
(docs/testing.md, "Gates"). Nothing here builds or needs a GPU."""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_TEST_PY = _ROOT / "devtools" / "test.py"
# The configuration tier 4 is called with: the HIP card's preset.
_HIP = {"GPU_HIP_PRESETS": "hip"}
_spec = importlib.util.spec_from_file_location("devtools_test_py", _TEST_PY)
gates = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gates)


def _clean_env(**extra: str) -> dict[str, str]:
    # The pre-push hook exports GIT_DIR and PRE_COMMIT_*; a test that runs git
    # under them acts on this checkout's own repository.
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRE_COMMIT"))
    }
    env.update(extra)
    return env


# --- standard library only --------------------------------------------------


def test_imports_only_the_standard_library() -> None:
    names = set()
    for path in [_TEST_PY, *sorted((_TEST_PY.parent / "testpy").glob("*.py"))]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names.add(node.module.split(".")[0])
    assert names - {"__future__"} <= sys.stdlib_module_names, names


def test_help_runs_under_isolated_python() -> None:
    # -I: no site-packages, no user site, no cwd on sys.path -- a bare python3.
    proc = subprocess.run(
        [sys.executable, "-I", str(_TEST_PY), "--help"],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "push" in proc.stdout and "pr" in proc.stdout


# --- argument parsing --------------------------------------------------------


def test_pr_defaults() -> None:
    args = gates.parse(["pr"])
    assert args.gate == "pr"
    assert args.preset is None and args.jobs is None
    assert not args.all and args.report is None


def test_push_flags() -> None:
    args = gates.parse(["push", "--dry-run", "-j", "8", "--preset", "default"])
    assert args.dry_run and args.jobs == "8" and args.preset == "default"


@pytest.mark.parametrize(
    "argv",
    [
        # The C++ half is gone: its options are argparse errors, not
        # flags that do nothing.
        ["pr", "--cpp"],
        ["push", "--cpp"],
        ["nightly", "--cpp"],
        ["push", "--all"],
        ["pr", "--only", "cpp"],
        # pr is tier 4 alone: no half to choose.
        ["pr", "--only", "cargo"],
        ["pr", "--only", "python"],
        ["pr", "--fresh"],
        ["pr", "--clean"],
        ["pr", "--no-test"],
        ["pr", "--tidy"],
        ["pr", "--record"],
        ["nightly", "--mode", "weekly"],
        ["pr", "--", "-R", "X"],
        ["push", "--", "-k", "x"],
        ["nightly", "--", "-R", "X"],
    ],
)
def test_the_cpp_options_are_unknown(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as e:
        gates.parse(argv)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "unrecognized arguments" in err or "invalid choice" in err


def test_a_gate_is_required() -> None:
    with pytest.raises(SystemExit):
        gates.parse([])


def test_cargo_lint_and_link_free_take_no_files() -> None:
    assert not gates.parse(["cargo-lint"]).fmt_only
    assert gates.parse(["cargo-lint", "--fmt-only"]).fmt_only
    assert gates.parse(["link-free"]).gate == "link-free"
    for argv in (["cargo-lint", "Cargo.toml"], ["link-free", "Cargo.toml"]):
        with pytest.raises(SystemExit):
            gates.parse(argv)


# --- push dispatch -----------------------------------------------------------


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        # One test root: the geometries the crates share fire tier 4, the
        # Python tests nothing (they are CI's).
        (["tests/pytest/test_x.py"], False),
        (["tests/data/h2o.xyz"], True),
        # The C++ tree fires nothing: the gates do not test it.
        (["src/core/a.cppm", "src/x/k.cu", "cmake/x.cmake"], False),
        (["devtools/test.py", "src/a.cpp"], False),
        ([".pre-commit-config.yaml", "docker/README.md"], False),
        (["docs/testing.md"], True),
        # A submodule bump is its gitlink path, which matches nothing; files
        # inside a submodule are its own repository's business.
        (["deps/WarpWraps"], False),
        (["deps/FelizJueves/tools/emit/x.py"], False),
        (["experimental/cope_rearrangement/scan.py"], False),
        # A workspace path fires it, whatever it is: Rust, its .cu and the
        # CMake project, its docs, data and its .py.
        (["core/host/src/log.rs"], True),
        (["recipes/kernels/merge_sort.cu"], True),
        (["CMakeLists.txt", "CMakePresets.json"], True),
        (["device_headers/a.h", ".cargo/config.toml"], True),
        (["README.md", "Cargo.toml"], True),
        (["docs/md2html.py"], True),
        (["tools/stamps/src/main.rs", "data/sad/STO-3G/1.npy"], True),
        # tools/ beside tools/stamps is the Python tools'.
        (["tools/emit/coulomb_kernels.py"], False),
        # fb-device-check runs the bindings generator.
        (["devtools/rust-bindings.py"], True),
        # The patched contracts crate every member builds is build input;
        # the rest of vendor/ is pre-commit's exclude, and fires nothing.
        (["vendor/contracts/src/implementation/codegen.rs"], True),
        (["vendor/other/src/lib.rs"], False),
        (["src/rust.cpp", "devtools/rust.py"], False),
        (["experimental/s_overlap/src/lib.rs"], False),
        ([], False),
        (None, True),
    ],
)
def test_tier4_fires(files: list[str] | None, expected: bool) -> None:
    assert gates.tier4_fires(files) == expected


def test_a_change_to_the_patched_contracts_affects_every_crate() -> None:
    """vendor/contracts/ is in no member, and every member builds it: the
    gate names it and runs every crate's tier 4."""
    files = ["vendor/contracts/src/implementation/codegen.rs"]
    assert gates.cargo_why(files) == files[0]
    assert gates.affected_crates(files, _META) & _LINKING == _LINKING


def test_the_gate_names_what_fired_the_cargo_half() -> None:
    assert gates.cargo_why(["tool.py", "steps/src/lib.rs", "Cargo.lock"]) == (
        "steps/src/lib.rs and 1 more"
    )
    assert gates.cargo_why(["tool.py"]) == "no workspace path changed"
    assert gates.cargo_why(None) == "the diff cannot be read"


def test_the_docs_workflow_runs_for_every_member_directory() -> None:
    # docs.yml lists the workspace's paths; a member it missed would leave
    # that crate's rustdoc unchecked on the server.
    text = (_ROOT / ".github" / "workflows" / "docs.yml").read_text()
    for d in gates.workspace_dirs(gates.REPO_ROOT / "Cargo.toml"):
        assert text.count(f'- "{d}**"') == 2, d


def test_every_member_directory_fires_the_cargo_half() -> None:
    # The rule is read from the real manifest, so a new member is covered
    # without being named; tools/ itself stays the Python tools'.
    dirs = gates.workspace_dirs(gates.REPO_ROOT / "Cargo.toml")
    assert "steps/" in dirs and "tools/stamps/" in dirs and "tools/" not in dirs
    assert all(gates.CARGO_FILES.match(d + "x") for d in dirs)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        env=_clean_env(
            GIT_AUTHOR_NAME="t",
            GIT_AUTHOR_EMAIL="t@example.com",
            GIT_COMMITTER_NAME="t",
            GIT_COMMITTER_EMAIL="t@example.com",
        ),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A throwaway repository: a base commit, a C++ commit and a .py commit.
    Never the real checkout, whose history a CI clone does not have."""
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    (r / "README.md").write_text("base\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "base")
    (r / "src").mkdir()
    (r / "src" / "a.cppm").write_text("export module a;\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "cpp")
    (r / "tool.py").write_text("x = 1\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "py")
    return r


def _range(repo: Path, old: str, new: str) -> dict[str, str]:
    return _clean_env(
        PRE_COMMIT="1",
        PRE_COMMIT_FROM_REF=_git(repo, "rev-parse", old),
        PRE_COMMIT_TO_REF=_git(repo, "rev-parse", new),
    )


def test_changed_files_reads_pre_commits_refs(repo: Path) -> None:
    files = gates.changed_files(_range(repo, "HEAD~2", "HEAD~1"), repo)
    assert files == ["src/a.cppm"]
    assert not gates.tier4_fires(files)
    files = gates.changed_files(_range(repo, "HEAD~1", "HEAD"), repo)
    assert files == ["tool.py"]
    assert not gates.tier4_fires(files)
    assert gates.changed_files(_range(repo, "HEAD~2", "HEAD"), repo) == [
        "src/a.cppm",
        "tool.py",
    ]


def test_by_hand_diffs_against_origin_main(repo: Path) -> None:
    base = _git(repo, "rev-parse", "HEAD~2")
    _git(repo, "update-ref", "refs/remotes/origin/main", base)
    assert gates.changed_files(_clean_env(), repo) == ["src/a.cppm", "tool.py"]


def test_by_hand_without_origin_main_fails_clearly(repo: Path) -> None:
    # A shallow or remote-less clone has no origin/main to diff against.
    with pytest.raises(gates.DiffError, match="git fetch origin main"):
        gates.changed_files(_clean_env(), repo)


def test_hooked_unreadable_range_tests_in_full(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Under pre-commit a range git cannot read is never a reason to test less.
    env = _clean_env(
        PRE_COMMIT="1", PRE_COMMIT_FROM_REF="0" * 40, PRE_COMMIT_TO_REF="HEAD"
    )
    assert gates.changed_files(env, repo) is None
    assert "testing in full" in capsys.readouterr().err


def test_a_whole_history_push_changes_its_whole_tree(repo: Path) -> None:
    # pre-commit sets no range when the push includes the root commit, only
    # the local ref: every file of its tree changes.
    hooked = _clean_env(PRE_COMMIT="1", PRE_COMMIT_LOCAL_BRANCH="refs/heads/main")
    assert gates.changed_files(hooked, repo) == ["README.md", "src/a.cppm", "tool.py"]
    # A history of one data file, the nightly's badge, fires nothing.
    blob = subprocess.run(
        ["git", "-C", str(repo), "hash-object", "-w", "--stdin"],
        input="{}\n",
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    tree = subprocess.run(
        ["git", "-C", str(repo), "mktree"],
        input=f"100644 blob {blob}\tcoverage.json\n",
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    badge = _git(repo, "commit-tree", tree, "-m", "badge")
    files = gates.changed_files(
        _clean_env(PRE_COMMIT="1", PRE_COMMIT_LOCAL_BRANCH=badge), repo
    )
    assert files == ["coverage.json"] and not gates.tier4_fires(files)


def test_a_whole_history_push_with_no_readable_ref_tests_in_full(repo: Path) -> None:
    assert gates.changed_files(_clean_env(PRE_COMMIT="1"), repo) is None
    hooked = _clean_env(PRE_COMMIT="1", PRE_COMMIT_LOCAL_BRANCH="refs/heads/gone")
    assert gates.changed_files(hooked, repo) is None


def test_shallow_clone(repo: Path, tmp_path: Path) -> None:
    # The CI case: a depth-1 clone lacks the parent commit a range names.
    clone = tmp_path / "shallow"
    _git(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", str(clone))
    parent = _git(repo, "rev-parse", "HEAD~1")
    hooked = _clean_env(
        PRE_COMMIT="1", PRE_COMMIT_FROM_REF=parent, PRE_COMMIT_TO_REF="HEAD"
    )
    # Both diff against the clone's own origin/main: HEAD, so empty.
    assert gates.changed_files(_clean_env(), clone) == []
    assert gates.changed_files(hooked, clone) == []


def _with_origin_main(repo: Path) -> Path:
    """`repo` with origin/main at its HEAD and a committed crate file."""
    (repo / "core" / "wwr" / "src").mkdir(parents=True)
    (repo / "core" / "wwr" / "src" / "runtime.rs").write_text("//\n")
    (repo / ".gitignore").write_text("target/\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "crate")
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    return repo


def test_by_hand_a_dirty_edit_in_a_crate_is_selected(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # An uncommitted edit selects nothing, so a tier 4 with no more to say
    # than PASS would hide it.
    repo = _with_origin_main(repo)
    assert gates.changed_files(_clean_env(), repo) == []
    assert "uncommitted" not in capsys.readouterr().out
    (repo / "core" / "wwr" / "src" / "runtime.rs").write_text("// x\n")
    files = gates.changed_files(_clean_env(), repo)
    assert files == ["core/wwr/src/runtime.rs"]
    assert "1 uncommitted file(s) in the tree -- included" in capsys.readouterr().out
    assert gates.tier4_fires(files)
    assert gates.affected_crates(files, _META) & _LINKING == _LINKING
    # Staged counts the same, and joins what is committed since origin/main.
    _git(repo, "add", "-A")
    (repo / "tool.py").write_text("x = 2\n")
    _git(repo, "commit", "-q", "-m", "py", "--", "tool.py")
    assert gates.changed_files(_clean_env(), repo) == [
        "core/wwr/src/runtime.rs",
        "tool.py",
    ]


def test_by_hand_an_untracked_file_is_selected_and_an_ignored_one_not(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _with_origin_main(repo)
    (repo / "core" / "wwr" / "src" / "new.rs").write_text("//\n")
    (repo / "target").mkdir()
    (repo / "target" / "junk.rs").write_text("//\n")
    assert gates.changed_files(_clean_env(), repo) == ["core/wwr/src/new.rs"]
    assert "1 uncommitted file(s)" in capsys.readouterr().out


def _a_repo_to_add(tmp_path: Path) -> Path:
    src = tmp_path / "subsrc"
    src.mkdir()
    _git(src, "init", "-q", "-b", "main")
    (src / "README.md").write_text("sub\n")
    _git(src, "add", "-A")
    _git(src, "commit", "-q", "-m", "sub")
    return src


def test_by_hand_a_dirty_submodule_is_its_own_path(repo: Path, tmp_path: Path) -> None:
    # A dirty submodule is its gitlink path, never the files inside it, and
    # never a crash; tier4_fires() then matches nothing for it.
    repo = _with_origin_main(repo)
    _git(
        repo,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        f"file://{_a_repo_to_add(tmp_path)}",
        "deps/sub",
    )
    _git(repo, "commit", "-q", "-m", "sub")
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    sub = repo / "deps" / "sub"
    (sub / "README.md").write_text("edited\n")
    (sub / "untracked.cpp").write_text("//\n")
    assert gates.changed_files(_clean_env(), repo) == ["deps/sub"]
    _git(sub, "commit", "-q", "-am", "moved")
    assert gates.changed_files(_clean_env(), repo) == ["deps/sub"]
    assert not gates.tier4_fires(["deps/sub"])


def test_under_pre_commit_a_dirty_tree_is_not_read(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A push tests the pushed range exactly, whatever the tree holds.
    (repo / "src" / "a.cppm").write_text("export module b;\n")
    (repo / "new.py").write_text("y = 1\n")
    assert gates.changed_files(_range(repo, "HEAD~1", "HEAD"), repo) == ["tool.py"]
    assert "uncommitted" not in capsys.readouterr().out


def test_dry_run_dispatch(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env = _range(repo, "HEAD~2", "HEAD")
    real = gates.changed_files
    monkeypatch.setattr(gates, "changed_files", lambda _env: real(env, repo))
    assert gates.cmd_push(gates.parse(["push", "--dry-run"]), {}) == 0
    out = capsys.readouterr().out
    # A C++ change and a .py fire nothing.
    assert "2 changed file(s) -> tier 4: no (no workspace path changed)" in out
    assert "C++" not in out
    assert "push:   src/a.cppm" in out and "push:   tool.py" in out


def test_dry_run_names_tier4_crates(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gates, "changed_files", lambda _env: ["examples/overlap.toml"])
    monkeypatch.setattr(
        gates, "tier4_crates", lambda files: sorted(gates.affected_crates(files, _META))
    )
    assert gates.cmd_push(gates.parse(["push", "--dry-run"]), {}) == 0
    out = capsys.readouterr().out
    assert "-> tier 4: yes (examples/overlap.toml)" in out
    assert "push: tier 4 crate(s): fb-steps" in out


def test_push_by_hand_without_a_base_exits_2(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = gates.changed_files
    monkeypatch.setattr(gates, "changed_files", lambda env: real(_clean_env(), repo))
    assert gates.cmd_push(gates.parse(["push", "--dry-run"]), {}) == 2
    err = capsys.readouterr().err
    assert "push: cannot diff origin/main...HEAD" in err
    assert "Traceback" not in err


@pytest.mark.parametrize(
    ("files", "flags", "tier4"),
    [
        (["src/a.cppm", "x.py"], [], None),
        (["Cargo.toml"], [], ["Cargo.toml"]),
        # --all runs every crate's tier 4, whatever the diff touches.
        (["x.py"], ["--all"], "all"),
    ],
)
def test_pr_runs_tier4_alone(
    files: list[str],
    flags: list[str],
    tier4: list[str] | str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """pr is push's tier 4 by hand: no tiers 1 to 3, no pytest."""
    monkeypatch.setattr(gates, "changed_files", lambda _env: files)
    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc", ""))
    monkeypatch.setattr(gates, "tree_rev_header", lambda tag, log: None)
    ran: list[object] = []

    def other(*_a, **_k):
        raise AssertionError("pr runs tier 4 alone")

    monkeypatch.setattr(gates, "cargo_half", other)
    monkeypatch.setattr(gates, "python_half", other)
    monkeypatch.setattr(
        gates,
        "cargo_tier4",
        lambda tag, cfg, preset, f, *a: ran.append(f) or gates.Tier4Result(0),
    )
    args = gates.parse(["pr", "--preset", "default", *flags])
    cfg = {"SLOW_TIER_REPORTS": str(tmp_path / "r"), "BUILD_JOBS": "4"}
    cfg |= {"CMAKE_PRESET": "default"}
    assert gates.cmd_pr(args, cfg) == 0
    out = capsys.readouterr().out
    if tier4 is None:
        assert ran == []
        assert "pr: tier 4: no (no workspace path changed)" in out
    else:
        assert ran == [None if tier4 == "all" else tier4]
    assert "test.py pr PASS  rev=abc  preset=default" in out
    summary = (tmp_path / "r" / "summary.log").read_text()
    assert summary.startswith("test.py pr PASS")


# --- the cargo half ------------------------------------------------------------

# A stand-in `cargo` on PATH: a two-member workspace, one member linking
# wwr-sys, and a `cargo test` that exits FAKE_CARGO_TEST_RC. Each call's
# arguments go to FAKE_CARGO_LOG. With FAKE_CARGO_STALE_LOCK, every --locked
# call fails as cargo does on a lock its manifests have outgrown. A `test` of
# fb-core-wwr, the member that links, is tier 4: its device cases are
# ignored, and run alone under --ignored.
# `clippy` exits FAKE_CARGO_CLIPPY_RC, printing a lint error when non-zero;
# with FAKE_CARGO_DOC_RC, `doc` exits it, printing a rustdoc error.
# A `test` recorded (--message-format=json-render-diagnostics) prints each
# executable's compiler-artifact message first, and tier 3 then its cases.
_FAKE_CARGO = """
import json, os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_CARGO_LOG"], "a") as f:
    f.write(" ".join(args) + "\\n")
with open(os.environ["FAKE_CARGO_LOG"] + ".env", "a") as f:
    f.write(" ".join(os.environ.get(k, "unset")
                     for k in ("CARGO_TARGET_DIR", "RUSTC_WRAPPER")) + "\\n")
if os.environ.get("FAKE_CARGO_STALE_LOCK") and "--locked" in args:
    print("    Updating crates.io index", file=sys.stderr)
    print("error: cannot update the lock file /ws/Cargo.lock because"
          " --locked was passed to prevent this", file=sys.stderr)
    print("help: to generate the lock file without accessing the network,"
          " remove the --locked flag and use --offline instead.", file=sys.stderr)
    sys.exit(101)
if args[0] == "test" and "--no-run" in args:
    rc = int(os.environ.get("FAKE_CARGO_BUILD_RC", "0"))
    if rc:
        print("error[E0425]: cannot find value `x` in this scope")
    if "--timings" in args:
        for pkg, fresh in (("host#fb-core", True), ("wwr#fb-core-wwr", False)):
            print(json.dumps({"reason": "compiler-artifact", "fresh": fresh,
                              "package_id": "path+file:///ws/core/" + pkg}))
        print("      Timing report saved to "
              + os.environ.get("FAKE_CARGO_TIMING", "/nonexistent/t.html"))
    sys.exit(rc)
if args[0] == "test":
    with open(os.environ["FAKE_CARGO_LOG"] + ".fast", "a") as f:
        f.write(os.environ.get("FREE_BREAKFAST_FAST_TESTS", "unset") + "\\n")
    runner = [v for k, v in os.environ.items()
              if k.startswith("CARGO_TARGET_") and k.endswith("_RUNNER")]
    with open(os.environ["FAKE_CARGO_LOG"] + ".runner", "a") as f:
        f.write((runner[0] if runner else "none") + "\\n")
ws = "/ws"
record = "--message-format=json-render-diagnostics" in args
if os.environ.get("FAKE_CARGO_COLOUR") \
        and os.environ.get("CARGO_TERM_COLOR") == "always":
    _print = print
    def print(*a, **k):
        line = " ".join(str(x) for x in a)
        if line.lstrip().startswith(("Running", "Doc-tests")):
            line = "\x1b[1m\x1b[32m" + line + "\x1b[0m"
        _print(line, **k)
def artifact(exe, pkg):
    if record:
        print(json.dumps({"reason": "compiler-artifact", "executable": exe,
                          "package_id": "path+file://" + ws + "/core/" + pkg}))
if args[0] == "metadata":
    print(json.dumps({
        "packages": [
            {"name": "fb-core", "id": "log", "links": None,
             "manifest_path": ws + "/core/host/Cargo.toml"},
            {"name": "fb-core-wwr", "id": "wwr", "links": None,
             "manifest_path": ws + "/core/wwr/Cargo.toml"},
            {"name": "wwr-sys", "id": "sys", "links": "wwr_capi",
             "manifest_path": "/ws/deps/wwr-sys/Cargo.toml"},
        ],
        "workspace_members": ["log", "wwr"],
        "workspace_root": ws,
        "resolve": {"nodes": [
            {"id": "log", "deps": []},
            {"id": "wwr", "deps": [{"pkg": "log"}, {"pkg": "sys"}]},
            {"id": "sys", "deps": []},
        ]},
    }))
elif args[0] == "clippy":
    rc = int(os.environ.get("FAKE_CARGO_CLIPPY_RC", "0"))
    if rc:
        print("error: unsafe block missing a safety comment")
        print("  --> core/wwr/src/lib.rs:1:1")
    sys.exit(rc)
elif args[0] == "doc" and os.environ.get("FAKE_CARGO_DOC_RC"):
    print("error: unresolved link to `Missing`")
    print("  --> core/wwr/src/lib.rs:3:5")
    sys.exit(int(os.environ["FAKE_CARGO_DOC_RC"]))
elif args[0] == "tree":
    name = args[args.index("-p") + 1]
    print(f"{name} v0.1.0 (/x)")
    if name == "fb-core-wwr":
        print("wwr-sys v1.0.0 (/x)")
elif args[0] == "test" and "--list" in args:
    print("     Running unittests src/lib.rs (/t/deps/fb_core_wwr-0123abcd)")
    print("runtime::tests::tier5_two: test")
    print("")
    print("1 test, 0 benchmarks")
elif args[0] == "test" and "fb-core-wwr" in args:
    artifact("/t/deps/fb_core_wwr-0123abcd", "wwr#fb-core-wwr@0.1.0")
    print("     Running unittests src/lib.rs (/t/deps/fb_core_wwr-0123abcd)")
    if "--ignored" in args and "--skip" not in args:
        print("test runtime::stream::tests::syncs ... ok")
        print("test runtime::tests::tier5_two ... ok")
        print("test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured;"
              " 1 filtered out; finished in 3.25s")
    elif "--ignored" in args:
        print("test runtime::stream::tests::syncs ... ok")
        print("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured")
    else:
        print("test status::tests::names ... ok")
        print("test runtime::stream::tests::syncs ... ignored, tier 4: needs a GPU")
        print("test runtime::tests::tier5_two ... ignored, tier 5: needs two GPUs")
        print("test result: ok. 1 passed; 0 failed; 2 ignored; 0 measured")
    if leak := os.environ.get("FAKE_CARGO_TIER4_LEAK"):
        # A test binary prints its leak as it exits, after its cases: the
        # buffered lines above go out first.
        sys.stdout.flush()
        print(leak, file=sys.stderr)
    sys.exit(int(os.environ.get("FAKE_CARGO_TIER4_RC", "0")))
elif args[0] == "test":
    artifact("/t/deps/fb_core-0123abcd", "host#fb-core@0.1.0")
    artifact("/t/deps/empty-89abcdef", "host#fb-core@0.1.0")
    print("     Running unittests src/lib.rs (/t/deps/fb_core-0123abcd)")
    if record:
        for case in ("a", "b", "c"):
            print(f"test tests::{case} ... ok")
        print("test tests::slow ... ignored")
    print("test result: ok. 3 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out")
    print("     Running tests/empty.rs (/t/deps/empty-89abcdef)")
    print("test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out")
    print("   Doc-tests fb_core")
    if record:
        print("test core/host/src/log.rs - Log (line 3) ... ok")
        print("test core/host/src/log.rs - Log (line 9) ... ok")
    print("test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out")
    sys.exit(int(os.environ.get("FAKE_CARGO_TEST_RC", "0")))
"""


@pytest.fixture
def fake_cargo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The stand-in cargo first on PATH; returns its argument log."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    cargo = bindir / "cargo"
    cargo.write_text(f"#!{sys.executable}\n{_FAKE_CARGO}")
    cargo.chmod(0o755)
    calls = tmp_path / "cargo-calls.log"
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CARGO_LOG", str(calls))
    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc1234", ""))
    return calls


def test_link_free_crates_leave_out_a_linking_graph(fake_cargo: Path) -> None:
    assert gates.link_free_crates() == ["fb-core"]
    trees = [c for c in fake_cargo.read_text().splitlines() if c.startswith("tree")]
    # One query per member, with its default features.
    assert len(trees) == 2
    assert not any("--no-default-features" in c for c in trees)
    assert all("-e normal,dev,build" in c for c in trees)


def test_cargo_counts() -> None:
    lines = [
        "     Running unittests src/lib.rs (/t/debug/deps/fb_molecule-0123abcd)",
        "test result: ok. 14 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out",
        "     Running tests/xyz.rs (/t/debug/deps/xyz-4567)",
        "test result: FAILED. 6 passed; 1 failed; 0 ignored; 0 measured",
        "     Running tests/threads.rs (/t/debug/deps/threads-89ab)",
        "threads: ok",
        "   Doc-tests fb_molecule",
        "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        "     Running tests/last.rs (/t/debug/deps/last-cdef)",
    ]
    rows, totals = gates.cargo_counts(lines)
    assert rows == [
        "fb_molecule unittests src/lib.rs: 14 passed, 0 failed, 1 ignored",
        "xyz tests/xyz.rs: 6 passed, 1 failed, 0 ignored",
        "threads tests/threads.rs: no libtest counts (harness = false, or died)",
        "last tests/last.rs: no libtest counts (harness = false, or died)",
    ]
    assert totals == (20, 1, 1)


def _push(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, files: list[str], rc: int = 0
) -> tuple[int, list[tuple]]:
    """The push gate over `files`, tier 4 stubbed: its status, and each
    tier 4 call's (preset, files)."""
    monkeypatch.setattr(gates, "changed_files", lambda _env: files)
    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc1234", ""))

    def other(*_a, **_k):
        raise AssertionError("the push gate runs tier 4 alone")

    monkeypatch.setattr(gates, "cargo_half", other)
    monkeypatch.setattr(gates, "python_half", other)
    calls: list[tuple] = []
    monkeypatch.setattr(
        gates,
        "cargo_tier4",
        lambda tag, cfg, preset, f, jobs, log, _options: (
            calls.append((preset, f)) or gates.Tier4Result(rc)
        ),
    )
    status = gates.cmd_push(
        gates.parse(["push"]),
        {
            "SLOW_TIER_REPORTS": str(tmp_path / "reports"),
            "BUILD_JOBS": "4",
            "CMAKE_PRESET": "hip",
        },
    )
    return status, calls


def test_push_runs_tier4_alone_and_names_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Tiers 1 to 3 and pytest are CI's; the push gate is tier 4,
    over the pushed range, on the preset's card."""
    files = ["core/host/src/log.rs", "tool.py"]
    assert _push(monkeypatch, tmp_path, files) == (0, [("hip", files)])
    out = capsys.readouterr().out
    assert "-> tier 4: yes (core/host/src/log.rs)" in out
    assert "test.py push PASS  rev=abc1234  ran=tier4  preset=hip" in out


def test_a_failing_tier4_fails_the_push_and_is_named(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _push(monkeypatch, tmp_path, ["Cargo.toml"], rc=101)[0] == 101
    err = capsys.readouterr().err
    assert "test.py push FAIL(rc=101)  failed=tier4  rev=abc1234  ran=tier4" in err


def test_a_python_only_push_runs_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Its pytest is CI's `test` job's: the push runs nothing heavy, and
    resolves no card."""
    monkeypatch.setattr(gates, "auto_preset", lambda: pytest.fail("no card"))
    assert _push(monkeypatch, tmp_path, ["tools/emit/x.py"]) == (0, [])
    out = capsys.readouterr().out
    assert "-> tier 4: no (no workspace path changed)" in out
    assert "test.py push PASS  rev=abc1234  ran=none" in out
    assert "preset=" not in out


def _link_free(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> int:
    monkeypatch.delenv("FREE_BREAKFAST_FAST_TESTS", raising=False)
    monkeypatch.setattr(gates, "LINK_FREE_LOG", tmp_path / "link-free.log")
    return gates.cmd_link_free()


def test_link_free_runs_tiers_1_to_3_and_prints_its_counts(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _link_free(monkeypatch, tmp_path) == 0
    out = capsys.readouterr().out
    assert "fb_core unittests src/lib.rs: 3 passed, 0 failed, 1 ignored" in out
    assert "doc-tests fb_core: 2 passed, 0 failed, 0 ignored" in out
    assert "empty" not in out
    assert "cargo test: 5 passed, 0 failed, 1 ignored" in out
    assert "test.py link-free PASS" in out
    calls = fake_cargo.read_text().splitlines()
    test = _run(calls)
    assert test == "test --locked --no-fail-fast -p fb-core"
    # The slow cases return at once, whatever the caller's shell exported.
    assert "slow cases skipped (FREE_BREAKFAST_FAST_TESTS=1)" in out
    assert Path(f"{fake_cargo}.fast").read_text() == "1\n"
    # Documented once, over every member, the ones that link included.
    docs = [c for c in calls if c.startswith("doc")]
    assert docs == ["doc --locked --workspace --no-deps"]
    # The whole output is in the log CI prints on a failure.
    assert "test result: ok. 3 passed" in (tmp_path / "link-free.log").read_text()


def test_link_free_counts_through_ci_colour_and_fails_on_zero(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CI's toolchain action exports CARGO_TERM_COLOR=always, which
    hides every `Running` line from the counts: 0 passed,
    and PASS. The gate runs cargo uncoloured, and a run counting no case
    fails."""
    monkeypatch.setenv("CARGO_TERM_COLOR", "always")
    monkeypatch.setenv("FAKE_CARGO_COLOUR", "1")
    assert _link_free(monkeypatch, tmp_path) == 0
    assert "cargo test: 5 passed, 0 failed, 1 ignored" in capsys.readouterr().out
    # Output the gate cannot read is a failure, never a green nothing.
    monkeypatch.setattr(gates, "cargo_counts", lambda lines: ([], gates.Counts()))
    assert _link_free(monkeypatch, tmp_path) == 1
    assert "counted no case" in capsys.readouterr().err


def test_a_failing_link_free_fails_and_is_named(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("FAKE_CARGO_TEST_RC", "101")
    assert _link_free(monkeypatch, tmp_path) == 101
    captured = capsys.readouterr()
    assert "cargo half FAILED: cargo test exited 101" in captured.err
    assert "test.py link-free FAIL(rc=101)" in captured.out
    # Nothing documented after a failed test step.
    assert not any(c.startswith("doc") for c in fake_cargo.read_text().splitlines())


def test_link_free_skips_without_cargo_but_not_under_ci(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real = gates.shutil.which
    monkeypatch.setattr(
        gates.shutil, "which", lambda n, *a, **k: None if n == "cargo" else real(n)
    )
    monkeypatch.delenv("CI", raising=False)
    assert _link_free(monkeypatch, tmp_path) == 0
    assert "skipping the cargo half" in capsys.readouterr().out
    # A CI job that installed no toolchain is red, never a green no-op.
    monkeypatch.setenv("CI", "true")
    assert _link_free(monkeypatch, tmp_path) == 1
    assert "cargo not found under CI" in capsys.readouterr().err


def test_tier4_skips_without_cargo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real = gates.shutil.which
    monkeypatch.setattr(
        gates.shutil, "which", lambda n, *a, **k: None if n == "cargo" else real(n)
    )
    rc = gates.cargo_tier4("push", _HIP, "hip", None, "4", tmp_path / "l").rc
    assert rc == 0
    assert "skipping tier 4" in capsys.readouterr().out


# --- which check lives where -------------------------------------------

# The commit hook's checks: each a seconds-long mirror of CI's `lint` job, or a
# check CI does not run (whitespace and the file-shape hooks), never a build.
# docs/testing.md "Gates" names them.
# Each commit hook, and what CI's `lint` job runs as its one enforcing home.
_COMMIT_HOOKS = {
    "ruff-check": "ruff check",
    "shellcheck": "pre-commit run shellcheck --all-files",
    "format": "format.sh --check",
    "cmake-lint": "cmake-lint",
    "cargo-fmt": "devtools/test.py cargo-lint\n",
    "int-types": "check-int-types",
    "shared-mem": "check-shared-mem",
    "ceil-div": "check-ceil-div",
    "kernel-style": "check-kernel-style",
}
# pre-commit's own file-shape hooks: their manifest names their stages, so
# each is pinned to the commit by hand, and `lint` runs each by its id over
# every tracked file.
_FILE_SHAPE_HOOKS = (
    "trailing-whitespace",
    "end-of-file-fixer",
    "check-yaml",
    "check-toml",
    "check-merge-conflict",
    "check-added-large-files",
)


def _hooks() -> list[tuple[str, str]]:
    """(id, the hook's whole block) for each hook of .pre-commit-config.yaml."""
    text = (_ROOT / ".pre-commit-config.yaml").read_text()
    blocks = text.split("      - id: ")[1:]
    return [(b.split("\n", 1)[0].strip(), b) for b in blocks]


def _ci_job(name: str) -> str:
    text = (_ROOT / ".github" / "workflows" / "ci.yml").read_text()
    return text.split(f"\n  {name}:\n", 1)[1].split("\n  slow:\n", 1)[0]


def test_the_commit_hook_holds_only_mirrors() -> None:
    """Every commit-time hook is a mirror of a check CI's `lint` job runs
    over the tree, the file-shape hooks among them; the one
    push-time hook is test.py push. Clippy and every other build left the
    commit hook: CI's cargo-lint holds it."""
    hooks = _hooks()
    # A hook without `stages:` would otherwise run at push too.
    config = (_ROOT / ".pre-commit-config.yaml").read_text()
    assert "\ndefault_stages: [pre-commit]\n" in config
    # A hook whose manifest names its own stages is pinned by hand.
    for hook, block in hooks:
        if hook in _FILE_SHAPE_HOOKS:
            assert "        stages: [pre-commit]\n" in block, hook
    stage = "\n        stages: [pre-push]"
    commit = [(h, b) for h, b in hooks if stage not in b]
    push = [h for h, b in hooks if stage in b]
    assert sorted(h for h, _ in commit) == sorted([*_COMMIT_HOOKS, *_FILE_SHAPE_HOOKS])
    assert push == ["test-push"]
    entries = dict(commit)
    assert "entry: devtools/test.py cargo-lint --fmt-only" in entries["cargo-fmt"]
    lint = _ci_job("lint")
    for hook, check in _COMMIT_HOOKS.items():
        assert check in lint, hook
    # The table that names the mirrors lists the commit hook's.
    gates_md = (_ROOT / "docs" / "testing.md").read_text().split("\n## Gates\n")[1]
    assert "`cargo-lint --fmt-only`" in gates_md.split("\n## ")[0]


def test_ci_lint_runs_the_file_shape_hooks_over_every_file() -> None:
    """The file-shape hooks' one enforcing home is CI's `lint`:
    each by its id over every tracked file, a failure of any failing the
    step after all have run; the large-file hook checks every file it is
    given, not only those git sees as added, or over a tree with nothing
    staged it would check nothing."""
    step = _ci_job("lint").split("name: file shape\n", 1)[1].split("\n      - ", 1)[0]
    for hook in _FILE_SHAPE_HOOKS:
        assert hook in step, hook
    assert 'uv run pre-commit run "$hook" --all-files' in step
    assert 'exit "${status:-0}"' in step
    large = dict(_hooks())["check-added-large-files"]
    assert "args: [--maxkb=3072, --enforce-all]" in large


def test_ci_runs_the_slow_pytest_tier_by_hand_alone() -> None:
    """The slow pytest tier's home is the nightly on the box: CI
    has no schedule, and its `slow` job runs on a manual dispatch alone."""
    text = (_ROOT / ".github" / "workflows" / "ci.yml").read_text()
    on = text.split("\non:\n", 1)[1].split("\n\n", 1)[0]
    keys = [x.strip() for x in on.splitlines() if not x.lstrip().startswith("#")]
    assert "schedule:" not in keys and not any("cron" in k for k in keys)
    assert "  workflow_dispatch:" in on
    slow = text.split("\n  slow:\n", 1)[1]
    assert "    if: github.event_name == 'workflow_dispatch'\n" in slow
    assert "run: uv run pytest -m slow" in slow


def test_ci_runs_tiers_1_to_3() -> None:
    """CI's `link-free` job is tiers 1 to 3's one home, on lint's toolchain."""
    job = _ci_job("link-free")
    assert "run: devtools/test.py link-free" in job
    assert "submodules: recursive" in job
    toolchain = 'toolchain: "'
    assert job.split(toolchain)[1][:10] == _ci_job("lint").split(toolchain)[1][:10]
    text = (_ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "`lint`, `link-free` and `test` are REQUIRED" in " ".join(text.split())


def test_ci_tests_on_one_python() -> None:
    """CI's `test` job has no matrix, so its check is named `test`, the
    name the `main` ruleset requires, and it runs on one named Python."""
    job = _ci_job("test")
    keys = [x.strip() for x in job.splitlines() if not x.lstrip().startswith("#")]
    assert "strategy:" not in keys and "matrix:" not in keys
    assert job.count("python-version: ") == 1
    assert '          python-version: "3.12"\n' in job


def test_every_workflow_installs_the_images_rust_version() -> None:
    """A workflow's `toolchain:` is docker/Dockerfile.base's `RUST_VERSION`:
    changing either alone fails here, not as a clippy the container lacks."""
    base = (_ROOT / "docker" / "Dockerfile.base").read_text()
    (image,) = re.findall(r"^ARG RUST_VERSION=(\S+)$", base, re.MULTILINE)
    pins = {
        (path.name, pin)
        for path in sorted((_ROOT / ".github" / "workflows").glob("*.y*ml"))
        for pin in re.findall(r"^\s*toolchain:\s*(.*)$", path.read_text(), re.MULTILINE)
    }
    # lint and link-free in ci.yml, and the rustdoc site's build.
    assert {name for name, _ in pins} == {"ci.yml", "docs.yml"}
    assert pins == {("ci.yml", f'"{image}"'), ("docs.yml", f'"{image}"')}


def test_ci_syncs_the_numeric_group_and_each_skip_names_its_group() -> None:
    """A pytest case's group decides its home: CI's pytest jobs sync
    `numeric` (numpy alone), so a numpy case runs on every PR; `tools`
    includes it, and a case needing PySCF names `tools`, the
    nightly's."""
    text = (_ROOT / ".github" / "workflows" / "ci.yml").read_text()
    sync = "run: uv sync --frozen --group numeric\n"
    assert sync in _ci_job("test")
    assert sync in text.split("\n  slow:\n", 1)[1]
    groups = tomllib.loads((_ROOT / "pyproject.toml").read_text())["dependency-groups"]
    assert groups["numeric"] == ["numpy>=2.0"]
    assert {"include-group": "numeric"} in groups["tools"]
    skip = re.compile(r'importorskip\(\s*"(\w+)",\s*reason="needs the `(\w+)`')
    seen = set()
    for path in sorted((_ROOT / "tests" / "pytest").glob("test_*.py")):
        for module, group in skip.findall(path.read_text()):
            want = "numeric" if module == "numpy" else "tools"
            assert group == want, f"{path.name}: {module} names `{group}`"
            seen.add(module)
    assert "numpy" in seen


# --- the cargo half's tier 4 -------------------------------------------------


def _package(name: str, path: str, links: str | None = None) -> dict:
    return {
        "name": name,
        "id": name,
        "links": links,
        "manifest_path": f"/ws/{path}/Cargo.toml",
    }


# A workspace shaped like the tree's: log below wwr; arena and thread_pool on
# wwr; planner on both; pipeline-config on planner; recipes and
# integrals-sys on wwr-sys, with wwr a dev-dependency; molecule on log alone.
_META = {
    "workspace_root": "/ws",
    "workspace_members": [
        "fb-core",
        "fb-core-wwr",
        "fb-core-arena",
        "fb-core-thread-pool",
        "fb-core-planner",
        "fb-pipeline-config",
        "fb-steps",
        "fb-recipes",
        "fb-integrals-sys",
        "fb-molecule",
        "fb-doc-check",
        "fb-device-check",
    ],
    "packages": [
        _package("fb-core", "core/host"),
        _package("fb-core-wwr", "core/wwr"),
        _package("fb-core-arena", "core/arena"),
        _package("fb-core-thread-pool", "core/thread_pool"),
        _package("fb-core-planner", "core/planner"),
        _package("fb-pipeline-config", "pipeline/config"),
        _package("fb-steps", "steps"),
        _package("fb-recipes", "recipes/gpu", "fb_recipes_kernels"),
        _package("fb-integrals-sys", "integrals/sys", "fb_integrals_kernels"),
        _package("fb-molecule", "molecule"),
        _package("fb-doc-check", "doc_check"),
        _package("fb-device-check", "device_check"),
        _package("wwr-sys", "deps/wwr-sys", "wwr_capi"),
    ],
    "resolve": {
        "nodes": [
            {"id": node, "deps": [{"pkg": d} for d in deps]}
            for node, deps in {
                "fb-core": [],
                "fb-core-wwr": ["fb-core", "wwr-sys"],
                "fb-core-arena": ["fb-core-wwr", "wwr-sys"],
                "fb-core-thread-pool": ["fb-core-wwr", "fb-core"],
                "fb-core-planner": ["fb-core-arena", "fb-core-thread-pool"],
                "fb-pipeline-config": ["fb-core-planner"],
                "fb-steps": ["fb-core", "fb-recipes"],
                "fb-recipes": ["wwr-sys", "fb-core-wwr"],
                "fb-integrals-sys": ["wwr-sys", "fb-core-wwr"],
                "fb-molecule": ["fb-core"],
                "fb-doc-check": [],
                "fb-device-check": [],
                "wwr-sys": [],
            }.items()
        ]
    },
}
_LINKING = {
    "fb-core-wwr",
    "fb-core-arena",
    "fb-core-thread-pool",
    "fb-core-planner",
    "fb-pipeline-config",
    "fb-steps",
    "fb-recipes",
    "fb-integrals-sys",
}


@pytest.mark.parametrize(
    "files, expected",
    [
        # One crate's diff: that crate and its reverse dependents, no others.
        (
            ["core/arena/src/block.rs"],
            {"fb-core-arena", "fb-core-planner", "fb-pipeline-config"},
        ),
        (
            ["core/planner/tests/planner_device.rs"],
            {"fb-core-planner", "fb-pipeline-config"},
        ),
        (
            ["core/thread_pool/Cargo.toml"],
            {"fb-core-thread-pool", "fb-core-planner", "fb-pipeline-config"},
        ),
        # A dev-dependent counts: the -sys crates' tests use wwr.
        (["core/wwr/src/runtime.rs"], _LINKING),
        (["integrals/sys/src/lib.rs"], {"fb-integrals-sys"}),
        # Through a link-free crate: log has no tier 4 of its own.
        (["core/host/src/log.rs"], _LINKING),
        (["molecule/src/lib.rs"], set()),
        # The path rules: kernels are their module's -sys crate's, and so
        # its reverse dependents' (no library links another); docs and the
        # bindings generator are tier-3 crates'; the examples are the
        # crate's that runs them.
        (["recipes/kernels/merge_sort.cu"], {"fb-recipes", "fb-steps"}),
        (["integrals/kernels/mmd/mmd.h"], {"fb-integrals-sys"}),
        (["docs/testing.md", "README.md"], set()),
        (["devtools/rust-bindings.py"], set()),
        (["examples/overlap.toml"], {"fb-steps"}),
        # A file in no crate and no rule, or no diff at all: everything.
        (["Cargo.lock"], _LINKING),
        (["capi_dir.rs"], _LINKING),
        # The lint configuration changes no test binary: cargo-lint, CI's,
        # is its gate (test_push_selection.py has the lock and the data).
        (["clippy.toml"], set()),
        (["Cargo.toml"], _LINKING),
        (None, _LINKING),
        # No workspace path.
        (["src/core/log/log.cppm", "devtools/test.py"], set()),
    ],
)
def test_tier4_selects_a_crate_and_its_reverse_dependents(
    files: list[str] | None, expected: set[str]
) -> None:
    assert gates.affected_crates(files, _META) & _LINKING == expected


def test_cargo_skips_lists_each_ignored_case_with_its_reason() -> None:
    lines = [
        "     Running unittests src/lib.rs (/t/debug/deps/fb_core_wwr-0123abcd)",
        "test status::tests::names ... ok",
        "test runtime::stream::tests::syncs ... ignored, tier 4: needs a GPU",
        "test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured",
        "     Running tests/arena_block.rs (/t/debug/deps/arena_block-4567)",
        "test child_entry ... ignored",
        "   Doc-tests fb_core_arena",
        "test core/arena/src/lib.rs - (line 9) ... ignored, tier 4: needs a GPU",
    ]
    assert gates.cargo_skips(lines) == [
        "fb_core_wwr unittests src/lib.rs: runtime::stream::tests::syncs"
        " -- tier 4: needs a GPU",
        "arena_block tests/arena_block.rs: child_entry -- no reason given",
        "doc-tests fb_core_arena: core/arena/src/lib.rs - (line 9)"
        " -- tier 4: needs a GPU",
    ]


def test_a_folded_binary_names_each_case_by_its_former_file() -> None:
    # fb-steps' cases, a module per former file in one binary
    # (docs/testing.md, "Running on a card: the process model"): the
    # binary is the directory, and each case keeps its file as its module.
    lines = [
        "     Running tests/device/main.rs (/t/debug/deps/device-4567abcd)",
        "test hessian_device::pyscf ... ok <3.500s>",
        "test hessian_device::fd ... ignored, tier 4: needs a GPU",
        "test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured;"
        " 0 filtered out; finished in 3.60s",
    ]
    assert gates.cargo_skips(lines) == [
        "device tests/device/main.rs: hessian_device::fd -- tier 4: needs a GPU"
    ]
    assert gates.cargo_binary_seconds(lines) == [("device tests/device/main.rs", 3.6)]
    case = gates.cargo_cases(lines)[0]
    assert case["name"].endswith("tests/device/main.rs::hessian_device::pyscf")
    assert case["seconds"] == 3.5


def _run(calls: list[str], at: int = 0) -> str:
    """Tier 4's host run's cargo call, or at 1 its device run's: the first
    and the second `test` call that is no build."""
    return [c for c in calls if c.startswith("test") and "--no-run" not in c][at]


class _HeldCard:
    def __init__(self, backend: str, cfg: dict[str, str]) -> None:
        _HeldCard.backend = backend

    def __enter__(self) -> _HeldCard:
        return self

    def __exit__(self, *exc: object) -> None:
        pass


def _tier4(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    devices: int,
    cfg: dict[str, str] | None = None,
) -> tuple[int, list[str]]:
    """cargo_tier4 over the fake workspace, with a stand-in cmake, card and
    probe; (status, the cargo calls)."""
    bindir = Path(os.environ["PATH"].split(os.pathsep)[0])
    cmake = bindir / "cmake"
    cmake.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(0)\n")
    cmake.chmod(0o755)
    monkeypatch.setattr(gates, "toolchain_unavailable", lambda: None)
    monkeypatch.setattr(gates, "Card", _HeldCard)
    seen = f"{devices} device(s) visible" if devices else "no device visible: why"
    monkeypatch.setattr(gates, "device_probe", lambda _build: (devices, seen))
    cfg = {"GPU_HIP_PRESETS": "hip", **(cfg or {})}
    rc = gates.cargo_tier4(
        "push", cfg, "hip", ["core/wwr/src/lib.rs"], "4", tmp_path / "t4.log"
    ).rc
    assert _HeldCard.backend == "hip"
    return rc, list(Path(os.environ["FAKE_CARGO_LOG"]).read_text().splitlines())


@pytest.mark.parametrize(
    "wrapper, stub, expected",
    [
        ("fake-wrapper", True, "fake-wrapper"),
        ("no-such-wrapper", False, ""),
        ("", False, ""),
    ],
)
def test_tier4_builds_through_the_wrapper_and_names_its_target_dir_by_flag(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wrapper: str,
    stub: bool,
    expected: str,
) -> None:
    """config.sh's RUSTC_WRAPPER reaches every cargo call of tier 4 when
    it is on PATH, and cargo's no-wrapper "" when it is not or is empty;
    the target directory is --target-dir, and a CARGO_TARGET_DIR in the
    caller's environment is dropped: sccache keys a compile on every
    CARGO_* variable, so a worktree's path there misses every other
    worktree's entries (docs/build.md, "Build and test")."""
    if stub:
        exe = fake_cargo.parent / "bin" / wrapper
        exe.write_text('#!/bin/sh\nexec "$@"\n')
        exe.chmod(0o755)
    monkeypatch.setenv("CARGO_TARGET_DIR", "/elsewhere")
    rc, calls = _tier4(monkeypatch, tmp_path, 0, {"RUSTC_WRAPPER": wrapper})
    assert rc == 0
    envs = Path(f"{fake_cargo}.env").read_text().splitlines()
    target = "--target-dir target/hip"
    built = [
        (c, e)
        for c, e in zip(calls, envs, strict=True)
        if c.split()[0] in ("clippy", "doc", "test")
    ]
    assert {c.split()[0] for c, _ in built} == {"test"}
    for call, env in built:
        assert target in call
        assert env.split(" ") == ["unset", expected]


def test_tier4_without_a_device_lists_every_device_case_as_skipped(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc, calls = _tier4(monkeypatch, tmp_path, devices=0)
    assert rc == 0
    out = capsys.readouterr().out
    test = _run(calls)
    assert (
        test == "test --locked -j 4 --target-dir target/hip --no-fail-fast "
        "-p fb-core-wwr"
    )
    # No clippy and no rustdoc: they are CI's.
    assert not [c for c in calls if c.startswith(("clippy", "doc"))]
    assert "tier 4 clippy" not in out
    assert "tier 4 rustdoc" not in out
    # The test binaries built, before the card, so the run's seconds are
    # the run's.
    build = "test --locked -j 4 --target-dir target/hip --no-run -p fb-core-wwr"
    assert calls.index(build) < calls.index(test)
    assert "tier 4 build: ok" in out
    assert re.search(r"tier 4: ok \(0s run, \d+s build\)", out)
    assert "tier 4: 1 passed, 0 failed, 2 ignored" in out
    assert "tier 4 skipped 2 case(s) (no device visible: why):" in out
    assert (
        "skipped fb_core_wwr unittests src/lib.rs: runtime::stream::tests::syncs"
        " -- tier 4: needs a GPU" in out
    )
    assert (
        "skipped fb_core_wwr unittests src/lib.rs: runtime::tests::tier5_two"
        " -- tier 5: needs two GPUs" in out
    )


def test_tier4_with_one_device_skips_the_tier5_cases_and_names_them(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc, calls = _tier4(monkeypatch, tmp_path, devices=1)
    assert rc == 0
    out = capsys.readouterr().out
    assert _run(calls, 1).endswith("-- --test-threads=1 --ignored --skip tier5_")
    assert (
        "test --locked -j 4 --target-dir target/hip "
        "-p fb-core-wwr -- --list --ignored tier5_" in calls
    )
    assert "tier 4: 2 passed, 0 failed, 0 ignored" in out
    assert "tier 4 skipped 1 case(s) (1 device(s) visible):" in out
    assert (
        "skipped fb_core_wwr unittests src/lib.rs: runtime::tests::tier5_two"
        " -- tier 5: needs two GPUs, one visible" in out
    )


def test_tier4_with_two_devices_runs_them_and_skips_none(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("FREE_BREAKFAST_FAST_TESTS", raising=False)
    rc, calls = _tier4(monkeypatch, tmp_path, devices=2)
    assert rc == 0
    out = capsys.readouterr().out
    assert _run(calls, 1).endswith("-- --test-threads=1 --ignored")
    assert not any("--list" in c for c in calls)
    assert "tier 4: 3 passed, 0 failed, 0 ignored" in out
    assert "tier 4 skipped: none" in out
    # Tier 4 is fast too: --ignored runs the device cases, not the slow ones.
    assert Path(f"{fake_cargo}.fast").read_text() == "1\n1\n"


def test_a_failing_tier4_fails_and_is_named(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("FAKE_CARGO_TIER4_RC", "101")
    rc, _ = _tier4(monkeypatch, tmp_path, devices=1)
    assert rc == 101
    assert "tier 4 FAILED: cargo test exited 101" in capsys.readouterr().err


def test_a_binary_that_leaks_at_exit_is_named_with_its_leak(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A test binary whose cases all passed and that exits holding device
    bytes fails with no failed case: tier 4 prints its `leak:` line with
    the binary's name (docs/testing.md, "Reading a gate's run")."""
    leak = "leak: device 0 holds 12345 budget bytes at exit"
    monkeypatch.setenv("FAKE_CARGO_TIER4_RC", "101")
    monkeypatch.setenv("FAKE_CARGO_TIER4_LEAK", leak)
    rc, _ = _tier4(monkeypatch, tmp_path, devices=1)
    assert rc == 101
    err = capsys.readouterr().err
    assert (
        "push:   leak fb_core_wwr unittests src/lib.rs: device 0 holds 12345"
        " budget bytes at exit" in err
    )
    assert "push:   failed " not in err


def test_cargo_leaks_names_each_leak_by_its_binary() -> None:
    lines = [
        "     Running unittests src/lib.rs (/t/debug/deps/fb_core_gpu-0123abcd)",
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured",
        "leak: device 0 holds 4096 budget bytes at exit",
        "leak: device 1 holds 8 budget bytes at exit",
        "     Running tests/device/main.rs (/t/debug/deps/device-4567)",
        # Not the check's line: a case's own output, LSan's suppressions.
        "leak:wwr_malloc",
        "a leak: device 0 holds 1 budget bytes at exit",
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured",
    ]
    assert gates.cargo_leaks(lines) == [
        "fb_core_gpu unittests src/lib.rs: device 0 holds 4096 budget bytes at exit",
        "fb_core_gpu unittests src/lib.rs: device 1 holds 8 budget bytes at exit",
    ]


def test_a_run_past_the_budget_is_warned_of_naming_the_slowest_binaries(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The push gate's budget: a run past it passes, with a warning
    that names the budget and each binary's time from libtest."""
    monkeypatch.setattr(gates, "TIER4_BUDGET", -1)
    rc, _ = _tier4(monkeypatch, tmp_path, devices=2)
    assert rc == 0
    err = capsys.readouterr().err
    assert re.search(
        r"WARNING tier 4: the test run took \d+s, past the push gate's -1 s budget",
        err,
    )
    assert "    3.2s  fb_core_wwr unittests src/lib.rs" in err
    assert "WARNING tier 4" in (tmp_path / "t4.log").read_text()


def test_a_run_within_the_budget_says_nothing_of_it(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc, _ = _tier4(monkeypatch, tmp_path, devices=2)
    assert rc == 0
    assert "WARNING" not in capsys.readouterr().err


def test_tier4_with_stats_records_its_build_and_run(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With `stats`, tier 4 records its cargo calls, times its build
    with --timings, and hands back a record's `build` and `tier4`; the
    per-build timing report is read and removed."""
    _tier4(monkeypatch, tmp_path, devices=2)  # installs the stand-ins
    fake_cargo.write_text("")
    report = tmp_path / "cargo-timings" / "cargo-timing-20261211T0000Z-ab.html"
    report.parent.mkdir()
    report.write_text(
        "<script>\nconst UNIT_DATA = [\n"
        '{"name": "fb-core-wwr", "duration": 2.5},'
        ' {"name": "fb-core-wwr", "duration": 1.25},'
        ' {"name": "wwr-sys", "duration": 0.5}\n];\nconst CONCURRENCY_DATA = [];\n'
    )
    monkeypatch.setenv("FAKE_CARGO_TIMING", str(report))
    files = ["README.md", "core/wwr/src/lib.rs"]
    result = gates.cargo_tier4(
        "push",
        {"GPU_HIP_PRESETS": "hip"},
        "hip",
        files,
        "4",
        tmp_path / "s.log",
        gates.Tier4Options(stats=True),
    )
    rc, stats = result.rc, result.stats
    assert rc == 0
    calls = fake_cargo.read_text().splitlines()
    flag = "--target-dir target/hip --message-format=json-render-diagnostics"
    assert f"test --locked -j 4 {flag} --timings --no-run -p fb-core-wwr" in calls
    run = "test --locked -j 4 --target-dir target/hip --no-fail-fast"
    run += " --message-format=json-render-diagnostics"
    assert _run(calls) == f"{run} -p fb-core-wwr"
    assert _run(calls, 1).startswith(f"{run} -p fb-core-wwr --")
    build = stats["build"]
    assert list(build) == list(gates.load_metrics().BUILD_FIELDS)
    assert build["mode"] == "incremental"
    assert (build["compiled"], build["fresh"]) == (1, 1)
    assert build["crates"] == {"fb-core-wwr": 3.75, "wwr-sys": 0.5}
    assert not report.exists()
    tier4 = stats["tier4"]
    assert tier4["crates"] == ["fb-core-wwr"]
    assert tier4["path"] == "README.md"
    assert tier4["binaries"] == [
        {
            "binary": "cargo fb-core-wwr src/lib.rs",
            "package": "fb-core-wwr",
            "cases": 3,
            "seconds": 3.25,
        }
    ]
    assert tier4["skipped"] == []


def test_cargo_binary_seconds_reads_libtests_finished_line() -> None:
    lines = [
        "     Running unittests src/lib.rs (/t/debug/deps/fb_scf-0123abcd)",
        "test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured;"
        " 0 filtered out; finished in 0.50s",
        "     Running tests/chain_device.rs (/t/debug/deps/chain_device-4567)",
        "test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured;"
        " 0 filtered out; finished in 41.07s",
        "     Running tests/threads.rs (/t/debug/deps/threads-89ab)",
        "threads: ok; finished in 9.00s",
    ]
    assert gates.cargo_binary_seconds(lines) == [
        ("chain_device tests/chain_device.rs", 41.07),
        ("fb_scf unittests src/lib.rs", 0.5),
    ]


def test_a_build_error_fails_tier4_before_the_card_and_the_tests(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("FAKE_CARGO_BUILD_RC", "101")
    _HeldCard.backend = None
    rc, calls = _tier4_untaken(monkeypatch, tmp_path)
    assert rc == 101
    captured = capsys.readouterr()
    assert "tier 4 build: FAILED, cargo test --no-run exited 101" in captured.out
    assert "cannot find value `x`" in captured.err
    assert [c for c in calls if c.startswith("test")] == [
        "test --locked -j 4 --target-dir target/hip --no-run -p fb-core-wwr"
    ]
    assert _HeldCard.backend is None


def _tier4_untaken(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[int, list[str]]:
    """cargo_tier4 over the fake workspace with stand-ins, for a failure
    before the card: (status, the cargo calls)."""
    bindir = Path(os.environ["PATH"].split(os.pathsep)[0])
    cmake = bindir / "cmake"
    cmake.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(0)\n")
    cmake.chmod(0o755)
    monkeypatch.setattr(gates, "toolchain_unavailable", lambda: None)
    monkeypatch.setattr(gates, "Card", _HeldCard)
    rc = gates.cargo_tier4(
        "push",
        {"GPU_HIP_PRESETS": "hip"},
        "hip",
        ["core/wwr/src/lib.rs"],
        "4",
        tmp_path / "t4.log",
    ).rc
    return rc, Path(os.environ["FAKE_CARGO_LOG"]).read_text().splitlines()


def test_tier4_refuses_under_the_doc_only_switch(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """FB_RUST_DOC_ONLY=1, CI's check-only switch, never reaches a gate on
    a card: under it no build script links, so tier 4 (the push gate's,
    pr's and the nightly's) refuses, exit 2, before it builds anything."""
    monkeypatch.setenv("FB_RUST_DOC_ONLY", "1")
    monkeypatch.setattr(gates, "toolchain_unavailable", lambda: None)
    monkeypatch.setattr(gates, "Card", _HeldCard)
    _HeldCard.backend = None
    rc = gates.cargo_tier4("push", _HIP, "hip", None, "4", tmp_path / "t4.log").rc
    assert rc == 2
    assert not fake_cargo.exists()
    assert _HeldCard.backend is None
    err = capsys.readouterr().err
    assert "tier 4 refused: FB_RUST_DOC_ONLY=1 is set" in err


def _cargo_envs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict]]:
    """Every cargo call's subcommand and environment, as subprocess.run
    and run_captured see them."""
    seen: list[tuple[str, dict]] = []
    real_run, real_captured = subprocess.run, gates.run_captured

    def run(cmd, *a, **kw):
        if cmd[0] == "cargo":
            seen.append((cmd[1], kw.get("env") or {}))
        return real_run(cmd, *a, **kw)

    def captured(cmd, env, *a):
        if cmd[0] == "cargo":
            seen.append((cmd[1], env or {}))
        return real_captured(cmd, env, *a)

    monkeypatch.setattr(gates.subprocess, "run", run)
    monkeypatch.setattr(gates, "run_captured", captured)
    return seen


def test_cargo_lint_lints_every_member_under_the_doc_only_switch(
    fake_cargo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cargo-lint's clippy covers the crates that link too: under
    FB_RUST_DOC_ONLY=1 their build scripts link nothing, and a check build
    never links, so CI's runner lints the whole workspace."""
    seen = _cargo_envs(monkeypatch)
    assert gates.cmd_cargo_lint() == 0
    calls = fake_cargo.read_text().splitlines()
    assert "clippy --locked --workspace --all-targets -- -D warnings" in calls
    assert [(c, e.get("FB_RUST_DOC_ONLY")) for c, e in seen] == [
        # The format's toolchain, asked for its rustfmt and then run.
        (f"+{gates.pinned_nightly()}", None),
        (f"+{gates.pinned_nightly()}", None),
        ("clippy", "1"),
    ]


def test_a_lint_error_fails_cargo_lint(
    fake_cargo: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_CARGO_CLIPPY_RC", "101")
    assert gates.cmd_cargo_lint() == 101


def test_link_free_documents_every_member_under_the_doc_only_switch(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """link-free's rustdoc covers the crates that link too, under
    FB_RUST_DOC_ONLY=1 and RUSTDOCFLAGS=-D warnings; its cargo test, which
    links, never runs under the switch."""
    seen = _cargo_envs(monkeypatch)
    assert _link_free(monkeypatch, tmp_path) == 0
    switch = {c: (e.get("FB_RUST_DOC_ONLY"), e.get("RUSTDOCFLAGS")) for c, e in seen}
    assert switch["doc"] == ("1", "-D warnings")
    assert switch["test"][0] is None


def test_a_rustdoc_error_fails_link_free(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A broken doc link fails link-free's rustdoc, which now documents the
    crates that link."""
    monkeypatch.setenv("FAKE_CARGO_DOC_RC", "101")
    assert _link_free(monkeypatch, tmp_path) == 101
    captured = capsys.readouterr()
    assert "cargo half FAILED: cargo doc exited 101" in captured.err
    assert "unresolved link to `Missing`" in captured.err


def test_tier4_runs_nothing_for_a_link_free_diff(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(gates, "toolchain_unavailable", lambda: None)
    monkeypatch.setattr(gates, "affected_crates", lambda *_a: {"fb-core"})
    rc = gates.cargo_tier4("push", _HIP, "hip", [], "4", tmp_path / "l").rc
    assert rc == 0
    assert "no affected crate links the library" in capsys.readouterr().out
    calls = fake_cargo.read_text().splitlines()
    assert not any(c.startswith(("test", "clippy")) for c in calls)


def test_tier4_skips_without_cmake(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(gates, "toolchain_unavailable", lambda: "cmake not found")
    rc = gates.cargo_tier4("push", _HIP, "hip", None, "4", tmp_path / "l").rc
    assert rc == 0
    assert "skipping tier 4" in capsys.readouterr().out


def test_every_cargo_call_of_the_gates_is_locked(
    fake_cargo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cargo.lock is tracked, and a manifest change that did not update
    it fails the gates: every cargo call tier 4, cargo-lint and link-free
    make passes --locked, but `cargo fmt`, which resolves nothing."""
    assert _tier4(monkeypatch, tmp_path, devices=1)[0] == 0
    assert gates.cmd_cargo_lint() == 0
    assert gates.cmd_cargo_lint(fmt_only=True) == 0
    assert _link_free(monkeypatch, tmp_path) == 0
    # The format check alone names a toolchain, `+<pin>`, before `fmt`.
    calls = [
        c.split()[c.startswith("+") :] for c in fake_cargo.read_text().splitlines()
    ]
    assert {c[0] for c in calls} == {"metadata", "tree", "clippy", "test", "doc", "fmt"}
    assert [c for c in calls if c[0] != "fmt" and c[1] != "--locked"] == []


_RUSTUP_PIN = "sed -n 's/^ARG RUST_NIGHTLY=//p' docker/Dockerfile.base"


def test_the_format_check_runs_on_the_weeklys_pinned_nightly(
    fake_cargo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """rustfmt.toml's import options are unstable, so the format is a
    nightly rustfmt's, and one toolchain's: cargo-lint's format command, the
    commit hook's (which is that command), format.sh's fix and CI's install
    all read docker/Dockerfile.base's ARG RUST_NIGHTLY, the constant the
    weekly's sanitizers run on, and none writes a date of its own."""
    monkeypatch.delenv("FB_RUST_NIGHTLY", raising=False)
    pin = gates.rust_nightly()
    assert pin
    assert pin.startswith("nightly-")
    check = ["cargo", f"+{pin}", "fmt", "--all", "--check"]
    assert gates.fmt_check_cmd() == check
    # The format is the checkout's: an image built before the date moved
    # does not answer with its own.
    monkeypatch.setenv("FB_RUST_NIGHTLY", "nightly-2000-01-01")
    assert gates.fmt_check_cmd() == check
    assert gates.cmd_cargo_lint(fmt_only=True) == 0
    assert fake_cargo.read_text().splitlines() == [
        f"+{pin} fmt --version",
        f"+{pin} fmt --all --check",
    ]
    entries = dict(_hooks())
    assert "entry: devtools/test.py cargo-lint --fmt-only" in entries["cargo-fmt"]
    fix = (_ROOT / "devtools" / "format.sh").read_text()
    assert f"RUST_PIN=$({_RUSTUP_PIN})" in fix
    assert '    cargo "+$RUST_PIN" fmt --all\n' in fix
    lint = _ci_job("lint").split("\n  link-free:\n")[0]
    assert f"pin=$({_RUSTUP_PIN})" in lint
    assert (
        '  rustup toolchain install "$pin" --profile minimal --component rustfmt\n'
        in lint
    )
    # The stable toolchain's rustfmt is no gate, so CI does not install it.
    assert "components: clippy\n" in lint
    image = (_ROOT / "docker" / "Dockerfile.base").read_text()
    assert "--profile minimal --component miri,rust-src,rustfmt" in image
    for name in (
        "devtools/test.py",
        "devtools/format.sh",
        ".pre-commit-config.yaml",
        ".github/workflows/ci.yml",
        "rustfmt.toml",
    ):
        assert pin not in (_ROOT / name).read_text(), name
    rustfmt = (_ROOT / "rustfmt.toml").read_text()
    assert '\ngroup_imports = "StdExternalCrate"\n' in rustfmt
    assert '\nimports_granularity = "Module"\n' in rustfmt
    # wwr-sys is a path dependency, which `cargo fmt --all` follows.
    assert '\nignore = ["deps"]\n' in rustfmt


def test_a_toolchain_without_rustfmt_fails_the_format_check_and_names_the_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An image built before the pinned nightly carried rustfmt has the
    toolchain and not the component: the hook fails there, it does not
    skip, and its line is the rustup command."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    cargo = bindir / "cargo"
    cargo.write_text(
        "#!/bin/sh\necho 'error: cargo-fmt is not installed' >&2\nexit 1\n"
    )
    cargo.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    pin = gates.pinned_nightly()
    assert gates.cmd_cargo_lint(fmt_only=True) == 1
    said = capsys.readouterr()
    assert (
        f"cargo-lint: rustfmt is not installed for the pinned toolchain {pin}: run"
        f" `rustup toolchain install {pin} --profile minimal --component rustfmt`"
    ) in said.out + said.err


def test_a_stale_lock_fails_the_cargo_half_and_says_so(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A Cargo.toml change committed without its lock: the first cargo call
    fails, and the gate names cargo's error line, not the help after it."""
    monkeypatch.setenv("FAKE_CARGO_STALE_LOCK", "1")
    assert _link_free(monkeypatch, tmp_path) == 1
    captured = capsys.readouterr()
    assert (
        "cannot list the link-free crates: cargo metadata exited 101: error:"
        " cannot update the lock file" in captured.err
    )
    assert "test.py link-free FAIL(rc=1)" in captured.out
    calls = fake_cargo.read_text().splitlines()
    assert not any(c.startswith(("test", "doc")) for c in calls)


# --- the nightly's cargo half ----------------------------------------


def test_nightly_cargo_runs_the_slow_cases_in_both_tiers(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Cleared whatever the caller's shell exported.
    monkeypatch.setenv("FREE_BREAKFAST_FAST_TESTS", "1")
    _tier4(monkeypatch, tmp_path, devices=2)  # installs the stand-ins
    fake_cargo.write_text("")
    Path(f"{fake_cargo}.fast").write_text("")
    capsys.readouterr()
    log = tmp_path / "night.log"
    night = gates.nightly_cargo("nightly", {"GPU_HIP_PRESETS": "hip"}, "hip", "4", log)
    assert night.rc == 0
    # Tier 3's 5 passed and 1 ignored, then tier 4's 3 passed.
    assert night.counts == (8, 0, 1)
    assert night.skips == []
    assert Path(f"{fake_cargo}.fast").read_text() == "unset\n" * 3
    calls = fake_cargo.read_text().splitlines()
    tests = [c for c in calls if c.startswith("test")]
    # Each recorded, so its cases reach the night's record.
    assert tests == [
        "test --locked -j 4 --no-fail-fast"
        " --message-format=json-render-diagnostics -p fb-core",
        # Every crate's tier 4, as `pr --all`, built before the card.
        "test --locked -j 4 --target-dir target/hip"
        " --message-format=json-render-diagnostics --timings --no-run -p fb-core-wwr",
        *(
            "test --locked -j 4 --target-dir target/hip --no-fail-fast"
            f" --message-format=json-render-diagnostics -p fb-core-wwr{run}"
            for run in ("", " -- --test-threads=1 --ignored")
        ),
    ]
    by_name = {c["name"]: (c["binary"], c["status"]) for c in night.cases}
    assert by_name == {
        "fb-core src/lib.rs::tests::a": ("cargo fb-core src/lib.rs", "pass"),
        "fb-core src/lib.rs::tests::b": ("cargo fb-core src/lib.rs", "pass"),
        "fb-core src/lib.rs::tests::c": ("cargo fb-core src/lib.rs", "pass"),
        "fb-core src/lib.rs::tests::slow": ("cargo fb-core src/lib.rs", "skip"),
        "fb_core doc-tests::core/host/src/log.rs - Log (line 3)": (
            "cargo fb_core doc-tests",
            "pass",
        ),
        "fb_core doc-tests::core/host/src/log.rs - Log (line 9)": (
            "cargo fb_core doc-tests",
            "pass",
        ),
        "fb-core-wwr src/lib.rs::status::tests::names": (
            "cargo fb-core-wwr src/lib.rs",
            "pass",
        ),
        "fb-core-wwr src/lib.rs::runtime::stream::tests::syncs": (
            "cargo fb-core-wwr src/lib.rs",
            "pass",
        ),
        "fb-core-wwr src/lib.rs::runtime::tests::tier5_two": (
            "cargo fb-core-wwr src/lib.rs",
            "pass",
        ),
    }
    # libtest times no case: no number a timing series could misread.
    assert all(c["seconds"] is None for c in night.cases)
    # Tier 4's build and test run, for the night's record.
    assert night.stats["build"]["compiled"] == 1
    assert night.stats["tier4"]["crates"] == ["fb-core-wwr"]
    assert night.stats["tier4"]["path"] is None
    assert not [c for c in calls if c.startswith("clippy")]
    out = capsys.readouterr().out
    assert out.count("slow cases run (no FREE_BREAKFAST_FAST_TESTS)") == 2
    assert "FREE_BREAKFAST_FAST_TESTS=1" not in out
    # The counts are in the night's log, not only on stdout.
    text = log.read_text()
    assert "nightly:   cargo test: 5 passed, 0 failed, 1 ignored" in text
    assert "nightly:   tier 4: 3 passed, 0 failed, 0 ignored" in text


def test_the_nightlys_cargo_half_builds_debug_as_testing_md_says(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The slow-case times are the debug record the push gate's bar
    guards, so no cargo call of the nightly's half picks another profile,
    and "What runs when" says so."""
    _tier4(monkeypatch, tmp_path, devices=2)  # installs the stand-ins
    fake_cargo.write_text("")
    night = gates.nightly_cargo(
        "nightly", {"GPU_HIP_PRESETS": "hip"}, "hip", "4", tmp_path / "night.log"
    )
    assert night.rc == 0
    calls = [c.split() for c in fake_cargo.read_text().splitlines()]
    assert {c[0] for c in calls} >= {"test", "doc"}
    assert [c for c in calls if {"--release", "--profile"} & set(c)] == []
    text = (_ROOT / "docs" / "testing.md").read_text()
    rule = text.split("**Debug and release are two runs", 1)[1].split("\n- **", 1)[0]
    assert "slow-case times are debug's" in " ".join(rule.split())
    assert "nightly builds release" not in text


def test_the_nightlys_cargo_tests_run_under_its_runner_and_sample_the_card(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With Peaks, both recorded cargo tests run each binary under
    case_runner.py, the tier-5 listing does not, and the cards are sampled
    while tier 4's tests run, and only then."""
    _tier4(monkeypatch, tmp_path, devices=1)  # installs the stand-ins
    # No rustc needed to name the runner's variable.
    monkeypatch.setattr(gates, "host_triple", lambda: "x86_64-unknown-linux-gnu")
    for suffix in ("", ".runner"):
        Path(f"{fake_cargo}{suffix}").write_text("")
    sampled = []

    class Metrics:
        @staticmethod
        def device_memory(backend: str) -> list[dict]:
            sampled.append(backend)
            used = 100 * len(sampled)
            return [{"index": 0, "name": "card", "used_mib": used, "total_mib": 999}]

    peaks = gates.Peaks("hip", tmp_path / "rss.jsonl", Metrics)
    night = gates.nightly_cargo(
        "nightly", {"GPU_HIP_PRESETS": "hip"}, "hip", "4", tmp_path / "n.log", peaks
    )
    assert night.rc == 0
    runners = Path(f"{fake_cargo}.runner").read_text().splitlines()
    runner = f"{sys.executable} {gates.CASE_RUNNER}"
    # Tier 3's test, tier 4's two, and tier 4's --list of the tier-5 cases.
    assert runners == [runner, runner, runner, "none"]
    assert sampled and set(sampled) == {"hip"}
    assert peaks.device() == [
        {"index": 0, "name": "card", "peak_mib": 100 * len(sampled), "total_mib": 999}
    ]


def test_the_nightly_logs_each_cards_memory_as_tier_4_takes_it(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Under the card lock and before tier 4's tests, the night's
    log has each card's used and free memory, so a plan refused on a
    contended card has the tenant's bytes beside it; a gate's run, with no
    Peaks, reads no card."""
    assert _tier4(monkeypatch, tmp_path, devices=1)[0] == 0
    assert "tier 4's start" not in (tmp_path / "t4.log").read_text()
    monkeypatch.setattr(gates, "host_triple", lambda: "x86_64-unknown-linux-gnu")
    cards = [
        {"index": 0, "name": "RTX 3080", "used_mib": 4915, "total_mib": 10240},
        {"index": 1, "name": None, "used_mib": 12, "total_mib": None},
    ]

    class Metrics:
        @staticmethod
        def device_memory(backend: str) -> list[dict]:
            return cards

    log = tmp_path / "n.log"
    peaks = gates.Peaks("hip", tmp_path / "rss.jsonl", Metrics)
    night = ("nightly", {"GPU_HIP_PRESETS": "hip"}, "hip", "4", log, peaks)
    assert gates.nightly_cargo(*night, link_free=False).rc == 0
    lines = log.read_text().splitlines()
    first = (
        "nightly:   card 0 (RTX 3080) at tier 4's start:"
        " 4915 MiB used, 5325 MiB free of 10240 MiB"
    )
    assert lines.index(first) < next(
        i for i, line in enumerate(lines) if line.startswith("--- tier 4: cargo test")
    )
    # A card whose tool names neither it nor its total.
    assert "nightly:   card 1 at tier 4's start: 12 MiB used" in lines
    assert first in capsys.readouterr().out
    cards.clear()
    assert peaks.start() == ["no card's memory read at tier 4's start"]


def test_cargo_cases_carry_libtests_report_time() -> None:
    lines = [
        "     Running unittests src/lib.rs (/t/deps/fb_core-0123abcd)",
        "test tests::a ... ok <0.250s>",
        "test tests::b ... FAILED <12.004s>",
        "test tests::c ... ignored, tier 4: needs a GPU",
        "test tests::d ... ok",
        "   Doc-tests fb_core",
        "test core/host/src/log.rs - Log (line 3) ... ok",
    ]
    cases = gates.cargo_cases(lines)
    assert [
        (c["name"].rsplit("::", 1)[-1], c["status"], c["seconds"]) for c in cases
    ] == [
        ("a", "pass", 0.25),
        ("b", "fail", 12.004),
        ("c", "skip", None),
        ("d", "pass", None),
        ("core/host/src/log.rs - Log (line 3)", "pass", None),
    ]


def test_cargo_cases_read_an_outcome_past_uncaptured_output() -> None:
    """With one test thread libtest prints a case's name before it
    runs, and output it does not capture (a step's log line) lands between
    the name and the outcome, which then starts a line of its own. Each
    such case is still recorded, with its seconds; a `Running` line ends a
    case its binary left without an outcome."""
    lines = [
        "     Running tests/device/main.rs (/t/deps/device-0123abcd)",
        "test a::logs ... [2026-12-14 11:32:04.485] [1] [info] step 'ccsd': ...",
        "[2026-12-14 11:32:04.555] [1] [info] the DIIS subspace is singular",
        "ok <0.864s>",
        "test a::quiet ... ok <0.215s>",
        "test a::fails ... [info] memory budget: accepted",
        "FAILED <2.500s>",
        "test a::panics - should panic ... [info] refused",
        "ok <0.010s>",
        "test a::dies ... [info] about to segfault",
        "     Running tests/host/main.rs (/t/deps/host-0123abcd)",
        "ok",
    ]
    cases = gates.cargo_cases(lines)
    assert [
        (c["name"].rsplit("::", 1)[-1], c["status"], c["seconds"]) for c in cases
    ] == [
        ("logs", "pass", 0.864),
        ("quiet", "pass", 0.215),
        ("fails", "fail", 2.5),
        ("panics - should panic", "pass", 0.01),
    ]


# A merged doc-test binary's output: a result line for its merged
# doctests and one for those run standalone, under one `Doc-tests` line
# (fb_core_gpu's, cut short).
_TWO_BLOCK_DOCTESTS = [
    "     Running unittests src/lib.rs (/t/debug/deps/fb_core_gpu-0123abcd)",
    "test result: ok. 5 passed; 0 failed; 2 ignored; 0 measured;"
    " 0 filtered out; finished in 0.25s",
    "   Doc-tests fb_core_gpu",
    "running 32 tests",
    "test result: ok. 31 passed; 0 failed; 1 ignored; 0 measured;"
    " 0 filtered out; finished in 1.83s",
    "running 21 tests",
    "test result: FAILED. 20 passed; 1 failed; 0 ignored; 0 measured;"
    " 0 filtered out; finished in 0.82s",
    "all doctests ran in 3.18s; merged doctests compilation took 0.41s",
    "   Doc-tests fb_recipes",
    "test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured;"
    " 0 filtered out; finished in 0.50s",
    "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured;"
    " 0 filtered out; finished in 0.10s",
]


def test_a_two_block_doc_test_binary_is_counted_whole() -> None:
    """cargo_counts, cargo_binary_seconds, cargo_binaries and
    crate_counts sum every result line under one `Doc-tests` line, so a
    merged doc-test binary's standalone block is counted, and its seconds
    are its blocks' `finished in` summed."""
    lines = _TWO_BLOCK_DOCTESTS
    rows, totals = gates.cargo_counts(lines)
    assert rows == [
        "fb_core_gpu unittests src/lib.rs: 5 passed, 0 failed, 2 ignored",
        "doc-tests fb_core_gpu: 51 passed, 1 failed, 1 ignored",
        "doc-tests fb_recipes: 6 passed, 0 failed, 0 ignored",
    ]
    assert totals == (62, 1, 3)
    assert gates.cargo_binary_seconds(lines) == [
        ("doc-tests fb_core_gpu", pytest.approx(2.65)),
        ("doc-tests fb_recipes", pytest.approx(0.6)),
        ("fb_core_gpu unittests src/lib.rs", 0.25),
    ]
    assert [
        (b["binary"], b["cases"], b["seconds"]) for b in gates.cargo_binaries(lines)
    ] == [
        ("cargo ? src/lib.rs", 5, 0.25),
        ("cargo fb_core_gpu doc-tests", 52, pytest.approx(2.65)),
        ("cargo fb_recipes doc-tests", 6, pytest.approx(0.6)),
    ]
    doc_only = lines[2:]
    assert gates.crate_counts(doc_only, ["fb-core-gpu", "fb-recipes"]) == {
        "fb-core-gpu": [51, 1, 1],
        "fb-recipes": [6, 0, 0],
    }


def test_cargo_cases_hold_every_case_of_a_real_steps_device_run() -> None:
    """The parse on real output: fb-steps' device binary from a
    nightly on the 3080, its log lines thinned to
    the first of each run and cut short, its compiler-artifact message's
    paths replaced. All of its 317 cases are
    recorded, and their seconds sum to the binary's `finished in` within
    libtest's rounding (a millisecond a case, plus the harness between)."""
    lines = (_ROOT / "tests/pytest/data/libtest/steps_device.log").read_text()
    lines = lines.splitlines()
    (binary,) = gates.cargo_binaries(lines)
    assert binary == {
        "binary": "cargo fb-steps tests/device/main.rs",
        "package": "fb-steps",
        "cases": 317,
        "seconds": 1795.22,
    }
    cases = gates.cargo_cases(lines)
    assert len(cases) == 317
    assert len({c["name"] for c in cases}) == 317
    assert {c["binary"] for c in cases} == {binary["binary"]}
    assert {c["status"] for c in cases} == {"pass"}
    assert all(c["seconds"] is not None for c in cases)
    total = sum(c["seconds"] for c in cases)
    assert binary["seconds"] - 0.5 < total <= binary["seconds"]


def test_a_failing_nightly_cargo_tier3_runs_no_tier4(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_CARGO_TEST_RC", "101")
    monkeypatch.setattr(
        gates, "cargo_tier4", lambda *_a, **_k: pytest.fail("tier 4 ran")
    )
    night = gates.nightly_cargo("nightly", {}, "hip", "4", tmp_path / "n.log")
    assert night.rc == 101


def test_nightly_cargo_names_the_tier4_cases_that_did_not_run(
    fake_cargo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # No device: tier 4's two device cases are reported ignored.
    _tier4(monkeypatch, tmp_path, devices=0)
    monkeypatch.setattr(
        gates, "device_probe", lambda _build: (0, "no device visible: why")
    )
    capsys.readouterr()
    log = tmp_path / "night.log"
    night = gates.nightly_cargo("nightly", {"GPU_HIP_PRESETS": "hip"}, "hip", "4", log)
    assert night.rc == 0
    skipped = (
        "fb_core_wwr unittests src/lib.rs: runtime::stream::tests::syncs"
        " -- tier 4: needs a GPU"
    )
    tier5 = (
        "fb_core_wwr unittests src/lib.rs: runtime::tests::tier5_two"
        " -- tier 5: needs two GPUs"
    )
    assert night.skips == [skipped, tier5]
    syncs = "fb-core-wwr src/lib.rs::runtime::stream::tests::syncs"
    assert {c["name"]: c["status"] for c in night.cases}[syncs] == "skip"
    # The summary line's fields, and the list printed beside it.
    capsys.readouterr()
    fields = gates.cargo_summary(night, "nightly", log)
    assert fields == "  cargo=6/0/3  cargo-skipped=2"
    out = capsys.readouterr().out
    assert "nightly: cargo tier 4 skipped: 2 case(s)" in out
    assert f"nightly:   skipped {skipped}" in out
    assert f"nightly:   skipped {skipped}" in log.read_text()


def test_a_night_with_every_tier4_case_run_says_none_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    night = gates.CargoNight(0, gates.Counts(7, 0, 1), [], [], {})
    assert gates.cargo_summary(night, "nightly", tmp_path / "n.log") == (
        "  cargo=7/0/1  cargo-skipped=0"
    )
    assert "nightly: cargo tier 4 skipped: none" in capsys.readouterr().out


def test_cargo_package_reads_every_package_id_spelling() -> None:
    assert gates.cargo_package("path+file:///ws/core/host#fb-core@0.1.0") == ("fb-core")
    assert gates.cargo_package("path+file:///ws/fb-stamps#0.1.0") == "fb-stamps"
    assert (
        gates.cargo_package("fb-stamps 0.1.0 (path+file:///ws/stamps)") == "fb-stamps"
    )


def test_nightly_dry_run_lists_a_cargo_half_without_the_fast_switch(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert gates.main(["nightly", "--dry-run", "--preset", "hip"]) == 0
    out = capsys.readouterr().out
    cargo = [line for line in out.splitlines() if "cargo half" in line]
    assert len(cargo) == 1
    assert "tier 4 of every crate (the tests under the hip card" in cargo[0]
    assert "slow cases included" in cargo[0]
    assert "every case, unskipped (no FREE_BREAKFAST_FAST_TESTS)" in out
    assert "FREE_BREAKFAST_FAST_TESTS=1" not in out


def test_testing_md_the_nightly_names_the_cargo_half() -> None:
    text = (_ROOT / "docs" / "testing.md").read_text()
    night = text.split("\n## The nightly\n", 1)[1].split("\n### ", 1)[0]
    assert "cargo half" in night
    assert "nightly --dry-run`" in night
    assert "`cargo=`" in night
    assert "`cargo-skipped=`" in night
    assert "`cross-backend=`" in night


# --- the nightly's cross-backend compile ------------------------------


def _cross_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rc: int, lines: list[str]
) -> tuple[tuple[int, str, dict], list[str], str]:
    """nightly_cross_backend on the CUDA night with the script stood in for,
    exiting `rc` having printed `lines`: its result, the command it ran with
    CROSS_CHECK_BACKEND, and the log. devtools/kernel-tidy.sh, which follows
    a compile that passed, is stood in for too, finding nothing
    (test_kernel_tidy.py has its cases)."""
    ran: list[str] = []

    def run_captured(cmd, env, log):
        if cmd[0] == str(gates.KERNEL_TIDY):
            return 0, []
        ran.extend([*cmd, env["CROSS_CHECK_BACKEND"]])
        return rc, lines

    monkeypatch.setattr(gates, "run_captured", run_captured)
    log = tmp_path / "n.log"
    return (
        gates.nightly_cross_backend("nightly", "cuda", "6", log),
        ran,
        log.read_text(),
    )


def test_the_nightly_compiles_the_other_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (rc, field, case), ran, log = _cross_backend(monkeypatch, tmp_path, 0, ["ok"])
    assert ran == [str(gates.CROSS_BACKEND), "-j", "6", "HIP"]
    assert rc == 0 and field == "  cross-backend=HIP:pass  kernel-tidy=pass"
    assert case["name"] == "devtools/cross-backend-check.sh::HIP"
    assert case["binary"] == "devtools/cross-backend-check.sh"
    assert case["status"] == "pass" and isinstance(case["seconds"], float)
    assert "nightly: cross-backend HIP: pass" in log


def test_a_cross_backend_compile_failure_fails_the_night(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lines = ["FAILED: kernels/x.cu.o", "error: no matching constructor"]
    (rc, field, case), _, log = _cross_backend(monkeypatch, tmp_path, 1, lines)
    assert rc == 1 and field == "  cross-backend=HIP:FAIL  kernel-tidy=skip"
    assert case["status"] == "fail"
    assert "nightly: cross-backend HIP: FAILED (rc=1)" in log
    assert "nightly:   error: no matching constructor" in log


def test_a_cross_backend_check_that_cannot_run_is_a_named_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exit 2 is no pass: the night carries on, and the skip says why."""
    why = "cross-backend-check: cannot run -- no 'hipconfig' here and no docker."
    lines = [why, "", "  This needs either the HIP toolchain here, or the image."]
    (rc, field, case), _, log = _cross_backend(monkeypatch, tmp_path, 2, lines)
    assert rc == 0 and field == "  cross-backend=HIP:skip  kernel-tidy=skip"
    assert case["status"] == "skip" and case["seconds"] is None
    assert f"nightly: cross-backend HIP: SKIPPED, could not run: {why}" in log
    assert "pass" not in field


def test_nightly_dry_run_lists_the_cross_backend_compile(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert gates.main(["nightly", "--dry-run", "--preset", "default"]) == 0
    out = capsys.readouterr().out
    assert "3. cross-backend: devtools/cross-backend-check.sh for HIP" in out


# --- config.sh ---------------------------------------------------------------


def test_config_comes_from_config_sh_and_env_wins() -> None:
    cfg = gates.read_config(_clean_env())
    assert set(gates.CONFIG_VARS) <= cfg.keys()
    assert cfg["SLOW_TIER_REPORTS"]
    assert gates.read_config(_clean_env(BUILD_JOBS="1"))["BUILD_JOBS"] == "1"


def test_backend_of_preset() -> None:
    cfg = {"GPU_HIP_PRESETS": "hip hip-asan ci-hip"}
    assert gates.backend_of_preset("hip", cfg) == "hip"
    assert gates.backend_of_preset("ci-hip", cfg) == "hip"
    assert gates.backend_of_preset("default", cfg) == "cuda"


# --- the card lock -----------------------------------------------------------


def test_card_lock_is_the_shell_tools_lock(tmp_path: Path) -> None:
    # lib.sh's gpu_card_held probes with flock(1); it must see test.py's hold.
    # GPU_LOCK_DIR is relative to the main checkout, in both.
    root = gates.read_config(_clean_env())["PRIMARY_ROOT"] or str(_ROOT)
    env = _clean_env(
        GPU_LOCK_DIR=os.path.relpath(tmp_path, root),
        GPU_LOCK_PATH=str(tmp_path / "fj-{backend}.{index}.lock"),
    )
    cfg = gates.read_config(env)
    held = f'. "{gates.LIB}"; gpu_card_held cuda'

    def shell_sees_it_held() -> bool:
        proc = subprocess.run(["bash", "-c", held], env=env, check=False)
        return proc.returncode == 0

    card = gates.Card("cuda", cfg)
    assert card._take()
    try:
        assert shell_sees_it_held()
        assert not gates.Card("cuda", cfg)._take()
    finally:
        card.release()
    assert not shell_sees_it_held()
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "cuda.0.lock",
        "cuda.1.lock",
        "fj-cuda.0.lock",
    ]


def test_card_vram_reads_the_named_card(monkeypatch: pytest.MonkeyPatch) -> None:
    # The backend must reach lib.sh's gpu_card_mem as its $1.
    seen = []

    def fake_lib(script: str, *args: str, **kw):
        seen.append((script, args))
        return subprocess.CompletedProcess([], 0, "42\n", "")

    monkeypatch.setattr(gates, "lib", fake_lib)
    card = gates.Card("hip", gates.read_config(_clean_env()))
    assert card.vram() == "42"
    script, args = seen[-1]
    assert args == ("hip",) and '"$1"' in script


# --- a run's output reaches the log as it comes ------------------------

# A child that prints a line, waits for the file named by its argument, and
# prints another.
_TWO_LINES = (
    "import pathlib, sys, time\n"
    "print('test first ... ok', flush=True)\n"
    "gate = pathlib.Path(sys.argv[1])\n"
    "while not gate.exists():\n"
    "    time.sleep(0.02)\n"
    "print('test second ... ok', flush=True)\n"
)


def _logged(log: Path, text: str) -> bool:
    """Whether `text` is in `log` within ten seconds."""
    until = time.monotonic() + 10
    while time.monotonic() < until:
        if log.exists() and text in log.read_text():
            return True
        time.sleep(0.02)
    return False


def _in_thread(call) -> tuple[threading.Thread, list]:
    got: list = []
    thread = threading.Thread(target=lambda: got.append(call()), daemon=True)
    thread.start()
    return thread, got


def test_a_runs_line_is_in_the_log_before_the_run_ends(tmp_path: Path) -> None:
    log, gate = tmp_path / "pr.log", tmp_path / "gate"
    cmd = [sys.executable, "-c", _TWO_LINES, str(gate)]
    thread, got = _in_thread(lambda: gates.run_captured(cmd, None, log, "--- t ---"))
    assert _logged(log, "test first ... ok\n")
    assert thread.is_alive() and "second" not in log.read_text()
    gate.touch()
    thread.join(10)
    # What the parsers are handed is the child's whole output.
    assert got == [(0, ["test first ... ok", "test second ... ok"])]
    assert log.read_text() == "--- t ---\ntest first ... ok\ntest second ... ok\n"


def test_a_run_killed_partway_leaves_its_lines_in_the_log(tmp_path: Path) -> None:
    log, pid = tmp_path / "nightly.log", tmp_path / "pid"
    child = (
        "import os, pathlib, sys, time\n"
        "print('test first ... ok', flush=True)\n"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\n"
        "time.sleep(60)\n"
        "print('test second ... ok', flush=True)\n"
    )
    cmd = [sys.executable, "-c", child, str(pid)]
    thread, got = _in_thread(lambda: gates.run_captured(cmd, None, log))
    assert _logged(log, "test first ... ok\n")
    assert _logged(pid, "")
    while not pid.read_text():
        time.sleep(0.02)
    os.kill(int(pid.read_text()), signal.SIGKILL)
    thread.join(10)
    assert got == [(-signal.SIGKILL, ["test first ... ok"])]
    assert log.read_text().endswith("test first ... ok\n")


class _FreeCard:
    def __init__(self, *_a: object) -> None:
        pass

    def __enter__(self) -> None:
        pass

    def __exit__(self, *_a: object) -> None:
        pass


def test_tier_4_writes_its_test_run_to_the_log_as_it_goes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A night killed in tier 4's test run has the cases that ran in its
    log, and a run can be followed there."""
    monkeypatch.setattr(gates, "Card", _FreeCard)
    monkeypatch.setattr(gates, "device_probe", lambda _b: (0, "no device visible"))
    log, gate = tmp_path / "nightly.log", tmp_path / "gate"
    # The stand-in takes tier 4's own `-- --test-threads=1` after its gate.
    cmd = [sys.executable, "-c", _TWO_LINES, str(gate)]
    env = dict(os.environ, FB_RUST_BUILD_DIR=str(tmp_path))
    thread, got = _in_thread(
        lambda: gates.tier4_tests(
            "nightly", {}, "cuda", gates.Tier4Calls(env, cmd, cmd), log
        )
    )
    assert _logged(log, "test first ... ok\n")
    assert thread.is_alive() and "\ntest second" not in log.read_text()
    gate.touch()
    thread.join(10)
    assert got[0].lines == ["test first ... ok", "test second ... ok"]
    assert "--test-threads=1 ---\ntest first ... ok\ntest second" in log.read_text()
