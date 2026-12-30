"""devtools/metrics.py: the record built from committed fixture reports
(pytest's JUnit, a configured build directory), and its append to the
orphan `metrics` branch, in throwaway repositories under tmp_path. Nothing
here builds, needs a GPU, or reads this checkout's history."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_METRICS_PY = _ROOT / "devtools" / "metrics.py"
_DATA = Path(__file__).resolve().parent / "data" / "metrics"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metrics = _load("devtools_metrics", _METRICS_PY)
gates = _load("devtools_test_py_for_metrics", _ROOT / "devtools" / "test.py")

_SHA = "0123456789abcdef0123456789abcdef01234567"
# Where a test's record was made, its host left to the test.
_WHERE = metrics.Where(
    commit=_SHA, backend="cuda", preset="default", gpu={}, toolchain={}
)


def _clean_env(**extra: str) -> dict[str, str]:
    # The pre-push hook exports GIT_DIR and PRE_COMMIT_*; a test that runs git
    # under them acts on this checkout's own repository.
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRE_COMMIT"))
    }
    env.update(extra)
    return env


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # metrics.py strips these itself; a stale GIT_DIR here would prove it.
    for name in list(os.environ):
        if name.startswith(("GIT_", "PRE_COMMIT")):
            monkeypatch.delenv(name)


# --- standard library only --------------------------------------------------


def test_imports_only_the_standard_library() -> None:
    names = set()
    for path in [_METRICS_PY, *sorted((_METRICS_PY.parent / "metricspy").glob("*.py"))]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names.add(node.module.split(".")[0])
    assert names - {"__future__"} <= sys.stdlib_module_names, names


def test_imports_under_isolated_python() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import importlib.util as u, sys;"
            "s = u.spec_from_file_location('m', sys.argv[1]);"
            "m = u.module_from_spec(s); s.loader.exec_module(m); print(m.SCHEMA)",
            str(_METRICS_PY),
        ],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == str(metrics.SCHEMA)


# --- the documented schema ---------------------------------------------------


def _doc_fields() -> list[str]:
    """The `Field` column of docs/testing.md's record table, in order."""
    text = (_ROOT / "docs" / "testing.md").read_text()
    table = text.split(f"A record, schema version {metrics.SCHEMA}", 1)[1].split(
        "\n\n", 2
    )[1]
    fields = []
    for row in table.splitlines()[2:]:
        fields += re.findall(r"`([a-z_0-9]+)`", row.split("|")[1])
    return fields


def test_fields_are_the_documented_ones() -> None:
    assert _doc_fields() == list(metrics.FIELDS)


# --- the reports --------------------------------------------------------------


def test_pytest_junit_cases_are_node_ids() -> None:
    cases = metrics.junit_cases(_DATA / "pytest.xml")
    assert [(c["name"], c["binary"], c["status"], c["seconds"]) for c in cases] == [
        ("tests/pytest/test_a.py::test_ok[x-1]", "pytest", "pass", 0.11),
        ("tests/pytest/test_a.py::TestGroup::test_in_class", "pytest", "pass", 0.002),
        ("tests/pytest/test_a.py::test_skipped", "pytest", "skip", 0.0),
        ("tests/pytest/sub/test_b.py::test_broken", "pytest", "fail", 1.0),
        ("tests/pytest/sub/test_b.py::test_errors", "pytest", "fail", 0.0),
    ]


# --- the build directory -----------------------------------------------------


@pytest.fixture
def build_dir(tmp_path: Path) -> Path:
    d = tmp_path / "build"
    shutil.copytree(_DATA / "build", d)
    return d


def test_toolchain_is_the_build_directorys_own(build_dir: Path) -> None:
    assert metrics.toolchain(build_dir, "cuda") == {
        "clang": "20.1.8",
        "cmake": "4.2.3",
        "nvcc": "13.0.88",
    }


def test_gpu_info_reads_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        metrics,
        "_run",
        lambda cmd: "NVIDIA GeForce RTX 3080, 580.126.20, 10240\n",
    )
    assert metrics.gpu_info("cuda") == {
        "name": "NVIDIA GeForce RTX 3080",
        "driver": "580.126.20",
        "vram_mib": 10240,
    }


def test_gpu_info_reads_rocm_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = {
        "card0": {
            "Card Series": "AMD Radeon RX 9070",
            "VRAM Total Memory (B)": str(16 * 1024**3),
        },
        "system": {"Driver version": "6.12.12"},
    }
    monkeypatch.setattr(metrics, "_run", lambda cmd: json.dumps(doc))
    assert metrics.gpu_info("hip") == {
        "name": "AMD Radeon RX 9070",
        "driver": "6.12.12",
        "vram_mib": 16384,
    }


def test_device_memory_reads_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        metrics,
        "_run",
        lambda cmd: (
            "0, NVIDIA GeForce RTX 3080, 648, 10240\n1, NVIDIA RTX A6000, 3, 49140\n"
        ),
    )
    assert metrics.device_memory("cuda") == [
        {
            "index": 0,
            "name": "NVIDIA GeForce RTX 3080",
            "used_mib": 648,
            "total_mib": 10240,
        },
        {"index": 1, "name": "NVIDIA RTX A6000", "used_mib": 3, "total_mib": 49140},
    ]


def test_device_memory_reads_rocm_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = {
        "card0": {
            "VRAM Total Memory (B)": "17095983104",
            "VRAM Total Used Memory (B)": str(57 * 1024**2),
            "Card Series": "AMD Radeon RX 9060 XT",
        },
        "system": {"Driver version": "6.12.12"},
    }
    monkeypatch.setattr(metrics, "_run", lambda cmd: json.dumps(doc))
    assert metrics.device_memory("hip") == [
        {
            "index": 0,
            "name": "AMD Radeon RX 9060 XT",
            "used_mib": 57,
            "total_mib": 16304,
        }
    ]


def test_device_memory_without_a_tool_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(metrics, "_run", lambda cmd: None)
    assert metrics.device_memory("cuda") == []
    assert metrics.device_memory("hip") == []


def test_gpu_info_without_a_tool_is_null(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metrics, "_run", lambda cmd: None)
    for backend in ("cuda", "hip"):
        assert metrics.gpu_info(backend) == {
            "name": None,
            "driver": None,
            "vram_mib": None,
        }


# --- the record ---------------------------------------------------------------


def _fixture_record() -> dict:
    """The record of a night that wrote exactly the fixture reports, as
    test.py nightly collects them (gates.run_cases)."""
    results = Path(_DATA)
    return metrics.make_record(
        kind="nightly",
        started="2026-11-01T03:00:00Z",
        finished="2026-11-01T04:10:00Z",
        where=metrics.Where(
            commit=_SHA,
            backend="cuda",
            preset="default",
            gpu={
                "name": "NVIDIA GeForce RTX 3080",
                "driver": "580.126.20",
                "vram_mib": 10240,
            },
            toolchain=metrics.toolchain(_DATA / "build", "cuda"),
            host="box",
        ),
        cases=gates.run_cases(metrics, results),
        result="fail",
        extras=metrics.Extras(
            peak_rss={"mib": 2417.3, "binary": "hessian_device"},
            peak_device=[
                {
                    "index": 0,
                    "name": "NVIDIA GeForce RTX 3080",
                    "peak_mib": 8822,
                    "total_mib": 10240,
                }
            ],
        ),
    )


def test_fixture_reports_make_the_documented_record() -> None:
    record = _fixture_record()
    expected = json.loads((_DATA / "expected_record.json").read_text())
    assert record == expected
    assert list(record) == list(metrics.FIELDS)


def test_run_cases_collects_pytests_report() -> None:
    cases = gates.run_cases(metrics, _DATA)
    assert len(cases) == 5 and [c["wait"] for c in cases if "wait" in c] == [0.5]
    assert {c["binary"] for c in cases} == {"pytest"}


def test_run_cases_of_an_empty_directory(tmp_path: Path) -> None:
    assert gates.run_cases(metrics, tmp_path) == []


@pytest.mark.parametrize(
    "change, why",
    [
        ({"kind": "hourly"}, "kind"),
        ({"kind": "weekly"}, "kind"),
        ({"build": {"mode": "clean"}}, "build"),
        (
            {
                "build": {
                    "mode": "warm",
                    "wrapper": None,
                    "cmake_seconds": 1.0,
                    "cargo_seconds": 2.0,
                    "compiled": 0,
                    "fresh": 3,
                    "crates": {},
                }
            },
            "build",
        ),
        ({"tier4": {"crates": [], "seconds": 1.0}}, "tier4"),
        (
            {
                "tier4": {
                    "crates": [],
                    "path": None,
                    "seconds": 1.0,
                    "binaries": [{"binary": "x", "seconds": 1.0}],
                    "skipped": [],
                }
            },
            "tier4",
        ),
        ({"result": "ok"}, "result"),
        ({"commit": "0123abc"}, "full SHA"),
        ({"cases": [{"name": "X.Y", "status": "flaky"}]}, "status"),
        ({"peak_rss": {"mib": -1, "binary": "x"}}, "peak_rss"),
        ({"peak_rss": {"kib": 1}}, "peak_rss"),
        ({"peak_device": [{"index": 0, "peak_mib": 1}]}, "peak_device"),
        (
            {
                "peak_device": [
                    {"index": 0, "name": None, "peak_mib": 1.5, "total_mib": 2}
                ]
            },
            "peak_device",
        ),
    ],
)
def test_make_record_refuses(change: dict, why: str) -> None:
    kw = {
        "kind": "nightly",
        "started": "2026-11-01T03:00:00Z",
        "finished": "2026-11-01T03:01:00Z",
        "cases": [],
        "result": "pass",
    }
    kw.update(change)
    where = _WHERE._replace(commit=kw.pop("commit", _SHA))
    extras = metrics.Extras(**{k: kw.pop(k) for k in metrics.Extras._fields if k in kw})
    with pytest.raises(metrics.MetricsError, match=why):
        metrics.make_record(**kw, where=where, extras=extras)


# --- the slow-case bar --------------------------------------------------

_SLOW_DOC = """# T

## Slow cases

A paragraph naming `not_a_list_item`.

- `x/tests/a.rs`: `slow_one`; representatives `fast_one`.
- `y/src/m.rs`: `slow_two`, `slow_three`; representatives
  `fast_two`.

libtest has no skipped state, `nor_this`.

## Next

- `not_this_either`
"""


def _case(name: str, seconds: float | None, binary: str = "cargo fb-x src/lib.rs"):
    return {"name": name, "binary": binary, "status": "pass", "seconds": seconds}


def test_slow_case_list_reads_each_items_case_and_representative() -> None:
    assert metrics.slow_case_list(_SLOW_DOC) == (
        {"slow_one", "slow_two", "slow_three"},
        {"fast_one", "fast_two"},
    )


def test_the_documented_list_marks_trsms_family() -> None:
    """docs/testing.md's own list, read: a line's cases are nightly-only,
    those after "representatives" their families', and none is both."""
    slow, reps = metrics.slow_case_list((_ROOT / "docs" / "testing.md").read_text())
    assert "trsm_matches_a_host_solve" in slow
    assert "cholesky_matches_a_host_factor" in reps
    assert len(slow) >= 10 and len(reps) >= 9
    assert not slow & reps


def test_over_bar_names_each_gate_set_case_over_the_bar_but_representatives() -> None:
    record = {
        "cases": [
            _case("fb-x src/lib.rs::tests::quick", 0.2),
            _case("fb-x src/lib.rs::tests::sluggish", 1.6),
            _case("fb-x tests/a.rs::slowest", 9.0),
            _case("fb-x tests/a.rs::slow_one", 40.0),  # nightly-only
            _case("fb-x tests/a.rs::fast_one", 3.0),  # its representative
            _case("fb-x tests/a.rs::at_the_bar", 1.5),
            _case("fb-x tests/a.rs::untimed", None),
            _case("x.py::test_slow", 5.0, binary="pytest"),
        ]
    }
    over = metrics.over_bar(record, _SLOW_DOC)
    assert [c["name"] for c in over] == [
        "fb-x tests/a.rs::slowest",
        "fb-x src/lib.rs::tests::sluggish",
    ]
    assert metrics.over_bar(record, _SLOW_DOC, bar=5.0)[0]["seconds"] == 9.0
    assert metrics.over_bar({"cases": []}, _SLOW_DOC) == []


def test_over_budget_names_each_binary_whose_gate_set_cases_sum_over_it() -> None:
    """A binary's share is its gate-set cases' sum, representatives in and
    nightly-only cases out; under the budget, or with its cases defined
    nowhere, it is not named."""
    big = "cargo fb-x tests/device/main.rs"
    record = {
        "cases": [
            *(_case(f"fb-x tests/device/main.rs::c{i}", 1.4, big) for i in range(100)),
            _case("fb-x tests/device/main.rs::fast_one", 20.0, big),  # counted
            _case("fb-x tests/device/main.rs::slow_one", 500.0, big),  # not
            _case("fb-x tests/device/main.rs::untimed", None, big),
            _case("fb-x src/lib.rs::tests::quick", 1.0),
            _case("x.py::test_slow", 500.0, binary="pytest"),
        ]
    }
    over = metrics.over_budget(record, _SLOW_DOC)
    assert [b["binary"] for b in over] == [big]
    assert over[0]["seconds"] == pytest.approx(160.0)
    assert [c["seconds"] for c in over[0]["cases"]] == [20.0, 1.4, 1.4, 1.4, 1.4]
    assert len(over[0]["cases"]) == metrics.BUDGET_CASES
    assert metrics.over_budget(record, _SLOW_DOC, budget=160.5) == []
    gone = {f"c{i}" for i in range(100)}
    assert metrics.over_budget(record, _SLOW_DOC, defined={"fast_one"}) == []
    assert metrics.over_budget(record, _SLOW_DOC, defined=gone | {"fast_one"})
    assert metrics.over_budget({"cases": []}, _SLOW_DOC) == []


def test_the_binary_budget_is_half_the_push_gates() -> None:
    assert metrics.BINARY_BUDGET == 150.0 == metrics.GATE_BUDGET / 2


def _binary(package: str, seconds: float) -> dict:
    """One test binary of `package` whose gate-set cases sum to `seconds`."""
    binary = f"cargo {package} tests/device/main.rs"
    return {
        "cases": [
            _case(f"{package} tests/device/main.rs::c{i}", seconds / 10, binary)
            for i in range(10)
        ]
    }


def test_a_method_crates_binary_has_its_own_budget() -> None:
    """A method crate's binary is held to 200 s and every other to 150 s:
    fb-mcscf's at 180 s passes and at 210 s fails, and a
    non-method binary at 160 s still fails."""
    assert metrics.over_budget(_binary("fb-mcscf", 180.0), _SLOW_DOC) == []
    over = metrics.over_budget(_binary("fb-mcscf", 210.0), _SLOW_DOC)
    assert [(b["binary"], b["budget"]) for b in over] == [
        ("cargo fb-mcscf tests/device/main.rs", 200.0)
    ]
    assert over[0]["seconds"] == pytest.approx(210.0)
    over = metrics.over_budget(_binary("fb-steps", 160.0), _SLOW_DOC)
    assert [(b["binary"], b["budget"]) for b in over] == [
        ("cargo fb-steps tests/device/main.rs", 150.0)
    ]
    # A budget given holds every binary to it.
    assert metrics.over_budget(_binary("fb-mcscf", 180.0), _SLOW_DOC, budget=150.0)
    for package in metrics.METHOD_CRATES:
        assert metrics.binary_budget(f"cargo {package} tests/a.rs") == 200.0
    for binary in ("cargo fb-steps tests/device/main.rs", "cargo fb-integrals x", ""):
        assert metrics.binary_budget(binary) == 150.0


def test_the_method_binary_budget_is_two_thirds_of_the_push_gates() -> None:
    """Two-thirds of the push gate's 300 s, the rest the share of fb-steps a
    method-crate push runs beside it."""
    assert metrics.METHOD_BINARY_BUDGET == 200.0 == metrics.GATE_BUDGET * 2 / 3
    assert metrics.METHOD_BINARY_BUDGET > metrics.BINARY_BUDGET


def test_the_method_crates_are_the_ones_a_steps_test_may_not_call() -> None:
    """METHOD_CRATES is doc_check/tests/step_tests.rs' METHOD_CRATES, the
    integrals they wrap aside, so a method crate added there is held here
    too (docs/testing.md, "Slow cases")."""
    source = (_ROOT / "doc_check" / "tests" / "step_tests.rs").read_text()
    found = re.search(r"const METHOD_CRATES: \[&str; \d+\] = \[(.*?)\];", source, re.S)
    assert found, "no METHOD_CRATES in doc_check/tests/step_tests.rs"
    named = {n.replace("_", "-") for n in re.findall(r'"(\w+)"', found.group(1))}
    assert named - {"fb-integrals"} == metrics.METHOD_CRATES


def test_latest_record_is_the_hosts_newest_nightly(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    lines = {
        "2026-11.jsonl": [{"kind": "nightly", "host": "box", "n": 1}],
        "2026-12.jsonl": [
            {"kind": "nightly", "host": "box", "n": 2},
            {"kind": "manual", "host": "box", "n": 3},
            # A push record is never the slow-case check's.
            {"kind": "push", "host": "box", "n": 5},
            {"kind": "nightly", "host": "vm", "n": 4},
        ],
    }
    for name, records in lines.items():
        (runs / name).write_text("".join(json.dumps(r) + "\n" for r in records))
    assert metrics.latest_record(tmp_path, "box")["n"] == 2
    assert metrics.latest_record(tmp_path)["n"] == 4
    assert metrics.latest_record(tmp_path, "other") is None
    assert metrics.latest_record(tmp_path / "none", "box") is None


def test_latest_record_of_a_preset_is_that_legs(tmp_path: Path) -> None:
    # The nightly's HIP leg records beside the CUDA leg on one host.
    runs = tmp_path / "runs"
    runs.mkdir()
    records = [
        {"kind": "nightly", "host": "box", "preset": "default", "n": 1},
        {"kind": "nightly", "host": "box", "preset": "hip", "n": 2},
    ]
    (runs / "2026-12.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    assert metrics.latest_record(tmp_path, "box")["n"] == 2
    assert metrics.latest_record(tmp_path, "box", "default")["n"] == 1
    assert metrics.latest_record(tmp_path, "box", "hip")["n"] == 2
    assert metrics.latest_record(tmp_path, "box", "cuda") is None


# --- the metrics branch -------------------------------------------------------


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A main checkout with one commit, ignoring .claude/worktrees/ as this
    tree's .gitignore does."""
    r = tmp_path / "main"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.email", "t@example.com")
    _git(r, "config", "user.name", "t")
    _git(r, "config", "commit.gpgsign", "false")
    (r / ".gitignore").write_text(".claude/worktrees/\n")
    (r / "src.txt").write_text("code\n")
    _git(r, "add", ".")
    _git(r, "commit", "-q", "-m", "main")
    return r


def _main_state(r: Path) -> tuple[str, str, str, bytes]:
    """HEAD, the status, the branch HEAD names, and the index's bytes."""
    return (
        _git(r, "rev-parse", "HEAD"),
        _git(r, "status", "--porcelain=v1"),
        _git(r, "symbolic-ref", "HEAD"),
        (r / ".git" / "index").read_bytes(),
    )


def _record(started: str = "2026-11-01T03:00:00Z", result: str = "pass") -> dict:
    return metrics.make_record(
        kind="nightly",
        started=started,
        finished=started,
        where=_WHERE._replace(host="box"),
        cases=[{"name": "A.B", "binary": "x", "status": "pass", "seconds": 1.0}],
        result=result,
    )


def test_first_append_makes_an_orphan_branch_and_touches_nothing_on_main(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Either would aim git at the wrong repository if it leaked through.
    monkeypatch.setenv("GIT_DIR", str(repo / "nowhere"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(repo / "nowhere.index"))
    wt = repo / ".claude" / "worktrees" / "metrics"
    before = _main_state(repo)
    sha, where = metrics.append(_record(), repo, wt)
    assert _main_state(repo) == before
    assert where == wt / "runs" / "2026-11.jsonl"
    lines = where.read_text().splitlines()
    assert [json.loads(line) for line in lines] == [_record()]
    assert _git(repo, "rev-parse", "refs/heads/metrics").strip() == sha
    # An orphan: no parent, no history shared with main.
    assert _git(repo, "rev-list", "--count", "metrics").strip() == "1"
    merge_base = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "main", "metrics"],
        env=_clean_env(),
        capture_output=True,
        check=False,
    )
    assert merge_base.returncode == 1
    assert _git(repo, "ls-tree", "-r", "--name-only", "metrics").split() == [
        "runs/2026-11.jsonl"
    ]
    # The worktree is left clean, on the branch.
    assert _git(wt, "status", "--porcelain").strip() == ""
    assert _git(wt, "symbolic-ref", "--short", "HEAD").strip() == "metrics"


def test_appends_accumulate_one_line_and_one_commit_each(repo: Path) -> None:
    wt = repo / ".claude" / "worktrees" / "metrics"
    metrics.append(_record(), repo, wt)
    metrics.append(_record(result="fail"), repo, wt)
    _sha, where = metrics.append(_record(started="2026-12-01T00:00:00Z"), repo, wt)
    assert len((wt / "runs" / "2026-11.jsonl").read_text().splitlines()) == 2
    assert where.name == "2026-12.jsonl"
    assert _git(repo, "rev-list", "--count", "metrics").strip() == "3"
    assert _git(repo, "log", "-1", "--format=%s", "metrics").strip() == (
        f"metrics: nightly {_SHA[:12]} default pass"
    )
    assert _git(wt, "status", "--porcelain").strip() == ""


def test_a_deleted_worktree_is_remade_on_the_branch(repo: Path) -> None:
    wt = repo / ".claude" / "worktrees" / "metrics"
    first, _ = metrics.append(_record(), repo, wt)
    shutil.rmtree(wt)
    second, where = metrics.append(_record(), repo, wt)
    assert _git(repo, "rev-parse", f"{second}^").strip() == first
    assert len(where.read_text().splitlines()) == 2


def test_the_branch_is_taken_from_origin_when_only_it_has_one(
    repo: Path, tmp_path: Path
) -> None:
    wt = repo / ".claude" / "worktrees" / "metrics"
    first, _ = metrics.append(_record(), repo, wt)
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(repo), str(clone))
    _git(clone, "config", "user.email", "t@example.com")
    _git(clone, "config", "user.name", "t")
    assert _git(clone, "branch", "--list", "metrics").strip() == ""
    second, _ = metrics.append(_record(), clone, clone / "metrics-wt")
    assert _git(clone, "rev-parse", f"{second}^").strip() == first


def test_a_worktree_on_another_branch_is_refused(repo: Path) -> None:
    wt = repo / ".claude" / "worktrees" / "metrics"
    _git(repo, "worktree", "add", "-q", "-b", "other", str(wt))
    with pytest.raises(metrics.MetricsError, match="not metrics"):
        metrics.append(_record(), repo, wt)


def test_an_unrelated_directory_is_refused(repo: Path) -> None:
    wt = repo / ".claude" / "worktrees" / "metrics"
    wt.mkdir(parents=True)
    (wt / "notes.txt").write_text("mine\n")
    with pytest.raises(metrics.MetricsError, match="is not the metrics worktree"):
        metrics.append(_record(), repo, wt)


# --- the coverage badge -------------------------------------------------------


@pytest.mark.parametrize(
    ("covered", "message", "colour"),
    [
        (980, "98.0%", "brightgreen"),
        (900, "90.0%", "green"),
        (850, "85.0%", "yellow"),
        (500, "50.0%", "red"),
    ],
)
def test_coverage_badge_is_the_total_coloured_by_its_bar(
    covered: int, message: str, colour: str
) -> None:
    badge = metrics.coverage_badge({"lines": {"count": 1000, "covered": covered}})
    assert badge == {
        "schemaVersion": 1,
        "label": "coverage",
        "message": message,
        "color": colour,
    }


def test_publish_badge_replaces_one_orphan_commit_and_touches_nothing_on_main(
    repo: Path, tmp_path: Path
) -> None:
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(repo, "remote", "add", "origin", str(remote))
    before = _main_state(repo)
    record = {"commit": _SHA, "lines": {"count": 1000, "covered": 980}}
    metrics.publish_badge(record, repo)
    record["lines"]["covered"] = 970
    sha = metrics.publish_badge(record, repo)
    assert _main_state(repo) == before
    assert _git(remote, "rev-parse", "badges").strip() == sha
    assert _git(remote, "rev-list", "--count", "badges").strip() == "1"
    assert _git(remote, "ls-tree", "--name-only", "badges").split() == ["coverage.json"]
    body = json.loads(_git(remote, "show", "badges:coverage.json"))
    assert body["message"] == "97.0%"


# --- the coverage report -------------------------------------------------

# Two crates' files, as coverage.lcov carries them: absolute paths, each
# file's LF and LH counted from its DA lines (test.py's lcov_filter).
_LCOV = """\
SF:{root}/a/src/lib.rs
FN:1,f
DA:1,3
DA:2,0
DA:3,1
LF:3
LH:2
end_of_record
SF:{root}/b/src/x/y.rs
DA:2,5
LF:1
LH:1
end_of_record
"""
_SOURCES = {
    "a/src/lib.rs": "fn f() {\n    if x < y { g() }\n}\n",
    "b/src/x/y.rs": "// y\nfn h() {}\n",
}
_MEMBERS = {"a/": "fb-a", "b/": "fb-b"}
_FLOORS = {
    "total": {"floor": 95.0},
    "crates": {"fb-a": {"floor": 66.6}, "fb-b": {"exempt": "no line"}},
}


def _coverage_record() -> dict:
    return {
        "commit": _SHA,
        "started": "2026-12-11T10:30:00Z",
        "backend": "cuda",
        "preset": "default",
        "lines": {"count": 4, "covered": 3},
        "crates": {
            "fb-a": {"count": 3, "covered": 2},
            "fb-b": {"count": 1, "covered": 1},
        },
    }


def _pages(tmp_path: Path, record: dict | None = None) -> dict[str, str]:
    root = tmp_path / "ws"
    for rel, text in _SOURCES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return metrics.coverage_pages(
        record or _coverage_record(),
        _LCOV.format(root=root),
        root,
        _MEMBERS,
        _FLOORS,
    )


def test_the_report_is_per_crate_then_per_file_then_per_line(tmp_path: Path) -> None:
    pages = _pages(tmp_path)
    assert sorted(pages) == [
        "crates/fb-a.html",
        "crates/fb-b.html",
        "files/a/src/lib.rs.html",
        "files/b/src/x/y.rs.html",
        "index.html",
        "style.css",
    ]
    index = pages["index.html"]
    # The commit and the run's date, each crate against its floor, and the
    # record's total, which is the badge's.
    assert _SHA in index and "2026-12-11 10:30 UTC" in index
    assert re.search(
        r'href="crates/fb-a.html">fb-a</a></td><td class="bar">.*?'
        r'class="fill bad" style="width:66.7%".*?title="floor 66.6%".*?</td>'
        r'<td>2/3</td><td class="bad">66.7%</td><td>66.6%</td>',
        index,
    )
    assert '<td>1/1</td><td class="good">100.0%</td><td>exempt</td>' in index
    assert "<th>3/4</th><th>75.0%</th><th>95.0%</th>" in index
    # Lowest first, the total's ring and tiles, and dark by default.
    assert index.index("fb-a.html") < index.index("fb-b.html")
    assert 'stroke-dasharray="75.00 100"' in index
    assert "<b>1</b><span>lines missed</span>" in index
    assert '<html lang="en" data-theme="dark">' in index
    assert metrics.coverage_badge(_coverage_record())["message"] == "75.0%"
    crate = pages["crates/fb-a.html"]
    assert 'href="../files/a/src/lib.rs.html">a/src/lib.rs</a>' in crate
    # Each counted line marked with its count, an uncounted one plain, the
    # source escaped, and the stylesheet reached from the file's depth.
    page = pages["files/a/src/lib.rs.html"]
    assert 'href="../../../style.css"' in page
    assert '<tr class="hit"><td class="n">1</td><td class="c">3</td>' in page
    assert '<tr class="miss"><td class="n">2</td><td class="c">0</td>' in page
    assert "if x &lt; y" in page
    assert (
        '<tr class=""><td class="n">1</td><td class="c"></td><td><pre>// y'
        in (pages["files/b/src/x/y.rs.html"])
    )


def test_a_report_that_disagrees_with_the_record_is_refused(tmp_path: Path) -> None:
    record = _coverage_record()
    record["crates"]["fb-a"] = {"count": 3, "covered": 3}
    with pytest.raises(metrics.MetricsError, match="fb-a: the report counts"):
        _pages(tmp_path, record)


def test_publish_badge_puts_the_report_under_coverage_in_its_one_commit(
    repo: Path, tmp_path: Path
) -> None:
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(repo, "remote", "add", "origin", str(remote))
    before = _main_state(repo)
    pages = _pages(tmp_path)
    record = _coverage_record()
    metrics.publish_badge(record, repo, pages=pages)
    sha = metrics.publish_badge(record, repo, pages=pages)
    assert _main_state(repo) == before
    assert _git(remote, "rev-parse", "badges").strip() == sha
    assert _git(remote, "rev-list", "--count", "badges").strip() == "1"
    tree = _git(remote, "ls-tree", "-r", "--name-only", "badges").split()
    assert tree == ["coverage.json", *sorted(f"coverage/{p}" for p in pages)]
    assert _git(remote, "show", "badges:coverage/index.html") == pages["index.html"]
    body = json.loads(_git(remote, "show", "badges:coverage.json"))
    assert body["message"] == "75.0%"


# --- the timing page -----------------------------------------------------

_HOST = "Board X"
# The "Slow cases" list as timing_pages reads it: `slow_case` is nightly-only.
_TESTING_MD = "# t\n\n## Slow cases\n\n- `slow_case`, a slow one.\n\n## After\n"
_OLD, _NEW = "a" * 40, "b" * 40


def _night(commit: str, started: str, cases: dict[str, float], **kw) -> dict:
    """A nightly record of _HOST whose cargo cases are `cases`, each
    `<binary>::<case>` to its seconds, `<binary>` `<package> <source>`."""
    record = {
        "schema": 4,
        "kind": "nightly",
        "started": started,
        "host": _HOST,
        "commit": commit,
        "backend": "cuda",
        "preset": "default",
        "gpu": {"name": "card", "driver": "1", "vram_mib": 1},
        "toolchain": {"clang": "23"},
        "build": None,
        "tier4": None,
        "cases": [
            {
                "name": name,
                "binary": "cargo " + name.split("::")[0],
                "status": "pass",
                "seconds": seconds,
            }
            for name, seconds in cases.items()
        ]
        + [
            {
                "name": "tests/pytest/t.py::x",
                "binary": "pytest",
                "status": "pass",
                "seconds": 9.0,
            }
        ],
        "result": "pass",
    }
    record.update(kw)
    return record


_CASES = {
    "fb-a tests/one.rs::fast": 0.5,
    "fb-a tests/one.rs::slow_case": 20.0,
    "fb-a tests/two.rs::mid": 3.0,
    "fb-b src/lib.rs::m::unit": 1.25,
}


def test_the_page_shows_the_nights_crates_binaries_and_cases(tmp_path: Path) -> None:
    build = {
        "mode": "incremental",
        "wrapper": None,
        "cmake_seconds": 10.0,
        "cargo_seconds": 50.0,
        "compiled": 2,
        "fresh": 1,
        "crates": {"fb-a": 30.0, "fb-b": 5.5},
    }
    night = _night(_NEW, "2026-12-11T10:30:00Z", _CASES, build=build)
    pages = metrics.timing_pages(
        [night], _TESTING_MD, _HOST, {"fb-b": ["fb-a", "fb-b"]}
    )
    assert sorted(pages) == [
        "badge.json",
        "crates/fb-a.html",
        "crates/fb-b.html",
        "index.html",
        "style.css",
    ]
    index = pages["index.html"]
    assert _HOST in index and _NEW[:12] in index and "gates nothing" in index
    # Per crate: gate set (the nightly-only case left out), unskipped,
    # binaries, cases, build; the totals are the record's cargo cases'.
    # Each crate's row is its name, its gate-set bar, then the figures,
    # slowest gate set first.
    assert index.index('href="crates/fb-a.html"') < index.index(
        'href="crates/fb-b.html"'
    )
    assert "<td>3.50</td><td>23.50</td><td>2</td><td>3</td><td>30.00</td>" in index
    assert "<td>1.25</td><td>1.25</td><td>1</td><td>1</td><td>5.50</td>" in index
    total = sum(_CASES.values())
    assert (
        f"<th>{total - 20.0:.2f}</th><th>{total:.2f}</th>"
        "<th>3</th><th>4</th><th>35.50</th>"
    ) in index
    # The tiles: the totals and the build, CMake's and cargo's.
    assert f"<b>{total - 20.0:.1f} s</b><span>gate set" in index
    assert "<b>60.0 s</b><span>build" in index
    # The selection's share of the 300 s budget: a bar, then its figures.
    assert '<td>2</td><td>4.75</td><td class="good">2%</td>' in index
    assert 'title="budget 300 s"' in index
    # The README's badge: the slowest selection against the budget.
    assert json.loads(pages["badge.json"]) == {
        "schemaVersion": 1,
        "label": "push gate",
        "message": "5 s of 300 s",
        "color": "brightgreen",
    }
    assert '<a href="../coverage/">coverage</a>' in index

    # A crate opens to its binaries, and each to its cases, slowest first.
    crate = pages["crates/fb-a.html"]
    crate = crate[crate.index("<h2>Cases") :]
    assert crate.index("tests/one.rs</code>") < crate.index("tests/two.rs</code>")
    one = crate[crate.index("tests/one.rs</code>") : crate.index("tests/two.rs</code>")]
    assert one.index("slow_case") < one.index("::fast")
    assert "nightly only" in one


def test_the_timing_badge_is_red_over_the_budget_and_grey_with_no_selection() -> None:
    assert metrics.timing_badge(310.0, 400.0)["color"] == "red"
    assert metrics.timing_badge(250.0, 400.0)["color"] == "yellow"
    assert metrics.timing_badge(None, 400.0)["message"] == "gate set 400 s"


def test_a_planted_pair_renders_in_what_moved_it_with_its_range() -> None:
    later = dict(
        _CASES, **{"fb-a tests/two.rs::mid": 13.0, "fb-a tests/two.rs::added": 0.5}
    )
    old = _night(_OLD, "2026-12-10T10:30:00Z", _CASES)
    new = _night(
        _NEW,
        "2026-12-11T10:30:00Z",
        later,
        gpu={"name": "card", "driver": "2", "vram_mib": 1},
    )
    asked = []

    def log(a: str, b: str) -> list[str]:
        asked.append((a, b))
        return [f"{'c' * 40} the commit that slowed it (#1)"]

    index = metrics.timing_pages(
        [old, new], _TESTING_MD, _HOST, None, log, "https://example.com/o/r"
    )["index.html"]
    moved = index[index.index("<h2>What moved it") :]
    assert asked == [(_OLD, _NEW)]
    assert f'href="https://example.com/o/r/compare/{_OLD}...{_NEW}"' in moved
    assert f"<code>{_OLD[:12]}..{_NEW[:12]}</code>" in moved
    assert f'href="https://example.com/o/r/commit/{"c" * 40}"' in moved
    assert "the commit that slowed it (#1)" in moved
    assert (
        '<span class="pill">binary</span> <code>cargo fb-a tests/two.rs</code></td>'
        "<td>3.00 s to 13.50 s</td>"
    ) in moved
    assert (
        '<span class="pill">case</span> <code>fb-a tests/two.rs::mid</code></td>'
        "<td>3.00 s to 13.00 s</td>"
    ) in moved
    assert '<span class="bad">+10.00 s (+333%)</span>' in moved
    assert (
        '<span class="pill new">new</span> <code>fb-a tests/two.rs::added</code>'
        "</td><td>0.50 s</td>"
    ) in moved
    assert "driver 1 -&gt; 2" in moved
    assert "load" not in moved.split("</p>", 1)[1]


def test_a_total_that_moved_with_every_binary_is_load() -> None:
    old = _night(_OLD, "2026-12-10T10:30:00Z", _CASES)
    new = _night(_NEW, "2026-12-11T10:30:00Z", {k: 3 * v for k, v in _CASES.items()})
    moves = metrics.timing_moves(old, new, {"slow_case"})
    assert moves["load"] == pytest.approx(3.0)
    assert moves["binaries"] == [] and moves["cases"] == []
    index = metrics.timing_pages([old, new], _TESTING_MD, _HOST)["index.html"]
    assert '<span class="load">load: the total moved x3.00' in index


def test_a_whole_binary_is_one_line_and_pushes_compare_what_both_ran() -> None:
    def push(commit: str, started: str, crates: list[str], binaries: dict) -> dict:
        return _night(
            commit,
            started,
            {},
            kind="push",
            tier4={
                "crates": crates,
                "path": "x",
                "seconds": 1.0,
                "skipped": [],
                "binaries": [
                    {
                        "binary": f"cargo {b}",
                        "package": b.split()[0],
                        "cases": 2,
                        "seconds": s,
                    }
                    for b, s in binaries.items()
                ],
            },
        )

    old = push(_OLD, "2026-12-11T01:00:00Z", ["fb-a"], {"fb-a tests/one.rs": 1.0})
    new = push(
        _NEW,
        "2026-12-11T02:00:00Z",
        ["fb-a", "fb-b"],
        {"fb-a tests/one.rs": 1.1, "fb-a tests/new.rs": 4.0, "fb-b src/lib.rs": 50.0},
    )
    moves = metrics.timing_moves(old, new, set())
    # fb-b ran in one push alone, so nothing of it is new.
    assert moves["new"] == [("cargo fb-a tests/new.rs", 4.0, 2)]
    assert moves["binaries"] == [] and moves["removed"] == []


def test_a_push_the_store_answered_whole_is_passed_over_in_what_moved_it() -> None:
    """A push whose every crate the store answered ran nothing, so
    the pushes on either side of it are the pair compared."""

    def push(commit: str, started: str, seconds: float | None) -> dict:
        ran = seconds is not None
        return _night(
            commit,
            started,
            {},
            kind="push",
            tier4={
                "crates": ["fb-a"] if ran else [],
                "path": "x",
                "seconds": seconds or 0.0,
                "binaries": [
                    {
                        "binary": "cargo fb-a tests/one.rs",
                        "package": "fb-a",
                        "cases": 2,
                        "seconds": seconds,
                    },
                    {
                        "binary": "cargo fb-a src/lib.rs",
                        "package": "fb-a",
                        "cases": 2,
                        "seconds": 5.0,
                    },
                ]
                if ran
                else [],
                "skipped": [],
                "cached": []
                if ran
                else [
                    {
                        "crate": "fb-a",
                        "commit": _OLD,
                        "date": "2026-12-11T01:00:00Z",
                        "passed": 2,
                        "ignored": 0,
                    }
                ],
            },
        )

    mid = "c" * 40
    records = [
        push(_OLD, "2026-12-11T01:00:00Z", 1.0),
        push(mid, "2026-12-11T02:00:00Z", None),
        push(_NEW, "2026-12-11T03:00:00Z", 9.0),
    ]
    index = metrics.timing_pages(records, _TESTING_MD, _HOST)["index.html"]
    moved = index[index.index("<h2>What moved it") :]
    assert f"<code>{_OLD[:12]}..{_NEW[:12]}</code>" in moved
    assert mid[:12] not in moved
    assert (
        "<code>cargo fb-a tests/one.rs</code></td><td>1.00 s to 9.00 s</td>"
    ) in moved


def test_publish_pages_keeps_the_branch_one_commit_with_both_reports(
    repo: Path, tmp_path: Path
) -> None:
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(repo, "remote", "add", "origin", str(remote))
    before = _main_state(repo)
    record = _coverage_record()
    metrics.publish_badge(record, repo, pages={"index.html": "cov\n"})
    timing = {f"{metrics.TIMING_DIR}/index.html": "t1\n"}
    keep = (metrics.BADGE_FILE, metrics.COVERAGE_DIR)
    metrics.publish_pages(timing, keep, "badges: timing", repo)
    # The next of each: coverage first, which keeps timing/, then timing.
    metrics.publish_badge(record, repo, pages={"index.html": "cov2\n"})
    files = {f"{metrics.TIMING_DIR}/index.html": "t2\n"}
    sha = metrics.publish_pages(files, keep, "badges: timing", repo)
    assert _main_state(repo) == before
    assert _git(remote, "rev-parse", "badges").strip() == sha
    assert _git(remote, "rev-list", "--count", "badges").strip() == "1"
    tree = _git(remote, "ls-tree", "-r", "--name-only", "badges").split()
    assert tree == ["coverage.json", "coverage/index.html", "timing/index.html"]
    assert _git(remote, "show", "badges:coverage/index.html") == "cov2\n"
    assert _git(remote, "show", "badges:timing/index.html") == "t2\n"


def _timing_tree(tmp_path: Path, repo: Path) -> tuple[dict, Path]:
    """`repo` as the nightly's checkout (a docs/testing.md, an origin), the
    records of _HOST in a metrics worktree beside it: the cfg."""
    (repo / "docs").mkdir()
    (repo / "docs" / "testing.md").write_text(_TESTING_MD)
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(repo, "remote", "add", "origin", str(remote))
    runs = tmp_path / "m" / "runs"
    runs.mkdir(parents=True)
    head = _git(repo, "rev-parse", "HEAD").strip()
    (runs / "2026-12.jsonl").write_text(
        json.dumps(_night(head, "2026-12-11T10:30:00Z", _CASES)) + "\n"
    )
    cfg = {
        "METRICS_HOST": _HOST,
        "PRIMARY_ROOT": str(tmp_path),
        "METRICS_WORKTREE": "m",
        "SLOW_TIER_REPORTS": str(tmp_path / "reports"),
    }
    return cfg, remote


def _stub_gates(monkeypatch: pytest.MonkeyPatch, repo: Path, fails: bool = False):
    calls: list[list[str]] = []

    class IssueError(Exception):
        pass

    def gh(args: list[str], stdin: str | None) -> str:
        calls.append(args)
        if fails:
            raise IssueError("gh workflow: HTTP 403")
        return ""

    monkeypatch.setattr(gates, "REPO_ROOT", repo)
    monkeypatch.setattr(gates, "load_metrics", lambda: metrics)
    monkeypatch.setattr(gates, "timing_selections", lambda: {"fb-a": ["fb-a"]})
    monkeypatch.setattr(
        gates,
        "load_nightly_issue",
        lambda: type(
            "NI",
            (),
            {"gh_runner": staticmethod(lambda cwd: gh), "IssueError": IssueError},
        ),
    )
    return calls


def test_the_nightly_publishes_its_page_beside_coverage_and_tells_pages(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    cfg, remote = _timing_tree(tmp_path, repo)
    dispatched = _stub_gates(monkeypatch, repo)
    metrics.publish_badge(_coverage_record(), repo, pages={"index.html": "cov\n"})
    log = tmp_path / "reports" / "nightly-x.log"
    log.parent.mkdir()
    gates.nightly_timing("nightly", cfg, log)
    tree = _git(remote, "ls-tree", "-r", "--name-only", "badges").split()
    assert "coverage.json" in tree and "coverage/index.html" in tree
    assert "timing/index.html" in tree and "timing/crates/fb-a.html" in tree
    assert _git(remote, "rev-list", "--count", "badges").strip() == "1"
    page = _git(remote, "show", "badges:timing/index.html")
    assert page == (log.with_suffix(".timing") / "index.html").read_text()
    assert '<td>fb-a</td><td class="bar">' in page
    assert '<td>1</td><td>3.50</td><td class="good">1%</td>' in page
    assert dispatched == [["workflow", "run", "docs.yml", "--ref", "main"]]
    assert "nightly: timing: Pages -> docs.yml dispatched" in log.read_text()


def test_a_render_that_fails_is_a_line_and_the_night_goes_on(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    cfg, remote = _timing_tree(tmp_path, repo)
    dispatched = _stub_gates(monkeypatch, repo)

    def broken(*a):
        raise KeyError("started")

    monkeypatch.setattr(metrics, "timing_pages", broken)
    log = tmp_path / "n.log"
    gates.nightly_timing("nightly", cfg, log)
    assert "nightly: timing: not published: KeyError('started')" in log.read_text()
    assert _git(remote, "branch", "--list").strip() == "" and dispatched == []


def test_a_by_hand_render_publishes_nothing(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    cfg, remote = _timing_tree(tmp_path, repo)
    dispatched = _stub_gates(monkeypatch, repo)
    assert gates.cmd_timing(gates.parse(["timing"]), cfg) == 0
    assert (tmp_path / "reports" / "timing" / "crates" / "fb-a.html").is_file()
    assert _git(remote, "branch", "--list").strip() == "" and dispatched == []
