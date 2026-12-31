"""The store of generator reruns' passes (docs/testing.md, "The generator
reruns"; tests/pytest/rerun_store.py): what answers a case, that each part
of its key, changed, runs the generator again, that only a whole pass is
stored, and that the weekly's generator leg reruns every generator whatever
is stored. Over a planted checkout with a generator of its own; nothing here
imports PySCF."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

import pytest
import rerun
import rerun_store

HERE = Path(__file__).resolve().parent
_ROOT = HERE.parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_rerun_store", _ROOT / "devtools" / "test.py")

# The planted checkout's files. The generator reaches an input each way a
# real one does: a module imported at its top, one imported on use, a file, a
# directory's listing, a file it does without, and a file read in a forked
# and in a spawned process.
FILES = {
    "uv.lock": "numpy 2.0\n",
    "tools/emit/generator.py": """\
import json, multiprocessing, os, sys
from pathlib import Path

import top
import worker

DATA = Path(__file__).parents[2] / "data"
if __name__ == "__main__":
    import lazy

    with open(os.environ["FAKE_RUNS"], "a") as runs:
        runs.write("ran\\n")
    if (os.environ.get("FAKE_FAILS")):
        raise SystemExit(3)
    if (os.environ.get("FAKE_STARTS")):
        import subprocess

        subprocess.run(["true"], check=True)
    total = top.VALUE + lazy.VALUE + json.loads((DATA / "input.json").read_text())
    total += len(list((DATA / "listed").glob("*.json")))
    try:
        total += json.loads((DATA / "optional.json").read_text())
    except FileNotFoundError:
        pass
    for method in ("fork", "spawn"):
        with multiprocessing.get_context(method).Pool(1) as pool:
            total += pool.apply(worker.read, (str(DATA / f"{method}.json"),))
    Path(sys.argv[1]).write_text(json.dumps(total))
""",
    "tools/emit/top.py": "import deep\n\nVALUE = deep.VALUE\n",
    "tools/emit/deep.py": "VALUE = 1\n",
    "tools/emit/lazy.py": "VALUE = 2\n",
    "tools/emit/worker.py": """\
import json


def read(path):
    with open(path) as f:
        return json.load(f)
""",
    "tools/emit/unread.py": "VALUE = 0\n",
    "data/input.json": "3",
    "data/fork.json": "4",
    "data/spawn.json": "5",
    "data/listed/one.json": "0",
    "data/manifest.json": '{"answer": 16}',
    "data/committed.json": "16",
    "data/unread.json": "0",
    "tests/pytest/conftest.py": """\
from rerun import pytest_runtest_call, pytest_runtest_logreport
""",
    "tests/pytest/helper.py": "BAR = 0.5\n",
    "tests/pytest/test_fake.py": """\
import json
import os
from pathlib import Path

import pytest
import rerun
from helper import BAR

ROOT = Path(__file__).parents[2]
MANIFEST = json.loads((ROOT / "data" / "manifest.json").read_text())


@pytest.fixture
def scratch(tmp_path):
    yield tmp_path
    assert not os.environ.get("FAKE_TEARDOWN_FAILS")


def test_the_generator_reproduces_the_file(scratch):
    out = scratch / "out.json"
    rerun.rerun(ROOT / "tools" / "emit" / "generator.py", out, seconds=60)
    fresh = json.loads(out.read_text())
    if os.environ.get("FAKE_SKIPS"):
        pytest.skip("asked to")
    committed = json.loads((ROOT / "data" / "committed.json").read_text())
    assert abs(fresh - committed) < BAR and abs(fresh - MANIFEST["answer"]) < BAR
""",
}
CASE = "tests/pytest/test_fake.py::test_the_generator_reproduces_the_file"
# The lines' word on a run nothing answered.
FIRST = "ran: no stored pass"


class Ran(NamedTuple):
    """One pytest run of the planted checkout."""

    # Its case's outcome and what the store said of it, by the case's line.
    outcome: str
    said: str | None
    # Whether the generator's process ran.
    child: bool
    # The run's cases as the nightly's record holds them.
    cases: list[dict]
    log: str


class Fake:
    """A planted checkout with the runner of this one, and its store."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.root = base / "repo"
        # In the git directory, as the real one: a file of the checkout's.
        self.store = self.root / ".git" / "fb-rerun-passes"

    def plant(self) -> None:
        for name, text in FILES.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        for name in ("rerun.py", "rerun_store.py"):
            shutil.copy(HERE / name, self.root / "tests" / "pytest" / name)
        shutil.copytree(
            rerun_store.TRACER,
            self.root / "tests" / "pytest" / rerun_store.TRACER.name,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        (self.root / "pytest.ini").write_text("[pytest]\n")
        for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "planted"]):
            self.git(*args)

    def git(self, *args: str) -> str:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        cmd = ["git", "-C", str(self.root), *who, "-c", "commit.gpgsign=false", *args]
        return subprocess.run(
            cmd, env=env, check=True, capture_output=True, text=True
        ).stdout.strip()

    def run(self, **variables: str) -> Ran:
        """The planted suite as the nightly runs one: case_lines, a JUnit
        report and the store."""
        runs, junit = self.base / "runs", self.base / "junit.xml"
        runs.unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("FB_RERUN_")}
        env |= {
            "PYTHONPATH": str(gates.PYTEST_PLUGINS),
            "TMPDIR": str(self.base),
            "FAKE_RUNS": str(runs),
            rerun_store.STORE: str(self.store),
            **variables,
        }
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "case_lines"]
        cmd += ["-p", "no:cacheprovider", "--rootdir", str(self.root)]
        cmd += [f"--junitxml={junit}", "-o", "junit_family=xunit1"]
        log = self.base / "log"
        with log.open("w") as out:
            subprocess.run(
                [*cmd, "tests/pytest"],
                cwd=self.root,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                check=False,
            )
        lines = gates.pytest_lines(log)
        assert list(lines.finished) == [CASE], log.read_text()
        cases = gates.load_metrics().junit_cases(junit)
        assert [c.get("answered") for c in cases] == [
            c.get("answered") for c in lines.cases()
        ]
        return Ran(
            lines.finished[CASE][0],
            lines.stores.get(CASE),
            runs.exists(),
            cases,
            log.read_text(),
        )

    def entries(self) -> list[Path]:
        """Every file of the store, a half-written one too."""
        return sorted(self.store.iterdir()) if self.store.is_dir() else []

    def age(self, days: float) -> None:
        """The stored pass, dated `days` ago."""
        (path,) = self.entries()
        then = time.gmtime(time.time() - days * 86400)
        entry = json.loads(path.read_text())
        entry["date"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", then)
        path.write_text(json.dumps(entry))


@pytest.fixture(scope="module")
def passed(tmp_path_factory: pytest.TempPathFactory) -> Fake:
    """A planted checkout whose case has passed once and is stored."""
    fake = Fake(tmp_path_factory.mktemp("passed"))
    fake.plant()
    ran = fake.run()
    assert (ran.outcome, ran.said, ran.child) == ("passed", FIRST, True), ran.log
    assert len(fake.entries()) == 1
    return fake


@pytest.fixture
def fake(passed: Fake, tmp_path: Path) -> Fake:
    """A copy of it for one case to change."""
    shutil.copytree(passed.base, tmp_path / "copy", symlinks=True)
    return Fake(tmp_path / "copy")


def test_an_unchanged_generator_is_answered_from_the_store(fake: Fake) -> None:
    (stored,) = fake.entries()
    before = stored.read_bytes()
    # What nothing read may change, and the commit with it.
    (fake.root / "data" / "unread.json").write_text("1")
    (fake.root / "tools" / "emit" / "unread.py").write_text("VALUE = 1\n")
    (fake.root / "tools" / "emit" / "new.py").write_text("VALUE = 1\n")
    commit = fake.git("rev-parse", "HEAD")
    fake.git("commit", "-qam", "another")
    ran = fake.run()
    assert (ran.outcome, ran.child) == ("passed", False), ran.log
    assert ran.said == f"answered from the store: passed at {commit[:12]}"
    # In the night's record, a pass that names the commit it stands on.
    (case,) = ran.cases
    assert (case["status"], case["answered"]) == ("pass", commit[:12])
    assert "wait" not in case
    # An answer is no pass: the entry keeps its date, so it ages.
    assert stored.read_bytes() == before


CHANGES = {
    "the generator": "tools/emit/generator.py",
    "a module it imports": "tools/emit/top.py",
    "a module that one imports": "tools/emit/deep.py",
    "a module it imports on use": "tools/emit/lazy.py",
    "an input": "data/input.json",
    "an input a forked process reads": "data/fork.json",
    "an input a spawned process reads": "data/spawn.json",
    "a file that was not there": "data/optional.json",
    "a file in a directory it lists": "data/listed/two.json",
    "the committed file": "data/committed.json",
    "the manifest the test module reads": "data/manifest.json",
    "the test module": "tests/pytest/test_fake.py",
    "a module it takes its bar from": "tests/pytest/helper.py",
    "the runner": "tests/pytest/rerun.py",
    "the store": "tests/pytest/rerun_store.py",
    "the tracer": "tests/pytest/rerun_trace/sitecustomize.py",
    "the lock": "uv.lock",
}


@pytest.mark.parametrize("path", CHANGES.values(), ids=CHANGES.keys())
def test_a_change_to_anything_the_case_read_runs_the_generator(
    fake: Fake, path: str
) -> None:
    """A blank after each file's text: a JSON file's value and a module's
    code stay, so the case passes and its pass takes the old one's place."""
    file = fake.root / path
    file.write_text(f"{file.read_text()}\n" if file.exists() else "0")
    if path.endswith("two.json"):
        # One more file listed is one more in the generator's sum.
        (fake.root / "data" / "committed.json").write_text("17")
        (fake.root / "data" / "manifest.json").write_text('{"answer": 17}')
    ran = fake.run()
    assert (ran.outcome, ran.child) == ("passed", True), ran.log
    named = {path, str(Path(path).parent)} | (
        {"data/committed.json", "data/manifest.json"} if "two" in path else set()
    )
    assert ran.said in {f"ran: {p} changed" for p in named}
    again = fake.run()
    assert (again.outcome, again.child) == ("passed", False), again.log


def test_a_changed_input_that_breaks_the_reference_fails_and_stores_nothing(
    fake: Fake,
) -> None:
    before = [p.read_bytes() for p in fake.entries()]
    (fake.root / "data" / "input.json").write_text("30")
    for _ in range(2):
        ran = fake.run()
        assert (ran.outcome, ran.child) == ("failed", True), ran.log
    assert [p.read_bytes() for p in fake.entries()] == before


@pytest.mark.parametrize(
    ("how", "outcome"),
    [
        ("FAKE_FAILS", "failed"),
        ("FAKE_TEARDOWN_FAILS", "failed"),
        ("FAKE_SKIPS", "skipped"),
    ],
)
def test_only_a_whole_pass_is_stored(fake: Fake, how: str, outcome: str) -> None:
    shutil.rmtree(fake.store)
    ran = fake.run(**{how: "1"})
    assert (ran.outcome, ran.said, ran.child) == (outcome, FIRST, True), ran.log
    assert fake.entries() == []


def test_a_pass_with_an_input_not_known_is_not_stored(fake: Fake) -> None:
    """A program that is no Python has no trace: what it read is not known."""
    shutil.rmtree(fake.store)
    ran = fake.run(FAKE_STARTS="1")
    assert (ran.outcome, ran.child) == ("passed", True), ran.log
    assert ran.said == f"{FIRST}; not stored: a generator started true"
    assert fake.entries() == []


def test_the_weeklys_switch_runs_the_generator_with_a_stored_pass_present(
    fake: Fake,
) -> None:
    fake.age(6)
    (stored,) = fake.entries()
    before = json.loads(stored.read_text())
    ran = fake.run(FB_RERUN_ALL="1")
    assert (ran.outcome, ran.child) == ("passed", True), ran.log
    assert ran.said == "ran: every generator reruns"
    # And its pass is the one the nights after are answered from.
    assert json.loads(stored.read_text())["date"] > before["date"]
    assert not fake.run().child


def test_a_pass_older_than_a_week_answers_nothing(fake: Fake) -> None:
    fake.age(6.9)
    assert not fake.run().child
    fake.age(7.1)
    ran = fake.run()
    assert ran.child and ran.said == "ran: its stored pass is over 7 days old"


def test_a_library_variable_is_part_of_the_key(fake: Fake) -> None:
    ran = fake.run(PYSCF_MAX_MEMORY="100")
    assert ran.child and ran.said == "ran: variables changed"


# --- the parts of the key that are no file ----------------------------------

COMMAND = ["tools/emit/generator.py", "--out", "<outside>"]
CONTEXT = {
    "threads": 8,
    "python": "3.12.3",
    "machine": "x86_64",
    "installed": "abc",
    "variables": {},
    "pyscf_conf": [None, None],
}


def _entry(**changes: object) -> dict:
    return {
        "case": "a::case",
        "commit": "0" * 40,
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commands": [COMMAND],
        "context": CONTEXT,
        "reads": {"read": [["uv.lock", rerun_store.digest(_ROOT / "uv.lock")]]},
        **changes,
    }


@pytest.fixture
def answering(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(rerun_store.ALL, raising=False)


@pytest.mark.parametrize("part", CONTEXT)
def test_each_part_of_the_key_that_is_no_file_runs_the_generator(
    tmp_path: Path, answering: None, part: str
) -> None:
    rerun_store.save(tmp_path, _entry())
    assert rerun_store.lookup(tmp_path, "a::case", COMMAND, CONTEXT).commit
    now = {**CONTEXT, part: "another"}
    answer = rerun_store.lookup(tmp_path, "a::case", COMMAND, now)
    assert answer == (None, f"{part} changed")


def test_the_context_is_what_the_key_names() -> None:
    assert set(rerun_store.context(rerun.THREADS, rerun.POOLS)) == set(CONTEXT)


def test_another_command_runs_the_generator(tmp_path: Path, answering: None) -> None:
    rerun_store.save(tmp_path, _entry())
    answer = rerun_store.lookup(tmp_path, "a::case", [*COMMAND, "--more"], CONTEXT)
    assert answer == (None, "its command changed")


@pytest.mark.parametrize(
    "text",
    [
        "",
        '{"case": "a::case"',
        "[]",
        json.dumps(_entry(case="another::case")),
        json.dumps(_entry(reads={})),
        json.dumps(_entry(commands=[])),
        json.dumps(_entry(date="yesterday")),
    ],
    ids=["empty", "cut", "a list", "another's", "no reads", "no command", "no date"],
)
def test_an_entry_that_cannot_be_read_answers_nothing(
    tmp_path: Path, answering: None, text: str
) -> None:
    rerun_store.entry_path(tmp_path, "a::case").write_text(text)
    answer = rerun_store.lookup(tmp_path, "a::case", COMMAND, CONTEXT)
    assert answer == (None, "its stored pass cannot be read")


def test_an_entry_is_written_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answering: None
) -> None:
    """A writer stopped before its rename leaves the entry that was there."""
    rerun_store.save(tmp_path, _entry())

    def stopped(self: Path, target: Path) -> None:
        raise OSError("stopped")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", stopped)
        with pytest.raises(OSError, match="stopped"):
            rerun_store.save(tmp_path, _entry(commit="1" * 40))
    answer = rerun_store.lookup(tmp_path, "a::case", COMMAND, CONTEXT)
    assert answer.commit == "0" * 40


# --- the nightly's and the weekly's side ------------------------------------


def test_the_nightly_reads_the_store_and_the_weekly_reruns_every_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(rerun_store.ALL, "1")
    night, week = gates.pytest_env(answer=True), gates.pytest_env(answer=False)
    where = gates.gate_store().with_name(gates.RERUN_STORE)
    assert night[rerun_store.STORE] == week[rerun_store.STORE] == str(where)
    assert where.parent == gates.gate_store().parent
    assert rerun_store.ALL not in night
    assert week[rerun_store.ALL] == "1"
    # One spelling on each side of what a line says.
    answer = f"{gates.ANSWERED}0123456789ab"
    assert gates.load_metrics().ANSWERED == gates.ANSWERED
    assert f"{gates.ANSWERED}{{commit[:12]}}" in (HERE / "rerun_store.py").read_text()
    lines = gates.PytestLines({}, [], {}, {"a": answer, "b": FIRST})
    assert lines.answered() == {"a": "0123456789ab"}


def test_no_run_but_the_two_has_a_store() -> None:
    """CI and a run by hand set no FB_RERUN_STORE, so every rerun runs."""
    for path in (_ROOT / ".github" / "workflows").glob("*.yml"):
        assert "FB_RERUN" not in path.read_text(), path


def test_the_generator_leg_takes_every_module_that_reruns_a_generator() -> None:
    modules = gates.rerun_modules()
    calls = {
        f"tests/pytest/{p.name}"
        for p in HERE.glob("test_*.py")
        if re.search(r"^    .*\brerun\($|^    .*\brerun\([A-Z]", p.read_text(), re.M)
        and p.name not in ("test_rerun.py", Path(__file__).name)
    }
    assert "tests/pytest/test_casscf_cubic_reference.py" in modules
    assert calls == set(modules)


def _leg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lines: list[str], rc: int = 0
) -> tuple[object, list[tuple[list[str], dict[str, str]]]]:
    """The leg over two modules, its pytest a recorded run of `lines`."""
    ran = []

    def run(cmd: list[str], env: dict[str, str], log: Path) -> int:
        ran.append((cmd, env))
        with log.open("a") as f:
            f.writelines(f"{line}\n" for line in lines)
        return rc

    monkeypatch.setattr(gates, "find_pytest", lambda cfg: "/venv/bin/pytest")
    monkeypatch.setattr(gates, "rerun_modules", lambda: ["a.py", "b.py"])
    monkeypatch.setattr(gates, "run_logged", run)
    log = tmp_path / "w.log"
    # An earlier line of the week's log is no case of this leg.
    log.write_text("pytest: finished failed 1.00s old.py::t\n")
    cfg = {"JOBS": "8", "VENV_PATHS": ".venv"}
    return gates.weekly_generators("weekly", cfg, log), ran


def test_the_generator_leg_reruns_each_and_passes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lines = [
        "pytest: finished passed 9.00s waited 1.00s [ran: every generator"
        " reruns] a.py::t",
        "pytest: finished passed 0.01s a.py::fast",
        "pytest: finished passed 9.00s waited 0.00s b.py::t",
    ]
    leg, [(cmd, env)] = _leg(monkeypatch, tmp_path, lines)
    assert leg == (0, 3, 2, [])
    assert cmd[-2:] == ["a.py", "b.py"] and env[rerun_store.ALL] == "1"


def test_a_generator_that_did_not_rerun_fails_the_leg_by_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A skip (no PySCF) is no pass, and neither is a case in flight."""
    lines = [
        "pytest: finished skipped 0.01s a.py::t",
        "pytest: finished passed 9.00s waited 0.00s b.py::t",
        "pytest: started b.py::hung",
    ]
    leg, _ = _leg(monkeypatch, tmp_path, lines)
    assert leg.rc == 1
    assert leg.failed == [
        "a.py::t: skipped",
        "b.py::hung: started and never finished",
        "a.py: no generator ran",
    ]


def test_the_plan_names_the_generator_leg(capsys: pytest.CaptureFixture[str]) -> None:
    assert gates.main(["weekly", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "7. generators: pytest, no card, over every module" in out
    assert "none answered from the store" in out and "8. mutants: " in out
