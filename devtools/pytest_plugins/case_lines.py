"""The nightly's pytest plugin (docs/testing.md, "The nightly"): one line
when each case starts and one when it finishes, flushed as they happen, so
a run killed from outside (the phase's deadline, a SIGKILL, the unit's
backstop) still shows which cases were in flight: started, never
finished. test.py's python_half loads it by `-p case_lines` with this
directory on PYTHONPATH, and reads the lines back (pytest_lines).

    pytest: started <node id>
    pytest: finished <outcome> <seconds>s <node id>

The node id is last, since a parametrized one can hold spaces. A case
whose generator reruns waited for their lock (tests/pytest/rerun.py's
`rerun_wait` property) has the wait out of its seconds and beside them:

    pytest: finished <outcome> <seconds>s waited <seconds>s <node id>

and one whose run has a store of reruns' passes says what it answered, or
why the generator ran (its `rerun_store` property), before the node id:

    pytest: finished <outcome> <seconds>s [<what the store said>] <node id>

`<outcome>` is `passed`, `failed`, `skipped`, or `timeout`: a case
pytest-timeout ended at its timeout. Under xdist the hooks run in the
controller, which hears of each case from its worker as it starts and
ends. Standard library and pytest only.
"""

from __future__ import annotations

import pytest

STARTED = "pytest: started"
FINISHED = "pytest: finished"
# pytest-timeout's failure message (its PYTEST_FAILURE_MESSAGE).
TIMEOUT = "from pytest-timeout"
# A report's property: the seconds the case's generator reruns waited for
# their lock (tests/pytest/rerun.py's WAIT).
RERUN_WAIT = "rerun_wait"
# Another: what the store of reruns' passes said of the case (its STORED).
RERUN_STORE = "rerun_store"


class CaseLines:
    def __init__(self, config: pytest.Config) -> None:
        self.config = config
        # Each case's worst outcome and its seconds over its phases.
        self.cases: dict[str, tuple[str, float]] = {}

    def say(self, line: str) -> None:
        reporter = self.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is None:
            print(line, flush=True)
            return
        # A line of its own, after any progress letters `-q` left on the
        # current one.
        tw = reporter._tw
        if tw.width_of_current_line:
            tw.line()
        tw.line(line)
        tw.flush()

    def pytest_runtest_logstart(self, nodeid: str, location) -> None:
        self.cases[nodeid] = ("passed", 0.0)
        self.say(f"{STARTED} {nodeid}")

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        outcome, seconds = self.cases.get(report.nodeid, ("passed", 0.0))
        seconds += report.duration
        if report.failed:
            text = str(report.longrepr) if report.longrepr is not None else ""
            outcome = "timeout" if TIMEOUT in text else "failed"
        elif report.skipped and outcome == "passed":
            outcome = "skipped"
        self.cases[report.nodeid] = (outcome, seconds)
        if report.when == "teardown":
            waits = [float(v) for k, v in report.user_properties if k == RERUN_WAIT]
            work = max(seconds - sum(waits), 0.0)
            waited = f" waited {sum(waits):.2f}s" if waits else ""
            said = [str(v) for k, v in report.user_properties if k == RERUN_STORE]
            store = f" [{said[0]}]" if said else ""
            line = f"{FINISHED} {outcome} {work:.2f}s{waited}{store}"
            self.say(f"{line} {report.nodeid}")


def pytest_configure(config: pytest.Config) -> None:
    # The controller's alone: an xdist worker reports to it, and a line of
    # the worker's own would reach no log.
    if not hasattr(config, "workerinput"):
        config.pluginmanager.register(CaseLines(config), "case_lines_lines")
