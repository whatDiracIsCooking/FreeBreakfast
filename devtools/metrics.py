#!/usr/bin/env python3
"""The metrics recorder (docs/testing.md "Metrics").

One run becomes one JSON record, on one line, appended to
runs/YYYY-MM.jsonl on the orphan branch `metrics`, which is written through
its own worktree (METRICS_WORKTREE in devtools/config.sh, under the primary
checkout) and never through main's tree or index. The branch and the
worktree are created on first use.

The record is read from what the run already wrote:

  junit_cases   pytest's --junitxml (junit_family=xunit1, which carries
                each case's file), a generator rerun's wait for its lock
                out of its case's seconds and in its `wait`
  probe         the card, and the toolchain the CMake build directory was
                configured with

and make_record puts them together, with the cargo cases test.py reads from
cargo test's own output (each timed by libtest, under case_runner.py), the
run's peaks (device_memory samples each card), and tier 4's build and test
run (test.py's cargo_tier4), under the documented field names; append
writes it. over_bar and over_budget read a record back against
docs/testing.md's "Slow cases" list (slow_case_list), test.py slow-cases's
check: a case over the bar, a binary over its budget.
The nightly and the push gate (test.py's push_record) are
its callers. append_mutants writes a crate's kill
matrix from the mutant round (devtools/mutants.py) to mutants/YYYY-MM.jsonl
on the same branch, through the same worktree and lock, and
append_coverage a coverage run's per-crate table (test.py coverage, which
the nightly runs) to coverage/YYYY-MM.jsonl.

Standard library only, like test.py: it runs under a bare python3.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

# This file is the entry alone. The recorder is the package beside it,
# devtools/metricspy/, a module per job: the run's outputs and the probe in
# machine.py, the record and the slow-case bar in record.py, the `metrics`
# branch in branch.py, the coverage badge and report in coverage_pages.py, the
# timing page in timing_pages.py. Every name of the package is a name of this
# module too.


def load_package() -> ModuleType:
    """The package beside this file, loaded by path: under `python3 -I`, or a
    test's loader, devtools/ is not on sys.path."""
    name = "metricspy"
    if name not in sys.modules:
        directory = Path(__file__).resolve().parent / name
        spec = importlib.util.spec_from_file_location(
            name, directory / "__init__.py", submodule_search_locations=[str(directory)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


metricspy = load_package()
for _module in metricspy.MODULES:
    globals().update({k: v for k, v in vars(_module).items() if not k.startswith("__")})
