"""The gates behind devtools/test.py, a module per job (docs/testing.md,
"Gates").

devtools/test.py is the entry point and holds the usage; it loads this
package by path. `MODULES` is every module, each after the ones it imports.
"""

from __future__ import annotations

from . import (
    asan,
    cargo,
    case_runner,
    cli,
    cores,
    coverage,
    cross_backend,
    gate_store,
    generators,
    libtest,
    memcheck,
    miri,
    nightly,
    pr,
    props,
    push,
    pytest_half,
    selection,
    shared,
    slow_cases,
    tier4,
    timing_page,
    weekly,
)

MODULES = (
    libtest,
    shared,
    case_runner,
    cargo,
    selection,
    gate_store,
    pytest_half,
    generators,
    slow_cases,
    tier4,
    push,
    pr,
    coverage,
    timing_page,
    cores,
    cross_backend,
    nightly,
    memcheck,
    asan,
    props,
    miri,
    weekly,
    cli,
)
