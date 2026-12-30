"""The recorder behind devtools/metrics.py, a module per job (docs/testing.md,
"Metrics").

devtools/metrics.py is the entry and holds the overview; it loads this
package by path. `MODULES` is every module, each after the ones it imports.
"""

from __future__ import annotations

from . import branch, coverage_pages, machine, record, timing_pages

MODULES = (machine, record, branch, coverage_pages, timing_pages)
