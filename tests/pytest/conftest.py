"""`monkeypatch` for the gates' tests: a name patched on devtools/test.py is
patched in devtools/testpy/ too, and one patched on devtools/metrics.py in
devtools/metricspy/.

devtools/test.py is the entry point and holds every name of its package,
devtools/testpy/; the code that reads a name is a module of the package,
which holds the name itself or imports it. A test that loads the entry by
path and patches `gates.run_captured` means the name wherever the gates read
it, so the patch is made on the entry and on each module that holds the name,
and undone with it. devtools/metrics.py and devtools/metricspy/ are the same
pair.

And rerun.py's hooks, which put a generator rerun's wait for its lock and
the store's answer on the case's report, and store its pass
(docs/testing.md, "The generator reruns").
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
from rerun import (  # noqa: F401 -- the hooks, registered here
    pytest_runtest_call,
    pytest_runtest_logreport,
)

_DEVTOOLS = Path(__file__).resolve().parents[2] / "devtools"
# Each entry's file, with the attribute that holds its package.
_ENTRIES = {
    str(_DEVTOOLS / "test.py"): "testpy",
    str(_DEVTOOLS / "metrics.py"): "metricspy",
}


def is_entry(target: object) -> bool:
    """Whether `target` is devtools/test.py or devtools/metrics.py, loaded
    under any name."""
    if not isinstance(target, ModuleType):
        return False
    package = _ENTRIES.get(getattr(target, "__file__", None))
    return package is not None and hasattr(target, package)


class GatesMonkeyPatch(pytest.MonkeyPatch):
    """pytest's MonkeyPatch, its `setattr` on an entry module made on its
    package's modules that hold the name too."""

    def setattr(self, target, *args, **kwargs) -> None:
        super().setattr(target, *args, **kwargs)
        if len(args) == 2 and is_entry(target):
            name, value = args
            for module in getattr(target, _ENTRIES[target.__file__]).MODULES:
                if name in vars(module):
                    super().setattr(module, name, value)


@pytest.fixture
def monkeypatch() -> Iterator[GatesMonkeyPatch]:
    patch = GatesMonkeyPatch()
    yield patch
    patch.undo()
