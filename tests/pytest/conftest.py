"""`monkeypatch` for the gates' tests: a name patched on devtools/test.py is
patched in devtools/testpy/ too.

devtools/test.py is the entry point and holds every name of its package,
devtools/testpy/; the code that reads a name is a module of the package,
which holds the name itself or imports it. A test that loads the entry by
path and patches `gates.run_captured` means the name wherever the gates read
it, so the patch is made on the entry and on each module that holds the name,
and undone with it.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

_ENTRY = Path(__file__).resolve().parents[2] / "devtools" / "test.py"


def is_entry(target: object) -> bool:
    """Whether `target` is devtools/test.py, loaded under any name."""
    return (
        isinstance(target, ModuleType)
        and getattr(target, "__file__", None) == str(_ENTRY)
        and hasattr(target, "testpy")
    )


class GatesMonkeyPatch(pytest.MonkeyPatch):
    """pytest's MonkeyPatch, its `setattr` on the entry module made on the
    package's modules that hold the name too."""

    def setattr(self, target, *args, **kwargs) -> None:
        super().setattr(target, *args, **kwargs)
        if len(args) == 2 and is_entry(target):
            name, value = args
            for module in target.testpy.MODULES:
                if name in vars(module):
                    super().setattr(module, name, value)


@pytest.fixture
def monkeypatch() -> Iterator[GatesMonkeyPatch]:
    patch = GatesMonkeyPatch()
    yield patch
    patch.undo()
