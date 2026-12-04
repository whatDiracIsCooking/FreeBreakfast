"""tools/basis/add_elements.py: what it copies, and what it must not touch.

It is the step that gives data/basis/'s core-valence sets their H and He, so
these cases pin that it copies whole elements from the donor, never
overwrites one the document has, and leaves every other element alone.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

_TOOLS = Path(__file__).resolve().parents[2] / "tools"
_SCRIPT = _TOOLS / "basis" / "add_elements.py"
_spec = importlib.util.spec_from_file_location("add_elements", _SCRIPT)
assert _spec is not None and _spec.loader is not None
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def shell(function_type: str, ell: int, exponent: str) -> dict:
    return {
        "function_type": function_type,
        "region": "",
        "angular_momentum": [ell],
        "exponents": [exponent],
        "coefficients": [["1.0"]],
    }


def target() -> dict:
    """A core-valence set as BSE serves it: from lithium."""
    return {
        "revision_description": "Data from the original Basis Set Exchange",
        "function_types": ["gto"],
        "name": "cc-pCVDZ",
        "elements": {
            "3": {"electron_shells": [shell("gto", 0, "3.0")]},
            "20": {"electron_shells": [shell("gto", 1, "20.0")]},
        },
    }


def donor() -> dict:
    return {
        "name": "cc-pVDZ",
        "elements": {
            "1": {
                "electron_shells": [shell("gto", 0, "1.0")],
                "references": [{"reference_description": "cc-pVDZ"}],
            },
            "2": {"electron_shells": [shell("gto_spherical", 2, "2.0")]},
            "3": {"electron_shells": [shell("gto", 0, "33.0")]},
        },
    }


def test_copies_whole_elements_in_ascending_z() -> None:
    before = target()
    after = copy.deepcopy(before)
    tool.add_elements(after, donor(), [1, 2])

    assert list(after["elements"]) == ["1", "2", "3", "20"]
    assert after["elements"]["1"] == donor()["elements"]["1"]
    assert after["elements"]["2"] == donor()["elements"]["2"]
    for z in ("3", "20"):
        assert after["elements"][z] == before["elements"][z]
    assert after["function_types"] == ["gto", "gto_spherical"]
    assert after["revision_description"] == (
        "Data from the original Basis Set Exchange; "
        "Z = 1, 2 taken from cc-pVDZ by tools/basis/add_elements.py"
    )
    assert after["name"] == "cc-pCVDZ"


def test_never_overwrites_and_never_invents() -> None:
    document = target()
    untouched = copy.deepcopy(document)
    with pytest.raises(tool.AddError, match="already defines"):
        tool.add_elements(document, donor(), [1, 3])
    with pytest.raises(tool.AddError, match="does not define"):
        tool.add_elements(document, donor(), [1, 4])
    assert document == untouched


def test_parses_lists_and_ranges() -> None:
    assert tool.parse_elements("1,2") == [1, 2]
    assert tool.parse_elements("5,1-3") == [1, 2, 3, 5]
    for bad in ("H", "0", "3-1", ""):
        with pytest.raises(tool.AddError):
            tool.parse_elements(bad)


def test_main_writes_in_place_and_a_second_run_fails(tmp_path, capsys) -> None:
    path, source = tmp_path / "cc-pCVDZ.json", tmp_path / "cc-pVDZ.json"
    path.write_text(json.dumps(target()))
    source.write_text(json.dumps(donor()))
    argv = [str(path), "--from", str(source), "--elements", "1-2"]

    assert tool.main(argv) == 0
    written = path.read_text()
    assert list(json.loads(written)["elements"]) == ["1", "2", "3", "20"]
    assert written.endswith("}\n")

    assert tool.main(argv) == 1
    assert "already defines" in capsys.readouterr().err
    assert path.read_text() == written


def test_the_carried_core_valence_sets_are_the_valence_sets_on_h_and_he() -> None:
    """data/basis/'s two files: H and He the donor's entries, and the note."""
    basis = _TOOLS.parent / "data" / "basis"
    for zeta in ("D", "T"):
        core = json.loads((basis / f"cc-pCV{zeta}Z.json").read_text())
        valence = json.loads((basis / f"cc-pV{zeta}Z.json").read_text())
        for z in ("1", "2"):
            assert core["elements"][z] == valence["elements"][z]
        assert core["revision_description"].endswith(
            f"Z = 1, 2 taken from cc-pV{zeta}Z by tools/basis/add_elements.py"
        )
        assert [int(z) for z in core["elements"]] == [*range(1, 19), 20]
