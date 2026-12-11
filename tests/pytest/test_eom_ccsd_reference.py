"""cc/gpu/tests/data/eom_ccsd.json, the EOM-CCSD energies' generated
references (`eom_ccsd_reference.py`, #3481; moved from `steps/tests/data/`
by #3676, its recorded `generator` that path): the file held to its inputs,
the SHA-256 of each file it read recomputed, its geometries to the run
directories' XYZ files, its SCFs to theirs and the water's CCSD to
`ccsd.json`'s, with the standard library alone; and, where PySCF is
installed, to the generator's own cases and constants. Nothing here
recomputes an energy; the PySCF run is the generator's, by hand.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "steps" / "tests" / "data"
CC_DATA = ROOT / "cc" / "gpu" / "tests" / "data"
REFERENCE = json.loads((CC_DATA / "eom_ccsd.json").read_text())
# The XYZ reader's bohr, CODATA 2018, in Angstrom.
BOHR = 0.529177210903
# Both SCFs stop at 1e-12 Eh and a commutator of 1e-10: ten times the
# orbitals' error, `mp2.json`'s bar (`docs/mp2.md`, "The bars").
SCF_BAR = 1e-9
# Both CCSDs stop at an energy change of 1e-11 Eh (#3481's acceptance).
CCSD_BAR = 1e-10
# A geometry read back from its XYZ file, bohr: the Angstrom's 16 digits.
GEOMETRY_BAR = 1e-10


def test_the_inputs_are_the_files_it_read():
    assert REFERENCE["generator"] == "steps/tests/data/eom_ccsd_reference.py"
    for path, digest in REFERENCE["inputs"].items():
        found = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        assert found == digest, f"{path} changed: rerun the generator"


def test_the_cases_are_the_run_directories():
    assert [c["name"] for c in REFERENCE["cases"]] == ["h2o_ccpvdz", "h2co_ccpvdz_fc"]
    for case in REFERENCE["cases"]:
        xyz = DATA / "runs" / f"{case['run']}.xyz"
        assert str(xyz.relative_to(ROOT)) in REFERENCE["inputs"], case["name"]
        lines = xyz.read_text().splitlines()
        atoms = [line.split() for line in lines[2 : 2 + int(lines[0])]]
        assert [a[0] for a in atoms] == [a["symbol"] for a in case["atoms"]]
        for theirs, ours in zip(atoms, case["atoms"], strict=True):
            for x, y in zip(theirs[1:], ours["coord"], strict=True):
                assert abs(float(x) / BOHR - y) < GEOMETRY_BAR, case["name"]
        scf = json.loads((DATA / "runs" / case["run"] / "scf.json").read_text())
        assert abs(case["scf_energy"] - scf["energy"]) < SCF_BAR, case["name"]


def test_the_water_is_ccsd_jsons():
    ccsd = json.loads((CC_DATA / "ccsd.json").read_text())
    (theirs,) = [c for c in ccsd["cases"] if c["name"] == "h2o_ccpvdz"]
    (ours,) = [c for c in REFERENCE["cases"] if c["name"] == "h2o_ccpvdz"]
    for key in ("run", "atoms", "basis", "aux_basis", "charge", "frozen", "naux"):
        assert ours[key] == theirs[key], key
    assert abs(ours["e_corr"] - theirs["e_corr"]) < CCSD_BAR


def test_each_case_converged_and_states_its_config():
    roots = REFERENCE["roots"]
    for case in REFERENCE["cases"]:
        name = case["name"]
        config = case["config"]
        assert config["eom"] == {"roots": roots, "tolerance": 1e-9}, name
        assert config["ccsd"]["amplitude_tolerance"] == 1e-10, name
        assert config["ccsd"]["frozen_core"] == (case["frozen"] > 0), name
        v = case["ccsd_convergence"]
        assert abs(v["energy_change"]) < 1e-11, name
        assert v["amplitude_change"] < config["ccsd"]["amplitude_tolerance"], name
        assert case["eom_converged"] == [True] * roots, name
        omega = case["omega"]
        assert len(omega) == roots and omega == sorted(omega), name
        assert 0 < omega[0], name
        assert abs(case["e_total"] - case["scf_energy"] - case["e_corr"]) < 1e-12


def test_the_file_is_the_generators():
    pytest.importorskip("pyscf", reason="the generator needs the tools group's PySCF")
    sys.path.insert(0, str(CC_DATA))
    import eom_ccsd_reference as generator

    assert REFERENCE["roots"] == generator.ROOTS
    assert REFERENCE["davidson_tolerance"] == generator.DAVIDSON_TOL
    assert REFERENCE["inputs"] == generator.inputs()
    assert len(REFERENCE["cases"]) == len(generator.CASES)
    for ours, theirs in zip(REFERENCE["cases"], generator.CASES, strict=True):
        for key in ("name", "run", "basis", "charge", "frozen"):
            assert ours[key] == theirs[key], (ours["name"], key)
        atoms = [{"symbol": s, "coord": list(c)} for s, c in theirs["atoms"]]
        assert ours["atoms"] == atoms, ours["name"]
        assert ours["config"]["ccsd"]["frozen_core"] == theirs["frozen_core"]
