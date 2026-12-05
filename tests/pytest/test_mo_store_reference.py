"""steps/tests/data/mo_store.json, the MO store's generated reference
(`mo_store_reference.py`, #2656): its arrays' shapes, its tie to the
committed run whose SCF the device case loads, and the bar's quantities,
with the standard library alone. Nothing here recomputes a transform.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "steps" / "tests" / "data"
REFERENCE = json.loads((DATA / "mo_store.json").read_text())
RUN = DATA / "runs" / "h2o_skew_ccpvdz"
# kAngstromPerBohr, CODATA 2018, as molecule.py's.
ANGSTROM_PER_BOHR = 0.529177210903
# The fixture's SCF and PySCF's stop at 1e-12 Eh.
ENERGY_BAR = 1e-9


def npy_header(path: Path) -> dict:
    """A .npy file's header dict, without numpy."""
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    major = raw[6]
    width = 2 if major == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    return ast.literal_eval(raw[8 + width : 8 + width + length].decode("latin1"))


def test_the_file_records_its_generator_and_stops():
    assert "mo_store_reference.py" in REFERENCE["command"]
    assert (REFERENCE["basis"], REFERENCE["aux_basis"]) == ("cc-pvdz", "cc-pvdz-jkfit")
    assert REFERENCE["conv_tol"] == 1e-12
    assert REFERENCE["conv_tol_grad"] == 1e-10


def test_the_case_is_the_loaded_runs():
    lines = (DATA / "runs" / "h2o_skew_ccpvdz.xyz").read_text().splitlines()
    atoms = [line.split() for line in lines[2 : 2 + int(lines[0])]]
    assert [a["symbol"] for a in REFERENCE["atoms"]] == [a[0] for a in atoms]
    for want, got in zip(REFERENCE["atoms"], atoms, strict=True):
        bohr = [float(x) / ANGSTROM_PER_BOHR for x in got[1:4]]
        assert max(abs(a - b) for a, b in zip(want["coord"], bohr, strict=True)) < 1e-12
    scf = json.loads((RUN / "scf.json").read_text())
    assert abs(scf["energy"] - REFERENCE["energy"]) < ENERGY_BAR
    assert scf["n_beta"] == REFERENCE["nocc"]


def test_the_arrays_have_the_step_files_shapes():
    n, q, o = REFERENCE["nao"], REFERENCE["naux"], REFERENCE["nocc"]
    v = n - o
    shapes = {
        "c": (n, n),
        "oo": (o * (o + 1) // 2, q),
        "vo": (v * o, q),
        "vv": (v * (v + 1) // 2, q),
    }
    for key, want in shapes.items():
        header = npy_header(DATA / REFERENCE[key])
        assert header == {"descr": "<f8", "fortran_order": True, "shape": want}, key


def test_the_bars_quantities_are_recorded():
    # PySCF's stop: its gradient 2 F_vo is under conv_tol_grad.
    assert 0 < REFERENCE["f_vo"] <= REFERENCE["conv_tol_grad"] / 2
    assert 0 < REFERENCE["m_lowest"] < 1
    assert REFERENCE["b_norm"] > 0
    assert REFERENCE["s_max"] >= REFERENCE["largest"] > 0.1
