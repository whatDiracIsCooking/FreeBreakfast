"""mcscf/gpu/tests/data/nevpt2/, the DF-NEVPT2 references
(`tools/emit/nevpt2_reference.py`, #3271): each case's arrays held to the
data README's names, shapes and layout, and the manifest and the frozen-core
document to their generator's bars, with the standard library alone; and
(the `tools` group, so CI's fast tier skips it) the generator rerun on the
smallest case against the committed arrays, every SC and PC class energy to
1e-8 hartree.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "nevpt2"
EMIT = ROOT / "tools" / "emit" / "nevpt2_reference.py"
MANIFEST = json.loads((DATA / "nevpt2_cases.json").read_text())
FROZEN = json.loads((DATA / "nevpt2_df_frozen_core.json").read_text())

# name: (ncore, ncas, nvirt, naux, carries dm3 / f3ca / f3ac)
CASES = {
    "n2_ccpvdz_cas44_df": (5, 4, 19, 140, True),
    "n2_ccpvdz_cas44_casscf_df": (5, 4, 19, 140, True),
    "n2_ccpvdz_cas88_df": (3, 8, 17, 140, True),
    "n2_ccpvdz_cas1010_df": (2, 10, 16, 140, False),
    "n2_ccpvtz_cas1010_df": (2, 10, 48, 158, False),
    "h2o_stretched_ccpvdz_cas22_df": (4, 2, 18, 116, True),
}
# The generator's own gates.
TOLERANCES = {
    "invariance": 1e-10,
    "block2_sc": 1e-10,
    "b_blocks": 1e-12,
    "classes_from_arrays": 1e-12,
    "residual": 1e-9,
}
# A regeneration's bar: NEVPT2 is linear in the CI error, which the CASCI's
# residual (1e-9) holds well under it.
CLASS_BAR = 1e-8
SMALLEST = "n2_ccpvdz_cas44_df"


def shapes(c: int, a: int, v: int, naux: int, nci: tuple) -> dict:
    """Each array's shape, as the data README's table gives it."""
    return {
        "ci": nci,
        "dm1": (a, a),
        "dm2": (a,) * 4,
        "h1e": (a, a),
        "h2e": (a,) * 4,
        "e_core": (c,),
        "e_virt": (v,),
        "h1e_v_Sr": (v, a),
        "h1e_v_Si": (a, c),
        "h1e_v_Sir": (v, c),
        "h2e_v_Sr": (v, a, a, a),
        "h2e_v_Si": (a, a, c, a),
        "cvcv": (c, v, c, v),
        "h2e_v_Sijr": (v, a, c, c),
        "h2e_v_Srsi": (v, v, c, a),
        "h2e_v_Srs": (v, v, a, a),
        "h2e_v_Sij": (a, a, c, c),
        "h2e_v1_Sir": (v, a, c, a),
        "h2e_v2_Sir": (v, a, a, c),
        "B_aa": (naux, a, a),
        "B_ca": (naux, c, a),
        "B_va": (naux, v, a),
        "B_cv": (naux, c, v),
        "class_norms": (8,),
        "class_energies": (8,),
        "e_nevpt2_total": (1,),
        "pc_class_energies": (8,),
        "e_pc_total": (1,),
    }


def npy_header(path: Path) -> dict:
    """A .npy file's header dict, without numpy."""
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    width = 2 if raw[6] == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    return ast.literal_eval(raw[8 + width : 8 + width + length].decode("latin1"))


def strings(n: int, k: int) -> int:
    out = 1
    for i in range(k):
        out = out * (n - i) // (i + 1)
    return out


def test_the_manifest_records_its_generator_and_bars():
    assert "nevpt2_reference.py" in MANIFEST["provenance"]["command"]
    assert MANIFEST["tolerances"] == TOLERANCES
    assert list(MANIFEST["cases"]) == list(CASES)


@pytest.mark.parametrize("name", CASES)
def test_each_case_has_the_readme_arrays(name):
    c, a, v, naux, rdm3 = CASES[name]
    record = MANIFEST["cases"][name]
    assert (record["ncore"], record["ncas"], record["nvirt"]) == (c, a, v)
    assert record["naux"] == naux and record["rdm3"] == rdm3
    nci = tuple(strings(a, n) for n in record["nelecas"])
    want = shapes(c, a, v, naux, nci)
    if rdm3:
        want |= {key: (a,) * 6 for key in ("dm3", "f3ca", "f3ac")}
    found = {p.stem for p in (DATA / name).glob("*.npy")}
    assert found == set(want)
    for key, shape in want.items():
        header = npy_header(DATA / name / f"{key}.npy")
        assert header["descr"] == "<f8", key
        assert header["shape"] == shape, key
        assert header["fortran_order"] == (len(shape) > 1), key


@pytest.mark.parametrize("name", CASES)
def test_each_case_met_its_gates(name):
    for key, miss in MANIFEST["cases"][name]["checks"].items():
        bar = TOLERANCES["invariance" if "invariance" in key else key]
        assert miss < bar, (name, key, miss)


def test_the_frozen_core_document_met_its_gates():
    checks = FROZEN["checks"]
    assert "nevpt2_reference.py" in FROZEN["provenance"]["command"]
    worst = checks["max_difference"]
    assert worst["zero"] < checks["tolerance"]
    assert worst["no_core_class"] < checks["tolerance"]
    assert worst["block2_sc"] < checks["block2_sc_tolerance"]
    assert worst["invariance"] < checks["invariance_tolerance"]
    names = {c["name"]: c for c in FROZEN["cases"]}
    assert set(names) == {"h2o_ccpvdz", "h2co_ccpvdz_sa2"}
    for case in names.values():
        for variant in case["variants"]:
            assert len(variant["roots"]) == len(case["weights"])
            for root in variant["roots"]:
                total = sum(c["energy"] for c in root["classes"])
                assert abs(total - root["e_corr"]) < 1e-12
                pc = sum(c["energy"] for c in root["pc_class_energies"])
                assert abs(pc - root["e_pc_total"]) < 1e-12


def test_the_generator_reproduces_the_smallest_case(tmp_path):
    """The generator rerun on n2_ccpvdz_cas44_df (about half a minute)
    against the committed arrays: every SC and PC class energy and both
    totals."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    pytest.importorskip("block2", reason="needs the `tools` dependency group")
    numpy = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    subprocess.run(
        [sys.executable, str(EMIT), "--only", SMALLEST, "--out", str(tmp_path)],
        check=True,
        cwd=ROOT,
    )
    worst = 0.0
    for key in ("class_energies", "pc_class_energies", "e_nevpt2_total", "e_pc_total"):
        old = numpy.load(DATA / SMALLEST / f"{key}.npy")
        new = numpy.load(tmp_path / SMALLEST / f"{key}.npy")
        worst = max(worst, float(numpy.abs(old - new).max()))
    print(f"regeneration's largest class-energy difference: {worst:.1e}")
    assert worst < CLASS_BAR
