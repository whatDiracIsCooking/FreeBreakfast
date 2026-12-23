"""mcscf/gpu/tests/data/caspt2/, the CASPT2 references of the
determinant-space oracle (`tools/emit/caspt2_reference.py`, #4699): the
manifest held to its generator's cases, bars and recorded gate misses, each
case's arrays to the README's names and shapes, with the standard library
alone; and (the `tools` group, so CI's fast tier skips it) the generator
rerun on the smallest case against the committed energies, every one to
1e-9 hartree.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest
from rerun import rerun

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "caspt2"
EMIT = ROOT / "tools" / "emit" / "caspt2_reference.py"
MANIFEST = json.loads((DATA / "caspt2_cases.json").read_text())

# name: (ncore, nfrozen, nact, nvirt, naux)
CASES = {
    "h2o_631g_cas00_rhf": (5, 0, 0, 8, 116),
    "h2o_631g_cas22_casscf": (4, 0, 2, 7, 116),
    "h2o_631g_cas22_random": (4, 0, 2, 7, 116),
    "h2o_631g_cas44_casscf": (3, 0, 4, 6, 116),
    "h2o_631g_cas44_random": (3, 0, 4, 6, 116),
    "h2o_631g_cas44_casci": (3, 0, 4, 6, 116),
    "h2o_631g_cas44_casscf_fc": (3, 1, 4, 6, 116),
}
CLASSES = ("Sijrs", "Sijr", "Srsi", "Srs", "Sij", "Sir", "Sr", "Si")
# The generator's own gates (hartree; zero_shift_bitwise is exact).
TOLERANCES = {
    "invariance": 1e-10,
    "mp2": 1e-10,
    "h0_symmetry": 1e-12,
    "reference_energy": 1e-10,
    "e0_determinants": 1e-12,
    "cross_class_metric": 1e-14,
    "uncoupled_h0": 1e-14,
    "cas_projection": 1e-14,
    "coupled_residual": 1e-11,
}
SHIFTS = ("none", "real", "imaginary", "ipea")
# A regeneration's bar: the dense solve's conditioning over the kept range.
ENERGY_BAR = 1e-9
SMALLEST = "h2o_631g_cas22_casscf"


def npy_header(path: Path) -> dict:
    """A .npy file's header dict, without numpy."""
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    width = 2 if raw[6] == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    return ast.literal_eval(raw[8 + width : 8 + width + length].decode("latin1"))


def strings(n: int, k: int) -> int:
    return math.comb(n, k)


def energies(record: dict) -> dict:
    """Every energy a case records, by a flat key."""
    out = {"e_ref": record["e_ref"], "e0": record["e0"]}
    for kind, solution in record["energies"].items():
        out[f"{kind}/total"] = solution["total"]
        out[f"{kind}/corrected"] = solution["corrected"]
        for part in ("uncoupled", "uncoupled_corrected"):
            for name, value in solution[part].items():
                out[f"{kind}/{part}/{name}"] = value
    return out


def test_the_manifest_records_its_generator_and_bars():
    assert "caspt2_reference.py" in MANIFEST["provenance"]["command"]
    assert MANIFEST["tolerances"] == TOLERANCES
    assert list(MANIFEST["cases"]) == list(CASES)
    assert list(MANIFEST["classes"]) == list(CLASSES)


@pytest.mark.parametrize("name", CASES)
def test_each_case_met_its_gates(name):
    record = MANIFEST["cases"][name]
    checks = dict(record["checks"])
    assert checks.pop("zero_shift_bitwise") is True
    moved = checks.pop("ipea_rotation_moves", None)
    if record["nact"]:
        assert moved > 0, "IPEA should break the active-rotation invariance"
        assert "mp2" not in checks
    else:
        assert "invariance" not in checks
    for key, miss in checks.items():
        assert miss < TOLERANCES[key], (name, key, miss)
    assert set(record["energies"]) == set(SHIFTS)
    for solution in record["energies"].values():
        total = sum(solution["uncoupled"].values())
        assert math.isfinite(total) and math.isfinite(solution["total"])


@pytest.mark.parametrize("name", CASES)
def test_each_case_has_the_readme_arrays(name):
    c, nf, a, v, naux = CASES[name]
    record = MANIFEST["cases"][name]
    assert (record["ncore"], record["nfrozen"], record["nact"]) == (c, nf, a)
    assert (record["nvirt"], record["naux"]) == (v, naux)
    nmo = c + a + v
    labels = {k: tuple(record["labels"][k]) for k in CLASSES}
    want = {"fock": (nmo, nmo)}
    if "inputs_of" not in record:
        nci = strings(a, record["nelecas"][0])
        want |= {"h1": (nmo, nmo), "b": (naux, nmo, nmo), "ci": (nci, nci)}
    for k in CLASSES:
        want[f"rhs_{k}"] = labels[k]
        if 0 in labels[k]:
            continue
        want[f"probe_{k}"] = labels[k]
        d = a ** MANIFEST["classes"][k]["labels"].count("a")
        d *= 2 if k == "Sir" else 1
        want[f"metric_{k}"] = (d, d)
        want[f"h0_{k}"] = (d, d)
    for pairs in MANIFEST["couplings"].values():
        for x, y in pairs:
            for bra, ket in ((x, y), (y, x)):
                if 0 not in labels[bra] and 0 not in labels[ket]:
                    want[f"sigma_{bra}_{ket}"] = labels[bra]
    found = {p.stem for p in (DATA / name).glob("*.npy")}
    assert found == set(want)
    for key, shape in want.items():
        header = npy_header(DATA / name / f"{key}.npy")
        assert header["descr"] == "<f8", key
        assert header["shape"] == shape, key
        if sum(n > 1 for n in shape) > 1 and 0 not in shape:
            assert header["fortran_order"], key


def test_the_generator_reproduces_the_smallest_case(tmp_path):
    """The generator rerun on h2o_631g_cas22_casscf (about half a minute)
    against the committed manifest: every energy it records, the shifted,
    corrected and IPEA ones and every class's uncoupled one among them."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    pytest.importorskip("block2", reason="needs the `tools` dependency group")
    pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    rerun(EMIT, "--only", SMALLEST, "--out", tmp_path, seconds=180)
    new = json.loads((tmp_path / "caspt2_cases.json").read_text())["cases"][SMALLEST]
    old = energies(MANIFEST["cases"][SMALLEST])
    fresh = energies(new)
    assert set(fresh) == set(old)
    worst = max(abs(fresh[k] - old[k]) for k in old)
    print(f"regeneration's largest energy difference: {worst:.1e}")
    assert worst < ENERGY_BAR
