"""mcscf/gpu/tests/data/caspt2/raspt2/, the RASPT2 references of the
determinant-space oracle over F' (`tools/emit/raspt2_reference.py`,
#5698): the manifest strict JSON and held to its generator's cases, bars
and recorded gate misses, each case's arrays to the README's names and
shapes, with the standard library alone; and (the `tools` group, so CI's
fast tier skips it, `slow`, so the push gate does too) the generator rerun
on the doublet from a fresh build against the committed energies.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest
from rerun import rerun

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "caspt2" / "raspt2"
EMIT = ROOT / "tools" / "emit" / "raspt2_reference.py"


def strict(text: str) -> dict:
    """JSON as serde reads it: NaN and the infinities refused."""

    def refuse(token):
        raise ValueError(f"not JSON: {token}")

    return json.loads(text, parse_constant=refuse)


MANIFEST = strict((DATA / "raspt2.json").read_text())
# name: (ncore, nact, nvirt, naux, ras, max_holes, max_electrons, nelecas)
CASES = {
    "nh3_str2_631g_ras121": (3, 4, 8, 139, [1, 2, 1], 1, 1, [2, 2]),
    "nh3_str2_631g_ras121_sa2": (3, 4, 8, 139, [1, 2, 1], 1, 1, [2, 2]),
    "nh3_cation_631g_ras112": (3, 4, 8, 139, [1, 1, 2], 1, 1, [2, 1]),
    "h2o_631g_ras222": (2, 6, 5, 116, [2, 2, 2], 2, 2, [3, 3]),
    "nh3_str2_631g_ras121_random": (3, 4, 8, 139, [1, 2, 1], 1, 1, [2, 2]),
    "nh3_str2_631g_cas44": (3, 4, 8, 139, [1, 2, 1], 2, 2, [2, 2]),
}
MULTI = "nh3_str2_631g_ras121_sa2_multistate"
CLASSES = ("Sijrs", "Sijr", "Srsi", "Srs", "Sij", "Sir", "Sr", "Si")
SHIFTS = ("none", "real", "imaginary", "ipea")
FORMS = {
    "xms": {"form": "xms", "zeta": None},
    "xdw50": {"form": "xdw", "zeta": 50.0},
    "rms": {"form": "rms", "zeta": None},
}
# The generator's own gates (hartree; zero_shift_bitwise and rms_limit
# exact): caspt2_reference's each pass, and its multistate ones.
TOLERANCES = {
    "e0_determinants": 1e-12,
    "h0_symmetry": 1e-12,
    "cross_class_metric": 1e-14,
    "uncoupled_h0": 1e-14,
    "cas_projection": 1e-14,
    "reference_energy": 1e-10,
    "coupled_residual": 1e-11,
    "reference_block": 1e-10,
    "xms_e0": 1e-12,
    "xdw_zeta0": 1e-10,
    "rms_limit": 0.0,
}
# The rerun's case: the cheapest whole build (a route and one pass).
RERUN = "nh3_cation_631g_ras112"
# A fresh build repeats the route's steps, so its orbitals differ from the
# committed ones by rounding amplified by the relaxed Hessian's conditioning
# (its least eigenvalue 6e-3 Eh), and every energy moves by its O(1)
# orbital derivative times that: 1.1e-11 measured, IPEA's Sir.
ENERGY_BAR = 1e-10


def npy_header(path: Path) -> dict:
    """A .npy file's header dict, without numpy."""
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    width = 2 if raw[6] == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    return ast.literal_eval(raw[8 + width : 8 + width + length].decode("latin1"))


def energies(record: dict) -> dict:
    """Every energy a single-state case records, by a flat key."""
    out = {"e_ref": record["e_ref"], "e0": record["e0"]}
    for kind, solution in record["energies"].items():
        out[f"{kind}/total"] = solution["total"]
        out[f"{kind}/corrected"] = solution["corrected"]
        for part in ("uncoupled", "uncoupled_corrected"):
            for name, value in solution[part].items():
                out[f"{kind}/{part}/{name}"] = value
    return out


def test_the_manifest_records_its_generator_and_bars():
    assert "raspt2_reference.py" in MANIFEST["provenance"]["command"]
    assert MANIFEST["tolerances"] == TOLERANCES
    assert list(MANIFEST["cases"]) == [*CASES, MULTI]
    assert list(MANIFEST["classes"]) == list(CLASSES)
    assert MANIFEST["forms"] == FORMS


def check_gates(name: str, checks: dict) -> None:
    checks = dict(checks)
    assert checks.pop("zero_shift_bitwise") is True, name
    for key, miss in checks.items():
        bar = TOLERANCES[key]
        assert miss <= bar if bar == 0.0 else miss < bar, (name, key, miss)


@pytest.mark.parametrize("name", CASES)
def test_each_case_met_its_gates(name):
    record = MANIFEST["cases"][name]
    nc, na, nv, naux, ras, holes, electrons, nelecas = CASES[name]
    assert (record["ncore"], record["nact"], record["nvirt"]) == (nc, na, nv)
    assert (record["naux"], record["ras"], record["nelecas"]) == (naux, ras, nelecas)
    assert (record["max_holes"], record["max_electrons"]) == (holes, electrons)
    # The control's limits do not bind, so its F' is F (one subspace).
    one = holes == 2 * ras[0] and electrons == 2 * ras[2]
    assert record["subspaces"] == ([na] if one else ras)
    check_gates(name, record["checks"])
    assert set(record["energies"]) == set(SHIFTS)
    for solution in record["energies"].values():
        assert math.isfinite(solution["total"])


@pytest.mark.parametrize("name", CASES)
def test_each_case_has_the_readme_arrays(name):
    record = MANIFEST["cases"][name]
    nc, na, nv, naux, _, _, _, nelecas = CASES[name]
    nmo = nc + na + nv
    labels = {k: tuple(record["labels"][k]) for k in CLASSES}
    nci = tuple(math.comb(na, k) for k in nelecas)
    want = {"fock": (nmo, nmo), "h1": (nmo, nmo), "b": (naux, nmo, nmo), "ci": nci}
    for k in CLASSES:
        want[f"rhs_{k}"] = labels[k]
        if 0 in labels[k]:
            continue
        want[f"probe_{k}"] = labels[k]
        d = na ** MANIFEST["classes"][k]["labels"].count("a")
        d *= 2 if k == "Sir" else 1
        want[f"metric_{k}"] = (d, d)
        want[f"h0_{k}"] = (d, d)
    for pairs in MANIFEST["couplings"].values():
        for x, y in pairs:
            for bra, ket in ((x, y), (y, x)):
                if 0 not in labels[bra] and 0 not in labels[ket]:
                    want[f"sigma_{bra}_{ket}"] = labels[bra]
    found = {p.stem for p in (DATA / name).glob("*.npy")}
    assert found == set(want) | {"ci_ras"}
    for key, shape in want.items():
        header = npy_header(DATA / name / f"{key}.npy")
        assert header["descr"] == "<f8", key
        assert header["shape"] == shape, key
    ci_ras = npy_header(DATA / name / "ci_ras.npy")
    assert ci_ras["descr"] == "<f8"
    (size,) = ci_ras["shape"]
    assert 0 < size <= math.prod(nci)
    assert (size == math.prod(nci)) == (record["subspaces"] == [na])


def test_the_multistate_case_met_its_gates():
    record = MANIFEST["cases"][MULTI]
    assert record["nroots"] == 2
    assert record["weights"] == [0.5, 0.5]
    assert record["rotation_fock"] == "whole"
    assert list(record["forms"]) == list(FORMS)
    for name, form in record["forms"].items():
        assert form["zeta"] == FORMS[name]["zeta"]
        assert set(form["shifts"]) == set(SHIFTS)
        for shift in form["shifts"].values():
            assert len(shift["energies"]) == 2
            assert all(math.isfinite(e) for e in shift["energies"])
    check_gates(MULTI, record["checks"])


def test_the_multistate_case_has_the_readme_arrays():
    record = MANIFEST["cases"][MULTI]
    nc, na, nv, naux, _, _, _, nelecas = CASES["nh3_str2_631g_ras121_sa2"]
    nmo, n = nc + na + nv, record["nroots"]
    nci = tuple(math.comb(na, k) for k in nelecas)
    want = {"h1": (nmo, nmo), "b": (naux, nmo, nmo), "ci": (n, *nci)}
    want |= {f"fock_{form}": (n, nmo, nmo) for form in FORMS}
    found = {p.stem for p in (DATA / MULTI).glob("*.npy")}
    assert found == set(want) | {"ci_ras"}
    for key, shape in want.items():
        header = npy_header(DATA / MULTI / f"{key}.npy")
        assert header["descr"] == "<f8", key
        assert header["shape"] == shape, key
    ci_ras = npy_header(DATA / MULTI / "ci_ras.npy")
    single = npy_header(DATA / "nh3_str2_631g_ras121_sa2" / "ci_ras.npy")
    assert ci_ras["shape"] == (n, *single["shape"])


@pytest.mark.slow
def test_the_generator_reproduces_the_doublet(tmp_path):
    """The generator rerun on nh3_cation_631g_ras112 from a fresh build
    (its DF-ROHF, the RASSCF route and one oracle pass, about a minute)
    against the committed manifest: every energy it records, the shifted,
    corrected and IPEA ones and every class's uncoupled one among them."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    pytest.importorskip("block2", reason="needs the `tools` dependency group")
    pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    rerun(EMIT, "--only", RERUN, "--out", tmp_path, seconds=180)
    new = strict((tmp_path / "raspt2.json").read_text())["cases"][RERUN]
    old = energies(MANIFEST["cases"][RERUN])
    fresh = energies(new)
    assert set(fresh) == set(old)
    worst = max(abs(fresh[k] - old[k]) for k in old)
    print(f"regeneration's largest energy difference: {worst:.1e}")
    assert worst < ENERGY_BAR
