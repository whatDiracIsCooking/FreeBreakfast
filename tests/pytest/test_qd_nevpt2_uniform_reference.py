"""mcscf/gpu/tests/data/qd_nevpt2_uniform/, the uniform PC-QD-NEVPT2
references (`tools/emit/qd_nevpt2_uniform_reference.py`): the directory held
to the generator's case and array lists and its manifest to the generator's
bars, with the standard library alone; and (the `tools` group, so CI's fast
tier skips it) the generator rerun on `h8_sto3g_sa3_polished`, every gate
the brute force's among them, against the committed arrays.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from rerun import rerun

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
OUT = DATA / "qd_nevpt2_uniform"
EMIT = ROOT / "tools" / "emit" / "qd_nevpt2_uniform_reference.py"
MANIFEST = json.loads((OUT / "qd_nevpt2_uniform.json").read_text())
CASES = {case["name"]: case for case in MANIFEST["cases"]}
# Every qd_nevpt2/ case, the closed shells' manifest then the open shells'.
QD_CASES = [
    case["name"]
    for manifest in ("qd_nevpt2.json", "qd_nevpt2_open_shell.json")
    for case in json.loads((DATA / "qd_nevpt2" / manifest).read_text())["cases"]
]
# The generator's own gates.
TOLERANCES = {
    "committed_rdms": 1e-12,
    "block_vs_pc_qd": 1e-10,
    "union_brute_force": 1e-10,
}
RERUN = "h8_sto3g_sa3_polished"
# A rerun's bar: the same arithmetic over the same committed arrays, so
# rounding apart (the device test's UNIFORM).
RERUN_BAR = 1e-10


def generator_constant(name: str):
    """A literal module constant of the generator, read without running it."""
    tree = ast.parse(EMIT.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def npy_header(path: Path) -> dict:
    """A .npy file's header dict, without numpy."""
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    width = 2 if raw[6] == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    return ast.literal_eval(raw[8 + width : 8 + width + length].decode("latin1"))


def test_the_manifest_records_its_generator_and_bars():
    assert "qd_nevpt2_uniform_reference.py" in MANIFEST["provenance"]["command"]
    assert MANIFEST["tolerances"] == TOLERANCES
    assert MANIFEST["files"] == list(generator_constant("FILES"))


def test_every_case_has_a_reference():
    assert list(CASES) == QD_CASES
    found = {p.name for p in OUT.iterdir() if p.is_dir()}
    assert found == set(CASES)


@pytest.mark.parametrize("name", QD_CASES)
def test_each_case_has_the_generators_arrays(name):
    n = CASES[name]["nroots"]
    shapes = {"heff": (n, n), "couplings": (n, n, 8), "dropped": (8,)}
    assert set(shapes) == set(generator_constant("FILES"))
    assert {p.stem for p in (OUT / name).iterdir()} == set(shapes)
    for key, shape in shapes.items():
        header = npy_header(OUT / name / f"{key}.npy")
        assert (header["descr"], header["shape"]) == ("<f8", shape), (name, key)


@pytest.mark.parametrize("name", QD_CASES)
def test_each_case_met_its_gates(name):
    checks = CASES[name]["checks"]
    brute = name in generator_constant("BRUTE_FORCE_CASES")
    for key, bar in TOLERANCES.items():
        miss = checks[key]
        if key == "union_brute_force":
            assert (miss is not None) == brute, (name, key)
            if miss is None:
                continue
        assert miss < bar, (name, key, miss)


def test_the_generator_reproduces_the_h8_case(tmp_path):
    """The generator rerun on h8_sto3g_sa3_polished (about 45 s, its state
    rebuilt for the brute force) against the committed arrays."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    numpy = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    rerun(EMIT, "--only", RERUN, "--out", tmp_path, seconds=120)
    worst = 0.0
    for key in generator_constant("FILES"):
        old = numpy.load(OUT / RERUN / f"{key}.npy")
        new = numpy.load(tmp_path / RERUN / f"{key}.npy")
        worst = max(worst, float(numpy.abs(old - new).max()))
    print(f"regeneration's largest difference: {worst:.1e}")
    assert worst < RERUN_BAR
