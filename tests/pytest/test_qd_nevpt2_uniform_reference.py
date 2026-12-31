"""mrpt/gpu/tests/data/qd_nevpt2_uniform/, the uniform PC-QD-NEVPT2
references (`tools/emit/qd_nevpt2_uniform_reference.py`): the directory held
to the generator's case and array lists and its manifest to the generator's
bars, with the standard library alone; and (the `tools` group, so CI's fast
tier skips it) the generator rerun on `h8_sto3g_sa3_polished`, every gate
the brute force's among them, and on the properties, against the committed
arrays and manifest.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from rerun import rerun

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mrpt" / "gpu" / "tests" / "data"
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
    "separability": 1e-10,
    "ordering": 1e-12,
    "weyl": 1e-12,
}
PROPERTIES = MANIFEST["properties"]
# The supersystem's inputs, a qd_nevpt2/ case's arrays and its two roots' pairs.
SEPARABILITY = OUT / "separability"
SEPARABILITY_FILES = {
    "B_aa", "B_ca", "B_va", "B_cv", "h1e", "h2e", "e_core", "e_virt",
    "h1e_v_Sr", "h1e_v_Si", "h1e_v_Sir", "ci", "casci_energies", "weights",
}  # fmt: skip
# The density-fitting factors among them, (L, p, q) each. Their rows are the
# integral matrix's scaled eigenvectors (`factored_integrals`), so a row's
# sign, one over all four blocks, is the eigensolver's choice.
FACTORS = ("B_aa", "B_ca", "B_cv", "B_va")
PAIR_FILES = {"dm1", "dm2", "dm3", "f3ca", "f3ac"}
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
    assert MANIFEST["tolerances"]["separability"] == generator_constant("SEPARABLE")
    assert MANIFEST["files"] == list(generator_constant("FILES"))


def test_every_case_has_a_reference():
    assert list(CASES) == QD_CASES
    found = {p.name for p in OUT.iterdir() if p.is_dir()}
    assert found == set(CASES) | {generator_constant("SEPARABILITY")}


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
    for key in ("committed_rdms", "block_vs_pc_qd", "union_brute_force"):
        miss, bar = checks[key], TOLERANCES[key]
        if key == "union_brute_force":
            assert (miss is not None) == brute, (name, key)
            if miss is None:
                continue
        assert miss < bar, (name, key, miss)


def test_the_generator_reproduces_the_h8_case(tmp_path):
    """The generator rerun on h8_sto3g_sa3_polished (its state rebuilt for
    the brute force) against the committed arrays."""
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


def test_the_separability_case_has_its_inputs():
    pairs = {f"pair_{i}_{j}" for i in range(2) for j in range(2)}
    found = {p.stem if p.is_file() else p.name for p in SEPARABILITY.iterdir()}
    assert found == SEPARABILITY_FILES | pairs
    for pair in pairs:
        assert {p.stem for p in (SEPARABILITY / pair).iterdir()} == PAIR_FILES
    assert npy_header(SEPARABILITY / "casci_energies.npy")["shape"] == (2,)


def test_the_properties_met_their_gates():
    sep, order = PROPERTIES["separability"], PROPERTIES["ordering"]
    assert len(sep["fragment_a"]) == 2 and len(sep["eigenvalues"]) == 2
    assert sep["checks"]["committed_rdms"] < TOLERANCES["committed_rdms"]
    assert sep["checks"]["separability"] < TOLERANCES["separability"]
    assert order["case"] == generator_constant("ORDERING")
    assert order["qualifying"], "no root qualifies"
    assert order["checks"]["ordering"] >= -TOLERANCES["ordering"]
    assert order["checks"]["weyl"] >= -TOLERANCES["weyl"]
    n = CASES[order["case"]]["nroots"]
    for key, counts in order["classes"].items():
        assert len(counts["kept_roots"]) == n, key
        assert counts["kept_union"] >= max(counts["kept_roots"]), key
        assert counts["kept_union"] <= n * counts["dim"], key


def factor_miss(numpy, old: dict, new: dict) -> float:
    """The largest difference of two factors' integrals, sum_L B_Lpq B_Lrs
    over every pair of FACTORS' blocks: what B is written for, and what no
    row's sign, nor a rotation among rows, moves."""
    for key in FACTORS:
        assert old[key].shape == new[key].shape, key

    def integrals(blocks: dict):
        rows = numpy.hstack([blocks[k].reshape(len(blocks[k]), -1) for k in FACTORS])
        return rows.T @ rows

    return float(numpy.abs(integrals(old) - integrals(new)).max())


def committed_factors(numpy) -> dict:
    return {key: numpy.load(SEPARABILITY / f"{key}.npy") for key in FACTORS}


def test_the_factors_compare_whatever_their_rows_signs():
    """`factor_miss` under what the eigensolver is free to choose: a row's
    sign, and a rotation of two rows."""
    numpy = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    old = committed_factors(numpy)
    turn = numpy.diag((-1.0) ** numpy.arange(len(old["B_aa"])))
    assert abs(old["B_aa"] - numpy.einsum("LK,Kpq", turn, old["B_aa"])).max() > 0.1
    c, s = 0.6, 0.8
    turn[:2, :2] = [[c, -s], [s, c]]
    new = {key: numpy.einsum("LK,Kpq->Lpq", turn, b) for key, b in old.items()}
    assert factor_miss(numpy, old, new) < 1e-14


@pytest.mark.parametrize("key", FACTORS)
def test_the_factors_compare_fails_a_changed_block(key):
    """`factor_miss` over RERUN_BAR where one block's largest element moves
    by ten bars, and where one row's sign turns in that block alone."""
    numpy = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    old = committed_factors(numpy)
    at = numpy.unravel_index(numpy.abs(old[key]).argmax(), old[key].shape)
    moved = old[key].copy()
    moved[at] += 10 * RERUN_BAR
    assert factor_miss(numpy, old, old | {key: moved}) > RERUN_BAR
    turned = old[key].copy()
    turned[at[0]] *= -1.0
    assert factor_miss(numpy, old, old | {key: turned}) > RERUN_BAR


def test_the_generator_reproduces_the_properties(tmp_path):
    """The generator rerun on the properties against the
    committed separability inputs, the factors by their integrals
    (`factor_miss`), and manifest entries."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    numpy = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    rerun(EMIT, "--only", "properties", "--out", tmp_path, seconds=120)
    fresh = tmp_path / SEPARABILITY.relative_to(OUT)
    factors = {key: numpy.load(fresh / f"{key}.npy") for key in FACTORS}
    worst = factor_miss(numpy, committed_factors(numpy), factors)
    for path in SEPARABILITY.rglob("*.npy"):
        if path.stem in FACTORS:
            continue
        new = numpy.load(tmp_path / path.relative_to(OUT))
        worst = max(worst, float(numpy.abs(numpy.load(path) - new).max()))
    doc = json.loads((tmp_path / "qd_nevpt2_uniform.json").read_text())
    new = doc["properties"]
    for key in ("fragment_a", "eigenvalues"):
        old = numpy.asarray(PROPERTIES["separability"][key])
        worst = max(worst, float(numpy.abs(old - new["separability"][key]).max()))
    for key in ("state_specific", "uniform"):
        old = numpy.asarray(PROPERTIES["ordering"][key])
        worst = max(worst, float(numpy.abs(old - new["ordering"][key]).max()))
    assert new["ordering"]["classes"] == PROPERTIES["ordering"]["classes"]
    assert new["ordering"]["qualifying"] == PROPERTIES["ordering"]["qualifying"]
    print(f"regeneration's largest difference: {worst:.1e}")
    assert worst < RERUN_BAR
