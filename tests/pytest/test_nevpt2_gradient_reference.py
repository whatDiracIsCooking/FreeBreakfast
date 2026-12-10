"""mcscf/gpu/tests/data/nevpt2_gradient/ and qd_nevpt2_gradient/, the NEVPT2
gradient references carried from the C++ tree (#3308): each file held to its
pinned bytes (the data is frozen, its generators not ported), its schema and
its error bars; each shared case's reference energies to the energy goldens'
(nevpt2/, qd_nevpt2/) at 1e-7 hartree, their own bar, so the functional
differenced is the one the Rust energy computes; each file to
doc_check/tests/fd_references.rs's list of carried references; and each
case's config fragment under steps/tests/data/nevpt2_gradient/ to its
geometry, basis, space and weights. The standard library alone.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
SS = DATA / "nevpt2_gradient"
QD = DATA / "qd_nevpt2_gradient"
QD_ENERGY = DATA / "qd_nevpt2"
FRAGMENTS = ROOT / "steps" / "tests" / "data" / "nevpt2_gradient"
FD_REFERENCES = ROOT / "doc_check" / "tests" / "fd_references.rs"

# The carried bytes, `cpp-final`'s, by their SHA-256's first 64 bits. A
# change to any is a regeneration this tree cannot do: the generators are
# cited at the tag, not ported.
SHA256 = {
    "nevpt2_gradient/nevpt2_gradient.json": "a7bf46bc720a3620",
    "qd_nevpt2_gradient/h2co_ccpvdz_sa2.json": "a006141aaeee1f81",
    "qd_nevpt2_gradient/h2co_ccpvdz_sa2_weighted.json": "13e748550f2ead42",
    "qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3.json": "29a63b0ea8c91009",
    "qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3_weighted.json": "8b0c4615b4ab3219",
    "qd_nevpt2_gradient/h6_631g_sa2.json": "ec7a149ca0617b78",
    "qd_nevpt2_gradient/h8_ring12_ccpvdz_cas66_sa2.json": "fcd493da8ad3e952",
    "qd_nevpt2_gradient/h8_ring_sto3g_sa3.json": "fdbf621f93e81a79",
    "qd_nevpt2_gradient/h8_sto3g_sa3.json": "f3635de4edfc0edd",
    "qd_nevpt2_gradient/qd_nevpt2_frozen_core.json": "1ad2f6edf28a9ea1",
    "qd_nevpt2_gradient/single_state_h2o_skew_ccpvdz.json": "08e13a446bedf613",
}
SS_CASES = ["h2o_skew_ccpvdz", "h2co_ccpvdz"]
QD_CASES = [
    "h2co_ccpvdz_sa2",
    "h2co_ccpvdz_sa2_weighted",
    "h2co_skew_ccpvdz_sa3",
    "h2co_skew_ccpvdz_sa3_weighted",
    "h6_631g_sa2",
    "h8_ring12_ccpvdz_cas66_sa2",
    "h8_ring_sto3g_sa3",
    "h8_sto3g_sa3",
]
CROSS_CHECK = "single_state_h2o_skew_ccpvdz"
FROZEN_CORE = "qd_nevpt2_frozen_core"
# Each QD case's qd_nevpt2/ case of the same geometry, space and weights,
# where #3272 carries one (the H8 cases' polished there).
SHARED = {
    "h2co_ccpvdz_sa2": "h2co_ccpvdz_sa2",
    "h2co_ccpvdz_sa2_weighted": "h2co_ccpvdz_sa2_weighted",
    "h2co_skew_ccpvdz_sa3": "h2co_skew_ccpvdz_sa3",
    "h6_631g_sa2": "h6_631g_sa2",
    "h8_ring_sto3g_sa3": "h8_ring_sto3g_sa3_polished",
    "h8_sto3g_sa3": "h8_sto3g_sa3_polished",
}
# The energy goldens' own bar (#3271, #3272): the gradient's reference
# energies equal theirs to it, or the functional differenced is another.
ENERGY_BAR = 1e-7
# Every committed error bar is under this (the references' stated bound,
# against the consumers' 1e-6 hartree/bohr).
ERROR_BAR = 1e-7
# A Richardson value recomputed from its two finest central differences:
# (4 D(h/2) - D(h)) / 3 of numbers ~1e-2 rounds at ~1e-17.
RICHARDSON = 1e-13
# The fragment's geometry is the case's in Angstrom at CODATA 2018, read
# back in bohr: rounding at ~1e-15.
GEOMETRY = 1e-10
BOHR_PER_ANGSTROM = 1.0 / 0.529177210903
AUX_BASIS = "cc-pvdz-jkfit"


def load(relative: str) -> dict:
    return json.loads((DATA / relative).read_text())


def qd(name: str) -> dict:
    return load(f"qd_nevpt2_gradient/{name}.json")


def npy_vector(path: Path) -> list[float]:
    """A 1-D '<f8' .npy file's values, without numpy."""
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    width = 2 if raw[6] == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    header = raw[8 + width : 8 + width + length].decode("latin1")
    assert "'<f8'" in header, path
    body = raw[8 + width + length :]
    return list(struct.unpack(f"<{len(body) // 8}d", body))


def worst(values) -> float:
    if isinstance(values, list):
        return max((worst(v) for v in values), default=0.0)
    return abs(values)


def miss(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b)
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def coords(atoms: list) -> list[tuple[str, list[float]]]:
    """(symbol, bohr) per atom, from either file's spelling."""
    out = []
    for a in atoms:
        if isinstance(a, dict):
            out.append((a["symbol"], a["coord"]))
        else:
            out.append((a[0], a[1]))
    return out


def test_the_carried_files_are_the_tags_bytes():
    found = {
        str(p.relative_to(DATA)) for d in (SS, QD) for p in d.iterdir() if p.is_file()
    }
    assert found == set(SHA256)
    for name, digest in SHA256.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest()[:16] == digest, (
            name
        )


def test_fd_references_lists_each_file_with_its_generator():
    text = FD_REFERENCES.read_text()
    block = text[
        text.index("const CARRIED") : text.index("];", text.index("const CARRIED"))
    ]
    listed = dict(
        re.findall(r'"mcscf/gpu/tests/data/([^"]+)",\s*"(cpp-final:[^"]+)"', block)
    )
    assert set(listed) == set(SHA256)
    assert listed["nevpt2_gradient/nevpt2_gradient.json"].endswith(
        "nevpt2_gradient_reference.py"
    )
    assert listed[f"qd_nevpt2_gradient/{FROZEN_CORE}.json"].endswith(
        "qd_nevpt2_reference.py"
    )
    for name in [*QD_CASES, CROSS_CHECK]:
        assert (
            listed[f"qd_nevpt2_gradient/{name}.json"]
            == "cpp-final:tools/qd_nevpt2_gradient"
        )


def flat(rows: list) -> list:
    """Rows of 3 (a full gradient) as one list; scalars as they are."""
    return (
        [v for row in rows for v in row] if rows and isinstance(rows[0], list) else rows
    )


def check_family(entry: dict, steps: int, components: int) -> None:
    """One root's or state's differences: `central` per step, `richardson`
    and `error_bar` per component, rows of 3 or scalars."""
    central, richardson, error = (
        entry["central"],
        entry["richardson"],
        entry["error_bar"],
    )
    assert len(central) == steps
    assert len(richardson) == components
    assert len(error) == components
    assert worst(error) < ERROR_BAR
    coarse, fine = flat(central[-2]), flat(central[-1])
    want = [(4.0 * f - c) / 3.0 for c, f in zip(coarse, fine, strict=True)]
    assert miss(flat(richardson), want) < RICHARDSON


def test_the_single_state_file():
    doc = load("nevpt2_gradient/nevpt2_gradient.json")
    assert "nevpt2_gradient_reference.py" in doc["provenance"]["command"]
    assert [c["name"] for c in doc["cases"]] == SS_CASES
    for case in doc["cases"]:
        n = len(case["atoms"])
        assert case["weights"] == [1.0]
        assert case["ncas"] == len(case["active"])
        assert [c["name"] for c in case["classes"]] == [
            "Sr", "Si", "Sijrs", "Sijr", "Srsi", "Srs", "Sij", "Sir",
        ]  # fmt: skip
        for scheme in ("sc", "pc"):
            total = case["energies"]["casscf"] + case["e_corr"][scheme]
            assert abs(total - case["energies"][scheme]) < 1e-10
        assert len(case["casscf_gradient"]) == n
        assert len(case["displaced"]) == 3 * n
        for family in ("casscf", "sc", "pc"):
            check_family(case["gradients"][family], len(case["steps"]), n)


@pytest.mark.parametrize("name", [*QD_CASES, CROSS_CHECK])
def test_each_qd_case(name):
    case = qd(name)
    n_atoms, n_roots = len(case["atoms"]), len(case["weights"])
    assert abs(sum(case["weights"]) - 1.0) < 1e-12
    assert case["schemes"] in (["sc", "pc"], ["sc"])
    reference = case["reference"]
    assert len(reference["casscf_energies"]) == n_roots
    for scheme in case["schemes"]:
        values = reference[f"{scheme}_energies"]
        assert len(values) == n_roots
        assert values == sorted(values)
    assert len(reference["casscf_gradient"]) == n_roots
    parts = [p for p in ("directional", "full") if p in case]
    assert parts
    for part in parts:
        if part == "directional":
            assert len(case["directions"]) == 3
            for u in case["directions"]:
                assert len(u) == 3 * n_atoms
                assert abs(sum(x * x for x in u) - 1.0) < 1e-12
        components = 3 if part == "directional" else n_atoms
        for family in ("casscf", *case["schemes"]):
            entries = case[part][family]
            assert len(entries) == n_roots
            for entry in entries:
                check_family(entry, len(case["steps"]), components)


@pytest.mark.parametrize("name", sorted(SHARED))
def test_a_shared_cases_energies_are_the_energy_goldens(name):
    case, golden_name = qd(name), SHARED[name]
    goldens = {
        c["name"]: c
        for c in json.loads((QD_ENERGY / "qd_nevpt2.json").read_text())["cases"]
    }
    golden = goldens[golden_name]
    assert [s for s, _ in coords(case["atoms"])] == [
        s for s, _ in coords(golden["atoms_bohr"])
    ]
    for (_, a), (_, b) in zip(
        coords(case["atoms"]), coords(golden["atoms_bohr"]), strict=True
    ):
        assert miss(a, b) == 0.0
    assert case["weights"] == golden["weights"]
    for key in ("ncore", "ncas", "nelecas", "basis"):
        assert case[key] == golden[key], key
    reference = case["reference"]
    assert miss(reference["casscf_energies"], golden["casscf_energies"]) < ENERGY_BAR
    assert (
        miss(
            reference["sc_energies"],
            npy_vector(QD_ENERGY / golden_name / "eigenvalues.npy"),
        )
        < ENERGY_BAR
    )
    if "pc" in case["schemes"]:
        pc = npy_vector(QD_ENERGY / golden_name / "pc_eigenvalues.npy")
        assert miss(reference["pc_energies"], pc) < ENERGY_BAR


def test_the_cross_check_is_the_single_state_case():
    case = qd(CROSS_CHECK)
    single = load("nevpt2_gradient/nevpt2_gradient.json")["cases"][0]
    assert single["name"] == "h2o_skew_ccpvdz"
    assert coords(case["atoms"]) == coords(single["atoms"])
    assert case["active"] == single["active"]
    assert case["steps"] == single["steps"]
    for scheme in ("casscf", "sc", "pc"):
        assert (
            abs(case["reference"][f"{scheme}_energies"][0] - single["energies"][scheme])
            < ENERGY_BAR
        )
    for scheme in ("sc", "pc"):
        assert case["cross_check"][scheme]["max_over_error_bars"] < 1.0


def test_the_frozen_core_energies_are_on_the_energy_goldens_states():
    doc = qd(FROZEN_CORE)
    assert "--frozen-core" in doc["provenance"]["command"]
    goldens = {
        c["name"]: c
        for c in json.loads((QD_ENERGY / "qd_nevpt2.json").read_text())["cases"]
    }
    assert [c["name"] for c in doc["cases"]] == [
        "h2co_ccpvdz_sa2",
        "h2co_skew_ccpvdz_sa3",
    ]
    for case in doc["cases"]:
        golden = goldens[case["name"]]
        assert coords(case["atoms"]) == coords(golden["atoms_bohr"])
        assert case["weights"] == golden["weights"]
        assert miss(case["casscf_energies"], golden["casscf_energies"]) < ENERGY_BAR
        n = len(case["weights"])
        for variant in case["variants"]:
            # The C++ spelling: "auto" (the chemical core) or a count.
            assert variant["frozen_core"] in ("auto", variant["n_frozen"])
            assert 0 < variant["n_frozen"] < case["ncore"]
            for scheme in ("sc", "pc"):
                values = variant[scheme]["eigenvalues"]
                assert len(values) == n and values == sorted(values)


def fragment_cases() -> list[tuple[str, dict, bool]]:
    single = load("nevpt2_gradient/nevpt2_gradient.json")["cases"]
    return [(c["name"], c, False) for c in single] + [
        (n, qd(n), True) for n in QD_CASES
    ]


@pytest.mark.parametrize(
    ("name", "case", "quasi_degenerate"),
    fragment_cases(),
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_each_cases_config_fragment(name, case, quasi_degenerate):
    config = tomllib.loads((FRAGMENTS / f"{name}.toml").read_text())
    assert set(config) == {"molecule", "basis", "eri", "scf", "casscf", "nevpt2"}
    molecule = config["molecule"]
    assert molecule["xyz"] == f"{name}.xyz"
    assert (molecule["charge"], molecule["multiplicity"]) == (case.get("charge", 0), 1)
    lines = (FRAGMENTS / molecule["xyz"]).read_text().splitlines()
    assert int(lines[0]) == len(case["atoms"])
    for line, (symbol, bohr) in zip(lines[2:], coords(case["atoms"]), strict=True):
        words = line.split()
        assert words[0] == symbol
        assert miss([float(x) * BOHR_PER_ANGSTROM for x in words[1:]], bohr) < GEOMETRY
    assert config["basis"]["name"] == case["basis"]
    aux = (
        case["aux_basis"]
        if isinstance(case["aux_basis"], str)
        else case["aux_basis"]["name"]
    )
    assert aux.lower() == config["eri"]["aux_basis"] == AUX_BASIS
    casscf = config["casscf"]
    assert (casscf["ncas"], casscf["nelecas"]) == (case["ncas"], case["nelecas"])
    assert casscf.get("active") == case["active"]
    weights = case["weights"]
    assert casscf.get("nroots", 1) == len(weights)
    # Absent, `[casscf] weights` is equal.
    assert casscf.get("weights", [1.0 / len(weights)] * len(weights)) == pytest.approx(
        weights, abs=1e-15
    )
    assert config["nevpt2"] == ({"quasi_degenerate": True} if quasi_degenerate else {})


def test_every_fragment_is_a_case():
    names = {name for name, _, _ in fragment_cases()}
    assert {p.stem for p in FRAGMENTS.iterdir()} == names
    assert {p.name for p in FRAGMENTS.iterdir()} == {
        f"{n}.{x}" for n in names for x in ("toml", "xyz")
    }
