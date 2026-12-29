"""mrpt/gpu/tests/data/nevpt2_gradient/ and qd_nevpt2_gradient/, the NEVPT2
gradient references carried from the C++ tree (#3308), and nevpt2_hessian/,
the NEVPT2 Hessian's (#3342): each file held to its pinned bytes (the data is
frozen, its generators not ported), its schema and its error bars; each
shared case's reference energies to the energy goldens' (nevpt2/,
qd_nevpt2/) at 1e-7 hartree, their own bar, so the functional differenced is
the one the Rust energy computes; each file to
doc_check/tests/fd_references.rs's list of carried references; each
gradient case's config fragment under steps/tests/data/nevpt2_gradient/ (but
NO_FRAGMENT's) to its geometry, basis, space and weights; and each Hessian to
its own ladder and bars, and each case to its row in the data README.

And nevpt2_gradient/nevpt2_gradient_frozen_core.json (#3531), the one file
this tree generates there, by its port tools/emit/nevpt2_gradient_reference.py:
held to its schema, case list and error bars, its CASSCF gradient to the
carried file's of the same case, and its README row (fast, the standard
library alone); and the generator rerun against it (slow, the `tools`
group).

And qd_nevpt2_nac/, the QD-NEVPT2 coupling's references carried from the
C++ tree (#3309): brute_force/'s differences of the whole coupling and of
d^PT2 alone with the PT2 transition densities, and coupling/'s differences
of h_PQ and of d^NEV + d^CAS. Each file held to its pinned bytes, its
schema, its error bars and its phase rule; each case's reference energies
(CASSCF roots and H_eff eigenvalues, SC and PC) to qd_nevpt2/'s goldens
at 1e-7 hartree where #3272 carries the case, and to qd_nevpt2_gradient/'s
same case, whose directions it differences along.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import tomllib
from pathlib import Path

import pytest
from rerun import rerun

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mrpt" / "gpu" / "tests" / "data"
# fb-mcscf's, where the Hessian's references stay: its cases read them too.
MCSCF = ROOT / "mcscf" / "gpu" / "tests" / "data"
SS = DATA / "nevpt2_gradient"
QD = DATA / "qd_nevpt2_gradient"
HESSIAN = MCSCF / "nevpt2_hessian"
QD_ENERGY = DATA / "qd_nevpt2"
NAC = DATA / "qd_nevpt2_nac"
FRAGMENTS = ROOT / "steps" / "tests" / "data" / "nevpt2_gradient"
FD_REFERENCES = ROOT / "doc_check" / "tests" / "fd_references.rs"
DATA_README = DATA / "README.md"
HESSIAN_README = MCSCF / "README.md"

# The file the port writes, by its path under DATA, and the port.
GENERATED = "nevpt2_gradient/nevpt2_gradient_frozen_core.json"
# The frozen-core QD gradient's difference beside the carried files,
# written by tools/emit/dw_qd_nevpt2_derivative_reference.py --case
# frozen_core and held by test_qd_nevpt2_gradient_frozen_core_reference.py.
QD_FROZEN_CORE = "qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3_frozen_core.json"
EMIT = ROOT / "tools" / "emit" / "nevpt2_gradient_reference.py"
# Its frozen-core cases: name -> the frozen count, the O 1s (`true`'s).
FROZEN_CASES = {"h2o_skew_ccpvdz": 1}
# The carried file's CASSCF gradient against the port's of the same case:
# the same functional differenced on the same ladder, rounding apart.
SAME_CASSCF = 1e-8
# A rerun against the committed file: threaded BLAS sums in another order,
# energies ~1e-12 apart over a step of 1.25e-4.
RERUN = 1e-8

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
    "nevpt2_hessian/ch4_split_631g.json": "3f055e1a78666b2c",
    "nevpt2_hessian/ch4_td_631g.json": "92ebe0d59b7350e0",
    "nevpt2_hessian/h2co_neardeg_sto3g.json": "cd8c05d3c0fef3b7",
    "nevpt2_hessian/h2co_skew_ccpvdz_sa3.json": "83dcf401844eb6d7",
    "nevpt2_hessian/h2co_skew_ccpvdz_sa3_w424.json": "517c8b910cf09821",
    "nevpt2_hessian/h2co_skew_ccpvdz_sa3_weighted.json": "421825eb1ca18aff",
    "nevpt2_hessian/h2co_skew_sto3g.json": "9fbb11fcdc30a6f4",
    "nevpt2_hessian/h4_631g_sa2.json": "1e733c4fa2ef9fcd",
    "nevpt2_hessian/h2nb_sto3g_sa2.json": "80c150d355c514bf",
    "nevpt2_hessian/h2nb_sto3g_sa2_hessian.json": "e59c3301953d9f49",
    "nevpt2_hessian/hcn_sto3g.json": "7d46f41da553d5fe",
    "nevpt2_hessian/hexatriene_sto3g.json": "dab2d75a7cf38d96",
    "nevpt2_hessian/nh3_c3v_631g.json": "a6a1c294de6440a0",
    "nevpt2_hessian/nh3_c3v_631g_sa2_degenerate.json": "5c6557e587e6a006",
    "nevpt2_hessian/nh3_cs_sto3g.json": "56f58fa2c0f7e4c1",
    "nevpt2_hessian/nh3_near_631g.json": "e257843477c2502b",
    "nevpt2_hessian/nh3_split_631g.json": "397b3aafdac22e97",
    "nevpt2_hessian/qd_nh3_c3v_631g_sa2.json": "c0249ad8f1af92eb",
    "nevpt2_hessian/qd_nh3_near_631g_sa2.json": "65f4dd58f03fc7c4",
    "qd_nevpt2_nac/brute_force/h6_631g_sa2.json": "e4dad75db4fcd464",
    "qd_nevpt2_nac/brute_force/h6_631g_sa2/pc_pt2_density.npy": "a98154abd3d14217",
    "qd_nevpt2_nac/brute_force/h6_631g_sa2/sc_pt2_density.npy": "e9cac1914b64db3b",
    "qd_nevpt2_nac/brute_force/h8_ring_sto3g_sa3.json": "7f00af559643f2bd",
    "qd_nevpt2_nac/brute_force/h8_ring_sto3g_sa3/pc_pt2_density.npy": (
        "268afd45a0dd14f7"
    ),
    "qd_nevpt2_nac/brute_force/h8_ring_sto3g_sa3/sc_pt2_density.npy": (
        "7f0987027f124c57"
    ),
    "qd_nevpt2_nac/brute_force/h8_sto3g_sa3.json": "0c807bc640183d51",
    "qd_nevpt2_nac/brute_force/h8_sto3g_sa3/pc_pt2_density.npy": "9ef3e0d27cd02347",
    "qd_nevpt2_nac/brute_force/h8_sto3g_sa3/sc_pt2_density.npy": "09d492f677d93701",
    "qd_nevpt2_nac/coupling/h2co_skew_ccpvdz_sa3.json": "6abe3005ffd98861",
    "qd_nevpt2_nac/coupling/h2co_skew_ccpvdz_sa3_weighted.json": "3d42af21e309489e",
    "qd_nevpt2_nac/coupling/h8_ring_sto3g_sa3.json": "9b388c099b30a0ba",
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

# The Hessian's carried cases (#3342), by the generator that wrote each at
# the tag: the one-root ladders over PySCF's re-converged energies, the QD
# ladders over the C++ tree's analytic QD gradient, and the degenerate-pair
# ladders over its analytic PC (and PC-QD) gradient.
SS_HESSIAN = ["h2co_skew_sto3g", "nh3_cs_sto3g", "h2co_neardeg_sto3g", "hcn_sto3g"]
QD_HESSIAN = [
    "h2co_skew_ccpvdz_sa3",
    "h2co_skew_ccpvdz_sa3_weighted",
    "h2co_skew_ccpvdz_sa3_w424",
    "nh3_c3v_631g_sa2_degenerate",
    "h4_631g_sa2",
    "h2nb_sto3g_sa2_hessian",
]
# The coupling case's system beside its Hessian (#4153): C_01's ladders by
# the same generator, no Hessian of its own.
QD_COUPLING = ["h2nb_sto3g_sa2"]
DEGENERATE_HESSIAN = [
    "nh3_c3v_631g",
    "nh3_near_631g",
    "nh3_split_631g",
    "ch4_td_631g",
    "ch4_split_631g",
    "hexatriene_sto3g",
    "qd_nh3_c3v_631g_sa2",
    "qd_nh3_near_631g_sa2",
]
HESSIAN_GENERATORS = {
    tuple(SS_HESSIAN): "nevpt2_hessian.py",
    tuple(QD_HESSIAN): "qd_nevpt2_hessian.py",
    tuple(QD_COUPLING): "qd_nevpt2_hessian.py",
    tuple(DEGENERATE_HESSIAN): "degenerate_pair_ladder.py",
}
HESSIAN_CASES = [*SS_HESSIAN, *QD_HESSIAN, *DEGENERATE_HESSIAN]
# The coupling's carried cases (#3309), each with its qd_nevpt2/ case of the
# same geometry, space and weights where #3272 carries one (None: the
# weighted skew H2CO has none). Every case is qd_nevpt2_gradient/'s too.
BRUTE_FORCE = {
    "h6_631g_sa2": "h6_631g_sa2",
    "h8_sto3g_sa3": "h8_sto3g_sa3_polished",
    "h8_ring_sto3g_sa3": "h8_ring_sto3g_sa3_polished",
}
COUPLING = {
    "h2co_skew_ccpvdz_sa3": "h2co_skew_ccpvdz_sa3",
    "h2co_skew_ccpvdz_sa3_weighted": None,
    "h8_ring_sto3g_sa3": "h8_ring_sto3g_sa3_polished",
}
NAC_GENERATORS = {
    "brute_force": "cpp-final:tools/emit/qd_nevpt2_nac_reference.py",
    "coupling": "cpp-final:tools/qd_nevpt2_gradient",
}
# brute_force/'s checked bound on every error bar (its `tolerances`), and
# coupling/'s, a bound and not a target (its README at the tag).
BRUTE_FORCE_BAR = 2e-7
COUPLING_BAR = 5e-6
# The PT2 transition density outside its (t,i), (a,t) and (a,i) blocks,
# relative to its largest element (the generator's `off_block`).
OFF_BLOCK = 1e-14
# The phase rule's tie window: a CI vector's sign is its first coefficient
# within this of its largest magnitude.
PHASE_TIE = 1e-8
# Every recorded bar is under this, hartree/bohr² (the largest, 5.0e-7, SC
# state 1 of h2co_skew_ccpvdz_sa3), but nh3_cs_sto3g's SC, whose A'' block
# failed and is recorded, not a Hessian.
HESSIAN_BAR = 1e-6


def under(relative: str) -> Path:
    """`relative` under the `tests/data` that holds it."""
    return (MCSCF if relative.startswith("nevpt2_hessian/") else DATA) / relative


def load(relative: str) -> dict:
    return json.loads(under(relative).read_text())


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
        str(p.relative_to(d.parent))
        for d in (SS, QD, HESSIAN, NAC)
        for p in d.rglob("*")
        if p.is_file()
    }
    assert found == set(SHA256) | {GENERATED, QD_FROZEN_CORE}
    for name, digest in SHA256.items():
        assert hashlib.sha256(under(name).read_bytes()).hexdigest()[:16] == digest, name


def test_fd_references_lists_each_file_with_its_generator():
    text = FD_REFERENCES.read_text()
    block = text[
        text.index("const CARRIED") : text.index("];", text.index("const CARRIED"))
    ]
    listed = dict(
        re.findall(
            r'"(?:mcscf|mrpt)/gpu/tests/data/([^"]+)",\s*"(cpp-final:[^"]+)"', block
        )
    )
    assert set(listed) == set(SHA256)
    generated = (
        f'"mrpt/gpu/tests/data/{GENERATED}",\n        "{EMIT.relative_to(ROOT)}",'
    )
    assert generated in block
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
    for family, generator in HESSIAN_GENERATORS.items():
        for name in family:
            assert listed[f"nevpt2_hessian/{name}.json"] == (
                f"cpp-final:tools/nevpt2_hessian/{generator}"
            )
    for name, generator in listed.items():
        if name.startswith("qd_nevpt2_nac/"):
            assert generator == NAC_GENERATORS[name.split("/")[1]], name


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


def test_frozen_core_reference_holds_its_bars():
    """The port's file: the carried file's schema and `frozen_core`, its
    case list, every family's error bars and Richardson values, its sums
    over atoms, its geometry and CASSCF gradient the carried case's, and
    its README row."""
    doc = load(GENERATED)
    carried = {
        c["name"]: c for c in load("nevpt2_gradient/nevpt2_gradient.json")["cases"]
    }
    assert "nevpt2_gradient_reference.py" in doc["provenance"]["command"]
    assert doc["tolerances"]["error_bar"] <= ERROR_BAR
    assert {c["name"]: c["frozen_core"] for c in doc["cases"]} == FROZEN_CASES
    for case in doc["cases"]:
        name, n = case["name"], len(case["atoms"])
        old = carried[name]
        assert set(case) == set(old) | {"frozen_core"}, name
        assert coords(case["atoms"]) == coords(old["atoms"])
        for key in ("basis", "ncore", "ncas", "nelecas", "active", "steps"):
            assert case[key] == old[key], key
        assert 0 < case["frozen_core"] < case["ncore"]
        assert [c["name"] for c in case["classes"]] == [
            "Sr", "Si", "Sijrs", "Sijr", "Srsi", "Srs", "Sij", "Sir",
        ]  # fmt: skip
        for scheme in ("sc", "pc"):
            total = case["energies"]["casscf"] + case["e_corr"][scheme]
            assert abs(total - case["energies"][scheme]) < 1e-10
        assert len(case["displaced"]) == 3 * n
        for family in ("casscf", "sc", "pc"):
            entry = case["gradients"][family]
            check_family(entry, len(case["steps"]), n)
            for axis in range(3):
                total = sum(row[axis] for row in entry["richardson"])
                assert abs(total) < doc["tolerances"]["translation"], (family, axis)
        assert (
            miss(
                flat(case["gradients"]["casscf"]["richardson"]),
                flat(old["gradients"]["casscf"]["richardson"]),
            )
            < SAME_CASSCF
        )
    text = DATA_README.read_text()
    section = text[text.index("## `nevpt2_gradient/`") :]
    section = section[: section.find("\n## ", 1)]
    assert "`nevpt2_gradient_frozen_core.json`" in section
    assert f"`{EMIT.relative_to(ROOT)}`" in section


@pytest.mark.slow
def test_the_generator_reproduces_the_frozen_core_reference(tmp_path):
    """The port rerun (about a minute and a half) against the committed
    file: every Richardson value and the reference energies."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    pytest.importorskip("pyblock2", reason="needs the `tools` dependency group")
    out = tmp_path / "frozen_core.json"
    rerun(EMIT, "--out", out, seconds=420)
    new = {c["name"]: c for c in json.loads(out.read_text())["cases"]}
    for old in load(GENERATED)["cases"]:
        case = new[old["name"]]
        for family in ("casscf", "sc", "pc"):
            got = flat(case["gradients"][family]["richardson"])
            assert miss(got, flat(old["gradients"][family]["richardson"])) < RERUN
            assert abs(case["energies"][family] - old["energies"][family]) < RERUN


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


# A case whose fragment went with its last fb-steps reader: `h2co_ccpvdz`'s
# gradient is fb-mcscf's, from scf.json's row (#3792), and so are
# `h6_631g_sa2`'s and `h2co_skew_ccpvdz_sa3_weighted`'s QD gradients and
# couplings (#3684, #3754).
NO_FRAGMENT = {"h2co_ccpvdz", "h6_631g_sa2", "h2co_skew_ccpvdz_sa3_weighted"}


def fragment_cases() -> list[tuple[str, dict, bool]]:
    single = load("nevpt2_gradient/nevpt2_gradient.json")["cases"]
    return [(c["name"], c, False) for c in single if c["name"] not in NO_FRAGMENT] + [
        (n, qd(n), True) for n in QD_CASES if n not in NO_FRAGMENT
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


def hessian_quantities(doc: dict):
    """(label, entry) for each Hessian a carried case records."""
    for scheme in ("casscf", "sc", "pc"):
        entry = doc.get(scheme)
        if not isinstance(entry, dict):
            continue
        if "hessian" in entry:
            yield scheme, entry
            continue
        for kind in ("states", "pairs", "seams"):
            for e in entry.get(kind, []):
                yield f"{scheme} {kind} {e.get(kind[:-1])}", e


def square(rows: list, k: int) -> list[list[float]]:
    assert len(rows) == k
    assert all(len(r) == k for r in rows)
    return rows


@pytest.mark.parametrize("name", HESSIAN_CASES)
def test_each_hessian_case(name):
    doc = load(f"nevpt2_hessian/{name}.json")
    assert doc["name"] == name
    assert doc["aux_basis"]["name"] == "cc-pVDZ-JKFIT"
    # Where a ladder recorded its basis files' hashes, they are the tree's.
    for basis in (doc["basis"], doc["aux_basis"]):
        if "sha256" in basis:
            digest = hashlib.sha256((ROOT / basis["file"]).read_bytes()).hexdigest()
            assert digest == basis["sha256"], (name, basis["file"])
    k = 3 * len(coords(doc["atoms"]))
    if doc.get("active") is not None:
        assert len(doc["active"]) == doc["ncas"]
    assert abs(sum(doc.get("weights", [1.0])) - 1.0) < 1e-12
    vectors = doc.get("coordinates", {}).get("vectors")
    if vectors is not None:
        square(vectors, k)
        for i in range(k):
            for j in range(k):
                dot = sum(a * b for a, b in zip(vectors[i], vectors[j], strict=True))
                assert abs(dot - (i == j)) < 1e-10, (name, i, j)
    if name in DEGENERATE_HESSIAN or name.endswith("_degenerate"):
        assert doc["pc_floor"] == 1e-10
    quantities = list(hessian_quantities(doc))
    assert quantities, name
    every = k
    for label, e in quantities:
        # A ladder over fewer coordinates than every one names its block.
        scheme = label.split()[0]
        block = doc.get("steps", {}).get(scheme, {}).get("coordinates")
        k = every if block is None else len(block)
        h, bar = square(e["hessian"], k), square(e["bar"], k)
        floor = e["noise"]["floor"]
        failed = name == "nh3_cs_sto3g" and label == "sc"
        assert max(map(max, bar)) < (1e-5 if failed else HESSIAN_BAR), (name, label)
        for i in range(k):
            for j in range(k):
                # Symmetrized, and every bar at least the noise floor.
                assert h[i][j] == h[j][i], (name, label, i, j)
                assert bar[i][j] >= floor * (1 - 1e-12), (name, label, i, j)
        if "ladder" in e:
            # The finest rung, symmetrized; each bar the larger of its two
            # elements' column bars.
            finest, column = e["ladder"][-1], e["column_bar"]
            for i in range(k):
                for j in range(k):
                    sym = (finest[i][j] + finest[j][i]) / 2
                    assert abs(h[i][j] - sym) <= 1e-15 * max(1.0, abs(sym))
                    assert bar[i][j] == max(column[i][j], column[j][i])


@pytest.mark.parametrize(
    "name", [n for n in QD_HESSIAN if not n.endswith("_degenerate")]
)
def test_a_qd_pairs_hessian_is_its_two_states_sum(name):
    """G is linear in W: the pair's W^P + W^Q differences to the sum of its
    states' within the three bars."""
    doc = load(f"nevpt2_hessian/{name}.json")
    for scheme in doc["schemes"]:
        states = {s["state"]: s for s in doc[scheme]["states"]}
        for pair in doc[scheme]["pairs"]:
            a, b = (states[i] for i in pair["pair"])
            k = len(pair["hessian"])
            for i in range(k):
                for j in range(k):
                    sum_ab = a["hessian"][i][j] + b["hessian"][i][j]
                    allowed = pair["bar"][i][j] + a["bar"][i][j] + b["bar"][i][j]
                    assert abs(pair["hessian"][i][j] - sum_ab) < allowed, (
                        name,
                        scheme,
                        pair["pair"],
                        i,
                        j,
                    )


def test_each_hessian_case_has_its_readme_row():
    text = HESSIAN_README.read_text()
    start = text.index("## `nevpt2_hessian/`")
    end = text.find("\n## ", start + 1)
    section = text[start : end if end > 0 else None]
    for name in [*HESSIAN_CASES, *QD_COUPLING]:
        assert f"| `{name}` |" in section, name
    for generator in HESSIAN_GENERATORS.values():
        assert f"`cpp-final:tools/nevpt2_hessian/{generator}`" in section, generator


def nac(kind: str, name: str) -> dict:
    return load(f"qd_nevpt2_nac/{kind}/{name}.json")


def npy_array(path: Path) -> tuple[tuple[int, ...], bool, list[float]]:
    """An '<f8' .npy file's shape, Fortran order and flat values, without
    numpy."""
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    width = 2 if raw[6] == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    header = raw[8 + width : 8 + width + length].decode("latin1")
    assert "'descr': '<f8'" in header, path
    fortran = "'fortran_order': True" in header
    shape = tuple(
        int(x) for x in re.search(r"'shape': \(([^)]*)\)", header)[1].split(",") if x
    )
    body = raw[8 + width + length :]
    return shape, fortran, list(struct.unpack(f"<{len(body) // 8}d", body))


def all_pairs(n: int) -> list[list[int]]:
    return [[p, q] for p in range(n) for q in range(p + 1, n)]


def check_directions(case: dict) -> None:
    """Three unit vectors in the 3N space, orthonormal."""
    directions, k = case["directions"], 3 * len(case["atoms"])
    assert len(directions) == 3
    for i, u in enumerate(directions):
        assert len(u) == k
        for j, v in enumerate(directions):
            dot = sum(a * b for a, b in zip(u, v, strict=True))
            assert abs(dot - (i == j)) < 1e-12


def check_ladder(entry: dict, steps: int, width: int, bound: float) -> None:
    """One differenced quantity: `central` per step, `richardson` and
    `error_bar` of `width` values, each Richardson value its two finest
    central differences', every bar under `bound`."""
    central = entry["central"]
    assert len(central) == steps
    assert all(len(flat(c)) == width for c in central)
    richardson, error = flat(entry["richardson"]), flat(entry["error_bar"])
    assert len(richardson) == len(error) == width
    assert 0.0 <= min(error) and max(error) < bound
    coarse, fine = flat(central[-2]), flat(central[-1])
    want = [(4.0 * f - c) / 3.0 for c, f in zip(coarse, fine, strict=True)]
    assert miss(richardson, want) < RICHARDSON


@pytest.mark.parametrize("name", sorted(BRUTE_FORCE))
def test_each_brute_force_case(name):
    """The case's keys, its pairs and directions, and every scheme's, term's
    and component's ladder (each entry per pair) under the 2e-7 bar."""
    case = nac("brute_force", name)
    assert case["name"] == name
    assert "qd_nevpt2_nac_reference.py" in case["provenance"]["command"]
    assert case["tolerances"]["error_bar"] == BRUTE_FORCE_BAR
    n = len(case["weights"])
    assert abs(sum(case["weights"]) - 1.0) < 1e-12
    assert case["pairs"] == all_pairs(n)
    assert len(case["steps"]) == 3
    check_directions(case)
    k = 3 * len(case["atoms"])
    reference = case["reference"]
    assert len(reference["casci_energies"]) == len(reference["ci"]) == n
    parts = {"directional": 3, "full": k}
    assert case["directional"] is not None
    assert (case["full"] is not None) == (name == "h8_ring_sto3g_sa3")
    for part, components in parts.items():
        if case[part] is None:
            continue
        for scheme in ("sc", "pc"):
            for term in ("zeroth", "pt2", "total"):
                entries = case[part][scheme][term]
                assert len(entries) == components, (part, scheme, term)
                for entry in entries:
                    check_ladder(
                        entry, len(case["steps"]), len(case["pairs"]), BRUTE_FORCE_BAR
                    )


@pytest.mark.parametrize("scheme", ["sc", "pc"])
@pytest.mark.parametrize("name", sorted(BRUTE_FORCE))
def test_each_pt2_transition_density(name, scheme):
    """[M, N, x, y] = <Psi1_M|E_xy|N>, n x n x n_mo x n_mo in Fortran order,
    zero outside the (t,i), (a,t) and (a,i) blocks."""
    case = nac("brute_force", name)
    n, nmo = len(case["weights"]), case["nmo"]
    ncore, ncas = case["ncore"], case["ncas"]
    shape, fortran, values = npy_array(
        NAC / "brute_force" / name / f"{scheme}_pt2_density.npy"
    )
    assert shape == (n, n, nmo, nmo) and fortran

    def space(p: int) -> str:
        return "i" if p < ncore else "t" if p < ncore + ncas else "a"

    largest = max(map(abs, values))
    off = 0.0
    for index, value in enumerate(values):
        x, y = (index // (n * n)) % nmo, index // (n * n * nmo)
        if space(x) + space(y) not in ("ti", "at", "ai"):
            off = max(off, abs(value))
    assert largest > 0.0 and off <= OFF_BLOCK * largest


# A coupling case's differenced families, per scheme and QD off.
COUPLING_FAMILIES = [
    "casscf_zeroth",
    *(
        f"{s}_{f}"
        for s in ("sc", "pc")
        for f in ("h_reference", "h_pt2", "h", "zeroth")
    ),
]


@pytest.mark.parametrize("name", sorted(COUPLING))
def test_each_coupling_case(name):
    """The case's keys, its pairs and directions, every family's ladder
    (each entry per component) under the 5e-6 bound, d^NEV its h over the
    eigenvalue gap, and the ring's cross-check against brute_force/."""
    case = nac("coupling", name)
    assert case["name"] == name
    assert case["schemes"] == ["sc", "pc"]
    n = len(case["weights"])
    assert abs(sum(case["weights"]) - 1.0) < 1e-12
    assert case["pairs"] == all_pairs(n)
    assert len(case["steps"]) == 3
    check_directions(case)
    reference = case["reference"]
    parts = {"directional": 3, "full": 3 * len(case["atoms"])}
    assert ("full" in case) == (name == "h2co_skew_ccpvdz_sa3")
    for part, components in parts.items():
        if part not in case:
            continue
        doc = case[part]
        for family in COUPLING_FAMILIES:
            assert len(doc[family]) == len(case["pairs"]), family
            for entry in doc[family]:
                check_ladder(entry, len(case["steps"]), components, COUPLING_BAR)
        for scheme in ("sc", "pc"):
            energies = reference[f"{scheme}_energies"]
            for (p, q), h, d_nev in zip(
                case["pairs"], doc[f"{scheme}_h"], doc[f"{scheme}_d_nev"], strict=True
            ):
                gap = energies[q] - energies[p]
                want = [x / gap for x in flat(h["richardson"])]
                got = flat(d_nev["richardson"])
                assert all(
                    abs(a - b) <= 1e-12 * max(1.0, abs(b))
                    for a, b in zip(got, want, strict=True)
                ), (part, scheme, p, q)
    if name == "h8_ring_sto3g_sa3":
        cross = case["brute_force_cross_check"]
        assert cross["direction_miss"] == 0.0
        assert case["directions"] == nac("brute_force", name)["directions"]
        for scheme in ("sc", "pc"):
            assert cross[scheme]["max_over_error_bars"] < 1.0


def nac_cases() -> list[tuple[str, str, str | None]]:
    return [("brute_force", n, g) for n, g in BRUTE_FORCE.items()] + [
        ("coupling", n, g) for n, g in COUPLING.items()
    ]


def nac_energies(kind: str, case: dict, scheme: str) -> list[float]:
    reference = case["reference"]
    if scheme == "casscf":
        key = "casci_energies" if kind == "brute_force" else "casscf_energies"
        return reference[key]
    return reference[f"{scheme}_energies"]


@pytest.mark.parametrize(
    ("kind", "name", "golden_name"),
    nac_cases(),
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_a_coupling_cases_energies_are_the_energy_goldens(kind, name, golden_name):
    """Each case's CASSCF roots and SC and PC H_eff eigenvalues against
    qd_nevpt2/'s at 1e-7 hartree where #3272 carries the case, and against
    qd_nevpt2_gradient/'s same case, whose seed and directions it shares,
    on every case."""
    case = nac(kind, name)
    gradient = qd(name)
    assert coords(case["atoms"]) == coords(gradient["atoms"])
    assert case["weights"] == gradient["weights"]
    assert (case["seed"], case["directions"]) == (
        gradient["seed"],
        gradient["directions"],
    )
    for scheme in ("casscf", *gradient["schemes"]):
        assert (
            miss(
                nac_energies(kind, case, scheme),
                gradient["reference"][f"{scheme}_energies"],
            )
            < ENERGY_BAR
        ), scheme
    if golden_name is None:
        return
    golden = {
        c["name"]: c
        for c in json.loads((QD_ENERGY / "qd_nevpt2.json").read_text())["cases"]
    }[golden_name]
    for (sa, a), (sb, b) in zip(
        coords(case["atoms"]), coords(golden["atoms_bohr"]), strict=True
    ):
        assert sa == sb and miss(a, b) == 0.0
    assert case["weights"] == golden["weights"]
    for key in ("ncore", "ncas", "nelecas", "basis"):
        assert case[key] == golden[key], key
    assert (
        miss(nac_energies(kind, case, "casscf"), golden["casscf_energies"]) < ENERGY_BAR
    )
    for scheme, array in (("sc", "eigenvalues"), ("pc", "pc_eigenvalues")):
        want = npy_vector(QD_ENERGY / golden_name / f"{array}.npy")
        assert miss(nac_energies(kind, case, scheme), want) < ENERGY_BAR, scheme


def column(vectors: list, p: int, n: int) -> list[float]:
    """Column P of R: brute_force/'s n x n rows, coupling/'s flat run
    [P n, (P + 1) n)."""
    if isinstance(vectors[0], list):
        return [row[p] for row in vectors]
    return vectors[p * n : (p + 1) * n]


@pytest.mark.parametrize(
    ("kind", "name", "golden_name"),
    nac_cases(),
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_the_phase_rule(kind, name, golden_name):
    """Each column of R, SC and PC, has its largest component positive; and
    each brute-force root's CI vector its first coefficient within 1e-8 of
    its largest positive (row-major over the alpha and beta strings)."""
    case = nac(kind, name)
    reference, n = case["reference"], len(case["weights"])
    key = "vectors" if kind == "brute_force" else "heff_vectors"
    for scheme in ("sc", "pc"):
        for p in range(n):
            r = column(reference[f"{scheme}_{key}"], p, n)
            assert len(r) == n
            assert max(r, key=abs) > 0.0, (scheme, p)
    if kind == "brute_force":
        for root, ci in enumerate(reference["ci"]):
            values = flat(ci)
            largest = max(map(abs, values))
            first = next(v for v in values if abs(v) >= largest - PHASE_TIE)
            assert first > 0.0, root


def test_the_coupling_references_readme_section():
    """The section names both generators at the tag and states the phase
    rule."""
    text = DATA_README.read_text()
    start = text.index("## `qd_nevpt2_nac/`")
    end = text.find("\n## ", start + 1)
    section = text[start : end if end > 0 else None]
    for generator in NAC_GENERATORS.values():
        assert f"`{generator}" in section, generator
    for name in [*BRUTE_FORCE, *COUPLING]:
        assert f"`{name}`" in section, name
    assert "s_P s_Q" in section
