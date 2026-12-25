"""mcscf/gpu/tests/data/caspt2/hexs/, the core-excited references
(`tools/emit/hexs_reference.py`, #6029): the manifest strict JSON and held
to its generator's cases, bars, recorded gate misses and uniqueness
verdicts, each case's arrays to the README's names and shapes, with the
standard library alone; and (the `tools` group, so CI's fast tier skips
them, `slow`, so the push gate does too) the generator's guard run again
on every committed minimum, and one RASPT2 case from its committed
reference against the committed energies.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from rerun import rerun
from test_raspt2_reference import CLASSES, SHIFTS, npy_header, strict

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "caspt2" / "hexs"
EMIT = ROOT / "tools" / "emit" / "hexs_reference.py"
MANIFEST = strict((DATA / "hexs.json").read_text())
CASES = MANIFEST["cases"]
# name: (nvirt, naux); both have two inactive and five active orbitals.
MOLECULES = {"h2o_631g_hexs114": (6, 116), "nh3_str2_631g_hexs114": (8, 139)}
NC, NA, NCI = 2, 5, (10, 10)
# Per suffix: kind, min_holes, max_holes, roots, and the determinants of
# three and three electrons in [1, 4, 0] at those holes: with C(4, 2) = 6
# strings a spin of a full 1s and C(4, 3) = 4 of an empty one, 6 * 6 at no
# hole, 2 * 6 * 4 at one and 4 * 4 at two.
REFERENCES = {
    "_ground": ("rasscf", 0, 1, 1, 84),
    "": ("rasci", 1, 1, 4, 48),
    "_dexs": ("rasci", 2, 2, 1, 16),
    "_ss": ("rasscf", 1, 1, 1, 48),
    "_sa4": ("rasscf", 1, 1, 4, 48),
}
PT2 = {"_ground": None, "_ss": 0, "_sa4": 1}
SPACES = {
    f"{m}{s}": (m, s)
    for m in MOLECULES
    for s in REFERENCES
    if s != "_dexs" or m.startswith("h2o")
}
MINIMA = [n for n, (_, s) in SPACES.items() if REFERENCES[s][0] == "rasscf"]
PT2_CASES = [n for n, (_, s) in SPACES.items() if s in PT2]
# The minimum the route from its own start does not reach.
SADDLE = "h2o_631g_hexs114_sa4"
# The generator's own gates (hartree): caspt2_reference's of each pass, and
# rasscf_reference's of a minimum.
TOLERANCES = {
    "e0_determinants": 1e-12,
    "h0_symmetry": 1e-12,
    "cross_class_metric": 1e-14,
    "uncoupled_h0": 1e-14,
    "cas_projection": 1e-14,
    "reference_energy": 1e-10,
    "coupled_residual": 1e-11,
    "minimum_gradient": 1e-8,
    "least_eigenvalue": 1e-3,
    "unique": 1e-7,
    "unique_converged": 3,
}
# The rerun's case: one pass, at a minimum over a core hole.
RERUN = "nh3_str2_631g_hexs114_ss_pt2"
ENERGY_BAR = 1e-10


def check_shapes(name: str, want: dict) -> None:
    """The case's arrays are `want`'s, float64, each its shape."""
    assert {p.stem for p in (DATA / name).glob("*.npy")} == set(want), name
    for key, shape in want.items():
        header = npy_header(DATA / name / f"{key}.npy")
        assert header["descr"] == "<f8", (name, key)
        assert header["shape"] == shape, (name, key)


def check_space(name: str, record: dict) -> int:
    """The record's space is its reference's; its orbital count."""
    molecule, suffix = SPACES[name]
    kind, low, high, roots, determinants = REFERENCES[suffix]
    nv, naux = MOLECULES[molecule]
    assert (record["kind"], record["weights"]) == (kind, [1 / roots] * roots)
    assert (record["min_holes"], record["max_holes"]) == (low, high)
    assert (record["ras"], record["max_electrons"]) == ([1, 4, 0], 0)
    assert record["subspaces"] == [1, 4, 0]
    assert (record["ncore"], record["nact"], record["nvirt"]) == (NC, NA, nv)
    assert (record["naux"], record["nelecas"]) == (naux, [3, 3])
    assert record["determinants"] == determinants
    return NC + NA + nv


def check_gates(name: str, checks: dict) -> None:
    checks = dict(checks)
    assert checks.pop("zero_shift_bitwise") is True, name
    for key, miss in checks.items():
        assert miss < TOLERANCES[key], (name, key, miss)


def energies(root: dict) -> dict:
    """Every energy a root of a RASPT2 case records, by a flat key."""
    out = {k: root[k] for k in ("energy", "e_ref", "e0")}
    for kind, solution in root["energies"].items():
        out[f"{kind}/total"] = solution["total"]
        out[f"{kind}/corrected"] = solution["corrected"]
        for part in ("uncoupled", "uncoupled_corrected"):
            for name, value in solution[part].items():
                out[f"{kind}/{part}/{name}"] = value
    return out


def test_the_manifest_records_its_generator_and_bars():
    assert "hexs_reference.py" in MANIFEST["provenance"]["command"]
    assert MANIFEST["tolerances"] == TOLERANCES
    assert list(MANIFEST["classes"]) == list(CLASSES)
    want = {*SPACES, *(f"{n}_pt2" for n in PT2_CASES)}
    want |= {f"{m}{s}" for m in MOLECULES for s in ("_sa4_xms", "_dipoles")}
    assert set(CASES) == want
    directories = {p.name for p in DATA.iterdir() if p.is_dir()}
    assert directories == {n for n in want if not n.endswith("_ground_pt2")}


@pytest.mark.parametrize("name", SPACES)
def test_each_reference_is_its_space_and_arrays(name):
    record = CASES[name]
    nmo, n = check_space(name, record), len(record["weights"])
    assert len(record["energies"]) == n
    assert record["energies"] == sorted(record["energies"])
    assert record["checks"]["one_s_is_first_s"] is True
    assert record["checks"]["one_s_coefficient"] > 0.99
    want = {"h1": (nmo, nmo), "mo": (nmo, nmo), "b": (record["naux"], nmo, nmo)}
    want |= {"ci": (n, *NCI), "ci_ras": (n, record["determinants"])}
    check_shapes(name, want)


@pytest.mark.parametrize("name", MINIMA)
def test_each_minimum_met_the_guard_and_has_its_verdict(name):
    """The guard's bars over the held pairs, and the uniqueness check's
    verdict: every minimum a reference for a loop but the one its own
    route does not reach."""
    record = CASES[name]
    assert record["held"]
    assert record["checks"]["gradient_norm"] < TOLERANCES["minimum_gradient"]
    assert record["checks"]["least_eigenvalue"] > TOLERANCES["least_eigenvalue"]
    verdict = record["uniqueness"]
    turned = verdict["refused"] is None
    if turned:
        assert verdict["spread"] <= TOLERANCES["unique"]
        assert verdict["converged"] >= TOLERANCES["unique_converged"]
    own = record["checks"].get("descent_steps", 0) == 0
    assert verdict["own_route"] is own
    assert verdict["passes"] is (own and turned)
    assert verdict["own_route"] is (name != SADDLE)


@pytest.mark.parametrize("name", PT2_CASES)
def test_each_raspt2_case_met_its_gates_and_has_its_arrays(name):
    record = CASES[f"{name}_pt2"]
    nmo = check_space(name, record)
    assert record["arrays_root"] == PT2[SPACES[name][1]]
    assert len(record["roots"]) == len(record["weights"])
    for root in record["roots"]:
        check_gates(name, root["checks"])
        assert set(root["energies"]) == set(SHIFTS)
        assert all(math.isfinite(x) for x in energies(root).values())
        # Something refills the core where there is a hole to refill.
        assert any(root["struck"].values()) is (record["min_holes"] > 0)
        assert not any(root["struck"][k] for k in ("Sijrs", "Srsi", "Srs"))
    if record["arrays_root"] is None:
        return
    labels = record["roots"][record["arrays_root"]]["labels"]
    labels = {k: tuple(v) for k, v in labels.items()}
    want = {"h1": (nmo, nmo), "fock": (nmo, nmo), "b": (record["naux"], nmo, nmo)}
    want |= {"ci": NCI, "ci_ras": (record["determinants"],)}
    for k in CLASSES:
        d = NA ** MANIFEST["classes"][k]["labels"].count("a") * (1 + (k == "Sir"))
        want |= {f"rhs_{k}": labels[k], f"probe_{k}": labels[k]}
        want |= {f"metric_{k}": (d, d), f"h0_{k}": (d, d)}
    for pairs in MANIFEST["couplings"].values():
        for x, y in pairs:
            want |= {f"sigma_{x}_{y}": labels[x], f"sigma_{y}_{x}": labels[y]}
    check_shapes(f"{name}_pt2", want)


@pytest.mark.parametrize("molecule", MOLECULES)
def test_each_xms_case_met_its_gates_and_has_its_arrays(molecule):
    name = f"{molecule}_sa4_xms"
    record = CASES[name]
    nmo = check_space(f"{molecule}_sa4", record)
    check_gates(name, record["checks"])
    assert set(record["xms"]["shifts"]) == set(SHIFTS)
    for shift in record["xms"]["shifts"].values():
        assert len(shift["energies"]) == 4
        assert all(math.isfinite(e) for e in shift["energies"])
    want = {"h1": (nmo, nmo), "b": (record["naux"], nmo, nmo)}
    want |= {"ci": (4, *NCI), "ci_ras": (4, record["determinants"])}
    check_shapes(name, want | {"fock_xms": (4, nmo, nmo)})


@pytest.mark.parametrize("molecule", MOLECULES)
def test_each_dipole_case_has_its_arrays(molecule):
    record = CASES[f"{molecule}_dipoles"]
    assert (record["ground"], record["roots"]) == (f"{molecule}_ground", molecule)
    first = CASES[f"{molecule}_ground"]["energies"][0]
    for stick, energy in zip(
        record["sticks"], CASES[molecule]["energies"], strict=True
    ):
        assert abs(stick["excitation"] - (energy - first)) < 1e-12
    want = {"trans_dm1": (4, NA, NA), "overlap": (4,), "dipole": (4, 3)}
    check_shapes(f"{molecule}_dipoles", want)


@pytest.fixture
def tools():
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    pytest.importorskip("block2", reason="needs the `tools` dependency group")
    pytest.importorskip("numpy", reason="needs the `numeric` dependency group")


@pytest.mark.slow
def test_every_minimum_passes_the_guard_again(tools):
    """The guard at each committed minimum's `mo`: the generator exits
    non-zero, naming the case, where one is refused."""
    done = rerun(EMIT, "--check-guard", seconds=180, capture_output=True, text=True)
    print(done.stdout)
    for name in MINIMA:
        assert f"{name}: guard " in done.stdout


@pytest.mark.slow
def test_the_generator_reproduces_a_raspt2_case(tools, tmp_path):
    """The oracle rerun on ammonia's `_ss_pt2` from its committed
    reference: every energy it records, and through the generator's own
    `--compare` every array. From the written orbitals, since a rerun
    RASSCF stops anywhere within its gradient tolerance and RASPT2 is first
    order in the orbitals."""
    args = ("--only", RERUN, "--inputs", DATA, "--compare", DATA, "--out", tmp_path)
    rerun(EMIT, *args, seconds=120)
    (new,) = strict((tmp_path / "hexs.json").read_text())["cases"][RERUN]["roots"]
    (committed,) = CASES[RERUN]["roots"]
    old, fresh = energies(committed), energies(new)
    assert set(fresh) == set(old)
    worst = max((abs(fresh[k] - old[k]), k) for k in old)
    print(f"regeneration's largest energy difference: {worst}")
    assert worst[0] < ENERGY_BAR
