"""tools/emit/rasscf_reference.py and mcscf/gpu/tests/data/rasscf_df.json
(#3469, #3541, docs/rasscf.md "The references" and "The bars"): the DF
RASCI references, the RASSCF start point and the guarded RASSCF minima,
held to their cases, their pairs and their recorded checks and guards
with the standard library alone, and (the `numeric` group's numpy, no
PySCF) each stored energy rebuilt from its stored integrals and RDMs; and,
slow and with the `tools` group's PySCF, the guard refusing its planted
saddle and its planted route-dependent minimum (#4557).
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import pytest
from rerun import rerun

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "tools" / "emit" / "rasscf_reference.py"
REFERENCE = json.loads(
    (ROOT / "mcscf" / "gpu" / "tests" / "data" / "rasscf_df.json").read_text()
)
CASES = {c["name"]: c for c in REFERENCE["cases"]}

# E_core + h.gamma + 1/2 (tu|vw).Gamma against a stored energy: one
# contraction's rounding over n_cas^4 terms.
ENERGY = 1e-10
# The generator's own bars (#3469's and #3541's Acceptance).
BARS = {
    "own_rasci": 1e-10,
    "g_two_ways": 1e-10,
    "differences": 1e-6,
    "step": 1e-4,
    "minimum_gradient": 1e-8,
    "least_eigenvalue": 1e-3,
    "asymmetry": 1e-5,
    "own_casscf": 1e-9,
    "binds": 1e-5,
    "unique": 1e-7,
    "unique_converged": 3,
}
MINIMA = [c["name"] for c in REFERENCE["cases"] if "minimum" in c]


def test_the_reference_records_its_generator_bars_and_cases():
    assert GENERATOR.is_file()
    assert "tools/emit/rasscf_reference.py" in REFERENCE["provenance"]["command"]
    assert REFERENCE["bars"] == BARS
    specs = {
        c["name"]: (
            c["ras"],
            c["max_holes"],
            c["max_electrons"],
            c["nelec"],
            c["weights"],
        )
        for c in REFERENCE["cases"]
    }
    # #3469's: water 6-31G at ras [2, 2, 2], two holes and two electrons:
    # one singlet, two at [0.5, 0.5], and the cation's doublet over
    # DF-ROHF. A saddle of the relaxed energy, so no minimum.
    wide = [n for n, s in specs.items() if s[:3] == ([2, 2, 2], 2, 2)]
    assert sorted(specs[n][3:] for n in wide) == [
        ([3, 2], [1.0]),
        ([3, 3], [0.5, 0.5]),
        ([3, 3], [1.0]),
    ]
    assert not any("minimum" in CASES[n] for n in wide)
    # #3541's: the same three kinds over a distorted ammonia, each with its
    # minimum: four electrons in ras [1, 2, 1], the doublet three in
    # [1, 1, 2], one hole and one electron.
    assert sorted((specs[n][3], specs[n][4], CASES[n]["scf"]) for n in MINIMA) == [
        ([2, 1], [1.0], "rohf"),
        ([2, 2], [0.5, 0.5], "rhf"),
        ([2, 2], [1.0], "rhf"),
    ]
    for n in MINIMA:
        assert (specs[n][0], specs[n][1], specs[n][2]) in [
            ([1, 2, 1], 1, 1),
            ([1, 1, 2], 1, 1),
        ]
    assert {c["scf"] for c in REFERENCE["cases"]} == {"rhf", "rohf"}
    for case in REFERENCE["cases"]:
        for key, value in case["checks"].items():
            assert value <= BARS[key], (case["name"], key)


def tree_pairs(case: dict) -> list[tuple[int, int]]:
    """docs/rasscf.md's pairs: for q in a space, every p of a later one,
    q outer and p ascending."""
    n1, n2, n3 = case["ras"]
    ncore, nmo = case["ncore"], case["nmo"]
    bounds = [0, ncore, ncore + n1, ncore + n1 + n2, ncore + n1 + n2 + n3]
    out = []
    for start, end in itertools.pairwise(bounds):
        out += [(p, q) for q in range(start, end) for p in range(end, nmo)]
    return out


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_start_holds_the_pairs_in_the_trees_order(name):
    case = CASES[name]
    start = case["start"]
    assert [(p, q) for p, q, _, _ in start["pairs"]] == tree_pairs(case)
    norm = math.sqrt(math.fsum(g * g for _, _, g, _ in start["pairs"]))
    assert abs(norm - start["gradient_norm"]) <= 1e-12 * max(1.0, norm)
    assert case["c"]["shape"] == [case["nao"], case["nmo"]]


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_rasci_root_is_normalized_and_weighted_into_the_start(name):
    case = CASES[name]
    roots = case["rasci"]["roots"]
    assert len(roots) == len(case["weights"])
    for root in roots:
        assert abs(math.fsum(x * x for x in root["ci"]["values"]) - 1) < 1e-12
    energies = [r["energy"] for r in roots]
    assert energies == sorted(energies)
    weighted = math.fsum(w * e for w, e in zip(case["weights"], energies, strict=True))
    assert abs(weighted - case["start"]["energy"]) < 1e-12


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_stored_energy_is_its_integrals_over_its_rdms(name):
    numpy = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    case = CASES[name]

    def load(stored):
        return numpy.array(stored["values"]).reshape(stored["shape"])

    ncas = case["ncas"]
    start = case["start"]
    points = [(case, case["rasci"]["roots"], start)]
    if "minimum" in case:
        minimum = case["minimum"]
        points.append((minimum, minimum["roots"], minimum))
    for integrals, roots, weighted in points:
        h, eri = load(integrals["h"]), load(integrals["eri"])
        assert h.shape == (ncas, ncas) and eri.shape == (ncas,) * 4
        at = [(r["energy"], r["rdm1"], r["rdm2"]) for r in roots]
        at.append((weighted["energy"], weighted["rdm1"], weighted["rdm2"]))
        for energy, rdm1, rdm2 in at:
            rdm1, rdm2 = load(rdm1), load(rdm2)
            rebuilt = (
                integrals["e_core"]
                + numpy.einsum("tu,tu", h, rdm1)
                + 0.5 * numpy.einsum("tuvw,tuvw", eri, rdm2)
            )
            assert abs(rebuilt - energy) < ENERGY
            assert abs(numpy.trace(rdm1) - sum(case["nelec"])) < 1e-10


@pytest.mark.parametrize("name", MINIMA)
def test_each_minimum_passed_its_guard(name):
    """The guard's quantities as written: ||g|| over every pair, the
    relaxed Hessian's least eigenvalue and asymmetry, the limits' bind
    over the same active orbitals and the CI's roots weighted."""
    case = CASES[name]
    minimum = case["minimum"]
    assert [(p, q) for p, q, _, _ in minimum["pairs"]] == tree_pairs(case)
    norm = math.sqrt(math.fsum(g * g for _, _, g, _ in minimum["pairs"]))
    assert abs(norm - minimum["gradient_norm"]) <= 1e-12
    assert norm <= BARS["minimum_gradient"]
    assert minimum["relaxed_least_eigenvalue"] > BARS["least_eigenvalue"]
    assert minimum["relaxed_asymmetry"] <= BARS["asymmetry"]
    assert minimum["energy"] - minimum["casscf_energy"] > BARS["binds"]
    assert minimum["energy"] < case["start"]["energy"]
    energies = [r["energy"] for r in minimum["roots"]]
    assert len(energies) == len(case["weights"]) and energies == sorted(energies)
    weighted = math.fsum(w * e for w, e in zip(case["weights"], energies, strict=True))
    assert abs(weighted - minimum["energy"]) < 1e-12
    for root in minimum["roots"]:
        assert abs(math.fsum(x * x for x in root["ci"]["values"]) - 1) < 1e-12
    assert minimum["c"]["shape"] == [case["nao"], case["nmo"]]
    unique = minimum["checks"]["unique"]
    assert unique["spread"] <= BARS["unique"]
    assert BARS["unique_converged"] <= unique["converged"] <= 4
    for key, value in minimum["checks"].items():
        if key != "unique":
            assert value <= BARS[key], (name, key)


@pytest.mark.slow
def test_the_guard_refuses_the_planted_cases():
    """`--check-guard` (about ten minutes at six threads): #3469's water
    [2, 2, 2] state-specific case at PySCF's DF-CASSCF natural orbitals,
    which the guard refuses naming the relaxed Hessian's least eigenvalue;
    and #3541's `nh3_631g_ras121` and `nh3_631g_ras121_sa2`, whose
    converged perturbed starts reach other minima, which the uniqueness
    check refuses naming the spread (#4557)."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    run = rerun(
        GENERATOR,
        "--check-guard",
        seconds=1050,
        capture_output=True,
        text=True,
    )
    assert "refused: h2o_631g_ras222: no minimum written" in run.stdout
    assert "least eigenvalue" in run.stdout
    for name in ["nh3_631g_ras121", "nh3_631g_ras121_sa2"]:
        assert f"refused: {name}: no minimum written: the converged" in run.stdout
