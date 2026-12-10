"""tools/emit/rasscf_reference.py and mcscf/gpu/tests/data/rasscf_df.json
(#3469, docs/rasscf.md "The references" and "The bars"): the DF RASCI
references and the RASSCF start point, held to their cases, their pairs
and their recorded checks with the standard library alone, and (the
`numeric` group's numpy, no PySCF) each stored energy rebuilt from its
stored integrals and RDMs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "tools" / "emit" / "rasscf_reference.py"
REFERENCE = json.loads(
    (ROOT / "mcscf" / "gpu" / "tests" / "data" / "rasscf_df.json").read_text()
)
CASES = {c["name"]: c for c in REFERENCE["cases"]}

# E_core + h.gamma + 1/2 (tu|vw).Gamma against a stored energy: one
# contraction's rounding over n_cas^4 terms.
ENERGY = 1e-10
# The generator's own bars (#3469's Acceptance).
BARS = {"own_rasci": 1e-10, "g_two_ways": 1e-10, "differences": 1e-6, "step": 1e-4}


def test_the_reference_records_its_generator_bars_and_cases():
    assert GENERATOR.is_file()
    assert "tools/emit/rasscf_reference.py" in REFERENCE["provenance"]["command"]
    assert REFERENCE["bars"] == BARS
    specs = [
        (c["ras"], c["max_holes"], c["max_electrons"], c["nelec"], c["weights"])
        for c in REFERENCE["cases"]
    ]
    # Water 6-31G at ras [2, 2, 2], two holes and two electrons: one
    # singlet, two at [0.5, 0.5], and the cation's doublet over DF-ROHF.
    assert ([2, 2, 2], 2, 2, [3, 3], [1.0]) in specs
    assert ([2, 2, 2], 2, 2, [3, 3], [0.5, 0.5]) in specs
    assert ([2, 2, 2], 2, 2, [3, 2], [1.0]) in specs
    assert {c["scf"] for c in REFERENCE["cases"]} == {"rhf", "rohf"}
    for case in REFERENCE["cases"]:
        # The minima are #3541's.
        assert "minimum" not in case
        for key, value in case["checks"].items():
            assert value <= BARS[key], (case["name"], key)


def tree_pairs(case: dict) -> list[tuple[int, int]]:
    """docs/rasscf.md's pairs: for q in a space, every p of a later one,
    q outer and p ascending."""
    n1, n2, n3 = case["ras"]
    ncore, nmo = case["ncore"], case["nmo"]
    bounds = [0, ncore, ncore + n1, ncore + n1 + n2, ncore + n1 + n2 + n3]
    out = []
    for start, end in zip(bounds, bounds[1:], strict=False):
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

    h, eri = load(case["h"]), load(case["eri"])
    ncas = case["ncas"]
    assert h.shape == (ncas, ncas) and eri.shape == (ncas,) * 4
    at = [(r["energy"], r["rdm1"], r["rdm2"]) for r in case["rasci"]["roots"]]
    start = case["start"]
    at.append((start["energy"], start["rdm1"], start["rdm2"]))
    for energy, rdm1, rdm2 in at:
        rdm1, rdm2 = load(rdm1), load(rdm2)
        rebuilt = (
            case["e_core"]
            + numpy.einsum("tu,tu", h, rdm1)
            + 0.5 * numpy.einsum("tuvw,tuvw", eri, rdm2)
        )
        assert abs(rebuilt - energy) < ENERGY
        assert abs(numpy.trace(rdm1) - sum(case["nelec"])) < 1e-10
