"""tools/emit/rasci_reference.py and ci/gpu/tests/data/ras_direct_spin1.json
(#3467, docs/rasscf.md "The bars"): the committed fixture held to its
layout and its roots with the standard library alone, and (the `tools`
group's PySCF) the masked solver against `fci.direct_spin1` where no
determinant violates the limits.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ci" / "gpu" / "tests" / "data"
GENERATOR = ROOT / "tools" / "emit" / "rasci_reference.py"
REFERENCE = json.loads((DATA / "ras_direct_spin1.json").read_text())
SOURCES = {
    c["name"]: c for c in json.loads((DATA / "direct_spin1.json").read_text())["cases"]
}
CASES = {c["name"]: c for c in REFERENCE["cases"]}

# A stored root's norm and its energy against <c|sigma>: one dot product's
# rounding over a few hundred elements.
STORED = 1e-12
# The masked solver against direct_spin1: two diagonalizations' tolerance.
ROOTS = 1e-10


def string_class(s: int, ras: list[int]) -> tuple[int, int]:
    n1, n2, n3 = ras
    holes = n1 - bin(s & ((1 << n1) - 1)).count("1")
    return holes, bin(s >> (n1 + n2) & ((1 << n3) - 1)).count("1")


def dot(a: list[float], b: list[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def test_the_reference_records_its_generator_and_cases():
    assert GENERATOR.is_file()
    assert "tools/emit/rasci_reference.py" in REFERENCE["provenance"]["command"]
    assert REFERENCE["residual_bar"] == 1e-10
    cases = REFERENCE["cases"]
    # A singlet with all three spaces, N_alpha != N_beta, a triplet in
    # M_s = 1, an empty RAS1 and an empty RAS3.
    assert any(
        c["ras"] == [2, 2, 2] and c["n_alpha"] == c["n_beta"] == 3 for c in cases
    )
    assert any(c["n_alpha"] != c["n_beta"] for c in cases)
    assert any(c["n_alpha"] - c["n_beta"] == 2 and c["target_s2"] == 2 for c in cases)
    assert any(c["ras"][0] == 0 for c in cases)
    assert any(c["ras"][2] == 0 for c in cases)


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_case_lays_out_its_strings_and_blocks(name):
    case = CASES[name]
    ras, holes, elec = case["ras"], case["max_holes"], case["max_electrons"]
    assert sum(ras) == case["n_orbitals"]
    assert case["integrals"] in SOURCES
    for spin in ("alpha", "beta"):
        strings, classes = case[spin]["strings"], case[spin]["classes"]
        keys = [(*string_class(s, ras), s) for s in strings]
        assert keys == sorted(keys), spin
        at = 0
        for h, e, first, count in classes:
            assert first == at and count > 0
            assert all(string_class(s, ras) == (h, e) for s in strings[at : at + count])
            at += count
        assert at == len(strings)
    first = 0
    for start, a, b in case["blocks"]:
        ca, cb = case["alpha"]["classes"][a], case["beta"]["classes"][b]
        assert start == first
        assert ca[0] + cb[0] <= holes and ca[1] + cb[1] <= elec
        first += ca[3] * cb[3]
    assert first == case["dimension"] == len(case["determinants"])
    nb = math.comb(case["n_orbitals"], case["n_beta"])
    elements = [d[2] for d in case["determinants"]]
    assert len(set(elements)) == len(elements)
    for ia, ib, element in case["determinants"]:
        sa, sb = case["alpha"]["strings"][ia], case["beta"]["strings"][ib]
        ha, ea = string_class(sa, ras)
        hb, eb = string_class(sb, ras)
        assert ha + hb <= holes and ea + eb <= elec
        assert element // nb < math.comb(case["n_orbitals"], case["n_alpha"])


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_stored_root_is_normalized_in_the_space_at_its_energy(name):
    case = CASES[name]
    inside = {d[2] for d in case["determinants"]}
    e_core = SOURCES[case["integrals"]]["e_core"]
    vectors = [r["vector"] for r in case["roots"]] + case["vectors"]
    sigmas = [r["sigma"] for r in case["roots"]] + case["sigmas"]
    for stored in vectors + sigmas + [case["hdiag"]]:
        outside = [x for i, x in enumerate(stored["values"]) if i not in inside]
        assert all(x == 0.0 for x in outside)
    for stored in vectors:
        assert abs(dot(stored["values"], stored["values"]) - 1) < STORED
    for root in case["roots"]:
        c, s = root["vector"]["values"], root["sigma"]["values"]
        assert abs(e_core + dot(c, s) - root["energy"]) < STORED, name
        assert abs(root["s2"] - case["target_s2"]) < 1e-8, name
    energies = [r["energy"] for r in case["roots"]]
    assert energies == sorted(energies)
    average = case["state_average"]
    assert abs(math.fsum(average["weights"]) - 1) < 1e-15


def generator():
    spec = importlib.util.spec_from_file_location("rasci_reference", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("source", "nelec", "ras"),
    [
        ("h2o_631g_cas66", (3, 3), [2, 2, 2]),
        ("h2o_631g_cas66", (4, 2), [1, 3, 2]),
        ("n2_ccpvdz_cas66", (3, 2), [2, 2, 2]),
    ],
)
def test_with_no_violating_determinant_the_roots_are_direct_spin1s(source, nelec, ras):
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    numpy = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    from pyscf import fci
    from pyscf.fci import direct_spin1

    rasci = generator()
    case = SOURCES[source]
    n = case["n_orbitals"]
    h1 = numpy.array(case["h1"]["values"]).reshape(case["h1"]["shape"])
    eri = numpy.array(case["eri"]["values"]).reshape(case["eri"]["shape"])
    nroots = 4
    # The limits every determinant meets: all of RAS1 empty, RAS3 full.
    masked = rasci.RasFCI(ras, 2 * ras[0], 2 * ras[2])
    masked.nroots = nroots
    got, _ = masked.kernel(h1, eri, n, nelec, ecore=case["e_core"])
    assert masked.space(n, nelec).dimension == math.comb(n, nelec[0]) * math.comb(
        n, nelec[1]
    )

    solver = direct_spin1.FCI()
    solver.conv_tol = 1e-13
    solver.nroots = nroots
    solver.max_cycle = 400
    s = (nelec[0] - nelec[1]) / 2
    solver = fci.addons.fix_spin_(solver, shift=rasci.PENALTY, ss=s * (s + 1))
    want, vectors = solver.kernel(h1, eri, n, nelec, ecore=case["e_core"])
    for c in vectors:
        ss, _ = fci.spin_square(c, n, nelec)
        assert abs(ss - s * (s + 1)) < 1e-8
    assert numpy.abs(numpy.array(got) - numpy.array(want)).max() < ROOTS
