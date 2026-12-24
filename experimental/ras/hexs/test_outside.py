"""The checks of `outside.py` (#5783): each part against OpenMolcas's
numbers at the issue's bars, and H0's one element OpenMolcas has otherwise.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/hexs/test_outside.py

from the repository root. `results/outside/<reference>.json` is what
`python -m hexs.outside` wrote; the RASSCF and RASPT2 cases read it, and
the CI and the dipoles are computed again. One pass is too
(`test_recorded_pass`).
"""

from __future__ import annotations

import numpy
import pytest
from pyscf.fci import cistring, direct_nosym
from raspt2 import outside as raspt2_outside

from hexs import outside, pt2, test_pt2

caspt2 = outside.caspt2
RELAXED = [r for r in outside.REFERENCES if r.endswith("_sa4")]
CORE_HOLE = [r for r in outside.REFERENCES if "_hexs_" in r]
MINIMIZED = [r for r in outside.REFERENCES if "rasscf" in outside.parts_of(r)]
# The recorded pass made again: rounding, at the solves' condition.
AGAIN = 1e-9


@pytest.mark.parametrize("ref", outside.REFERENCES)
def test_space(ref):
    """The CI roots at OpenMolcas's orbitals, the core hole in each."""
    out = outside.space(ref)
    print(f"{ref}: {out['miss']}, factor {out['factor_miss']:.1e}")
    assert out["factor_miss"] <= raspt2_outside.FACTOR
    assert outside.largest(out["miss"]) <= outside.ROOT
    assert out["one_s_is_first_s"]
    holes = outside.openmolcas()["references"][ref]["min_holes"]
    if holes:
        for n in out["ras1_occupation"]:
            assert abs(n - (2 - holes)) < 1e-8


@pytest.mark.parametrize("ref", MINIMIZED)
def test_rasscf(ref):
    """The held route's end is OpenMolcas's point; that point's index here."""
    out = outside.stored(ref)["rasscf"]
    for key in ("at_openmolcas_orbitals", "route_end"):
        p = out[key]
        print(f"{ref} {key}: {p['miss']}, least {p['least_eigenvalue']}")
        assert p["one_s_intact"]
        assert outside.largest([*p["miss"], p["average_miss"]]) <= outside.RASSCF
        # Water's averaged roots stop on the symmetric saddle in both.
        saddle = ref == "h2o_hexs_sa4"
        assert p["negative_eigenvalues"] == (1 if saddle else 0)
        assert ("minimum" in out) == saddle


@pytest.mark.parametrize("ref", RELAXED)
def test_dipoles(ref):
    out = outside.dipole_part(ref)
    assert abs(out["ground_miss"]) <= outside.ROOT
    for s in out["sticks"]:
        print(f"{ref}: {s['norm_miss']:+.1e} {s['f_miss']:+.1e}")
        for key in ("norm_miss", "component_miss", "f_miss", "overlap_miss"):
            assert abs(s[key]) <= outside.DIPOLE, key


def test_vjtu_vjai_coupling():
    """H0 between Si and Sijr (VJTU and VJAI), and between their mirror
    images Sr and Srsi, against E_pq applied by PySCF's determinant code
    over every orbital: the oracle's elements are the operators', so the
    factor sqrt(2) is OpenMolcas's."""
    state, result = test_pt2.small("hexs"), test_pt2.small_pass("hexs", "keep")
    nc, na, n = state["ncore"], state["nact"], state["h"].shape[0]
    nelec = tuple(nc + x for x in state["nelecas"])
    strings = [cistring.make_strings(range(na), x) for x in state["nelecas"]]
    core = (1 << nc) - 1
    at = [
        cistring.strs2addr(n, x, (numpy.asarray(s) << nc) | core)
        for x, s in zip(nelec, strings, strict=True)
    ]
    c0 = numpy.zeros([cistring.num_strings(n, x) for x in nelec])
    c0[numpy.ix_(*at)] = state["ci"]

    def one_body(f, c):
        # contract_1e's f[p, q] is E_pq's coefficient.
        return direct_nosym.contract_1e(numpy.asarray(f, float), c, n, nelec)

    def excite(p, q, c):
        unit = numpy.zeros((n, n))
        unit[p, q] = 1.0
        return one_body(unit, c)

    ranges = {
        "c": range(nc),
        "a": range(nc, nc + na),
        "v": range(nc + na, n),
    }

    def made(name):
        """Every function of a class, off the CAS space already."""
        out = []
        for label, (first, second) in caspt2.functions(name, ranges):
            inner = excite(label[second[0]], label[second[1]], c0)
            out.append(excite(label[first[0]], label[first[1]], inner).ravel())
        return numpy.array(out)

    f = result["fock"]
    assert numpy.abs(f[:nc, nc + na :]).max() > 1e-3
    for x, y in (("Si", "Sijr"), ("Sr", "Srsi")):
        bra, ket = made(x), made(y)
        image = numpy.array([one_body(f, v.reshape(c0.shape)).ravel() for v in ket])
        block = result["h_raw"][result["slices"][x], result["slices"][y]].toarray()
        miss = numpy.abs(bra @ image.T - block).max()
        print(f"{x}-{y}: {miss:.1e} of {numpy.abs(block).max():.1e}")
        assert numpy.abs(block).max() > 1e-3
        assert miss < 1e-12


def rows(ref):
    for entry in outside.stored(ref)["pt2"]:
        for suffix, row in entry["cases"].items():
            yield entry["root"], suffix, row


@pytest.mark.parametrize("ref", CORE_HOLE)
def test_openmolcas_keeps(ref):
    """OpenMolcas is "keep" with its own VJTU-VJAI factor: within the bar at
    every root and shift, those with a valence intruder too, where
    "project" is not at one. Its functions are "keep"'s, by count and by
    their denominators."""
    for root, suffix, row in rows(ref):
        theirs, keep = row["openmolcas"], row["keep_sgm"]
        misses = [keep["miss"], keep["non_variational_miss"]]
        print(
            f"{ref} {root} {suffix} (weight {theirs['reference_weight']}): {misses}, "
            f"without the factor {row['keep']['miss']:+.1e}"
        )
        d = theirs["denominators"]
        assert keep["functions"] == d["functions"]
        assert keep["refill_functions"] == d["refill_functions"]
        assert numpy.allclose(
            keep["refill_denominators"], d["refill_denominators"], atol=1e-6, rtol=0
        )
        assert outside.largest(misses) <= outside.E2_BAR
        for other in outside.VARIANTS[1:]:
            for tail in ("", "_sgm"):
                assert abs(row[other + tail]["miss"]) > outside.E2_BAR


@pytest.mark.parametrize("ref", CORE_HOLE)
def test_oracle_gates(ref):
    for entry in outside.stored(ref)["pt2"]:
        for variant, checks in entry["checks"].items():
            for key, bar in test_pt2.GATES.items():
                assert checks[key] <= bar, (entry["root"], variant, key)


def test_recorded_pass():
    """Water's first averaged root again, both variants."""
    ref = "h2o_hexs_sa4"
    one = pt2.root(outside.load(ref), 0)
    (_, suffix, row), *_ = rows(ref)
    for variant in outside.VARIANTS:
        result = pt2.pt2(one, variant)
        solved = outside.scaled(result, outside.SGM_FACTOR)
        got = solved["solutions"][outside.SHIFTS[suffix]]["corrected"]
        assert abs(got - row[f"{variant}_sgm"]["e2_variational"]) < AGAIN
