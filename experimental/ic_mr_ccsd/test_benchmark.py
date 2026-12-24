"""`benchmark.py`'s methods against other implementations, and its tables."""

from __future__ import annotations

import pathlib
import sys

import numpy
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools" / "emit")]
import benchmark  # noqa: E402
import states  # noqa: E402


def molecule(name: str) -> tuple:
    """The case's Mole, fitting set and mean field."""
    row = states.CASES[name]
    return (states.started if row["start"] else states.mean_field)(name, row)


@pytest.mark.parametrize("name", ["h2o_stretch_1.24", "lih_2.6", "h4_0.9", "n2_1.32"])
def test_nevpt2_against_block2(name):
    """Each class's PC-NEVPT2 energy against block2's, from a PySCF CASCI
    with the O 1s or N 1s frozen: 1e-8, block2's own cut being another."""
    import caspt2_reference as caspt2
    import nevpt2_reference

    state = states.load(name)
    ref = states.reference(state)
    _, _, mf = molecule(name)
    na, mo = state["na"], ref["mo"]
    if hasattr(mf.mo_coeff, "orbsym"):
        from pyscf import symm

        labels = symm.label_orb_symm(mf.mol, mf.mol.irrep_id, mf.mol.symm_orb, mo)
        mo = caspt2.pyscf.lib.tag_array(mo, orbsym=labels)
    casci = nevpt2_reference.fitted_casci(name, mf, na, sum(state["nelec"]), mo)
    d = caspt2.density(ref["ci"], ref["ncore"], na, mo.shape[1], ref["nelecas"])
    energies = numpy.diag(caspt2.fock(ref["h"], ref["b"], d))
    root = (ref["mo"], ref["ci"], energies)
    eris = nevpt2_reference.df_eris(casci, root)
    theirs = nevpt2_reference.block2(casci, root, eris, "pc", state["nfrozen"])
    ours, _, _ = benchmark.nevpt2_classes(state)
    worst = max(abs(ours[k] - theirs.get(k, 0.0)) for k in ours)
    print(f"{name}: {worst:.1e} of {sum(ours.values()):.6f}")
    assert worst <= 1e-8


@pytest.mark.parametrize("name", ["lih_2.2", "h4_0.7"])
def test_ccsd_against_the_molecules(name):
    """With nothing frozen, the CCSD over h and g is PySCF's DF-CCSD of the
    molecule: 1e-8."""
    from pyscf import cc

    _, _, mf = molecule(name)
    mf.conv_tol = 1e-12
    mf.kernel()
    solver = cc.CCSD(mf)
    solver.conv_tol, solver.conv_tol_normt, solver.max_cycle = 1e-10, 1e-8, 200
    solver.kernel()
    ours = benchmark.ccsd(states.load(name))
    print(f"{name}: {ours['energy'] - solver.e_tot:.1e}")
    assert solver.converged and ours["converged"]
    assert abs(ours["energy"] - solver.e_tot) <= 1e-8


@pytest.mark.parametrize("curve", states.CURVES)
def test_table_is_complete(curve):
    """Every point has every method; one that did not converge is marked,
    with its residual or, for NEVPT2, the classes refused."""
    table = benchmark.read(curve)
    points = {p["x"]: p for p in table["points"]}
    assert {x: p["case"] for x, p in points.items()} == states.CURVES[curve]
    for p in table["points"]:
        assert list(p["methods"]) == list(benchmark.METHODS)
        assert "kept" in p["methods"]["icmrccsd"]
        for method, e in p["methods"].items():
            assert isinstance(e["converged"], bool)
            if e["converged"]:
                assert abs(e["energy"] - p["e_fci"] - e["error"]) <= 1e-12
            elif method == "nevpt2":
                assert e["refused"]
            else:
                assert "residual" in e
    assert table["summary"] == benchmark.summary(table["points"])


@pytest.mark.parametrize("curve", states.CURVES)
def test_references_agree(curve):
    """The multireference methods' own reference energies are the case's:
    1e-10. FCI is below them and below CCSD's determinant."""
    worst = 0.0
    for p in benchmark.read(curve)["points"]:
        for method in ("icmrccsd", "caspt2", "nevpt2"):
            worst = max(worst, abs(p["methods"][method]["e_ref"] - p["e_ref"]))
        assert p["e_fci"] < p["e_ref"]
        assert p["e_fci"] < p["methods"]["ccsd"]["e_hf"]
    print(f"{curve}: {worst:.1e}")
    assert worst <= 1e-10


@pytest.mark.parametrize("method", benchmark.METHODS)
def test_table_is_what_the_code_gives(method):
    """One point of LiH, computed again: 1e-8."""
    p = benchmark.read("lih")["points"][3]
    again = benchmark.entry(p["case"], method)
    assert abs(again["energy"] - p["methods"][method]["energy"]) <= 1e-8
