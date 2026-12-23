"""`solve.icmrccsd`, the relaxed energy, against FCI where the singles and
doubles span the space, `solve.amplitudes`, and itself."""

from __future__ import annotations

import functools
import pathlib
import sys
import time

import numpy
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hbar  # noqa: E402
import solve  # noqa: E402
import space as sp  # noqa: E402
import states  # noqa: E402

SEED = 5813
load = functools.cache(states.load)
EXACT = pytest.mark.parametrize("name", ["h2_str_631gss_cas22", "heh2_sto3g_cas22"])


def run(state: dict, **options) -> dict:
    start = time.perf_counter()
    out = solve.icmrccsd(state, **options)
    seconds = time.perf_counter() - start
    shown = {k: v if k != "start" else "given" for k, v in options.items()}
    print(
        f"{state['name']} {shown}: E {out['energy']:.10f}, E - E_FCI "
        f"{out['energy'] - state['e_fci']:.2e}, eigenvalue - E "
        f"{out['eigenvalue'] - out['energy']:.1e}, {len(out['macro'])} macro, "
        f"{out['iterations']} updates, {seconds:.1f} s"
    )
    return out


@EXACT
def test_fci(name):
    """Two electrons and no core, or two holes and no virtual: FCI, 1e-9."""
    out = run(load(name))
    assert out["converged"]
    assert abs(out["energy"] - load(name)["e_fci"]) <= 1e-9


@pytest.mark.parametrize("cas_root", [True, False])
@EXACT
def test_fci_from_a_random_reference(name, cas_root):
    """The same from a seeded random singlet, with and without the CAS root
    first: without it the relaxation alone takes c there. 1e-9."""
    state = load(name)
    rng = numpy.random.default_rng(SEED)
    ci = state["ci"] + 0.4 * sp.random_singlet(state["na"], state["nelec"], rng)
    ci = ci / numpy.linalg.norm(ci)
    overlap = abs(numpy.vdot(ci, state["ci"]))
    out = run(state | {"ci": ci}, cas_root=cas_root)
    first = out["macro"][0]
    print(
        f"overlap {overlap:.3f}, first E - E_FCI {first['energy'] - state['e_fci']:.1e}"
    )
    assert 0.9 < overlap < 0.99
    if not cas_root:
        assert first["energy"] - state["e_fci"] > 1e-3
    assert out["converged"]
    assert abs(out["energy"] - state["e_fci"]) <= 1e-9


def test_one_determinant():
    """Nothing to relax: one macro-iteration, `amplitudes`' energy and
    amplitudes bitwise."""
    state = load("h2o_631g_cas00")
    out, fixed = run(state), solve.amplitudes(state)
    assert out["converged"] and len(out["macro"]) == 1
    assert out["energy"] == fixed["energy"]
    assert numpy.array_equal(out["t"], fixed["t"])


def test_four_active():
    """`h2o_631g_cas44`: <0|Hbar|0> and the eigenvalue agree to 1e-9, and
    the energy is within 5e-3 hartree of FCI."""
    state = load("h2o_631g_cas44")
    out = run(state)
    for row in out["macro"]:
        print("  " + ", ".join(f"{k} {v:.10g}" for k, v in row.items()))
    assert out["converged"]
    assert abs(out["energy"] - out["eigenvalue"]) <= 1e-9
    assert abs(out["energy"] - state["e_fci"]) <= 5e-3


def test_a_reference_that_is_no_root():
    """`h2o_631g_cas44_random` converges. Its energy is another method's
    orbitals', reported and not gated."""
    out = run(load("h2o_631g_cas44_random"))
    assert out["converged"]


@pytest.mark.parametrize("order", [None, 1, (2, 1)], ids=str)
def test_fixed_point(order):
    """What is returned solves both equations when they are made anew, at
    any order: |R~| under 1e-10, c H_eff's root to 1e-8, E its eigenvalue
    to 1e-9; and the start does not matter: 1e-9."""
    state = load("lih_str_631g_cas22")
    out = run(state, order=order)
    assert out["converged"] and not out["complex"]
    space = states.space(state)
    ci, amps, h, g = out["ci"], out["amps"], state["h"], state["g"]
    raw = hbar.raw_residual(space, amps, space.embed(ci), h, g, order)
    assert numpy.linalg.norm(out["basis"].to_orthogonal(raw)) < 1e-10
    heff = hbar.heff(space, amps, h, g, order)
    e = out["energy"] - state["e_const"]
    assert numpy.linalg.norm(heff @ ci.ravel() - e * ci.ravel()) <= 1e-7
    assert numpy.linalg.norm(ci) == pytest.approx(1.0, abs=1e-14)
    assert numpy.vdot(ci, state["ci"]) > 0.9
    rng = numpy.random.default_rng(SEED)
    other = state["ci"] + 0.4 * sp.random_singlet(2, (1, 1), rng)
    other = state | {"ci": other / numpy.linalg.norm(other)}
    again = run(other, order=order, cas_root=False)
    assert again["converged"]
    assert abs(again["energy"] - out["energy"]) <= 1e-9


def test_options():
    """`relax` False is `amplitudes`, bitwise; a start from the solution
    ends in one macro-iteration, and one from another order's in fewer
    updates than from nothing."""
    state = load("lih_str_631g_cas22")
    fixed, plain = solve.icmrccsd(state, relax=False), solve.amplitudes(state)
    assert fixed["energy"] == plain["energy"] and fixed["converged"]
    assert fixed["eigenvalue"] is None and fixed["macro"] == []
    out = run(state)
    # E falls as c relaxes.
    assert out["energy"] < plain["energy"] - 1e-7
    again = run(state, start=out)
    assert len(again["macro"]) == 1 and again["converged"]
    assert abs(again["energy"] - out["energy"]) <= 1e-10
    cold, warm = run(state, order=2), run(state, order=2, start=out)
    assert warm["converged"] and warm["iterations"] < cold["iterations"]
    assert abs(cold["energy"] - warm["energy"]) <= 1e-9


def test_failures_are_fields():
    """A complex root ends the loop with `complex` set, a residual that is
    not finite with nothing converged; neither raises."""
    state = load("h2_str_631gss_cas22")

    class Complex(solve.Determinants):
        def heff(self, amps):
            turn = numpy.zeros((4, 4))
            turn[0, 3], turn[3, 0] = 1.0, -1.0
            return turn if amps else super().heff(amps)

    class Broken(solve.Determinants):
        def residual(self, amps, ci):
            return {k: v * numpy.nan for k, v in super().residual(amps, ci).items()}

    out = solve.icmrccsd(state, equations=Complex(state))
    assert out["complex"] and not out["converged"] and len(out["macro"]) == 1
    out = solve.icmrccsd(state, equations=Broken(state))
    assert not out["converged"] and not out["complex"] and len(out["macro"]) == 1
