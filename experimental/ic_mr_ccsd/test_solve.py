"""`solve.py`'s amplitudes at a fixed reference against PySCF's CCSD, FCI,
itself in other orbitals, and its preconditioner in determinants."""

from __future__ import annotations

import functools
import pathlib
import sys
import time

import numpy
import pytest
from pyscf import cc, gto, scf
from pyscf.fci import addons
from scipy import linalg

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hbar  # noqa: E402
import operators as op  # noqa: E402
import solve  # noqa: E402
import states  # noqa: E402

SEED = 5811
load = functools.cache(states.load)


def run(state: dict, **options) -> dict:
    start = time.perf_counter()
    out = solve.amplitudes(state, **options)
    seconds = time.perf_counter() - start
    print(
        f"{state['name']}: E {out['energy']:.10f}, E - E_FCI "
        f"{out['energy'] - state['e_fci']:.2e}, {out['iterations']} iterations, "
        f"|R| {out['history'][-1]:.1e}, {out['basis'].size} kept, {seconds:.1f} s"
    )
    return out


@functools.cache
def solved(name: str) -> dict:
    out = run(load(name))
    assert out["converged"], out["history"][-5:]
    return out


def rotated(state: dict, spaces: str, seed: int) -> dict:
    """The state in core, active or virtual orbitals ("c", "a", "v") turned
    among themselves, the CI vector carried along."""
    rng = numpy.random.default_rng(SEED + seed)
    parts = []
    for kind, n in zip("cav", (state["nc"], state["na"], state["nv"]), strict=True):
        k = rng.uniform(-1.0, 1.0, (n, n))
        parts.append(linalg.expm(k - k.T) if kind in spaces else numpy.eye(n))
    u = linalg.block_diag(*parts)
    g = state["g"]
    for _ in range(4):
        g = numpy.tensordot(g, u, axes=(0, 0))
    ci = addons.transform_ci_for_orbital_rotation(
        state["ci"], state["na"], state["nelec"], parts[1]
    )
    # The rounding of four contractions is not eightfold symmetric.
    return state | {"h": u.T @ state["h"] @ u, "g": g, "ci": ci}


def pyscf_ccsd(state: dict) -> float:
    """The total closed-shell CCSD energy over the case's h and g."""
    n = state["nc"]
    mol = gto.M(verbose=0)
    mol.nelectron = 2 * n
    mol.incore_anyway = True
    mf = scf.RHF(mol)
    h, m = state["h"], len(state["h"])
    mf.get_hcore = lambda *_: h
    mf.get_ovlp = lambda *_: numpy.eye(m)
    mf._eri = state["g"]
    mf.mo_coeff, mf.mo_occ = numpy.eye(m), numpy.array([2.0] * n + [0.0] * (m - n))
    mf.mo_energy = numpy.diag(mf.get_fock())
    mf.converged, mf.e_tot = True, mf.energy_elec()[0]
    ccsd = cc.CCSD(mf)
    ccsd.conv_tol, ccsd.conv_tol_normt, ccsd.max_cycle = 1e-12, 1e-10, 200
    ccsd.kernel()
    assert ccsd.converged
    return float(ccsd.e_tot + state["e_const"])


def test_closed_shell_is_ccsd():
    """No active orbital: PySCF's CCSD over the same h and g, 1e-9."""
    miss = solved("h2o_631g_cas00")["energy"] - pyscf_ccsd(load("h2o_631g_cas00"))
    print(f"miss {miss:.2e}")
    assert abs(miss) <= 1e-9


@pytest.mark.parametrize("name", ["h2o_631g_cas21", "h2o_631g_cas01", "h2o_631g_cas42"])
def test_one_csf_is_ccsd(name):
    """The same determinant with full or empty active orbitals: the same
    energy, 1e-9, from the same number of kept functions."""
    one, closed = solved(name), solved("h2o_631g_cas00")
    print(f"{one['kept']}: miss {one['energy'] - closed['energy']:.2e}")
    assert one["basis"].size == closed["basis"].size
    assert {cls for cls in ("Sir", "Sr", "Si") if one["kept"][cls]} == set()
    assert abs(one["energy"] - closed["energy"]) <= 1e-9


def test_stretched_h2():
    """The converged amplitudes' residual made anew is under 1e-10, and at
    this c, not relaxed, the energy is at or above FCI: 1e-9."""
    state, out = load("h2_str_631gss_cas22"), solved("h2_str_631gss_cas22")
    space = states.space(state)
    c = space.embed(state["ci"])
    raw = hbar.raw_residual(space, out["amps"], c, state["h"], state["g"])
    assert numpy.linalg.norm(out["basis"].to_orthogonal(raw)) < 1e-10
    assert abs(out["basis"].project(out["amps"]) - out["t"]).max() <= 1e-10
    assert out["energy"] >= state["e_fci"] - 1e-9


@pytest.mark.parametrize("spaces", ["c", "a", "v"])
def test_rotation(spaces):
    """`h2o_631g_cas22`'s energy in other core, active or virtual orbitals:
    1e-7, the kept counts unchanged."""
    name = "h2o_631g_cas22"
    here, there = solved(name), run(rotated(load(name), spaces, 0))
    assert there["converged"]
    assert there["kept"] == here["kept"]
    print(f"moves by {there['energy'] - here['energy']:.2e}")
    assert abs(there["energy"] - here["energy"]) <= 1e-7


def test_four_active():
    """`h2o_631g_cas44` converges, above FCI and below the reference."""
    state, out = load("h2o_631g_cas44"), solved("h2o_631g_cas44")
    assert state["e_fci"] < out["energy"] < state["e_ref"]


@pytest.mark.parametrize("order", [(8, 4), 1, 2, (1, 2)], ids=str)
def test_orders(order):
    """The order reaches both the residual and the energy: (8, 4) is the
    exact solve, 1e-9, and each other one solves its own equations, which
    the exact amplitudes do not."""
    name = "lih_str_631g_cas22"
    state, exact, out = load(name), solved(name), run(load(name), order=order)
    assert out["converged"]
    space = states.space(state)
    c = space.embed(state["ci"])
    args = (space, out["amps"], c, state["h"], state["g"], order)
    r = out["basis"].to_orthogonal(hbar.raw_residual(*args))
    assert numpy.linalg.norm(r) < 1e-10
    assert abs(hbar.energy(*args) + state["e_const"] - out["energy"]) <= 1e-12
    raw = hbar.raw_residual(space, exact["amps"], *args[2:])
    left = numpy.linalg.norm(out["basis"].to_orthogonal(raw))
    miss = abs(out["energy"] - exact["energy"])
    print(f"from exact {miss:.2e}, this residual at its amplitudes {left:.1e}")
    if order == (8, 4):
        assert miss <= 1e-9
    else:
        assert left > 1e-10


@pytest.mark.parametrize(
    "name", ["heh2_sto3g_cas22", "lih_str_631g_cas22", "h2o_631g_cas42"]
)
def test_denominators(name):
    """d_k is <0|tau~_k^+ F tau~_k|0> - <0|F|0> in determinants, in orbitals
    that are not canonical: 1e-9. The Fock is caspt2's, 1e-12."""
    state = rotated(load(name), "cav", 1)
    equations = solve.Determinants(state)
    basis = equations.basis(state["ci"], 1e-6)
    space, f = equations.space, solve.fock(state, state["ci"])
    gamma = numpy.zeros_like(f)
    c = space.embed(state["ci"])
    for p in range(space.m):
        for q in range(space.m):
            gamma[p, q] = numpy.vdot(c, space.apply(p, q, c))
    b = numpy.einsum("pqrs,rs->pq", state["g"], gamma)
    x = numpy.einsum("prqs,rs->pq", state["g"], gamma)
    assert abs(state["h"] + b - 0.5 * x - f).max() <= 1e-12

    def on(v):
        return sum(
            f[p, q] * space.apply(p, q, v)
            for p in range(space.m)
            for q in range(space.m)
        )

    d = solve.denominators(state, equations, state["ci"], basis)
    plain = solve.commutator_diagonal(basis, f)
    e0, fc = numpy.vdot(c, on(c)), on(c)
    # A seeded few of the largest case.
    rng = numpy.random.default_rng(SEED)
    some = rng.permutation(basis.size)[:60]
    worst = 0.0
    for k in some:
        amps = basis.to_raw(numpy.eye(1, basis.size, k)[0])
        v = op.apply_t(space, amps, c)
        fv = numpy.vdot(v, on(v))
        worst = max(worst, abs(fv - e0 - d[k]))
        worst = max(
            worst, abs(fv - numpy.vdot(v, op.apply_t(space, amps, fc)) - plain[k])
        )
    print(f"{name}: {len(some)} of {basis.size}, miss {worst:.2e}")
    assert worst <= 1e-9


def test_fields(monkeypatch):
    """A solve that runs out of iterations says so and returns; one started
    from the solution makes no update."""
    name = "lih_str_631g_cas22"
    state, done = load(name), solved(name)
    equations = solve.Determinants(state)
    again = solve.converge(state, equations, state["ci"], start=done["amps"])
    assert again["converged"] and again["iterations"] == 0
    assert abs(again["energy"] - done["energy"]) <= 1e-12
    monkeypatch.setattr(solve, "ITERATIONS", 3)
    out = solve.amplitudes(state)
    assert not out["converged"]
    assert out["iterations"] == 3 and len(out["history"]) == 4


def test_divergence_is_a_field():
    """A residual that is not finite ends the solve."""
    state = load("h2_str_631gss_cas22")

    class Broken(solve.Determinants):
        def residual(self, amps, ci):
            return {k: v * numpy.nan for k, v in super().residual(amps, ci).items()}

    out = solve.converge(state, Broken(state), state["ci"])
    assert not out["converged"] and out["iterations"] == 0
