"""Checks of brute_force.py on `states.py`'s two cases, run by hand from the
repository root:

    OMP_NUM_THREADS=1 uv run --frozen --group tools pytest -rs -s \\
        experimental/invariant_nevpt2/test_brute_force.py

Each test prints the number it bars. About 8 minutes for H6 and 12 s for H8
(pytest's own plugin runs every thread pool at one).
"""

from __future__ import annotations

import dataclasses

import brute_force as bf
import numpy
import pytest
import states

ref = states.ref
EXACT = 1e-10  # the same arithmetic, the same cut (the generator's BRUTE_FORCE)
CUT = 1e-8  # the same theory, the cut in another place
SEED = 4324


@pytest.fixture(scope="module", params=states.CASES)
def case(request):
    case = states.load(request.param)
    sc, _ = ref.sc_qd(case.state, case.rdms)
    pc, info = ref.pc_qd(case.state, case.rdms, sc)
    assert not info["refusals"]
    return case, pc


@pytest.fixture(scope="module")
def union(case):
    case, _ = case
    return bf.brute_force(case.state, case.space)


def one_root(case: states.Case, j: int) -> tuple:
    """The case with root j alone in the model space."""
    state = dataclasses.replace(
        case.state,
        ci=[case.state.ci[j]],
        energies=case.state.energies[[j]],
        weights=[1.0],
    )
    space = dict(case.space)
    for k in ("roots", "hv", "hdv", "e0"):
        space[k] = [case.space[k][j]]
    return state, space


def against_pc_brute_force(state, space, dropped, out) -> float:
    """`pc_brute_force`'s largest miss against `out`'s couplings and their
    sum (it asserts each under its own BRUTE_FORCE, 1e-10)."""
    pc = {"pc_dropped": dropped, "pc_couplings": out["couplings"], "pc_heff2": out["c"]}
    miss, _ = ref.pc_brute_force(state, pc, space)
    return miss


def test_one_root_is_pc_brute_force(case):
    """With one root the union is the ket's span: every class's energy is
    `pc_brute_force`'s."""
    case, pc = case
    worst = 0.0
    for j in range(len(case.state.ci)):
        state, space = one_root(case, j)
        out = bf.brute_force(state, space)
        worst = max(
            worst, against_pc_brute_force(state, space, pc["pc_dropped"][[j]], out)
        )
    print(f"\n{case.state.name}: one root vs pc_brute_force {worst:.1e}")
    assert worst < EXACT


def test_ket_span_is_pc_brute_force(case):
    """Each tuple's span restricted to the ket's own functions gives
    `pc_brute_force`'s couplings, off-diagonal ones included."""
    case, pc = case
    out = bf.brute_force(case.state, case.space, span="ket")
    miss = against_pc_brute_force(case.state, case.space, pc["pc_dropped"], out)
    print(f"\n{case.state.name}: ket span vs pc_brute_force {miss:.1e}")
    assert miss < EXACT


def test_sum_is_the_whole_space_solve(case, union):
    """The sum over classes is the solve in the whole span of E_pq|M> and
    E_pq E_rs|M>: the two differ only in where the cut falls."""
    case, _ = case
    whole = bf.whole_space(case.state, case.space)
    miss = float(numpy.abs(union["c"] - whole["c"]).max())
    shift = float(
        numpy.abs(
            numpy.linalg.eigvalsh(union["heff"]) - numpy.linalg.eigvalsh(whole["heff"])
        ).max()
    )
    print(
        f"\n{case.state.name}: classes vs whole space: C {miss:.1e}, "
        f"eigenvalues {shift:.1e} (dimensions {union['dim']} vs {whole['dim']}, "
        f"{union['tuples']} tuples vs {whole['blocks']} blocks)"
    )
    assert union["tuples"] == whole["blocks"]
    assert max(miss, shift) < CUT


def test_frame_rotation(case, union):
    """In a frame rotated by a seeded random orthogonal W, H_eff's
    eigenvalues stay and H_eff(W) = W^T H_eff W."""
    case, _ = case
    n = len(case.state.ci)
    w, _ = numpy.linalg.qr(numpy.random.default_rng(SEED).standard_normal((n, n)))
    rotated = bf.brute_force(case.state, case.space, frame=w)
    h_off = float(numpy.abs(rotated["h"] - numpy.diag(numpy.diag(rotated["h"]))).max())
    shift = float(
        numpy.abs(
            numpy.linalg.eigvalsh(rotated["heff"])
            - numpy.linalg.eigvalsh(union["heff"])
        ).max()
    )
    covariance = float(numpy.abs(rotated["heff"] - w.T @ union["heff"] @ w).max())
    print(
        f"\n{case.state.name}: frame rotation: eigenvalues {shift:.1e}, "
        f"H_eff(W) - W^T H_eff W {covariance:.1e} (h off-diagonal {h_off:.1e})"
    )
    assert h_off > 1e-3, "the rotated frame's h is diagonal: no Sylvester test"
    assert shift < EXACT
    assert covariance < EXACT
