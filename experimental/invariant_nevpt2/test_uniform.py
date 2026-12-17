"""Checks of uniform.py on `states.py`'s two cases, run by hand from the
repository root:

    OMP_NUM_THREADS=4 uv run --frozen --group tools pytest -rs -s \\
        experimental/invariant_nevpt2/test_uniform.py

Each test prints the number it bars:

- every class's C_MN, and H_eff, equal the union brute force's
  (`brute_force.py`) at the generator's BRUTE_FORCE, 1e-10;
- with one root, each class's energy equals `pc_qd`'s diagonal to 1e-10;
- with the block switch on, every coupling, and H_eff, equal `pc_qd`'s to
  1e-10;
- the frame-covariant form (a full h) over the transition RDMs of a seeded
  rotated frame equals the union brute force in that frame, on H8 (not an
  acceptance bar of #4329: it checks the API #4330 builds on).
"""

from __future__ import annotations

import dataclasses

import brute_force as bf
import numpy
import pytest
import states
import uniform

ref = states.ref
EXACT = ref.tolerances()["pc_brute_force"]  # BRUTE_FORCE, 1e-10
PC_QD = 1e-10
SEED = 4329


@pytest.fixture(scope="module", params=states.CASES)
def case(request):
    case = states.load(request.param)
    sc, _ = ref.sc_qd(case.state, case.rdms)
    pc, info = ref.pc_qd(case.state, case.rdms, sc)
    assert not info["refusals"]
    pairs = uniform.all_pair_blocks(case.state.blocks, case.rdms, len(case.state.ci))
    return case, pc, pairs


def test_union_is_brute_force(case):
    """Every class's C_MN and H_eff against the union brute force."""
    case, _, pairs = case
    out = uniform.effective_hamiltonian(case.state, case.rdms, pairs=pairs)
    brute = bf.brute_force(case.state, case.space)
    miss = numpy.abs(out["couplings"] - brute["couplings"]).max(axis=(0, 1))
    heff = float(numpy.abs(out["heff"] - brute["heff"]).max())
    size = float(numpy.abs(out["couplings"]).max())
    off = float(numpy.abs(out["c"] - numpy.diag(numpy.diag(out["c"]))).max())
    conventional = uniform.effective_hamiltonian(
        case.state, case.rdms, block=True, pairs=pairs
    )
    apart = float(numpy.abs(out["heff"] - conventional["heff"]).max())
    per = ", ".join(f"{k} {m:.1e}" for k, m in zip(ref.CLASSES, miss, strict=True))
    print(
        f"\n{case.state.name}: uniform vs union brute force: {per}; "
        f"H_eff {heff:.1e} (largest |C_k| {size:.1e}, off-diagonal |C| {off:.1e}, "
        f"H_eff off the conventional one by {apart:.1e}; "
        f"refusals {out['refusals'] or 'none'})"
    )
    assert max(float(miss.max()), heff) < EXACT


def test_one_root_is_pc_qd(case):
    """With root j alone in the model space the union is its own span:
    each class's energy is `pc_qd`'s diagonal."""
    case, pc, pairs = case
    worst = 0.0
    for j in range(len(case.state.ci)):
        state = dataclasses.replace(
            case.state,
            ci=[case.state.ci[j]],
            energies=case.state.energies[[j]],
            weights=[1.0],
        )
        out = uniform.effective_hamiltonian(
            state,
            {(0, 0): case.rdms[j, j]},
            pairs={(0, 0): pairs[j, j]},
        )
        miss = numpy.abs(out["couplings"][0, 0] - pc["pc_class_energies"][j]).max()
        worst = max(worst, float(miss))
    print(f"\n{case.state.name}: one root vs pc_qd's diagonal {worst:.1e}")
    assert worst < PC_QD


def test_block_switch_is_pc_qd(case):
    """Restricted to the block M' = N, every coupling is `pc_qd`'s."""
    case, pc, pairs = case
    out = uniform.effective_hamiltonian(case.state, case.rdms, block=True, pairs=pairs)
    miss = float(numpy.abs(out["couplings"] - pc["pc_couplings"]).max())
    heff = float(numpy.abs(out["heff"] - pc["pc_heff_sym"]).max())
    print(
        f"\n{case.state.name}: block switch vs pc_qd: couplings {miss:.1e}, "
        f"H_eff {heff:.1e}"
    )
    assert max(miss, heff) < PC_QD


def test_frame_form_is_brute_force(case):
    """In a seeded rotated frame, the frame-covariant form over the rotated
    transition RDMs and h = W^T diag(E) W equals the union brute force in
    that frame (H8 only: H6's brute force is minutes)."""
    case, _, _ = case
    if case.state.name != "h8_sto3g_sa3_polished":
        pytest.skip("the frame form is checked on H8 alone")
    n = len(case.state.ci)
    w, _ = numpy.linalg.qr(numpy.random.default_rng(SEED).standard_normal((n, n)))
    h = w.T @ numpy.diag(case.state.energies) @ w
    out = uniform.effective_hamiltonian(
        case.state, uniform.rotate_rdms(case.rdms, w), h=h
    )
    brute = bf.brute_force(case.state, case.space, frame=w)
    miss = float(numpy.abs(out["heff"] - brute["heff"]).max())
    print(f"\n{case.state.name}: frame form vs brute force in the frame {miss:.1e}")
    assert miss < EXACT
