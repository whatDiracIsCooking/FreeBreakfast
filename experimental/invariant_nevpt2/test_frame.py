"""Checks of frame.py, run by hand from the repository root:

    OMP_NUM_THREADS=4 uv run --frozen --group tools pytest -rs -s \\
        experimental/invariant_nevpt2/test_frame.py

Each test prints the number it bars:

- the frame rotation (#4330's acceptance): `h8_sto3g_sa3_polished`'s three
  CI vectors rotated by a seeded random orthogonal W, every transition RDM
  rebuilt from the rotated vectors, the frame form's H_eff eigenvalues
  equal the eigen frame's to 1e-8 Eh (the cut's level), and each class's
  union kept count is the eigen frame's (the metric's spectrum is
  frame-invariant);
- in the eigen frame, `frame.effective_hamiltonian` is `uniform`'s
  (the pole check changes nothing where nothing is refused);
- the pole check skips a mode whose numerator is zero or at round-off
  while its denominator is zero, where `pc_intruder` refuses it, and still
  refuses a live mode on a zero denominator or with an amplitude above 1.
"""

from __future__ import annotations

import frame
import numpy
import pytest
import states
import uniform

ref = states.ref
ROTATION = 1e-8
CASE = "h8_sto3g_sa3_polished"


@pytest.fixture(scope="module")
def eigen():
    case = states.load(CASE)
    return case, frame.effective_hamiltonian(case.state, case.rdms)


def test_frame_rotation(eigen):
    """A seeded rotated frame, its RDMs rebuilt from the rotated vectors."""
    case, out = eigen
    w = frame.random_frame(len(case.state.ci))
    state, rdms, h = frame.rotate(case.state, w)
    framed = frame.effective_hamiltonian(state, rdms, h=h)
    shift = float(numpy.abs(framed["eigenvalues"] - out["eigenvalues"]).max())
    covariant = float(numpy.abs(framed["heff"] - w.T @ out["heff"] @ w).max())
    h_off = float(numpy.abs(h - numpy.diag(numpy.diag(h))).max())
    kept = {
        key: (
            out["classes"][key]["union"]["kept"],
            framed["classes"][key]["union"]["kept"],
        )
        for key in frame.KEYS
    }
    sigma = max(
        float(
            numpy.abs(
                out["classes"][key]["union"]["sigma"]
                - framed["classes"][key]["union"]["sigma"]
            ).max()
            / out["classes"][key]["union"]["largest"]
        )
        for key in frame.KEYS
    )
    print(
        f"\n{CASE}: rotated frame (seed {frame.SEED}, |h off-diagonal| "
        f"{h_off:.2e}): eigenvalues off the eigen frame's by {shift:.1e}, "
        f"|H_eff(W) - W^T H_eff W| {covariant:.1e}; union kept (eigen, "
        f"rotated) {kept}; metric spectra apart by {sigma:.1e} of sigma_1; "
        f"refusals {framed['refusals'] or 'none'}"
    )
    assert h_off > 1e-2
    assert all(a == b for a, b in kept.values())
    assert shift < ROTATION


def test_eigen_frame_is_uniform(eigen):
    """With nothing refused, the pole check changes nothing."""
    case, out = eigen
    plain = uniform.effective_hamiltonian(case.state, case.rdms, pairs=out["pairs"])
    miss = float(numpy.abs(out["heff"] - plain["heff"]).max())
    print(f"\n{CASE}: frame vs uniform in the eigen frame {miss:.1e}")
    assert not out["refusals"] and not plain["refusals"]
    assert miss == 0.0


def test_pole_check():
    """A dead mode on a zero denominator is skipped; a live one is not."""
    dim = 12
    lam = numpy.array([-1.0, 0.5, 2.0])
    gap = numpy.array([1.0, 3.0])  # mode 0 + tuple 0 is exactly zero
    live = numpy.array([[0.0, 0.2, 0.1], [0.3, 0.1, 0.2]])
    noisy = live.copy()
    noisy[0, 0] = 1e-17
    assert ref.pc_intruder(live, lam, gap, dim) is not None
    assert frame.pole_check(live, lam, gap, dim) is None
    assert frame.pole_check(noisy, lam, gap, dim) is None
    pole = live.copy()
    pole[0, 0] = 1e-3
    big = live.copy()
    big[1, 2] = 6.0  # amplitude 6 / 5 above 1
    reasons = [
        frame.pole_check(pole, lam, gap, dim),
        frame.pole_check(big, lam, gap, dim),
        frame.pole_check(numpy.zeros_like(live), lam, gap, dim),
    ]
    print(f"\npole check: live pole {reasons[0]!r}; amplitude {reasons[1]!r}")
    assert reasons[0] is not None and "round-off" in reasons[0]
    assert reasons[1] is not None and "intruder" in reasons[1]
    assert reasons[2] is None
