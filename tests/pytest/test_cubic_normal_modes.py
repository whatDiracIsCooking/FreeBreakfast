"""The cubic force constants in the normal modes (`docs/cubic.md`, "What a run
writes", "The bars"), checked against the run's own Cartesian tensor.

`data/cubic_water/` holds `cubic.npy` and `cubic.json` as `examples/cubic.toml`
wrote them on water. The step's `phi`, `Σ L_xi L_yj L_zk E^xyz` by three gemms
on gpu0, is held to the same contraction in numpy from the written `cubic.npy`
and `normal_modes.modes`, at 1e-12 of the largest constant: one gemm's rounding,
`n ε` of the largest product at n = 9, about 2e-15, the factor of 1e3 the
three stages' accumulation and the json's shortest round-trip doubles, which
are exact. `phi_cm` is held to `phi` through the reduced coordinates' factor
`W^(5/2) / (r^(3/2) √|ω_i ω_j ω_k|)` at the same bar.

numpy is in the `numeric` dependency group (and `tools`, which includes it),
not `dev`; CI's `test` job syncs it, so the file runs on every PR. By hand:
`uv run --group numeric pytest tests/pytest/test_cubic_normal_modes.py -rs`.

A run's directory other than the committed one is checked by pointing
`FB_CUBIC_RUN` at it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

# before ANY third-party import: numpy is in the `numeric` group, not `dev`
np = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")

COMMITTED = Path(__file__).parent / "data" / "cubic_water"
RUN = Path(os.environ.get("FB_CUBIC_RUN", COMMITTED))
BAR = 1e-12
# fb_core::constants: ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE.
ELECTRON_MASSES_PER_DALTON = 1822.888486209
WAVENUMBERS_PER_HARTREE = 219474.6313632


def load():
    """The run's tensor and its `normal_modes` record."""
    e = np.load(RUN / "cubic.npy")
    record = json.loads((RUN / "cubic.json").read_text())
    return e, record["normal_modes"]


def test_normal_mode_constants_match_the_written_tensor():
    e, modes = load()
    x = e.shape[0]
    assert e.shape == (x, x, x)
    l_modes = np.array(modes["modes"], dtype=float)
    m = l_modes.shape[1]
    assert l_modes.shape == (x, m)
    want = np.einsum("xi,yj,zk,xyz->ijk", l_modes, l_modes, l_modes, e)
    phi = np.array(modes["phi"], dtype=float)
    assert phi.shape == (m, m, m)
    worst = np.max(np.abs(phi - want))
    largest = np.max(np.abs(want))
    print(f"max |phi - numpy| = {worst:.3e} of max |phi| = {largest:.3e}")
    assert worst <= BAR * largest


def test_reduced_constants_follow_from_phi():
    _, modes = load()
    phi = np.array(modes["phi"], dtype=float)
    phi_cm = np.array(modes["phi_cm"], dtype=float)
    w = np.abs(np.array(modes["frequencies"], dtype=float))
    omega = np.sqrt(np.einsum("i,j,k->ijk", w, w, w))
    want = phi * WAVENUMBERS_PER_HARTREE**2.5 / ELECTRON_MASSES_PER_DALTON**1.5 / omega
    worst = np.max(np.abs(phi_cm - want))
    assert worst <= BAR * np.max(np.abs(want)), worst
