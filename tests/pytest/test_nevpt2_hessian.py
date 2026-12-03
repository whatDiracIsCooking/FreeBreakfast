"""tools/nevpt2_hessian: the stencil helpers (stencil.py) and the QD driver's
pure helpers (qd_nevpt2_hessian.py), with the standard library alone.

The stencil's order and its ratio of 16, the ladder's verdicts, the symmetry
and bilinearity checks; the QD driver's symmetry sigma, seam weight and pair
rotation. The fixtures these tools wrote were the C++ tree's, and their checks
went with it: cpp-final:test/gtest/data/nevpt2_hessian/ and
cpp-final:test/gtest/data/qd_nevpt2_hessian/.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "nevpt2_hessian"


def load_stencil():
    spec = importlib.util.spec_from_file_location(
        "nevpt2_hessian_stencil", TOOL / "stencil.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stencil = load_stencil()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


qd_tool = load_module("qd_nevpt2_hessian", TOOL / "qd_nevpt2_hessian.py")


def test_the_stencil_is_exact_through_quartics():
    # Fourth order: exact on every polynomial of degree four or less.
    for s in (0.3, 0.05):
        for coefficients in ((1.0,), (0.0, 2.0), (0.5, -1.0, 3.0, -2.0, 0.7)):
            values = {
                o * s: sum(c * (o * s) ** k for k, c in enumerate(coefficients))
                for o in stencil.OFFSETS
            }
            want = coefficients[1] if len(coefficients) > 1 else 0.0
            assert stencil.derivative(values, s) == pytest.approx(want, abs=1e-12)


def test_the_ladder_ratio_is_sixteen_on_a_smooth_function():
    h = 0.08
    values = {
        d: math.exp(0.7 * d) + math.sin(1.3 * d) for d in stencil.displacements(h)
    }
    coarse, middle, fine = (stencil.derivative(values, s) for s in stencil.steps(h))
    ratio = (coarse - middle) / (middle - fine)
    assert abs(ratio - stencil.TARGET) < 0.1
    assert stencil.TARGET == 16.0


def test_the_ladder_reads_eight_points():
    h = 0.04
    assert stencil.steps(h) == [0.04, 0.02, 0.01]
    points = stencil.displacements(h)
    assert len(points) == 8
    assert points == sorted(points)
    assert points == [-x for x in reversed(points)]
    assert max(points) == 2 * h and min(abs(x) for x in points) == h / 4


def test_noise_gain():
    norm = math.sqrt(1 / 144 + 64 / 144 + 64 / 144 + 1 / 144)
    assert stencil.noise_gain(0.5) == pytest.approx(norm / 0.5)


def test_column_ladder_differentiates_each_component():
    h = 0.1
    points = {d: [d**2, 3.0 * d, math.sin(d)] for d in stencil.displacements(h)}
    for column in stencil.column_ladder(points, h):
        assert column[0] == pytest.approx(0.0, abs=1e-12)
        assert column[1] == pytest.approx(3.0, abs=1e-12)
        assert column[2] == pytest.approx(1.0, abs=1e-5)


def test_judge():
    window = (12.8, 19.2)
    settled = stencil.judge([1.0 + 17e-6, 1.0 + 1e-6, 1.0], 1e-8, window)
    assert settled["settled"] is True and settled["bar"] == pytest.approx(1e-6)
    assert settled["ratio"] == pytest.approx(16.0)
    # Not fourth order: a ratio of 4 fails.
    assert (
        stencil.judge([1.0 + 5e-6, 1.0 + 1e-6, 1.0], 1e-8, window)["settled"] is False
    )
    # Below the floor: not judged, the bar is the floor.
    quiet = stencil.judge([1.0 + 1e-9, 1.0 + 2e-10, 1.0], 1e-8, window)
    assert quiet["ratio"] is None and quiet["settled"] is None
    assert quiet["bar"] == 1e-8
    # Below the floor at the fine rung but far above it at the coarse one:
    # a kink the fine rung steps over.
    kink = stencil.judge([1.0 + 1e-6, 1.0 + 2e-10, 1.0], 1e-8, window)
    assert kink["ratio"] is None and kink["settled"] is False


def test_symmetry_helpers():
    m = [[1.0, 2.0], [2.0 + 3e-8, 5.0]]
    bar = [[1e-8, 1e-8], [5e-8, 1e-8]]
    assert stencil.symmetry_misses(m, bar) == []
    assert stencil.symmetry_misses(m, [[1e-8] * 2] * 2) == [
        (0, 1, pytest.approx(3e-8), 1e-8)
    ]
    assert stencil.symmetrized(m)[0][1] == stencil.symmetrized(m)[1][0]
    assert stencil.symmetric_bar(bar) == [[1e-8, 5e-8], [5e-8, 1e-8]]
    assert stencil.asymmetry(m)[1][0] == pytest.approx(3e-8)


def test_bilinearity_passes_a_quadratic_form_and_fails_a_ratio_of_them():
    # E = x^T A x / 2: its second derivative along the unit
    # (e_0 + e_1) / sqrt 2 is (A00 + A11 + 2 A01) / 2.
    a = [[2.0, 0.5], [0.5, 1.0]]
    bar = [[1e-9] * 2] * 2
    along = 0.5 * (a[0][0] + a[1][1] + 2 * a[0][1])
    assert not stencil.bilinearity(a, bar, 0, 1, along, 1e-9)["fails"]

    # E = t^2 Q(q) with Q a ratio of quadratic forms (an empty perturber's
    # T / (Delta + H / N)): each direction is quadratic, but not bilinear.
    def q(x, y):
        return (x * x + y * y) * (x * x + 2 * y * y) / (x * x + 4 * y * y)

    m = [[2 * q(1, 0), 0.0], [0.0, 2 * q(0, 1)]]
    # Along the unit (1, 1) / sqrt 2: 2 Q(1, 1) / 2, Q being homogeneous.
    check = stencil.bilinearity(m, bar, 0, 1, q(1, 1), 1e-9)
    assert check["fails"] and check["pair"] == [0, 1]


def test_symmetry_sigma_reads_the_forbidden_elements():
    # Two irreps: only the (A, B) elements are read, each rung over its gain.
    h = 1e-3
    ladder = [
        [[5.0, 2.0 * stencil.noise_gain(s)], [2.0 * stencil.noise_gain(s), 7.0]]
        for s in stencil.steps(h)
    ]
    assert math.isclose(qd_tool.symmetry_sigma(ladder, ["A", "B"], h), 2.0)


def test_the_seam_weight_does_not_depend_on_the_eigenspaces_basis():
    # The driver's gauge: any rotation and sign of R_0, R_1 inside their
    # eigenspace gives the same W, and flipping one CASSCF root's phase
    # (H_eff and R carried into it) flips W's operator by nothing: W carried
    # back is the same.
    c, s = math.cos(0.1), math.sin(0.1)
    r = [c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0]
    heff = [-1.0, 2e-6, 3e-4, 2e-6, -1.0, -4e-4, 3e-4, -4e-4, -0.8]
    base = qd_tool.seam_weight(r, heff, 0, 1)
    for t in (0.0, 0.4, -1.2, 2.5):
        ct, st = math.cos(t), math.sin(t)
        u0 = [ct * a + st * b for a, b in zip(r[0:3], r[3:6], strict=True)]
        u1 = [-st * a + ct * b for a, b in zip(r[0:3], r[3:6], strict=True)]
        for flip in (1.0, -1.0):
            turned = qd_tool.seam_weight(
                u0 + [flip * x for x in u1] + r[6:], heff, 0, 1
            )
            assert (
                max(abs(a - b) for a, b in zip(turned["w"], base["w"], strict=True))
                < 1e-14
            )
    d = [1.0, -1.0, 1.0]
    flipped = qd_tool.seam_weight(
        [d[i % 3] * x for i, x in enumerate(r)],
        [d[i // 3] * d[i % 3] * x for i, x in enumerate(heff)],
        0,
        1,
    )
    back = [d[i // 3] * d[i % 3] * x for i, x in enumerate(flipped["w"])]
    assert max(abs(a - b) for a, b in zip(back, base["w"], strict=True)) < 1e-14


def test_pair_rotation_and_third_state_gap():
    # A rotation by t inside the pair's eigenspace reads 1 - cos t (t < 45
    # degrees), and the third state's gap is its distance from the pair.
    c, s = math.cos(0.3), math.sin(0.3)
    reference = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    turned = [c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0]
    assert math.isclose(qd_tool.pair_rotation(reference, turned, [0, 1]), 1 - c)
    assert qd_tool.pair_rotation(reference, reference, [0, 1]) == 0.0
    assert qd_tool.third_state_gap([-1.0, -0.75, -0.5], [0, 1]) == 0.25
