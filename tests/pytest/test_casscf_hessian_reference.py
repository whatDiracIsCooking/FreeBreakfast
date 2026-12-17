"""mcscf/gpu/tests/data/casscf_hessian.json and
casscf_hessian_directional.json, the CASSCF Hessian's fixed-weight
references (#3095): each file held to its generator's schema, case list
and recorded checks with the standard library alone, and (slow, the
`tools` group) the generator rerun against the committed files at the bars
of docs/casscf_hessian.md, "The bars".
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from rerun import rerun

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
EMIT = ROOT / "tools" / "emit"
GENERATOR = "casscf_stretched_reference.py"
HESSIAN = json.loads((DATA / "casscf_hessian.json").read_text())
DIRECTIONAL = json.loads((DATA / "casscf_hessian_directional.json").read_text())

# name: (weights, whether only `hessian` and `relaxed_fd` are written)
HESSIAN_CASES = {
    "h2o_631g": ([1.0], False),
    "h2o_631g_sa2": ([0.5, 0.5], False),
    "h2o_631g_sa2_unequal": ([0.7, 0.3], False),
    "h2o_631g_sa3": ([1 / 3, 1 / 3, 1 / 3], False),
    "h2o_631g_sa3_unequal": ([0.5, 0.3, 0.2], False),
    "h2o_631g_sa3_mixed": ([0.4, 0.4, 0.2], True),
}
DIRECTIONAL_CASES = {"h2co_ccpvdz_sa2": [0.5, 0.5], "h2co_ccpvdz": [1.0]}
# Every root's E_xy terms, n x n.
TERMS = (
    "one_electron",
    "nuclear_repulsion",
    "df2_three_center",
    "df2_metric",
    "df2_cross_j",
    "df2_cross_k",
    "df2_cross_active",
    "two_electron",
    "connection_second",
    "connection_fock",
    "connection_twice",
    "exy",
    "root_hessian_lambda",
    "lxl_lambda",
    "hessian",
    "relaxed_fd",
)
Z_TERMS = (
    "z_one_electron",
    "z_two_electron",
    "z_connection_second",
    "z_connection_fock",
    "z_connection_twice",
    "exy_z",
    "third",
)
# The fixture's bar on `hessian` against `relaxed_fd`, and the generator's
# own asserted bars.
RELAXED_FD_BAR = 1e-6
ASYMMETRY = 1e-8
SUM_RULE = 1e-7
ERROR_BAR = 1e-7
# The coordinate I^x z's difference is along (the generator's).
LXL_Z_COORDINATE = 4
# The cases with an equal pair, which carry every pair's Theta as a
# parameter (#3461), their seed and columns, and the generator's refusal of
# a difference against half its step (TOL_THIRD).
EVERY_CASES = ("h2o_631g_sa3", "h2o_631g_sa3_mixed")
EVERY_SEED = 3461
EVERY_COLUMNS = 3
THIRD_ESTIMATE = 1e-8
# A regeneration's bars (#3907). Every n x n array but `relaxed_fd`, to
# 1e-8 of its root's `hessian`'s largest element, in which it is a term: its
# rounding is absolute, not a share of its own size (`third`'s largest is
# 5e-3 to 5e-2 of the Hessian's), and the device tests hold each term in
# hartree/bohr^2. The analysis, first order: every term is evaluated at the
# solution polished to |g_SA| < POLISH_GRADIENT = 1e-12 (8.3e-13 the
# largest recorded, the (0.5, 0.5) case's), which leaves the parameters off
# by at most that over the least SA Hessian eigenvalue, 3.6e-3 (the same
# case's): 2.3e-10. A term moves by its derivative in lambda, of order 1
# hartree/bohr^2, times that: 2.3e-10 a run, 4.6e-10 between two, 9e-9 of
# the smallest Hessian's largest element (0.050). Where the parameters
# land below the tolerance is the threads' rounding, so no thread count
# is the reference's: measured at 1, 4 and 8 threads a pool (this box,
# the `hessian` part, 2026-12-13), 6.9e-10, 1.1e-9 and 5.0e-10.
REGENERATION = 1e-8
# Not gated (implied: `relaxed_fd` against the committed one). It is a
# fourth-order difference, h = 1e-3 bohr, of relaxed gradients each solved
# to |g_SA| < RELAX_GRADIENT = 1e-11, so a run's own carries up to
# (3/2) / h |lambda^x|_1 1e-11 (|lambda^x|_1 <= 9.2 here) = 1.4e-7
# hartree/bohr^2, and between thread counts it moved 2.2e-9, 1.4e-9 and
# 2.0e-9 (1, 4, 8), and #3907's run at four put an array 1.3e-8 of its
# own largest off: past 1e-8 of it for no fault. The generator refuses to write a
# `relaxed_fd` farther than GENERATOR_RELAXED_FD from its own `hessian`,
# the committed one was written under the same refusal, and `hessian`
# regenerates to REGENERATION, so the two agree within 2
# GENERATOR_RELAXED_FD plus that, the analysis's bar: checked by those.
GENERATOR_RELAXED_FD = 1e-7


def npy_header(path: Path) -> dict:
    """A .npy file's header dict, without numpy."""
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    width = 2 if raw[6] == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    return ast.literal_eval(raw[8 + width : 8 + width + length].decode("latin1"))


def vector_shapes(prefix, nmo, ndet, nroots, theta, tail=()) -> dict:
    out = {f"{prefix}orb": (nmo, nmo, *tail), f"{prefix}ci": (ndet, nroots, *tail)}
    if theta:
        out[f"{prefix}theta"] = (nroots, nroots, *tail)
    return out


def expected(case: dict) -> tuple[dict, list[dict]]:
    """The case's arrays and each root's, with their shapes."""
    nroots, nmo = len(case["weights"]), case["nmo"]
    ndet, n = case["na"] * case["nb"], 3 * len(case["atoms"])
    theta = bool(case["rotating_pairs"])
    mixed = HESSIAN_CASES[case["name"]][1]
    top = {"c": (case["nao"], nmo), "ci": (ndet, nroots)}
    if case["name"] in EVERY_CASES:
        top["third_every"] = (EVERY_COLUMNS, EVERY_COLUMNS)
        top |= vector_shapes("every_z_", nmo, ndet, nroots, True)
        top |= vector_shapes("every_u_", nmo, ndet, nroots, True, (EVERY_COLUMNS,))
        top |= vector_shapes("lxl_every_", nmo, ndet, nroots, True, (n,))
    if mixed:
        # The totals, and each root's z (the generator's `mixed_z` part, #3894).
        want = {"hessian": (n, n), "relaxed_fd": (n, n)}
        want |= vector_shapes("z_", nmo, ndet, nroots, theta)
        return top, [want] * nroots
    top |= vector_shapes("rhs_", nmo, ndet, nroots, theta, (n,))
    top |= vector_shapes("lambda_", nmo, ndet, nroots, theta, (n,))
    if nroots > 1:
        top["lxf_h"] = (nmo, nmo, 3)
    roots = []
    for r in range(nroots):
        want = dict.fromkeys(TERMS, (n, n))
        want |= {"fock": (nmo, nmo), "fock_x": (n, nmo, nmo)}
        if nroots == 1:
            want["response"] = (n, n)
        else:
            want |= dict.fromkeys(Z_TERMS, (n, n))
            want |= vector_shapes("random_", nmo, ndet, nroots, theta, (2,))
            want |= vector_shapes("z_", nmo, ndet, nroots, theta)
            want |= vector_shapes("root_rhs_", nmo, ndet, nroots, theta, (n,))
            want |= vector_shapes("lxl_z_", nmo, ndet, nroots, theta, (n,))
            want |= vector_shapes("lxl_z_fd_", nmo, ndet, nroots, theta)
            want |= vector_shapes("lxf_z_", nmo, ndet, nroots, theta, (3,))
        if any(r in pair for pair in case["eliminated_pairs"]):
            want |= {"coupling": (nroots, n), "rot": (n, n)}
        roots.append(want)
    return top, roots


def check_arrays(stem: str, arrays: dict, want: dict) -> None:
    assert set(arrays) == set(want)
    for key, file in arrays.items():
        assert file.startswith(stem) and file.endswith(f"_{key}.npy"), file
        header = npy_header(DATA / file)
        assert header["shape"] == want[key], (file, header["shape"])
        # One column is C and Fortran order at once; numpy writes it as C.
        column = sum(d > 1 for d in header["shape"]) <= 1
        assert header["descr"] == "<f8" and (header["fortran_order"] or column)


def test_the_files_record_their_generator():
    for doc in (HESSIAN, DIRECTIONAL):
        assert f"tools/emit/{GENERATOR}" in doc["provenance"]["command"]
    assert (EMIT / GENERATOR).is_file()
    assert [c["name"] for c in HESSIAN["cases"]] == list(HESSIAN_CASES)
    assert [c["name"] for c in DIRECTIONAL["cases"]] == list(DIRECTIONAL_CASES)
    assert (HESSIAN["ao_order"], DIRECTIONAL["ao_order"]) == ("pyscf", "tree")


@pytest.mark.parametrize("case", HESSIAN["cases"], ids=lambda c: c["name"])
def test_each_hessian_case_has_its_arrays_and_checks(case):
    weights, _ = HESSIAN_CASES[case["name"]]
    nroots = len(weights)
    assert case["weights"] == pytest.approx(weights, abs=1e-15)
    assert (case["basis"], case["aux_basis"]) == ("6-31g", "cc-pvdz-jkfit")
    assert (case["ncore"], case["ncas"], case["nelecas"]) == (3, 4, [2, 2])
    pairs = [[r, s] for r in range(nroots) for s in range(r + 1, nroots)]
    rotating = [p for p in pairs if weights[p[0]] != weights[p[1]]]
    assert case["rotating_pairs"] == rotating
    assert case["eliminated_pairs"] == [p for p in pairs if p not in rotating]
    assert case["checks"]["polish_gradient"] < 1e-12
    assert case["descent"]["least_eigenvalue"] > 1e-3
    top, roots = expected(case)
    check_arrays(f"casscf_hessian_{case['name']}_", case["arrays"], top)
    if "third_every" in top:
        # Every pair's Theta a parameter (#3461): E_SA flat along an equal
        # pair, each difference within its refusal against half its step.
        every = case["every"]
        assert every["seed"] == EVERY_SEED
        assert every["pairs"] == pairs
        assert (every["third_step"], every["lambda_step"]) == (1e-2, 1e-3)
        assert every["equal_pair_gradient"] < 1e-10
        assert 0.0 < every["third_estimate"] < THIRD_ESTIMATE
        assert 0.0 < every["lxl_estimate"] < THIRD_ESTIMATE
    else:
        assert "every" not in case
    assert len(case["roots"]) == nroots
    for r, (root, want) in enumerate(zip(case["roots"], roots, strict=True)):
        check_arrays(f"casscf_hessian_{case['name']}_root{r}_", root["arrays"], want)
        assert root["hessian_vs_relaxed_fd"] < RELAXED_FD_BAR
        assert root["hessian_asymmetry"] < ASYMMETRY
        assert root["hessian_sum_rule"] < SUM_RULE
        assert root["gradient_vs_fd"] < 1e-8
        if "lxl_z_fd_orb" in want:
            # I^x z's difference along one coordinate (#3105), within its
            # own estimate of the analytic lxl_z.
            fd = root["lxl_z_fd"]
            assert (fd["coordinate"], fd["step"]) == (LXL_Z_COORDINATE, 1e-3)
            assert 0.0 < fd["error_estimate"] < ERROR_BAR
            assert fd["lxl_z_vs_fd"] < fd["error_estimate"]
        if "lxf_z_orb" in want:
            # I^F z (#3381): its lambda step well under the device test's
            # 1e-10 of the largest element, and the field's difference
            # within its rounding.
            fz = root["lxf_z"]
            assert fz["field_step"] == 1e-4
            assert 0.0 < fz["error_estimate"] < 2e-11 * fz["largest"]
            assert fz["vs_field_difference"] < 1e-7 * fz["largest"]
        if "rot" in want:
            # The eliminated term is load-bearing: without it, or with one
            # copy of it, the Hessian misses the relaxed energies.
            assert root["without_rot_vs_relaxed_energies"] > 1e-3
            assert root["one_copy_of_rot_vs_relaxed_energies"] > 1e-3


@pytest.mark.parametrize("case", DIRECTIONAL["cases"], ids=lambda c: c["name"])
def test_each_directional_case_has_its_estimates(case):
    weights = DIRECTIONAL_CASES[case["name"]]
    assert case["weights"] == weights
    assert case["basis"] == "cc-pvdz"
    assert case["aux_basis"]["file"] == "data/aux_basis/cc-pVDZ-JKFIT.json"
    assert (case["ncas"], case["nelecas"], len(case["atoms"])) == (3, 4, 4)
    assert case["polish_gradient"] < 1e-10
    norm = sum(x * x for row in case["direction"] for x in row)
    assert norm == pytest.approx(1.0, abs=1e-12)
    assert len(case["roots"]) == len(weights)
    for root in case["roots"]:
        assert 0.0 <= root["error_estimate"] < ERROR_BAR
        assert len(root["hessian_direction"]) == 4
        assert root["translation"] < 1e-6
    ndet = 3 * 3
    check_arrays(
        f"casscf_hessian_directional_{case['name']}_",
        case["arrays"],
        {"c": (case["nao"], case["nmo"]), "ci": (ndet, len(weights))},
    )


@pytest.mark.slow
def test_the_generator_reproduces_the_files(tmp_path):
    """The Hessian and directional parts rerun (about five minutes at eight
    threads) against the committed files: each root's n x n array (E_xy's
    terms, the response terms, `third`, `rot`, `hessian`) to REGENERATION
    of the root's Hessian's largest element, its `relaxed_fd` within
    GENERATOR_RELAXED_FD of its `hessian`, each H . d to the error bar. The MO- and
    CI-basis arrays are gauge-dependent and not compared: a root's sign,
    the CI complement's basis (the `random_*` vectors), the state-specific
    case's redundant rotations."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    import numpy

    rerun(
        EMIT / GENERATOR,
        "--out",
        tmp_path,
        "--part",
        "hessian",
        "--part",
        "directional",
        seconds=750,
    )
    worst = 0.0
    fresh = json.loads((tmp_path / "casscf_hessian.json").read_text())
    for old, new in zip(HESSIAN["cases"], fresh["cases"], strict=True):
        n = 3 * len(old["atoms"])
        for a_root, b_root in zip(old["roots"], new["roots"], strict=True):
            assert b_root["hessian_vs_relaxed_fd"] < GENERATOR_RELAXED_FD
            scale = numpy.abs(numpy.load(DATA / a_root["arrays"]["hessian"])).max()
            for key, file in a_root["arrays"].items():
                a = numpy.load(DATA / file)
                if a.shape != (n, n) or key == "relaxed_fd":
                    continue
                b = numpy.load(tmp_path / b_root["arrays"][key])
                worst = max(worst, float(numpy.abs(a - b).max() / scale))
    hd = 0.0
    fresh = json.loads((tmp_path / "casscf_hessian_directional.json").read_text())
    for old, new in zip(DIRECTIONAL["cases"], fresh["cases"], strict=True):
        for a, b in zip(old["roots"], new["roots"], strict=True):
            miss = numpy.subtract(a["hessian_direction"], b["hessian_direction"])
            hd = max(hd, float(numpy.abs(miss).max()))
    print(f"regeneration's largest differences: arrays {worst:.1e}, H . d {hd:.1e}")
    assert worst < REGENERATION
    assert hd < ERROR_BAR
