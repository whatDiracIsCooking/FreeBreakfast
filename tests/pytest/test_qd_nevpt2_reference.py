"""mcscf/gpu/tests/data/qd_nevpt2/, the SC- and PC-QD-NEVPT2 references
(`tools/emit/qd_nevpt2_reference.py`, #3272): each case's arrays held to the
data README's names, shapes and layout, and the manifest to its generator's
bars, its dynamic weights to their function of the roots and its H_eff to
its spectrum, with the standard library alone; and (the `tools` group, so
CI's fast tier skips it) the generator rerun on the smallest case against
the committed arrays, every class energy, H_eff and eigenvalue, SC and PC,
to 1e-8 hartree. The open-shell cases (#3275) the same way, their spin
among them, and the smaller one regenerated.
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
from pathlib import Path

import pytest
from rerun import rerun

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "qd_nevpt2"
EMIT = ROOT / "tools" / "emit" / "qd_nevpt2_reference.py"
MANIFEST = json.loads((DATA / "qd_nevpt2.json").read_text())
CASES = {case["name"]: case for case in MANIFEST["cases"]}
OPEN = json.loads((DATA / "qd_nevpt2_open_shell.json").read_text())
OPEN_CASES = {case["name"]: case for case in OPEN["cases"]}

NAMES = [
    "h2co_ccpvdz_sa2",
    "h2co_ccpvdz_sa2_weighted",
    "h2co_skew_ccpvdz_sa3",
    "h2co_skew_ccpvdz_sa3_dw",
    "h6_631g_sa2",
    "h8_sto3g_sa3_polished",
    "h8_ring_sto3g_sa3_polished",
]
BRUTE_FORCE = {"h6_631g_sa2", "h8_sto3g_sa3_polished", "h8_ring_sto3g_sa3_polished"}
DYNAMIC = "h2co_skew_ccpvdz_sa3_dw"
# The generator's own gates.
TOLERANCES = {
    "diagonal_vs_pyscf": 1e-10,
    "pc_diagonal_vs_block2": 1e-10,
    "brute_force": 1e-10,
    "pc_brute_force": 1e-10,
    "transition_rdms": 1e-12,
    "f3_vs_contract4pdm": 1e-12,
    "b_blocks": 1e-12,
}
# A regeneration's bar: every answer is first order in the orbitals' and
# CI's errors, which the polish (|g| < 1e-10) and the dense CI hold well
# under it.
ENERGY_BAR = 1e-8
SMALLEST = "h8_sto3g_sa3_polished"
# The open shells: name -> 2S, each checked by the brute force; the
# generator's bars, <S^2> and the M_S comparison among them; the smaller,
# which the guard regenerates.
OPEN_NAMES = {"h2o_skew_cation_sto3g_sa3": 1, "ch2_triplet_sto3g_sa3": 2}
OPEN_TOLERANCES = TOLERANCES | {"s2": 1e-8, "ms_rdms": 1e-10}
OPEN_SMALLER = "h2o_skew_cation_sto3g_sa3"
# The generators' minimum gate: its line, and casscf_reference.py's bar.
MINIMUM = "the coupled Hessian's least eigenvalue"
STABLE_CURVATURE = 1e-4
# The arrays a regeneration compares.
ANSWERS = (
    "class_energies",
    "heff",
    "eigenvalues",
    "pc_class_energies",
    "pc_heff",
    "pc_eigenvalues",
)


def shapes(case: dict) -> dict:
    """Each array's shape, as the data README's table gives it."""
    c, a, v, naux = case["ncore"], case["ncas"], case["nvirt"], case["naux"]
    n = case["nroots"]
    # A singlet's n_alpha = n_beta; an open shell records both.
    n_alpha, n_beta = case.get("nelecas_alpha_beta", [case["nelecas"] // 2] * 2)
    na, nb = math.comb(a, n_alpha), math.comb(a, n_beta)
    by_class = (n, n, 8)
    return {
        "B_aa": (naux, a, a),
        "B_ca": (naux, c, a),
        "B_va": (naux, v, a),
        "B_cv": (naux, c, v),
        "h1e": (a, a),
        "h2e": (a,) * 4,
        "e_core": (c,),
        "e_virt": (v,),
        "h1e_v_Sr": (v, a),
        "h1e_v_Si": (a, c),
        "h1e_v_Sir": (v, c),
        "ci": (n, na, nb),
        "casci_energies": (n,),
        "weights": (n,),
        "t_norms": by_class,
        "couplings": by_class,
        "class_norms": (n, 8),
        "class_energies": (n, 8),
        "heff2": (n, n),
        "heff": (n, n),
        "heff_sym": (n, n),
        "eigenvalues": (n,),
        "eigenvectors": (n, n),
        "pc_couplings": by_class,
        "pc_class_energies": (n, 8),
        "pc_dropped": (n, 8),
        "pc_heff2": (n, n),
        "pc_heff": (n, n),
        "pc_heff_sym": (n, n),
        "pc_eigenvalues": (n,),
        "pc_eigenvectors": (n, n),
    }


def npy_header(path: Path) -> dict:
    """A .npy file's header dict, without numpy."""
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    width = 2 if raw[6] == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    return ast.literal_eval(raw[8 + width : 8 + width + length].decode("latin1"))


def check_header(path: Path, shape: tuple) -> None:
    header = npy_header(path)
    assert header["descr"] == "<f8", path
    assert header["shape"] == shape, path
    # Fortran order past one index; numpy writes an array that is also C
    # contiguous (one index past 1, as (c, 1) at one core) as C order.
    if sum(n > 1 for n in shape) > 1:
        assert header["fortran_order"], path
    elif len(shape) == 1:
        assert not header["fortran_order"], path


def test_the_manifest_records_its_generator_and_bars():
    assert "qd_nevpt2_reference.py" in MANIFEST["provenance"]["command"]
    assert MANIFEST["tolerances"] == TOLERANCES
    assert list(CASES) == NAMES


def check_case_arrays(name: str, case: dict) -> None:
    """The case's directory holds exactly the README's arrays and pairs."""
    want = shapes(case)
    found = {p.stem for p in (DATA / name).glob("*.npy")}
    assert found == set(want)
    for key, shape in want.items():
        check_header(DATA / name / f"{key}.npy", shape)
    a, n = case["ncas"], case["nroots"]
    pairs = {p.name for p in (DATA / name).iterdir() if p.is_dir()}
    assert pairs == {f"pair_{i}_{j}" for i in range(n) for j in range(n)}
    for pair in pairs:
        found = {p.stem for p in (DATA / name / pair).glob("*.npy")}
        assert found == {"dm1", "dm2", "dm3", "f3ca", "f3ac"}
        for key, rank in (("dm1", 2), ("dm2", 4), ("dm3", 6), ("f3ca", 6), ("f3ac", 6)):
            check_header(DATA / name / pair / f"{key}.npy", (a,) * rank)


@pytest.mark.parametrize("name", NAMES)
def test_each_case_has_the_readme_arrays(name):
    check_case_arrays(name, CASES[name])


@pytest.mark.parametrize("name", NAMES)
def test_each_case_met_its_gates(name):
    checks = CASES[name]["checks"]
    brute = name in BRUTE_FORCE
    for key, bar in TOLERANCES.items():
        miss = checks[key]
        if key in ("brute_force", "pc_brute_force"):
            assert (miss is not None) == brute, (name, key)
            if miss is None:
                continue
        assert miss < bar, (name, key, miss)
    assert (CASES[name]["full_space"] is not None) == brute


@pytest.mark.parametrize("name", [*NAMES, *OPEN_NAMES])
def test_each_heff_carries_its_roots_and_spectrum(name):
    """diag(H_eff) is each root's CASCI energy plus its correlation energy,
    and the eigenvalues sum to the symmetrized H_eff's trace."""
    case = (CASES | OPEN_CASES)[name]
    for method in ("sc", "pc"):
        answer = case[method]
        heff = answer["heff"]
        for i, (e, corr) in enumerate(
            zip(case["casci_energies"], answer["e_corr"], strict=True)
        ):
            assert abs(heff[i][i] - (e + corr)) < 1e-10, (name, method, i)
        trace = sum(heff[i][i] for i in range(len(heff)))
        assert abs(sum(answer["eigenvalues"]) - trace) < 1e-10, (name, method)


def test_the_dynamic_case_records_its_beta_and_weights():
    """The held weights are the sech^2 weights of the CASSCF's roots."""
    case = CASES[DYNAMIC]
    beta = case["dynamic_weights_beta"]
    energies = case["casscf_energies"]
    low = min(energies)
    sech2 = [1.0 / math.cosh(beta * (e - low)) ** 2 for e in energies]
    want = [s / sum(sech2) for s in sech2]
    assert max(abs(w - x) for w, x in zip(case["weights"], want, strict=True)) < 1e-9
    assert case["weights"] != [1 / 3] * 3
    others = [c for c in CASES.values() if c["name"] != DYNAMIC]
    assert all("dynamic_weights_beta" not in c for c in others)


def test_the_generator_reproduces_the_smallest_case(tmp_path):
    """The generator rerun on h8_sto3g_sa3_polished (about half a minute)
    against the committed arrays: every class energy, H_eff and
    eigenvalue, SC and PC."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    pytest.importorskip("block2", reason="needs the `tools` dependency group")
    numpy = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    rerun(EMIT, "--only", SMALLEST, "--out", tmp_path, seconds=60)
    worst = 0.0
    for key in ANSWERS:
        old = numpy.load(DATA / SMALLEST / f"{key}.npy")
        new = numpy.load(tmp_path / SMALLEST / f"{key}.npy")
        worst = max(worst, float(numpy.abs(old - new).max()))
    print(f"regeneration's largest energy difference: {worst:.1e}")
    assert worst < ENERGY_BAR


def test_the_open_shell_manifest_records_its_generator_and_bars():
    assert "qd_nevpt2_reference.py" in OPEN["provenance"]["command"]
    assert OPEN["tolerances"] == OPEN_TOLERANCES
    assert list(OPEN_CASES) == list(OPEN_NAMES)


@pytest.mark.parametrize("name", OPEN_NAMES)
def test_each_open_shell_case_has_the_readme_arrays_and_its_spin(name):
    case = OPEN_CASES[name]
    check_case_arrays(name, case)
    n_alpha, n_beta = case["nelecas_alpha_beta"]
    assert n_alpha + n_beta == case["nelecas"]
    assert case["spin"] == OPEN_NAMES[name] == n_alpha - n_beta


@pytest.mark.parametrize("name", OPEN_NAMES)
def test_each_open_shell_case_met_its_gates(name):
    """Every bar, the brute force's among them: every open-shell case is
    small enough for it."""
    checks = OPEN_CASES[name]["checks"]
    for key, bar in OPEN_TOLERANCES.items():
        assert checks[key] is not None and checks[key] < bar, (name, key, checks[key])
    assert OPEN_CASES[name]["full_space"] is not None


def test_the_generator_reproduces_the_smaller_open_shell_case(tmp_path):
    """The generator rerun on h2o_skew_cation_sto3g_sa3 (about half a minute)
    against the committed arrays: every class energy, H_eff and
    eigenvalue, SC and PC; and that it gated the SA-CASSCF at a minimum
    (#3712), the coupled orbital-CI Hessian's least eigenvalue over
    STABLE_CURVATURE."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    pytest.importorskip("block2", reason="needs the `tools` dependency group")
    numpy = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    run = rerun(
        EMIT,
        "--only",
        OPEN_SMALLER,
        "--out",
        tmp_path,
        seconds=60,
        stdout=subprocess.PIPE,
        text=True,
    )
    (line,) = [x for x in run.stdout.splitlines() if MINIMUM in x]
    assert float(line.split()[-1]) > STABLE_CURVATURE, line
    worst = 0.0
    for key in ANSWERS:
        old = numpy.load(DATA / OPEN_SMALLER / f"{key}.npy")
        new = numpy.load(tmp_path / OPEN_SMALLER / f"{key}.npy")
        worst = max(worst, float(numpy.abs(old - new).max()))
    print(f"regeneration's largest energy difference: {worst:.1e}")
    assert worst < ENERGY_BAR
