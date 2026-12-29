"""mcscf/gpu/tests/data/caspt2/, the CASPT2 references of the
determinant-space oracle (`tools/emit/caspt2_reference.py`, #4699, and the
multistate forms, #4703, and the open shells, #4704): the four manifests
strict JSON (no `Infinity`) and held to their generator's cases, bars and
recorded gate misses, each case's arrays to the README's names and shapes,
with the standard library alone; and (the `tools` group, so CI's fast tier
skips it) the generator rerun on the smallest state-specific case, the
smallest two-root case and the doublet against the committed energies,
every one to 1e-9 hartree (the doublet's split in two, its test says why),
and `random_singlet` the seed's alone, whichever basis of the singlets
`eigh` returns (#6695).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path

import pytest
from rerun import rerun

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "caspt2"
EMIT = ROOT / "tools" / "emit" / "caspt2_reference.py"


def strict(text: str) -> dict:
    """JSON as serde reads it: NaN and the infinities refused."""

    def refuse(token):
        raise ValueError(f"not JSON: {token}")

    return json.loads(text, parse_constant=refuse)


MANIFEST = strict((DATA / "caspt2_cases.json").read_text())
MULTI = strict((DATA / "caspt2_multistate.json").read_text())
OPEN = strict((DATA / "caspt2_open_shell.json").read_text())
OPEN_MULTI = strict((DATA / "caspt2_open_shell_multistate.json").read_text())
RANDOM_ROOTS = strict((DATA / "caspt2_random_roots.json").read_text())

# name: (ncore, nfrozen, nact, nvirt, naux)
CASES = {
    "h2o_631g_cas00_rhf": (5, 0, 0, 8, 116),
    "h2o_631g_cas22_casscf": (4, 0, 2, 7, 116),
    "h2o_631g_cas22_random": (4, 0, 2, 7, 116),
    "h2o_631g_cas44_casscf": (3, 0, 4, 6, 116),
    "h2o_631g_cas44_random": (3, 0, 4, 6, 116),
    "h2o_631g_cas44_casci": (3, 0, 4, 6, 116),
    "h2o_631g_cas44_casscf_fc": (3, 1, 4, 6, 116),
}
CLASSES = ("Sijrs", "Sijr", "Srsi", "Srs", "Sij", "Sir", "Sr", "Si")
# The generator's own gates (hartree; zero_shift_bitwise is exact).
TOLERANCES = {
    "invariance": 1e-10,
    "mp2": 1e-10,
    "h0_symmetry": 1e-12,
    "reference_energy": 1e-10,
    "e0_determinants": 1e-12,
    "cross_class_metric": 1e-14,
    "uncoupled_h0": 1e-14,
    "cas_projection": 1e-14,
    "coupled_residual": 1e-11,
}
SHIFTS = ("none", "real", "imaginary", "ipea")
# The open shells (name: ncore, nfrozen, nact, nvirt, naux, (N_alpha,
# N_beta) active), at M_S = S; their bars the closed shells' and the spin's.
OPEN_CASES = {
    "nh2_631g_cas33_casscf": (3, 0, 3, 7, 116, (2, 1)),
    "ch2_631g_cas44_casscf": (2, 0, 4, 7, 116, (3, 1)),
}
OPEN_SMALLEST = "nh2_631g_cas33_casscf"
OPEN_TOLERANCES = TOLERANCES | {
    "s2": 1e-8,
    "ms_rdms": 1e-10,
    "closed_shell_path": 1e-12,
}
# The closed shells' path is rerun on every case that writes h1, b and ci.
CLOSED_PATH_CASES = [
    "h2o_631g_cas00_rhf",
    "h2o_631g_cas22_casscf",
    "h2o_631g_cas22_random",
    "h2o_631g_cas44_casscf",
    "h2o_631g_cas44_random",
    "h2o_631g_cas44_casci",
]
# name: (ncore, nfrozen, nact, nvirt, naux, nroots, dynamic)
MULTI_CASES = {
    "h2o_skew_631g_cas44_sa2": (3, 0, 4, 6, 116, 2, False),
    "h2o_skew_631g_cas44_sa2_dw": (3, 0, 4, 6, 116, 2, True),
    "h2o_skew_631g_cas44_sa2_fc": (3, 1, 4, 6, 116, 2, False),
    "lih_631g_cas22_sa3": (1, 0, 2, 8, 69, 3, False),
    "lih_631g_cas22_sa3_dw": (1, 0, 2, 8, 69, 3, True),
}
FORMS = {
    "xms": {"form": "xms", "zeta": None},
    "xdw50": {"form": "xdw", "zeta": 50.0},
    "xdw5": {"form": "xdw", "zeta": 5.0},
    "rms": {"form": "rms", "zeta": None},
}
# The multistate gates (hartree; rms_limit is exact).
MULTI_TOLERANCES = {
    "h0_symmetry": 1e-12,
    "reference_energy": 1e-10,
    "e0_determinants": 1e-12,
    "cross_class_metric": 1e-14,
    "uncoupled_h0": 1e-14,
    "cas_projection": 1e-14,
    "coupled_residual": 1e-11,
    "xdw_zeta0": 1e-10,
    "xms_rotation": 1e-9,
    "one_state": 1e-12,
    "casscf_roots": 1e-8,
    "weights_vs_energies": 1e-9,
    "reference_block": 1e-10,
    "xms_e0": 1e-12,
    "rms_limit": 0.0,
}
MULTI_SMALLEST = "h2o_skew_631g_cas44_sa2"
# name: (ncore, nfrozen, nact, nvirt, naux, nroots, dynamic, (N_alpha, N_beta))
OPEN_MULTI_CASES = {
    "lih_cation_631g_cas12_sa2": (1, 0, 2, 8, 69, 2, False, (1, 0)),
}
OPEN_MULTI_TOLERANCES = MULTI_TOLERANCES | {"s2": 1e-8}
# A regeneration's bar: the dense solve's conditioning over the kept range.
ENERGY_BAR = 1e-9
# The generator's bar for its oracle rerun on a case's committed h1, b and
# ci against the committed energies (its CLOSED_PATH): the same arithmetic
# over the same arrays, so rounding alone.
COMMITTED_BAR = 1e-12
SMALLEST = "h2o_631g_cas22_casscf"


def npy_header(path: Path) -> dict:
    """A .npy file's header dict, without numpy."""
    raw = path.read_bytes()
    assert raw[:6] == b"\x93NUMPY", path
    width = 2 if raw[6] == 1 else 4
    length = int.from_bytes(raw[8 : 8 + width], "little")
    return ast.literal_eval(raw[8 + width : 8 + width + length].decode("latin1"))


def strings(n: int, k: int) -> int:
    return math.comb(n, k)


def energies(record: dict) -> dict:
    """Every energy a case records, by a flat key."""
    out = {"e_ref": record["e_ref"], "e0": record["e0"]}
    for kind, solution in record["energies"].items():
        out[f"{kind}/total"] = solution["total"]
        out[f"{kind}/corrected"] = solution["corrected"]
        for part in ("uncoupled", "uncoupled_corrected"):
            for name, value in solution[part].items():
                out[f"{kind}/{part}/{name}"] = value
    return out


def multi_energies(record: dict) -> dict:
    """Every energy a multistate case records, by a flat key: the roots,
    F_IJ's eigenvalues and per form and shift each state's energies, the
    couplings, H_eff and its eigenvalues."""
    out = {f"root/{k}": e for k, e in enumerate(record["casscf_energies"])}
    out |= {f"phi/{k}": e for k, e in enumerate(record["model_fock_eigenvalues"])}
    for form, result in record["forms"].items():
        for kind, shift in result["shifts"].items():
            key = f"{form}/{kind}"
            for k, state in enumerate(shift["states"]):
                out[f"{key}/{k}/total"] = state["total"]
                out[f"{key}/{k}/corrected"] = state["corrected"]
                for name, value in state["uncoupled"].items():
                    out[f"{key}/{k}/uncoupled/{name}"] = value
            for matrix in ("coupling", "heff"):
                for i, row in enumerate(shift[matrix]):
                    for j, value in enumerate(row):
                        out[f"{key}/{matrix}/{i}{j}"] = value
            for k, value in enumerate(shift["energies"]):
                out[f"{key}/energy/{k}"] = value
    return out


def test_the_manifest_records_its_generator_and_bars():
    assert "caspt2_reference.py" in MANIFEST["provenance"]["command"]
    assert MANIFEST["tolerances"] == TOLERANCES
    assert list(MANIFEST["cases"]) == list(CASES)
    assert list(MANIFEST["classes"]) == list(CLASSES)


def check_gates(name: str, record: dict, tolerances: dict) -> None:
    """A state-specific case's recorded misses under its bars."""
    checks = dict(record["checks"])
    assert checks.pop("zero_shift_bitwise") is True
    moved = checks.pop("ipea_rotation_moves", None)
    if record["nact"]:
        assert moved > 0, "IPEA should break the active-rotation invariance"
        assert "mp2" not in checks
    else:
        assert "invariance" not in checks
    for key, miss in checks.items():
        assert miss < tolerances[key], (name, key, miss)
    assert set(record["energies"]) == set(SHIFTS)
    for solution in record["energies"].values():
        total = sum(solution["uncoupled"].values())
        assert math.isfinite(total) and math.isfinite(solution["total"])


@pytest.mark.parametrize("name", CASES)
def test_each_case_met_its_gates(name):
    record = MANIFEST["cases"][name]
    assert record["nelecas"][0] == record["nelecas"][1]
    check_gates(name, record, TOLERANCES)


@pytest.mark.parametrize("name", CASES)
def test_each_case_has_the_readme_arrays(name):
    c, nf, a, v, naux = CASES[name]
    check_arrays(MANIFEST, name, (c, nf, a, v, naux))


def check_arrays(manifest: dict, name: str, space: tuple) -> None:
    """A state-specific case's directory against the README's arrays."""
    c, nf, a, v, naux = space
    record = manifest["cases"][name]
    assert (record["ncore"], record["nfrozen"], record["nact"]) == (c, nf, a)
    assert (record["nvirt"], record["naux"]) == (v, naux)
    nmo = c + a + v
    labels = {k: tuple(record["labels"][k]) for k in CLASSES}
    want = {"fock": (nmo, nmo)}
    if "inputs_of" not in record:
        nci = tuple(strings(a, k) for k in record["nelecas"])
        want |= {"h1": (nmo, nmo), "b": (naux, nmo, nmo), "ci": nci}
    for k in CLASSES:
        want[f"rhs_{k}"] = labels[k]
        if 0 in labels[k]:
            continue
        want[f"probe_{k}"] = labels[k]
        d = a ** manifest["classes"][k]["labels"].count("a")
        d *= 2 if k == "Sir" else 1
        want[f"metric_{k}"] = (d, d)
        want[f"h0_{k}"] = (d, d)
    for pairs in manifest["couplings"].values():
        for x, y in pairs:
            for bra, ket in ((x, y), (y, x)):
                if 0 not in labels[bra] and 0 not in labels[ket]:
                    want[f"sigma_{bra}_{ket}"] = labels[bra]
    found = {p.stem for p in (DATA / name).glob("*.npy")}
    assert found == set(want)
    for key, shape in want.items():
        header = npy_header(DATA / name / f"{key}.npy")
        assert header["descr"] == "<f8", key
        assert header["shape"] == shape, key
        if sum(n > 1 for n in shape) > 1 and 0 not in shape:
            assert header["fortran_order"], key


def test_the_generator_reproduces_the_smallest_case(tmp_path):
    """The generator rerun on h2o_631g_cas22_casscf (about half a minute)
    against the committed manifest: every energy it records, the shifted,
    corrected and IPEA ones and every class's uncoupled one among them."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    pytest.importorskip("block2", reason="needs the `tools` dependency group")
    pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    rerun(EMIT, "--only", SMALLEST, "--out", tmp_path, seconds=180)
    new = strict((tmp_path / "caspt2_cases.json").read_text())["cases"][SMALLEST]
    old = energies(MANIFEST["cases"][SMALLEST])
    fresh = energies(new)
    assert set(fresh) == set(old)
    worst = max(abs(fresh[k] - old[k]) for k in old)
    print(f"regeneration's largest energy difference: {worst:.1e}")
    assert worst < ENERGY_BAR


def test_the_multistate_manifest_records_its_generator_and_bars():
    assert "caspt2_reference.py" in MULTI["provenance"]["command"]
    assert MULTI["tolerances"] == MULTI_TOLERANCES
    assert list(MULTI["cases"]) == list(MULTI_CASES)
    assert MULTI["forms"] == FORMS


@pytest.mark.parametrize("name", MULTI_CASES)
def test_each_multistate_case_met_its_gates(name):
    *_, n, dynamic = MULTI_CASES[name]
    check_multi_gates(name, MULTI["cases"][name], n, dynamic, MULTI_TOLERANCES)


def check_multi_gates(name, record, n, dynamic, tolerances) -> None:
    """A multistate case's recorded misses under its bars, its forms'
    weights and H_eff's shape."""
    checks = dict(record["checks"])
    assert checks.pop("zero_shift_bitwise") is True
    assert ("weights_vs_energies" in checks) == dynamic
    assert ("beta" in record) == dynamic
    # XDW at zeta = 0 is XMS only at equal weights.
    assert ("xdw_zeta0" in checks) != dynamic
    for key, miss in checks.items():
        bar = tolerances[key]
        assert miss < bar or miss == bar == 0.0, (name, key, miss)
    assert math.isclose(sum(record["weights"]), 1.0, abs_tol=1e-12)
    assert set(record["forms"]) == set(FORMS)
    for form, result in record["forms"].items():
        omega = result["omega"]
        if form == "xms":
            assert omega is None
        else:
            assert len(omega) == n
            for row in omega:
                assert math.isclose(sum(row), 1.0, abs_tol=1e-12)
        if form == "rms":
            assert omega == [[float(i == j) for j in range(n)] for i in range(n)]
        assert set(result["shifts"]) == set(SHIFTS)
        for shift in result["shifts"].values():
            heff = shift["heff"]
            for i in range(n):
                for j in range(n):
                    assert heff[i][j] == heff[j][i], (name, form, i, j)
            assert shift["energies"] == sorted(shift["energies"])


@pytest.mark.parametrize("name", MULTI_CASES)
def test_each_multistate_case_has_the_readme_arrays(name):
    c, nf, a, v, naux, n, _ = MULTI_CASES[name]
    check_multi_arrays(MULTI["cases"][name], name, (c, nf, a, v, naux, n))


def check_multi_arrays(record: dict, name: str, space: tuple) -> None:
    """A multistate case's directory against the README's arrays."""
    c, nf, a, v, naux, n = space
    assert (record["ncore"], record["nfrozen"], record["nact"]) == (c, nf, a)
    assert (record["nvirt"], record["naux"], record["nroots"]) == (v, naux, n)
    nmo = c + a + v
    want = {f"fock_{form}": (n, nmo, nmo) for form in FORMS}
    if "inputs_of" not in record:
        nci = tuple(strings(a, k) for k in record["nelecas"])
        want |= {"h1": (nmo, nmo), "b": (naux, nmo, nmo), "ci": (n, *nci)}
    found = {p.stem for p in (DATA / name).glob("*.npy")}
    assert found == set(want)
    for key, shape in want.items():
        header = npy_header(DATA / name / f"{key}.npy")
        assert header["descr"] == "<f8", key
        assert header["shape"] == shape, key
        assert header["fortran_order"], key


def test_the_generator_reproduces_the_smallest_two_root_case(tmp_path):
    """The generator rerun on h2o_skew_631g_cas44_sa2 (about three minutes)
    against the committed multistate manifest: every energy it records,
    each form's, shift's and rotated state's, H_eff and its eigenvalues."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    pytest.importorskip("block2", reason="needs the `tools` dependency group")
    pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    rerun(EMIT, "--only", MULTI_SMALLEST, "--out", tmp_path, seconds=900)
    text = (tmp_path / "caspt2_multistate.json").read_text()
    new = strict(text)["cases"][MULTI_SMALLEST]
    old = multi_energies(MULTI["cases"][MULTI_SMALLEST])
    fresh = multi_energies(new)
    assert set(fresh) == set(old)
    worst = max(abs(fresh[k] - old[k]) for k in old)
    print(f"regeneration's largest energy difference: {worst:.1e}")
    assert worst < ENERGY_BAR


def test_the_open_shell_manifest_records_its_generator_and_bars():
    command = OPEN["provenance"]["command"]
    assert "caspt2_reference.py" in command
    assert "--document caspt2_open_shell.json" in command
    assert OPEN["tolerances"] == OPEN_TOLERANCES
    assert list(OPEN["cases"]) == list(OPEN_CASES)
    assert list(OPEN["classes"]) == list(CLASSES)
    assert OPEN["couplings"] == MANIFEST["couplings"]
    # The open-shell path on the closed shells' committed inputs.
    checks = OPEN["checks"]
    assert checks["closed_shell_path_cases"] == CLOSED_PATH_CASES
    assert checks["closed_shell_path"] < OPEN_TOLERANCES["closed_shell_path"]


@pytest.mark.parametrize("name", OPEN_CASES)
def test_each_open_shell_case_met_its_gates(name):
    *_space, nelec = OPEN_CASES[name]
    record = OPEN["cases"][name]
    assert tuple(record["nelecas"]) == nelec and nelec[0] > nelec[1]
    assert record["two_s"] == nelec[0] - nelec[1]
    checks = dict(record["checks"])
    # Recorded, no bar: IPEA's term amplifies S's rounding (the generator's
    # `ms_miss`).
    assert math.isfinite(checks.pop("ms_component_ipea"))
    assert checks["ms_component"] < TOLERANCES["invariance"]
    for key in ("s2", "ms_rdms", "invariance"):
        assert key in checks, key
    check_gates(
        name,
        record | {"checks": checks},
        OPEN_TOLERANCES | {"ms_component": TOLERANCES["invariance"]},
    )


@pytest.mark.parametrize("name", OPEN_CASES)
def test_each_open_shell_case_has_the_readme_arrays(name):
    *space, _ = OPEN_CASES[name]
    check_arrays(OPEN, name, tuple(space))


def test_the_generator_reproduces_the_doublet(tmp_path):
    """The generator rerun on nh2_631g_cas33_casscf (about a minute and a
    half), in its two stages (#6433).

    The CASSCF stops wherever |g| < CONV_TOL_GRAD (1e-7,
    casscf_gradient_reference's), and where within that it stops is the
    machine's rounding: aarch64's orbitals sit about 1e-6 from x86's
    committed ones. The energies first order in the orbitals (E0 and every
    CASPT2 energy) move with them, E0 by 3.3e-7. So the rerun's CASSCF is
    held by the energies second order in the orbital error, E_CASSCF and
    E_ref, each stop within |g|^2 / (2 lambda) of the minimum, so 1e-9
    holds for every Hessian eigenvalue lambda down to 1e-5. The CASPT2
    from those orbitals on is the oracle on the committed h1, b and ci
    (`--committed`), against every committed energy to the generator's
    CLOSED_PATH: the same arithmetic over the same arrays.

    Not gated (unbounded by analysis): the rerun's first-order energies
    against the committed ones; the second-order pair finds the same
    minimum, and the committed rerun the same CASPT2 over it."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    pytest.importorskip("block2", reason="needs the `tools` dependency group")
    pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    rerun(EMIT, "--only", OPEN_SMALLEST, "--out", tmp_path, seconds=180)
    text = (tmp_path / "caspt2_open_shell.json").read_text()
    new = strict(text)["cases"][OPEN_SMALLEST]
    old = OPEN["cases"][OPEN_SMALLEST]
    worst = max(abs(new[k] - old[k]) for k in ("e_casscf", "e_ref"))
    print(f"regeneration's E_CASSCF and E_ref difference: {worst:.1e}")
    assert worst < ENERGY_BAR
    committed = tmp_path / "committed"
    rerun(EMIT, "--only", OPEN_SMALLEST, "--committed", "--out", committed, seconds=60)
    miss = strict((committed / "committed.json").read_text())[OPEN_SMALLEST]
    print(f"the oracle on the committed inputs: {miss:.1e}")
    assert miss < COMMITTED_BAR


def test_the_open_shell_multistate_manifest_records_its_generator_and_bars():
    command = OPEN_MULTI["provenance"]["command"]
    assert "--document caspt2_open_shell_multistate.json" in command
    assert OPEN_MULTI["tolerances"] == OPEN_MULTI_TOLERANCES
    assert list(OPEN_MULTI["cases"]) == list(OPEN_MULTI_CASES)
    assert OPEN_MULTI["forms"] == FORMS


@pytest.mark.parametrize("name", OPEN_MULTI_CASES)
def test_each_open_shell_multistate_case_met_its_gates(name):
    *_, n, dynamic, nelec = OPEN_MULTI_CASES[name]
    record = OPEN_MULTI["cases"][name]
    assert tuple(record["nelecas"]) == nelec and nelec[0] > nelec[1]
    assert "s2" in record["checks"]
    check_multi_gates(name, record, n, dynamic, OPEN_MULTI_TOLERANCES)


@pytest.mark.parametrize("name", OPEN_MULTI_CASES)
def test_each_open_shell_multistate_case_has_the_readme_arrays(name):
    c, nf, a, v, naux, n, *_ = OPEN_MULTI_CASES[name]
    check_multi_arrays(OPEN_MULTI["cases"][name], name, (c, nf, a, v, naux, n))


def test_the_random_roots_manifest_records_its_generator_and_gate():
    command = RANDOM_ROOTS["provenance"]["command"]
    assert "caspt2_reference.py" in command
    assert "--document caspt2_random_roots.json" in command
    assert list(RANDOM_ROOTS["cases"]) == ["h2o_skew_631g_cas44_random2"]
    c = RANDOM_ROOTS["cases"]["h2o_skew_631g_cas44_random2"]
    assert c["checks"]["classes_sum"] < 1e-14
    assert list(c["coupling_classes"]) == list(CLASSES)
    for name in ("h1", "b", "ci", "fock_xms"):
        assert (DATA / "h2o_skew_631g_cas44_random2" / f"{name}.npy").is_file()


# random_singlet's bar for two bases of one null space: Q Q^T v in fp64
# over 36 determinants rounds at about 36 * 2.2e-16 * |v| (|v| ~ 6), 5e-14
# before the norm, so 1e-12 leaves room and a basis-dependent draw, an
# O(1) difference, cannot pass.
SINGLET_BAR = 1e-12


def test_random_singlet_is_the_seeds_alone_whichever_null_space_basis(monkeypatch):
    """`random_singlet` at one seed in CAS(4,4) (2, 2), its 20 singlets'
    basis as `eigh` returns it and rotated by a seeded orthogonal matrix,
    the same vector to SINGLET_BAR: so a LAPACK build or thread count that
    picks another basis of the degenerate eigenspace draws the same
    singlet (#6695). And the vector is a unit singlet."""
    pytest.importorskip("pyscf", reason="needs the `tools` dependency group")
    numpy = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")
    from pyscf.fci import spin_op

    spec = importlib.util.spec_from_file_location("caspt2_reference", EMIT)
    caspt2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(caspt2)
    nact, nelec = 4, (2, 2)
    shape = (math.comb(nact, nelec[0]), math.comb(nact, nelec[1]))

    def draw():
        rng = numpy.random.default_rng(caspt2.RANDOM_SEED)
        return caspt2.random_singlet(shape, nact, nelec, rng)

    plain = draw()
    eigh = numpy.linalg.eigh
    rotations = []

    def rotated(matrix):
        values, vectors = eigh(matrix)
        null = numpy.abs(values) < 1e-10
        k = int(null.sum())
        q, _ = numpy.linalg.qr(numpy.random.default_rng(6695).standard_normal((k, k)))
        vectors = vectors.copy()
        vectors[:, null] = vectors[:, null] @ q
        rotations.append(k)
        return values, vectors

    monkeypatch.setattr(numpy.linalg, "eigh", rotated)
    turned = draw()
    monkeypatch.undo()
    assert rotations == [20]
    worst = float(numpy.abs(turned - plain).max())
    print(f"random_singlet across two null-space bases: {worst:.1e}")
    assert worst < SINGLET_BAR
    assert abs(numpy.linalg.norm(plain) - 1) < SINGLET_BAR
    s2 = spin_op.contract_ss(plain, nact, nelec)
    assert float(numpy.abs(s2).max()) < SINGLET_BAR
