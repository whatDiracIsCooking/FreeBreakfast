"""The checks of `outside.py` (#5482): the exact factor reproduces the
conventional ERI, each reference is OpenMolcas's, the control fixes the
comparison, and one variant meets OpenMolcas's E2 on every IPEA-0 case.

    OMP_NUM_THREADS=4 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m raspt2.outside
    OMP_NUM_THREADS=4 uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/raspt2/test_outside.py

from the repository root. The script's one run (about half an hour: the
passes `outside.passes` lists) writes `results/outside/table.json`; the
cases here read it, and recompute what is cheap: the factor, and each
reference's checks from the cache (built by the script, or here from
scratch in about 20 s each).
"""

from __future__ import annotations

import functools

import pytest

from raspt2 import outside

caspt2, rasscf = outside.caspt2, outside.rasscf
# The oracle's own gates (test_oracle.py's), on every pass the table read.
GATES = {
    "h0_symmetry": caspt2.SYMMETRY,
    "cross_class_metric": caspt2.ZERO,
    "uncoupled_h0": caspt2.ZERO,
    "reference_energy": caspt2.REFERENCE,
    "coupled_residual": caspt2.COUPLED_RESIDUAL,
}
# The control's two Focks coincide: one subspace, the same arithmetic.
COINCIDE = 1e-12
# A rebuilt reference's energy against the table's: the cache is gitignored,
# so a fresh checkout rebuilds it, on another machine's BLAS and thread
# count. Each run is a minimum under `rasscf.guard`'s bars (||g|| at most
# MINIMUM_GRAD, the relaxed Hessian's least eigenvalue above
# LEAST_EIGENVALUE), so its energy is within ||g||^2 / (2 lambda) <= 5e-14 Eh
# of the minimum's, two runs within MINIMUM_GRAD^2 / LEAST_EIGENVALUE = 1e-13
# of each other; on top, each energy is evaluated in double precision at
# |E| ~ 56 Eh (one ulp 7e-15), its sums reordered by the BLAS: ROUNDING,
# about 140 ulps. Measured (#5917): 8e-14 on a cloud container
# (OMP_NUM_THREADS=1), at most 7.8e-14 over the four on the workstation (4
# threads). Five decades under REFERENCE, so a reference on another minimum,
# or from another program, still fails.
ROUNDING = 1e-12
REBUILT = rasscf.MINIMUM_GRAD**2 / rasscf.LEAST_EIGENVALUE + ROUNDING


@functools.cache
def table() -> dict:
    if not outside.TABLE.exists():
        pytest.fail(f"no {outside.TABLE}: run raspt2.outside first")
    out = outside.json.loads(outside.TABLE.read_text())
    if "verdict" not in out:
        pytest.fail(f"{outside.TABLE} holds the passes alone: rerun with --reuse")
    return out


@pytest.mark.parametrize("source", ["nh3_str2_631g_ras121", "nh3_cation_631g_ras112"])
def test_factor_reproduces_eri(source):
    """||B B^T - (mu nu|lambda sigma)|| within FACTOR of the ERI's largest
    element, over every element, on both geometries."""
    spec = next(s for s in rasscf.CASES if s["name"] == source)
    mol = rasscf.Case(spec, rasscf.molecule_module()).mol
    _, check = outside.exact_factor(mol)
    print(f"{source}: {check}")
    assert check["miss_relative"] <= outside.FACTOR


@pytest.mark.parametrize("ref", list(outside.REFERENCES))
def test_reference_is_openmolcas(ref):
    """The reference over the exact factor, by the route under its guard:
    each root within REFERENCE of OpenMolcas's RASSCF energy, the
    subspaces energies.json records, their occupations within
    OCCUPATION."""
    state = outside.load(ref)
    checks = outside.reference_checks(ref, state, outside.openmolcas())
    print(f"{ref}: {checks}")
    assert state["checks"]["gradient_norm"] < rasscf.MINIMUM_GRAD
    assert max(abs(x) for x in checks["root_miss"]) <= outside.REFERENCE
    assert checks["subspaces"] == checks["openmolcas_subspaces"]
    assert checks["occupation_miss"] <= outside.OCCUPATION
    assert table()["references"][ref]["same_minimum"]


def test_control():
    """At limits that do not bind, E2 within E2_BAR of OpenMolcas's (its
    RASSCF and its CASSCF control alike), both Focks, which coincide."""
    out = table()
    print(f"control miss: {out['control_miss']}")
    for miss in out["control_miss"].values():
        assert miss <= outside.E2_BAR
    whole, block = (out["passes"]["nh3_str2_cas44"][f] for f in ("whole", "block"))
    assert abs(whole["omitted"]["none"]["e2"] - block["omitted"]["none"]["e2"]) <= (
        COINCIDE
    )


def test_one_variant_matches():
    """Exactly one variant within E2_BAR of OpenMolcas's E2 on every IPEA-0
    case (state-specific, real and imaginary shift with both E2s,
    frozen core, the doublet, XMS's H_eff eigenvalues); every variant's
    misses printed."""
    out = table()
    print(outside.summary(out))
    for key, verdict in out["verdict"].items():
        print(f"{key}: {verdict}")
    assert len(out["matching"]) == 1, out["verdict"]


@pytest.mark.parametrize("name", outside.GATED)
def test_gated_case(name):
    """The matching variant's miss on each gated case, by name."""
    out = table()
    assert out["matching"], out["verdict"]
    (key,) = out["matching"]
    for x in out["cases"][name]["variants"][key]:
        print(f"{name} ({key}): {x}")
        assert abs(x["miss"]) <= outside.E2_BAR
        if "variational_miss" in x:
            assert abs(x["variational_miss"]) <= outside.E2_BAR


def test_oracle_gates():
    """Every single-root pass the table read within the oracle's gates."""
    out = table()
    for source in ("nh3_str2_ras121", "nh3_cation_ras112", "nh3_str2_cas44"):
        for fock, run in out["passes"][source].items():
            for key, bar in GATES.items():
                assert run["checks"][key] <= bar, (source, fock, key)
            assert run["checks"]["zero_shift_bitwise"], (source, fock)
    for fock, run in out["passes"]["nh3_str2_ras121_fc"].items():
        for key, bar in GATES.items():
            assert run["checks"][key] <= bar, ("fc", fock, key)


def test_cache_is_this_tree():
    """The table's references are the cached ones (rebuilt, when the cache
    is empty), each root within REBUILT."""
    out = table()
    for ref in outside.REFERENCES:
        want = out["references"][ref]["energies"]
        got = outside.load(ref)["energies"]
        miss = [g - w for g, w in zip(got, want, strict=True)]
        print(f"{ref}: {miss}")
        assert max(abs(x) for x in miss) <= REBUILT, ref
