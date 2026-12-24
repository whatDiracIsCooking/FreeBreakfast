#!/usr/bin/env python3
"""Which RASPT2 OpenMolcas computes, by number.

The prototype's four variants, the active Fock `"whole"` or `"block"`
(`oracle.py`) times the internal space `"omitted"` or `"included"`
(contracted, `internal.py`), on the references of `outside/energies.json`
(#5475), compared case by case against OpenMolcas's E2.

**Exact integrals on both sides.** OpenMolcas ran conventional (`NoCD`), so
here B is an exact factor of the conventional ERI in 6-31G (`exact_factor`:
the eigen-factorisation of the AO pair matrix (mu nu|lambda sigma), every
eigenvalue above KEEP of the largest kept), handed to PySCF as a DF object's
`_cderi`, so every two-electron quantity `rasscf_reference.Case` and the
oracle read is over it. `Exact` is `rasscf_reference.Case` with its SCF,
CASCI and CASSCF over that factor (`states.py` is not edited); the
references are its `route`, under its `guard`, at OpenMolcas's own spaces:

- `nh3_str2_ras121`, `nh3_str2_ras121_sa2`, `nh3_cation_ras112`: the three
  RASSCF minima;
- `nh3_str2_cas44`: the control, the CASSCF(4,4) over the same molecule
  (`Case.unrestricted`: limits that do not bind and no active-active pair).

Each is cached as `cache/outside_<ref>.npz` (`states.save`, gitignored).
Each reference's RASSCF energy must be OpenMolcas's within REFERENCE a root
and its subspace occupations (the weighted 1-RDM diagonalized within each
subspace) the printed ones within OCCUPATION; a reference that misses is on
another minimum, reported and not compared.

**The passes** (`run`): per reference and Fock one `internal.evaluate`,
whose `oracle.oracle` pass is kept (`_captured`) for its shifted and IPEA
solutions; the frozen-core reference (`nfrozen` 1) the same; the XMS pair
by `multistate.multistate` at XMS alone, F_IJ (and so the rotation) over
H0's own Fock as `multistate.py` ties them, and with H0 block-diagonal
and F_IJ over the whole Fock (`_model_fock`), OpenMolcas's order
(`caspt2/grpini.F90` builds F_IJ by `FOPAB` on the whole `FIFA` before
`ORBCTL` zeroes the blocks); the table's XMS row takes F_IJ whole in
every variant and keeps the tied one beside it; the IPEA case once more in the
subspace-wise quasi-canonical basis (`quasi_canonical`: f diagonalized
within each RAS subspace, OpenMolcas's `mkrptorb.F90`), beside the docs'
convention (the reference's orbitals, no rotation). The internal space is
evaluated at IPEA 0 without a shift on one root (`internal.py`'s reach), so
the included variants have no shifted, IPEA or XMS number.

`results/outside/table.json`: the factor's check, each reference's checks,
per case per variant E2 (and the variational E2 where a shift makes them
differ), the miss against OpenMolcas, the gated cases and the variant
within E2_BAR on every one of them.

Run from the repository root:

    OMP_NUM_THREADS=4 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m raspt2.outside [--rebuild]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time

import numpy
from pyscf import df, mcscf, scf

from raspt2 import internal, multistate, oracle, states

caspt2, rasscf = states.caspt2, states.rasscf

OPENMOLCAS = states.HERE / "outside" / "energies.json"
RESULTS = states.HERE / "results" / "outside"
TABLE = RESULTS / "table.json"
PREFIX = "outside_"

# The factor: eigenvalues above KEEP of the largest are kept, and B B^T
# must give the ERI within FACTOR of its largest element.
KEEP = 1e-12
FACTOR = 1e-10
# A reference's RASSCF energy against OpenMolcas's, a root (docs/rasscf.md,
# "The bars": the minimum is unique to 1e-7).
REFERENCE = 1e-7
# The subspace occupations against OpenMolcas's, printed at 4 decimals.
OCCUPATION = 1e-4
# E2 against OpenMolcas's (the issue's bar).
E2_BAR = 1e-6

# OpenMolcas's reference -> (the generator's case, the limits bind).
REFERENCES = {
    "nh3_str2_ras121": ("nh3_str2_631g_ras121", True),
    "nh3_str2_ras121_sa2": ("nh3_str2_631g_ras121_sa2", True),
    "nh3_cation_ras112": ("nh3_cation_631g_ras112", True),
    "nh3_str2_cas44": ("nh3_str2_631g_ras121", False),
}
VARIANTS = [
    (fock, space) for fock in oracle.ACTIVE_FOCKS for space in ("omitted", "included")
]
# The cases gated at E2_BAR (every IPEA-0 one), and the control's, which
# fixes the comparison before any variant is judged.
CONTROL_CASES = ("nh3_str2_cas44_ipea0", "nh3_str2_cas44_ras_ipea0")
GATED = (
    "nh3_str2_ras121_ipea0",
    "nh3_str2_ras121_ipea0_shift",
    "nh3_str2_ras121_ipea0_imag",
    "nh3_str2_ras121_ipea0_fc",
    "nh3_cation_ras112_ipea0",
    "nh3_str2_ras121_sa2_xms_ipea0",
)
REPORTED = ("nh3_str2_ras121_ipea025",)


def variant_name(fock: str, space: str) -> str:
    return f"{fock}/{space}"


def openmolcas() -> dict:
    return json.loads(OPENMOLCAS.read_text())


# --------------------------------------------------------------- the factor


def exact_factor(mol) -> tuple[numpy.ndarray, dict]:
    """B[L, pair] with sum_L B[L, ij] B[L, kl] = (ij|kl) over the AO pairs
    i >= j (PySCF's `_cderi` layout): the eigenvectors of the pair matrix
    scaled by the root of their eigenvalues, every eigenvalue above KEEP of
    the largest kept; and its check, the largest miss over the whole ERI
    relative to its largest element."""
    eri = mol.intor("int2e", aosym="s4")
    lam, vec = numpy.linalg.eigh(eri)
    keep = lam > KEEP * lam[-1]
    cderi = (vec[:, keep] * numpy.sqrt(lam[keep])).T.copy()
    full = mol.intor("int2e", aosym="s1")
    nao = mol.nao
    b_ao = numpy.zeros((cderi.shape[0], nao, nao))
    rows, cols = numpy.tril_indices(nao)
    b_ao[:, rows, cols] = cderi
    b_ao[:, cols, rows] = cderi
    rebuilt = numpy.einsum("Lij,Lkl->ijkl", b_ao, b_ao, optimize=True)
    peak = float(numpy.abs(full).max())
    check = {
        "nao": int(nao),
        "pairs": int(eri.shape[0]),
        "kept": int(keep.sum()),
        "least_eigenvalue": float(lam[0]),
        "largest_eigenvalue": float(lam[-1]),
        "largest_dropped": float(lam[~keep].max(initial=0.0)),
        "largest_element": peak,
        "miss": float(numpy.abs(rebuilt - full).max()),
    }
    check["miss_relative"] = check["miss"] / peak
    return cderi, check


class Exact(rasscf.Case):
    """`rasscf_reference.Case` with every two-electron quantity over the
    exact factor of the conventional ERI: its SCF (re-solved from the DF
    SCF's density), CASCI and CASSCF."""

    def __init__(self, spec: dict, molecule):
        super().__init__(spec, molecule)
        cderi, self.factor = exact_factor(self.mol)
        self.df = df.DF(self.mol)
        self.df._cderi = cderi
        mf = scf.RHF(self.mol) if self.mol.spin == 0 else scf.ROHF(self.mol)
        mf = mf.density_fit(with_df=self.df)
        mf.conv_tol = rasscf.SCF_CONV_TOL
        mf.conv_tol_grad = rasscf.SCF_CONV_TOL_GRAD
        mf.max_cycle = 200
        mf.verbose = 0
        mf.kernel(self.mf.make_rdm1())
        assert mf.converged, spec["name"]
        self.mf = mf

    def casci(self, fcisolver, mo=None):
        mc = mcscf.CASCI(self.mf, self.ncas, self.nelec).density_fit(with_df=self.df)
        mc.fcisolver = fcisolver
        mc.verbose = 0
        mc.kernel(self.mf.mo_coeff if mo is None else mo)
        return [float(e) for e in numpy.atleast_1d(mc.e_tot)], mc

    def casscf(self):
        mc = mcscf.CASSCF(self.mf, self.ncas, self.nelec).density_fit(with_df=self.df)
        mc.fcisolver = self.solver()
        mc.verbose = 0
        mask = self.mask
        mc.uniq_var_indices = lambda nmo, ncore, ncas, frozen: mask
        return mc


# --------------------------------------------------------------- the references


def build(ref: str) -> dict:
    """One reference over the exact factor by the generator's route and
    guard, as `states.reference` lays a state out."""
    source, binds = REFERENCES[ref]
    spec = next(s for s in rasscf.CASES if s["name"] == source)
    start = time.perf_counter()
    case = Exact(spec, rasscf.molecule_module())
    scf_energy = float(case.mf.e_tot)
    if not binds:
        case = case.unrestricted()
    mo, g, relaxed, steps = rasscf.route(case)
    quantities = rasscf.guard(f"{PREFIX}{ref}", g, relaxed)
    energies, cis = rasscf.roots_at(case, mo)
    ras = case.spec["ras"]
    if binds:
        limits, kind = (case.spec["max_holes"], case.spec["max_electrons"]), "rasscf"
    else:
        limits, kind = (2 * ras[0], 2 * ras[2]), "control"
    state = states.reference(case, mo, cis, energies, kind, limits)
    state["checks"] = {
        "gradient_norm": quantities["gradient_norm"],
        "least_eigenvalue": quantities["least_eigenvalue"],
        "newton_steps": steps,
        "scf_energy": scf_energy,
        "seconds": time.perf_counter() - start,
    } | {f"factor_{k}": v for k, v in case.factor.items()}
    return state


def load(ref: str, rebuild: bool = False) -> dict:
    """The cached reference, built first when it is not cached."""
    name = PREFIX + ref
    if rebuild or not states.path(name).exists():
        states.save(name, build(ref))
    return states.load(name)


def subspace_sizes(labels: list[str]) -> list[int]:
    """Run lengths of energies.json's `active_subspaces`."""
    sizes, last = [], None
    for label in labels:
        if label == last:
            sizes[-1] += 1
        else:
            sizes.append(1)
        last = label
    return sizes


def subspace_occupations(state: dict, sizes: list[int]) -> list[float]:
    """The weighted active 1-RDM diagonalized within each subspace, each
    subspace's occupations descending (OpenMolcas's pseudonatural
    orbitals' order)."""
    nc, na = state["ncore"], state["nact"]
    d = oracle.average_density(state)[nc : nc + na, nc : nc + na]
    out, start = [], 0
    for n in sizes:
        block = d[start : start + n, start : start + n]
        out += sorted(numpy.linalg.eigvalsh(block).tolist(), reverse=True)
        start += n
    return out


def reference_checks(ref: str, state: dict, molcas: dict) -> dict:
    """The reference against OpenMolcas's: each root's energy, the
    subspaces and their occupations."""
    theirs = molcas["references"][ref]
    sizes = subspace_sizes(theirs["active_subspaces"])
    ours = subspace_occupations(state, sizes)
    printed = sorted_within(theirs["subspace_occupations"], sizes)
    root_miss = [
        e - x for e, x in zip(state["energies"], theirs["rasscf_energies"], strict=True)
    ]
    occ_miss = float(numpy.abs(numpy.subtract(ours, printed)).max())
    out = {
        "energies": state["energies"],
        "openmolcas": theirs["rasscf_energies"],
        "root_miss": root_miss,
        "subspaces": oracle.subspaces(state),
        "openmolcas_subspaces": sizes,
        "subspace_occupations": ours,
        "openmolcas_subspace_occupations": printed,
        "occupation_miss": occ_miss,
        "build": state["checks"],
    }
    out["same_minimum"] = (
        max(abs(x) for x in root_miss) <= REFERENCE
        and out["subspaces"] == sizes
        and occ_miss <= OCCUPATION
    )
    return out


def sorted_within(values: list[float], sizes: list[int]) -> list[float]:
    out, start = [], 0
    for n in sizes:
        out += sorted(values[start : start + n], reverse=True)
        start += n
    return out


# --------------------------------------------------------------- the passes


@contextlib.contextmanager
def _captured():
    """`oracle.oracle` recording each pass's result for the duration (so
    `internal.evaluate`'s own pass gives its shifted solutions too)."""
    original, kept = oracle.oracle, []

    def recording(*args, **kwargs):
        kept.append(original(*args, **kwargs))
        return kept[-1]

    oracle.oracle = recording
    try:
        yield kept
    finally:
        oracle.oracle = original


def single(state: dict, active_fock: str) -> dict:
    """One `internal.evaluate` at `active_fock` and its oracle pass: E_ref,
    E0, per shift the shifted and the variational E2 with the internal
    space omitted, and the contracted span's included E2 (IPEA 0, no
    shift)."""
    start = time.perf_counter()
    with _captured() as kept:
        ev = internal.evaluate(state, active_fock)
    (result,) = kept
    out = {
        "e_ref": result["e_ref"],
        "e0": result["e0"],
        "omitted": {
            kind: {"e2": s["total"], "variational": s["corrected"]}
            for kind, s in result["solutions"].items()
        },
        "included": ev["spans"]["contracted"]["included"],
        "included_uncontracted": ev["spans"]["uncontracted"]["included"],
        "internal_dimension": ev["spans"]["contracted"]["dimension"],
        "checks": oracle.checks(state, result),
        "seconds": time.perf_counter() - start,
    }
    print(
        f"  {active_fock}: E2 omitted {out['omitted']['none']['e2']:.10f}, "
        f"included {out['included']:.10f} in {out['seconds']:.1f} s",
        flush=True,
    )
    return out


def quasi_canonical(state: dict) -> numpy.ndarray:
    """The active rotation that diagonalizes f within each RAS subspace
    (`oracle.subspaces`), each block's eigenvalues ascending: OpenMolcas's
    quasi-canonical active orbitals (`mkrptorb.F90`)."""
    nc = state["ncore"]
    f = caspt2.fock(state["h"], state["b"], oracle.average_density(state))
    u = numpy.zeros((state["nact"],) * 2)
    start = nc
    for n in oracle.subspaces(state):
        block = slice(start, start + n)
        _, u[block.start - nc : block.stop - nc, block.start - nc : block.stop - nc] = (
            numpy.linalg.eigh(f[block, block])
        )
        start += n
    return u


def ipea(state: dict, active_fock: str) -> dict:
    """The IPEA E2 in the quasi-canonical basis (one oracle pass)."""
    turned = oracle.rotated(state, quasi_canonical(state))
    result = oracle.oracle(
        turned, active_fock, fock_density=oracle.average_density(turned)
    )
    return {
        "ipea": result["solutions"]["ipea"]["total"],
        "none": result["solutions"]["none"]["total"],
    }


@contextlib.contextmanager
def _model_fock(state: dict, rotation_fock: str):
    """`caspt2_reference.model_fock` over the average's Fock with its
    active block `rotation_fock`'s, whatever H0's is, for the duration."""
    original, unhooked = caspt2.model_fock, caspt2.fock
    d = oracle.average_density(state)

    def model(base, cis):
        f = unhooked(base["h"], base["b"], d)
        if rotation_fock == "block":
            f = oracle.block_diagonal(f, base["ncore"], oracle.subspaces(state))
        return original(base | {"fock": f}, cis)

    caspt2.model_fock = model
    try:
        yield
    finally:
        caspt2.model_fock = original


def xms(state: dict, active_fock: str, rotation_fock: str | None = None) -> dict:
    """XMS (`multistate.multistate`, XMS alone), H0 and E0 over
    `active_fock`'s Fock, F_IJ (and so U) over `rotation_fock`'s
    (`active_fock`'s when None, as `multistate.py` ties them): H_eff's
    eigenvalues, F_IJ and U."""
    start = time.perf_counter()
    with _model_fock(state, rotation_fock or active_fock):
        result = multistate.multistate(
            state, active_fock, forms={"xms": multistate.FORMS["xms"]}
        )
    form = result["forms"]["xms"]["shifts"]["none"]
    out = {
        "energies": [float(e) for e in form["energies"]],
        "model_fock": result["model_fock"].tolist(),
        "rotation": result["rotation"].tolist(),
        "seconds": time.perf_counter() - start,
    }
    print(
        f"  H0 {active_fock}, F_IJ {rotation_fock or active_fock}: XMS "
        f"{out['energies']} in {out['seconds']:.1f} s",
        flush=True,
    )
    return out


def passes(refs: dict, have: dict | None = None) -> dict:
    """Every pass the comparison reads, by reference and Fock; those in
    `have` (an earlier run's) are kept, not rerun."""
    ras121, average = refs["nh3_str2_ras121"], refs["nh3_str2_ras121_sa2"]
    frozen = dict(ras121) | {"nfrozen": 1}
    plan = {
        "nh3_str2_ras121": lambda f: single(ras121, f),
        "nh3_cation_ras112": lambda f: single(refs["nh3_cation_ras112"], f),
        "nh3_str2_cas44": lambda f: single(refs["nh3_str2_cas44"], f),
        "nh3_str2_ras121_fc": lambda f: single(frozen, f),
        "nh3_str2_ras121_qc": lambda f: ipea(ras121, f),
        "nh3_str2_ras121_sa2": lambda f: xms(average, f),
        # OpenMolcas's XMS: F_IJ over the whole Fock (`grpini.F90`, FOPAB on
        # FIFA before ORBCTL zeroes the blocks), H0 over the block one.
        "nh3_str2_ras121_sa2_whole_rotation": lambda f: xms(average, f, "whole"),
    }
    out = dict(have or {})
    for key, one in plan.items():
        focks = ("block",) if key.endswith("_whole_rotation") else oracle.ACTIVE_FOCKS
        if key not in out:
            print(f"{key}:", flush=True)
            out[key] = {f: one(f) for f in focks}
    return out


# --------------------------------------------------------------- the table


def entry(ours: float | None, theirs: float) -> dict:
    if ours is None:
        return {"e2": None, "openmolcas": theirs, "miss": None}
    return {"e2": ours, "openmolcas": theirs, "miss": ours - theirs}


def table(runs: dict, molcas: dict) -> dict:
    """Per case per variant E2 against OpenMolcas's; the gates' verdicts."""
    shifts = {"_shift": "real", "_imag": "imaginary"}
    cases = {}
    for name, case in molcas["cases"].items():
        ref = case["reference"]
        theirs = case["states"]
        row = {"reference": ref, "gated": name in GATED, "variants": {}}
        for fock, space in VARIANTS:
            key = variant_name(fock, space)
            if name.startswith("nh3_str2_cas44"):
                run = runs["nh3_str2_cas44"][fock]
                got = (
                    run["omitted"]["none"]["e2"]
                    if space == "omitted"
                    else (run["included"])
                )
                row["variants"][key] = [entry(got, theirs[0]["e2_variational"])]
            elif name == "nh3_str2_ras121_sa2_xms_ipea0":
                # F_IJ over the whole Fock in every variant (OpenMolcas's);
                # with H0's own F_IJ beside it, `multistate.py`'s.
                mixed = runs["nh3_str2_ras121_sa2_whole_rotation"] | {
                    "whole": runs["nh3_str2_ras121_sa2"]["whole"]
                }
                got = mixed[fock]["energies"]
                tied = runs["nh3_str2_ras121_sa2"][fock]["energies"]
                row["variants"][key] = [
                    {"energy": g, "openmolcas": t, "miss": g - t}
                    | {"own_rotation": r, "own_rotation_miss": r - t}
                    if space == "omitted"
                    else {"energy": None, "openmolcas": t, "miss": None}
                    for g, r, t in zip(got, tied, case["energies"], strict=True)
                ]
            elif name == "nh3_str2_ras121_ipea025":
                run = runs["nh3_str2_ras121"][fock]
                got = run["omitted"]["ipea"]["e2"] if space == "omitted" else None
                qc = runs["nh3_str2_ras121_qc"][fock]["ipea"]
                row["variants"][key] = [
                    entry(got, theirs[0]["e2_variational"])
                    | {
                        "quasi_canonical": qc if space == "omitted" else None,
                        "quasi_canonical_miss": qc - theirs[0]["e2_variational"]
                        if space == "omitted"
                        else None,
                    }
                ]
            else:
                source = ref + ("_fc" if name.endswith("_fc") else "")
                run = runs[source][fock]
                kind = next((k for s, k in shifts.items() if name.endswith(s)), "none")
                if space == "included":
                    got = run["included"] if kind == "none" else None
                    row["variants"][key] = [entry(got, theirs[0]["e2_variational"])]
                else:
                    e = run["omitted"][kind]
                    x = entry(e["e2"], theirs[0]["e2_non_variational"])
                    if kind != "none":
                        x |= {
                            "variational": e["variational"],
                            "openmolcas_variational": theirs[0]["e2_variational"],
                            "variational_miss": e["variational"]
                            - theirs[0]["e2_variational"],
                        }
                    row["variants"][key] = [x]
        cases[name] = row
    verdict = {}
    for fock, space in VARIANTS:
        key = variant_name(fock, space)
        misses = []
        for name in GATED:
            for x in cases[name]["variants"][key]:
                misses += [x["miss"], x.get("variational_miss")]
        evaluated = [m for m in misses if m is not None]
        complete = all(
            x["miss"] is not None
            for name in GATED
            for x in cases[name]["variants"][key]
        )
        largest = max(abs(m) for m in evaluated)
        verdict[key] = {
            "complete": complete,
            "largest_miss": largest,
            "matches": complete and largest <= E2_BAR,
        }
    control = {
        variant_name(fock, "omitted"): max(
            abs(cases[n]["variants"][variant_name(fock, "omitted")][0]["miss"])
            for n in CONTROL_CASES
        )
        for fock in oracle.ACTIVE_FOCKS
    }
    matching = [k for k, v in verdict.items() if v["matches"]]
    return {
        "bars": {
            "factor": FACTOR,
            "reference": REFERENCE,
            "occupation": OCCUPATION,
            "e2": E2_BAR,
        },
        "gated": list(GATED),
        "reported": list(REPORTED),
        "control_cases": list(CONTROL_CASES),
        "control_miss": control,
        "cases": cases,
        "verdict": verdict,
        "matching": matching,
    }


def xms_matrices(runs: dict, molcas: dict) -> dict:
    """F_IJ and U against OpenMolcas's, per Fock: the diagonal's miss and
    the off-diagonal's in magnitude (the roots' phases are unfixed)."""
    case = molcas["cases"]["nh3_str2_ras121_sa2_xms_ipea0"]
    theirs_f = numpy.array(case["f_model_space"])
    theirs_u = numpy.array(case["u_xms_rotation"])
    out = {}
    pairs = list(runs["nh3_str2_ras121_sa2"].items()) + [
        (f"{fock}, F_IJ whole", run)
        for fock, run in runs["nh3_str2_ras121_sa2_whole_rotation"].items()
    ]
    for fock, run in pairs:
        f, u = numpy.array(run["model_fock"]), numpy.array(run["rotation"])
        out[fock] = {
            "model_fock": f.tolist(),
            "model_fock_diagonal_miss": (numpy.diag(f) - numpy.diag(theirs_f)).tolist(),
            "model_fock_offdiagonal_miss": float(abs(f[0, 1]) - abs(theirs_f[0, 1])),
            "rotation_miss": float(numpy.abs(numpy.abs(u) - numpy.abs(theirs_u)).max()),
        }
    return out


def run(rebuild: bool = False, reuse: bool = False) -> dict:
    """Every reference, every pass and the table; writes TABLE. With
    `reuse`, TABLE's passes are kept and only those missing are run."""
    molcas = openmolcas()
    start = time.perf_counter()
    refs, checks = {}, {}
    for ref in REFERENCES:
        refs[ref] = load(ref, rebuild)
        checks[ref] = reference_checks(ref, refs[ref], molcas)
        print(f"{ref}: root miss {checks[ref]['root_miss']}", flush=True)
    factor = {
        k.removeprefix("factor_"): v
        for k, v in refs["nh3_str2_ras121"]["checks"].items()
        if k.startswith("factor_")
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    have = json.loads(TABLE.read_text())["passes"] if reuse else None
    runs = passes(refs, have)
    # The passes first, so a failure past them loses no pass.
    TABLE.write_text(json.dumps({"passes": runs}, indent=2) + "\n")
    out = table(runs, molcas)
    out |= {
        "factor": factor,
        "references": checks,
        "passes": runs,
        "xms_matrices": xms_matrices(runs, molcas),
        "seconds": time.perf_counter() - start,
    }
    TABLE.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"wrote {TABLE.relative_to(states.ROOT)} in {out['seconds']:.0f} s")
    return out


def summary(out: dict) -> str:
    """The table of misses, one line a gated or reported case."""
    lines = []
    for name in (*CONTROL_CASES, *GATED, *REPORTED):
        row = out["cases"][name]
        cells = []
        for key, xs in row["variants"].items():
            misses = [x["miss"] for x in xs]
            cells.append(
                f"{key} " + ", ".join("-" if m is None else f"{m:+.2e}" for m in misses)
            )
        lines.append(f"{name}: " + "; ".join(cells))
    lines.append(f"matching: {out['matching']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true", help="ignore the cache")
    parser.add_argument(
        "--reuse", action="store_true", help="keep the written passes, run the rest"
    )
    args = parser.parse_args()
    print(summary(run(args.rebuild, args.reuse)))


if __name__ == "__main__":
    main()
