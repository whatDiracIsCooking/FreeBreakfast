#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/caspt2/raspt2/: the RASPT2 references the
`fb_mcscf::caspt2` tests read over a RAS reference, by
`caspt2_reference.py`'s determinant-space oracle.

**H0** (docs/caspt2.md, "The zeroth-order Hamiltonian"): F', the
generalized Fock with f_tu zeroed for t and u in different RAS subspaces
(`block_diagonal`; one subspace where neither limit binds, F' = F), handed
to `caspt2_reference.oracle` as its `active_fock`; E0 = <0|F'|0>; the core
and virtuals canonical over F, which F' does not touch; the internal space
(the CAS-sector determinants outside the RAS space) omitted. The RAS root
is embedded in the CAS layout, exactly zero outside the space, so the
oracle's classes are built on it as they stand.

**The references** (`CASES`), each a `caspt2_reference` reference dict
built with `rasscf_reference.py`'s and `rasci_reference.py`'s functions
over this tree's 6-31G and cc-pVDZ-JKFIT documents (`reference`):

- `nh3_str2_631g_ras121`: the stretched ammonia's state-specific
  DF-RASSCF [1, 2, 1] at one hole and one electron, by
  `rasscf_reference.route` under its `guard` (its uniqueness check not
  run);
- `nh3_str2_631g_ras121_sa2`: the same space's two-root average at
  [0.5, 0.5], its first root over the average's Fock;
- `nh3_cation_631g_ras112`: the cation's [1, 1, 2] doublet over DF-ROHF;
- `h2o_631g_ras222`: water's DF-RASCI [2, 2, 2] at 2/2 on the DF-RHF
  orbitals, non-stationary, so f_ia couples its classes;
- `nh3_str2_631g_ras121_random`: `nh3_str2_631g_ras121`'s orbitals, its
  root plus `caspt2_reference.RANDOM_CI` times a seeded random singlet of
  the RAS space (`RANDOM_SEED`), normalised;
- `nh3_str2_631g_cas44`: the same orbitals at limits that do not bind,
  the CAS(4,4) root: the control, whose F' is F.

The core and virtuals of each are canonical over the Fock of its roots'
weighted density; the active orbitals are the RASSCF's (or the SCF's),
RAS1, RAS2, RAS3 in order.

**The single-state cases** are one oracle pass each at the state's first
root, its Fock that of the roots' weighted density, laid out as
`caspt2_cases.json`'s array for array (`class_arrays`), with `ci_ras`, the
root in block order (docs/rasscf.md, "The space"), beside `ci`.

**The multistate case** `nh3_str2_631g_ras121_sa2_multistate`, named for
the average (docs/caspt2.md, "The multistate forms"; `multistate`): XMS,
XDW at zeta = 50 and RMS over the average's two roots, F_IJ and so U over
the average's Fock with f_tu whole (OpenMolcas's order), every rotated
state's H0 and E0 over F' (XMS: the average's; XDW and RMS: each rotated
state's own, D_I = sum_J omega_IJ gamma_J), laid out as
`caspt2_multistate.json`'s, with `ci_ras` beside `ci` and `fock_<form>`
each rotated state's F'. XDW at zeta = 0 is run once against XMS
(`xdw_zeta0`, equal weights) and recorded, not written.

Each pass's gates are `caspt2_reference.state_checks`', asserted; the
multistate case's besides: the reference block, XMS's E0 (against
<I~|F'|I~>: U diagonalizes F_IJ over F, not F'), XDW at zeta = 0 and RMS's
limit, as `caspt2_reference.multi_case` asserts them.

`raspt2.json` is the manifest: per case its space and spec, each class's
function count and label shape, E_ref, E0, every energy at each shift
(`caspt2_reference.summary`), the least |D| per class and the gates; for
the multistate case `caspt2_reference.assemble`'s record per form. The
data README's "`caspt2/`", "The RAS cases", has the layouts. Run from the
repository root:

    OMP_NUM_THREADS=1 uv run --frozen --group tools \\
        python tools/emit/raspt2_reference.py

**One thread a process**: at two threads the coupled solve's reductions
reorder (the average's total moved 5.6e-17), so a run that writes the
whole set refuses any other OMP_NUM_THREADS. It runs the four references'
groups in `--jobs` processes (4 by default), each serial, so the files do
not depend on the count. `--only <case> --out <dir>` writes one case
elsewhere (never here), at any thread count; `--compare <dir>` reports the
largest difference of every array and manifest number against `<dir>`
over the cases both hold, and fails past `DETERMINISM`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import pathlib
import sys
import time

import numpy
from pyscf.fci import direct_spin1

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import caspt2_reference as caspt2  # noqa: E402
import rasci_reference as rasci  # noqa: E402
import rasscf_reference as rasscf  # noqa: E402
from nevpt2_reference import b_blocks  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "caspt2" / "raspt2"
MANIFEST_FILE = "raspt2.json"
COMMAND = (
    "OMP_NUM_THREADS=1 uv run --frozen --group tools python "
    "tools/emit/raspt2_reference.py"
)
# name: the rasscf_reference case it is built from, and its kind.
CASES = {
    "nh3_str2_631g_ras121": ("nh3_str2_631g_ras121", "rasscf"),
    "nh3_str2_631g_ras121_sa2": ("nh3_str2_631g_ras121_sa2", "rasscf"),
    "nh3_cation_631g_ras112": ("nh3_cation_631g_ras112", "rasscf"),
    "h2o_631g_ras222": ("h2o_631g_ras222", "rasci"),
    "nh3_str2_631g_ras121_random": ("nh3_str2_631g_ras121", "random"),
    "nh3_str2_631g_cas44": ("nh3_str2_631g_ras121", "control"),
}
AVERAGE = "nh3_str2_631g_ras121_sa2"
MULTI = f"{AVERAGE}_multistate"
# The forms written, caspt2_reference's names; XDW at zeta = 0 the check.
FORMS = {k: caspt2.FORMS[k] for k in ("xms", "xdw50", "rms")}
ZETA0 = {"xdw0": ("xdw", 0.0)}
# The random vector's own seed (caspt2_reference's RANDOM_CI its weight).
RANDOM_SEED = 5474
# A rerun of the one-thread run against the committed files.
DETERMINISM = 1e-12


# --------------------------------------------------------------- H0


def subspaces(state: dict) -> list[int]:
    """The RAS subspaces' sizes the space's restriction makes: `ras`, or
    the whole active space as one subspace when no limit binds. A lower
    limit on RAS1's holes (`hexs_reference.py`'s `min_holes`) binds."""
    n1, _, n3 = state["ras"]
    if state.get("min_holes", 0) > 0:
        return list(state["ras"])
    if state["max_holes"] < 2 * n1 or state["max_electrons"] < 2 * n3:
        return list(state["ras"])
    return [state["nact"]]


def block_diagonal(f: numpy.ndarray, ncore: int, ras) -> numpy.ndarray:
    """f with f_tu zeroed for t and u in different RAS subspaces (`ras`
    their sizes, the active orbitals from `ncore` on, in order); every
    other element as it is."""
    out = numpy.array(f, dtype=float, copy=True)
    label = numpy.repeat(numpy.arange(len(ras)), ras)
    act = slice(ncore, ncore + int(sum(ras)))
    block = out[act, act]
    block[label[:, None] != label[None, :]] = 0.0
    return out


def primed(state: dict):
    """F -> F', the oracle's `active_fock` over `state`'s subspaces."""
    ras = subspaces(state)
    return lambda f: block_diagonal(f, state["ncore"], ras)


def average_density(state: dict) -> numpy.ndarray:
    """The spin-summed dm1 of the roots' weighted average."""
    nmo = state["h"].shape[0]
    return sum(
        w * caspt2.density(c, state["ncore"], state["nact"], nmo, state["nelecas"])
        for w, c in zip(state["weights"], state["cis"], strict=True)
    )


# --------------------------------------------------------------- references


def reference(case, mo, cis, energies, kind: str, limits) -> dict:
    """The oracle's reference dict at the orbitals `mo` and the roots
    `cis` (full layout), canonical over their weighted density, with the
    spec and the roots in block order."""
    mf, nc, na = case.mf, case.ncore, case.ncas
    weights = case.weights if kind in ("rasscf", "rasci") else [1.0]
    ref = {
        "h": mo.T @ mf.get_hcore() @ mo,
        "b": b_blocks(mf, mo),
        "mo": mo,
        "ci": numpy.asarray(cis[0]),
        "ncore": nc,
        "nact": na,
        "nfrozen": 0,
        "nelectron": case.mol.nelectron,
        "nelecas": tuple(case.nelec),
        "e_nuc": float(case.mol.energy_nuc()),
    }
    nmo = mo.shape[1]
    d = sum(
        w * caspt2.density(c, nc, na, nmo, case.nelec)
        for w, c in zip(weights, cis, strict=True)
    )
    ref = caspt2.canonical(ref, d)
    ref |= {
        "ras": list(case.spec["ras"]),
        "max_holes": int(limits[0]),
        "max_electrons": int(limits[1]),
    }
    space = rasci.RasSpace(
        na, tuple(case.nelec), ref["ras"], ref["max_holes"], ref["max_electrons"]
    )
    ref |= {
        "kind": kind,
        "weights": [float(w) for w in weights],
        "cis": [numpy.asarray(c) for c in cis],
        "cis_ras": [numpy.asarray(c).reshape(-1)[space.elements] for c in cis],
        "energies": [float(e) for e in energies],
    }
    return ref


def random_vector(case, mo, root: numpy.ndarray) -> tuple[numpy.ndarray, float]:
    """The root plus RANDOM_CI times a seeded random singlet of the RAS
    space, normalised, and its <c|H|c>."""
    space = case.solver().space(case.ncas, case.nelec)
    rng = numpy.random.default_rng(RANDOM_SEED)
    noise = space.mask(caspt2.random_singlet(root.shape, case.ncas, case.nelec, rng))
    c = root + caspt2.RANDOM_CI * noise / numpy.linalg.norm(noise)
    c /= numpy.linalg.norm(c)
    e_core, h1, eri = rasscf.active_integrals(case, case.casscf(), mo)
    h2e = direct_spin1.absorb_h1e(h1, eri, case.ncas, case.nelec, 0.5)
    sigma = rasci.sigma(space, h2e, c, case.ncas, case.nelec)
    return c, e_core + float(numpy.dot(c.reshape(-1), sigma.reshape(-1)))


def build(source: str, names) -> dict:
    """The states of `names`, every one built from `rasscf_reference`'s
    case `source`, by name."""
    spec = next(s for s in rasscf.CASES if s["name"] == source)
    case = rasscf.Case(spec, rasscf.molecule_module())
    limits = case.spec["max_holes"], case.spec["max_electrons"]
    kinds = {CASES[n][1]: n for n in names}
    out = {}
    if "rasci" in kinds:
        mo = case.mf.mo_coeff
        energies, cis = rasscf.roots_at(case, mo)
        out[source] = reference(case, mo, cis, energies, "rasci", limits)
        return out
    mo, g, relaxed, steps = rasscf.route(case)
    quantities = rasscf.guard(source, g, relaxed)
    energies, cis = rasscf.roots_at(case, mo)
    route = {
        "gradient_norm": quantities["gradient_norm"],
        "least_eigenvalue": quantities["least_eigenvalue"],
        "newton_steps": steps,
    }
    if "rasscf" in kinds:
        out[source] = reference(case, mo, cis, energies, "rasscf", limits)
        print(f"{source}: the route's guard {route}", flush=True)
    if "random" in kinds:
        c, e = random_vector(case, mo, cis[0])
        name = kinds["random"]
        out[name] = reference(case, mo, [c], [e], "random", limits)
    if "control" in kinds:
        free = case.solver(restricted=False)
        free.nroots = 1
        energies, casci = case.casci(free, mo)
        ras = case.spec["ras"]
        name = kinds["control"]
        out[name] = reference(
            case, mo, [casci.ci], energies, "control", (2 * ras[0], 2 * ras[2])
        )
    return out


def read(directory: pathlib.Path, source: str, names) -> dict:
    """The states of `names` from a written set's `h1`, `b`, `ci` and
    `ci_ras` (`--inputs`) rather than built: the spec, the electron count
    and E_nuc from `rasscf_reference`'s case `source`, each root's energy
    `caspt2_reference.pyscf_energy`'s over those integrals. The average's
    roots are the multistate case's `ci` (its single-state directory holds
    the first alone), its integrals its single-state case's (the
    multistate case's are in the frame canonical over the XMS Fock)."""
    spec = next(s for s in rasscf.CASES if s["name"] == source)
    case = rasscf.Case(spec, rasscf.molecule_module())
    ras = list(case.spec["ras"])
    out = {}
    for name in names:
        kind = CASES[name][1]
        roots = directory / (MULTI if name == AVERAGE else name)
        arrays = {k: numpy.load(directory / name / f"{k}.npy") for k in ("h1", "b")}
        arrays |= {k: numpy.load(roots / f"{k}.npy") for k in ("ci", "ci_ras")}
        many = arrays["ci"].ndim == 3
        cis = list(arrays["ci"]) if many else [arrays["ci"]]
        cis_ras = list(arrays["ci_ras"]) if many else [arrays["ci_ras"]]
        if kind == "control":
            limits = (2 * ras[0], 2 * ras[2])
        else:
            limits = (case.spec["max_holes"], case.spec["max_electrons"])
        ref = {
            "h": arrays["h1"],
            "b": arrays["b"],
            "mo": numpy.eye(arrays["h1"].shape[0]),
            "ci": cis[0],
            "ncore": case.ncore,
            "nact": case.ncas,
            "nfrozen": 0,
            "nelectron": case.mol.nelectron,
            "nelecas": tuple(case.nelec),
            "e_nuc": float(case.mol.energy_nuc()),
            "ras": ras,
            "max_holes": int(limits[0]),
            "max_electrons": int(limits[1]),
            "kind": kind,
            "weights": case.weights if kind in ("rasscf", "rasci") else [1.0],
            "cis": cis,
            "cis_ras": cis_ras,
        }
        assert len(ref["weights"]) == len(cis), f"{name}: the roots in {roots}"
        ref["energies"] = [caspt2.pyscf_energy(ref | {"ci": c}) for c in cis]
        out[name] = ref
    return out


# --------------------------------------------------------------- the cases


def dims(state: dict) -> dict:
    nc = state["ncore"] - state["nfrozen"]
    nv = state["h"].shape[0] - state["ncore"] - state["nact"]
    return {"c": nc, "a": state["nact"], "v": nv}


def space_record(state: dict) -> dict:
    return {
        "kind": state["kind"],
        "ras": list(state["ras"]),
        "max_holes": state["max_holes"],
        "max_electrons": state["max_electrons"],
        "subspaces": subspaces(state),
        "ncore": state["ncore"],
        "nfrozen": state["nfrozen"],
        "nact": state["nact"],
        "nelecas": list(state["nelecas"]),
        "nvirt": dims(state)["v"],
        "naux": int(state["b"].shape[0]),
        "weights": list(state["weights"]),
    }


def class_arrays(state: dict, result: dict, probes: dict) -> dict:
    """`caspt2_reference.case`'s per-class arrays of one pass."""
    d = dims(state)
    out = {}
    for k in caspt2.CLASSES:
        part, shape = result["slices"][k], result["labels"][k]
        out[f"rhs_{k}"] = result["v_raw"][part].reshape(shape)
        if 0 in shape:
            continue
        out[f"probe_{k}"] = probes[k]
        external = [x for x in caspt2.CLASSES[k][1] if x != "a"]
        if any(external.count(x) > d[x] for x in external):
            continue
        first, seen = [], {"c": 0, "v": 0}
        for x in external:
            first.append(seen[x])
            seen[x] += 1
        grid = numpy.arange(int(numpy.prod(shape))).reshape(shape)
        picked = grid[tuple(first)].ravel()
        for key, raw in (("metric", result["s_raw"]), ("h0", result["h_raw"])):
            out[f"{key}_{k}"] = raw[part][:, part][picked][:, picked].toarray()
    for (bra, ket), sigma in result["sigma"].items():
        if sigma.size and probes[ket].size:
            out[f"sigma_{bra}_{ket}"] = sigma
    return out


def single(name: str, state: dict) -> tuple[dict, dict]:
    """One state's arrays and manifest record: one oracle pass over F'."""
    rng = numpy.random.default_rng(caspt2.PROBE_SEED)
    probes = {
        k: rng.uniform(-1, 1, caspt2.label_shape(k, dims(state)))
        for k in caspt2.CLASSES
    }
    start = time.perf_counter()
    result = caspt2.oracle(
        state,
        probes=probes,
        fock_density=average_density(state),
        active_fock=primed(state),
    )
    seconds = time.perf_counter() - start
    sol = result["solutions"]
    record = space_record(state) | {
        "functions": result["counts"],
        "labels": {k: list(v) for k, v in result["labels"].items()},
        "e_ref": result["e_ref"],
        "e0": result["e0"],
        "shifts": caspt2.SHIFTS,
        "energies": {kind: caspt2.summary(s) for kind, s in sol.items()},
        "least_denominator": sol["none"]["least_denominator"],
        "checks": caspt2.state_checks(name, state, result),
        "seconds": seconds,
    }
    arrays = {
        "h1": state["h"],
        "b": state["b"],
        "ci": state["ci"],
        "ci_ras": numpy.asarray(state["cis_ras"][0]),
        "fock": result["fock"],
    } | class_arrays(state, result, probes)
    print(f"{name}: E2 {sol['none']['total']:.12f} in {seconds:.1f} s", flush=True)
    return arrays, record


def multistate(state: dict, forms: dict, kept=None) -> dict:
    """`caspt2_reference.multistate` over the state's roots, F_IJ (and so
    U) over the average's Fock with f_tu whole and every rotated state's
    H0 and E0 over its own Fock's F' (docs/caspt2.md, "The multistate
    forms"); `fock` per form each rotated state's F'; `kept` the oracle's."""
    cis, n = state["cis"], len(state["cis"])
    nc, na, nmo = state["ncore"], state["nact"], state["h"].shape[0]
    d = average_density(state)
    base = caspt2.canonical(state | {"ci": cis[0]}, d)
    model = caspt2.model_fock(base, cis)
    phi, u = numpy.linalg.eigh(model)
    u = caspt2.signed(u)
    gap = float(numpy.diff(phi).min())
    assert gap > 100 * caspt2.EPS * n * numpy.abs(phi).max(), f"F_IJ degenerate: {gap}"
    rotated = [sum(u[j, i] * cis[j] for j in range(n)) for i in range(n)]
    gammas = [caspt2.density(c, nc, na, nmo, state["nelecas"]) for c in rotated]
    h_diag = [caspt2.pyscf_energy(base | {"ci": c}) for c in rotated]
    hook = primed(state)
    # <I~|F'|I~>, XMS's E0 (U diagonalizes F_IJ over F, not over F').
    e0 = numpy.diag(caspt2.model_fock(base | {"fock": hook(base["fock"])}, rotated))
    out = {
        "model_fock": model,
        "rotation": u,
        "phi": phi,
        "h_diag": h_diag,
        "e0_rotated": e0,
        "base": base,
        "forms": {},
        "fock": {},
        "passes": [],
    }
    for name, (form, zeta) in forms.items():
        omega = None if form == "xms" else caspt2.dynamic_omega(zeta, h_diag)
        states, focks = [], []
        for i in range(n):
            if omega is None:
                d_i, ref_i = d, base | {"ci": rotated[i]}
            else:
                d_i = sum(omega[i, j] * gammas[j] for j in range(n))
                ref_i = caspt2.canonical(base | {"ci": rotated[i]}, d_i)
            focks.append(hook(caspt2.fock(base["h"], base["b"], d_i)))
            result = caspt2.oracle(
                ref_i,
                fock_density=d_i,
                others=tuple(rotated),
                active_fock=hook,
                kept=kept,
            )
            states.append(result)
            out["passes"].append((ref_i, result))
        out["fock"][name] = numpy.array(focks)
        out["forms"][name] = caspt2.assemble(states, omega, zeta, u)
    return out


def multi(state: dict) -> tuple[dict, dict]:
    """The multistate case's arrays and manifest record, its gates
    asserted."""
    start = time.perf_counter()
    result = multistate(state, FORMS | ZETA0)
    seconds = time.perf_counter() - start
    checks = {}
    for k, (ref_i, res) in enumerate(result["passes"]):
        for key, miss in caspt2.state_checks(f"{MULTI} pass {k}", ref_i, res).items():
            if key != "zero_shift_bitwise":
                checks[key] = max(checks.get(key, 0.0), miss)
    checks["zero_shift_bitwise"] = True
    xms, u, n = result["forms"]["xms"], result["rotation"], len(state["cis"])
    checks["reference_block"] = float(
        numpy.abs(
            numpy.array(xms["h_ref"]) - u.T @ numpy.diag(state["energies"]) @ u
        ).max()
    )
    checks["xms_e0"] = float(numpy.abs(xms["e0"] - result["e0_rotated"]).max())
    checks["xdw_zeta0"] = caspt2.heff_miss(result["forms"].pop("xdw0"), xms)
    result["fock"].pop("xdw0")
    # RMS is XDW's zeta -> infinity: past 800 / (least gap)^2 every
    # off-diagonal exp underflows to 0, so omega is the identity exactly.
    h = numpy.asarray(result["h_diag"])
    gaps = (h[:, None] - h[None, :])[~numpy.eye(n, dtype=bool)] ** 2
    omega = caspt2.dynamic_omega(800.0 / gaps.min(), h)
    checks["rms_limit"] = float(numpy.abs(omega - numpy.eye(n)).max())
    assert checks["reference_block"] < caspt2.REFERENCE, f"{MULTI}: {checks}"
    assert checks["xms_e0"] < caspt2.E0, f"{MULTI}: {checks}"
    assert checks["xdw_zeta0"] < caspt2.XDW_XMS, f"{MULTI}: {checks}"
    assert checks["rms_limit"] == 0.0, f"{MULTI}: {checks}"
    record = space_record(state) | {
        "nroots": n,
        "casscf_energies": [float(e) for e in state["energies"]],
        "rotation_fock": "whole",
        "shifts": caspt2.SHIFTS,
        "model_fock": result["model_fock"].tolist(),
        "rotation": u.tolist(),
        "model_fock_eigenvalues": result["phi"].tolist(),
        "h_rotated_diagonal": [float(x) for x in result["h_diag"]],
        "forms": result["forms"],
        "checks": checks,
        "seconds": seconds,
    }
    # Every array in the frame the XMS Fock's canonical core and virtuals
    # give (`fock_<form>`'s), as caspt2_reference.multi_case writes them.
    base = result["base"]
    arrays = {
        "h1": base["h"],
        "b": base["b"],
        "ci": numpy.array(state["cis"]),
        "ci_ras": numpy.array(state["cis_ras"]),
    } | {f"fock_{form}": focks for form, focks in result["fock"].items()}
    energies = xms["shifts"]["none"]["energies"]
    print(f"{MULTI}: XMS {energies} in {seconds:.1f} s; {checks}", flush=True)
    return arrays, record


def group(
    source: str, names: list[str], inputs: pathlib.Path | None
) -> list[tuple[str, dict, dict]]:
    """Every case of `names` from `source`, built, or read from `inputs`
    when given: (name, arrays, record)."""
    start = time.perf_counter()
    wanted = [n for n in CASES if CASES[n][0] == source and n in names]
    if MULTI in names and source == CASES[AVERAGE][0] and AVERAGE not in wanted:
        wanted.append(AVERAGE)
    if inputs is None:
        states = build(source, wanted)
    else:
        states = read(inputs, source, wanted)
    seconds = time.perf_counter() - start
    print(f"{source}: {wanted} in {seconds:.1f} s", flush=True)
    out = []
    for name in CASES:
        if name in names and name in states:
            out.append((name, *single(name, states[name])))
    if MULTI in names and AVERAGE in states:
        out.append((MULTI, *multi(states[AVERAGE])))
    return out


# --------------------------------------------------------------- files


def manifest_of(records: dict, command: str) -> dict:
    return {
        "description": "RASPT2 references for fb_mcscf::caspt2 over a RAS "
        "reference: the determinant-space oracle of tools/emit/caspt2_reference.py "
        "at H0 over F' (f_tu zeroed between RAS subspaces), the internal space "
        "omitted; per case the directory of .npy arrays in caspt2_cases.json's "
        "layout (caspt2_multistate.json's for the multistate case) with ci_ras, "
        "the roots in block order, beside ci, and here its spec, energies "
        "(hartree) and gates",
        "provenance": caspt2.provenance() | {"command": command},
        "classes": {
            k: {"molcas": v[0], "labels": v[1]} for k, v in caspt2.CLASSES.items()
        },
        "couplings": {k: [list(p) for p in v] for k, v in caspt2.COUPLINGS.items()},
        "forms": {k: {"form": f, "zeta": z} for k, (f, z) in FORMS.items()},
        "seeds": {
            "probe": caspt2.PROBE_SEED,
            "random": RANDOM_SEED,
        },
        "tolerances": caspt2.STATE_BARS
        | {
            "reference_block": caspt2.REFERENCE,
            "xms_e0": caspt2.E0,
            "xdw_zeta0": caspt2.XDW_XMS,
            "rms_limit": 0.0,
        },
        "cases": records,
    }


def numbers(x, path=""):
    """Every float of a JSON tree, by path (timings left out)."""
    if isinstance(x, dict):
        for k, v in x.items():
            if k not in ("seconds", "provenance"):
                yield from numbers(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from numbers(v, f"{path}/{i}")
    elif isinstance(x, float):
        yield path, x


def compare(a: pathlib.Path, b: pathlib.Path) -> dict:
    """The largest difference of every array and manifest number of the
    cases both directories hold."""
    ours = json.loads((a / MANIFEST_FILE).read_text())["cases"]
    theirs = json.loads((b / MANIFEST_FILE).read_text())["cases"]
    both = [k for k in ours if k in theirs]
    arrays = 0.0
    for name in both:
        for path in sorted((a / name).glob("*.npy")):
            other = numpy.load(b / name / path.name)
            miss = numpy.abs(numpy.load(path) - other).max(initial=0)
            arrays = max(arrays, float(miss))
    x = dict(numbers({k: ours[k] for k in both}))
    y = dict(numbers({k: theirs[k] for k in both}))
    assert x.keys() == y.keys(), "the manifests' keys differ"
    return {
        "cases": both,
        "arrays": arrays,
        "manifest": max(abs(x[k] - y[k]) for k in x),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=DATA, help="directory")
    parser.add_argument("--only", choices=[*CASES, MULTI])
    parser.add_argument("--jobs", type=int, default=4, help="processes")
    parser.add_argument(
        "--inputs",
        type=pathlib.Path,
        help="read each reference's h1, b and ci from this set, not build it",
    )
    parser.add_argument("--compare", type=pathlib.Path)
    args = parser.parse_args()
    if args.only is not None:
        if args.out.resolve() == DATA.resolve():
            raise SystemExit("one case alone: pass --out, not the reference")
    elif os.environ.get("OMP_NUM_THREADS") != "1":
        raise SystemExit("the whole set is one thread a process: OMP_NUM_THREADS=1")
    names = [args.only] if args.only else [*CASES, MULTI]
    sources = list(dict.fromkeys(CASES[AVERAGE if n == MULTI else n][0] for n in names))
    start = time.perf_counter()
    context = multiprocessing.get_context("fork")
    workers = max(1, min(args.jobs, len(sources)))
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=context) as pool:
        jobs = [pool.submit(group, s, names, args.inputs) for s in sources]
        done = [job.result() for job in jobs]
    results = {name: (arrays, record) for part in done for name, arrays, record in part}
    args.out.mkdir(parents=True, exist_ok=True)
    records = {}
    for name in names:
        arrays, records[name] = results[name]
        caspt2.write_case(args.out, name, arrays)
    command = COMMAND
    if args.inputs is not None:
        inputs = args.inputs.resolve()
        shown = inputs.relative_to(ROOT) if inputs.is_relative_to(ROOT) else inputs
        command += f" --inputs {shown}"
    caspt2.write_manifest(args.out / MANIFEST_FILE, manifest_of(records, command))
    print(f"wrote {args.out} in {time.perf_counter() - start:.0f} s", flush=True)
    if args.compare is not None:
        misses = compare(args.out, args.compare)
        print(f"against {args.compare}: {misses}", flush=True)
        assert max(misses["arrays"], misses["manifest"]) <= DETERMINISM, misses


if __name__ == "__main__":
    main()
