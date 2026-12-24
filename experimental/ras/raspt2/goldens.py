#!/usr/bin/env python3
"""The port's RASPT2 goldens: the oracle's RAS cases at the chosen H0, in
`mcscf/gpu/tests/data/caspt2/`'s array layout.

Moved into the tree (#5698): the arrays are
`mcscf/gpu/tests/data/caspt2/raspt2/`, their generator
`tools/emit/raspt2_reference.py`. This module stays for
`experimental/ras/hexs/goldens.py`, which imports its helpers.

The chosen H0 is the verdict's (`README.md`, "The verdict"): OpenMolcas's,
f_tu zeroed between RAS subspaces (`oracle.py`'s `"block"`), the internal
space omitted. Each single-state case is one `oracle.oracle(state,
"block", probes=..., fock_density=d)` pass, d the roots' weighted density
as `oracle.py`'s own pass takes it, so its energies are
`results/oracle/<case>.json`'s `fock.block` ones to the bit; `main`
asserts that. The arrays are `caspt2_reference.case`'s, laid out the same
way (`mcscf/gpu/tests/data/README.md`, "`caspt2/`", "Files"), with the
RAS spec and the block-order vector beside them:

- `h1`, `b`, `ci` (PySCF's string order, zero outside the RAS space),
  `fock` (H0's: the block-diagonal one), and per class `rhs_<class>`,
  `probe_<class>` (seed `caspt2_reference.PROBE_SEED`), `metric_<class>`
  and `h0_<class>` at the first external tuple of distinct indices, and
  `sigma_<P>_<Q>` for each coupled pair both ways;
- `ci_ras`: the same vector in block order (`docs/rasscf.md`, "The
  space"), as `[rasscf]` writes it.

The multistate case `nh3_str2_631g_ras121_sa2_xms` is XMS over the
two-root average, H0 and E0 over the block Fock and F_IJ (and so U) over
the whole one, OpenMolcas's order (`outside.py`'s `_model_fock` wrap;
`results/outside/table.json`): `h1`, `b`, `ci` (n_roots x n_alpha x
n_beta), `ci_ras` (n_roots x the space), `fock_xms` (each rotated state's
H0 Fock), as `caspt2_multistate.json`'s cases.

`goldens.json` is the manifest: per case its space and spec, each class's
function count and label shape, E_ref, E0, every energy at each shift
(`caspt2_reference.summary`), the least |D| per class, the gates; for the
multistate case `caspt2_reference.assemble`'s record. Run from the
repository root:

    OMP_NUM_THREADS=1 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m raspt2.goldens \\
        [--out <dir>] [--compare <dir>]

**Serial, one thread**: `results/oracle/` was written so, and at two
threads the coupled solve's reductions reorder (the average's total moved
5.6e-17), so `main` refuses any other OMP_NUM_THREADS.

`--out` writes elsewhere (the determinism check); `--compare <dir>` then
reports the largest difference of every array and energy against `<dir>`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy

from raspt2 import multistate, oracle, outside, states

caspt2 = states.caspt2

RESULTS = states.HERE / "results" / "goldens"
ORACLE = states.HERE / "results" / "oracle"
MANIFEST = "goldens.json"
# A rerun of this one serial script against the committed files.
DETERMINISM = 1e-12
# The verdict's H0, and the cases: every oracle case, the control among
# them (one subspace, so its block Fock is its whole one).
ACTIVE_FOCK = "block"
SINGLE = (
    "nh3_str2_631g_ras121",
    "nh3_str2_631g_ras121_sa2",
    "nh3_cation_631g_ras112",
    "h2o_631g_ras222",
    "nh3_str2_631g_ras121_random",
    "nh3_str2_631g_cas44",
)
AVERAGE = "nh3_str2_631g_ras121_sa2"
MULTI = f"{AVERAGE}_xms"
COMMAND = (
    "OMP_NUM_THREADS=1 PYTHONPATH=experimental/ras uv run --frozen --group tools "
    "python -m raspt2.goldens"
)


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
        "subspaces": oracle.subspaces(state),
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


def single(name: str) -> tuple[dict, dict]:
    """One state's arrays and manifest record at the chosen H0."""
    state = states.load(name)
    rng = numpy.random.default_rng(caspt2.PROBE_SEED)
    probes = {
        k: rng.uniform(-1, 1, caspt2.label_shape(k, dims(state)))
        for k in caspt2.CLASSES
    }
    start = time.perf_counter()
    result = oracle.oracle(
        state, ACTIVE_FOCK, probes=probes, fock_density=oracle.average_density(state)
    )
    seconds = time.perf_counter() - start
    sol = result["solutions"]
    committed = json.loads((ORACLE / f"{name}.json").read_text())["fock"][ACTIVE_FOCK]
    against = {
        kind: abs(sol[kind]["total"] - committed["solutions"][kind]["total"])
        for kind in sol
    }
    # The total (IPEA 0, no shift) to the bit; the shifted and IPEA solves
    # within the determinism bar (IPEA's was one ulp off on ras121).
    assert against["none"] == 0.0, f"{name}: off results/oracle {against}"
    assert max(against.values()) < DETERMINISM, f"{name}: off results/oracle {against}"
    record = space_record(state) | {
        "active_fock": ACTIVE_FOCK,
        "functions": result["counts"],
        "labels": {k: list(v) for k, v in result["labels"].items()},
        "e_ref": result["e_ref"],
        "e0": result["e0"],
        "shifts": caspt2.SHIFTS,
        "energies": {kind: caspt2.summary(s) for kind, s in sol.items()},
        "least_denominator": sol["none"]["least_denominator"],
        "checks": oracle.checks(state, result),
        "oracle_total_miss": against,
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


def multi() -> tuple[dict, dict]:
    """XMS over the average: H0 block, F_IJ whole (OpenMolcas's order)."""
    state = states.load(AVERAGE)
    start = time.perf_counter()
    with outside._model_fock(state, "whole"):
        result = multistate.multistate(
            state, ACTIVE_FOCK, forms={"xms": multistate.FORMS["xms"]}
        )
    seconds = time.perf_counter() - start
    checks = {}
    for _, res in result["passes"]:
        for key, miss in res["checks"].items():
            if key != "zero_shift_bitwise":
                checks[key] = max(checks.get(key, 0.0), miss)
    checks["zero_shift_bitwise"] = all(
        res["checks"]["zero_shift_bitwise"] for _, res in result["passes"]
    )
    record = space_record(state) | {
        "active_fock": ACTIVE_FOCK,
        "rotation_fock": "whole",
        "roots": [float(e) for e in state["energies"]],
        "shifts": caspt2.SHIFTS,
        "model_fock": result["model_fock"].tolist(),
        "rotation": result["rotation"].tolist(),
        "model_fock_eigenvalues": result["phi"].tolist(),
        "h_rotated_diagonal": [float(x) for x in result["h_diag"]],
        "forms": result["forms"],
        "checks": checks,
        "seconds": seconds,
    }
    arrays = {
        "h1": state["h"],
        "b": state["b"],
        "ci": numpy.array(state["cis"]),
        "ci_ras": numpy.array(state["cis_ras"]),
        "fock_xms": result["fock"]["xms"],
    }
    energies = result["forms"]["xms"]["shifts"]["none"]["energies"]
    print(f"{MULTI}: XMS {energies} in {seconds:.1f} s", flush=True)
    return arrays, record


def write(out: pathlib.Path) -> None:
    manifest = {
        "description": "RASPT2 goldens for the port: the determinant-space "
        "oracle (tools/emit/caspt2_reference.py through experimental/ras/"
        "raspt2/oracle.py) at the verdict's H0, f_tu zeroed between RAS subspaces, "
        "the internal space omitted; per case the directory of .npy arrays "
        "in mcscf/gpu/tests/data/caspt2/'s layout (and ci_ras, the block-order "
        "vector), and here its spec, energies (hartree) and gates",
        "provenance": caspt2.provenance() | {"command": COMMAND},
        "classes": {
            k: {"molcas": v[0], "labels": v[1]} for k, v in caspt2.CLASSES.items()
        },
        "couplings": {k: [list(p) for p in v] for k, v in caspt2.COUPLINGS.items()},
        "seeds": {"probe": caspt2.PROBE_SEED},
        "active_fock": ACTIVE_FOCK,
        "cases": {},
    }
    for name in SINGLE:
        arrays, record = single(name)
        caspt2.write_case(out, name, arrays)
        manifest["cases"][name] = record
    arrays, record = multi()
    caspt2.write_case(out, MULTI, arrays)
    manifest["cases"][MULTI] = record
    caspt2.write_manifest(out / MANIFEST, manifest)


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
    """The largest difference of every array and manifest number."""
    arrays = 0.0
    for path in sorted(a.glob("*/*.npy")):
        other = numpy.load(b / path.relative_to(a))
        arrays = max(arrays, float(numpy.abs(numpy.load(path) - other).max(initial=0)))
    ours = dict(numbers(json.loads((a / MANIFEST).read_text())))
    theirs = dict(numbers(json.loads((b / MANIFEST).read_text())))
    assert ours.keys() == theirs.keys(), "the manifests' keys differ"
    manifest = max(abs(ours[k] - theirs[k]) for k in ours)
    return {"arrays": arrays, "manifest": manifest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=RESULTS)
    parser.add_argument("--compare", type=pathlib.Path)
    args = parser.parse_args()
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise SystemExit("goldens.py is one serial script: set OMP_NUM_THREADS=1")
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    write(args.out)
    print(f"wrote {args.out} in {time.perf_counter() - start:.0f} s", flush=True)
    if args.compare is not None:
        misses = compare(args.out, args.compare)
        print(f"against {args.compare}: {misses}", flush=True)
        assert max(misses.values()) <= DETERMINISM, f"not reproduced: {misses}"


if __name__ == "__main__":
    main()
