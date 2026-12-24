#!/usr/bin/env python3
"""The port's HEXS goldens (#5784), in `mcscf/gpu/tests/data/`'s array
layout: one directory a case, one manifest.

The choices are the verdict's (`README.md`, "The verdict"): the 1s held in
every RASSCF, and RASPT2 with the active Fock block-diagonal, the internal
space omitted and the core-refilling functions projected out (`pt2.py`'s
`"project"`). Per molecule, `<m>` being `h2o_631g_hexs114` or
`nh3_str2_631g_hexs114`:

- **the references** `<m>_ground`, `<m>`, `<m>_ss`, `<m>_sa4` and water's
  `<m>_dexs`: `h1` and `b` in the MO basis, `mo`, `ci` (n_roots x n_alpha
  x n_beta, PySCF's string order, zero outside the space) and `ci_ras`
  (n_roots x the space, block order: `docs/rasscf.md`, "The space", the
  blocks under `min_holes` left out);
- **RASPT2** `<reference>_pt2` over `_ground`, `_ss` and `_sa4`, each root
  alone over its own Fock: every root's energies are in the manifest, and
  for one root (`arrays_root`) `raspt2/goldens.py`'s arrays: `h1`, `b`,
  `ci`, `ci_ras`, `fock` and per class `rhs_`, `probe_`, `metric_` and
  `h0_`, and `sigma_<P>_<Q>` per coupled pair both ways. A struck label's
  row is zero in each. The ground partner has no lower limit, so it has
  no directory of them, `raspt2`'s being that check;
- **XMS** `<m>_sa4_xms`: `raspt2/goldens.py`'s multistate arrays, `h1`,
  `b`, `ci`, `ci_ras` and `fock_xms`;
- **the dipoles** `<m>_dipoles`, from `<m>_ground`'s root to `<m>`'s four,
  one set of orbitals: `trans_dm1` (4 x n_act x n_act, <0|E_pq|J>),
  `overlap` (4) and `dipole` (4 x 3, the core and nuclear part in it),
  about the origin the manifest gives.

`goldens.json` holds each case's spec, energies and gates. Every energy
that has a source in `results/` is compared with it, and `main` fails
where one is not the same number (`source_miss`): `results/pt2/` for the
references and RASPT2, `results/rasscf/` for the minima,
`results/multistate/` for XMS and `results/dipoles/`. Run from the
repository root:

    OMP_NUM_THREADS=1 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m hexs.goldens \\
        [--out <dir>] [--compare <dir>]

It is serial and refuses any other OMP_NUM_THREADS, as
`raspt2/goldens.py` is and for its reason. `--out` writes elsewhere;
`--compare <dir>` then reports the largest difference of every array and
number against `<dir>` and fails above 1e-12.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy
from raspt2 import goldens as ras_goldens
from raspt2 import multistate as ras_multistate
from raspt2 import oracle

from hexs import dipoles, multistate, pt2, rdm, states

caspt2 = pt2.caspt2

RESULTS = states.HERE / "results"
OUT = RESULTS / "goldens"
MANIFEST = ras_goldens.MANIFEST
DETERMINISM = ras_goldens.DETERMINISM
VARIANT = "project"
REFERENCES = tuple(n for n in states.CASES if not n.endswith("_cas"))
# The root whose class arrays are written, None where none are. Root 1 of
# an average: not at its own minimum, so f_ia is not zero there.
PT2 = {"_ground": None, "_ss": 0, "_sa4": 1}
# Per class, whether a function refills RAS1 at a root of one hole count,
# from its active labels' being in RAS1 (`note/design.md`, "The classes"):
# the labels it creates into outnumber those it annihilates from.
STRUCK = {
    "Sr": lambda t, u, v: u > t + v,
    "Si": lambda t, u, v: t + u > v,
    "Sijr": lambda t: t > 0,
    "Sij": lambda t, u: t + u > 0,
    "Sir": lambda t, u: t > u,
}
COMMAND = (
    "OMP_NUM_THREADS=1 PYTHONPATH=experimental/ras uv run --frozen --group tools "
    "python -m hexs.goldens"
)


def source(kind: str, name: str) -> dict:
    return json.loads((RESULTS / kind / f"{name}.json").read_text())


def largest(ours, theirs) -> float:
    """The largest difference of two lists of numbers."""
    return float(numpy.abs(numpy.subtract(ours, theirs)).max())


def space_record(state: dict) -> dict:
    return ras_goldens.space_record(state) | {
        "min_holes": state["min_holes"],
        "determinants": int(state["elements"].size),
    }


def reference(name: str) -> tuple[dict, dict]:
    """A reference's arrays and record, its energies' sources checked."""
    state = states.load(name)
    miss = {
        "pt2": largest(
            state["energies"], [r["energy"] for r in source("pt2", name)["roots"]]
        )
    }
    for suffix in states.EXCITED:
        if name.endswith(suffix):
            row = source("rasscf", f"{name.removesuffix(suffix)}_held{suffix}")
            miss["rasscf"] = largest(state["energies"], row["roots"])
    arrays = {
        "h1": state["h"],
        "b": state["b"],
        "mo": state["mo"],
        "ci": numpy.array(state["cis"]),
        "ci_ras": numpy.array(state["cis_ras"]),
    }
    record = space_record(state) | {
        "active": states.ACTIVE,
        "held": "the 1s, every pair of active orbital 0",
        "energies": state["energies"],
        "e_nuc": state["e_nuc"],
        "checks": state["checks"],
        "source_miss": miss,
    }
    if state["kind"] != "rasscf":
        del record["held"]
    return arrays, record


def struck(state: dict, result: dict) -> dict:
    """Per class, the labels `STRUCK` takes out over a state's root, every
    one of them a function the projector left nothing of."""
    diagonal, out = result["s_raw"].diagonal(), {}
    for c, part in result["slices"].items():
        out[c] = 0
        if c in STRUCK and state["min_holes"]:
            shape = result["labels"][c]
            n = caspt2.CLASSES[c][1].count("a")
            labels = numpy.indices(shape)[len(shape) - n :]
            gone = STRUCK[c](*(1 * (x < state["ras"][0]) for x in labels))
            assert not diagonal[part][gone.ravel()].any(), f"{c}: a struck label left"
            out[c] = int(gone.sum())
    return out


def raspt2(name: str, arrays_root: int | None) -> tuple[dict, dict]:
    """RASPT2 of each root of `name`, and one root's class arrays."""
    state, roots, arrays = states.load(name), [], {}
    committed = source("pt2", name)["roots"]
    for k in range(len(state["cis"])):
        one = pt2.root(state, k)
        rng = numpy.random.default_rng(caspt2.PROBE_SEED)
        probes = {
            c: rng.uniform(-1, 1, caspt2.label_shape(c, ras_goldens.dims(one)))
            for c in caspt2.CLASSES
        }
        start = time.perf_counter()
        result = pt2.pt2(one, VARIANT, probes=probes)
        seconds, solutions = time.perf_counter() - start, result["solutions"]
        theirs = committed[k]["variants"][VARIANT]["solutions"]
        roots.append(
            {
                "root": k,
                "energy": state["energies"][k],
                "functions": result["counts"],
                "struck": struck(one, result),
                "labels": {c: list(v) for c, v in result["labels"].items()},
                "e_ref": result["e_ref"],
                "e0": result["e0"],
                "energies": {s: caspt2.summary(x) for s, x in solutions.items()},
                "least_denominator": solutions["none"]["least_denominator"],
                "checks": oracle.checks(one, result),
                "source_miss": {
                    s: largest(
                        [x["total"], x["corrected"]],
                        [theirs[s]["total"], theirs[s]["corrected"]],
                    )
                    for s, x in solutions.items()
                },
                "seconds": seconds,
            }
        )
        if k == arrays_root:
            arrays = {
                "h1": one["h"],
                "b": one["b"],
                "ci": one["ci"],
                "ci_ras": numpy.asarray(one["cis_ras"][0]),
                "fock": result["fock"],
            } | ras_goldens.class_arrays(one, result, probes)
        print(
            f"{name} root {k}: E2 {solutions['none']['total']:.12f} in {seconds:.1f} s",
            flush=True,
        )
    return arrays, space_record(state) | {
        "active_fock": pt2.ACTIVE_FOCK,
        "variant": VARIANT,
        "fock_density": "the root's own",
        "arrays_root": arrays_root,
        "roots": roots,
    }


def xms(name: str) -> tuple[dict, dict]:
    """XMS over an average's roots."""
    state = states.load(name)
    start = time.perf_counter()
    result = multistate.multistate(state, VARIANT)
    seconds = time.perf_counter() - start
    form = result["forms"]["xms"]
    theirs = source("multistate", name)["variants"][VARIANT]["forms"]["xms"]["shifts"]
    record = space_record(state) | {
        "active_fock": pt2.ACTIVE_FOCK,
        "variant": VARIANT,
        "energies": state["energies"],
        "model_fock": result["model_fock"].tolist(),
        "rotation": result["rotation"].tolist(),
        "model_fock_eigenvalues": result["phi"].tolist(),
        "xms": form,
        "checks": ras_multistate.pass_checks(result),
        "source_miss": {
            s: largest(form["shifts"][s]["energies"], x["energies"])
            for s, x in theirs.items()
        },
        "seconds": seconds,
    }
    arrays = {
        "h1": state["h"],
        "b": state["b"],
        "ci": numpy.array(state["cis"]),
        "ci_ras": numpy.array(state["cis_ras"]),
        "fock_xms": result["fock"]["xms"],
    }
    print(
        f"{name}: XMS {form['shifts']['none']['energies']} in {seconds:.1f} s",
        flush=True,
    )
    return arrays, record


def sticks(name: str) -> tuple[dict, dict]:
    """The transition dipoles from the ground partner to a case's roots."""
    ground, roots = states.load(f"{name}_ground"), states.load(name)
    rows, theirs = dipoles.spectrum(ground, roots), source("dipoles", name)
    left, right = rdm.Space.of(ground), rdm.Space.of(roots)
    b = ground["cis_ras"][0]
    arrays = {
        "trans_dm1": numpy.array(
            [right.trans_rdms(b, c, (0, 0), bra=left)["dm1"] for c in roots["cis_ras"]]
        ),
        "overlap": numpy.array([r["overlap"] for r in rows]),
        "dipole": numpy.array([r["mu"] for r in rows]),
    }
    record = {
        "ground": ground["name"],
        "roots": roots["name"],
        "origin": theirs["origin"],
        "sticks": rows,
        "source_miss": {
            k: largest([r[k] for r in rows], [r[k] for r in theirs["sticks"]])
            for k in ("overlap", "excitation", "mu", "oscillator_strength")
        },
    }
    return arrays, record


def cases():
    """Each case's name and what makes it."""
    for name in REFERENCES:
        yield name, reference, (name,)
        for suffix, k in PT2.items():
            if name.endswith(suffix):
                yield f"{name}_pt2", raspt2, (name, k)
    for name in states.MOLECULES:
        yield f"{name}_sa4_xms", xms, (f"{name}_sa4",)
        yield f"{name}_dipoles", sticks, (name,)


def source_misses(x, path="") -> dict:
    """Every `source_miss` of the manifest, by path."""
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "source_miss":
                out |= {f"{path}/{s}": m for s, m in v.items()}
            else:
                out |= source_misses(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out |= source_misses(v, f"{path}/{i}")
    return out


def write(out: pathlib.Path) -> None:
    manifest = {
        "description": "HEXS goldens for the port, by experimental/ras/hexs/"
        "goldens.py at the verdict's choices: per case the directory of .npy "
        "arrays in mcscf/gpu/tests/data/'s layout, and here its spec, energies "
        "(hartree), gates and its energies' miss from their results/ source",
        "provenance": caspt2.provenance() | {"command": COMMAND},
        "classes": {
            k: {"molcas": v[0], "labels": v[1]} for k, v in caspt2.CLASSES.items()
        },
        "couplings": {k: [list(p) for p in v] for k, v in caspt2.COUPLINGS.items()},
        "seeds": {"probe": caspt2.PROBE_SEED},
        "shifts": caspt2.SHIFTS,
        "cases": {},
    }
    for name, make, args in cases():
        arrays, record = make(*args)
        if arrays:
            caspt2.write_case(out, name, arrays)
        manifest["cases"][name] = record
    caspt2.write_manifest(out / MANIFEST, manifest)
    off = {k: m for k, m in source_misses(manifest["cases"]).items() if m != 0.0}
    assert not off, f"not the results/ numbers: {off}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    parser.add_argument("--compare", type=pathlib.Path)
    args = parser.parse_args()
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise SystemExit("goldens.py is one serial script: set OMP_NUM_THREADS=1")
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    write(args.out)
    print(f"wrote {args.out} in {time.perf_counter() - start:.0f} s", flush=True)
    if args.compare is not None:
        misses = ras_goldens.compare(args.out, args.compare)
        print(f"against {args.compare}: {misses}", flush=True)
        assert max(misses.values()) <= DETERMINISM, f"not reproduced: {misses}"


if __name__ == "__main__":
    main()
