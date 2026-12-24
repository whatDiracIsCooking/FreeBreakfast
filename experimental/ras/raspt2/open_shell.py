#!/usr/bin/env python3
"""RASPT2 of an open-shell RAS reference: the ammonia cation's doublet.

The state is `states.py`'s `nh3_cation_631g_ras112`, the DF-RASSCF
doublet over DF-ROHF, [1, 1, 2] at one hole and one electron, N_alpha = 2,
N_beta = 1 (M_S = S = 1/2). The PT2 is `oracle.py`'s, which is
`caspt2_reference.oracle` as it stands: its `Space` takes N_alpha !=
N_beta, the classes are spin-free and the Fock is the spin-summed dm1's
(docs/caspt2.md, "Open shells"), with the active block `"whole"` or
`"block"`, at no shift, the real and imaginary shifts and IPEA
(`caspt2_reference.SHIFTS`).

What the open shell adds over the closed-shell cases is the block layout
at N_alpha != N_beta: the alpha and beta string classes differ
(docs/rasscf.md, "The space"), so the embed map is not symmetric in the
two spins. `layout(state)` records the classes and blocks, and
`embedding(state)` checks the map on the doublet: <S^2> of the embedded
vector, its weight outside the space, and block order -> embedded ->
block order.

- `pt2(state, active_fock)` is one oracle pass on any state dict (this
  doublet, `control(state)`'s, or another reference over the same
  shape): E_ref, E0, and per shift E2 and E_ref + E2, with the pass's gate
  numbers (`oracle.checks`).
- `control(state)` is the doublet at limits that do not bind over the
  same orbitals: the CAS(3, 4) doublet built by `states.reference` from
  `rasscf_reference.Case`'s unrestricted solver at `state["mo"]`, as
  `states.build` builds the singlet's control.
- `case()` writes `results/open_shell/nh3_cation_631g_ras112.json`: the
  layout and embedding numbers, per Fock the pass, a seeded rotation
  within each RAS subspace (`oracle.rotation`, the CI carried; only RAS3
  has two orbitals), and the control's pass against
  `caspt2_reference.oracle` called directly on that vector.

Run from the repository root:

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m raspt2.open_shell
"""

from __future__ import annotations

import json
import time

import numpy
from pyscf.fci import spin_op

from raspt2 import oracle, states

caspt2 = states.caspt2
rasscf = states.rasscf

CASE = "nh3_cation_631g_ras112"
RESULTS = states.HERE / "results" / "open_shell"
# The solutions whose totals are reported, the oracle's keys.
KINDS = ("none", "real", "imaginary", "ipea")


def layout(state: dict) -> dict:
    """The space's string classes per spin, each [holes, electrons,
    first, count], its blocks [first, alpha class, beta class] and its
    dimension against the full sector's."""
    space = states.space(state)
    return {
        "nelecas": list(state["nelecas"]),
        "alpha_classes": space.alpha.classes,
        "beta_classes": space.beta.classes,
        "blocks": space.blocks,
        "dimension": space.dimension,
        "sector": int(numpy.prod(space.shape)),
    }


def embedding(state: dict) -> dict:
    """The embedded root's <S^2> and S(S+1), its weight outside the
    space, and the largest miss of block order -> embedded -> block order
    and of the cached full-layout root against the embedded block-order
    one."""
    x = numpy.asarray(state["cis_ras"][0])
    c = states.embed(state, x)
    s2, _ = spin_op.spin_square0(c, state["nact"], state["nelecas"])
    return {
        "s2": float(s2),
        "s2_exact": caspt2.nelec_spin(state["nelecas"]),
        "weight_outside": float(numpy.linalg.norm(oracle.outside(state, c)) ** 2),
        "round_trip": float(numpy.abs(states.extract(state, c) - x).max()),
        "cached_root": float(numpy.abs(c - state["ci"]).max()),
    }


def pt2(state: dict, active_fock: str = "whole") -> dict:
    """One oracle pass on `state` at its `ci`, H0's Fock that of the
    roots' average density with its active block `active_fock`'s: E_ref,
    E0, per shift (KINDS) E2 and E_ref + E2, the gate numbers, and the
    pass's raw `result`."""
    result = oracle.oracle(
        state, active_fock, fock_density=oracle.average_density(state)
    )
    e2 = {kind: result["solutions"][kind]["total"] for kind in KINDS}
    return {
        "e_ref": result["e_ref"],
        "e0": result["e0"],
        "e2": e2,
        "total": {kind: result["e_ref"] + e for kind, e in e2.items()},
        "checks": oracle.checks(state, result),
        "result": result,
    }


def control(state: dict) -> dict:
    """`state`'s orbitals at limits that do not bind (2 n1 holes, 2 n3
    electrons): the lowest root of the sector's spin over the whole CAS,
    by `rasscf_reference.Case`'s unrestricted solver, as `states.build`
    builds a control; its `checks` hold PySCF's DF-CASCI energy over the
    same orbitals."""
    source = states.CASES[state["name"]][0]
    spec = next(s for s in rasscf.CASES if s["name"] == source)
    case = rasscf.Case(spec, rasscf.molecule_module())
    free = case.solver(restricted=False)
    free.nroots = 1
    energies, casci = case.casci(free, state["mo"])
    ras = state["ras"]
    out = states.reference(
        case, state["mo"], [casci.ci], energies, "control", (2 * ras[0], 2 * ras[2])
    )
    out["name"] = f"{state['name']}_cas"
    out["checks"] = {"pyscf_casci": states.pyscf_casci(case, state["mo"])}
    return out


def record(run: dict) -> dict:
    """A `pt2` pass for the JSON: its numbers, each solution's summary
    and least |denominator|, without the raw result."""
    out = {k: v for k, v in run.items() if k != "result"}
    out["solutions"] = {
        kind: caspt2.summary(s) | {"least_denominator": s["least_denominator"]}
        for kind, s in run["result"]["solutions"].items()
    }
    return out


def energy_miss(a: dict, b: dict) -> float:
    """The largest difference of every energy (each class, the totals,
    every shift) and of E_ref and E0 between two oracle results."""
    found = [abs(a["e_ref"] - b["e_ref"]), abs(a["e0"] - b["e0"])]
    for kind, s in a["solutions"].items():
        found += [
            abs(x - y)
            for x, y in zip(
                caspt2.energies(s), caspt2.energies(b["solutions"][kind]), strict=True
            )
        ]
    return max(found)


def case(name: str = CASE) -> dict:
    """The doublet through both Focks, its within-subspace rotation and
    the control; the dict `results/open_shell/<name>.json` holds."""
    state = states.load(name)
    ras = oracle.subspaces(state)
    turned = oracle.rotated(state, oracle.rotation(state, ras))
    free = control(state)
    out = {
        "case": name,
        "ras": state["ras"],
        "max_holes": state["max_holes"],
        "max_electrons": state["max_electrons"],
        "subspaces": ras,
        "shifts": caspt2.SHIFTS,
        "rotation_seed": oracle.ROTATION_SEED,
        "layout": layout(state),
        "embedding": embedding(state),
        "control": {
            "layout": layout(free),
            "embedding": embedding(free),
            "energy": free["energies"][0],
            "pyscf_casci": free["checks"]["pyscf_casci"],
        },
        "fock": {},
    }
    start = time.perf_counter()
    cas = caspt2.oracle(free, fock_density=oracle.average_density(free))
    cas_seconds = time.perf_counter() - start
    for active_fock in oracle.ACTIVE_FOCKS:
        start = time.perf_counter()
        run = pt2(state, active_fock)
        seconds = time.perf_counter() - start
        moved = pt2(turned, active_fock)
        limit = pt2(free, active_fock)
        out["fock"][active_fock] = record(run) | {
            "seconds": seconds,
            "within": {
                "total": moved["e2"]["none"],
                "change": moved["e2"]["none"] - run["e2"]["none"],
                "ipea_change": moved["e2"]["ipea"] - run["e2"]["ipea"],
                "weight_outside": float(
                    numpy.linalg.norm(oracle.outside(state, turned["ci"])) ** 2
                ),
            },
            "control": record(limit)
            | {
                "cas_limit_miss": energy_miss(limit["result"], cas),
                "cas_seconds": cas_seconds,
            },
        }
        print(
            f"{name} ({active_fock}): E2 {run['e2']['none']:.12f} in "
            f"{seconds:.1f} s, within {out['fock'][active_fock]['within']}, "
            f"control E2 {limit['e2']['none']:.12f}, CAS-limit miss "
            f"{out['fock'][active_fock]['control']['cas_limit_miss']:.3e}",
            flush=True,
        )
    return out


def write(out: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{out['case']}.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"wrote {path.relative_to(states.ROOT)}", flush=True)


if __name__ == "__main__":
    write(case())
