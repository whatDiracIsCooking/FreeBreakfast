#!/usr/bin/env python3
"""RASPT2 by the determinant-space oracle, the active Fock whole or
block-diagonal over the RAS subspaces.

`oracle(state, active_fock)` is `tools/emit/caspt2_reference.py`'s
`oracle` (and through it its `class_bases`, `solve` and `coupled`) called
as it stands on a `states.py` state at its embedded vector, with the
active block of the Fock that defines H0 a choice:

- `"whole"`: f_tu as the generalized Fock gives it (docs/caspt2.md, "The
  zeroth-order Hamiltonian"); this is the CASPT2 oracle unchanged;
- `"block"`: f_tu zeroed between different RAS subspaces before H0 is
  built (`block_diagonal`), F' = F less those blocks, E0 = <0|F'|0>, the
  core and the virtuals canonical as before (f's core, virtual and
  core-active blocks are untouched).

The hook is a wrap, not an edit: for the one call, the module's `fock`,
which `oracle` calls once to build the Fock it defines H0 and E0 by, is
replaced by `fock` followed by `block_diagonal`.

A state's subspaces (`subspaces`) are its `ras` where the limits bind; at
limits that do not bind (the control) the space is the whole CAS sector
and has one subspace, so there "block" is "whole".

`case(name)` runs one state through both Focks and writes
`results/oracle/<case>.json`: per Fock, each class's uncoupled energy, the
coupled total, the real and imaginary shifts and IPEA (the oracle's own
keys and values, `caspt2_reference.SHIFTS`), each class's kept count and
smallest |denominator|, the oracle's gates; the coupled total under a
seeded rotation within each subspace and under one across RAS1 and RAS2
(the CI carried along in the full sector), on the cases `WITHIN` and
`ACROSS` name; ||(1 - P_RAS) F|0>|| in the CAS sector for each Fock; and
for the control, the largest miss of every energy against
`caspt2_reference.oracle` called directly.

Run from the repository root:

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m raspt2.oracle [--only <case>]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time

import numpy
from pyscf.fci import addons, direct_spin1

from raspt2 import states

caspt2 = states.caspt2

RESULTS = states.HERE / "results" / "oracle"
ACTIVE_FOCKS = ("whole", "block")
# The seeded rotations: within each subspace, and across RAS1 and RAS2,
# and the cases each is run on (a pass is about a minute).
ROTATION_SEED = 5476
WITHIN = ("nh3_str2_631g_ras121", "h2o_631g_ras222", "nh3_str2_631g_ras121_random")
ACROSS = ("nh3_str2_631g_ras121", "h2o_631g_ras222")


def subspaces(state: dict) -> list[int]:
    """The RAS subspaces' sizes the space's restriction makes: `ras`, or
    the whole active space as one subspace when no limit binds. A lower
    limit on RAS1's holes (`min_holes`, `hexs`' states) binds above 0."""
    n1, _, n3 = state["ras"]
    lower = state.get("min_holes", 0) > 0
    upper = state["max_holes"] < 2 * n1 or state["max_electrons"] < 2 * n3
    if not (lower or upper):
        return [state["nact"]]
    return list(state["ras"])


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


@contextlib.contextmanager
def _active_fock(state: dict, active_fock: str):
    """caspt2_reference's `fock` with its active block as `active_fock`
    says, for the duration."""
    if active_fock not in ACTIVE_FOCKS:
        raise ValueError(f"active_fock is one of {ACTIVE_FOCKS}, not {active_fock!r}")
    original = caspt2.fock
    if active_fock == "block":
        ras = subspaces(state)

        def hooked(h, b, d):
            return block_diagonal(original(h, b, d), state["ncore"], ras)

        caspt2.fock = hooked
    try:
        yield
    finally:
        caspt2.fock = original


def oracle(state: dict, active_fock: str = "whole", **kwargs) -> dict:
    """`caspt2_reference.oracle(state, **kwargs)` with the Fock that
    defines H0 and E0 `active_fock`'s: "whole" or "block". `kwargs` are
    the oracle's own (`probes`, `fock_density`, `others`)."""
    with _active_fock(state, active_fock):
        return caspt2.oracle(state, **kwargs)


def average_density(state: dict) -> numpy.ndarray:
    """The spin-summed dm1 of the roots' weighted average: the density of
    the Fock the state's core and virtuals are canonical over."""
    nmo = state["h"].shape[0]
    return sum(
        w * caspt2.density(c, state["ncore"], state["nact"], nmo, state["nelecas"])
        for w, c in zip(state["weights"], state["cis"], strict=True)
    )


def rotated(state: dict, u_act: numpy.ndarray) -> dict:
    """The state with its active orbitals rotated by `u_act`, every root
    carried along in the full sector (`fci.addons.transform_ci`), the core
    and virtuals canonical again over the roots' average."""
    nc, na = state["ncore"], state["nact"]
    u = numpy.eye(state["h"].shape[0])
    u[nc : nc + na, nc : nc + na] = u_act
    out = dict(state)
    out["h"] = u.T @ state["h"] @ u
    out["b"] = numpy.einsum("Qpq,pr,qs->Qrs", state["b"], u, u, optimize=True)
    out["mo"] = state["mo"] @ u
    out["cis"] = [addons.transform_ci(c, state["nelecas"], u_act) for c in state["cis"]]
    out["ci"] = out["cis"][0]
    return caspt2.canonical(out, average_density(out))


def rotation(state: dict, sizes, seed: int = ROTATION_SEED) -> numpy.ndarray:
    """A seeded orthogonal active rotation, block-diagonal over `sizes`
    (consecutive orbital counts; a block of 1 is left alone)."""
    rng = numpy.random.default_rng(seed)
    u = numpy.zeros((state["nact"], state["nact"]))
    start = 0
    for n in sizes:
        q = numpy.eye(n) if n == 1 else numpy.linalg.qr(rng.standard_normal((n, n)))[0]
        u[start : start + n, start : start + n] = q
        start += n
    return u


def outside(state: dict, c: numpy.ndarray) -> numpy.ndarray:
    """A full-layout active vector's coefficients outside the RAS space."""
    mask = numpy.ones(int(numpy.prod(state["shape"])), dtype=bool)
    mask[state["elements"]] = False
    return numpy.asarray(c).reshape(-1)[mask]


def fock_outside(state: dict, f: numpy.ndarray) -> numpy.ndarray:
    """(1 - P_RAS) F|0> in the CAS sector: sum_tu f_tu E_tu|0> over the
    active block (F's other terms leave the sector or keep |0>), outside
    the space."""
    nc, na = state["ncore"], state["nact"]
    act = slice(nc, nc + na)
    sigma = direct_spin1.contract_1e(f[act, act], state["ci"], na, state["nelecas"])
    return outside(state, sigma)


def checks(state: dict, result: dict) -> dict:
    """One pass's gate numbers (caspt2_reference's `state_checks`, not
    asserted here): its own, the reference energy against PySCF's over
    the same integrals, and the coupled solves' largest residual."""
    out = dict(result["checks"])
    out["reference_energy"] = abs(result["e_ref"] - caspt2.pyscf_energy(state))
    out["coupled_residual"] = max(x["residual"] for x in result["solutions"].values())
    return out


def record(result: dict) -> dict:
    """One pass's numbers for the JSON: every solution's energies, kept
    counts and smallest |denominators|."""
    return {
        "e0": result["e0"],
        "e_ref": result["e_ref"],
        "functions": result["counts"],
        "solutions": {
            kind: caspt2.summary(s) | {"least_denominator": s["least_denominator"]}
            for kind, s in result["solutions"].items()
        },
    }


def case(name: str) -> dict:
    """One state through both Focks, its rotations and its F|0> outside
    the space; the dict `results/oracle/<name>.json` holds."""
    state = states.load(name)
    d = average_density(state)
    ras = subspaces(state)
    out = {
        "case": name,
        "kind": state["kind"],
        "ras": state["ras"],
        "max_holes": state["max_holes"],
        "max_electrons": state["max_electrons"],
        "subspaces": ras,
        "shifts": caspt2.SHIFTS,
        "rotation_seed": ROTATION_SEED,
        "fock": {},
    }
    if state["kind"] == "control":
        cas = caspt2.oracle(state, fock_density=d)["solutions"]
    turns = {}
    if name in WITHIN:
        turns["within"] = rotation(state, ras)
    if name in ACROSS:
        turns["across"] = rotation(state, [ras[0] + ras[1], *ras[2:]])
    turned = {k: rotated(state, u) for k, u in turns.items()}
    for active_fock in ACTIVE_FOCKS:
        start = time.perf_counter()
        result = oracle(state, active_fock, fock_density=d)
        seconds = time.perf_counter() - start
        total = result["solutions"]["none"]["total"]
        sigma = fock_outside(state, result["fock"])
        entry = record(result) | {
            "checks": checks(state, result),
            "seconds": seconds,
            "fock_outside_norm": float(numpy.linalg.norm(sigma)),
            "fock_outside_max": float(numpy.abs(sigma).max(initial=0.0)),
            "rotations": {},
        }
        if state["kind"] == "control":
            entry["cas_limit_miss"] = max(
                abs(x - y)
                for kind, s in result["solutions"].items()
                for x, y in zip(
                    caspt2.energies(s), caspt2.energies(cas[kind]), strict=True
                )
            )
        for key, other in turned.items():
            moved = oracle(other, active_fock, fock_density=average_density(other))
            entry["rotations"][key] = {
                "total": moved["solutions"]["none"]["total"],
                "change": moved["solutions"]["none"]["total"] - total,
                "ipea_change": moved["solutions"]["ipea"]["total"]
                - result["solutions"]["ipea"]["total"],
                "weight_outside": float(
                    numpy.linalg.norm(outside(state, other["ci"])) ** 2
                ),
            }
        out["fock"][active_fock] = entry
        print(
            f"{name} ({active_fock}): E2 {total:.12f} in {seconds:.1f} s, "
            f"rotations {entry['rotations']}",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=states.CASES)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in [args.only] if args.only else list(states.CASES):
        out = case(name)
        path = RESULTS / f"{name}.json"
        path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        print(f"wrote {path.relative_to(states.ROOT)}", flush=True)


if __name__ == "__main__":
    main()
