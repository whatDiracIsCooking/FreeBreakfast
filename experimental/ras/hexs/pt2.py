"""RASPT2 over a HEXS reference, the core-refilling functions kept or
projected (#5781).

A root of a HEXS space embedded in the CAS layout is a CAS-sector vector
with zeros, so `raspt2.oracle` takes it as it stands
(`note/hexs.md`, "RASPT2: why the oracle still applies"). What a lower
limit adds is a choice. A class function E_pq E_rs|0> whose creator is a
RAS1 orbital fills a core hole, and its determinants can have fewer than
`min_holes` holes in RAS1. A **variant** says what becomes of that part:

- `"keep"`: nothing; `raspt2.oracle.oracle` on the state, that call;
- `"project"`: every class function is replaced by its part on the
  determinants with h >= `min_holes`, before its metric is made and cut;
- `"refill"`: the complement, its part on h < `min_holes`, alone. It is no
  method, it is what "project" leaves out, solved by itself.

`pt2(state, variant)` is one pass of `caspt2_reference.oracle` in each of
the three, every shift in it, with the active Fock `"block"`
(`raspt2`'s verdict). The projector is a wrap, not an edit (`_side`): for
the one call the module's `Space` applies the outer generator of each
class function and then drops the other side's determinants, while H|0>
is made by the unprojected space. S, H0, the right-hand side, IPEA's terms,
the couplings to `others` and every gate are then the oracle's own over
the projected functions. `projected(state, variant)` is the same wrap as a
context, for a caller that runs its own passes (`multistate.py`).

`root(state, k)` is root k alone, the state every pass here is given: its
own density makes the Fock, and the core and virtuals are canonical over
it, as OpenMolcas's state-specific CASPT2 takes a root of an average.

`case(name)` runs every root of a state through the three variants and the
internal space (`raspt2.internal`, whole and its core-refilling part) and
writes `results/pt2/<case>.json`, a root at a time; `excitations(name)`
reads the core-excitation energies off those files.

Run from the repository root:

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m hexs.pt2 \\
        [--only <case> ...] [--table]
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import time

import numpy
from raspt2 import internal, oracle
from scipy import sparse

from hexs import states

caspt2 = oracle.caspt2

RESULTS = states.HERE / "results" / "pt2"
VARIANTS = ("keep", "project", "refill")
ACTIVE_FOCK = "block"
# A denominator under this (hartree) counts as an intruder.
INTRUDER = internal.INTRUDER
SHIFTS = ("none", "real", "imaginary", "ipea")
HARTREE_EV = 27.211386245988
CASES = tuple(n for n in states.CASES if not n.endswith("_cas"))


# ------------------------------------------------------------ the projector


def refilling(space, nc: int, n1: int, min_holes: int) -> numpy.ndarray:
    """Per (alpha, beta) determinant of `space`, whether its RAS1 (the
    orbitals nc to nc + n1 of the correlated ones) has fewer than
    `min_holes` holes."""
    ras1 = ((1 << n1) - 1) << nc
    ha, hb = (
        numpy.array([n1 - (s & ras1).bit_count() for s in spin.strings], dtype=int)
        for spin in (space.alpha, space.beta)
    )
    return ha[:, None] + hb[None, :] < min_holes


@contextlib.contextmanager
def projected(state: dict, variant: str):
    """For the duration, `caspt2_reference.oracle` builds each class
    function's part on `variant`'s side of `min_holes`; at "keep" nothing
    is wrapped."""
    if variant not in VARIANTS:
        raise ValueError(f"variant is one of {VARIANTS}, not {variant!r}")
    if variant == "keep":
        yield
        return
    plain_space, plain_apply_h = caspt2.Space, caspt2.apply_h
    nc = state["ncore"] - state["nfrozen"]
    n1, min_holes = state["ras"][0], state["min_holes"]

    class Side(plain_space):
        """The oracle's space, its generators' results cut to one side."""

        def __init__(self, *args):
            super().__init__(*args)
            self.whole = copy.copy(self)
            self.whole.__class__ = plain_space
            low = refilling(self, nc, n1, min_holes)
            self.side = low if variant == "refill" else ~low

        def apply(self, p, q, c):
            out = super().apply(p, q, c).tocoo()
            on = self.side[out.row, out.col]
            return sparse.csr_matrix(
                (out.data[on], (out.row[on], out.col[on])), shape=self.shape
            )

    caspt2.Space = Side
    caspt2.apply_h = lambda space, *args: plain_apply_h(space.whole, *args)
    try:
        yield
    finally:
        caspt2.Space, caspt2.apply_h = plain_space, plain_apply_h


def root(state: dict, k: int) -> dict:
    """Root k of a state alone: its vector the only one, the core and
    virtuals canonical over its own Fock."""
    c = state["cis"][k]
    one = {"cis": [c], "ci": c, "weights": [1.0], "energies": [state["energies"][k]]}
    if "cis_ras" in state:
        one["cis_ras"] = [state["cis_ras"][k]]
    return caspt2.canonical(state | one)


def pt2(state: dict, variant: str = "keep", **kwargs) -> dict:
    """`raspt2.oracle.oracle(state, "block", **kwargs)` over `variant`'s
    functions: E2 per class and in all at every shift, `caspt2_reference`'s
    own result. It reads `state["ci"]`; `kwargs` are the oracle's own
    (`fock_density`, `others`)."""
    with projected(state, variant):
        return oracle.oracle(state, ACTIVE_FOCK, **kwargs)


# ------------------------------------------------------------ the functions


def classes(state: dict, built: dict | None = None) -> dict:
    """Each class's functions split by the projector on their determinants:
    per class "all", "keep" and "refill", sparse over the determinants the
    functions reach (rows, the same for the three), one column a label. By
    `raspt2.internal.sector`'s layout (`built`, made here when None), so
    not through `projected`'s wrap: the check on it."""
    built = internal.sector(state) if built is None else built
    space, rows = built["space"], built["rows_all"]
    nc = state["ncore"] - state["nfrozen"]
    low = refilling(space, nc, state["ras"][0], state["min_holes"])
    low = low[rows // space.n, rows % space.n]
    dims = {"c": nc, "a": state["nact"]}
    dims["v"] = state["h"].shape[0] - state["ncore"] - state["nact"]
    out, start = {}, 0
    for name in caspt2.CLASSES:
        size = int(numpy.prod(caspt2.label_shape(name, dims)))
        phi = built["phi_m"][:, start : start + size]
        start += size
        out[name] = {
            "all": phi,
            "keep": (sparse.diags((~low).astype(float)) @ phi).tocsc(),
            "refill": (sparse.diags(low.astype(float)) @ phi).tocsc(),
        }
    return out


def denominators(result: dict) -> dict:
    """The unshifted first-order equation's denominators. Per class (H0 - E0
    diagonal in it), the kept functions' count, the least and largest signed
    one, the least magnitude and how many are intruders, None where a class
    keeps none; and under "coupled" the same of H0 - E0 over every class,
    the couplings in, whose negative and near-zero eigenvalues a class's own
    denominators do not show."""
    a_raw = (result["h_raw"] - result["e0"] * result["s_raw"]).tocsr()
    a_raw.sum_duplicates()
    a_raw.sort_indices()
    basis = caspt2.class_bases(a_raw, result["s_raw"], result["slices"])
    sets = dict(zip(result["slices"], basis["denominators"], strict=True))
    sets["coupled"] = numpy.linalg.eigvalsh(basis["big"].toarray())
    return {
        name: {
            "kept": int(d.size),
            "lowest": float(d.min()) if d.size else None,
            "highest": float(d.max()) if d.size else None,
            "least": float(numpy.abs(d).min()) if d.size else None,
            "negative": int((d < 0.0).sum()),
            "intruders": int((numpy.abs(d) < INTRUDER).sum()),
        }
        for name, d in sets.items()
    }


# ------------------------------------------------------------ the internal space


def internal_space(state: dict, keep: dict, built: dict) -> dict:
    """`raspt2.internal.evaluate` over the CAS sector's determinants outside
    the HEXS space, all of them and the core-refilling ones alone. `keep` is
    the state's "keep" pass, given to it in place of a second one."""
    space, rows = built["space"], built["internal"]
    nc = state["ncore"] - state["nfrozen"]
    low = refilling(space, nc, state["ras"][0], state["min_holes"])
    low = low[rows // space.n, rows % space.n]
    part = built | {
        "internal": rows[low],
        "q": {
            "uncontracted": numpy.eye(int(low.sum())),
            "contracted": numpy.zeros((int(low.sum()), 0)),
        },
        "v_internal": built["v_internal"][low],
    }
    plain = oracle.oracle
    oracle.oracle = lambda *args, **kwargs: keep
    try:
        whole = internal.evaluate(state, ACTIVE_FOCK, built)
        refill = internal.evaluate(state, ACTIVE_FOCK, part)
    finally:
        oracle.oracle = plain
    keys = (
        "dimension",
        "difference",
        "e2_internal",
        "least_denominator",
        "intruders",
        "rhs_norm",
    )
    refilled = refill["spans"]["uncontracted"]
    return {
        "omitted": whole["omitted"],
        "uncontracted": {k: whole["spans"]["uncontracted"][k] for k in keys},
        "contracted": {k: whole["spans"]["contracted"][k] for k in keys},
        "refilling": {k: refilled[k] for k in keys},
    }


# ------------------------------------------------------------ the cases


def one_root(state: dict, k: int) -> dict:
    """Root k of a state through the variants and the internal space. A
    state with no lower limit has nothing to refill: "refill" is not run."""
    one = root(state, k)
    out = {"root": k, "energy": state["energies"][k], "variants": {}, "seconds": {}}
    passes = {}
    for variant in VARIANTS if one["min_holes"] else VARIANTS[:2]:
        start = time.perf_counter()
        result = pt2(one, variant)
        out["seconds"][variant] = time.perf_counter() - start
        passes[variant] = result
        out["variants"][variant] = oracle.record(result) | {
            "checks": oracle.checks(one, result),
            "denominators": denominators(result),
        }
    keep, project = passes["keep"], passes["project"]
    out["keep_minus_project"] = {
        s: keep["solutions"][s]["corrected"] - project["solutions"][s]["corrected"]
        for s in SHIFTS
    }
    if "refill" in passes:
        refill = passes["refill"]
        out["refill"] = {
            s: {
                # The refilling functions' part of "keep"'s coupled E2.
                "share": float(refill["v_raw"] @ keep["solutions"][s]["raw"]),
                "alone": refill["solutions"][s]["corrected"],
                "uncoupled": sum(
                    refill["solutions"][s]["uncoupled_corrected"].values()
                ),
                "uncoupled_miss": max(
                    abs(
                        keep["solutions"][s][key][c]
                        - project["solutions"][s][key][c]
                        - refill["solutions"][s][key][c]
                    )
                    for key in ("uncoupled", "uncoupled_corrected")
                    for c in keep["slices"]
                ),
            }
            for s in SHIFTS
        }
    start = time.perf_counter()
    built = internal.sector(one)
    out["internal"] = internal_space(one, keep, built)
    out["seconds"]["internal"] = time.perf_counter() - start
    return out


def case(name: str) -> dict:
    """Every root of one state; `results/pt2/<name>.json` is written after
    each."""
    state = states.load(name)
    out = {
        "case": name,
        "kind": state["kind"],
        "ras": state["ras"],
        "max_holes": state["max_holes"],
        "min_holes": state["min_holes"],
        "subspaces": oracle.subspaces(state),
        "active_fock": ACTIVE_FOCK,
        "fock_density": "the root's own",
        "shifts": caspt2.SHIFTS,
        "intruder": INTRUDER,
        "roots": [],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    for k in range(len(state["cis"])):
        entry = one_root(state, k)
        out["roots"].append(entry)
        path = RESULTS / f"{name}.json"
        path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        energies = {
            v: round(e["solutions"]["none"]["total"], 10)
            for v, e in entry["variants"].items()
        }
        print(
            f"{name} root {k}: {energies}, "
            f"{ {v: round(s, 1) for v, s in entry['seconds'].items()} } s",
            flush=True,
        )
    return out


def stored(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def excitations(name: str) -> list[dict]:
    """Per root of a case, its energy above the ground partner's at the
    reference and at each variant and shift (the corrected E2, hartree),
    from the results files."""
    ground = stored(f"{states.CASES[name][0]}_ground")["roots"][0]

    def total(entry, variant, shift):
        solution = entry["variants"][variant]["solutions"][shift]
        return entry["energy"] + solution["corrected"]

    return [
        {"reference": e["energy"] - ground["energy"]}
        | {
            v: {s: total(e, v, s) - total(ground, "keep", s) for s in SHIFTS}
            for v in ("keep", "project")
        }
        for e in stored(name)["roots"]
    ]


def table() -> None:
    """The core-excitation energies (eV) and the variants' difference."""
    for name in CASES:
        if name.endswith("_ground") or not (RESULTS / f"{name}.json").exists():
            continue
        roots = stored(name)["roots"]
        for k, (x, e) in enumerate(zip(excitations(name), roots, strict=True)):
            shifts = "; ".join(
                f"{s} {x['keep'][s] * HARTREE_EV:.3f} / "
                f"{x['project'][s] * HARTREE_EV:.3f} "
                f"({e['keep_minus_project'][s]:.2e})"
                for s in SHIFTS
            )
            print(f"{name} {k}: {x['reference'] * HARTREE_EV:.3f} eV; {shifts}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", choices=CASES, default=CASES)
    parser.add_argument("--table", action="store_true", help="read results/ only")
    args = parser.parse_args()
    if not args.table:
        for name in args.only:
            case(name)
    table()


if __name__ == "__main__":
    main()
