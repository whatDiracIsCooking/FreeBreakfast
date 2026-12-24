#!/usr/bin/env python3
"""XMS over the four core-excited roots of a HEXS average, the core-refilling
functions kept or projected (#5782).

`multistate(state, variant)` is `raspt2.multistate.multistate` with the
active Fock `"block"`, inside `pt2.projected(state, variant)`: the rotation
U from the average's Fock over the roots, each rotated state's eight
classes under `variant`, and H_eff. A rotated state is a combination of
HEXS vectors, so it is in the HEXS space and the projector is the same one
for every state. H|I> is made unprojected, so the couplings are over the
variant's functions and the whole H.

**F_IJ does not depend on the active Fock here.** Every root has exactly
`min_holes` holes, and f_tu between RAS1 and RAS2 moves the count by one,
so its element between two roots is zero: F_IJ is the same over the whole
Fock, which OpenMolcas builds it from, and over the block-diagonal one.

`case(name)` writes `results/multistate/<name>.json`: per variant XMS
unshifted and at the imaginary shift, XDW (zeta = 50) and RMS unshifted,
and every check of `test_multistate.py`. `outside(ref)` writes
`results/multistate/<ref>_outside.json`: XMS over OpenMolcas's reference,
its held RASSCF run again here over an exact factor of the conventional
ERI, against `outside/energies.json`.

Run from the repository root:

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m hexs.multistate \\
        [--only <case or reference> ...] [--table]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time

import numpy
from raspt2 import multistate as ras_multistate
from raspt2 import oracle
from raspt2 import outside as ras_outside

from hexs import pt2, rasscf, states

caspt2 = pt2.caspt2

RESULTS = states.HERE / "results" / "multistate"
OPENMOLCAS = states.HERE / "outside" / "energies.json"
VARIANTS = ("keep", "project")
# The form's name here to the oracle's.
FORMS = {"xms": "xms", "xdw": "xdw50", "rms": "rms"}
# The shifts written, per form.
SHIFTS = {"xms": ("none", "imaginary"), "xdw": ("none",), "rms": ("none",)}
CASES = tuple(f"{m}_sa4" for m in states.MOLECULES)
REFERENCES = {
    "h2o_hexs_sa4": "h2o_631g_hexs114",
    "nh3_str2_hexs_sa4": "nh3_str2_631g_hexs114",
}
PREFIX = "multistate_"


def multistate(
    state: dict, variant: str = "keep", forms: tuple = ("xms",), **kwargs
) -> dict:
    """The multistate RASPT2 of a state's roots over `variant`'s functions,
    each of `forms` ("xms", "xdw", "rms"): `caspt2_reference.multistate`'s
    result, its `forms` under the names given. `kwargs` are
    `raspt2.multistate.multistate`'s (`cis`, `weights`, `d`)."""
    wanted = {f: ras_multistate.caspt2.FORMS[FORMS[f]] for f in forms}
    with pt2.projected(state, variant):
        return ras_multistate.multistate(state, pt2.ACTIVE_FOCK, wanted, **kwargs)


@contextlib.contextmanager
def no_rotation():
    """For the duration F_IJ is diag(0, 1, ...), whose signed eigenvectors
    are the identity exactly: the roots are not rotated."""
    original = caspt2.model_fock
    caspt2.model_fock = lambda base, cis: numpy.diag(numpy.arange(float(len(cis))))
    try:
        yield
    finally:
        caspt2.model_fock = original


# ------------------------------------------------------------ the checks


def off_diagonal(x: numpy.ndarray) -> float:
    return float(numpy.abs(x - x.T).max())


def checks(state: dict, result: dict) -> dict:
    """The numbers the bars of `test_multistate.py` are on. An off-diagonal
    element of H_eff is <I|H|J>, which is symmetric, plus C_IJ =
    <I|H|Psi1_J>, which is not (docs/caspt2.md, "The multistate forms"):
    the asymmetry of each before the oracle takes the mean."""
    rotated, u = result["rotated"], result["rotation"]
    n = len(rotated)
    xms = result["forms"]["xms"]
    passes = [r for _, r in result["passes"][:n]]
    h = numpy.array(
        [
            [passes[j]["others"][i]["h"] if i != j else 0.0 for j in range(n)]
            for i in range(n)
        ]
    )
    flat = numpy.array([c.reshape(-1) for c in rotated])
    return ras_multistate.pass_checks(result) | {
        "outside": max(
            float(numpy.abs(oracle.outside(state, c)).max(initial=0.0)) for c in rotated
        ),
        "orthonormality": float(numpy.abs(flat @ flat.T - numpy.eye(n)).max()),
        "reference_asymmetry": off_diagonal(h),
        "reference_block": float(
            numpy.abs(
                numpy.array(xms["h_ref"]) - u.T @ numpy.diag(state["energies"]) @ u
            ).max()
        ),
        "xms_e0": float(numpy.abs(numpy.subtract(xms["e0"], result["phi"])).max()),
        "coupling_asymmetry": {
            s: off_diagonal(numpy.array(xms["shifts"][s]["coupling"]))
            for s in SHIFTS["xms"]
        },
    }


def single_miss(multi: dict, alone: list[dict]) -> float:
    """H_eff's diagonal against the single-state passes' totals, over every
    state and shift."""
    return max(
        abs(shift["heff"][k][k] - (one["e_ref"] + one["solutions"][s]["corrected"]))
        for s, shift in multi["forms"]["xms"]["shifts"].items()
        for k, one in enumerate(alone)
    )


def identity_miss(state: dict, variant: str) -> float:
    """XMS with U the identity against `pt2.pt2` of each root over the
    average's Fock (twice the roots' number of passes)."""
    d = oracle.average_density(state)
    with no_rotation():
        multi = multistate(state, variant)
    assert numpy.array_equal(multi["rotation"], numpy.eye(len(state["cis"])))
    base = caspt2.canonical(state, d)
    return single_miss(
        multi,
        [pt2.pt2(base | {"ci": c}, variant, fock_density=d) for c in state["cis"]],
    )


def one_root_miss(state: dict, variant: str, k: int = 0) -> float:
    """XMS over root k alone against `pt2.pt2` of it (2 passes)."""
    one = pt2.root(state, k)
    # `multistate` makes the root's orbitals canonical again.
    return single_miss(
        multistate(one, variant), [pt2.pt2(caspt2.canonical(one), variant)]
    )


# ------------------------------------------------------------ the cases


def form_record(result: dict, form: str) -> dict:
    """One form's numbers at the shifts written: per rotated state E2, the
    reference weight and the least |denominator| with its class, and C,
    H_eff, its eigenvalues and its vectors over the original roots."""
    n = len(result["rotated"])
    at = list(result["forms"]).index(form) * n
    passes = [r for _, r in result["passes"][at : at + n]]
    out = {"zeta": result["forms"][form]["zeta"], "omega": None, "shifts": {}}
    out["omega"] = result["forms"][form]["omega"]
    out["e0"] = result["forms"][form]["e0"]
    out["h_ref"] = result["forms"][form]["h_ref"]
    for s in SHIFTS[form]:
        shift, solved = result["forms"][form]["shifts"][s], []
        for p in passes:
            x = p["solutions"][s]
            least = {c: v for c, v in x["least_denominator"].items() if v is not None}
            name = min(least, key=least.get)
            solved.append(
                {
                    "e2": x["corrected"],
                    "reference_weight": 1.0 / (1.0 + x["norm"]),
                    "least_denominator": [name, least[name]],
                }
            )
        keys = ("coupling", "heff", "energies", "vectors", "vectors_original")
        out["shifts"][s] = {"states": solved} | {k: shift[k] for k in keys}
    return out


def run(state: dict, variant: str, forms: tuple) -> dict:
    """One variant over a state: each form's record and the checks."""
    start = time.perf_counter()
    result = multistate(state, variant, forms)
    out = {
        "rotation": result["rotation"].tolist(),
        "model_fock": result["model_fock"].tolist(),
        "model_fock_eigenvalues": result["phi"].tolist(),
        "forms": {f: form_record(result, f) for f in forms},
        "checks": checks(state, result),
        "seconds": time.perf_counter() - start,
    }
    energies = out["forms"]["xms"]["shifts"]["none"]["energies"]
    print(
        f"{state['name']} {variant}: XMS {[round(e, 8) for e in energies]} in "
        f"{out['seconds']:.0f} s",
        flush=True,
    )
    return out


def write(name: str, out: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


def stored(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def case(name: str) -> dict:
    """An average through both variants and every form, with the
    comparisons to the single-state passes; written after each variant."""
    state = states.load(name)
    out = {
        "case": name,
        "energies": state["energies"],
        "weights": state["weights"],
        "active_fock": pt2.ACTIVE_FOCK,
        "variants": {},
    }
    for variant in VARIANTS:
        row = run(state, variant, tuple(FORMS))
        start = time.perf_counter()
        row["checks"]["identity"] = identity_miss(state, variant)
        row["checks"]["one_root"] = one_root_miss(state, variant)
        row["check_seconds"] = time.perf_counter() - start
        out["variants"][variant] = row
        write(name, out)
        print(f"{name} {variant}: {row['checks']}", flush=True)
    return out


def excitations(name: str) -> list[dict]:
    """Per root of an average, in ascending energy, eV above the ground
    partner's RASPT2 at the same shift: XMS's and the single-state ones of
    `pt2.py` (`results/pt2/`), each variant."""
    molecule = states.CASES[name][0]
    ground = pt2.stored(f"{molecule}_ground")["roots"][0]
    single, mine, rows = pt2.excitations(name), stored(name)["variants"], []
    for k, reference in enumerate(single):
        row = {"reference": reference["reference"] * pt2.HARTREE_EV}
        for v in VARIANTS:
            for s in SHIFTS["xms"]:
                base = ground["energy"]
                base += ground["variants"]["keep"]["solutions"][s]["corrected"]
                xms = mine[v]["forms"]["xms"]["shifts"][s]["energies"][k] - base
                alone = sorted(x[v][s] for x in single)[k]
                row[f"{v}/{s}"] = [e * pt2.HARTREE_EV for e in (alone, xms)]
        rows.append(row)
    return rows


# ------------------------------------------------------------ OpenMolcas


class Exact(states.Case, ras_outside.Exact):
    """`states.Case` with its SCF, CASCI and CASSCF over the exact factor of
    the conventional ERI (`raspt2/outside.py`)."""

    def at(self, *limits) -> Exact:
        other = super().at(*limits)
        other.__class__ = type(self)
        return other


def openmolcas() -> dict:
    return json.loads(OPENMOLCAS.read_text())


def build(ref: str) -> dict:
    """OpenMolcas's average, reached here: the held ground partner from the
    SCF's orbitals, the held route over the four HEXS roots from its, and
    Newton from the route's end to the stationary point beside it,
    whatever the Hessian's signs. Water's is the symmetric saddle."""
    molecule = REFERENCES[ref]
    spec = states.SPACE | states.MOLECULES[molecule] | {"name": molecule}
    spec |= {"weights": [1.0], "max_holes": 1, "min_holes": 0}
    ground = Exact(spec, states.rasscf.molecule_module())
    one_s = ground.mf.mo_coeff[:, ground.ncore].copy()
    start, *_ = states.rasscf.route(ground.held())
    held = ground.at(1, 1, 4).held()
    end, _, _, did = rasscf.run_route(held, start)
    mo, g, relaxed, steps = rasscf.to_stationary(held, end)
    at = rasscf.point(held, mo, one_s, g, relaxed)
    assert at["stationary"], f"{ref}: ||g|| {at['gradient_norm']:.1e}"
    energies, cis = states.rasscf.roots_at(held, mo)
    state = states.reference(held, mo, cis, energies, "rasscf")
    keep = (
        "gradient_norm",
        "least_eigenvalue",
        "negative_eigenvalues",
        "one_s_coefficient",
        "gap_to_next_root",
    )
    state["checks"] = {k: at[k] for k in keep} | {
        "macro_iterations": did["macro_iterations"],
        "newton_steps": steps,
        "factor_miss": ground.factor["miss_relative"],
    }
    return state


def load(ref: str) -> dict:
    """The cached state of `build`."""
    if not states.path(PREFIX + ref).exists():
        states.save(PREFIX + ref, build(ref))
    return states.load(PREFIX + ref)


def magnitudes(x, y) -> float:
    """The largest difference of two matrices' magnitudes: the roots' and
    the rotated states' phases are not fixed."""
    return float(numpy.abs(numpy.abs(x) - numpy.abs(y)).max())


def outside(ref: str) -> dict:
    """XMS over OpenMolcas's reference, each variant, beside its own."""
    molcas, state = openmolcas(), load(ref)
    theirs = molcas["cases"][f"{ref}_xms_ipea0"]
    printed = molcas["references"][ref]["rasscf_energies"]
    root_miss = [a - b for a, b in zip(state["energies"], printed, strict=True)]
    out = {
        "reference": ref,
        "energies": state["energies"],
        "openmolcas_energies": printed,
        "root_miss": root_miss,
        "references_agree": max(map(abs, root_miss)) < ras_outside.REFERENCE,
        "build": state["checks"],
        "openmolcas_xms": theirs["energies"],
        "variants": {},
    }
    for variant in VARIANTS:
        row = run(state, variant, ("xms",))
        xms = row["forms"]["xms"]["shifts"]["none"]
        row["miss"] = [
            a - b for a, b in zip(xms["energies"], theirs["energies"], strict=True)
        ]
        row["model_fock_miss"] = magnitudes(row["model_fock"], theirs["f_model_space"])
        # OpenMolcas orders the rotated states by its roots, U's here ascend.
        u, v = (numpy.abs(x) for x in (row["rotation"], theirs["u_xms_rotation"]))
        order = numpy.argmax(numpy.array(v).T @ numpy.array(u), axis=1)
        assert sorted(order) == list(range(len(order)))
        heff = numpy.array(xms["heff"])[numpy.ix_(order, order)]
        row["rotation_miss"] = magnitudes(numpy.array(u)[:, order], v)
        row["heff_miss"] = magnitudes(heff, theirs["h_eff"])
        out["variants"][variant] = row
        write(f"{ref}_outside", out)
        print(f"{ref} {variant}: miss {row['miss']}", flush=True)
    return out


# ------------------------------------------------------------ the tables


def table() -> None:
    for name in CASES:
        if not (RESULTS / f"{name}.json").exists():
            continue
        for k, row in enumerate(excitations(name)):
            reference = row.pop("reference")
            cells = "; ".join(
                f"{key} {a:.3f} -> {b:.3f} ({b - a:+.3f})"
                for key, (a, b) in row.items()
            )
            print(f"{name} {k}: reference {reference:.3f}; {cells}")
        for v, row in stored(name)["variants"].items():
            for f, x in row["forms"].items():
                for s, y in x["shifts"].items():
                    least = [
                        (z["least_denominator"][0], round(z["least_denominator"][1], 4))
                        for z in y["states"]
                    ]
                    print(
                        f"  {v} {f} {s}: {[round(e, 8) for e in y['energies']]}, "
                        f"weights "
                        f"{[round(z['reference_weight'], 3) for z in y['states']]}, "
                        f"least {least}"
                    )
    for ref in REFERENCES:
        if not (RESULTS / f"{ref}_outside.json").exists():
            continue
        out = stored(f"{ref}_outside")
        print(f"{ref}: roots {[f'{x:+.1e}' for x in out['root_miss']]}")
        for v, row in out["variants"].items():
            print(
                f"  {v}: XMS {[f'{x:+.1e}' for x in row['miss']]}, F_IJ "
                f"{row['model_fock_miss']:.1e}, U {row['rotation_miss']:.1e}, "
                f"H_eff {row['heff_miss']:.1e}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    names = (*CASES, *REFERENCES)
    parser.add_argument("--only", nargs="*", choices=names, default=names)
    parser.add_argument("--table", action="store_true", help="read results/ only")
    args = parser.parse_args()
    if not args.table:
        for name in args.only:
            case(name) if name in CASES else outside(name)
    table()


if __name__ == "__main__":
    main()
