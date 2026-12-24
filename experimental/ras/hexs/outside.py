"""The prototype against OpenMolcas (#5783): the CI, the RASSCF, RASPT2 and
the dipoles over a HEXS reference, on the references of
`outside/energies.json` (#5774), and which variant of `pt2.py` OpenMolcas
computes.

**Exact integrals on both sides**, `raspt2/outside.py`'s way: OpenMolcas
ran conventional, so every two-electron quantity here is over an exact
factor of the conventional ERI (`Exact`, `states.Case` over
`raspt2.outside.Exact`'s SCF, CASCI and CASSCF).

**Its orbitals.** energies.json has each held reference's orbitals, so a
state is OpenMolcas's own point: `orbitals` puts them in PySCF's order,
and the roots are solved there by `space.HexsFCI`. No minimum has to be
reached twice for the CI, RASPT2 or the dipoles to be compared.

The parts, each a section of `results/outside/<reference>.json`:

- `space`: the roots against OpenMolcas's;
- `rasscf`: the held route run here, from the ground partner's orbitals,
  its end and the minimum below it where the end is a saddle; the gradient
  and Hessian at OpenMolcas's orbitals; for ammonia's four roots with
  nothing held, `rasscf.descend`'s minimum beside OpenMolcas's;
- `pt2`: per root, `pt2.pt2` at "keep" and "project" against E2 without a
  shift and at the imaginary one, in all, per class, and split at
  REFILL_SPLIT as energies.json splits it; and each again (`_sgm`) with
  the VJTU-VJAI elements of H0 times SGM_FACTOR, which OpenMolcas has
  sqrt(2) larger than the operators (`note/hexs.md`, "What OpenMolcas
  computes");
- `dipoles`: `dipoles.spectrum` from the ground state's CI root at the
  `_sa4` orbitals to the four roots, against RASSI's `input_states`.

Run from the repository root:

    OMP_NUM_THREADS=1 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m hexs.outside \\
        [--only <reference> ...] [--part <part> ...] [--table]

A section already written is kept unless its part is named.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy
from raspt2 import outside as raspt2_outside

from hexs import dipoles, pt2, rasscf, states

caspt2 = pt2.caspt2
OPENMOLCAS = states.HERE / "outside" / "energies.json"
RESULTS = states.HERE / "results" / "outside"
PREFIX = "outside_"

# The bars (#5783). A CI root; a RASSCF energy; E2; |mu| and f.
ROOT = 1e-8
RASSCF = raspt2_outside.REFERENCE
E2_BAR = raspt2_outside.E2_BAR
DIPOLE = 1e-6
# OpenMolcas's orbitals over PySCF's overlap: no bar of the comparison but a
# check that the AOs are matched. They are orthonormal to 1.4e-9 at most.
ORTHONORMAL = 1e-8

MOLECULES = {"h2o": "h2o_631g_hexs114", "nh3_str2": "nh3_str2_631g_hexs114"}
REFERENCES = {
    f"{m}{suffix}": m
    for m in MOLECULES
    for suffix in ("_ground", "_hexs_ci", "_dexs_ci", "_hexs_sa4")
    if suffix != "_dexs_ci" or m == "h2o"
}
VARIANTS = ("keep", "project")
# OpenMolcas's VJTU-VJAI coupling over the operators' (`caspt2/sgm.F90`,
# "A&EP One-el" and "A&EM One-el").
SGM_FACTOR = math.sqrt(2.0)
COLUMNS = ("keep", "keep_sgm", "project", "project_sgm")
# OpenMolcas's cases, a suffix to the oracle's shift.
SHIFTS = {"ipea0": "none", "ipea0_imag": "imaginary"}
# OpenMolcas's class names, the plus and minus ones together.
CLASSES = {
    "Si": "VJTU",
    "Sij": "VJTI",
    "Sr": "ATVX",
    "Sir": "AIVX",
    "Sijr": "VJAI",
    "Srs": "BVAT",
    "Srsi": "BJAT",
    "Sijrs": "BJAI",
}
# energies.json's split of the functions by their denominator (hartree).
REFILL_SPLIT = -5.0


def openmolcas() -> dict:
    return json.loads(OPENMOLCAS.read_text())


# ------------------------------------------------------------ the references


class Exact(states.Case, raspt2_outside.Exact):
    """`states.Case` with its SCF, CASCI and CASSCF over the exact factor."""

    def at(self, max_holes: int, min_holes: int, nroots: int) -> Exact:
        other = super().at(max_holes, min_holes, nroots)
        other.__class__ = type(self)
        return other


_CASES: dict = {}


def case_of(molecule: str) -> Exact:
    """The molecule's `Exact` at the ground partner's limits."""
    if molecule not in _CASES:
        name = MOLECULES[molecule]
        spec = states.SPACE | states.MOLECULES[name] | {"name": name}
        spec |= {"weights": [1.0], "max_holes": 1, "min_holes": 0}
        _CASES[molecule] = Exact(spec, states.rasscf.molecule_module())
    return _CASES[molecule]


def orbitals(case: Exact, molecule: str, row: dict) -> numpy.ndarray:
    """A reference's `mo` as PySCF's coefficients, a column an orbital in
    the order inactive, active, secondary: the AOs matched by their names,
    whose radial functions energies.json counts from 1 in each l."""
    names = [
        f"{symbol}{atom + 1} {int(shell[:-1]) - 'spdf'.index(shell[-1])} "
        f"{shell[-1]}{xyz}"
        for atom, symbol, shell, xyz in case.mol.ao_labels(fmt=False)
    ]
    # OpenMolcas counts the atoms of one element, PySCF all of them.
    heavy = case.mol.atom_symbol(0)
    names = [
        n
        if n.startswith(heavy)
        else f"H{int(n[1 : n.index(' ')]) - 1}{n[n.index(' ') :]}"
        for n in names
    ]
    theirs = openmolcas()["molecules"][molecule]["ao_functions"]
    order = [theirs.index(n) for n in names]
    mo = numpy.array(row["mo"])[:, order].T
    miss = numpy.abs(mo.T @ case.mf.get_ovlp() @ mo - numpy.eye(mo.shape[1])).max()
    assert miss < ORTHONORMAL, f"{molecule}: orbitals orthonormal to {miss:.1e}"
    return mo


def build(ref: str, limits=None) -> dict:
    """The reference's roots at OpenMolcas's orbitals; at `limits`
    (max_holes, min_holes, roots) other than its own when given."""
    molecule, row = REFERENCES[ref], openmolcas()["references"][ref]
    case = case_of(molecule)
    if limits is None:
        limits = row["max_holes"], row["min_holes"], len(row["weights"])
    at_orbitals = (
        row if "mo" in row else openmolcas()["references"][row["orbitals_are"]]
    )
    mo = orbitals(case, molecule, at_orbitals)
    case = case.at(*limits)
    energies, cis = states.rasscf.roots_at(case, mo)
    state = states.reference(case, mo, cis, energies, "rasci")
    state["checks"] = states.one_s(case, mo) | {
        "factor_miss": case.factor["miss_relative"],
        "scf_energy": float(case.mf.e_tot),
    }
    return state


def load(ref: str, partner: bool = False) -> dict:
    """The cached state of a reference, built first when it is not cached;
    with `partner`, the ground state's root at its orbitals."""
    name = PREFIX + ref + ("_partner" if partner else "")
    if not states.path(name).exists():
        states.save(name, build(ref, (1, 0, 1) if partner else None))
    return states.load(name)


def root_energies(ref: str) -> list[float]:
    """OpenMolcas's roots: to 10 decimals from its CASPT2 where it ran one,
    else the 8 its RASSCF prints."""
    molcas = openmolcas()
    if f"{ref}_ipea0" in molcas["cases"]:
        return [
            s["reference_energy"] for s in molcas["cases"][f"{ref}_ipea0"]["states"]
        ]
    return molcas["references"][ref]["rasscf_energies"]


# ------------------------------------------------------------ the parts


def space(ref: str) -> dict:
    """The roots, and each one's RAS1 occupation."""
    state, theirs = load(ref), root_energies(ref)
    nc = state["ncore"]
    occupation = [
        float(
            caspt2.density(c, nc, state["nact"], state["h"].shape[0], state["nelecas"])[
                nc, nc
            ]
        )
        for c in state["cis"]
    ]
    return {
        "energies": state["energies"],
        "openmolcas": theirs,
        "miss": [a - b for a, b in zip(state["energies"], theirs, strict=True)],
        "ras1_occupation": occupation,
        "determinants": int(state["elements"].size),
        "scf_miss": state["checks"]["scf_energy"]
        - openmolcas()["molecules"][REFERENCES[ref]]["scf_energy"],
    } | state["checks"]


def against(point: dict, ref: str) -> dict:
    """A point's numbers beside OpenMolcas's energies of `ref`."""
    theirs = root_energies(ref)
    row = openmolcas()["references"][ref]
    return point | {
        "openmolcas": theirs,
        "miss": [a - b for a, b in zip(point["roots"], theirs, strict=True)],
        "average_miss": point["energy"] - float(numpy.dot(row["weights"], theirs)),
    }


def rasscf_part(ref: str) -> dict:
    """The held RASSCF run here, and OpenMolcas's point in this Hessian."""
    molecule, row = REFERENCES[ref], openmolcas()["references"][ref]
    base = case_of(molecule)
    ground = base.mf.mo_coeff
    one_s = ground[:, base.ncore]
    plain = base.at(row["max_holes"], row["min_holes"], len(row["weights"]))
    held, out = plain.held(), {}
    start = time.perf_counter()
    theirs = rasscf.point(held, orbitals(base, molecule, row), one_s)
    out["at_openmolcas_orbitals"] = against(theirs, ref)
    if ref.endswith("_sa4"):
        ground = orbitals(
            base, molecule, openmolcas()["references"][f"{molecule}_ground"]
        )
    mo, g, relaxed, did, saddle = rasscf.minimize(held, ground)
    did.pop("macro_energies")
    end = (mo, g, relaxed) if saddle is None else saddle
    out["route_end"] = against(rasscf.point(held, end[0], one_s, *end[1:]), ref)
    if saddle is not None:
        out["minimum"] = rasscf.point(held, mo, one_s, g, relaxed)
    out["drivers"] = did
    free = openmolcas()["references"][f"{ref}_free"]
    out["free_openmolcas"] = {
        k: free.get(k)
        for k in (
            "converged",
            "stopped",
            "iterations",
            "rasscf_energies",
            "ras1_overlap_with_scf_1s",
            "inactive_overlaps_with_scf_1s",
        )
    }
    if free["converged"]:
        mo, g, relaxed, history = rasscf.descend(plain, ground)
        point = rasscf.point(plain, mo, one_s, g, relaxed)
        out["free"] = point | {
            "steps": len(history) - 1,
            "miss": [
                a - b
                for a, b in zip(point["roots"], free["rasscf_energies"], strict=True)
            ],
        }
    out["seconds"] = time.perf_counter() - start
    return out


def scaled(result: dict, factor: float) -> dict:
    """The pass with its VJTU-VJAI elements of H0 (f_ia's) times `factor`,
    solved again at SHIFTS: OpenMolcas's equation at SGM_FACTOR."""
    a = (result["h_raw"] - result["e0"] * result["s_raw"]).tolil()
    x, y = (result["slices"][c] for c in ("Si", "Sijr"))
    if factor != 1.0:
        # S has no element between two classes, so H0 - E0 S is H0 there.
        a[x, y], a[y, x] = a[x, y] * factor, a[y, x] * factor
    a = a.tocsr()
    a.sum_duplicates()
    a.sort_indices()
    basis = caspt2.class_bases(a, result["s_raw"], result["slices"])
    kinds = {
        kind: None if kind == "none" else caspt2.SHIFTS[kind]
        for kind in SHIFTS.values()
    }
    return {
        "basis": basis,
        "solutions": {
            kind: caspt2.solve(
                basis, result["v_raw"], result["slices"], imaginary=value
            )
            for kind, value in kinds.items()
        },
    }


def split(result: dict, solved: dict, kind: str) -> dict:
    """A solution's E2 by class and, in each class's own basis, by whether
    the denominator is under REFILL_SPLIT: energies.json's split."""
    s, basis = result["s_raw"], solved["basis"]
    raw, t = solved["solutions"][kind]["raw"], basis["t_all"]
    # raw = t y and t^T S t = 1.
    each = (t.T @ result["v_raw"]) * (t.T @ (s @ raw))
    d = numpy.concatenate(basis["denominators"])
    label = numpy.repeat(
        list(result["slices"]), [x.size for x in basis["denominators"]]
    )
    low = d < REFILL_SPLIT
    return {
        "classes": {
            theirs: float(each[label == ours].sum()) for ours, theirs in CLASSES.items()
        },
        "refill_functions": int(low.sum()),
        "refill_denominators": [float(d[low].min()), float(d[low].max())]
        if low.any()
        else [],
        "refill": float(each[low].sum()),
        "functions": int(d.size),
        "least_denominator": float(d[numpy.abs(d).argmin()]),
        "negative_denominators": int(((d < 0) & ~low).sum()),
    }


def compared(result: dict, solved: dict, kind: str, theirs: dict) -> dict:
    """One solution's numbers and its misses against OpenMolcas's state."""
    ours, parts = solved["solutions"][kind], split(result, solved, kind)
    return parts | {
        "e2_non_variational": ours["total"],
        "e2_variational": ours["corrected"],
        "reference_weight": 1.0 / (1.0 + ours["norm"]),
        "residual": ours["residual"],
        "miss": ours["corrected"] - theirs["e2_variational"],
        "non_variational_miss": ours["total"] - theirs["e2_non_variational"],
        "class_miss": {
            c: parts["classes"][c] - x
            for c, x in theirs["class_contributions_1e-6"].items()
        },
        "refill_miss": parts["refill"] - theirs["denominators"]["refill_contribution"],
    }


def pt2_part(ref: str) -> list[dict]:
    """Every root through both variants, each at H0 as it is and with
    OpenMolcas's factor (`_sgm`), against each of OpenMolcas's cases."""
    state, molcas, out = load(ref), openmolcas()["cases"], []
    nc, na = state["ncore"], state["nact"]
    for k in range(len(state["cis"])):
        one = pt2.root(state, k)
        entry = {"root": k, "seconds": {}, "cases": {}, "checks": {}}
        for variant in VARIANTS:
            start = time.perf_counter()
            result = pt2.pt2(one, variant)
            entry["checks"][variant] = pt2.oracle.checks(one, result)
            entry["f_ia"] = float(numpy.abs(result["fock"][:nc, nc + na :]).max())
            for tail, factor in (("", 1.0), ("_sgm", SGM_FACTOR)):
                solved = scaled(result, factor)
                for suffix, kind in SHIFTS.items():
                    theirs = molcas[f"{ref}_{suffix}"]["states"][k]
                    row = entry["cases"].setdefault(suffix, {"openmolcas": theirs})
                    row[variant + tail] = compared(result, solved, kind, theirs)
            entry["seconds"][variant] = time.perf_counter() - start
        out.append(entry)
        cells = "; ".join(
            f"{s} " + ", ".join(f"{c} {row[c]['miss']:+.1e}" for c in COLUMNS)
            for s, row in entry["cases"].items()
        )
        print(f"{ref} root {k}: {cells} {entry['seconds']}", flush=True)
    return out


def dipole_part(ref: str) -> dict:
    """The sticks at the `_sa4` orbitals against RASSI's."""
    name = MOLECULES[REFERENCES[ref]]
    ground, roots = (load(ref, p) | {"name": name} for p in (True, False))
    theirs = openmolcas()["rassi"][ref]["input_states"]
    sticks = []
    for k, stick in enumerate(dipoles.spectrum(ground, roots)):
        mu = numpy.array(theirs["transition_dipoles"][k])
        ours = numpy.array(stick["mu"])
        sign = 1.0 if ours @ mu >= 0 else -1.0
        overlap = theirs["overlaps"][0][k + 1]
        sticks.append(
            stick
            | {
                "openmolcas_mu": mu.tolist(),
                "openmolcas_f": theirs["oscillator_strengths"][k],
                "sign": sign,
                "component_miss": float(numpy.abs(sign * ours - mu).max()),
                "norm_miss": stick["mu_norm"] - float(numpy.linalg.norm(mu)),
                "f_miss": stick["oscillator_strength"]
                - theirs["oscillator_strengths"][k],
                "overlap_miss": sign * stick["overlap"] - overlap,
            }
        )
    return {
        "ground_energy": ground["energies"][0],
        "ground_miss": ground["energies"][0] - theirs["energies"][0],
        "sticks": sticks,
    }


PARTS = {
    "space": space,
    "dipoles": dipole_part,
    "pt2": pt2_part,
    "rasscf": rasscf_part,
}


def parts_of(ref: str) -> list[str]:
    """What a reference has to compare."""
    out = ["space"]
    if ref.endswith("_sa4"):
        out.append("dipoles")
    if "_hexs_" in ref:
        out.append("pt2")
    if ref.endswith(("_ground", "_sa4")):
        out.append("rasscf")
    return out


# ------------------------------------------------------------ the results


def stored(ref: str) -> dict:
    path = RESULTS / f"{ref}.json"
    return json.loads(path.read_text()) if path.exists() else {"reference": ref}


def run(ref: str, parts=None) -> dict:
    """Every part of a reference not yet written, or those named; the file
    is written after each."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    for part in parts_of(ref):
        if part not in parts if parts else part in stored(ref):
            continue
        section = PARTS[part](ref)
        # Read after the work, so that two parts can run side by side.
        out = stored(ref) | {part: section}
        text = json.dumps(out, indent=1, sort_keys=True)
        (RESULTS / f"{ref}.json").write_text(text + "\n")
        print(f"{ref}: {part} written", flush=True)
    return stored(ref)


def largest(values) -> float:
    return max(abs(float(v)) for v in values)


def table() -> None:
    """The misses, a line a reference and part."""
    for ref in REFERENCES:
        out = stored(ref)
        if "space" in out:
            print(f"{ref}: CI roots within {largest(out['space']['miss']):.1e}")
        if "rasscf" in out:
            for key in ("at_openmolcas_orbitals", "route_end"):
                p = out["rasscf"][key]
                print(
                    f"  {key}: E {p['energy']:.8f}, miss {p['average_miss']:+.1e} "
                    f"(roots {largest(p['miss']):.1e}), ||g|| "
                    f"{p['gradient_norm']:.1e}, least eigenvalue "
                    f"{p['least_eigenvalue']:+.4f}, {p['negative_eigenvalues']} "
                    "negative"
                )
            for key in ("minimum", "free"):
                if key in out["rasscf"]:
                    p = out["rasscf"][key]
                    print(f"  {key}: E {p['energy']:.8f}, roots {p['roots']}")
        for s in out.get("dipoles", {}).get("sticks", []):
            print(
                f"  |mu| {s['mu_norm']:.8f} ({s['norm_miss']:+.1e}), f "
                f"{s['oscillator_strength']:.8f} ({s['f_miss']:+.1e}), "
                f"components {s['component_miss']:.1e}"
            )
        for e in out.get("pt2", []):
            for suffix, row in e["cases"].items():
                theirs = row["openmolcas"]
                cells = ", ".join(f"{c} {row[c]['miss']:+.1e}" for c in COLUMNS)
                print(
                    f"  root {e['root']} {suffix}: E2 {theirs['e2_variational']:.10f}"
                    f" (weight {theirs['reference_weight']}); {cells}; keep_sgm's "
                    f"classes {largest(row['keep_sgm']['class_miss'].values()):.1e}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", choices=REFERENCES, default=REFERENCES)
    parser.add_argument("--part", nargs="*", choices=PARTS, help="run again")
    parser.add_argument("--table", action="store_true", help="read results/ only")
    args = parser.parse_args()
    if not args.table:
        for ref in args.only:
            run(ref, args.part)
    table()


if __name__ == "__main__":
    main()
