"""Writes `energies.json` from the OpenMolcas runs of this directory's
inputs, or checks a rerun against it (README.md, "What was run").

    python experimental/ras/hexs/outside/energies.py <rundir>
    python experimental/ras/hexs/outside/energies.py --check <rundir>

`<rundir>` holds, for each `<name>.input` here, `<name>.log` (the
`pymolcas <name>.input -oe <name>.log` of it) and the scratch directory
`<name>/`, whose `<name>.<stage>.rasscf.h5` (the orbitals and each root's
active 1-RDM) and `<name>.rassi.h5` are read. `--check` reads a rerun and
fails unless every energy in the committed file is reproduced within
1e-10 hartree and every dipole component's magnitude within 1e-8 a.u.,
and writes nothing. It needs numpy and h5py.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import h5py
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "energies.json"
MOLECULES = {
    "h2o": {
        "geometry": "tools/emit/rasci_reference.py's water, examples/water.xyz",
        "prototype": "h2o_631g_hexs114",
        "charge": 0,
    },
    "nh3_str2": {
        "geometry": "tools/emit/rasscf_reference.py's STRETCHED_AMMONIA",
        "prototype": "nh3_str2_631g_hexs114",
        "charge": 0,
    },
}
GROUND = {"stage": "ground", "min_holes": 0, "max_holes": 1, "roots": 1}
HEXS = {"stage": "hexs", "min_holes": 1, "max_holes": 1, "roots": 4}
DEXS = {"stage": "dexs", "min_holes": 2, "max_holes": 2, "roots": 1}
# Each reference: its input (the name), the stage of it that is the
# reference, and what is optimized. The stages before it are the ground
# partner's, the start.
HELD = "optimized, the 1s held at the SCF's (SUPSym)"
REFERENCES = {
    "h2o_ground": GROUND | {"orbitals": HELD},
    "h2o_ground_free": GROUND | {"orbitals": "optimized, nothing held"},
    "h2o_hexs_ci": HEXS | {"orbitals": "h2o_ground"},
    "h2o_hexs_sa4": HEXS | {"orbitals": HELD},
    "h2o_hexs_sa4_free": HEXS | {"orbitals": "optimized, nothing held"},
    "h2o_dexs_ci": DEXS | {"orbitals": "h2o_ground"},
    "nh3_str2_ground": GROUND | {"orbitals": HELD},
    "nh3_str2_ground_free": GROUND | {"orbitals": "optimized, nothing held"},
    "nh3_str2_hexs_ci": HEXS | {"orbitals": "nh3_str2_ground"},
    "nh3_str2_hexs_sa4": HEXS | {"orbitals": HELD},
    "nh3_str2_hexs_sa4_free": HEXS | {"orbitals": "optimized, nothing held"},
}
INACTIVE, RAS = 2, [1, 4, 0]
SUBSPACES = ["RAS1"] + ["RAS2"] * 4
# The active orbitals by their number in the SCF's order, from 1.
START_ORBITALS = {"RAS1": [1], "RAS2": [4, 5, 6, 7], "RAS3": []}
# The issue's bars.
REPRODUCE = 1e-10
REPRODUCE_DIPOLE = 1e-8
CORE_HOLE = 15.0
OCCUPATION = 1e-8
# A denominator below this is a function that refills the 1s: the 1s's
# release is about -20 hartree (O) and -15 (N), every other one's positive.
REFILL = -5.0
CLASSES = ["VJTU", "VJTI", "ATVX", "AIVX", "VJAI", "BVAT", "BJAT", "BJAI"]
NUMBER = r"-?\d+\.\d+(?:[EeDd][+-]?\d+)?"


def modules(text: str) -> list[tuple[str, str, str]]:
    """Each module's name, its section of the log and its return code."""
    pattern = re.compile(
        r"--- Start Module: (\w+) at .*?\n(.*?)--- Stop Module: \1 at [^\n]*"
        r"rc=(\S+) ---",
        re.S,
    )
    return [m.groups() for m in pattern.finditer(text)]


def value(label: str, section: str) -> float:
    m = re.search(re.escape(label) + r"\s*(" + NUMBER + ")", section)
    assert m, label
    return float(m.group(1))


def integer(label: str, section: str) -> int:
    m = re.search(re.escape(label) + r"\s+(\d+)", section)
    assert m, label
    return int(m.group(1))


def text_field(label: str, section: str) -> str:
    m = re.search(re.escape(label) + r"\s+(\S+)", section)
    assert m, label
    return m.group(1)


def floats(line: str) -> list[float]:
    return [float(x) for x in line.split()]


def matrix(header: str, section: str, n: int, symmetric: bool = False) -> list:
    """The n-by-n matrix printed under `header`, rows labelled 1..n under a
    column-label row; a lower triangle when `symmetric`."""
    start = section.index(header) + len(header)
    rows = []
    for line in section[start:].splitlines():
        fields = line.split()
        if not fields:
            if rows:
                break
            continue
        if len(rows) == n:
            break
        if fields[0] == str(len(rows) + 1) and len(fields) > 1 and "." in fields[1]:
            rows.append([float(x) for x in fields[1:]])
    assert len(rows) == n, header
    if symmetric:
        return [[rows[max(i, j)][min(i, j)] for j in range(n)] for i in range(n)]
    return rows


def plain_rows(header: str, section: str, n: int) -> list:
    """The n rows of n numbers printed under `header`, unlabelled."""
    start = section.index(header) + len(header)
    lines = [line for line in section[start:].splitlines() if line.strip()]
    return [floats(line) for line in lines[:n]]


def rasscf(section: str, rc: str) -> dict:
    """A `&RASSCF`'s printed numbers; `converged` is None for a CIOnly run,
    which has no orbital iterations to converge."""
    lines = re.findall(
        r"^\s+(\d+)\s+\d+\s+\d+\s+\d+\s+(-\d+\.\d{8})\s+-?\d\.\d\dE.*$", section, re.M
    )
    iterations = [float(e) for _, e in lines]
    out = {
        "converged": None,
        "iterations": len(iterations),
        "energies": [
            float(e)
            for e in re.findall(
                r"::\s+RASSCF root number\s+\d+ Total energy:\s+(" + NUMBER + ")",
                section,
            )
        ],
        "natural_occupations": [
            floats(row)
            for row in re.findall(
                r"Natural orbitals and occupation numbers for root\s+\d+\s*\n"
                r"\s*sym 1:([^\n]*)",
                section,
            )
        ],
        "csfs": integer("Number of CSFs", section),
    }
    if "Number of highly excited CSFs" in section:
        out["csfs_kept"] = integer("Number of highly excited CSFs", section)
    m = re.search(r"Convergence after\s*(\d+) iterations", section)
    if m:
        out |= {"converged": True, "iterations": int(m.group(1))}
    elif "ERROR: Rasscf energy diverges." in section:
        out |= {"converged": False, "stopped": "Rasscf energy diverges."}
    elif re.search(r"No convergence after\s*\d+ iterations", section):
        out |= {"converged": False, "stopped": "No convergence after 200 iterations"}
    if out["converged"] is not True and iterations:
        out["iteration_energies"] = iterations
    assert out["converged"] is not None or rc == "_RC_ALL_IS_WELL_", rc
    return out


def denominators(section: str, total: float) -> dict:
    """The refilling functions' part of a state's E2 and denominators, from
    the report `WTHR` makes list every first-order function (its orthonormal
    ones, which make H0's diagonal part diagonal within a class)."""
    rows = [
        (m.group(1), *floats(m.group(2)))
        for m in re.finditer(
            r"^(VJTU|VJTI|ATVX|AIVX|VJAI|BVAT|BJAT|BJAI)[PM ] .*?"
            r"((?:\s+-?\d+\.\d{8}){4})$",
            section,
            re.M,
        )
    ]
    # The report is of every function: its contributions add up to E2.
    assert abs(sum(r[4] for r in rows) - total) < 1e-5, "the report is cut"
    refill = [r for r in rows if r[1] < REFILL]
    other = [r for r in rows if r[1] >= REFILL]
    by_class = {
        c: {
            "functions": sum(r[0] == c for r in refill),
            "contribution": round(sum(r[4] for r in refill if r[0] == c), 6),
        }
        for c in CLASSES
        if any(r[0] == c for r in refill)
    }
    small = min(other, key=lambda r: abs(r[1]))
    big = max(other, key=lambda r: abs(r[4]))
    return {
        "functions": len(rows),
        "refill_functions": len(refill),
        "refill_denominators": [
            min((r[1] for r in refill), default=None),
            max((r[1] for r in refill), default=None),
        ],
        "refill_contribution": round(sum(r[4] for r in refill), 6),
        "refill_by_class": by_class,
        "other_negative_denominators": sum(r[1] < 0 for r in other),
        "other_smallest_denominator": [small[0], small[1]],
        "other_largest_contribution": {
            "class": big[0],
            "denominator": big[1],
            "contribution": big[4],
        },
    }


def caspt2(section: str, nroots: int) -> dict:
    case = {
        "type": text_field("Type of calculation", section),
        "fock_operator": text_field("Fock operator", section),
        "ipea": value("IPEA shift", section),
        "imaginary_shift": value("Imaginary shift", section),
        "frozen": integer("Frozen orbitals", section),
        "inactive": integer("Inactive orbitals", section),
        "active": integer("Active orbitals", section),
        "secondary": integer("Secondary orbitals", section),
        # The space its reference vectors and RDMs live in.
        "csfs": integer("Number of CSFs", section),
    }
    states = []
    pieces = re.split(r"\n\s*IT\.\s+VJTU[^\n]*\n-+\n", section)[1:]
    for piece in pieces:
        assert "NOT CONVERGED" not in piece
        table, result = piece.split("FINAL CASPT2 RESULT:", 1)
        last = [x for x in table.splitlines() if re.match(r"\s+\d+\s+-?\d", x)][-1]
        result, report = result.split("Report on small energy denominators", 1)
        shift = re.search(r"Shift correction:\s*(" + NUMBER + ")", result)
        e2 = value("E2 (Non-variational):", result)
        states.append(
            {
                "reference_energy": value("Reference energy:", result),
                "e2_non_variational": e2,
                "shift_correction": float(shift.group(1)) if shift else 0.0,
                "e2_variational": value("E2 (Variational):", result),
                "total_energy": value("Total energy:", result),
                "residual_norm": value("Residual norm:", result),
                "reference_weight": value("Reference weight:", result),
                "class_contributions_1e-6": dict(
                    zip(CLASSES, floats(last)[1:9], strict=True)
                ),
                "denominators": denominators(report, e2),
            }
        )
    assert len(states) == nroots, case["type"]
    case["states"] = states
    xms = case["type"].startswith("XMS")
    if xms:
        n = nroots
        case["f_model_space"] = matrix(
            "H0 in the original model space basis:", section, n
        )
        case["u_xms_rotation"] = matrix("H0 eigenvectors:", section, n)
        case["h_eff"] = matrix(
            "Effective Hamiltonian matrix (Symmetric):", section, n, symmetric=True
        )
        case["h_eff_eigenvectors_rotated_basis"] = plain_rows(
            "Eigenvectors:", section, n
        )
        case["h_eff_eigenvectors_input_states"] = plain_rows(
            "In terms of the input states:", section, n
        )
    case["energies"] = [
        float(e)
        for e in re.findall(
            rf"::\s+{'XMS-' if xms else ''}CASPT2 Root\s+\d+\s+Total energy:\s+("
            + NUMBER
            + ")",
            section,
        )
    ]
    return case


def dipoles(section: str, title: str, n: int) -> np.ndarray:
    """MLTPL 1's three n-by-n matrices printed under `title`."""
    section = section[section.index(title) :]
    out = np.full((3, n, n), np.nan)
    for m in re.finditer(
        r"PROPERTY: MLTPL  1   COMPONENT:\s+(\d)\n[^\n]*\n STATE     :([^\n]*)\n\n"
        r"((?:\s+\d+ [^\n]*\n)+)",
        section,
    ):
        columns = [int(x) - 1 for x in m.group(2).split()]
        block = out[int(m.group(1)) - 1]
        if not np.isnan(block[0, columns[0]]):
            continue
        for line in m.group(3).splitlines():
            row, *entries = line.split()
            block[int(row) - 1, columns] = [float(x) for x in entries]
    assert not np.isnan(out).any(), title
    return out


def rassi(section: str, path: pathlib.Path, energies: list[float]) -> dict:
    """The ground state (state 1) and the roots over shared orbitals: over
    the RASSCF vectors as they are, and over the eigenstates RASSI makes of
    them, which are not the same (README.md, "The RASSI runs")."""
    n = len(energies)
    with h5py.File(path) as h5:
        overlaps = h5["ORIGINAL_OVERLAPS"][()]
        eigen_energies = h5["SFS_ENERGIES"][()]
        eigen_dipoles = h5["SFS_EDIPMOM"][()]
        origin = h5["MLTPL_ORIG"][1].tolist()
    start = section.index("HAMILTONIAN MATRIX FOR THE ORIGINAL STATES:")
    rows = re.findall(r"^ <\s+\d+ \|(.*)$", section[start:], re.M)[:n]
    hamiltonian = [floats(r) for r in rows]
    given = dipoles(section, "FOR THE RASSCF INPUT WAVE FUNCTIONS:", n)
    strength = section[section.index("++ Dipole transition strengths (spin-free") :]
    table = {
        (int(a), int(b)): float(f)
        for a, b, f in re.findall(
            r"^\s+(\d+)\s+(\d+)\s+(\d\.\d{8}E[+-]\d+) ",
            strength[: strength.index("\n--\n")],
            re.M,
        )
    }

    def f(gap: float, mu: np.ndarray) -> float:
        return 2.0 / 3.0 * gap * float(mu @ mu)

    return {
        "states": "1 the ground state, 2 to 5 the HEXS roots",
        "dipole_origin_bohr": origin,
        "input_states": {
            "energies": energies,
            "overlaps": overlaps.tolist(),
            "hamiltonian": hamiltonian,
            "transition_dipoles": given[:, 0, 1:].T.tolist(),
            "oscillator_strengths": [
                f(energies[k] - energies[0], given[:, 0, k]) for k in range(1, n)
            ],
        },
        "eigenstates": {
            "energies": eigen_energies.tolist(),
            "transition_dipoles": eigen_dipoles[:, 0, 1:].T.tolist(),
            "oscillator_strengths": [table[1, k + 1] for k in range(1, n)],
        },
    }


def square(h5: h5py.File, key: str) -> np.ndarray:
    n = round(len(h5[key]) ** 0.5)
    return h5[key][()].reshape(n, n)


def stage_file(work: pathlib.Path, name: str, stage: str) -> pathlib.Path:
    """The stage's `rasscf.h5`, or the one an unconverged last stage left:
    the driver stops there, before the input's copy."""
    path = work / f"{name}.{stage}.rasscf.h5"
    return path if path.exists() else work / f"{name}.rasscf.h5"


def orbitals(work: pathlib.Path, name: str, stage: str) -> dict:
    """The RAS1 orbital's 1s character and each root's occupations."""
    with h5py.File(work / f"{name}.scf.h5") as h5:
        scf_1s = square(h5, "MO_VECTORS")[0]
    with h5py.File(stage_file(work, name, stage)) as h5:
        mo = square(h5, "MO_VECTORS")
        overlap = square(h5, "AO_OVERLAP_MATRIX")
        rdm1 = h5["DENSITY_MATRIX"][()]
    ras1 = mo[INACTIVE]
    return {
        "mo": mo,
        "ras1_1s_coefficient": abs(float(ras1[0])),
        "ras1_overlap_with_scf_1s": abs(float(ras1 @ overlap @ scf_1s)),
        "inactive_overlaps_with_scf_1s": [
            abs(float(x @ overlap @ scf_1s)) for x in mo[:INACTIVE]
        ],
        "subspace_occupations": [np.diag(d).tolist() for d in rdm1],
    }


def ao_functions(path: pathlib.Path) -> list[str]:
    """Each AO of the orbitals' columns: centre, n-th shell of its l, l, m."""
    m = {(0, 0): "s", (1, 1): "px", (1, -1): "py", (1, 0): "pz"}
    with h5py.File(path) as h5:
        labels = [x.decode().strip() for x in h5["CENTER_LABELS"][()]]
        ids = h5["BASIS_FUNCTION_IDS"][()]
    return [f"{labels[c - 1]} {n} {m[int(a), int(b)]}" for c, n, a, b in ids]


def read(rundir: pathlib.Path) -> dict:
    molecules = {k: dict(v) for k, v in MOLECULES.items()}
    references, cases, interactions = {}, {}, {}
    for name, meta in REFERENCES.items():
        mol = next(m for m in MOLECULES if name.startswith(m + "_"))
        work = rundir / name
        inp = (HERE / f"{name}.input").read_text()
        stages = re.findall(r"^\* stage (\S+)", inp, re.M)
        names = re.findall(r"^\* case (\S+)", inp, re.M)
        mods = modules((rundir / f"{name}.log").read_text())
        kinds = [k for k, _, _ in mods]
        expected = ["gateway", "seward", "scf"]
        for tag in re.findall(r"^\* (stage|case|rassi) ", inp, re.M):
            expected.append({"stage": "rasscf", "case": "caspt2"}.get(tag, tag))
        assert kinds == expected, f"{name}: modules {kinds}, not {expected}"
        runs = dict(
            zip(
                stages,
                [rasscf(s, rc) for k, s, rc in mods if k == "rasscf"],
                strict=True,
            )
        )
        main = runs[meta["stage"]]
        orb = orbitals(work, name, meta["stage"])
        molecules[mol]["scf_energy"] = value("Total SCF energy", mods[2][1])
        molecules[mol]["ao_functions"] = ao_functions(work / f"{name}.scf.h5")
        n = meta["roots"]
        aborted = main["converged"] is False and not main["energies"]
        assert aborted or len(main["energies"]) == n, name
        ref = {
            "input": f"{name}.input",
            "multiplicity": 1,
            "electrons": 6,
            "ras": RAS,
            "min_holes": meta["min_holes"],
            "max_holes": meta["max_holes"],
            "weights": [1.0 / n] * n,
            "inactive": INACTIVE,
            "active_subspaces": SUBSPACES,
            "active_start_orbitals": START_ORBITALS,
            "orbitals_are": meta["orbitals"],
            "converged": main["converged"],
        }
        for key in ["stopped", "iterations", "iteration_energies"]:
            if key in main and main["converged"] is not None:
                ref[key] = main[key]
        ref["csfs"] = main["csfs"]
        if "csfs_kept" in main:
            ref["csfs_kept"] = main["csfs_kept"]
        ref["rasscf_energies"] = main["energies"]
        if main["energies"]:
            ref["rasscf_average"] = sum(main["energies"]) / n
        ref["natural_occupations"] = main["natural_occupations"]
        if not aborted:
            ref["subspace_occupations"] = orb["subspace_occupations"]
            for key in [
                "ras1_1s_coefficient",
                "ras1_overlap_with_scf_1s",
                "inactive_overlaps_with_scf_1s",
            ]:
                ref[key] = orb[key]
        if name.endswith(("_ground", "_sa4")):
            ref["mo"] = orb["mo"].tolist()
        references[name] = ref
        sections = [s for k, s, _ in mods if k == "caspt2"]
        for case_name, section in zip(names, sections, strict=True):
            cases[case_name] = {"reference": name, **caspt2(section, n)}
        if "rassi" in kinds:
            ground = orbitals(work, name, "ground_ci")
            interactions[name] = {
                "reference": name,
                "ground_subspace_occupations": ground["subspace_occupations"][0],
                **rassi(
                    mods[-1][1],
                    work / f"{name}.rassi.h5",
                    runs["ground_ci"]["energies"] + main["energies"],
                ),
            }
    return {
        "molecules": molecules,
        "references": references,
        "cases": cases,
        "rassi": interactions,
        "checks": checks(references),
    }


def checks(references: dict) -> dict:
    out = {}
    for name, ref in references.items():
        if name.endswith("_free") or ref["min_holes"] == 0:
            continue
        ground = references[re.sub("_[hd]exs_.*", "_ground", name)]
        gaps = [e - ground["rasscf_energies"][0] for e in ref["rasscf_energies"]]
        target = 2.0 - ref["min_holes"]
        error = max(abs(d[0] - target) for d in ref["subspace_occupations"])
        out[name] = {
            "above_ground": [round(g, 8) for g in gaps],
            "above_ground_bar": CORE_HOLE,
            "ras1_occupation": target,
            "ras1_occupation_error": error,
            "ras1_occupation_bar": OCCUPATION,
            "above_ground_passes": min(gaps) > CORE_HOLE,
            "ras1_occupation_passes": error < OCCUPATION,
        }
    return out


HEADER = {
    "program": "OpenMolcas",
    "version": "v26.10",
    "commit": "32a60dfd712fb951e66e775fd4a515b5b65a5ac3",
    "build": "from source, tag v26.10; conda-forge gcc/gfortran 16.2.0; "
    "LINALG=Internal (reference LAPACK 04b044e0), OPENMP=OFF, MPI=OFF, "
    "HDF5=ON, CMAKE_BUILD_TYPE=Release",
    "run": "pymolcas <name>.input, MOLCAS_NPROCS=1, OMP_NUM_THREADS=2, MOLCAS_MEM=2000",
    "units": "hartree, a.u. of dipole",
}


def leaves(prefix: str, x):
    if isinstance(x, list):
        for i, y in enumerate(x):
            yield from leaves(f"{prefix}[{i}]", y)
    else:
        yield prefix, x


def energies(doc: dict):
    """Every energy in a document, by its path."""
    for name, mol in doc["molecules"].items():
        yield f"molecules.{name}.scf_energy", mol["scf_energy"]
    for name, ref in doc["references"].items():
        for key in ["rasscf_energies", "rasscf_average", "iteration_energies"]:
            yield from leaves(f"references.{name}.{key}", ref.get(key, []))
    for name, case in doc["cases"].items():
        for i, s in enumerate(case["states"]):
            for key in [
                "reference_energy",
                "e2_non_variational",
                "shift_correction",
                "e2_variational",
                "total_energy",
            ]:
                yield f"cases.{name}.states[{i}].{key}", s[key]
        for key in ["energies", "f_model_space", "h_eff"]:
            yield from leaves(f"cases.{name}.{key}", case.get(key, []))
    for name, run in doc["rassi"].items():
        for kind in ["input_states", "eigenstates"]:
            for key in ["energies", "hamiltonian"]:
                yield from leaves(f"rassi.{name}.{kind}.{key}", run[kind].get(key, []))


def dipole_components(doc: dict):
    for name, run in doc["rassi"].items():
        for kind in ["input_states", "eigenstates"]:
            yield from leaves(
                f"rassi.{name}.{kind}.transition_dipoles",
                run[kind]["transition_dipoles"],
            )


def dumps(doc: dict) -> str:
    """JSON with each innermost list on one line."""
    text = json.dumps(doc, indent=1)
    return re.sub(
        r"\[([^\[\]{}]*)\]",
        lambda m: "[" + " ".join(m.group(1).split()) + "]",
        text,
    )


def compare(what: str, committed: dict, rerun: dict, bar: float) -> bool:
    assert committed.keys() == rerun.keys(), f"the rerun's {what} differ in kind"
    # A sign is a phase: a dipole or an off-diagonal is compared by magnitude.
    apart = {k: abs(abs(committed[k]) - abs(rerun[k])) for k in committed}
    bad = [k for k in apart if apart[k] > bar]
    print(
        f"{len(apart)} {what}, largest difference {max(apart.values()):.1e}, "
        f"{len(bad)} over {bar:.0e}"
    )
    for k in bad:
        print(f"  {k}: {committed[k]!r} against {rerun[k]!r}")
    return not bad


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rundir", type=pathlib.Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    doc = {**HEADER, **read(args.rundir)}
    for key, check in doc["checks"].items():
        print(key, json.dumps(check))
    if args.check:
        old = json.loads(OUT.read_text())
        good = compare("energies", dict(energies(old)), dict(energies(doc)), REPRODUCE)
        good &= compare(
            "dipole components",
            dict(dipole_components(old)),
            dict(dipole_components(doc)),
            REPRODUCE_DIPOLE,
        )
        return 0 if good else 1
    OUT.write_text(dumps(doc) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
