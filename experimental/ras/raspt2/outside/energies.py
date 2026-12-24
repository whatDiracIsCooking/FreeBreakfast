"""Writes `energies.json` from the OpenMolcas logs of this directory's
inputs, or checks a rerun's logs against it (README.md, "What was run").

    python experimental/ras/raspt2/outside/energies.py <logdir>
    python experimental/ras/raspt2/outside/energies.py --check <logdir>

`<logdir>` holds `<name>.log` for each `<name>.input` here, each the
`pymolcas <name>.input -oe <name>.log` of it. `--check` reads a rerun's
logs and fails unless every energy in the committed file is reproduced
within 1e-10 hartree, the last printed digit, and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "energies.json"
SOURCE = "tools/emit/rasscf_reference.py"

# The references: the input that makes each, its RAS split and limits,
# and the CASSCF over the same four orbitals its limits are measured
# against (docs/rasscf.md's BINDS, 1e-5 hartree).
REFERENCES = {
    "nh3_str2_ras121": {
        "geometry": f"{SOURCE}'s STRETCHED_AMMONIA",
        "prototype": "nh3_str2_631g_ras121",
        "charge": 0,
        "multiplicity": 1,
        "ras": [1, 2, 1],
        "max_holes": 1,
        "max_electrons": 1,
        "weights": [1.0],
        "control": "nh3_str2_cas44",
    },
    "nh3_str2_ras121_sa2": {
        "geometry": f"{SOURCE}'s STRETCHED_AMMONIA",
        "prototype": "nh3_str2_631g_ras121_sa2",
        "charge": 0,
        "multiplicity": 1,
        "ras": [1, 2, 1],
        "max_holes": 1,
        "max_electrons": 1,
        "weights": [0.5, 0.5],
        "control": "nh3_str2_cas44_sa2",
    },
    "nh3_cation_ras112": {
        "geometry": f"{SOURCE}'s AMMONIA",
        "prototype": "nh3_cation_631g_ras112",
        "charge": 1,
        "multiplicity": 2,
        "ras": [1, 1, 2],
        "max_holes": 1,
        "max_electrons": 1,
        "weights": [1.0],
        "control": "nh3_cation_cas34",
    },
    "nh3_str2_cas44_ras": {
        "geometry": f"{SOURCE}'s STRETCHED_AMMONIA",
        "charge": 0,
        "multiplicity": 1,
        "ras": [0, 4, 0],
        "max_holes": 0,
        "max_electrons": 0,
        "weights": [1.0],
    },
    "nh3_str2_cas44": {
        "geometry": f"{SOURCE}'s STRETCHED_AMMONIA",
        "charge": 0,
        "multiplicity": 1,
        "ras": [0, 4, 0],
        "weights": [1.0],
    },
    "nh3_str2_cas44_sa2": {
        "geometry": f"{SOURCE}'s STRETCHED_AMMONIA",
        "charge": 0,
        "multiplicity": 1,
        "ras": [0, 4, 0],
        "weights": [0.5, 0.5],
    },
    "nh3_cation_cas34": {
        "geometry": f"{SOURCE}'s AMMONIA",
        "charge": 1,
        "multiplicity": 2,
        "ras": [0, 4, 0],
        "weights": [1.0],
    },
}
INACTIVE = 3
# The issue's bars.
BINDS = 1e-5
CONTROL = 1e-9
REPRODUCE = 1e-10
CLASSES = ["VJTU", "VJTI", "ATVX", "AIVX", "VJAI", "BVAT", "BJAT", "BJAI"]
NUMBER = r"-?\d+\.\d+(?:[EeDd][+-]?\d+)?"


def modules(text: str) -> list[tuple[str, str]]:
    """Each module's name and its section of the log, in order."""
    pattern = re.compile(
        r"--- Start Module: (\w+) at .*?\n(.*?)--- Stop Module: \1 at [^\n]*"
        r"rc=_RC_ALL_IS_WELL_",
        re.S,
    )
    return [(m.group(1), m.group(2)) for m in pattern.finditer(text)]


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
    rows = []
    for line in section[start:].splitlines():
        fields = line.split()
        if fields:
            rows.append([float(x) for x in fields])
        if len(rows) == n:
            break
    return rows


def rasscf(section: str) -> dict:
    energies = [
        float(e)
        for e in re.findall(
            r"::\s+RASSCF root number\s+\d+ Total energy:\s+(" + NUMBER + ")", section
        )
    ]
    occupations = []
    for m in re.finditer(
        r"Natural orbitals and occupation numbers for root\s+\d+\s*\n\s*sym 1:([^\n]*)",
        section,
    ):
        occupations.append([float(x) for x in m.group(1).split()])
    assert re.search(r"Convergence after\s*\d+ iterations", section), "no convergence"
    # The final orbitals' occupations, the first block of columns of the
    # orbital printout (orbitals 1 on).
    block = section[section.index("Pseudonatural active orbitals") :]
    orbital = re.search(r"Occ\. No\.([^\n]*)", block).group(1).split()
    return {
        "energies": energies,
        "occupations": occupations,
        "orbital_occupations": [float(x) for x in orbital],
        "iterations": int(re.search(r"Convergence after\s*(\d+)", section).group(1)),
    }


def caspt2(section: str, nroots: int) -> dict:
    spec = {
        "type": text_field("Type of calculation", section),
        "fock_operator": text_field("Fock operator", section),
        "ipea": value("IPEA shift", section),
        "real_shift": value("Real shift", section),
        "imaginary_shift": value("Imaginary shift", section),
        "frozen": integer("Frozen orbitals", section),
        "inactive": integer("Inactive orbitals", section),
        "active": integer("Active orbitals", section),
        "secondary": integer("Secondary orbitals", section),
    }
    states = []
    tables = re.findall(
        r"IT\.\s+VJTU.*?\n-+\n(.*?)\n-+\n\s*FINAL CASPT2 RESULT:"
        r"(.*?)Reference weight:\s*(" + NUMBER + ")",
        section,
        re.S,
    )
    for table, result, weight in tables:
        last = table.strip().splitlines()[-1].split()
        contributions = dict(zip(CLASSES, (float(x) for x in last[1:9]), strict=True))
        shift = re.search(r"Shift correction:\s*(" + NUMBER + ")", result)
        states.append(
            {
                "reference_energy": value("Reference energy:", result),
                "e2_non_variational": value("E2 (Non-variational):", result),
                "shift_correction": float(shift.group(1)) if shift else 0.0,
                "e2_variational": value("E2 (Variational):", result),
                "total_energy": value("Total energy:", result),
                "residual_norm": value("Residual norm:", result),
                "reference_weight": float(weight),
                "class_contributions_1e-6": contributions,
            }
        )
    case = {**spec, "states": states}
    if spec["type"].startswith("XMS"):
        n = nroots
        case["f_model_space"] = matrix(
            "H0 in the original model space basis:", section, n
        )
        case["u_xms_rotation"] = matrix("H0 eigenvectors:", section, n)
        case["h_eff"] = matrix(
            "Effective Hamiltonian matrix (Symmetric):", section, n, symmetric=True
        )
        case["energies"] = [
            float(e)
            for e in re.findall(
                r"::\s+XMS-CASPT2 Root\s+\d+\s+Total energy:\s+(" + NUMBER + ")",
                section,
            )
        ]
        case["h_eff_eigenvectors_rotated_basis"] = plain_rows(
            "Eigenvectors:", section, n
        )
        case["h_eff_eigenvectors_input_states"] = plain_rows(
            "In terms of the input states:", section, n
        )
    else:
        case["energies"] = [
            float(e)
            for e in re.findall(
                r"::\s+CASPT2 Root\s+\d+\s+Total energy:\s+(" + NUMBER + ")", section
            )
        ]
    return case


def read(logdir: pathlib.Path) -> dict:
    references, cases = {}, {}
    for name, meta in REFERENCES.items():
        inp = (HERE / f"{name}.input").read_text()
        names = re.findall(r"^\* case (\S+)", inp, re.M)
        text = (logdir / f"{name}.log").read_text()
        mods = modules(text)
        kinds = [k for k, _ in mods]
        expected = ["gateway", "seward", "scf"]
        expected += ["rasscf"] * inp.count("&RASSCF") + ["caspt2"] * len(names)
        assert kinds == expected, f"{name}: modules {kinds}, not {expected}"
        scf = mods[2][1]
        ras = [rasscf(s) for k, s in mods if k == "rasscf"]
        main = ras[-1]
        nroots = len(meta["weights"])
        assert len(main["energies"]) == nroots, name
        n1, n2, n3 = meta["ras"]
        ref = {
            "input": f"{name}.input",
            **{k: v for k, v in meta.items() if k != "control"},
            "inactive": INACTIVE,
            "scf": "uhf" if meta["multiplicity"] > 1 else "rhf",
            "scf_energy": value("Total SCF energy", scf),
        }
        if len(ras) == 2:
            # The cation's ROHF, a RASSCF of one electron in one orbital.
            ref["rohf_energy"] = ras[0]["energies"][0]
        ref["rasscf_energies"] = main["energies"]
        ref["rasscf_average"] = sum(
            w * e for w, e in zip(meta["weights"], main["energies"], strict=True)
        )
        ref["rasscf_iterations"] = main["iterations"]
        # Each root's natural orbitals, over the whole active space.
        ref["natural_occupations"] = main["occupations"]
        # The final orbitals' occupations, the 1-RDM of the weighted roots
        # diagonalized within each subspace apart (4 decimals as printed),
        # in `active_subspaces`' order.
        ncas = n1 + n2 + n3
        ref["subspace_occupations"] = main["orbital_occupations"][
            INACTIVE : INACTIVE + ncas
        ]
        # The active orbitals in the log's order, RAS1, RAS2, RAS3, each
        # drawn by RASSCF from the start orbitals in that order: orbitals
        # 4, then 5 on, numbered from 1 over the start's.
        ref["active_subspaces"] = ["RAS1"] * n1 + ["RAS2"] * n2 + ["RAS3"] * n3
        ref["active_start_orbitals"] = {
            "RAS1": list(range(INACTIVE + 1, INACTIVE + 1 + n1)),
            "RAS2": list(range(INACTIVE + 1 + n1, INACTIVE + 1 + n1 + n2)),
            "RAS3": list(range(INACTIVE + 1 + n1 + n2, INACTIVE + 1 + n1 + n2 + n3)),
        }
        references[name] = ref
        for case_name, (_, section) in zip(
            names, [m for m in mods if m[0] == "caspt2"], strict=True
        ):
            cases[case_name] = {"reference": name, **caspt2(section, nroots)}
    checks = {}
    for name, meta in REFERENCES.items():
        if "control" in meta:
            binds = (
                references[name]["rasscf_average"]
                - (references[meta["control"]]["rasscf_average"])
            )
            checks[f"{name}_binds"] = {
                "control": meta["control"],
                "rasscf_minus_casscf": round(binds, 10),
                "bar": BINDS,
                "passes": binds > BINDS,
            }
    e2 = [
        cases[c]["states"][0]["e2_variational"]
        for c in ["nh3_str2_cas44_ras_ipea0", "nh3_str2_cas44_ipea0"]
    ]
    checks["control_e2"] = {
        "cases": ["nh3_str2_cas44_ras_ipea0", "nh3_str2_cas44_ipea0"],
        "difference": round(e2[0] - e2[1], 10),
        "bar": CONTROL,
        "passes": abs(e2[0] - e2[1]) < CONTROL,
    }
    return {"references": references, "cases": cases, "checks": checks}


HEADER = {
    "program": "OpenMolcas",
    "version": "v26.10",
    "commit": "32a60dfd712fb951e66e775fd4a515b5b65a5ac3",
    "build": "from source, tag v26.10; conda-forge gcc/gfortran 16.2.0; "
    "LINALG=Internal (reference LAPACK 04b044e0), OPENMP=OFF, MPI=OFF, "
    "HDF5=ON, CMAKE_BUILD_TYPE=Release",
    "run": "pymolcas <name>.input, MOLCAS_NPROCS=1, OMP_NUM_THREADS=2, MOLCAS_MEM=2000",
    "units": "hartree",
}


def energies(doc: dict):
    """Every energy in a document, by its path."""
    for name, ref in doc["references"].items():
        for key in ["scf_energy", "rohf_energy", "rasscf_average"]:
            if key in ref:
                yield f"references.{name}.{key}", ref[key]
        for i, e in enumerate(ref["rasscf_energies"]):
            yield f"references.{name}.rasscf_energies[{i}]", e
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
        for i, e in enumerate(case["energies"]):
            yield f"cases.{name}.energies[{i}]", e
        for key in ["f_model_space", "h_eff"]:
            for i, row in enumerate(case.get(key, [])):
                for j, e in enumerate(row):
                    yield f"cases.{name}.{key}[{i}][{j}]", e


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logdir", type=pathlib.Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    doc = {**HEADER, **read(args.logdir)}
    if args.check:
        committed = dict(energies(json.loads(OUT.read_text())))
        rerun = dict(energies(doc))
        assert committed.keys() == rerun.keys(), "the rerun's energies differ in kind"
        worst = max(abs(committed[k] - rerun[k]) for k in committed)
        bad = [k for k in committed if abs(committed[k] - rerun[k]) > REPRODUCE]
        print(
            f"{len(committed)} energies, largest difference {worst:.1e} Eh, "
            f"{len(bad)} over {REPRODUCE:.0e}"
        )
        for k in bad:
            print(f"  {k}: {committed[k]!r} against {rerun[k]!r}")
        return 1 if bad else 0
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    for key, check in doc["checks"].items():
        print(key, json.dumps(check))
    return 0


if __name__ == "__main__":
    sys.exit(main())
