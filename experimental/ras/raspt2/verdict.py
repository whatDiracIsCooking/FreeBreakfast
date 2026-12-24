#!/usr/bin/env python3
"""The verdict's table, read from the modules' results.

Every number of `README.md`'s "The verdict" is a row here: the question it
answers, what it is, its value and where it is read from, a `results/`
file and a key path into its JSON (`.`-separated, list positions as
integers). No number is typed: `ROWS` names only files and keys, and
`main` prints the table from them, as the README carries it. Run from the
repository root (plain Python, no import of the oracle):

    PYTHONPATH=experimental/ras uv run --frozen python -m raspt2.verdict
"""

from __future__ import annotations

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"

RAS = (
    "nh3_str2_631g_ras121",
    "nh3_str2_631g_ras121_sa2",
    "nh3_cation_631g_ras112",
    "h2o_631g_ras222",
    "nh3_str2_631g_ras121_random",
)
CONTROL = "nh3_str2_631g_cas44"
GATED = (
    "nh3_str2_ras121_ipea0",
    "nh3_str2_ras121_ipea0_shift",
    "nh3_str2_ras121_ipea0_imag",
    "nh3_str2_ras121_ipea0_fc",
    "nh3_cation_ras112_ipea0",
)
XMS = "nh3_str2_ras121_sa2_xms_ipea0"
VARIANTS = ("block/omitted", "whole/omitted", "block/included", "whole/included")


def rows() -> list[tuple[str, str, str]]:
    """(question, what, source): source is `<file>:<key path>`."""
    out = []

    def add(q, what, source):
        out.append((q, what, source))

    # 1. Which H0: the one OpenMolcas computes.
    table = "outside/table.json"
    for v in VARIANTS:
        add(
            "1 H0",
            f"largest E2 miss against OpenMolcas, {v}",
            f"{table}:verdict.{v}.largest_miss",
        )
    for case in GATED:
        for v in ("block/omitted", "whole/omitted"):
            add(
                "1 H0",
                f"{case}, {v}: E2 − OpenMolcas",
                f"{table}:cases.{case}.variants.{v}.0.miss",
            )
    for root in (0, 1):
        base = f"{table}:cases.{XMS}.variants.block/omitted.{root}"
        add(
            "1 H0",
            f"XMS root {root}, H0 block, F_IJ whole: − OpenMolcas",
            f"{base}.miss",
        )
        add(
            "1 H0",
            f"XMS root {root}, H0 block, F_IJ block: − OpenMolcas",
            f"{base}.own_rotation_miss",
        )
    add(
        "1 H0",
        "XMS U, F_IJ whole, against OpenMolcas's",
        f"{table}:xms_matrices.block, F_IJ whole.rotation_miss",
    )
    add(
        "1 H0",
        "XMS U, F_IJ block, against OpenMolcas's",
        f"{table}:xms_matrices.block.rotation_miss",
    )
    add(
        "1 H0",
        "control, every variant: − OpenMolcas",
        f"{table}:control_miss.block/omitted",
    )
    for case in RAS[:3]:
        o = f"oracle/{case}.json:fock"
        add(
            "1 H0",
            f"{case}: ‖(1 − P_RAS) F|0⟩‖, f whole",
            f"{o}.whole.fock_outside_norm",
        )
        add(
            "1 H0",
            f"{case}: ‖(1 − P_RAS) F|0⟩‖, f block",
            f"{o}.block.fock_outside_norm",
        )
    for case in ("nh3_str2_631g_ras121", "h2o_631g_ras222"):
        o = f"oracle/{case}.json:fock.block.rotations"
        add(
            "1 H0",
            f"{case}, block: E2 moved by a rotation within the subspaces",
            f"{o}.within.change",
        )
        add(
            "1 H0",
            f"{case}, block: E2 moved by a rotation across RAS1–RAS2 (CI carried)",
            f"{o}.across.change",
        )

    # 2. The extended space's reach under the block H0.
    for case in RAS:
        r = f"rdm/reach.json:{case}.00"
        add(
            "2 reach",
            f"{case}: dm3 at +1, largest relative miss",
            f"{r}.reach1_state_block.dm3",
        )
        add("2 reach", f"{case}: dm4f (f block) at +1", f"{r}.reach1_state_block.dm4f")
        add(
            "2 reach",
            f"{case}: dm4f (f block) at +1, random vector",
            f"{r}.reach1_random_block.dm4f",
        )
        add(
            "2 reach",
            f"{case}: planted, dm4f (f whole) at +1, random vector",
            f"{r}.reach1_random.dm4f",
        )
        add(
            "2 reach",
            f"{case}: planted, dm4f (f whole) at +1, the state",
            f"{r}.reach1_state.dm4f",
        )
        add("2 reach", f"{case}: planted, dm2 at +0", f"{r}.reach0_state.dm2")
    for k, (ras, limit) in enumerate(
        (r, x)
        for r in ("[2,2,2]", "[4,4,4]", "[6,4,6]", "[8,4,8]", "[10,2,10]")
        for x in (1, 2, 3)
    ):
        add(
            "2 reach",
            f"dimension +2 / +1, {ras} at {limit}/{limit}: avoided",
            f"rdm/dimensions.json:ladder.{k}.plus2_over_plus1",
        )

    # 3. The internal space, under the block H0.
    for case in RAS:
        s = f"internal/{case}.json:fock.block.spans.contracted"
        add("3 internal", f"{case}: E2 included − omitted, f block", f"{s}.difference")
        add(
            "3 internal",
            f"{case}: least internal |D|, f block",
            f"{s}.least_denominator",
        )
        add("3 internal", f"{case}: intruders (|D| < 0.05)", f"{s}.intruders")
        add(
            "3 internal",
            f"{case}: E2 included − omitted, f whole",
            f"internal/{case}.json:fock.whole.spans.contracted.difference",
        )

    # The cut and the denominators against the CAS.
    for case in (*RAS, CONTROL):
        o = f"oracle/{case}.json:fock"
        add("cut", f"{case}: E2 coupled, f block", f"{o}.block.solutions.none.total")
        add("cut", f"{case}: E2 coupled, f whole", f"{o}.whole.solutions.none.total")
    for cls in ("Sij", "Srs", "Sir"):
        for case in (RAS[0], CONTROL):
            add(
                "cut",
                f"{case}: kept {cls}",
                f"oracle/{case}.json:fock.block.solutions.none.kept.{cls}",
            )
    for cls in ("Si", "Sr"):
        for case, fock in (
            (CONTROL, "block"),
            (RAS[0], "whole"),
            (RAS[0], "block"),
            (RAS[1], "block"),
        ):
            add(
                "cut",
                f"{case}, f {fock}: least |D| {cls}",
                f"oracle/{case}.json:fock.{fock}.solutions.none.least_denominator.{cls}",
            )

    # 4. IPEA.
    ipea = f"{table}:cases.nh3_str2_ras121_ipea025.variants"
    add(
        "4 IPEA",
        "IPEA 0.25, block/omitted − OpenMolcas, the reference's orbitals",
        f"{ipea}.block/omitted.0.miss",
    )
    add(
        "4 IPEA",
        "IPEA 0.25, block/omitted − OpenMolcas, quasi-canonical",
        f"{ipea}.block/omitted.0.quasi_canonical_miss",
    )
    add(
        "4 IPEA",
        "IPEA 0.25, whole/omitted − OpenMolcas",
        f"{ipea}.whole/omitted.0.miss",
    )
    for case in ("nh3_str2_631g_ras121", "h2o_631g_ras222"):
        add(
            "4 IPEA",
            f"{case}, block: IPEA E2 moved by a rotation within the subspaces",
            f"oracle/{case}.json:fock.block.rotations.within.ipea_change",
        )

    # What the host checked of the RDM formulas, and what it could not.
    for case in RAS:
        m = f"metrics/{case}.json:largest"
        add("host", f"{case}: S from RDMs, largest relative miss", f"{m}.metric")
        add("host", f"{case}: b from RDMs, largest relative miss", f"{m}.rhs")

    # The goldens, at the chosen H0.
    g = "goldens/goldens.json:cases"
    for case in (*RAS, CONTROL):
        add("goldens", f"{case}: E2, f block", f"{g}.{case}.energies.none.total")
        add(
            "goldens",
            f"{case}: E2 − results/oracle's",
            f"{g}.{case}.oracle_total_miss.none",
        )
    for root in (0, 1):
        add(
            "goldens",
            f"XMS root {root}: H_eff eigenvalue, H0 block, F_IJ whole",
            f"{g}.{RAS[1]}_xms.forms.xms.shifts.none.energies.{root}",
        )
    return out


def read(source: str):
    name, path = source.split(":", 1)
    x = json.loads((RESULTS / name).read_text())
    for key in path.split(".") if path else []:
        x = x[int(key)] if isinstance(x, list) else x[key]
    return x


def shown(x) -> str:
    if isinstance(x, bool) or isinstance(x, int):
        return str(x)
    if x == 0.0:
        return "0"
    if abs(x) >= 10:
        return f"{x:.10g}"
    return f"{x:+.3g}" if abs(x) < 1e-2 else f"{x:.6g}"


def main() -> None:
    print("| Q | What | Value | Read from |")
    print("|---|---|---:|---|")
    for q, what, source in rows():
        what = what.replace("|", "\\|")
        print(f"| {q} | {what} | {shown(read(source))} | `{source}` |")


if __name__ == "__main__":
    main()
