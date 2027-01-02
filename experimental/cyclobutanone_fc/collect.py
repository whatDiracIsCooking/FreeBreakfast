"""The PT2 runs' table: reads `runs/` and writes `pt2.json`.

    python collect.py

Each run is `fbf <name>.toml > runs/<name>.log 2>&1`. The log is read for one
number no file of a run holds, the QD gradient's smallest denominator.
Standard library only.
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
HARTREE_EV = 27.211386245988
EOM_CC3 = {"S1": 4.39, "S2": 6.36}  # J. Chem. Phys. 160, 144305, Table I


def load(run: str, name: str) -> dict:
    return json.loads((RUNS / run / f"{name}.json").read_text())


def excitations(energies: list[float]) -> list[float]:
    return [(e - energies[0]) * HARTREE_EV for e in energies[1:]]


def common(run: str, method: str) -> dict:
    timing, casscf = load(run, "timing"), load(run, "casscf")
    return {
        "card": timing["cards"][0],
        "execute_s": timing["execute"] * 1e-9,
        "pt2_step_s": sum(s["run"] for s in timing["steps"] if s["name"] == method)
        * 1e-9,
        "casscf_ev": excitations(casscf["energies"]),
        "casscf_energy": casscf["energy"],
    }


def nevpt2(run: str) -> dict:
    record = load(run, "nevpt2")
    qd = record["quasi_degenerate"]
    return {
        **common(run, "nevpt2"),
        "frozen_core": record["frozen_core"],
        "energies": qd["energies"],
        "ev": excitations(qd["energies"]),
        "vectors": qd["vectors"],
        "effective_hamiltonian": qd["effective_hamiltonian"],
    }


def gradient(run: str) -> dict:
    log = (RUNS / f"{run}.log").read_text()
    found = re.findall(r"QD state \d+ of .*smallest denominator (\S+)", log)
    return {
        **common(run, "nevpt2_response"),
        "energies": load(run, "gradient")["eigenvalues"],
        "smallest_denominator": float(found[-1]),
    }


def caspt2(run: str) -> dict:
    if not (RUNS / run / "caspt2.json").exists():
        log = (RUNS / f"{run}.log").read_text()
        return {"refused": re.findall(r"\[error\] \[\S+\] (.*)", log)[-1]}
    record = load(run, "caspt2")
    many = record["multistate"]
    return {
        **common(run, "caspt2"),
        "frozen_core": record["frozen_core"],
        "imaginary_shift": record["imaginary_shift"],
        "ipea": record["ipea"],
        "energies": many["energies"],
        "ev": excitations(many["energies"]),
        "vectors_over_roots": many["vectors_original"],
        "reference_weights": [r["weight"] for r in record["roots"]],
        # D + sigma(D): unshifted where imaginary_shift is 0, else never
        # under twice the shift.
        "least_shifted_denominators": [r["least_denominator"] for r in record["roots"]],
    }


def largest_gap(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def main() -> None:
    out: dict = {}
    for n in (3, 4):
        out[f"sa{n}_nevpt2"] = nevpt2(f"sa{n}_nevpt2")
        out[f"sa{n}_nevpt2_gradient"] = gradient(f"sa{n}_nevpt2_gradient")
        for tag in ("", "_imag"):
            out[f"sa{n}_caspt2{tag}"] = caspt2(f"sa{n}_caspt2{tag}")
    out["sa3_nevpt2_hip"] = nevpt2("sa3_nevpt2_hip")
    three, four = out["sa3_nevpt2"], out["sa4_nevpt2"]
    out["bars"] = {
        "s2_against_eom_cc3_ev": [r["ev"][1] - EOM_CC3["S2"] for r in (three, four)],
        "s1_against_eom_cc3_ev": [r["ev"][0] - EOM_CC3["S1"] for r in (three, four)],
        "smallest_denominator": [
            out[f"sa{n}_nevpt2_gradient"]["smallest_denominator"] for n in (3, 4)
        ],
        "casscf_s1_s2_gap_ev": [
            r["casscf_ev"][1] - r["casscf_ev"][0] for r in (three, four)
        ],
        "sa4_minus_sa3_ev": [four["ev"][k] - three["ev"][k] for k in (0, 1)],
    }
    out["checks"] = {
        "gradient_against_energy_run": [
            largest_gap(
                out[f"sa{n}_nevpt2"]["energies"],
                out[f"sa{n}_nevpt2_gradient"]["energies"],
            )
            for n in (3, 4)
        ],
        "hip_against_cuda": largest_gap(
            three["energies"], out["sa3_nevpt2_hip"]["energies"]
        ),
    }
    (HERE / "pt2.json").write_text(json.dumps(out, indent=1) + "\n")
    print("| Run | Card | S1, eV | S2, eV | Execute, s | PT2 step, s |")
    print("|---|---|---:|---:|---:|---:|")
    for name, row in out.items():
        if "refused" in row:
            print(f"| {name} | refused: {row['refused']} | | | | |")
        elif name not in ("bars", "checks"):
            ev = row.get("ev") or excitations(row["energies"])
            print(
                f"| {name} | {row['card']} | {ev[0]:.3f} | {ev[1]:.3f} "
                f"| {row['execute_s']:.1f} | {row['pt2_step_s']:.1f} |"
            )
    print(json.dumps({"bars": out["bars"], "checks": out["checks"]}, indent=1))


if __name__ == "__main__":
    main()
