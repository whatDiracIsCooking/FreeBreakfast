#!/usr/bin/env python3
"""Run the SCF's paths over the hard cases and print the comparison table.

The source of `docs/programming_model.md`'s hard-case table (#2425): for
each case and each path, a config is written under ``--out``, the
``free-breakfast`` binary runs it, and the row is read back from the run's
own files: the turns (``scf.json``'s ``iterations``, the Fock builds), its
``jk_passes``, the loop's wall time (off the log's stamps, from the
guess's factor to convergence), the converged energy and the stability
check's lowest orbital Hessian eigenvalue (``stability.json``; every
config carries ``[scf.stability]`` at its defaults). A run whose SCF fails,
past ``max_iterations`` among the reasons, is a row naming the error the
binary printed, with its last logged turn; one whose stability check
fails keeps its SCF's row and names the check's error.

Every case is DF-RHF in cc-pVDZ over cc-pVDZ-JKFIT from the SAD guess,
every ``[scf]`` key at its default but the path's. ``--sweep`` runs
``ediis+cdiis`` alone at each ``cdiis_below:ediis_above`` pair given
instead of the paths, the thresholds' calibration. One card, one run at a
time; the release binary first:

    cargo build --locked --release -p fb-steps --bin free-breakfast
    tools/scf_hard_cases.py --out .temp/hard_cases
    tools/scf_hard_cases.py --out .temp/sweep --cases f2,ethylene \\
        --sweep 1e-4:1e-1,1e-5:1e-1,1e-4:1

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"

# The cases: name, geometry.
CASES = {
    "water": "h2o.xyz",
    "benzene": "benzene.xyz",
    "gly10": "gly10.xyz",
    "f2": "f2_stretched.xyz",
    "ethylene": "ethylene_meci856.xyz",
    "n2": "n2_stretched.xyz",
    "c2": "c2_stretched.xyz",
}

# The paths: name, the [scf] keys that make it.
PATHS = {
    "cdiis": {},
    "ediis+cdiis": {"accelerator": "ediis+cdiis"},
    "gdm": {"algorithm": "gdm"},
    "diis+gdm": {"algorithm": "diis+gdm"},
    "trah": {"algorithm": "trah"},
    "diis+trah": {"algorithm": "diis+trah"},
    "cdiis+follow": {"follow_instability": True},
}

ITERATION = re.compile(r"scf: iteration +(\d+) +E = (\S+)")
ERROR = re.compile(r"\[(?:error|critical)\] (?:\[[^]]*\] )?(.*)")
# An error's step suffix, which the row's columns already say.
STEP = re.compile(r" \[step '[^']*'\]$")
# A log line's time, and the lines that open and close the SCF's loop.
STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3})\]")
LOOP_OPEN = "scf: the guess's factor"
LOOP_CLOSE = "scf: converged in"


def toml_value(value: object) -> str:
    """``value`` as a TOML literal: a bool, a number or a string."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(value)


def config(xyz: Path, scf: dict, log_level: str) -> str:
    """The run's config: DF-RHF from SAD, ``scf``'s keys, the stability
    check at its defaults."""
    lines = [
        'calculation = "rhf"',
        'output = "out"',
        f"log_level = {toml_value(log_level)}",
        "[molecule]",
        f"xyz = {toml_value(str(xyz))}",
        "[basis]",
        'name = "cc-pvdz"',
        "[eri]",
        'aux_basis = "cc-pvdz-jkfit"',
        "[scf]",
        *(f"{key} = {toml_value(value)}" for key, value in scf.items()),
        "[scf.stability]",
    ]
    return "\n".join(lines) + "\n"


def loop_seconds(log: str) -> float:
    """The SCF loop's wall time off ``log``'s stamps: from the guess's
    factor to the converged line, a follow's Davidson and its turns among
    it, the stability step after it not. A converged run logs both."""
    stamps = {}
    for line in log.splitlines():
        stamp = STAMP.match(line)
        for key in (LOOP_OPEN, LOOP_CLOSE):
            if stamp and key in line:
                stamps[key] = datetime.fromisoformat(stamp.group(1))
    missing = [key for key in (LOOP_OPEN, LOOP_CLOSE) if key not in stamps]
    if missing:
        raise ValueError(f"the log has no stamped {missing[0]!r} line")
    return (stamps[LOOP_CLOSE] - stamps[LOOP_OPEN]).total_seconds()


def read_run(directory: Path, log: str, status: int) -> dict:
    """The row of the run in ``directory``: the SCF's and the stability
    check's files, each that the run wrote, and the error it printed."""
    out = directory / "out"
    errors = [
        STEP.sub("", m.group(1)) for m in map(ERROR.search, log.splitlines()) if m
    ]
    row: dict = {"status": status, "error": errors[-1] if errors else None}
    if status != 0 and row["error"] is None:
        row["error"] = f"exit {status}"
    scf = out / "scf.json"
    if scf.exists():
        record = json.loads(scf.read_text())
        row.update(
            converged=record["converged"],
            turns=record["iterations"],
            jk_passes=record["jk_passes"],
            macro_iterations=record["macro_iterations"],
            follows=len(record["follows"]),
            follow_unconverged=record.get("follow_unconverged", False),
            energy=record["energy"],
            seconds=loop_seconds(log),
        )
    else:
        turns = ITERATION.findall(log)
        row.update(
            converged=False,
            turns=int(turns[-1][0]) + 1 if turns else None,
            energy=float(turns[-1][1]) if turns else None,
        )
    stability = out / "stability.json"
    if stability.exists():
        record = json.loads(stability.read_text())
        # Each kind checked, `singlet` and `triplet`, keeps its own.
        lowest = min(
            value
            for kind in ("singlet", "triplet")
            if kind in record
            for value in record[kind]["eigenvalues"]
        )
        row.update(lowest=lowest, stable=record["stable"])
    return row


def run(binary: Path, directory: Path, text: str) -> dict:
    """Write ``text`` as ``directory``'s config, run it, its output into
    ``log.txt`` as it goes, and read its row."""
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "run.toml").write_text(text)
    log = directory / "log.txt"
    with log.open("w") as sink:
        done = subprocess.run(
            [str(binary.resolve()), "run.toml"],
            cwd=directory,
            stdout=sink,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return read_run(directory, log.read_text(), done.returncode)


def cell(row: dict) -> list[str]:
    """``row``'s table cells after the case and the path."""
    if not row["converged"]:
        turns = "—" if row["turns"] is None else f"{row['turns']}"
        return [turns, "—", "—", f"failed: {row['error']}", "—"]
    turns = f"{row['turns']}"
    if row["macro_iterations"]:
        turns += f" ({row['macro_iterations']} macro)"
    if row["follows"]:
        turns += f" ({row['follows']} follow{'s' * (row['follows'] > 1)})"
    if row["follow_unconverged"]:
        turns += " (follow's Davidson unconverged)"
    if "lowest" in row:
        stable = "stable" if row["stable"] else "unstable"
        check = f"{row['lowest']:+.2e} {stable}"
    else:
        check = f"check failed: {row['error']}"
    return [
        turns,
        f"{row['jk_passes']}",
        f"{row['seconds']:.2f}",
        f"{row['energy']:.9f}",
        check,
    ]


def table(rows: list[dict], label: str) -> str:
    """The markdown table of ``rows``, each labelled by its ``label`` key."""
    head = ["case", label, "turns", "J/K passes", "SCF s", "E (Eh)", "lowest λ"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in rows:
        cells = [row["case"], row[label], *cell(row)]
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    return "\n".join(lines)


def pairs(text: str) -> list[tuple[float, float]]:
    """``--sweep``'s ``below:above,...`` as threshold pairs."""
    out = []
    for item in text.split(","):
        below, above = item.split(":")
        out.append((float(below), float(above)))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--out", type=Path, required=True, help="the runs' directory, made anew"
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=ROOT / "target" / "release" / "free-breakfast",
        help="the free-breakfast binary (default: the release build)",
    )
    parser.add_argument("--cases", default=",".join(CASES), help="comma-separated")
    parser.add_argument("--paths", default=",".join(PATHS), help="comma-separated")
    parser.add_argument(
        "--sweep",
        type=pairs,
        help="ediis+cdiis alone at each cdiis_below:ediis_above pair",
    )
    parser.add_argument("--log-level", default="info", help="the runs' log_level")
    args = parser.parse_args(argv)

    cases = args.cases.split(",")
    if args.sweep:
        label = "thresholds"
        variants = {
            f"{below:g} / {above:g}": {
                "accelerator": "ediis+cdiis",
                "cdiis_below": below,
                "ediis_above": above,
            }
            for below, above in args.sweep
        }
    else:
        label = "path"
        variants = {name: PATHS[name] for name in args.paths.split(",")}

    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        xyz = DATA / CASES[case]
        for index, (name, scf) in enumerate(variants.items()):
            directory = args.out / case / f"{index}"
            row = run(args.binary, directory, config(xyz, scf, args.log_level))
            row.update(case=case, **{label: name})
            rows.append(row)
            print(table([row], label).splitlines()[-1], file=sys.stderr, flush=True)
    (args.out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(table(rows, label))
    return 0


if __name__ == "__main__":
    sys.exit(main())
