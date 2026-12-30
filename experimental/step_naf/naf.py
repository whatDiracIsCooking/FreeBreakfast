"""Natural auxiliary functions of the carried step's B, counted on the host
(#7705). `README.md` says what it found.

    naf.py count --runs DIR --lrsb DIR --accd FILE [--systems a,b]
                                             the counts into naf.json
    naf.py page                              write tables.md from it

DIR of `--runs` holds ../step_redundancy's runs, one directory a system, and
that of `--lrsb` full L-RSB's energy run (`out/` and `run.log`). FILE is
../step_aux's acCD set at 1e-4 (`aux.py sets`). No card: numpy, scipy and
PySCF's integrals, `uv run --group tools python experimental/step_naf/naf.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pyscf
import scipy.linalg
from pyscf import gto

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "emit"))
from casscf_reference import molecule_reference, tree_rows  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

RECORD, PAGE = HERE / "naf.json", HERE / "tables.md"
SYSTEMS = {
    "psb3": "PSB3 CAS(6,6)",
    "decapentaene": "Decapentaene CAS(10,10)",
    "lrsb-cas10": "The L-RSB geometry, CAS(10,10)",
    "lrsb-cas12": "Full L-RSB, CAS(12,12)",
}
SETS = {"jkfit": "cc-pVDZ-JKFIT", "accd-4": "acCD, 1e-4"}
THRESHOLDS = (1e-2, 1e-3, 1e-4, 1e-5)
BAR = 0.70
# c core, a active, v virtual. The perturbation theory holds B_aa, B_ca, B_va
# and B_cv (docs/nevpt2.md, "Orbitals, pairs and conventions").
BLOCKS = ("cc", "ca", "aa", "cv", "av", "vv")
READ = ("ca", "aa", "cv", "av")
# The pair choices: each one's blocks. The last seven are one class's own X
# and Y, for a projection made again for each class.
CHOICES = {
    "all": BLOCKS,
    "read": READ,
    "Sijrs": ("cv",),
    "Sijr": ("cv", "ca"),
    "Srsi": ("cv", "av"),
    "Srs": ("av",),
    "Sij": ("ca",),
    "Sr": ("av", "aa"),
    "Si": ("ca", "aa"),
}
NAMES = {"all": "every pair", "read": "the pairs the classes read"}
AUX_BLOCK = 128  # aux functions of one integral block, about
PAIR_BLOCK = 20000  # MO pairs of one block of the reconstruction


def read_xyz(path: Path) -> list:
    lines = path.read_text().splitlines()
    rows = [line.split() for line in lines[2 : 2 + int(lines[0])]]
    return [(s, tuple(map(float, r))) for s, *r in rows]


def orbitals(run: Path, xyz: Path, charge: int) -> tuple:
    """(molecule, C in PySCF's AO order and normalization, max |C^T S C - 1|)
    of a run, over the tree's own cc-pVDZ document."""
    atoms = read_xyz(xyz)
    symbols = {s for s, _ in atoms}
    shells = pyscf_basis("cc-pVDZ.json", symbols)
    mol = gto.M(atom=atoms, basis=shells, charge=charge, unit="Angstrom", verbose=0)
    norms_of = molecule_reference().contraction_norms
    norms = np.array([d for s, _ in atoms for d in norms_of(shells[s])])
    tree = np.load(run / "casscf_orbitals.npy")
    c = np.empty_like(tree)
    c[tree_rows(mol, atoms, shells)] = tree * norms[:, None]
    off = c.T @ mol.intor("int1e_ovlp") @ c - np.eye(c.shape[1])
    return mol, c, float(np.abs(off).max())


def fitted_rows(mol, c: np.ndarray, aux_file: Path) -> np.ndarray:
    """B[Q, pq] over the MO pairs p >= q: L^-1 (Q|pq), (P|Q) = L L^T."""
    symbols = {mol.atom_symbol(i) for i in range(mol.natm)}
    aux = gto.M(
        atom=mol.atom,
        basis=pyscf_basis(str(aux_file.resolve()), symbols),
        charge=mol.charge,
        unit=mol.unit,
        verbose=0,
    )
    both = mol + aux
    n_mo = c.shape[1]
    at = aux.ao_loc_nr()
    p, q = np.tril_indices(n_mo)
    b = np.empty((aux.nao, len(p)))
    first = 0
    while first < aux.nbas:
        last = first + 1
        while last < aux.nbas and at[last + 1] - at[first] <= AUX_BLOCK:
            last += 1
        slices = (0, mol.nbas, 0, mol.nbas, mol.nbas + first, mol.nbas + last)
        ints = both.intor("int3c2e", shls_slice=slices)
        for k in range(ints.shape[2]):
            b[at[first] + k] = (c.T @ ints[:, :, k] @ c)[p, q]
        first = last
    low = scipy.linalg.cholesky(aux.intor("int2c2e"), lower=True)
    # Pairs a block at a time, so the solve's copy stays small.
    for start in range(0, b.shape[1], PAIR_BLOCK):
        part = slice(start, start + PAIR_BLOCK)
        b[:, part] = scipy.linalg.solve_triangular(low, b[:, part], lower=True)
    return b


def pair_blocks(n_mo: int, n_core: int, n_act: int) -> tuple:
    """Each pair p >= q's block, as its place in BLOCKS, and its count in a
    sum over that block alone: 2 for p > q of one space, else 1."""
    p, q = np.tril_indices(n_mo)
    space = np.repeat([0, 1, 2], [n_core, n_act, n_mo - n_core - n_act])
    label = np.array([[0, 1, 3], [1, 2, 4], [3, 4, 5]])[space[p], space[q]]
    return label, np.where((space[p] == space[q]) & (p != q), 2.0, 1.0)


def spectrum(w: np.ndarray, naux: int) -> dict:
    """What each threshold keeps of W's eigenvalues, hartree, ascending."""
    kept = [int((w >= t).sum()) for t in THRESHOLDS]
    order = w[::-1]
    return {
        "kept": kept,
        "discarded": [float(np.clip(w[w < t], 0, None).sum()) for t in THRESHOLDS],
        "trace": float(w.sum()),
        "largest": float(w[-1]),
        "smallest": float(w[0]),
        # The threshold that would keep just the bar's share.
        "at_bar": float(order[int(BAR * naux)]),
    }


def rebuilt(b: np.ndarray, pairs: np.ndarray, count: np.ndarray, w, v) -> dict:
    """||B V V^T - B|| with every function kept, over `pairs`, against
    n eps ||B||; and at each threshold the discarded weight again, from the
    rows themselves, and the largest error of any one (pq|rs) over `pairs`.
    That error matrix is positive semidefinite, so its largest element is on
    its diagonal, (pq|pq)."""
    square = whole = 0.0
    again, worst = np.zeros(len(THRESHOLDS)), np.zeros(len(THRESHOLDS))
    for start in range(0, len(pairs), PAIR_BLOCK):
        part = pairs[start : start + PAIR_BLOCK]
        rows = b[:, part].T
        moved = rows @ v
        weight = count[part]
        square += float(weight @ ((moved @ v.T - rows) ** 2).sum(axis=1))
        whole += float(weight @ (rows**2).sum(axis=1))
        for k, t in enumerate(THRESHOLDS):
            lost = (moved[:, w < t] ** 2).sum(axis=1)
            again[k] += float(weight @ lost)
            worst[k] = max(worst[k], float(lost.max()))
    n = b.shape[0]
    return {
        "residual": square**0.5,
        "bar": n * np.finfo(float).eps * whole**0.5,
        "discarded_again": again.tolist(),
        "worst_integral": worst.tolist(),
    }


def count_set(b: np.ndarray, n_mo: int, n_core: int, n_act: int) -> dict:
    naux = b.shape[0]
    label, inside = pair_blocks(n_mo, n_core, n_act)
    parts = {}
    for k, name in enumerate(BLOCKS):
        w = np.zeros((naux, naux))
        at = np.flatnonzero(label == k)
        for start in range(0, len(at), PAIR_BLOCK):
            part = at[start : start + PAIR_BLOCK]
            rows = b[:, part] * np.sqrt(inside[part])
            w += rows @ rows.T
        parts[name] = w
    got = {}
    for choice, blocks in CHOICES.items():
        # W as the issue writes it, over both orders of a pair of two spaces;
        # and with each held block once, which only the counts are kept of.
        ordered = sum(parts[x] * (1 if x[0] == x[1] else 2) for x in blocks)
        w, v = scipy.linalg.eigh(ordered)
        got[choice] = spectrum(w, naux)
        once = scipy.linalg.eigvalsh(sum(parts[x] for x in blocks))
        got[choice]["kept_once"] = [int((once >= t).sum()) for t in THRESHOLDS]
        pairs = np.flatnonzero(np.isin(label, [BLOCKS.index(x) for x in blocks]))
        got[choice]["pairs"] = len(pairs)
        if choice in NAMES:
            two = np.isin(label, [BLOCKS.index(x) for x in ("ca", "cv", "av")])
            got[choice] |= rebuilt(b, pairs, inside * np.where(two, 2, 1), w, v)
    return got


def cmd_count(args) -> None:
    files = {
        "jkfit": ROOT / "data" / "aux_basis" / "cc-pVDZ-JKFIT.json",
        "accd-4": Path(args.accd),
    }
    got = {
        "numpy": np.__version__,
        "pyscf": pyscf.__version__,
        "sha256": {
            k: hashlib.sha256(f.read_bytes()).hexdigest() for k, f in files.items()
        },
        "systems": {},
    }
    for system in args.systems.split(","):
        if system == "lrsb-cas12":
            run = Path(args.lrsb) / "out"
            commit = (Path(args.lrsb) / "run.log").read_text().split()[2]
        else:
            run = Path(args.runs) / system / "converged"
            commit = json.loads(run.with_suffix(".meta.json").read_text())["commit"]
        (xyz,) = run.glob("*.xyz")
        casscf = json.loads((run / "casscf.json").read_text())
        charge = 0 if system == "decapentaene" else 1
        mol, c, off = orbitals(run, xyz, charge)
        if off > 1e-6:
            sys.exit(f"{system}: C^T S C is off 1 by {off:.1e}")
        n_core, n_act = casscf["n_core"], casscf["ncas"]
        row = {
            "commit": commit,
            "orthonormality": off,
            "spaces": [n_core, n_act, c.shape[1] - n_core - n_act],
            "sets": {},
        }
        got["systems"][system] = row
        for name, file in files.items():
            began = time.monotonic()
            b = fitted_rows(mol, c, file)
            row["sets"][name] = {
                "naux": b.shape[0],
                "choices": count_set(b, c.shape[1], n_core, n_act),
                "seconds": round(time.monotonic() - began, 1),
            }
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
            print(
                f"{system} {name}: {row['sets'][name]['seconds']} s, "
                f"peak {peak:.1f} GiB",
                flush=True,
            )
            RECORD.write_text(json.dumps(got, indent=1) + "\n")
            del b


# ---------------------------------------------------------------- the page


def table(head: list, rows: list) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines) + "\n"


def cmd_page(_args) -> None:
    got = json.loads(RECORD.read_text())
    at = [f"{t:.0e}".replace("e-0", "e-") for t in THRESHOLDS]
    out = ["# `step_naf`: the tables\n", "Written by `naf.py page` from `naf.json`.\n"]
    each = [
        (SYSTEMS[s], SETS[a], d["naux"], c, d["choices"][c])
        for s, row in got["systems"].items()
        for a, d in row["sets"].items()
        for c in CHOICES
    ]
    main = [e for e in each if e[3] in NAMES]
    lead = ["System, set, pairs", "Aux functions"]

    def label(e) -> str:
        return f"{e[0]}; {e[1]}; {NAMES.get(e[3], e[3])}"

    out.append("## Functions kept, and their share\n")
    out.append(
        table(
            lead + at,
            [
                [label(e), e[2]] + [f"{k} ({k / e[2]:.1%})" for k in e[4]["kept"]]
                for e in main
            ],
        )
    )
    out.append("## Discarded weight, hartree\n")
    out.append("The sum of W's dropped eigenvalues, beside its trace.\n")
    out.append(
        table(
            ["System, set, pairs", "Trace", *at],
            [
                [label(e), f"{e[4]['trace']:.1f}"]
                + [f"{x:.1e}" for x in e[4]["discarded"]]
                for e in main
            ],
        )
    )
    out.append("## Largest error of one integral (pq|rs), hartree\n")
    out.append(
        table(
            ["System, set, pairs", *at],
            [[label(e)] + [f"{x:.1e}" for x in e[4]["worst_integral"]] for e in main],
        )
    )
    out.append("## The spectrum, and the bar\n")
    out.append("The last column is the threshold that keeps 70 %.\n")
    out.append(
        table(
            ["System, set, pairs", "Smallest", "Largest", "At 70 %"],
            [
                [label(e)]
                + [f"{e[4][k]:.1e}" for k in ("smallest", "largest", "at_bar")]
                for e in main
            ],
        )
    )
    out.append("## Each held block counted once\n")
    out.append("W with a pair of two spaces in one order only: the share kept.\n")
    out.append(
        table(
            ["System, set, pairs", *at],
            [[label(e)] + [f"{k / e[2]:.1%}" for k in e[4]["kept_once"]] for e in main],
        )
    )
    out.append("## One class's own pairs\n")
    out.append("The share kept by a projection made for that class alone.\n")
    out.append(
        table(
            ["System, set, class", "Pairs", *at],
            [
                [label(e), e[4]["pairs"]] + [f"{k / e[2]:.1%}" for k in e[4]["kept"]]
                for e in each
                if e[3] not in NAMES
            ],
        )
    )
    out.append("## Every function kept\n")
    out.append("‖B V Vᵀ - B‖ against n ε ‖B‖, Frobenius.\n")
    out.append(
        table(
            ["System, set, pairs", "Residual", "Bar"],
            [[label(e), f"{e[4]['residual']:.1e}", f"{e[4]['bar']:.1e}"] for e in main],
        )
    )
    out.append("## The orbitals\n")
    out.append(
        table(
            ["System", "Core, active, virtual", "Run's commit", "max \\|CᵀSC - 1\\|"],
            [
                [
                    SYSTEMS[s],
                    ", ".join(map(str, r["spaces"])),
                    r["commit"],
                    f"{r['orthonormality']:.1e}",
                ]
                for s, r in got["systems"].items()
            ],
        )
    )
    PAGE.write_text("\n".join(out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(required=True)
    count = sub.add_parser("count")
    count.add_argument("--runs", required=True)
    count.add_argument("--lrsb", required=True)
    count.add_argument("--accd", required=True)
    count.add_argument("--systems", default=",".join(SYSTEMS))
    count.set_defaults(call=cmd_count)
    sub.add_parser("page").set_defaults(call=cmd_page)
    args = parser.parse_args()
    args.call(args)


if __name__ == "__main__":
    main()
