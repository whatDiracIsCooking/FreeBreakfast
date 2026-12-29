#!/usr/bin/env python3
"""LiF through its neutral-ionic avoided crossing, how far the two theories
differ per class away from any crossing, and what the uniform one costs
(#4331, the realistic molecule and the rest of the answer).

Subcommands, run from the repository root on the host:

    OMP_NUM_THREADS=2 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/scan.py lif
    ... scan.py classes
    ... scan.py cost

- `lif`: LiF, cc-pVDZ over cc-pVDZ-acCD-6-6 (the tree's generated fitting
  set for cc-pVDZ; cc-pVDZ-JKFIT has no Li), DF-SA2-CASSCF(2,2) over the
  sigma pair (the highest occupied and lowest virtual sigma orbitals of
  each point's own RHF: a CASSCF continued from the previous point's
  orbitals breaks the axial symmetry and takes a Pi state as its second
  root), at equal weights, R = 4 to 14 bohr every 0.5 (the CASSCF's
  crossing is near 6 bohr, so the issue's 6 to 14 is extended inward to
  bracket it); both theories at each point.
  `results/lif.csv`.
- `classes`: per class, the largest difference between the theories'
  couplings (C + C^T) / 2 and the eigenvalues' difference, on the two
  brute-force cases (`states.py`) and LiF's end points.
  `results/classes.json`.
- `cost`: per class the per-root dimension d, the uniform matrix n d, the
  off-root K blocks the uniform theory needs, and the host wall time of the
  pair blocks (on-root and off-root apart) and of each theory's solves, on
  the brute-force cases, LiF at 6 bohr and PSB3 at its point.
  `results/cost.json`.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import time

import artifact
import numpy
import states
import uniform

ref = states.ref
RESULTS = artifact.RESULTS
LIF_AUX = "cc-pVDZ-acCD-6-6"
LIF_R = numpy.arange(4.0, 14.0 + 1e-9, 0.5)
HALF = [0.5, 0.5]
# The generator's own CONV_TOL_GRAD: LiF's tight mc1step stalls at |g| of
# 1.7e-8 with the energy settled to 1e-15 (5 bohr), so #4354's 1e-8 is not
# reachable there.
LIF_GRAD = 1e-7


@contextlib.contextmanager
def degenerate_allowed():
    """The generator's `sa_canonical` refuses two canonical core (or
    virtual) energies within DEGENERATE, so that its committed data do not
    depend on the eigensolver's gauge in a degenerate pair. LiF's F 2p pi
    pair (and every pi pair of virtuals) is degenerate by symmetry, and
    PC-NEVPT2 is invariant under a rotation within a degenerate core or
    virtual pair (`checks/sc_rotation.py` measures SC's at 1e-8 to 2e-7
    Eh, the eigensolver's gauge), far below the
    differences tabled here. The module's threshold is lowered for the
    call, never edited."""
    saved = ref.DEGENERATE
    ref.DEGENERATE = -numpy.inf
    try:
        yield
    finally:
        ref.DEGENERATE = saved


def lif_build(name, mol, mo):
    with degenerate_allowed():
        return artifact.build_state(
            name,
            mol,
            (2, 2),
            HALF,
            mo,
            aux=LIF_AUX,
            conv_tol_grad=LIF_GRAD,
            loose=True,
        )


def lif_molecule(r: float):
    return artifact.molecule(
        [("Li", (0.0, 0.0, 0.0)), ("F", (0.0, 0.0, float(r)))], unit="Bohr"
    )


def sigma_weight(mol, c: numpy.ndarray) -> numpy.ndarray:
    """Each orbital's weight on the AOs symmetric about the bond (s, pz,
    dz^2), over its whole weight, in the AO metric."""
    labels = [lab.split()[-1] for lab in mol.ao_labels()]
    sigma = numpy.array([lab.endswith(("s", "pz", "dz^2")) for lab in labels])
    s = mol.intor("int1e_ovlp")
    sc = s @ c
    full = numpy.einsum("ui,ui->i", c, sc)
    part = numpy.einsum("ui,ui->i", c[sigma], sc[sigma])
    return part / full


def lif_start(mol) -> numpy.ndarray:
    """The RHF's orbitals with the highest occupied and the lowest virtual
    sigma orbitals moved to the CAS(2,2)'s two places."""
    mf = ref.scf.RHF(mol)
    mf.conv_tol, mf.verbose = 1e-10, 0
    mf.kernel()
    assert mf.converged
    nocc = mol.nelectron // 2
    w = sigma_weight(mol, mf.mo_coeff)
    occ = [i for i in range(nocc) if w[i] > 0.99]
    vir = [i for i in range(nocc, len(w)) if w[i] > 0.99]
    homo, lumo = occ[-1], vir[0]
    order = [i for i in range(nocc) if i != homo] + [homo, lumo]
    order += [i for i in range(nocc, len(w)) if i != lumo]
    return mf.mo_coeff[:, order]


def lif(args) -> None:
    rows = []
    for r in LIF_R:
        mol = lif_molecule(r)
        start = time.perf_counter()
        state, rdms, _, _seconds = lif_build(f"lif_{r:.1f}", mol, lif_start(mol))
        w = sigma_weight(mol, state.mo[:, state.casci.ncore : state.casci.ncore + 2])
        out = artifact.theories(state, rdms)
        row = {"r_bohr": float(r)}
        for i in range(2):
            row[f"cas{i}"] = float(state.energies[i])
            row[f"conv{i}"] = float(out["conventional"]["eigenvalues"][i])
            row[f"uni{i}"] = float(out["uniform"]["eigenvalues"][i])
        row["gap_cas"] = row["cas1"] - row["cas0"]
        row["gap_conv"] = row["conv1"] - row["conv0"]
        row["gap_uni"] = row["uni1"] - row["uni0"]
        row["uni_minus_conv"] = max(
            abs(row[f"uni{i}"] - row[f"conv{i}"]) for i in range(2)
        )
        # The reference pair's mixing in each theory's H_eff: the lower
        # eigenvector's weight on CASSCF root 1.
        for label in ("conventional", "uniform"):
            row[f"mix_{label[:4]}"] = float(out[label]["eigenvectors"][1, 0] ** 2)
        row["sigma_weight_min"] = float(w.min())
        row["refusals"] = len(out["conventional"]["refusals"]) + len(
            out["uniform"]["refusals"]
        )
        row["seconds"] = time.perf_counter() - start
        rows.append(row)
        print(
            f"R {r:4.1f}: gap cas {row['gap_cas']:.6f} conv {row['gap_conv']:.6f} "
            f"uni {row['gap_uni']:.6f}; |uni-conv| {row['uni_minus_conv']:.2e}; "
            f"sigma {w.min():.3f}; {row['seconds']:.0f} s",
            flush=True,
        )
        artifact.write_csv(RESULTS / "lif.csv", rows)


def class_difference(state, rdms) -> dict:
    out = artifact.theories(state, rdms)
    uni, conv = out["uniform"], out["conventional"]
    diff = {}
    for key, k in ref.CLASSES_INDEX.items():
        cu = uni["couplings"][:, :, k]
        cc = conv["couplings"][:, :, k]
        d = 0.5 * (cu + cu.T) - 0.5 * (cc + cc.T)
        diff[key] = {
            "diagonal": float(numpy.abs(numpy.diag(d)).max()),
            "off_diagonal": float(numpy.abs(d - numpy.diag(numpy.diag(d))).max()),
        }
    return {
        "classes": diff,
        "eigenvalues_uniform": uni["eigenvalues"].tolist(),
        "eigenvalues_conventional": conv["eigenvalues"].tolist(),
        "eigenvalue_difference": float(
            numpy.abs(uni["eigenvalues"] - conv["eigenvalues"]).max()
        ),
        "refusals": uni["refusals"] + conv["refusals"],
    }


def cases():
    """(name, state, rdms) for the brute-force cases and LiF's end points."""
    for name in states.CASES:
        case = states.load(name)
        yield name, case.state, case.rdms
    for r in (4.0, 14.0):
        mol = lif_molecule(r)
        state, rdms, _, _ = lif_build(f"lif_{r:.1f}", mol, lif_start(mol))
        yield f"lif_{r:.0f}bohr", state, rdms


def classes(args) -> None:
    result = {}
    for name, state, rdms in cases():
        result[name] = class_difference(state, rdms)
        print(name, json.dumps(result[name]["classes"]), flush=True)
        print(f"  eigenvalues differ by {result[name]['eigenvalue_difference']:.3e}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "classes.json").write_text(json.dumps(result, indent=1) + "\n")


def cost_of(state, rdms) -> dict:
    n = len(state.ci)
    blk = state.blocks
    start = time.perf_counter()
    pairs = {(i, i): uniform.pair_blocks(blk, rdms[i, i], 1.0) for i in range(n)}
    on_root = time.perf_counter() - start
    start = time.perf_counter()
    for i in range(n):
        for j in range(n):
            if i != j:
                pairs[i, j] = uniform.pair_blocks(blk, rdms[i, j], 0.0)
    off_root = time.perf_counter() - start
    timings = {"pairs_on_root": on_root, "pairs_off_root": off_root}
    reports = {}
    for label, block in (("uniform", False), ("conventional", True)):
        start = time.perf_counter()
        out = uniform.effective_hamiltonian(state, rdms, block=block, pairs=pairs)
        timings[label] = time.perf_counter() - start
        reports[label] = out["report"]
    sizes = {}
    for key in uniform.KEYS:
        d = reports["conventional"][key][0]["dim"]
        sizes[key] = {
            "d": d,
            "uniform_dim": reports["uniform"][key][0]["dim"],
            "off_root_blocks": n * (n - 1),
            "kept_uniform": reports["uniform"][key][0].get("kept"),
            "kept_conventional": [r.get("kept") for r in reports["conventional"][key]],
        }
    return {"nroots": n, "classes": sizes, "seconds": timings}


def cost(args) -> None:
    result = {}
    todo = list(itertools.islice(cases(), 3))  # brute-force cases, LiF at 6
    atoms = artifact.read_xyz(artifact.PSB3 / "meci.xyz")
    state, rdms, _, _ = artifact.build_state(
        "psb3_meci", artifact.molecule(atoms, 1), artifact.CAS, artifact.THIRD
    )
    todo.append(("psb3_meci", state, rdms))
    for name, state, rdms in todo:
        result[name] = cost_of(state, rdms)
        print(name, json.dumps(result[name]), flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "cost.json").write_text(json.dumps(result, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("lif", "classes", "cost"))
    args = parser.parse_args()
    {"lif": lif, "classes": classes, "cost": cost}[args.command](args)


if __name__ == "__main__":
    main()
