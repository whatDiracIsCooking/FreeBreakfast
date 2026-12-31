"""Natural virtual orbitals for `virtuals.py`'s natural cut (#7703).
`README.md` says what they are.

    natural.py --system S       runs/<S>/rotated/ from runs/<S>/converged/

The density is D_ab = 2 sum_ijc w_i w_j t_ij^ac (2 t_ij^bc - t_ij^cb), t MP2's
amplitudes over the state-averaged Fock F: i and j over the core (w = 1) and
the active natural orbitals (w half the occupation n), c over the virtuals. A
core or virtual orbital's energy is F's eigenvalue. An active one's is its
Koopmans ionization, the generalized Fock matrix's diagonal over n: F's own
diagonal puts the weakly occupied ones above the lowest virtuals.
`rotated/` is the converged run's files with the virtual columns of C turned
to D's eigenvectors, the largest occupation first, and `natural.json`: the
occupations and the checks. No card, and PySCF:
`uv run --group tools python experimental/step_virtuals/natural.py`.
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import scf
from pyscf.fci import cistring, direct_spin1

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "step_naf"))
from naf import fitted_rows, orbitals  # noqa: E402

CHARGE = {"psb3": 1, "decapentaene": 0, "lrsb-cas10": 1}
AUX = ROOT / "data" / "aux_basis" / "cc-pVDZ-JKFIT.json"


def square(b: np.ndarray, n: int, columns: np.ndarray) -> np.ndarray:
    """B[Q, p, columns] of B[Q, p >= q]."""
    p = np.arange(n)[:, None]
    high, low = np.maximum(p, columns), np.minimum(p, columns)
    return b[:, high * (high + 1) // 2 + low]


def averaged_fock(mol, c: np.ndarray, b: np.ndarray, gamma: np.ndarray, n_core: int):
    """F = h + J - K/2 in C's orbitals, of the core and the active 1-RDM."""
    n, a = c.shape[1], len(gamma)
    f = c.T @ scf.hf.get_hcore(mol) @ c
    rows = square(b, n, np.arange(n_core + a))
    d = np.zeros((n_core + a, n_core + a))
    d[:n_core, :n_core] = 2 * np.eye(n_core)
    d[n_core:, n_core:] = gamma
    fitted = np.einsum("Qij,ij->Q", rows[:, : n_core + a], d, optimize=True)
    p, q = np.tril_indices(n)
    j = np.zeros((n, n))
    j[p, q] = j[q, p] = fitted @ b
    k = np.zeros((n, n))
    for x in rows:
        k += x @ d @ x.T
    return f + j - k / 2


def averaged_rdms(run: Path, record: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """The state-averaged active RDMs, PySCF's order, of the run's CI
    vectors, and their 1-RDMs' largest difference from the run's own."""
    a, n_elec = record["ncas"], record["nelecas"]
    strings = cistring.num_strings(a, n_elec // 2)
    ci = np.load(run / "casscf_ci.npy")
    stored = np.load(run / "casscf_rdm1.npy")
    one, two, off = np.zeros((a, a)), np.zeros((a,) * 4), 0.0
    for r, weight in enumerate(record["weights"]):
        c = np.ascontiguousarray(ci[:, r].reshape(strings, strings))
        g1, g2 = direct_spin1.make_rdm12(c, a, (n_elec // 2, n_elec // 2))
        off = max(off, float(np.abs(g1 - stored[r]).max()))
        one += weight * g1
        two += weight * g2
    return one, two, off


def density(b_ov: np.ndarray, w: np.ndarray, e_o: np.ndarray, e_v: np.ndarray):
    """D, a pair i >= j at a time, of B[Q, i, a]."""
    d = np.zeros((len(e_v), len(e_v)))
    pairs = e_v[:, None] + e_v
    for i in range(len(w)):
        for j in range(i + 1):
            t = -(b_ov[:, i].T @ b_ov[:, j]) / (pairs - e_o[i] - e_o[j])
            part = 2 * t @ t.T - t @ t
            if i != j:
                part += 2 * t.T @ t - t.T @ t.T
            d += 2 * w[i] * w[j] * part
    return (d + d.T) / 2


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--system", choices=CHARGE, required=True)
    system = p.parse_args().system
    began = time.monotonic()
    run = HERE / "runs" / system / "converged"
    (xyz,) = run.glob("*.xyz")
    record = json.loads((run / "casscf.json").read_text())
    n_core, a = record["n_core"], record["ncas"]
    n_occ = n_core + a
    mol, c, off = orbitals(run, xyz, CHARGE[system])
    if off > 1e-6:
        sys.exit(f"{system}: C^T S C is off 1 by {off:.1e}")
    gamma, gamma2, off_rdm = averaged_rdms(run, record)
    b = fitted_rows(mol, c, AUX)
    f = averaged_fock(mol, c, b, gamma, n_core)
    # F's core and virtual blocks are diagonal in the run's orbitals already,
    # so its energies check the integrals, the density and the AO order.
    stored = np.load(run / "casscf_orbital_energies.npy")
    outer = np.r_[0:n_core, n_occ : len(f)]
    off_f = np.abs(f[np.ix_(outer, outer)] - np.diag(stored[outer]))
    off_f = max(off_f[:n_core, :n_core].max(), off_f[n_core:, n_core:].max())

    occupations, turn = np.linalg.eigh(gamma)
    b_ov = square(b, len(f), np.arange(n_occ))[:, n_occ:].transpose(0, 2, 1)
    b_ov[:, n_core:] = np.einsum("Qua,ux->Qxa", b_ov[:, n_core:], turn, optimize=True)
    act = np.arange(n_core, n_occ)
    inner = averaged_fock(mol, c, b, 0 * gamma, n_core)
    b_aa = square(b, len(f), act)[:, act]
    eri = np.einsum("Qtv,Qwx->tvwx", b_aa, b_aa, optimize=True)
    # The generalized Fock, the active block, whose trace is a check too: the
    # energy is that of h and F^I over the core, and of F^I and it over the
    # active space.
    one = inner[np.ix_(act, act)] @ gamma
    general = one + np.einsum("tvwx,uvwx->tu", eri, gamma2, optimize=True)
    hcore = np.einsum(
        "pi,pq,qi->i", c[:, :n_core], scf.hf.get_hcore(mol), c[:, :n_core]
    )
    energy = mol.energy_nuc() + hcore.sum() + np.trace(inner[:n_core, :n_core])
    energy += (np.trace(one) + np.trace(general)) / 2
    active = np.diag(turn.T @ general @ turn) / occupations
    e_o, e_v = np.r_[stored[:n_core], active], stored[n_occ:]
    if (gap := e_v.min() - e_o.max()) <= 0:
        sys.exit(f"{system}: an active orbital lies {-gap:.3f} hartree over a virtual")
    w = np.r_[np.ones(n_core), occupations / 2]
    n, u = np.linalg.eigh(density(b_ov, w, e_o, e_v))
    n, u = n[::-1], u[:, ::-1]

    into = run.parent / "rotated"
    shutil.copytree(run, into, dirs_exist_ok=True)
    tree = np.load(run / "casscf_orbitals.npy")
    tree[:, n_occ:] = tree[:, n_occ:] @ u
    np.save(into / "casscf_orbitals.npy", np.asfortranarray(tree))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    got = {
        "orthonormality": off,
        "fock": float(off_f),
        "rdm": off_rdm,
        "energy": float(energy - record["energy"]),
        "rotation": float(np.abs(u.T @ u - np.eye(len(n))).max()),
        "gap": float(gap),
        "peak_gib": round(peak, 1),
        "seconds": round(time.monotonic() - began, 1),
        "active": [
            [float(x), float(y)] for x, y in zip(occupations, active, strict=True)
        ],
        "occupations": n.tolist(),
    }
    (into / "natural.json").write_text(json.dumps(got, indent=1) + "\n")
    print(system, {k: v for k, v in got.items() if k != "occupations"})


if __name__ == "__main__":
    main()
