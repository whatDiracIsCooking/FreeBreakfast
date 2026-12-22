#!/usr/bin/env python3
"""Write the uniform PC-QD-NEVPT2 references under
mcscf/gpu/tests/data/qd_nevpt2_uniform/<case>/, for `qd_nevpt2/`'s case
of that name: the effective Hamiltonian
`tests/device/nevpt2_qd_uniform_device.rs` holds
`fb_mcscf::nevpt2::qd::pc_effective_hamiltonian_uniform` to (#4427).

The prototype is `experimental/invariant_nevpt2/uniform.py`'s
`effective_hamiltonian` (its note's section 3.2), imported by path and run
over the committed arrays, not ported: per class with an active index the
n roots' S^(M,M'), S1^(M,M') and K^(M,M') stacked to n d x n d, A = K +
S (h x 1_d) cut at `pc_cut(n d)` and solved as one pencil, each bra's
right-hand side stacked over the span, C_MN = -c sum_t sum_lambda
beta^M_t,lambda beta^N_t,lambda / (omega_lambda + Delta_t - E_N) and
H_eff = h + (C + C^T) / 2; Sijrs's SC's, times 1_n. h is diag(E), the
case's CASCI energies, in the roots' own frame.

The cases are the prototype's two brute-force ones, `h6_631g_sa2` and
`h8_sto3g_sa3_polished`, whose uniform H_eff it matches against the union
brute force to 2e-14 (`test_uniform.py`). Each case's integral blocks
are the prototype's `states.load`'s, its pair RDMs the committed
`pair_<I>_<J>/` ones, which the test reads.

Files, per case:

- `heff.npy`: H_eff, (n, n).
- `couplings.npy`: C[M, N, k], bra M, ket N, class k in
  `CLASSES`' order (the crate's `Class::ALL`).
- `dropped.npy`: each class's dropped count of the one union
  solve, (8,); 0 for Sijrs and a class with no solve.

The gate, before anything is written: the prototype's conventional theory
(`block=True`) over the committed RDMs and the cached blocks reproduces
the committed conventional couplings `pc_heff2` to the generator's
`tolerances()["pc_brute_force"]`, so the blocks are the committed case's
and the roots' signs the committed RDMs'.

Run from the repository root, on the host (seconds once the prototype's
cache is built; a cold cache adds `states.py`'s build, about a minute):

    OMP_NUM_THREADS=6 uv run --frozen --group tools python \\
        tools/emit/qd_nevpt2_uniform_reference.py

A rerun agrees to rounding; never hand-edited.
"""

from __future__ import annotations

import pathlib
import sys

import numpy

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROTOTYPE = ROOT / "experimental" / "invariant_nevpt2"
sys.path.insert(0, str(PROTOTYPE))

import states  # noqa: E402
import uniform  # noqa: E402

ref = states.ref
CASES = states.CASES
PAIR_KEYS = states.PAIR_KEYS


def committed_rdms(name: str, n: int) -> dict:
    """The committed `pair_<I>_<J>/` RDMs of the case, bra I."""
    return {
        (i, j): {
            k: numpy.load(ref.DATA / name / f"pair_{i}_{j}" / f"{k}.npy")
            for k in PAIR_KEYS
        }
        for i in range(n)
        for j in range(n)
    }


def emit(name: str) -> None:
    case = states.load(name)
    n = len(case.state.ci)
    rdms = committed_rdms(name, n)
    energies = numpy.load(ref.DATA / name / "casci_energies.npy")
    h = numpy.diag(energies)
    pairs = uniform.all_pair_blocks(case.state.blocks, rdms, n)
    block = uniform.effective_hamiltonian(
        case.state, rdms, h=h, block=True, pairs=pairs
    )
    committed = numpy.load(ref.DATA / name / "pc_heff2.npy")
    tol = ref.tolerances()["pc_brute_force"]
    conventional = float(numpy.abs(block["c"] - committed).max())
    assert conventional < tol, f"{name}: block couplings off pc_heff2 by {conventional}"
    out = uniform.effective_hamiltonian(case.state, rdms, h=h, pairs=pairs)
    assert not out["refusals"], f"{name}: refusals {out['refusals']}"
    dropped = numpy.zeros(ref.NCLASS)
    for key, solves in out["report"].items():
        dropped[ref.CLASSES_INDEX[key]] = sum(s.get("dropped", 0) for s in solves)
    to = ref.DATA.parent / "qd_nevpt2_uniform" / name
    to.mkdir(parents=True, exist_ok=True)
    numpy.save(to / "heff.npy", out["heff"])
    numpy.save(to / "couplings.npy", out["couplings"])
    numpy.save(to / "dropped.npy", dropped)
    print(
        f"{name}: block couplings within "
        f"{conventional:.1e} of pc_heff2; uniform eigenvalues {out['eigenvalues']}"
    )


def main() -> None:
    for name in CASES:
        emit(name)


if __name__ == "__main__":
    main()
