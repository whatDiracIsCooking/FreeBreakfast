#!/usr/bin/env python3
"""The levels of a small configuration interaction over spinors (#6173).

HBr in contracted cc-pVDZ fitted in cc-pVDZ-JKFIT, `n` = 32 functions, 32
core spinors and the 6 active ones of the two pi pairs and sigma*. Writes,
under `data/spinor_ci/`, in the tree's AO order and normalization, a
two-component matrix alpha functions then beta:

- `<case>_h_re.npy`, `<case>_h_im.npy`: PySCF's `scf.GHF(mol).x2c1e()` core
  Hamiltonian, `2n x 2n`;
- `<case>_c_re.npy`, `<case>_c_im.npy`: the converged GHF's lowest 38
  spinors, `2n x 38`, the core's first;
- `<case>_u_re.npy`, `<case>_u_im.npy`: a seeded unitary, `6 x 6`; the
  second set of active spinors is the first times it;
- `<case>_h_sf.npy`, `<case>_c_sf.npy`: `T + V`, `n x n`, and the lowest 19
  orbitals of its RHF, 16 of them the core's;
- `summary.json`: the nuclear repulsion; `levels`, for each of the two
  active sets and each electron count 0 to 6, every total energy, ascending;
  `spin_free`, `spin_states`' six singlets and three triplets of 4 electrons
  in the 3 spatial orbitals.

The spinor levels share no algorithm with the Rust: each creation and
annihilation operator is a 64 x 64 Jordan-Wigner matrix (`spin_states.Fock`'s
modes), the Hamiltonian the explicit sum of their products over the
complex integrals, diagonalized in each electron count's block. PySCF's
`fci_dhf_slow` must agree (`BAR_PYSCF`), and so must the two active sets.
The spin-free ones are `spin_states.lowest`'s, over the same fitted
integrals: the committed `spin_states` energies are over the exact ones.

Nothing run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/spinor_ci.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
import spin_states
from pyscf import ao2mo, fci, lib, scf
from pyscf.fci import cistring, fci_dhf_slow

NAME = "hbr"
NCORE = 32
NACTIVE = 6
SEED = 6173
BAR_PYSCF = 1e-10
BAR_ROTATION = 1e-10


def spinor_integrals(mf, h, core, active):
    """`(E_core, f, (pq|rs))` over the spinors `active`, J and K and the
    four-index integrals the DF-GHF `mf`'s own."""
    density = core @ core.conj().T
    j, k = mf.get_jk(mf.mol, density, hermi=1)
    fock = h + j - k
    energy = mf.mol.energy_nuc() + 0.5 * np.einsum("ij,ji", density, h + fock).real
    n = active.shape[0] // 2
    b = np.concatenate([lib.unpack_tril(chunk) for chunk in mf.with_df.loop()])
    b = sum(
        np.einsum("mp,Rmn,nq->Rpq", c.conj(), b, c, optimize=True)
        for c in (active[:n], active[n:])
    )
    one = active.conj().T @ fock @ active
    return float(energy), one, np.einsum("Rpq,Rrs->pqrs", b, b, optimize=True)


def fock_space_levels(one, two) -> list[np.ndarray]:
    """The eigenvalues in each electron count's block, 0 to `NACTIVE`."""
    fock = spin_states.Fock(NACTIVE // 2)
    des = [
        np.array([fock.des(k, unit) for unit in np.eye(fock.dim)]).T
        for k in range(NACTIVE)
    ]
    cre = [a.T for a in des]
    h = np.zeros((fock.dim, fock.dim), dtype=complex)
    m = range(NACTIVE)
    for p in m:
        for q in m:
            h += one[p, q] * (cre[p] @ des[q])
            for r in m:
                for s in m:
                    h += 0.5 * two[p, q, r, s] * (cre[p] @ cre[r] @ des[s] @ des[q])
    assert np.abs(h - h.conj().T).max() < 1e-12
    count = np.array([k.bit_count() for k in range(fock.dim)])
    blocks = [np.flatnonzero(count == n) for n in range(NACTIVE + 1)]
    return [np.linalg.eigvalsh(h[np.ix_(b, b)]) for b in blocks]


def pyscf_levels(one, two, nelec) -> np.ndarray:
    """`fci_dhf_slow`'s Hamiltonian applied to every unit vector."""
    h2 = fci_dhf_slow.absorb_h1e(one, two, NACTIVE, nelec, 0.5)
    unit = np.eye(cistring.num_strings(NACTIVE, nelec), dtype=complex)
    h = [fci_dhf_slow.contract_2e(h2, v, NACTIVE, nelec) for v in unit]
    return np.linalg.eigvalsh(np.array(h).T)


def coefficients_to_tree(tree, c):
    """`spin_states.coefficients_to_tree` of each spin."""
    n = tree.nao
    parts = (c[:n], c[n:])
    return np.vstack([spin_states.coefficients_to_tree(tree, x) for x in parts])


def spinors(tree, summary: dict) -> None:
    mf = scf.GHF(tree.mol).x2c1e()
    mf = mf.density_fit(auxbasis=common.aux_basis(NAME))
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-6
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    h = mf.get_hcore()
    core = mf.mo_coeff[:, :NCORE]
    active = mf.mo_coeff[:, NCORE : NCORE + NACTIVE]
    print(f"spinor energies {mf.mo_energy[NCORE - 2 : NCORE + NACTIVE + 2]}")

    rng = np.random.default_rng(SEED)
    shape = (NACTIVE, NACTIVE)
    u, _ = np.linalg.qr(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    summary["levels"] = {}
    found = []
    for label, c in (("ghf", active), ("rotated", active @ u)):
        energy, one, two = spinor_integrals(mf, h, core, c)
        levels = fock_space_levels(one, two)
        for nelec in range(1, NACTIVE + 1):
            error = np.abs(levels[nelec] - pyscf_levels(one, two, nelec)).max()
            assert error < BAR_PYSCF, (label, nelec, error)
        summary["levels"][label] = [[energy + e for e in x.tolist()] for x in levels]
        found.append(levels)
        print(f"{label}: E_core {energy:.9f}, 4 electrons {levels[4] + energy}")
    error = max(np.abs(a - b).max() for a, b in zip(*found, strict=True))
    print(f"the two sets differ by {error:.1e}")
    assert error < BAR_ROTATION

    n = tree.nao
    out = np.empty_like(h)
    for s in (slice(0, n), slice(n, 2 * n)):
        for t in (slice(0, n), slice(n, 2 * n)):
            out[s, t] = tree.to_tree(h[s, t])
    c = coefficients_to_tree(tree, mf.mo_coeff[:, : NCORE + NACTIVE])
    for what, array in (("h", out), ("c", c), ("u", u)):
        common.save(f"spinor_ci/{tree.case}_{what}_re", array.real)
        common.save(f"spinor_ci/{tree.case}_{what}_im", array.imag)


def spin_free(tree, summary: dict) -> None:
    mf = scf.RHF(tree.mol).density_fit(auxbasis=common.aux_basis(NAME))
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    assert mf.converged
    ncore, ncas = NCORE // 2, spin_states.NCAS
    h = mf.get_hcore()
    core = mf.mo_coeff[:, :ncore]
    active = mf.mo_coeff[:, ncore : ncore + ncas]
    density = 2 * core @ core.T
    fock = h + mf.get_veff(mf.mol, density)
    energy = mf.mol.energy_nuc() + 0.5 * np.einsum("ij,ji", density, h + fock)
    one = active.T @ fock @ active
    b = np.concatenate([lib.unpack_tril(chunk) for chunk in mf.with_df.loop()])
    b = np.einsum("mp,Rmn,nq->Rpq", active, b, active, optimize=True)
    two = ao2mo.restore(4, np.einsum("Rpq,Rrs->pqrs", b, b), ncas)
    solver = fci.direct_spin1.FCI()
    summary["spin_free"] = {}
    cases = (
        ("singlets", spin_states.SINGLET_NELEC, 0.0, 6),
        ("triplets", spin_states.TRIPLET_NELEC, 2.0, 3),
    )
    for label, nelec, s2, count in cases:
        roots = spin_states.lowest(solver, one, two, nelec, s2, count)
        levels = [float(energy + e) for e, _ in roots]
        summary["spin_free"][label] = levels
        print(f"{label}: {levels}")
    c = spin_states.coefficients_to_tree(tree, mf.mo_coeff[:, : ncore + ncas])
    common.save(f"spinor_ci/{tree.case}_h_sf", tree.to_tree(h))
    common.save(f"spinor_ci/{tree.case}_c_sf", c)


def main() -> int:
    start = time.perf_counter()
    tree = common.mole(NAME)
    summary = {"nuclear_repulsion": float(tree.mol.energy_nuc())}
    # One thread: bitwise repeatable orbitals (`spin_states.build_case`).
    with lib.with_omp_threads(1):
        spinors(tree, summary)
        spin_free(tree, summary)
    common.write_json("spinor_ci/summary.json", summary)
    print(f"{time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
