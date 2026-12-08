"""PySCF references for the CCSD prototype.

    python -I ccsd_reference.py RUN_DIR XYZ OUT.json [--gradient]

1. **Same integrals.** PySCF's RCCSD solver (`pyscf.cc.rccsd`, the
   equations `src/ccsd.rs` ports) on the integrals rebuilt from the run's
   own MO store, `(pq|rs) = sum_Q B_Q,pq B_Q,rs`, with the run's orbital
   energies as a diagonal Fock matrix: the same problem the prototype
   solves, by another code. Its MP2 and CCSD correlation energies go into
   OUT.json with the bar `ccsd --check` holds them to.
2. **End to end.** PySCF's own DF-RHF and DF-CCSD of the same molecule in
   cc-pVDZ over cc-pVDZ-JKFIT, from its built-in basis sets (the same span
   as the tree's BSE JSON, so the energies carry over). Printed beside
   the run's, for the reader; not the check, since the two SCFs stop at
   different points.
3. **The gradient**, with `--gradient`: Richardson's central difference
   of that end-to-end DF-RHF + DF-CCSD energy over every nuclear
   coordinate, steps of 1e-3 and 2e-3 bohr, 12 energies a coordinate.
   It goes into OUT.json as `gradient` (`n_atom x 3`, flattened by atom)
   with the bar `ccsd --check` holds the analytic one to. It is the
   reference because PySCF has no gradient of the DF-CCSD energy: its
   `grad.ccsd` contracts the exact four-center integrals' derivatives,
   which on water is 3e-5 hartree/bohr off this one.

Every orbital is correlated, as in the prototype.
"""

import json
import sys
from pathlib import Path

import numpy as np
from pyscf import cc, gto, scf
from pyscf.cc import rccsd

# |E| differences the check allows: the two solvers stop at 1e-11 in the
# energy, the integrals are the same doubles, and DIIS paths differ.
TOLERANCE = 1e-9
# The finite difference's step, bohr, and the bar its gradient holds the
# analytic one to, hartree/bohr: Richardson's combination leaves O(h^4),
# under 1e-10 here, and each energy's convergence, ~1e-11 Eh over 2h,
# carries ~1e-8; the analytic side stops Λ at 1e-9 and the Z-vector at
# 1e-10. The bar is the DF-MP2 gradient's (docs/mp2_gradient.md, "The
# bars").
FD_STEP = 1e-3
GRADIENT_TOLERANCE = 1e-7


def unpack(packed, n):
    """(n_pair, n_aux) rows of the lower triangle -> (n_aux, n, n)."""
    q = packed.shape[1]
    full = np.zeros((q, n, n))
    p, r = np.tril_indices(n)
    full[:, p, r] = packed.T
    full[:, r, p] = packed.T
    return full


def same_integrals(run):
    scf_record = json.loads((run / "scf.json").read_text())
    nocc = scf_record["n_beta"]
    eps = np.load(run / "orbital_energies.npy")
    nvir = eps.size - nocc
    b_oo = unpack(np.load(run / "mo_store_oo.npy"), nocc)
    vo = np.load(run / "mo_store_vo.npy")  # (nvir * nocc, naux), pair a + nvir i
    b_ov = vo.T.reshape(-1, nocc, nvir)  # [Q][i][a]
    b_vv = unpack(np.load(run / "mo_store_vv.npy"), nvir)

    eris = rccsd._ChemistsERIs()
    eris.nocc = nocc
    eris.mo_energy = eps
    eris.fock = np.diag(eps)
    eris.e_hf = scf_record["energy"]
    eris.oooo = np.einsum("Qij,Qkl->ijkl", b_oo, b_oo)
    eris.ovoo = np.einsum("Qia,Qjk->iajk", b_ov, b_oo)
    eris.oovv = np.einsum("Qij,Qab->ijab", b_oo, b_vv)
    eris.ovvo = np.einsum("Qia,Qjb->iabj", b_ov, b_ov)
    eris.ovov = np.einsum("Qia,Qjb->iajb", b_ov, b_ov)
    eris.ovvv = np.einsum("Qia,Qbc->iabc", b_ov, b_vv)
    eris.vvvv = np.einsum("Qab,Qcd->abcd", b_vv, b_vv)

    # A molecule only for the solver's bookkeeping: the electron count
    # and the orbitals' number. No integral of it is computed.
    mol = gto.M(atom="H 0 0 0", basis="sto-3g", spin=1, verbose=0)
    mol.nelectron = 2 * nocc
    mol.spin = 0
    mf = scf.RHF(mol)
    mf.mo_coeff = np.eye(eps.size)
    mf.mo_occ = np.array([2.0] * nocc + [0.0] * nvir)
    mf.mo_energy = eps
    eris.mol = mol
    mycc = rccsd.RCCSD(mf)
    mycc.get_e_hf = lambda *a, **k: scf_record["energy"]
    mycc.conv_tol = 1e-11
    mycc.conv_tol_normt = 1e-9
    mycc.max_cycle = 200
    mycc.verbose = 0
    mycc.kernel(eris=eris)
    assert mycc.converged, "PySCF's RCCSD did not converge"
    return scf_record["energy"], mycc.emp2, mycc.e_corr


def end_to_end(xyz):
    mol = gto.M(atom=str(xyz), basis="cc-pvdz", verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis="cc-pvdz-jkfit")
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    mycc = cc.CCSD(mf)
    mycc.conv_tol = 1e-11
    mycc.conv_tol_normt = 1e-9
    mycc.verbose = 0
    mycc.kernel()
    assert mycc.converged, "PySCF's DF-CCSD did not converge"
    return mf.e_tot, mycc.emp2, mycc.e_corr


def energy_at(mol):
    """PySCF's DF-RHF + DF-CCSD total energy at `mol`, converged tight."""
    mf = scf.RHF(mol).density_fit(auxbasis="cc-pvdz-jkfit")
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.kernel()
    assert mf.converged, "PySCF's DF-RHF did not converge"
    mycc = cc.CCSD(mf)
    mycc.conv_tol = 1e-12
    mycc.conv_tol_normt = 1e-9
    mycc.max_cycle = 200
    mycc.verbose = 0
    mycc.kernel()
    assert mycc.converged, "PySCF's DF-CCSD did not converge"
    return mycc.e_tot


def fd_gradient(xyz):
    """Richardson's central difference of `energy_at` over every nuclear
    coordinate, from the steps h and 2h, bohr: (4 g_h - g_2h) / 3."""
    mol = gto.M(atom=str(xyz), basis="cc-pvdz", verbose=0)
    symbols = [mol.atom_symbol(a) for a in range(mol.natm)]
    at = mol.atom_coords()  # bohr

    def energy(coords):
        moved = gto.M(
            atom=list(zip(symbols, coords.tolist(), strict=True)),
            unit="Bohr",
            basis="cc-pvdz",
            verbose=0,
        )
        return energy_at(moved)

    def central(h):
        g = np.zeros_like(at)
        for a in range(mol.natm):
            for k in range(3):
                plus, minus = at.copy(), at.copy()
                plus[a, k] += h
                minus[a, k] -= h
                g[a, k] = (energy(plus) - energy(minus)) / (2 * h)
        return g

    return (4 * central(FD_STEP) - central(2 * FD_STEP)) / 3


def main():
    run, xyz, out = (Path(a) for a in sys.argv[1:4])
    e_scf, mp2, ccsd = same_integrals(run)
    print(f"same integrals: E_corr(MP2) {mp2:.12f}  E_corr(CCSD) {ccsd:.12f}")
    record = {"scf": e_scf, "mp2": mp2, "ccsd": ccsd, "tolerance": TOLERANCE}
    if "--gradient" in sys.argv[4:]:
        g = fd_gradient(xyz)
        print("finite-difference DF-CCSD gradient, hartree/bohr:")
        for a, row in enumerate(g):
            print(f"  atom {a}: {row[0]:+.10f} {row[1]:+.10f} {row[2]:+.10f}")
        record["gradient"] = g.ravel().tolist()
        record["gradient_tolerance"] = GRADIENT_TOLERANCE
    out.write_text(json.dumps(record, indent=2) + "\n")
    e_scf_p, mp2_p, ccsd_p = end_to_end(xyz)
    print(
        f"end to end:     E(DF-RHF) {e_scf_p:.12f} "
        f"(run {e_scf:.12f}, {e_scf_p - e_scf:+.1e})\n"
        f"                E_corr(MP2) {mp2_p:.12f} ({mp2_p - mp2:+.1e})\n"
        f"                E_corr(CCSD) {ccsd_p:.12f} ({ccsd_p - ccsd:+.1e})"
    )


if __name__ == "__main__":
    main()
