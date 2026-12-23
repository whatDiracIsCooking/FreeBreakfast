#!/usr/bin/env python3
"""The X2C and the atom-diagonal decouplings on the heavy set (#5637).

Writes, under `data/heavy/`, for HBr and HI of `molecules.json` in
contracted x2c-SVPall (point nuclei), in the tree's AO order and
normalization (`common.TreeMole.to_tree`), each file stem the case's
(`hi_x2c-svpall_contracted`):

- `<case>_x2c_h.npy`: PySCF's molecular spin-free X2C core Hamiltonian
  (`scf.RHF(mol).sfx2c1e()`, `approx` `1e`, default `xuncontract`), which
  `tests/heavy.rs` holds `x2c::x2c_core_hamiltonian` to;
- `<case>_atomic_x_h.npy`: the same with `approx = "atom1e"`, the tree's
  `Decoupling::AtomicX`;
- `<case>_dlu_h.npy`: `reference/dlu.py`'s atom-diagonal build
  (`dlu.dlu_hcore`), the tree's `Decoupling::Dlu`;
- `<case>_density.npy`: the converged X2C RHF density (`conv_tol`
  1e-11), each AO axis divided by the contraction norm so `Σ D ⊙ h` is the
  same number on both sides, rounded to 1e-10;
- `summary.json`: per molecule, `cond(S)` of the uncontracted set and of
  each heavy atom's own uncontracted set (the X2C bar's scale), the sizes,
  the RHF energies over `T + V` and over the three relativistic core
  Hamiltonians (rounded to 1e-9 hartree), the relativistic shift, each
  variant's largest `|Δh|` against the molecular X2C (absolute and
  relative to the molecular one's largest element) and `ΔE`, and PySCF's
  molecular X2C core-Hamiltonian gradient with response at the density
  (`sfx2c1e_grad.hcore_grad_generator`, `3 n_atom` numbers at `3 A + k`,
  rounded to 1e-9): the measurements of `notes/heavy.md`, not gated.

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte; the seconds are printed. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/heavy.py
"""

from __future__ import annotations

import sys
import time

import common
import dlu
import numpy as np

BASIS = "x2c-SVPall"
MOLECULES = ("hbr", "hi")
HEAVY = {"hbr": "br", "hi": "i"}


def condition(mol) -> float:
    eigenvalues = np.linalg.eigvalsh(mol.intor_symmetric("int1e_ovlp"))
    return float(eigenvalues[-1] / eigenvalues[0])


def main() -> int:
    from pyscf import scf
    from pyscf.lib import param
    from pyscf.x2c import sfx2c1e_grad

    assert float(param.LIGHT_SPEED) == common.light_speed()
    summary = {}
    for name in MOLECULES:
        start = time.perf_counter()
        tree = common.mole(name, "contracted", basis=BASIS)
        mol = tree.mol
        unc = common.mole(name, "uncontracted", basis=BASIS).mol
        atom = common.mole(HEAVY[name], "uncontracted", basis=BASIS).mol
        x2c_mf = scf.RHF(mol).sfx2c1e()
        x2c_mf.conv_tol = 1e-11
        x2c_mf.kernel()
        assert x2c_mf.converged
        molecular = x2c_mf.get_hcore()
        atomic_mf = scf.RHF(mol).sfx2c1e()
        atomic_mf.with_x2c.approx = "atom1e"
        hcores = {"atomic_x": atomic_mf.get_hcore(), "dlu": dlu.dlu_hcore(mol)}
        e_x2c = dlu.rhf_energy(mol, molecular)
        e_nr = dlu.rhf_energy(mol, scf.RHF(mol).get_hcore())
        tree_molecular = tree.to_tree(molecular)
        common.save(f"heavy/{tree.case}_x2c_h", tree_molecular)
        entry = {
            "cond_s_uncontracted": condition(unc),
            f"cond_s_uncontracted_{HEAVY[name]}": condition(atom),
            "nao_contracted": tree.nao,
            "nao_uncontracted": unc.nao,
            "rhf_energy_nonrelativistic": e_nr,
            "rhf_energy_x2c": e_x2c,
            "relativistic_shift": round(e_x2c - e_nr, 9),
        }
        for label, h in hcores.items():
            common.save(f"heavy/{tree.case}_{label}_h", tree.to_tree(h))
            gap = float(np.abs(tree.to_tree(h) - tree_molecular).max())
            energy = dlu.rhf_energy(mol, h)
            entry[f"{label}_max_difference"] = gap
            entry[f"{label}_max_difference_relative"] = gap / float(
                np.abs(tree_molecular).max()
            )
            entry[f"rhf_energy_{label}"] = energy
            entry[f"rhf_energy_{label}_minus_x2c"] = round(energy - e_x2c, 9)
        dm = x2c_mf.make_rdm1()
        deriv = sfx2c1e_grad.hcore_grad_generator(x2c_mf.with_x2c, mol)
        gradient = np.concatenate(
            [np.einsum("xij,ij->x", deriv(a), dm) for a in range(mol.natm)]
        )
        entry["x2c_gradient"] = [round(float(g), 9) for g in gradient]
        # A density pairs with h, so its AO axes take 1/d where h's take d.
        density = np.take(np.take(dm, tree.order, axis=0), tree.order, axis=1)
        density = np.round(density / np.outer(tree.norms, tree.norms), 10) + 0.0
        common.save(f"heavy/{tree.case}_density", density)
        summary[name] = entry
        seconds = time.perf_counter() - start
        print(
            f"{name}: nao {tree.nao}/{unc.nao}, "
            f"cond(S) {entry['cond_s_uncontracted']:.3e}, "
            f"shift {entry['relativistic_shift']:.6f} Eh, "
            f"atom1e − 1e {entry['atomic_x_max_difference']:.3e} "
            f"({entry['rhf_energy_atomic_x_minus_x2c']:.3e} Eh), "
            f"dlu − 1e {entry['dlu_max_difference']:.3e} "
            f"({entry['rhf_energy_dlu_minus_x2c']:.3e} Eh), {seconds:.2f} s",
            flush=True,
        )
    common.write_json("heavy/summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
