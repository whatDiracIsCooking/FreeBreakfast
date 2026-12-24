#!/usr/bin/env python3
"""The molecular spin-free X2C references (#5452).

Writes, under `data/x2c/`, for each of water, H2S, HBr and formaldehyde of
`molecules.json`, in the tree's AO order and normalization
(`common.TreeMole.to_tree`):

- `<molecule>_contracted_h.npy`: PySCF's spin-free X2C core Hamiltonian
  (`scf.RHF(mol).sfx2c1e().get_hcore()`, `approx` `1e`) in cc-pVDZ as the
  tree carries it, with PySCF's default `xuncontract`: the X2C solved over
  the uncontracted primitives (`mol.decontract_basis`, duplicate
  exponents of an atom's l merged) and contracted back by `Cᵀ h C`, which
  `tests/x2c.rs` holds `fb_relativistic::x2c::x2c_core_hamiltonian` to;
- `<molecule>_uncontracted_h.npy`: the same over the basis given
  uncontracted (`xuncontract` off, nothing to contract), which the test
  holds `x2c_parts`' `h` to;
- `<atom>_x2c-svpall-2c_contracted_h.npy`: the first for Au and Tl in
  x2c-SVPall-2c, whose uncontracted p sets are all but dependent
  (cond(S) of 1e12; #6427);
- `summary.json`: per molecule, `cond(S)` of the uncontracted set (the
  bar's scale) and the contracted set's RHF total energies over `T + V`
  and over the X2C core Hamiltonian, their difference the size of the
  effect (`notes/x2c.md`; not gated); per atom, `cond(S)` alone.

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte (the energies are rounded to 1e-9 hartree, well inside the SCF's
convergence). From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/x2c.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np

MOLECULES = ("water", "h2s", "hbr", "formaldehyde")
HEAVY_ATOMS = ("au", "tl")
HEAVY_SET = "x2c-SVPall-2c"


def main() -> int:
    from pyscf import scf
    from pyscf.lib import param

    assert float(param.LIGHT_SPEED) == common.light_speed()
    summary = {}
    for name in MOLECULES:
        start = time.perf_counter()
        entry = {}
        for contraction in common.CONTRACTIONS:
            tree = common.mole(name, contraction)
            mf = scf.RHF(tree.mol).sfx2c1e()
            if contraction == "uncontracted":
                mf.with_x2c.xuncontract = False
                eigenvalues = np.linalg.eigvalsh(tree.mol.intor_symmetric("int1e_ovlp"))
                entry["cond_s_uncontracted"] = float(eigenvalues[-1] / eigenvalues[0])
                entry["nao_uncontracted"] = tree.nao
            else:
                entry["nao_contracted"] = tree.nao
                nonrelativistic = scf.RHF(tree.mol)
                nonrelativistic.conv_tol = 1e-11
                x2c = scf.RHF(tree.mol).sfx2c1e()
                x2c.conv_tol = 1e-11
                e_nr = float(nonrelativistic.kernel())
                e_x2c = float(x2c.kernel())
                assert nonrelativistic.converged and x2c.converged, name
                entry["rhf_energy_nonrelativistic"] = round(e_nr, 9)
                entry["rhf_energy_x2c"] = round(e_x2c, 9)
                entry["rhf_energy_shift"] = round(e_x2c - e_nr, 9)
            common.save(f"x2c/{name}_{contraction}_h", tree.to_tree(mf.get_hcore()))
        summary[name] = entry
        seconds = time.perf_counter() - start
        print(
            f"{name}: nao {entry['nao_contracted']}/{entry['nao_uncontracted']}, "
            f"cond(S) {entry['cond_s_uncontracted']:.3e}, "
            f"shift {entry['rhf_energy_shift']:.6f} Eh, {seconds:.2f} s",
            flush=True,
        )
    for name in HEAVY_ATOMS:
        start = time.perf_counter()
        tree = common.mole(name, "contracted", HEAVY_SET)
        unc = common.mole(name, "uncontracted", HEAVY_SET).mol
        eigenvalues = np.linalg.eigvalsh(unc.intor_symmetric("int1e_ovlp"))
        h = scf.RHF(tree.mol).sfx2c1e().get_hcore()
        common.save(f"x2c/{tree.case}_h", tree.to_tree(h))
        summary[name] = {
            "cond_s_uncontracted": float(f"{eigenvalues[-1] / eigenvalues[0]:.1e}"),
            "nao_contracted": tree.nao,
            "nao_uncontracted": unc.nao,
        }
        print(
            f"{name}: {summary[name]}, {time.perf_counter() - start:.2f} s", flush=True
        )
    common.write_json("x2c/summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
