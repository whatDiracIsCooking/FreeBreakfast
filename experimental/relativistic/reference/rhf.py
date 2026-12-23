#!/usr/bin/env python3
"""The DF-RHF over each core Hamiltonian (#5787).

Writes, under `data/rhf/`, for each of water, H2S and HBr of
`molecules.json` in contracted cc-pVDZ fitted in the tree's carried
def2-universal-JKFIT (cc-pVDZ-JKFIT has no g shell, and Br's 3d exchange
needs one: its K is 0.67 hartree off there, #5792), and for each of the
four core Hamiltonians `t_v` (`T + V`), `x2c` (`sfx2c1e`, `approx` `1e`),
`atomic_x` (`approx` `atom1e`) and `dlu`
(`dlu.dlu_hcore`):

- `<molecule>_<core>_d.npy`: the converged density `2 C_occ C_occ^T`,
  carried to the tree's AO order and normalization as a density (each AO
  axis divided by the contraction norm, so `sum D h` is the same number on
  both sides);
- `summary.json`: per molecule, each one's total energy and PySCF's
  iterations.

What `tests/rhf.rs` holds `fb_host_scf::rhf` over the crate's own core
Hamiltonians to. J and K are `scf.RHF(mol).density_fit`'s, so these are not
`x2c.py`'s and `dlu.py`'s energies, which are over the exact four-centre
integrals. Converged as `experimental/host_scf/reference/rhf.py`:
`conv_tol` 1e-12, `conv_tol_grad` 1e-10.

Nothing run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/rhf.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
from dlu import MOLECULES, dlu_hcore
from pyscf import gto, scf
from pyscf.lib import param

AUX_FILE = common.ROOT / "data" / "aux_basis" / "def2-universal-JKFIT.json"


def aux_basis(name: str) -> dict:
    """def2-universal-JKFIT as PySCF takes it, for `name`'s elements."""
    doc = common.json.loads(AUX_FILE.read_text())
    out = {}
    for symbol, _ in common.molecule(name)["atoms"]:
        shells = []
        for shell in doc["elements"][str(gto.charge(symbol))]["electron_shells"]:
            (ell,) = shell["angular_momentum"]
            exponents = [float(e) for e in shell["exponents"]]
            for column in shell["coefficients"]:
                pairs = zip(exponents, map(float, column), strict=True)
                shells.append([ell, *([e, c] for e, c in pairs if c != 0.0)])
        out[symbol] = shells
    return out


def core_hamiltonians(mol) -> dict[str, np.ndarray]:
    molecular = scf.RHF(mol).sfx2c1e()
    atomic = scf.RHF(mol).sfx2c1e()
    atomic.with_x2c.approx = "atom1e"
    return {
        "t_v": scf.hf.get_hcore(mol),
        "x2c": molecular.get_hcore(),
        "atomic_x": atomic.get_hcore(),
        "dlu": dlu_hcore(mol),
    }


def main() -> int:
    assert float(param.LIGHT_SPEED) == common.light_speed()
    summary = {}
    for name in MOLECULES:
        start = time.perf_counter()
        tree = common.mole(name, "contracted")
        summary[name] = {}
        for core, h in core_hamiltonians(tree.mol).items():
            mf = scf.RHF(tree.mol).density_fit(auxbasis=aux_basis(name))
            mf.conv_tol = 1e-12
            mf.conv_tol_grad = 1e-10
            mf.max_cycle = 200
            mf.get_hcore = lambda *_, h=h: h
            energy = float(mf.kernel())
            assert mf.converged, (name, core)
            picked = mf.make_rdm1()[np.ix_(tree.order, tree.order)]
            density = picked / np.outer(tree.norms, tree.norms)
            common.save(f"rhf/{name}_{core}_d", density)
            summary[name][core] = {"energy": energy, "cycles": int(mf.cycles)}
            print(f"{name:6} {core:8} E {energy:.12f}  {mf.cycles} cycles")
        naux = mf.with_df.auxmol.nao
        seconds = time.perf_counter() - start
        print(f"{name}: nao {tree.nao}, naux {naux}, {seconds:.2f} s", flush=True)
    common.write_json("rhf/summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
