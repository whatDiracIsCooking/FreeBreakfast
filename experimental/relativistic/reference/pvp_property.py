#!/usr/bin/env python3
"""The small-component property references (#5644): `p·r_c p` from
libcint's `int1e_sprsp`, and the large-component field gradient at each
nucleus from `int1e_ipiprinv` and `int1e_iprinvip`.

Writes, under `data/pvp_property/`, for water and HBr in cc-pVDZ and HI
in x2c-SVPall, contracted and uncontracted, in the tree's AO order and
normalization:

- `<case>_pvp_r_{x,y,z}.npy`: `Σ_a <∂_a μ| (r - O)_c |∂_a ν>`, n × n, the
  scalar part of `int1e_sprsp` (`<σ·∇ μ| r_c |σ·∇ ν>`, the quaternion's
  last component, at `4 c + 3`) about the origin `O` of `origin.json`;
- `<case>_efg<A>_{xx,xy,xz,yy,yz,zz}.npy`: `<μ| ∂_c ∂_d 1/|r - R_A| |ν>`
  for nucleus `A` (the case's atom index), the full second derivative,
  delta term included: by parts,
  `ipiprinv[cd] + ipiprinv[cd]ᵀ + iprinvip[cd] + iprinvip[dc]` with the
  `rinv` origin at the nucleus (`int1e_ipiprinv` = `<∂_c ∂_d μ| 1/r |ν>`,
  `int1e_iprinvip` = `<∂_c μ| 1/r |∂_d ν>`, each at `3 c + d`).

`origin.json` holds `O`, bohr. On each case the generator first settles
the convention: `int1e_sprsp`'s scalar part against the trace of
`int1e_iprip` (`<∂_a μ| r_c |∂_b ν>` at `9 a + 3 c + b`), and stops if it
does not hold to rounding (`notes/pvp_property.md`, "libcint's
convention").

Nothing run-dependent is written, so a rerun regenerates every file byte
for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/pvp_property.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np

CASES = (("water", "cc-pVDZ"), ("hbr", "cc-pVDZ"), ("hi", "x2c-SVPall"))

# The dipole's origin, bohr: off every axis and every nucleus.
ORIGIN = (0.37, -0.52, 0.81)

AXES = "xyz"
# The six field-gradient components, in the tree's order.
PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))

# The convention check's bar, of the largest element: two libcint
# integrals' rounding.
CONVENTION_BAR = 1e-12


def dipole(mol) -> tuple[np.ndarray, float]:
    """`p·r_c p` (3, n, n) about `ORIGIN`, and the convention check's
    largest relative difference; raises past `CONVENTION_BAR`."""
    n = mol.nao
    with mol.with_common_origin(ORIGIN):
        quaternion = mol.intor("int1e_sprsp", comp=12).reshape(3, 4, n, n)
        iprip = mol.intor("int1e_iprip", comp=27).reshape(3, 3, 3, n, n)
    scalar = quaternion[:, 3]
    trace = np.einsum("acaij->cij", iprip)
    worst = abs(scalar - trace).max() / abs(scalar).max()
    if worst > CONVENTION_BAR:
        raise RuntimeError(f"int1e_sprsp's scalar part is not the trace: {worst:e}")
    return scalar, float(worst)


def field_gradient(mol, at) -> np.ndarray:
    """`<μ| ∂_c ∂_d 1/|r - at| |ν>` (3, 3, n, n), delta term included."""
    n = mol.nao
    with mol.with_rinv_origin(at):
        ipip = mol.intor("int1e_ipiprinv", comp=9).reshape(3, 3, n, n)
        ipip_ket = mol.intor("int1e_iprinvip", comp=9).reshape(3, 3, n, n)
    return ipip + ipip.transpose(0, 1, 3, 2) + ipip_ket + ipip_ket.transpose(1, 0, 2, 3)


def main() -> int:
    start = time.perf_counter()
    for name, basis in CASES:
        for contraction in common.CONTRACTIONS:
            tree = common.mole(name, contraction, basis=basis)
            stem = f"pvp_property/{tree.case}"
            scalar, worst = dipole(tree.mol)
            for c, axis in enumerate(AXES):
                common.save(f"{stem}_pvp_r_{axis}", tree.to_tree(scalar[c]))
            trace = 0.0
            for atom in range(tree.mol.natm):
                efg = field_gradient(tree.mol, tree.mol.atom_coord(atom))
                for c, d in PAIRS:
                    label = AXES[c] + AXES[d]
                    common.save(f"{stem}_efg{atom}_{label}", tree.to_tree(efg[c, d]))
                trace = max(trace, abs(np.einsum("ccij->ij", efg)).max())
            print(
                f"{tree.case:28s} nao {tree.nao:3d}  convention {worst:.1e}"
                f"  max |tr EFG| {trace:.3e}"
            )
    # After the first `save`, which makes the directory.
    common.write_json("pvp_property/origin.json", {"origin": list(ORIGIN)})
    print(f"pvp_property.py: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
