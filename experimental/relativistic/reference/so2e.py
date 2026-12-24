#!/usr/bin/env python3
"""The one-centre two-electron spin-orbit integrals of an atom (#5451).

PySCF's `int2e_p1vxp1` (`comp=3`, no symmetry), `( p* i, cross p j | k l )`:
element `[k, μ, ν, λ, σ]` is `((∇μ × ∇ν)_k | λσ)`, real, antisymmetric in
`μν` and symmetric in `λσ` (`notes/so2e.md`). For each of the atoms O, S
and Br in contracted cc-pVDZ, in the tree's AO order and normalization,
writes under `data/so2e/`:

- `<atom>_g{x,y,z}.npy`: each component's canonical elements, the full
  array being too large to commit (Br's is 12.7 MB): an
  `n(n−1)/2 × n(n+1)/2` matrix, row `μ(μ−1)/2 + ν` for `μ > ν`, column
  `λ(λ+1)/2 + σ` for `λ ≥ σ`. Every other element follows by the two
  symmetries, which this script asserts on PySCF's array before dropping
  them;
- `<atom>_density.npy`: a seeded random symmetric `D` (`n × n`);
- `<atom>_{j,k1,k2}.npy`: `n × n × 3`, component last, the contractions
  `J^k_μν = Σ D_λσ (μν|g^k|λσ)`, `K1^k_μν = Σ D_λσ (μλ|g^k|σν)` and
  `K2^k_μν = Σ D_λσ (σν|g^k|μλ)` of PySCF's full array.

And for a synthetic atom through f (#6163), the primitives of `SYNTHETIC`,
two each of s, p, d and f: `synthetic_shells.json`, their momenta and
exponents, and the density and contractions as above, no integrals.

Nothing run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/so2e.py
"""

from __future__ import annotations

import time

import common
import numpy as np

ATOMS = ("o", "s", "br")
SEED = 5451
# (l, exponent) of each one-primitive shell, on one centre, normalized.
SYNTHETIC = (
    (0, 1e4),
    (0, 3.0),
    (1, 2e3),
    (1, 0.7),
    (2, 400.0),
    (2, 0.3),
    (3, 60.0),
    (3, 0.1),
)
SYNTHETIC_SEED = 6163
# The symmetries PySCF's array is asserted to hold before they are dropped,
# relative to its largest element.
SYMMETRY_BAR = 1e-12


def canonical(g: np.ndarray) -> np.ndarray:
    """`g[μ, ν, λ, σ]` at `μ > ν`, `λ ≥ σ`, as the module docstring orders
    them."""
    n = g.shape[0]
    mu, nu = np.tril_indices(n, -1)
    lam, sig = np.tril_indices(n, 0)
    return g[mu, nu][:, lam, sig]


def integrals(name: str, tree: common.TreeMole) -> np.ndarray:
    """The full array in the tree's order, its symmetries asserted."""
    start = time.perf_counter()
    g = tree.mol.intor("int2e_p1vxp1", comp=3)
    seconds = time.perf_counter() - start
    g = tree.to_tree(g, axes=(1, 2, 3, 4))
    scale = np.abs(g).max()
    anti = np.abs(g + g.transpose(0, 2, 1, 3, 4)).max() / scale
    sym = np.abs(g - g.transpose(0, 1, 2, 4, 3)).max() / scale
    assert anti <= SYMMETRY_BAR and sym <= SYMMETRY_BAR, (name, anti, sym)
    print(
        f"{name}: n {tree.nao}, int2e_p1vxp1 {seconds:.2f} s, max {scale:.6e}, "
        f"antisymmetry {anti:.1e}, symmetry {sym:.1e}"
    )
    return g


def save_contractions(name: str, g: np.ndarray, rng: np.random.Generator) -> None:
    """A random symmetric `D` and the three contractions of `g` at it."""
    n = g.shape[1]
    d = rng.standard_normal((n, n))
    d = (d + d.T) / 2
    common.save(f"so2e/{name}_density", d)
    contractions = {
        "j": np.einsum("kmnls,ls->mnk", g, d),
        "k1": np.einsum("kmlsn,ls->mnk", g, d),
        "k2": np.einsum("ksnml,ls->mnk", g, d),
    }
    for label, value in contractions.items():
        common.save(f"so2e/{name}_{label}", value)


def synthetic() -> common.TreeMole:
    """The atom of `SYNTHETIC`: s to f ascending, as PySCF orders them, and
    one normalized primitive a shell, so the tree's order and norms are
    PySCF's."""
    from pyscf import gto

    mol = gto.M(
        atom="He 0 0 0",
        basis={"He": [[ell, [exponent, 1.0]] for ell, exponent in SYNTHETIC]},
        cart=False,
        verbose=0,
    )
    placed = [(mol.bas_angular(b), mol.bas_exp(b)[0]) for b in range(mol.nbas)]
    assert placed == list(SYNTHETIC), placed
    return common.TreeMole(
        "synthetic", "uncontracted", mol, np.arange(mol.nao), np.ones(mol.nao)
    )


def main() -> None:
    rng = np.random.default_rng(SEED)
    for name in ATOMS:
        g = integrals(name, common.mole(name, "contracted"))
        for k, axis in enumerate("xyz"):
            common.save(f"so2e/{name}_g{axis}", canonical(g[k]))
        save_contractions(name, g, rng)
    shells = [{"l": ell, "exponent": exponent} for ell, exponent in SYNTHETIC]
    common.write_json("so2e/synthetic_shells.json", {"shells": shells})
    g = integrals("synthetic", synthetic())
    save_contractions("synthetic", g, np.random.default_rng(SYNTHETIC_SEED))


if __name__ == "__main__":
    main()
