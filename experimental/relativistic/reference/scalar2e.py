#!/usr/bin/env python3
"""The one-centre scalar small-component two-electron integrals (#5645).

Three classes over one atom's functions, chemists' notation, each the trace
of a libcint tensor (`notes/scalar2e.md`):

- `ss_ll`: `(∇μ·∇ν|λσ)`, the trace over `a = b` of `int2e_ipvip1`
  (`comp=9`, `( nabla i, nabla j | k l )`, component `3a + b`);
- `ss_ss`: `(∇μ·∇ν|∇λ·∇σ)`, the trace over `a = b`, `c = d` of
  `int2e_ipvip1ipvip2` (`comp=81`, component `27a + 9b + 3c + d`);
- `sl_sl`: `Σ_a (∂ₐμ ν|∂ₐλ σ)`, the trace over `a = c` of `int2e_ip1ip2`
  (`comp=9`, `( nabla i, j | nabla k, l )`, component `3a + c`).

Each is computed shell pair by shell pair of the bra (`shls_slice`), so no
81-component array of the whole atom is held. Writes under
`data/scalar2e/`, in the tree's order and normalization:

- for O and S in uncontracted cc-pVDZ, each class's elements, the full
  arrays being too large to commit: the canonical elements (`μ ≥ ν`,
  `λ ≥ σ` for `ss_ll`; that and `(μν) ≥ (λσ)` for `ss_ss`; `(μν) ≥ (λσ)`
  for `sl_sl`, a pair `(μν)` ordered by `μ + nν`) whose magnitude exceeds
  `DROP` of the class's largest, as `<case>_<class>_index.npy` (the flat
  index `μ + n(ν + n(λ + nσ))`, as float64) and `<case>_<class>_value.npy`.
  Every other element follows by the class's symmetries, asserted here on
  PySCF's array, or is zero to `DROP`;
- for O, S, Br (uncontracted cc-pVDZ) and I (uncontracted x2c-SVPall):
  `<case>_density.npy`, a seeded random `D` (`n × n`, not symmetric), and
  each class's `<case>_<class>_{j,j_bra,k}.npy`, `n × n`:
  `J_μν = Σ_λσ G_μνλσ D_λσ`, `J^bra_λσ = Σ_μν D_μν G_μνλσ` and
  `K_μσ = Σ_νλ G_μνλσ D_νλ`.

Nothing run-dependent is written. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/scalar2e.py
"""

from __future__ import annotations

import time

import common
import numpy as np

# (name, basis set, whether its arrays are written).
ATOMS = (
    ("o", "cc-pVDZ", True),
    ("s", "cc-pVDZ", True),
    ("br", "cc-pVDZ", False),
    ("i", "x2c-SVPall", False),
)
SEED = 5645
# The symmetries PySCF's arrays are asserted to hold, relative to the
# largest element; and the magnitude below which an element is not written.
SYMMETRY_BAR = 1e-12
DROP = 1e-14

# The class, its libcint integral and component count, and how the
# components are traced.
CLASSES = (
    ("ss_ll", "int2e_ipvip1", 9),
    ("ss_ss", "int2e_ipvip1ipvip2", 81),
    ("sl_sl", "int2e_ip1ip2", 9),
)


def trace(label: str, g: np.ndarray) -> np.ndarray:
    """The class's trace over the components (axis 0)."""
    if label == "ss_ss":
        g = g.reshape(3, 3, 3, 3, *g.shape[1:])
        return sum(g[a, a, c, c] for a in range(3) for c in range(3))
    g = g.reshape(3, 3, *g.shape[1:])
    return g[0, 0] + g[1, 1] + g[2, 2]


def traced(mol, label: str, intor: str, comp: int) -> np.ndarray:
    """The class's `n⁴` array in PySCF's order, bra shell pair by pair."""
    n, nbas = mol.nao, mol.nbas
    loc = mol.ao_loc_nr()
    out = np.empty((n, n, n, n))
    for i in range(nbas):
        for j in range(nbas):
            block = mol.intor(
                intor, comp=comp, shls_slice=(i, i + 1, j, j + 1, 0, nbas, 0, nbas)
            )
            out[loc[i] : loc[i + 1], loc[j] : loc[j + 1]] = trace(label, block)
    return out


def symmetries(label: str, g: np.ndarray) -> dict[str, float]:
    """Each symmetry the class keeps, its largest breach over the largest
    element."""
    scale = np.abs(g).max()
    pairs = {"pair": g.transpose(2, 3, 0, 1)}
    if label != "sl_sl":
        pairs = {
            "mu_nu": g.transpose(1, 0, 2, 3),
            "lambda_sigma": g.transpose(0, 1, 3, 2),
        }
        if label == "ss_ss":
            pairs["pair"] = g.transpose(2, 3, 0, 1)
    return {k: float(np.abs(g - v).max() / scale) for k, v in pairs.items()}


def canonical(label: str, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The canonical elements past `DROP`: flat indices and values."""
    n = g.shape[0]
    mu, nu, lam, sig = np.meshgrid(*(np.arange(n),) * 4, indexing="ij")
    bra, ket = mu + n * nu, lam + n * sig
    if label == "sl_sl":
        keep = bra >= ket
    else:
        keep = (mu >= nu) & (lam >= sig)
        if label == "ss_ss":
            keep &= bra >= ket
    keep &= np.abs(g) > DROP * np.abs(g).max()
    flat = (mu + n * (nu + n * (lam + n * sig)))[keep]
    order = np.argsort(flat)
    return flat[order].astype(np.float64), g[keep][order]


def main() -> None:
    rng = np.random.default_rng(SEED)
    for name, basis, arrays in ATOMS:
        tree = common.mole(name, "uncontracted", basis=basis)
        n = tree.nao
        d = rng.standard_normal((n, n))
        common.save(f"scalar2e/{tree.case}_density", d)
        for label, intor, comp in CLASSES:
            start = time.perf_counter()
            g = traced(tree.mol, label, intor, comp)
            seconds = time.perf_counter() - start
            g = tree.to_tree(g, axes=(0, 1, 2, 3))
            breaches = symmetries(label, g)
            assert all(v <= SYMMETRY_BAR for v in breaches.values()), (
                name,
                label,
                breaches,
            )
            stem = f"scalar2e/{tree.case}_{label}"
            if arrays:
                index, value = canonical(label, g)
                common.save(f"{stem}_index", index)
                common.save(f"{stem}_value", value)
                kept = f", {index.size} canonical elements kept"
            else:
                kept = ""
            common.save(f"{stem}_j", np.einsum("mnls,ls->mn", g, d))
            common.save(f"{stem}_j_bra", np.einsum("mnls,mn->ls", g, d))
            common.save(f"{stem}_k", np.einsum("mnls,nl->ms", g, d))
            worst = max(breaches.values())
            print(
                f"{tree.case} {label}: n {n}, {intor} {seconds:.2f} s, "
                f"max {np.abs(g).max():.6e}, symmetry {worst:.1e}{kept}",
                flush=True,
            )
            del g


if __name__ == "__main__":
    main()
