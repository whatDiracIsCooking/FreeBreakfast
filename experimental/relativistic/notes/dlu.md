# dlu — the X2C with its decoupling built atom by atom (#5455)

`src/dlu.rs` is the spin-free X2C core Hamiltonian with `X` (and, in one
variant, `R`) block-diagonal by atom, each block the atom's own: the
atomic module's per-l X2C (`notes/atomic.md`) of the atom alone, its own
nucleus and its own uncontracted shells, expanded to its AO block. The
rest is the molecular X2C's (`notes/x2c.md`):

```
h_AB = R_A† [ V_AB + T_AB X_B + X_A† T_AB + X_A† ( W_AB/4c² − T_AB ) X_B ] R_B
```

with the molecule's `V`, `T` and `W = p·Vp` (every nucleus) over the
uncontracted primitives, then `h = Pᵀ h P` by `x2c::Uncontraction`.

## What was built

- `Decoupling::{AtomicX, Dlu}`, the two variants:
  - `AtomicX`: `X` atom-diagonal, `R` from the molecule's
    `S̃ = S + Xᵀ T X / 2c²` built with that `X`,
    `R = S^(−1/2) (S^(−1/2) S̃ S^(−1/2))^(−1/2) S^(1/2)`, a full matrix.
  - `Dlu`: `X` and `R` atom-diagonal, each atom's `R` that of its own `S`
    and `S̃`: the diagonal local unitary approximation, where neither
    depends on the geometry.
- `dlu_parts(stamp, molecule, c, decoupling) -> DluParts`: the
  `Uncontraction`, one `AtomBlock { offset, len, x, r }` per atom (the
  atom's own `X` and `R` over its `n_A` AOs; each element's atomic X2C
  solved once), the molecule's `S`, `T`, `V`, `W`, the assembled
  block-diagonal `X`, the `R` used, and `h` over the uncontracted set.
  `DluParts::core_hamiltonian()` is `Pᵀ h P`;
  `dlu_core_hamiltonian(..)` the two in one call.

The DLU gradient (#5458) takes `DluParts`: per atom `X_A`, `R_A`
(geometry-independent, so no response), and the molecular `T`, `V`, `W`
whose derivatives it contracts with them, and `P`.

## Which variant PySCF's `atom1e` is

Read from PySCF 2.14's source: `sfx2c1e.SpinFreeX2CHelper.get_hcore`, with
`approx` containing `ATOM`, calls `x = _atomic_1e_x(xmol)` and then
`x2c._get_hcore_fw(t, v, w, s, x, c)` with the molecule's (uncontracted)
`t`, `v`, `w = int1e_pnucp`, `s`. `_atomic_1e_x` builds, per element
(`x2c._atoms_in_mole`: the molecule's shells on that atom and that atom's
nucleus only), `x2c._x2c1e_xmatrix` of the atom's own integrals, and
places it on each atom's diagonal block (`offset_nr_by_atom`), zero
elsewhere. `_get_hcore_fw` forms `s1 = s + xᵀ t x / 2c²` from the
**molecule's** `s` and `t` and `R = _get_r(s, s1)`, the full molecular
matrix. So PySCF's `atom1e` is **`AtomicX`**. The contraction after it is
the default `xuncontract` one, `contr_coeffᵀ h contr_coeff`, as for `1e`.

PySCF has no option for `Dlu`; `reference/dlu.py` writes it from PySCF's
own helpers (`_atomic_1e_x`, each atom's `_x2c1e_xmatrix` and `_get_r`,
the atoms' `R` placed on the diagonal), a second formulation of the same
equations, not a second program.

## The checks and the bars

`tests/dlu.rs`:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `AtomicX`'s `h` (contracted) vs `sfx2c1e`'s `get_hcore` with `approx = 'atom1e'` (of the largest element) | 1e-8 | 2.2e-14 (HBr) |
| `Dlu`'s `h` (contracted) vs `reference/dlu.py`'s (of the largest element) | 1e-8 | 4.0e-15 (HBr) |
| one atom (O, S, Br): each variant's `h`, uncontracted and contracted, vs the molecular X2C's (`x2c_parts`) (of the largest element) | 1e-10 | 7.1e-15 (S, `Dlu`, uncontracted) |
| `X` and the DLU's `R` are zero between atoms and each atom's block at its offset | exact | exact |

The PySCF bar is the molecular issue's, set against `ε · cond(S)` of the
uncontracted set (water 3.05e2, H2S 6.29e2, HBr 8.46e2, so ε · cond(S) at
most 1.9e-13; `reference/data/dlu/summary.json`): 1e-8 is far above it
and the errors seen sit at it. On one atom the atom-diagonal `X` is the
molecular `X` and the atom's `R` the molecule's, so both variants are the
molecular X2C exactly; what is left is two eigensolver paths' rounding
(the atomic per-l blocks against the molecule's `2N` problem), a few
1e-15.

Per molecule, against PySCF:

| Molecule | n | N | `AtomicX` vs `atom1e` | `Dlu` vs `dlu.py` |
|----------|---|---|-----------------------|-------------------|
| water | 24 | 40 | 1.2e-14 | 2.8e-15 |
| H2S | 28 | 55 | 2.1e-14 | 2.0e-15 |
| HBr | 32 | 84 | 2.2e-14 | 4.0e-15 |

**Au and Tl** (#6427), contracted x2c-SVPall-2c, the same 1e-8 bar:
`AtomicX` 5.4e-13 and 3.3e-12 of the largest element, `Dlu` 2.2e-13 and
1.5e-12. Before `AtomicX`'s `R` was formed in S's eigenbasis it was 1.6e-7
and 3.1e-7 (`notes/x2c.md`, "Gold and thallium").

## The approximation's size (not gated)

Each variant's contracted core Hamiltonian against the molecular X2C's
(`approx = '1e'`, `reference/data/x2c/`), and the RHF total energy in
contracted cc-pVDZ from a PySCF SCF (`conv_tol` 1e-11) over each core
Hamiltonian (`reference/data/dlu/summary.json`; the test prints the same
largest elements from the tree's matrices):

| Molecule | max \|h_AtomicX − h_X2C\| (relative) | max \|h_Dlu − h_X2C\| (relative) | E(X2C) | E(AtomicX) − E(X2C) | E(Dlu) − E(X2C) |
|----------|------------------|------------------|-----------------|-----------|-----------|
| water | 3.02e-6 (9.1e-8) | 6.09e-5 (1.8e-6) | −76.075462110 | −6.1e-7 | +1.75e-5 |
| H2S | 2.48e-5 (1.9e-7) | 6.30e-5 (4.9e-7) | −399.654687209 | +8.4e-8 | +2.79e-5 |
| HBr | 4.61e-4 (7.4e-7) | 4.62e-4 (7.5e-7) | −2597.626989084 | +1.0e-6 | +3.07e-5 |

(hartree.) Against the relativistic shifts themselves (`notes/x2c.md`:
−0.049, −0.96 and −24.7 hartree), `AtomicX` keeps the molecular X2C's
total energy to about a microhartree and `Dlu` to about 20–30
microhartree, 1e-6 of HBr's shift and 4e-4 of water's. The two variants
share `X`, so the DLU's extra energy error is the molecular `R` it gives
up (the full `R` couples the atoms; the DLU's does not); for HBr the two
variants' largest matrix gaps are nearly equal, so there the largest one
comes from `X`.

Over fitted J and K the crate computes these itself (`notes/rhf.md`): the
two differences are the same to 1e-7 hartree.

## Runs

The cloud container, `OMP_NUM_THREADS=2`. `reference/dlu.py` (from the
worktree root, `OMP_NUM_THREADS=2 uv run --group tools
experimental/relativistic/reference/dlu.py`): water 0.36 s, H2S 0.51 s,
HBr 2.98 s on the first run (5.5 s wall with start-up); 0.24, 0.60 and
2.37 s on a rerun (3.8 s wall), which rewrote every file byte for byte.
`cargo test --locked --test dlu`: 1.9 s for the three tests (debug). With
#6427's two atoms `reference/dlu.py` is 5.6–6.0 s, Au and Tl 0.4–0.7 s each;
a rerun rewrote every file byte for byte.
