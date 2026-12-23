# dlu_gradient — the DLU core Hamiltonian's nuclear gradient (#5458)

`src/dlu_gradient.rs` is the nuclear gradient of `E = Σ D_μν h_μν` for
`dlu`'s `Decoupling::Dlu` (`notes/dlu.md`), over the contracted functions.
Each atom's `X_A` and `R_A` are its own atom's X2C and move with it
rigidly, so they do not change with the geometry, and

```
∂h_AB = R_A† [ ∂V_AB + ∂T_AB X_B + X_A† ∂T_AB + X_A† ( ∂W_AB/4c² − ∂T_AB ) X_B ] R_B
```

with `V`, `T` and `W = p·Vp` the molecule's over the uncontracted
primitives. No eigenproblem is differentiated and `S` does not enter.

## What was built

One function:

- `dlu_gradient(parts, molecule, c, d) -> Result<Vec<f64>>`:
  `Σ D ⊙ ∂h`, `3 n_atom` numbers at `3A + k`. `parts` is
  `dlu::dlu_parts(.., Decoupling::Dlu)` on `molecule`; `d` is column-major
  `n × n` over the contracted functions, any real matrix (only its
  symmetric part counts). `Decoupling::AtomicX` is refused with
  `Error::config` naming it: its `R` is the molecule's, which depends on
  the geometry, and this gradient carries no response.

With `D_u = P D Pᵀ` (`P` the contraction, `x2c::Uncontraction::p`) and
`G = R D_u Rᵀ`, `E = Σ G ⊙ H_fw`, so

```
∂E = Σ G ⊙ ∂V + Σ (X G + G Xᵀ − X G Xᵀ) ⊙ ∂T + Σ (X G Xᵀ / 4c²) ⊙ ∂W
```

three contractions of derivative integrals over the uncontracted basis
(`parts.uncontraction.basis`, primitive-normalized as the forward
integrals were): `fb-integrals-host`'s `potential_en_gradient` and
`kinetic_gradient`, and `pvp_gradient::pvp_gradient` for `W`, each at the
molecule's point charges (the nuclei move with their atoms).

## The checks and the bars

`tests/dlu_gradient.rs`, water, H2S and HBr in contracted cc-pVDZ, at a
seeded (ChaCha8, seed 5458) random symmetric `D` in `[−1, 1)`. Against a
central difference of `dlu_core_hamiltonian(.., Dlu)` contracted with `D`,
step 1e-3 bohr, one Richardson level (truncation `O(h⁴)`), relative to the
gradient's largest element:

| Check | Bar | water | H2S | HBr |
|-------|-----|-------|-----|-----|
| vs the difference | 1e-7 | 1.4e-12 | 6.6e-12 | 3.3e-11 |
| `Σ_A g_A = 0` | 1e-10 | 1.2e-15 | 2.6e-15 | 2.1e-14 |
| largest element | | 13.2 | 21.4 | 25.9 |

The plain difference of the whole forward Hamiltonian met the bar here
with four orders to spare, unlike `pvp_gradient`'s uncontracted case
(`notes/pvp_gradient.md`): `W` enters scaled by `1/4c²` and `E` is
contracted to the 24–32 contracted functions, so the forward rounding over
`2h` stays near 1e-11 of the gradient. No term-by-term difference was
needed. `AtomicX` is refused (`atomic_x_is_refused`).

## The approximation's size in a gradient (not gated)

`reference/dlu_gradient.py` writes PySCF's converged spin-free X2C RHF
density (`sfx2c1e`, `approx` `1e`, `conv_tol` 1e-11) in the tree's order
and normalization, and PySCF's molecular X2C core-Hamiltonian gradient
**with response** at it, `Σ D ⊙ ∂h_X2C`
(`x2c.sfx2c1e_grad.hcore_grad_generator`). The test
`approximation_size_at_the_x2c_density` prints the DLU gradient at the
same density against it:

| Molecule | n | N | max \|g_DLU − g_X2C\| | relative to largest | largest \|g_X2C\| |
|----------|---|---|----------------------|---------------------|-------------------|
| water | 24 | 40 | 1.21e-5 | 2.0e-6 | 5.91 |
| H2S | 28 | 55 | 3.74e-6 | 5.3e-7 | 7.05 |
| HBr | 32 | 84 | 2.7e-7 | 2.6e-8 | 10.1 |

(hartree/bohr; the one-electron core Hamiltonian's part of the gradient
alone, the part the decoupling changes.) Against a gradient tolerance of
~1e-5 hartree/bohr the DLU's error is at it for water and well under it
for H2S and HBr. That HBr's is the smallest is not explained here; a
likely reading is that its gradient is dominated by Br's own block, which
on one atom the DLU reproduces exactly (`notes/dlu.md`), but this was not
checked. This compares against **PySCF's** X2C gradient; the comparison
with the tree's own molecular X2C gradient with response (#5456) waits for
it: it was not on `origin/main` when this note was written.

**Timing.** The tree's DLU gradient, release, on the cloud container (4
cores shared with sibling agents, rayon on all of them): `dlu_parts` 4–15
ms and `dlu_gradient` 4–10 ms per molecule (water, H2S, HBr; debug 40–150
ms each). PySCF's `sfx2c1e_grad` hcore gradient at the same density, two
threads: 0.1–0.9 s per molecule across three runs (water 0.09–0.87 s, H2S
0.35–0.80 s, HBr 0.40–0.65 s, first-call overheads included), a different
program; the timing against the tree's molecular X2C gradient with
response on H2S, which the issue asks for, waits for #5456.

## Runs

The cloud container, `OMP_NUM_THREADS=2`. `reference/dlu_gradient.py`
(from the worktree root, `OMP_NUM_THREADS=2 uv run --group tools
experimental/relativistic/reference/dlu_gradient.py`): 4.7–5.8 s wall per
run; two reruns after the density was rounded to 1e-10 rewrote every file
byte for byte (unrounded, the densities' last bits moved between runs).
`cargo test --locked --test dlu_gradient`: 8.1 s debug for the three
tests (the 54 forward evaluations of the difference dominate), 0.56 s
release.

## Decisions

- **The API** is one function over `DluParts`, not over the stamp: the
  caller already holds the parts (the forward Hamiltonian is built from
  them), and the gradient needs nothing else of them. `molecule` gives the
  point charges and `c` the `1/4c²`, neither of which `DluParts` keeps.
- **`AtomicX` is a runtime error**, not a type split, because `DluParts`
  carries both variants as a field (`dlu.rs` is not this module's).
- **`D` is taken whole**, not assumed symmetric: the `T` weight is written
  `X G + G Xᵀ − X G Xᵀ`, correct for any `G`, and the derivative functions
  symmetrize their matrix.
- **The X2C comparison is PySCF's gradient with response**, so the
  verdict's number exists before #5456 lands; the comparison and timing
  against #5456's own gradient is a follow-up.
