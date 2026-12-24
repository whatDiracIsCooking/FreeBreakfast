# x2c — the molecule's spin-free X2C core Hamiltonian (#5452)

`src/x2c.rs` is the spin-free exact two-component one-electron Hamiltonian
of a molecule, the matrix that replaces `T + V`: the atomic module's four
equations (`notes/atomic.md`) over the whole molecule's uncontracted
primitives, and the contraction back to the working basis.

## What was built

- `uncontraction(stamp, molecule) -> Uncontraction`: the uncontracted set
  (`molecules::uncontracted`: every distinct `(l, exponent)` of each
  element its own one-primitive shell, so the duplicates of a general
  contraction are folded once), placed and primitive-normalized, `N` AOs;
  and `P`, column-major `N × n`, contracted function `ν = Σ_μ P(μ, ν) μ`.
  `P(μ, ν)` is the document's coefficient of `μ`'s exponent in `ν`'s
  shell when μ is the same atom, l and m as ν. Both sets carry the same
  per-primitive normalization (`primitive_normalized`, the tree never
  renormalizes a contraction), so the document's coefficients are `P`
  unscaled. `Uncontraction::contract(M)` is `Pᵀ M P`.
- `x2c_parts(basis, charges, c) -> X2cParts`: over an uncontracted basis,
  S, T, V (`fb-integrals-host`), `W = p·Vp` (`pvp::pvp(&components(..))`),
  the `2N` modified Dirac problem solved by `linalg::eigh_generalized`,
  its positive-energy half, and

  ```
  X = C_S C_L⁻¹
  S̃ = S + Xᵀ T X / 2c²
  R = S^(−1/2) ( S^(−1/2) S̃ S^(−1/2) )^(−1/2) S^(1/2)
  h_X2C = Rᵀ [ V + T X + Xᵀ T + Xᵀ ( W/4c² − T ) X ] R
  ```

  kept with S, T, V, W and the `N` positive-energy eigenvalues.
- `x2c_core_hamiltonian(stamp, molecule, c) -> h`: the two, and
  `h = Pᵀ h_X2C P`, what PySCF's `sfx2c1e` returns with its default
  `xuncontract` (`mol.decontract_basis(aggregate=True)`, which merges an
  atom's duplicate exponents of one l the same way, then `Cᵀ h C`).

**For the later modules**: the gradient (#5456) differentiates `X` and `R`
of `X2cParts` through the same equations and contracts with
`Uncontraction::p`; the DLU (#5455) swaps `X`, `R` for atomic blocks
(`atomic::AtomicX2c::expand`) over the same uncontracted set; the
picture-changed spin-orbit operator (#5460) is
`contract(Rᵀ [..] R)` over the same `X`, `R`.

## The nonrelativistic limit, and why the problem is solved in `(C_L, C_S − C_L)`

Written as above, `X` is read off `C_S C_L⁻¹`. As c grows `X → 1`, and
`X − 1 = O(1/c²)` is what carries the physics; read off `C_S C_L⁻¹` it
carries an absolute error that grows with c (the eigensolver's backward
error is `ε ‖B‖ ∼ ε c²` in the Cholesky-reduced matrix, against a small
component of size `1/c`). It enters `S̃` linearly. At `c × 1e4` that gave
HBr's `h` 1.0e-7 of its largest element off `T + V`, failing the 1e-7 bar
on noise while the physical `1/c²` term there is 1.5e-10; the error grew
with c (2.7e-6 at `c × 1e5`) and `|X − 1|` stopped falling as `1/c²` from
`c × 1e2` on.

So `decouple` solves the same pencil after the change of variables
`[C_L; C_S] = U [C_L; D]`, `U = [[1, 0], [1, 1]]`:

```
Uᵀ H U = ⎡ V + T + W/4c²   W/4c²     ⎤     Uᵀ M U = ⎡ S + T/2c²   T/2c² ⎤
         ⎣ W/4c²           W/4c² − T ⎦              ⎣ T/2c²       T/2c² ⎦
```

and `X = 1 + D C_L⁻¹`: the same spectrum and the same `X` exactly, but
`X − 1` is solved for, not formed by cancellation (PySCF's
`_x2c1e_get_hcore` carries this transform in a comment, "the so obtained
X seems not numerically stable"). After it HBr's limit error is 1.54e-10,
falling as `1/c²` through `c × 1e5`, and the agreement with PySCF at the
physical c is unchanged (below). The atomic module's `x2c_block` uses the
untransformed form; at the physical c it does not matter (its bars hold
at a few 1e-15), but it would at large c (a follow-up, outside this
module).

## The checks and the bars

`tests/x2c.rs`, on water, H2S, HBr and formaldehyde of `molecules.json` in
cc-pVDZ, against `reference/x2c.py`'s PySCF arrays carried to the tree by
`common.TreeMole.to_tree`:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `Pᵀ S_uncontracted P` vs the contracted set's own S (of the largest element) | 1e-12 | 5.6e-16 (HBr) |
| `h_X2C` (uncontracted set) vs `sfx2c1e`'s `get_hcore`, `xuncontract` off (of the largest element) | 1e-8 | 7.0e-15 (H2S) |
| `h = Pᵀ h_X2C P` (contracted) vs `sfx2c1e`'s `get_hcore`, default `xuncontract` (of the largest element) | 1e-8 | 5.1e-13 (water) |
| the spectrum of `(h_X2C, S)` vs the `N` positive-energy eigenvalues of the `2N` problem, each relative to itself | 1e-9 | 1.8e-11 (formaldehyde) |
| at `c × 1e4`, `h` vs the contracted `T + V` (of the largest element) | 1e-7 | 1.5e-10 (HBr) |

Per molecule:

| Molecule | n | N | cond(S), uncontracted | ε · cond(S) | `h_X2C` | `h` | spectrum | `c × 1e4` |
|----------|---|---|-----------------------|-------------|---------|-----|----------|-----------|
| water | 24 | 40 | 3.05e2 | 6.8e-14 | 5.7e-15 | 5.1e-13 | 5.7e-12 | 6.8e-12 |
| H2S | 28 | 55 | 6.29e2 | 1.4e-13 | 7.0e-15 | 2.2e-13 | 3.6e-12 | 3.0e-11 |
| HBr | 32 | 84 | 8.46e2 | 1.9e-13 | 5.4e-15 | 5.9e-14 | 1.1e-12 | 1.5e-10 |
| formaldehyde | 38 | 66 | 3.84e2 | 8.5e-14 | 5.7e-15 | 4.7e-13 | 1.8e-11 | 6.4e-12 |

(`reference/data/x2c/summary.json`; ε = 2.2e-16.) The `h_X2C` errors sit
at `ε · cond(S)`, the conditioning of `S^{−1/2}`, and 1e-8 is far above
it. The contracted `h` errors are larger relative to their own largest
element only because that element is smaller: `Pᵀ h_X2C P` sums the
uncontracted set's tight elements (water's `h_X2C` reaches 1.1e4, its `h`
33; HBr's 1.3e5 and 619) with cancellation, so the absolute error,
1.7e-11 for water, is below the uncontracted one, 6.3e-11. The spectrum identity's errors, a few
1e-12, are the generalized eigenproblem's rounding over cond(S) again,
relative to eigenvalues down to |ε| ≈ 0.7. The limit's errors are the
physical `1/c²` term at `c × 1e4`: each is `1e-8` times the same
comparison at the physical c (HBr 1.1e-2, water 6.3e-4), checked by a
scan over `c × 10^k`, `k = 0..5`, while the change of variables above was
made.

## Gold and thallium: `R` in S's eigenbasis (#6427)

The uncontracted p sets of Au and Tl in x2c-SVPall-2c are all but dependent,
cond(S) 6.6e12 and 4.2e12, and `R` formed as the product of dense
`S^{−1/2}`, `(…)^{−1/2}` and `S^{1/2}` loses its small elements to the
rounding of the first one's largest. `x2c`, `dlu` (`AtomicX`) and
`x2c_gradient` now form it as `atomic::x2c_block` has since #6168, in S's
eigenbasis, through one helper, `atomic::Renormalization`. The largest error
of an element of the contracted `h` against PySCF, hartree (of the largest
element, 3.4e3 for Au and 3.7e3 for Tl):

| | Au, before | Au, now | Tl, before | Tl, now |
|---|---|---|---|---|
| molecular X2C, vs `sfx2c1e` | 8.8e-4 (2.6e-7) | 4.7e-6 (1.4e-9) | 3.6e-4 (9.8e-8) | 2.2e-6 (6.0e-10) |
| `AtomicX`, vs `atom1e` | 5.5e-4 (1.6e-7) | 1.8e-9 (5.4e-13) | 1.1e-3 (3.1e-7) | 1.2e-8 (3.3e-12) |
| `Dlu`, vs `dlu.py` | 7.5e-10 (2.2e-13) | 7.5e-10 (2.2e-13) | 5.4e-9 (1.5e-12) | 5.4e-9 (1.5e-12) |

`tests/x2c.rs` and `tests/dlu.rs` hold the six to 1e-8 of the largest element.

The molecular row's 4.7e-6 and 2.2e-6 are the reference's own. On one atom
`1e` and `atom1e` are the same equations, yet PySCF's two matrices differ by
4.7e-6 (Au) and 2.2e-6 (Tl): its `1e` works in the basis of `C_L`, without
`X`. The crate's molecular `h` is 1.9e-7 and 1.2e-8 from PySCF's `atom1e`.
#6168's 4.7e-6 and 2.2e-6 for `Dlu` were this too: it compared `Dlu` with
`1e`, not with `dlu.py`.

## The size of the effect (not gated)

The RHF total energy of each molecule in contracted cc-pVDZ, from a PySCF
SCF (`conv_tol` 1e-11) over `T + V` and over the X2C core Hamiltonian
(`reference/data/x2c/summary.json`):

| Molecule | E(RHF, T + V) | E(RHF, X2C) | shift |
|----------|---------------|-------------|-------|
| water | −76.026798697 | −76.075462110 | −0.048663 |
| formaldehyde | −113.876411024 | −113.939296448 | −0.062885 |
| H2S | −398.694538006 | −399.654687209 | −0.960149 |
| HBr | −2572.970240300 | −2597.626989084 | −24.656749 |

The shift grows roughly as `Z⁴` of the heaviest atom: millihartree tens
for the first row, about a hartree for S, 25 hartree for Br, all of it
the core's. Over fitted J and K the crate computes the shift itself, the
same to the digits shown (`notes/rhf.md`).

## Runs

The cloud container, `OMP_NUM_THREADS=2`. `reference/x2c.py` (from the
worktree root, `OMP_NUM_THREADS=2 uv run --group tools
experimental/relativistic/reference/x2c.py`): water 0.16 s, H2S 0.33 s,
HBr 1.66 s, formaldehyde 0.28 s on the first run (3.0 s wall with
start-up); 0.14, 0.28, 1.46 and 0.28 s on a rerun, which rewrote every
file byte for byte. `cargo test --locked --test x2c`: 5.3 s for the three
tests (debug). With #6427's two atoms `reference/x2c.py` is 4.1 s in all, Au
0.2–0.3 s and Tl 0.1–0.2 s of it; a rerun rewrote every file byte for byte.
