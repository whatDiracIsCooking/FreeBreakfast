# x2c_gradient — the nuclear gradient of the spin-free X2C core Hamiltonian (#5456)

## What was built

`src/x2c_gradient.rs`, three functions and a struct:

- `x2c_gradient(stamp, molecule, d, c) -> Vec<f64>`: for `d` symmetric
  (only its symmetric part counts), column-major `n × n` over the
  contracted set, `g_Ak = ∂/∂R_Ak Σ_μν D_μν h_μν`, `h` =
  `x2c::x2c_core_hamiltonian(stamp, molecule, c)`, `3 n_atom` numbers at
  `3 A + k`.
- `adjoints(parts, g, c) -> Adjoints { s, t, v, w }`: the reverse pass of
  the construction alone. For the adjoint `G` of `h_X2C` (`N × N`),
  four symmetric `N × N` matrices with
  `⟨G, δh_X2C⟩ = ⟨S̄, δS⟩ + ⟨T̄, δT⟩ + ⟨V̄, δV⟩ + ⟨W̄, δW⟩` for every
  symmetric tangent; `W̄` is the adjoint of `W = p·Vp` itself.
- `hamiltonian(parts, c) -> h_X2C`: the forward function those adjoints
  are of, from an `X2cParts`' `S`, `T`, `V`, `W` alone (the rest of the
  struct is not read). It repeats `x2c`'s private `decouple` operation
  for operation, so the result is the same matrix bit for bit (a test
  holds it to `x2c_parts`' `h` with `assert_eq!`). It lets the adjoint
  check difference the construction at given matrices, with no
  integrals.

`x2c_gradient` is the uncontraction, `x2c_parts`, `G = P D Pᵀ` (`P`
does not depend on the geometry: the coefficients are the document's),
`adjoints`, and one contraction of each adjoint with its derivative
integrals over the uncontracted primitives: `S̄` with
`fb_integrals_host::s_overlap_gradient::overlap_gradient`, `T̄` with
`t_kinetic_gradient::kinetic_gradient`, `V̄` with
`v_potential_en_gradient::potential_en_gradient` (bra, ket and nucleus
together), `W̄` with `pvp_gradient::pvp_gradient`. All four are general
in the matrix, so `experimental/one_electron_gradients`' recipe was not
needed.

## The derivation

Notation: `⟨A, B⟩ = Σ A_ij B_ij`; an adjoint `Ā` of `A` is the matrix with
`δE = ⟨Ā, δA⟩`; `sym(M) = (M + Mᵀ)/2`. The forward construction
(`notes/x2c.md`), with `L = W/4c² − T`:

```
Ĥ = ⎡V + T + W/4c²   W/4c²⎤   M̂ = ⎡S + T/2c²   T/2c²⎤   Ĥ C = M̂ C ε,  Cᵀ M̂ C = 1
    ⎣W/4c²           L    ⎦       ⎣T/2c²       T/2c²⎦
[C_L; D] = the N positive-energy columns C₊,  X = 1 + D C_L⁻¹
S̃ = S + Xᵀ T X / 2c²,   M = S^(−1/2) S̃ S^(−1/2),   R = S^(−1/2) M^(−1/2) S^(1/2)
h_FW = V + T X + Xᵀ T + Xᵀ L X,   h_X2C = Rᵀ h_FW R,   h = Pᵀ h_X2C P
```

`E = ⟨D, h⟩ = ⟨G, h_X2C⟩`, `G = P D Pᵀ` symmetric. Backwards, each step
adding to the adjoints of its inputs:

1. **`h_X2C = Rᵀ h_FW R`.** `A ≡ h̄_FW = R G Rᵀ`, `R̄ = 2 h_FW R G`.
2. **`h_FW`.** `V̄ += A`; `T̄ += A Xᵀ + X A − X A Xᵀ`;
   `W̄ += X A Xᵀ / 4c²`; `X̄ += 2 (T A + L X A)`.
3. **`R = a b s`**, `a = S^(−1/2)`, `b = M^(−1/2)`, `s = S^(1/2)`:
   `ā = R̄ (b s)ᵀ`, `b̄ = aᵀ R̄ sᵀ`, `s̄ = (a b)ᵀ R̄`. Then `M̄` from `b̄`
   through the matrix function `M^(−1/2)` (below); `M = a S̃ a` gives
   `ā += M̄ a S̃ + S̃ a M̄` and `S̃̄ = sym(a M̄ a)`; and `S̄ += S̃̄` plus `ā`
   and `s̄` carried back through `S^(−1/2)` and `S^(1/2)`.
4. **`S̃ = S + Xᵀ T X / 2c²`.** `T̄ += X S̃̄ Xᵀ / 2c²`,
   `X̄ += T X S̃̄ / c²`.
5. **`X = 1 + D C_L⁻¹`.** `δX = (δD − (X − 1) δC_L) C_L⁻¹`, so with
   `Z = X̄ C_L⁻ᵀ` the adjoint of `C₊ = [C_L; D]` is
   `C̄₊ = [−(X − 1)ᵀ Z; Z]`.
6. **The eigenvectors.** The perturbation of positive-energy vector `j`
   is `δC_j = Σ_k C_k a_kj`, `a_kj = C_kᵀ(δĤ − ε_j δM̂)C_j / (ε_j − ε_k)`
   for `k ≠ j` (and `−½ C_jᵀ δM̂ C_j` at `k = j`). The part along the
   positive block, `δC₊ = C₊ Ω`, leaves `X` unchanged (`δD = D Ω`,
   `δC_L = C_L Ω`, so `δX = 0`): `X` depends on the positive-energy
   subspace alone. Only `k` in the negative block survives, so the only
   denominators are `ε₊ − ε₋ ≳ 2c²` (about 3.8e4 hartree here), never
   two levels of one block: degenerate or near-degenerate levels need
   no care. With `Q = C₋ᵀ C̄₊` and `F_kj = Q_kj / (ε_j − ε_k)`
   (`k ∈ −`, `j ∈ +`):

   ```
   Ĥ̄ = sym(C₋ F C₊ᵀ),   M̂̄ = −sym(C₋ F diag(ε₊) C₊ᵀ)
   ```

7. **The blocks.** Reading `Ĥ` and `M̂` off `S, T, V, W`:
   `V̄ += Ĥ̄₁₁`, `S̄ += M̂̄₁₁`,
   `T̄ += Ĥ̄₁₁ − Ĥ̄₂₂ + (M̂̄₁₁ + M̂̄₁₂ + M̂̄₂₁ + M̂̄₂₂)/2c²`,
   `W̄ += (Ĥ̄₁₁ + Ĥ̄₁₂ + Ĥ̄₂₁ + Ĥ̄₂₂)/4c²`. Each adjoint is returned
   symmetrized.

`S^{±1/2}` are diagonal in S's eigenbasis, so step 3 is run there, each
product with one a scaling of rows or columns, and `S̃̄` and `S̄` carried back
at its end (#6427, below).

**Matrix functions.** For symmetric `A = U diag(λ) Uᵀ` and `F = f(A)`,
`δF = U (Γ ∘ Uᵀ δA U) Uᵀ` (Daleckii–Krein), `Γ_ij` the divided
difference of `f`; so `Ā = U (Γ ∘ Uᵀ F̄ U) Uᵀ`. For the two functions
here it has a closed form with no cancellation, the same at `i = j`
(where it is `f'(λ)`):

```
f = λ^(−1/2):  Γ_ij = −1 / (√λᵢ √λⱼ (√λᵢ + √λⱼ))
f = λ^(1/2):   Γ_ij =  1 / (√λᵢ + √λⱼ)
```

The forward pass keeps the eigenvalues and eigenvectors of the `2N`
problem (recomputed: `X2cParts` keeps only `X`, `R` and the positive
energies) and `eigh` of `S` and of `M` for the reverse pass.

## The checks and the bars

`tests/x2c_gradient.rs`, water and H2S in cc-pVDZ (`N` 40 and 55
uncontracted, `n` 24 and 28 contracted), ChaCha8 seeds 5456 and 5457:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `hamiltonian(parts)` vs `x2c_parts`' `h` | bit for bit | equal |
| (b) `⟨(S̄,T̄,V̄,W̄), (δS,δT,δV,δW)⟩` vs a central difference of `⟨G, hamiltonian⟩` along the tangent, relative to the difference | 1e-8 | 1.9e-9 (H2S, the four together) |
| (a) `x2c_gradient` vs a central difference of `⟨D, x2c_core_hamiltonian⟩`, of the gradient's largest element | 1e-7 | 5.5e-11 (H2S) |
| `Σ_A g_A = 0`, of the largest element | 1e-10 | 1.1e-15 (H2S) |

**Check (b)** pairs a random symmetric `G` (entries in `[−1, 1)`) with a
tangent of each input relative to its own elements, `δO = σ_O O ∘ ρ_O`,
`ρ_O` random symmetric in `[−1, 1)`, `σ = 1e-2` for `S` and 1 for the
others, and differences along it at step `3e-3`, one Richardson level.
The test also runs each input's tangent alone and holds each to the same
1e-8 (the four together hide `W`'s share, a hundredth of the total).
Per input (relative to the difference):

| | S | T | V | W | all |
|-|---|---|---|---|-----|
| water | 6.3e-11 | 1.5e-10 | 1.0e-11 | 1.1e-9 | 7.2e-12 |
| H2S | 4.7e-10 | 1.5e-10 | 2.0e-11 | 9.7e-11 | 1.9e-9 |

H2S's "all" is the worst because its four parts cancel (−688 from terms
of ±5e3). The step was chosen from a scan: at the first tangent (every
`σ = 1`) and step 1e-4 `W` alone was 3.4e-8, the difference's rounding
(the error grew as the step shrank: 1.4e-7 at 1e-5, 1.3e-6 at 1e-6), and
`S` was curved enough that 1e-3 gave 2.4e-6, falling as `h⁴`
(2e-8 at 3e-4) — `S^(−1/2)` over `cond(S)` of a few hundred is the most
nonlinear step. Scaling `S`'s tangent by 1e-2 puts every input's
truncation and rounding below 2e-9 at one step; the analytic values did
not change across the scan (the derivation was right from the first
run), only the difference's error did.

**Check (a)**: `D` random symmetric in `[−1, 1)`, steps of 1e-3 bohr on
each coordinate, `(4 D(h) − D(2h))/3`. The bar's two terms: the
truncation, `O(h⁴)`, from a scan of the step was 4.7e-11 at 4e-3 and
1.5e-11 at 2e-3 (H2S), so about 2e-13 at 1e-3; the rounding of the
forward function, amplified by `cond(S)` (6.3e2 for H2S uncontracted,
`ε · cond(S)` = 1.4e-13, `notes/x2c.md`), over `2h`, grew as the step
shrank (1.3e-10 at 5e-4, 3.4e-10 at 2.5e-4), so the 5.5e-11 at 1e-3 is
that rounding, an absolute 1.3e-9 on a gradient of 23: `⟨D, h⟩`'s own
error near 2e-12. 1e-7 is three orders above both. No term-by-term
difference was needed, unlike `pvp_gradient`'s (`notes/pvp_gradient.md`):
`W` enters `h` as `W/4c²`, so its ~1e9 tight elements are ~1e4 in `h`,
and `h`'s contraction to the working set is where the comparison is made.

**The sum rule** is the four integral gradients' each, which already
hold it (the adjoints are a fixed matrix for all of them): 1.1e-15.

## Gold and thallium hydride: `R` in S's eigenbasis (#6427)

The forward pass repeats `x2c`'s, so it takes `x2c`'s `R`
(`atomic::Renormalization`; `notes/x2c.md`, "Gold and thallium"), and the
reverse pass works from the same factors rather than from dense `S^{±1/2}`.
Against PySCF's `sfx2c1e_grad`, contracted x2c-SVPall-2c, one fixed dense
symmetric `D`, a one-off check (not gated): the largest error of a component

| | max \|g\| | dense product | S's eigenbasis |
|---|---|---|---|
| TlH | 30.4 | 2.7e-8 (8.9e-10) | 2.4e-9 (7.9e-11) |
| AuH | 70.4 | 1.3e-7 (1.8e-9) | 2.1e-9 (2.9e-11) |

(hartree/bohr; of the largest component.)

## Beside PySCF (not gated)

`reference/x2c_gradient.py`: at PySCF's converged X2C DF-RHF density of
water in contracted cc-pVDZ (`rhf.py`'s), `Σ D ∂h/∂R` from `pyscf.x2c.sfx2c1e_grad.hcore_grad_generator` with the
default `xuncontract` (`water_gradient.npy`). `tests/x2c_gradient.rs`'s
`gradient_beside_pyscf` prints the comparison at the density
`experimental/host_scf` computes over the crate's own core Hamiltonian
(`notes/rhf.md`, #5787): **1.9e-10** of the largest element, 5.906
hartree/bohr, which is the two SCFs' stopping error (at one density read
by both sides, before #5787, 2.4e-14). A third program's number, implied by (a), and not held
to a bar.

## Runs

The cloud container (4 cores shared with two sibling builds), debug,
`-j 2`, `RAYON_NUM_THREADS=2`:

- `cargo test --locked --test x2c_gradient`: 4 passed, 0 ignored,
  28–42 s for the four in parallel. Alone: check (a) 22–28 s for both
  molecules, of which the **H2S check is 13.7–18.4 s** (its analytic
  gradient 0.9–1.2 s, the rest the 36 forward evaluations of the
  difference), against the 5-minute bar; water 7.6–9.9 s (analytic
  0.5–0.7 s). Check (b) 17 s (40 forward evaluations, each a `2N`
  eigenproblem of up to 110, for the differences), the bit-for-bit forward 1.5 s, PySCF's comparison
  0.5 s.
- `reference/x2c_gradient.py` (from the worktree root,
  `OMP_NUM_THREADS=2 uv run --group tools
  experimental/relativistic/reference/x2c_gradient.py`): 0.09 s (0.7 s
  wall with start-up); a rerun rewrote both files byte for byte.

## Decisions

- **The forward function is repeated, not exposed from `x2c`.** The
  reverse pass needs the `2N` eigenvectors, and the adjoint check needs
  the construction at given matrices; `x2c`'s `decouple` is private and
  `X2cParts` keeps neither. `hamiltonian` repeats `decouple`'s
  operations in its order, held equal to `x2c_parts`' `h` with
  `assert_eq!`, so a drift in either breaks a test. Making `decouple`
  public in `x2c.rs` (returning the eigenvectors too) would remove the
  copy (a follow-up, outside this module).
- **The API** takes `&X2cParts` for the adjoints (reading only `n`, `s`,
  `t`, `v`, `w`), so the check perturbs a clone's four fields; no
  separate input struct.
- **`D`'s size** is checked against the contracted set and returned as
  `Error::config`, since it is known only once the stamp is placed.
