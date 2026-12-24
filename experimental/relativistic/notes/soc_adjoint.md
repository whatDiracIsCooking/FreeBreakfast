# soc_adjoint — the adjoint form: the nuclear gradient of a spin-orbit coupling and of a level, one Z-vector solve each (#5653)

`src/soc_adjoint.rs` gives the whole `3 n_atom` gradient of a scalar of
the spin-orbit track at the harness's point (`notes/soc_harness.md`):
`s_IJ` (`soc_partials`) or a spin-orbit level's energy `E_n`
(`state_interaction`). It needs one Z-vector solve per scalar, not one
response per coordinate. The solves are the harness generator's, taken as
linear maps on this module's right-hand sides.

## What was built

- `Coupling::weighted(self, β: [f64; 3]) -> Coupling` and
  `Coupling::contraction() -> [f64; 3]` in `src/soc_partials.rs`. The
  three partials (`orbital_gradient`, `ci_gradient`, `operator_gradient`)
  take `β_k` where they took `2 w v_k`, so they become the partials of the
  linear `Σ_k β_k v_k`. `value()` is still `s_IJ`. `contraction()` is
  `v_k`.
- `state_interaction(point, states, energies) -> Result<StateInteraction>`:
  `H_spin-free + H^SO` over the sublevels at a `soc_tangent::Point`
  (`soc::matrix` over the active `Cᵀ h^k C`, `spin_rdm`'s densities),
  diagonalized.
- `Adjoint::coupling(point, states, [i, j])` and
  `Adjoint::level(point, states, &levels, set)`: one scalar's explicit
  gradient and right-hand sides. A level is taken by its set: one level,
  or a degenerate set whole (its trace).
- `Adjoint::explicit()` (`3 n_atom`), `orbital_rhs()` (`g`'s active
  columns, `nmo × ncas`), `ci_rhs()` (`r_I`, one per state), `weights()`
  (`w_I`).
- `Adjoint::gradient(point, &Multipliers { density, overlap, generator })`:
  the whole gradient, `3 n_atom` at `3 A + k`.

## The Lagrangian

The point is CASCI(4,3) in the canonical RHF orbitals, and along a
direction `d` the orbitals move by `dC/dt = C U` and the CI vectors by
`dc_I/dt` in the fixed determinant basis (`notes/soc_harness.md`). For
either scalar `X`,

```text
dX/dt = e · d + ½ ⟨g, U⟩ + Σ_I ⟨r_I, dc_I/dt⟩ + Σ_I w_I dE_I/dt.
```

- `e` is the **explicit** term: the operator's own derivative,
  `soc_integral_gradient` at `Σ P^k`, and the reorthonormalization,
  `−¼ ⟨C g^σ Cᵀ, ∂S⟩` (`soc_tangent`'s `symmetric_gradient`). `½ ⟨g, A⟩`
  of `soc_tangent` is `½ ⟨g, U⟩`, since `g` is antisymmetric.
- `g` is `orbital_gradient` and `r_I` `ci_gradient`, summed over the
  pairs the scalar is made of.
- **`s_IJ`** is one pair, unweighted, and has `w = 0`.
- **A level set** `Σ_{n∈set} E_n` is Hellmann–Feynman in its vectors `V_n`:
  `dE_n = Σ_I w_In dE_I + V_n† dH^SO V_n`. Each block of `H^SO` is linear
  in its pair's `v_k`, so the second term is `Σ_pairs Σ_k β_k dv_k` with
  `β_k = Σ_n Re V_n† M_k V_n`, `M_k` the block (`soc::block`) at the unit
  `v_k`. A flip block's adjoint at `(j, i)` adds its real part again, so a
  flip pair's `β` is twice that. Each ordered pair of `soc::matrix` is one
  `Coupling::weighted(β)`. A triplet's own block is skipped: its density
  is symmetric against an antisymmetric `h^k`, so its `v_k` is zero at
  every geometry. `w_I = Σ_n w_In`, `state_interaction`'s weights.

The responses are linear in `d`, and the generator solves their equations
transposed, once per scalar:

1. **The CI Z-vector**, in the fixed orbitals: `⟨r_I, dc_I/dt⟩ =
   −⟨z_I, H^t c_I⟩` with `(H − E_I) z_I = r_I` off `c_I`, by the sector's
   dense eigenvectors (the harness's resolvent, transposed: it is
   symmetric). `w_I dE_I/dt = w_I (⟨c_I, H^t c_I⟩ + e_core^t)`: the CI
   vector is stationary. Both meet `H^t` through the bra–ket symmetrized
   transition RDMs `γ = Σ_I (w_I γ_II − γ_{z_I c_I})` and `Γ`.
2. **The orbital source**: `H^t` holds `C^t = C U` in `h1eff`'s two
   `C_a^t`, the core density's response, and the four `C_a^t` of
   `(pq|rs)`, so the CI part adds `X_ci` to `X = ½ g`: `2 Cᵀ F_c C_a γ +
   2 (x q|r s) Γ_pqrs` on the active columns, `4 Cᵀ (G[C_a γ C_aᵀ] + w
   F_c) C_c` on the core ones.
3. **The CPHF Z-vector.** `U` is, by the harness's blocks, `−½ Cᵀ S^t C`
   on the diagonal and inside the core and inside the external virtuals,
   the CPHF solution `m` on the vo block, and canonical,
   `(F^t_ij − ε_j S^t_ij)/(ε_j − ε_i)`, everywhere else, with `F^t` the
   whole Fock derivative at `m`. So `⟨X, U⟩` reaches `m` directly and
   through `G[D^t(m)]` in the canonical blocks: `Y = X_vo + 4 C_vᵀ G[M_Q]
   C_o`, `Q = X/(ε_j − ε_i)` on the canonical blocks, `M_Q = sym(C Q Cᵀ)`.
   The CPHF matrix `δ(ε_a − ε_i) + 4 (ai|bj) − (ab|ij) − (aj|bi)` is
   symmetric, so `A z = Y` (dense, `np.linalg.solve`), and `⟨Y, m⟩ =
   ⟨z, b⟩`, `b` the CPHF right-hand side.
4. **The multipliers.** What is left is explicit in the integral
   derivatives: `⟨R_h, ∂h⟩ + ⟨W, Cᵀ ∂S C⟩ + Σ ∂(μν|λσ) Γ^AO + w ∂E_nn`.
   `R_h = M_Q − sym(C_v z C_oᵀ) + C_a γ C_aᵀ + w D_c` meets the core
   Hamiltonian's derivative; `W` collects every `S^t` (`−½ X` on the
   fixed blocks, `−Q ε_j` on the canonical ones, `z ε_i` on vo, and the
   occupied block's `−2 C_oᵀ G[R_F] C_o` from `D^t`'s `−½ S^t_oo`).

**What is Rust and what is the harness.** The Rust side owns the
right-hand sides (`g`'s active columns, `r_I`, `w_I`), the explicit term,
and the contraction of the multipliers with the derivative integrals the
crate has: `C R_h Cᵀ` with `∂T + ∂V` (`kinetic_gradient`,
`potential_en_gradient`), `C W Cᵀ` with `∂S` (`overlap_gradient`), and
`pV×p` (`soc_integral_gradient`). The generator
(`reference/soc_harness.py --adjoint`) reads the right-hand sides from
`data/soc_adjoint/<m>_rhs.json`, does steps 1–4 in numpy (the crate has no
two-electron integrals and no solver), and commits the multipliers. The
two-electron derivative contraction and the nuclear repulsion's `w ∂E_nn`
come back as one `3 n_atom` vector, `_generator`. So the spin-free
state-energy gradients `dE_I` enter through the same one solve. They are
not PySCF's CASCI gradient, which the issue named; that is held against
them, measured (below).

**The cost against 3 n_atom tangents.** The tangent (#5649) needs, per
coordinate, a CPHF solve, the Fock derivative over the derivative
integrals and the CI responses of every state: `3 n_atom` of each, shared
by every scalar. The adjoint needs per scalar one CI solve per state (a
3×3 or 9×9 resolvent), one CPHF solve, and one contraction of the
derivative integrals over all coordinates at once (the cost of one
gradient). It wins when the scalars are fewer than `3 n_atom`; here, with
4 atoms and 16 scalars per molecule, the counts are 16 solves against 12.
Measured in the generator: the 16 adjoint solves with their two-electron
contractions took 3.9 s (formaldehyde) and 4.1 s (thioformaldehyde), and
the forward responses 1.7 s and 4.6 s per direction (the dot-product
check's three directions, 5.2 s and 13.9 s), so 12 coordinates would take
about 21 s and 56 s.

## The files

Under `reference/data/soc_adjoint/`, `<m>` = `formaldehyde` or
`thioformaldehyde`, a target `<t>` = `<op>_pair<i>` (`s_IJ` of the
harness's pair `i`) or `<op>_levels<set>` (a level set, e.g. `levels1-2`,
the indices into the ascending levels), `<op>` = `pnucxp` or `amfi`: 8
targets per operator, 16 per molecule (2 pairs, and the 8 levels in 6
sets: (1, 2) and (5, 6) are degenerate). 130 files, 674 KB; the largest is
`thioformaldehyde_rhs.json`, 82 KB.

| File | Shape | What |
|------|-------|------|
| `<m>_rhs.json` | | written by `tests/soc_adjoint.rs` (`FB_SOC_ADJOINT_WRITE=1`): `molecule`, `nmo`, `ncore`, `ncas`, `states`, and per target `name`, `operator`, `kind`, `members`, `orbital` (`g[:, active]`, column-major `nmo × 3`), `ci` (`r_I` per state, `CiVector` layout), `weights` (`w_I`) |
| `<m>_<t>_density` | `nmo (nmo + 1) / 2` | `R_h` over the MOs, `Cᵀ S R_h S C`, packed lower (`linalg::unpack_lower`) |
| `<m>_<t>_overlap` | `nmo (nmo + 1) / 2` | `W`, symmetrized, packed lower |
| `<m>_<t>_generator` | `3 natm` | the two-electron derivative and `w ∂E_nn`, row `3 A + x` |
| `<m>_<t>_z` | `nvir × nocc` | the CPHF multipliers (the record; nothing reads them) |

To regenerate, from the worktree root:

```bash
cd experimental/relativistic && FB_SOC_ADJOINT_WRITE=1 cargo test --locked --test soc_adjoint && cd ../..
OMP_NUM_THREADS=2 uv run --group tools experimental/relativistic/reference/soc_harness.py --adjoint
OMP_NUM_THREADS=2 uv run --group tools experimental/relativistic/reference/soc_harness.py --adjoint --check
```

`--adjoint` reruns the reference point only (not the 18 displaced ones)
and writes only `data/soc_adjoint/`; without it the harness is as before,
its 80 files byte for byte (rerun below).

## The checks and the run (2 threads, the cloud container)

| Check | Where | Bar | Largest |
|-------|-------|-----|---------|
| (a) of the weight: `Σ β_k v_k`'s orbital partial vs a central difference (Richardson) | Rust | 1e-8 | 1.3e-11 |
| (a) of the weight: CI and operator partials (linear, t = 1) | Rust | 1e-11 | 1.1e-15 |
| right-hand sides vs the committed JSON, of each array's largest | Rust | 1e-12 | 0.0 |
| levels vs the harness's, hartree | Rust | 1e-9 | 0.0 |
| **(b)** `⟨∇s_IJ, d⟩` vs the tangent's `d s_IJ/dt`, of the largest tangent: formaldehyde; thioformaldehyde | Rust | 1e-8 | 5.6e-13; 3.0e-12 |
| **(a)** `⟨∇E, d⟩` vs the harness's difference (a degenerate set by its trace), of the largest `dE/dt`: formaldehyde; thioformaldehyde | Rust | 1e-6 | 2.7e-9; 1.5e-8 |
| translation sum rule, of the gradient's largest | Rust | 1e-8 | 2.3e-11 |
| rotation sum rule, of the gradient's largest | Rust | 1e-8 | 5.2e-11 |
| CPHF Z-vector residual, relative | generator | 1e-10 | 8.2e-16 |
| CI Z-vector residual, relative | generator | 1e-10 | 9.5e-14 |
| the dense CPHF matrix vs the forward solve's map, relative | generator | 1e-12 | 2.4e-15 |
| `⟨z\|H\|c⟩` vs its transition RDMs, relative | generator | 1e-12 | 5.6e-16 |
| the multipliers along each direction vs the forward responses (`responses`' `U`, `dc_I/dt`, `H^t`), of the largest | generator | 1e-9 | 1.1e-11 |
| the point vs the harness's `C` | generator | 1e-9 | 0.0 |
| committed files vs recomputation (`--check`; the right-hand sides rewritten since, #6163) | generator | 1e-9 | 1.1e-13 |
| **measured, not gated**: `dE_I` through this solve vs PySCF's `grad.casci`, of the largest | generator | 1e-6 | 7.9e-6 |

All of check (b) and check (a) pass, both molecules, both operators, both
pairs and every level set. Check (b)'s two sides differ only by where the
linear solves sit, and agree to 3e-12, the solves' residuals and
rounding. Check (a)'s 1.5e-8 is the harness's difference's own error
(its O(h⁴) estimate is 1.4e-9 of the largest, and its noise floor about
5e-9 hartree/bohr on a level, `notes/soc_harness.md`).

**PySCF's CASCI gradient misses this solve's `dE_I` by 7.9e-6 of the
largest**, a bar of 1e-6 missed. It is measured and not gated, and the
committed gradients do not use it. This solve's `dE_I` is the one the
levels' check (a) holds to 1.5e-8 and the forward responses to 1.1e-11.
PySCF's `grad.casci` solves its CPHF with `lib.krylov` at `tol` 1e-9 and
`max_cycle` 30, which the harness found leaves a residual of about 1e-6 of
the vo block (its "The CPHF is refined"); that is the size of the miss.

Times. The generator's `--adjoint` write: 66.5 s (formaldehyde 18.5 s,
thioformaldehyde 47.3 s; of which the 16 solves 3.9 s and 4.1 s, the
dot-product check 5.2 s and 13.9 s, the PySCF comparison 4.8 s and
20.3 s); a second write 62.3 s and changed no byte (`sha256sum` of all 130
files identical); `--check` 58.1 s, writing nothing. `cargo test --test
soc_adjoint` (debug): 39.5 s, formaldehyde 9.8 s and thioformaldehyde
29.7 s, mostly the explicit terms (`pvxp_gradient` once per target).
