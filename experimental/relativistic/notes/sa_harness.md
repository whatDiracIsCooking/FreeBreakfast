# sa_harness — the shared-orbital harness (#6162)

`reference/sa_harness.py` writes the physical points of the shared-orbital
spin-orbit track: SA-CASSCF(4,3) over two singlets and two triplets in one
set of orbitals, with the couplings, the levels and everything they are made
of differenced along three directions. #6166 (`sa_response`), #6174
(`soc_sa_tangent`), #6177 (`soc_sa_adjoint`) and #6180 (the DLU core) are
checked against it. It has no Rust side. The states, determinants, sublevels
and `H^SO` are `spin_states`' (`notes/spin_states.md`), the directions, steps
and Richardson formula `soc_harness`' (`notes/soc_harness.md`); both are
imported.

From the worktree root, on two threads:

```bash
OMP_NUM_THREADS=2 uv run --group tools experimental/relativistic/reference/sa_harness.py          # write, then check
OMP_NUM_THREADS=2 uv run --group tools experimental/relativistic/reference/sa_harness.py --check  # check only
```

A write leaves every committed file that the recomputation matches to 1e-9
as it is. `--check` writes nothing, recomputes everything (the displaced
points too), asserts the bars and exits 1 on any failure.

## The point

Formaldehyde and thioformaldehyde, contracted cc-pVDZ, the geometry of
`data/molecules.json`. The averaged energy is `Σ_I w_I E_I`, `w_I = 1/4`,
over `singlet0, singlet1` (M_S = 0, nelec (2, 2)) and `triplet0, triplet1`
(M_S = 1, nelec (3, 1)).

| `<ham>` | core Hamiltonian | spin-orbit operators `<op>` |
|---|---|---|
| `nr` | `T + V` | `pnucxp`; `amfi` = `pnucxp` + `amfi.atomic_blocks` |
| `dlu` | `dlu.dlu_hcore` | `x2c_amfi` = `x2c_amfi.operator` |

The one-electron part of an operator is computed at each geometry. The atoms'
two-electron blocks are computed once, at the reference, and do not move.
The two-electron repulsion is the bare one under both Hamiltonians.

PySCF's `state_average_mix_` (two `direct_spin1` solvers, the singlet one with
`fix_spin_`) gives the start, at `conv_tol_grad` 1e-6: it is a start, so its
convergence is not asserted. Newton steps on the coupled equations below then
take the orbital gradient's 2-norm from 4e-7 (formaldehyde) or 2e-7
(thioformaldehyde) to 2e-13 in one step. The last orbitals are put in the reference's convention:

- **core and external**: the eigenvectors of the averaged Fock matrix
  `F_c + G[D_active]` in each block, ascending;
- **active**: the natural orbitals of the averaged density, occupations
  descending, which are π, n, π* (the out-of-plane share of the p
  coefficients is asserted to 1e-6);
- **signs**: `spin_states.fix_phase` in PySCF's basis, for each orbital and
  each CI vector.

| | formaldehyde `nr` | formaldehyde `dlu` | thioformaldehyde `nr` | thioformaldehyde `dlu` |
|---|---|---|---|---|
| nao = nmo, ncore | 38, 6 | 38, 6 | 42, 10 | 42, 10 |
| active occupations | 1.7016, 1.4998, 0.7986 | 1.7015, 1.4998, 0.7987 | 1.6891, 1.4998, 0.8111 | 1.6890, 1.4998, 0.8113 |
| lowest curvature (hartree) | 0.095 | 0.095 | 0.095 | 0.096 |
| `s_IJ` (S₀, T₁), cm⁻¹ | 104.81; 64.40 | 64.37 | 215.15; 171.27 | 168.73 |
| `s_IJ` (S₁, T₂), cm⁻¹ | 94.38; 60.50 | 60.47 | 204.49; 164.68 | 162.18 |

(`nr` columns: `pnucxp`; `amfi`.) The lowest curvature is the smallest
eigenvalue of the orbital Hessian with the CI vectors eliminated: every point
is a minimum of the averaged energy.

**A displaced point** starts from the reference's orbitals, orthonormalized
in the displaced overlap, not from PySCF's optimizer, so all points are on
one branch. Newton converges it, and then each of the core, active and
external blocks is rotated to maximum overlap with the reference's block
(`C_refᵀ S(t) C(t)` symmetric positive). The CI vectors are then the sector's
eigenvectors in those active orbitals, each signed by its overlap with the
reference's. So

    dC/dt = C U,   U = κ − ½ Cᵀ S^t C,

with `κ` antisymmetric and zero inside each of the three blocks: the
active-active block of `U` is `−½ Cᵀ S^t C`, and any active-active rotation is
in `dc_I/dt`. `⟨c_I, dc_I/dt⟩ = 0`. Every overlap followed (a block's singular
values, a CI vector's) is asserted above 0.9.

**`s_IJ` and the levels.** `s_IJ = √(Σ_{M,M'} |⟨I M| H^SO |J M'⟩|²)` for
`pairs`, (S₀, T₁) then (S₁, T₂), is computed as `|V| / √2` with
`V_k = Σ_pq h^k_pq ⟨T, M = 1| a†_pα a_qβ |S⟩` from PySCF's `des_b` and
`cre_a`: Wigner–Eckart, since `H^SO` has `i h^k (s_k)` with `(s_x)_αβ = ½`,
`(s_y)_αβ = −i/2`, so that the M = 1 element squared is
`(V_x² + V_y²)/4`. The levels are the eigenvalues of the state energies on
the diagonal plus `hso_matrix`. Both are held to `so_matrix`, which applies
the whole active Hamiltonian in the Fock space, at every point.

There are eight levels. Two pairs are exactly degenerate, (1, 2) and (5, 6);
`level_sets` in the JSON lists the six sets, and a derivative is written
**per set, as the sum over it**. The next smallest gap is 3.6e-7 hartree
(formaldehyde, `amfi` and `x2c_amfi`, levels 6 and 7).

## The files

Under `reference/data/sa_harness/`: 150 files, 0.8 MB on disk, the largest
14 KB. `<m>` is the molecule, k = 0, 1, 2. Every `.npy` is float64, column
major (`common.save`). Units: hartree, bohr.

| File | Shape | What |
|------|-------|------|
| `<m>_directions` | 12 × 3 | the unit directions, row `3 A + x`; `soc_harness`' own |
| `<m>_<ham>.json` | | `nao`, `nmo`, `ncore`, `ncas`, `weights`, `occupations`, `e_core` (core and nuclear), `e_nuc`, `states` (label, S, nelec, energy, shape), `sublevels`, `pairs`, `operators`, `level_sets` (per operator), `directions`, `seed`, `steps`, `check_step` |
| `<m>_<ham>_mo_coeff` | nao × nmo | `C`, the tree's AO basis; core, active, external |
| `<m>_<ham>_ci_<state>` | (3, 3), (1, 3) | `c[ia, ib]`, PySCF string order |
| `<m>_<ham>_energies` | 4 | the state energies, total |
| `<m>_<ham>_<op>_soc` | 2 | `s_IJ`, `pairs` order |
| `<m>_<ham>_<op>_levels` | 8 | the levels, ascending |
| `<m>_<ham>_d<k>_denergies` | 4 | `dE_I/dt` |
| `<m>_<ham>_d<k>_dmo` | nao × nmo | `dC/dt = C U`, the tree's AO basis (the functions moving) |
| `<m>_<ham>_d<k>_dci_<state>` | as `ci_<state>` | `dc_I/dt` |
| `<m>_<ham>_d<k>_<op>_dsoc` | 2 | `ds_IJ/dt` |
| `<m>_<ham>_d<k>_<op>_dlevels` | 6 | `d/dt` of each level set's sum |

Every `d<k>` array is a differenced total, `(4 D_{1e-3} − D_{2e-3}) / 3`,
never an analytic response. One whose largest element is under 1e-8 is zero
by symmetry and is written as zeros (`dci_triplet1`, as in `soc_harness`). There is no `mo_energy`: the orbitals have none.

## The equations, for `sa_response.py`

`Equations(hcore, eri, e_nuc, c, ncore)` takes the core Hamiltonian as a
matrix and holds the point's integrals, sectors, states and averaged
densities; `committed_point(name, ham)` builds one from the committed
orbitals, with no optimizer. With `D` and `Γ` the densities over the core and
active orbitals (`E = Σ h D + ½ Σ (pq|rs) Γ`),

    F_pq = Σ_r h_pr D_rq + Σ_rst (pr|st) Γ_qrst,   dE = 2 Σ_pq F_pq κ_pq   under C → C (1 + κ),

- `fock(d, g)` is `F`, linear in the densities, so also a transition density's
  (`pair_density`, symmetrized over bra and ket). At a derivative integral set
  it is the explicit part of the right-hand side.
- `fock_response(d, g)` is `A[p, q, m, r]` with
  `F'_pq = (κᵀ F)_pq + Σ_mr κ_mr A[p, q, m, r]` for **any** κ, so the
  overlap's part takes `−½ Cᵀ S^t C` for it.
- `gradient()` is `g_pq = 2 (F_pq − F_qp)` over `pairs`: active-core,
  external-core, external-active, p the higher block, in that order, q
  fastest.
- `ci_coupling()[I][x, pair] = ⟨x| ∂H/∂κ_pair |c_I⟩` over every determinant.
- `matrix()` is the dense coupled matrix over `(κ, dc_I …)`:

      ⎡ ∂g/∂κ        2 w_I B_Iᵀ Q_I             ⎤
      ⎣ 2 w_I Q_I B_I   2 w_I (H − E_I + c_I c_Iᵀ) ⎦ ,   Q_I = 1 − c_I c_Iᵀ,

  the CI blocks at `ci_slices` after the `pairs`. It is symmetric at the
  point. The other state of the same spin is **not** projected out of
  `dc_I`: `H − E_I` is invertible on it, which fixes the rotation between the
  two by first-order perturbation theory at the state energies. That rotation
  drops out of the orbital rows, the weights being equal.

303 unknowns for formaldehyde, 431 for thioformaldehyde, so a dense solve.

`Integrals(hcore, eri, e_nuc, c, ncore)`, the base class, is the part of
`Equations` that is linear in the integrals and diagonalizes nothing: built
on the derivative integrals along a direction (`soc_harness.AoDerivatives`)
it gives `h1^t`, `eri_act^t`, `e_core^t` and the explicit `F^t`. Assembled
that way outside the committed script (not a gate; the solver and its bar are
#6166's), one solve per direction reproduced the `nr` files' `dmo` to 1.1e-10
and `dci_*` to 1.2e-9 of each array's largest element, over both molecules
and all three directions.

## The checks and the run

| Check | Bar | Largest |
|-------|-----|---------|
| the orbital gradient's 2-norm, every point | 1e-10 | 2.2e-13 |
| `‖(H − E_I) c_I‖`, every point | 1e-10 | 3.3e-14 |
| `⟨S²⟩ − S(S + 1)`, every sublevel of every point | 1e-12 | 1.8e-15 |
| `nr`: the differenced `dE_I/dt` vs PySCF's `state_average_mix` gradient, of the largest | 1e-6 | 1.0e-8 |
| `R(4h, 2h)` vs `R(2h, h)`, of the largest, `nr`; `dlu`: `dE_I/dt` | 1e-6 | 2.2e-8; 1.5e-8 |
| the levels | 1e-6 | 2.3e-8; 1.5e-8 |
| `ds_IJ/dt` | 1e-6 | 6.1e-10; 2.8e-10 |
| `dC/dt` | 1e-6 | 1.6e-10; 1.6e-10 |
| `dc_I/dt` | 1e-6 | 2.2e-9; 2.7e-9 |
| `s_IJ` vs `so_matrix`, of the largest, every point | 1e-10 | 1.1e-15 |
| the levels vs `so_matrix`, hartree, every point | 1e-10 | 5.7e-14 |
| the coupled matrix vs its transpose, of the largest | 1e-10 | 2.1e-15 |
| `fock_response` at a random general κ vs a difference, of the largest | 1e-9 | 1.3e-12 |
| committed files vs recomputation (`--check`) | 1e-9 | 0.0 |

PySCF's gradient is solved tighter than its default (`conv_rtol` 1e-11) from
the polished orbitals and vectors, and with plain solvers: a spin penalty has
no place in the response.

**The energy totals carry the rounding of a 437 hartree energy.** A few
1e-13 hartree over a step of 1e-3 bohr is about 1e-9 hartree/bohr, up to
2e-8 of the largest `dE_I/dt` along a direction. The run is repeatable bit
for bit on one machine with the same thread count. Under another BLAS kernel
(`OPENBLAS_CORETYPE=Haswell`, one thread) thioformaldehyde's `nr` `denergies`
and `dlevels` moved by up to 2.0e-8 of their largest and no other file by
more than 5.4e-10. So on another processor `--check` can miss its 1e-9 on
those totals ("committed totals"), 50 times inside the bar they are used at;
the point itself ("committed point") holds.

`--check` fails a planted change: `formaldehyde_dlu_d1_x2c_amfi_dsoc`'s
element 0 scaled by 1 + 1e-6 gave "committed totals vs recomputation:
1.000e-06 > 1e-09", exit 1.

Times (2 threads, the cloud container's 4 cores shared with sibling runs):
one write 206 s, one `--check` 224 s; earlier runs at a load average of 8 to 9
took up to 369 s. The three `nr` directions of thioformaldehyde, with
PySCF's four response solves, are the longest part, 140 s.
