# soc_harness — the spin-orbit derivative harness (#5643)

`reference/soc_harness.py` writes the one physical point of the spin-orbit
derivative track and its responses. #5649 (`soc_tangent`) and #5653
(`soc_adjoint`) are checked against it and nothing else. It has no Rust
side of its own. The states, the determinants, the sublevels and `H^SO`
are `spin_states`' (`notes/spin_states.md`). The generator imports its
helpers (`Fock`, `lowest`, `sublevel_vectors`, `so_matrix`, `so_levels`,
`hso_matrix`, `soc_norms`, `fix_phase`, `coefficients_to_tree`,
`operator_pnucxp`) and does not copy them. The AMFI blocks are
`amfi.atomic_blocks`.

From the worktree root, on two threads:

```bash
OMP_NUM_THREADS=2 uv run --group tools experimental/relativistic/reference/soc_harness.py          # write, then check
OMP_NUM_THREADS=2 uv run --group tools experimental/relativistic/reference/soc_harness.py --check  # check only
```

`--check` writes nothing. It recomputes everything, asserts the bars below,
holds every committed array to the recomputation (1e-9 of the array's
largest element, absolute 1e-17 for an array under 1e-8) and every JSON to
it (`spin_states.json_close`), and exits 1 on any failure. The write is
deterministic: every SCF, every J/K build and every integral runs on one
OpenMP thread (`lib.with_omp_threads(1)`, as `spin_states` does), and a
rerun rewrites every file byte for byte.

## The point

Formaldehyde and thioformaldehyde from `data/molecules.json`, contracted
cc-pVDZ (`common.mole(name, "contracted")`), at the geometry stored there.
The method is CASCI(4,3) in the RHF orbitals: RHF at `conv_tol` 1e-14 and
`conv_tol_grad` 1e-11, with `max_cycle` 200. PySCF's default of 50 stops
formaldehyde at |g| = 1.3e-11, unconverged; it converges at cycle 54. The
active orbitals are HOMO−1, HOMO and LUMO (π, n, π*). The states are the
two lowest singlets at M_S = 0 and the two lowest triplets at M_S = 1, as
in `spin_states`. The point reproduces `spin_states`' committed files
(`mo_active`, the four `ci_*`, `pnucxp_soc`, `amfi_soc`,
`pnucxp_so_levels`) to 2.2e-11 of each array's largest element.

| | formaldehyde | thioformaldehyde |
|---|---|---|
| nao = nmo | 38 | 42 |
| nocc, ncore | 8, 6 | 12, 10 |
| active (MO index) | 6, 7, 8 | 10, 11, 12 |
| smallest MO gap (hartree) | 1.98e-4 (MOs 12, 13, external) | 1.06e-3 (MOs 3, 4, core) |

**s_IJ**: `SOC_IJ = √(Σ_{M,M'} |⟨I M| H^SO |J M'⟩|²)` (`soc_norms`). It is
written for the pairs (S₀, T₁) = (`singlet0`, `triplet0`) and (S₁, T₂) =
(`singlet1`, `triplet1`): the spectroscopic numbering, T₁ the lowest
triplet.

**The levels**: the eigenvalues, ascending, of the sublevel matrix
`H = H_spin-free + e_core + H^SO` (`so_matrix`, `so_levels`), total
energies in hartree. There are **eight**, not the twelve the issue wrote:
two singlets and two triplets have 1 + 1 + 3 + 3 sublevels, in
`spin_states`' matrix order. Two pairs are exactly degenerate, (1, 2) and
(5, 6): their stored gap is 0.0 under both operators and in both
molecules. Each pair stays degenerate at every displaced geometry, so the
two derivatives in a pair agree to every digit. A tangent must take a
pair's derivative as a degenerate pair. Every other gap is at least
4.4e-7 hartree (formaldehyde, `amfi`, levels 6 and 7).

**The operators**, `OPERATORS`:

- `pnucxp`: `(α²/2) int1e_pnucxp`, bare charges (`operator_pnucxp`),
  computed at each geometry.
- `amfi`: `pnucxp` at each geometry plus the atomic blocks
  `amfi.atomic_blocks(tree)`. These are each atom's `(α²/2) [J − 3/2 (K1 +
  K2)]` at its element's baked SAD stamp, on that atom's diagonal block of
  the tree basis. They are computed once, at the reference point, and
  **do not move**. A one-centre block is the same at any position of its
  atom, so they need no derivative. The O and S blocks equal the committed
  `data/amfi/{o,s}_atomic_h2e.npy` exactly (0.0). The C and H blocks have
  no committed file and come from the same function.

## The conventions

**Directions**: `<m>_directions` is `(3 natm, 3)`. Column k is direction k,
and row `3 A + x` is atom A's Cartesian x (atoms in `molecules.json`'s
order). The rows are drawn from `default_rng(5643)` as standard normals.
The translations and rigid rotations are projected out (the rotations
about the geometric centre; any centre spans the same space once the
translations are included). Each column is then normalized to unit length
over the 12 Cartesians. The geometry along direction k is
`R(t) = R₀ + t d_k`, t in bohr. Every derivative here is `d/dt` at t = 0,
in units per bohr.

**MO coefficients**: `<m>_mo_coeff` is `C`, `nao × nmo`, in the **tree's**
AO order and normalization (`coefficients_to_tree`: a PySCF coefficient
divided by the contraction norm). `Cᵀ S_tree C = 1`. The columns are the
canonical RHF orbitals in energy order, and each column's sign is
`fix_phase`'s (its largest PySCF-basis coefficient positive), so the
active columns are `spin_states`' `mo_active`.

**The orbital response**: `<m>_d<k>_u` is `U`, `nmo × nmo`, with

    dC/dt = C U,   i.e.  dC[:, q]/dt = Σ_p C[:, p] U[p, q],

so that `U + Uᵀ + Cᵀ S^t C = 0`. Here `S^t` is the derivative of the
tree-basis overlap along the direction, with the functions moving with
their atoms (the crate's `S` derivative). `U` does not depend on the AO
basis, because the tree's functions are fixed multiples of PySCF's. Its
blocks, with core `c` (MOs `0..ncore`), active `a` (`ncore..ncore+3`) and
external virtual `e` (the rest):

- **occupied–virtual** (`U[nocc:, :nocc]`): PySCF's CPHF (`scf.cphf.solve`
  on the fixed-density Fock derivative and `Cᵀ S^t C`), refined as below.
- **inside the core and inside the external block**:
  `U = −½ Cᵀ S^t C`. The CASCI is invariant to a rotation inside either
  block, so these orbitals are followed by **maximum overlap**, not
  canonically. At a displaced geometry the core (external) columns are
  the re-converged core (external) space's orthonormal basis whose
  overlap with the reference's, `C_refᵀ S(t) C(t)`, is symmetric positive
  (Löwdin, by SVD). The derivative of that basis is exactly `−½ Cᵀ S^t C`
  inside the block. The canonical choice there is ill-conditioned:
  formaldehyde's external MOs 12 and 13 are 1.98e-4 hartree apart, its
  canonical `U` reached 48.8, and the differenced `C(t)` missed it by
  4e-3. With maximum overlap, `|U|` is at most 1.23.
- **every other element** (active–active, core–active, active–external,
  and the occupied block of a virtual column): **canonical**, because
  the active orbitals are the canonical ones at every geometry:

      U[i, j] = (F^t_ij − ε_j S^t_ij) / (ε_j − ε_i),   i ≠ j,
      U[i, i] = −½ S^t_ii,

  `F^t = Cᵀ (∂F + G[D^t]) C`, where `∂F` is the Fock derivative at fixed
  density and `G[D^t]` is the response of the density the CPHF solution
  gives. The same formula over the vo block reproduces the CPHF solution
  to 1.8e-12 of its largest element.

At a displaced geometry each **active** orbital is the canonical one,
signed by its overlap `C_ref[:, k]ᵀ S(t) C(t)[:, k]` with the reference's.
`S(t)` is the overlap at the displaced geometry, applied to the two
coefficient vectors. The generator asserts that every such overlap, and
every singular value of a block's overlap, exceeds 0.9, so an orbital swap
would fail rather than flip a sign.

**The CI response**: `<m>_d<k>_dci_<state>` is `dc_I/dt`, the shape of
`<m>_ci_<state>`. It lives in the **fixed determinant basis**: the
determinants over the active orbitals as they move by the convention
above. So it is the derivative of the stored CI array at fixed string
order. It is

    dc_I/dt = −Σ_{K ≠ I} c_K ⟨c_K| H^t |c_I⟩ / (E_K − E_I),

over the sector's dense eigenvectors `c_K` (`sector_matrix`, the same
`contract_2e` build as `spin_states.lowest`). `H^t` is the active
Hamiltonian's derivative along t, built from `h1eff^t` and `(pq|rs)^t`.
These are the derivatives of `mcscf.CASCI`'s `get_h1eff` and `get_h2eff`,
with the AO integral derivatives (`int1e_ipovlp`, the `hcore` generator,
`int2e_ip1`) and `C^t = C U`. `⟨c_I, dc_I/dt⟩ = 0`. At a displaced geometry
each CI vector's sign is fixed by its overlap `c_ref · c(t)` in the same
determinant basis. Some responses vanish by symmetry: `triplet1`'s
(β in n, alone in its symmetry in the (3, 1) sector) is ~1e-14 along every
direction.

**The finite-difference totals**: `<m>_d<k>_<op>_dsoc` (2,) and
`<m>_d<k>_<op>_dlevels` (8,). The whole pipeline is re-converged at
`t = ±1e-3` and `±2e-3`: RHF from PySCF's guess, the signs, the CASCI, the
states by dense diagonalization, the sublevels and the levels. The total is

    D_h = (f(h) − f(−h)) / 2h,   total = (4 D_{1e-3} − D_{2e-3}) / 3.

The run also re-converges at `±4e-3`, for the check of the total's own
error (below) only; nothing written uses it.

## The files

Under `reference/data/soc_harness/`, `<m>` = `formaldehyde` or
`thioformaldehyde`, k = 0, 1, 2. Every `.npy` is float64 in column-major
order (`common.save`): element `[i, j]` of an `(r, c)` array is
`data[i + r j]`. That is 40 files per molecule, 80 in all, 404 KB; the
largest is 14 KB (`thioformaldehyde_d*_u`).

| File | Shape | What |
|------|-------|------|
| `<m>.json` | | molecule, basis, contraction, method, `nao`, `nmo`, `nocc`, `ncore`, `ncas`, active labels, `e_rhf`, `e_core`, `states` (label, S, nelec, energy, CI shape), `sublevels` (matrix order), `pairs`, `operators`, `directions` (count), `seed`, `steps`, `check_step`, `conv_tol`, `conv_tol_grad`, `cphf_tol` |
| `<m>_mo_coeff` | nao × nmo | `C`, the tree's basis, the conventions above |
| `<m>_mo_energy` | nmo | the orbital energies (hartree) |
| `<m>_ci_<state>` | (3, 3) singlets, (1, 3) triplets | `c[ia, ib]`, PySCF string order, = `spin_states`' |
| `<m>_energies` | 4 | the state energies, total (hartree), in state order `singlet0, singlet1, triplet0, triplet1` |
| `<m>_directions` | 12 × 3 | the unit directions, row `3 A + x` |
| `<m>_<op>_soc` | 2 | `s_IJ` at the point, `pairs` order (hartree) |
| `<m>_<op>_levels` | 8 | the levels at the point, ascending (hartree) |
| `<m>_d<k>_u` | nmo × nmo | `U` along direction k, `dC/dt = C U` |
| `<m>_d<k>_dci_<state>` | as `ci_<state>` | `dc_I/dt` along direction k |
| `<m>_d<k>_<op>_dsoc` | 2 | `d s_IJ/dt`, the Richardson total (hartree/bohr) |
| `<m>_d<k>_<op>_dlevels` | 8 | `dE/dt` of each level, ascending order at the point (hartree/bohr) |

`<op>` is `pnucxp` or `amfi`. No AO-basis derivative is written: `S`, `T`,
`V` and `pV×p` and their derivatives are the crate's own.

## The checks and the run (2 threads, the cloud container)

| Check | Bar | Largest |
|-------|-----|---------|
| differenced `C(t)` (Richardson, same steps) vs `C U`, of its largest element | 1e-6 | 3.7e-9 |
| differenced `c_I(t)` vs `dc_I/dt`, of its largest element (a vanishing array, largest < 1e-8: absolute 1e-8) | 1e-6 | 6.3e-8 |
| `U + Uᵀ + Cᵀ S^t C` | 1e-9 | 1.3e-13 |
| `⟨c_I, dc_I/dt⟩` | 1e-12 | 3.6e-17 |
| the Richardson total's error, `\|R(4h,2h) − R(2h,h)\| / 15`, of the array's largest: `dsoc`; `dlevels` | 1e-8 | 6.5e-10; 1.4e-9 |
| vo block: the canonical formula vs the refined CPHF, of its largest | 1e-9 | 1.8e-12 |
| fixed-density Fock derivative vs PySCF's `hessian.rhf.make_h1`, of its largest | 1e-10 | 6.7e-14 |
| the point vs `spin_states`' committed files, of each array's largest | 1e-9 | 2.2e-11 |
| AMFI O and S blocks vs `data/amfi/`, relative | 1e-12 | 0.0 |
| committed files vs recomputation (`--check`) | 1e-9 | 0.0 |
| **measured, bar missed, not gated**: Richardson total vs its unextrapolated `D_{1e-3}`, relative: `dsoc`; `dlevels` | 1e-6 | 5.4e-6; 2.8e-4 |
| (the same, absolute: `dsoc`; `dlevels`) | | 4.6e-10; 4.3e-7 |

The response bar is the issue's. Its analysis: the O(h⁴) truncation
of the difference, plus the SCF's 1e-11 gradient tolerance over the step,
is about 1e-8, so 1e-6 leaves the CPHF's tolerance two digits. Two
measures were needed to meet it, and both are in the generator:

- **The CPHF is refined.** PySCF's `lib.krylov` stops when a new
  direction's squared norm falls under its absolute linear-dependence
  floor of 1e-12, whatever `tol`. That left a residual of 1e-6 of the vo
  block, and with it 1.1e-7 in `U + Uᵀ + Cᵀ S^t C` and 6e-5 in the
  differenced `C`. So up to 5 rounds (`CPHF_REFINE`) solve the same
  equations for the residual, scaled to unit norm, until the formula and
  the solution agree to `CPHF_TOL` = 1e-11.
- **The invariant blocks follow by maximum overlap** (above). A canonical
  pair 2e-4 hartree apart cannot be differenced at 1e-3 bohr.

**The Richardson bar was missed, and it is measured rather than gated.**
The issue's bar asks the Richardson total to agree with its unextrapolated
1e-3 value to 1e-6 relative. The difference of the two is
`(D_h − D_2h)/3 = −h² f‴/6 + O(h⁴)`, which is `D_h`'s own truncation and
says nothing about the total. It is set by the anharmonicity of the
quantity along the direction. For formaldehyde's ground level along d0,
`dE/dt` = 2.7e-3 hartree/bohr and the measured relative 1.2e-4 gives
`f‴ ≈ 6 × 3.3e-7 / 1e-6 ≈ 2` hartree/bohr³, a C=O stretch's size. So no
step of 1e-3 bohr can meet 1e-6 for a level whose slope is small. The
largest relative values are on the ground level, the smallest slope
(|dE/dt| down to 3.9e-4). The gate is what the bar's parenthesis claims,
"the totals are then good to about 1e-8". A third step pair at ±4e-3
gives `R(4h, 2h)`, and `|R(4h, 2h) − R(2h, h)| / 15` estimates the
total's O(h⁴) error. It is held to 1e-8 of each array's largest element.
The noise floor is the SCF's 1e-11 over the step: about 5e-9 hartree/bohr
on a level (CASCI is not stationary in the orbitals), and far less on
`s_IJ`.

`--check` fails a planted change: one committed total
(`formaldehyde_d1_pnucxp_dsoc`, element 0) scaled by 1 + 1e-6 gave
"committed files vs recomputation, of the largest: 7.154e-07 > 1e-09",
exit 1.

Times (2 threads, the cloud container shared with three sibling runs on
4 cores). The final run, at load average 4.8 to 7.5: one full write took
73.4 s (formaldehyde 24.7 s, thioformaldehyde 48.6 s) and one `--check`
86.3 s. An earlier pair at load average 9 to 10 took 95 s and 160 s. The
bar is 15 minutes. One geometry (RHF + CASCI + the states, the sublevels
and both operators' `s_IJ` and levels) takes 0.8–2.8 s for formaldehyde
and 1.2–3.5 s for thioformaldehyde, depending on the load. Each molecule
needs 1 + 3 × 6 such points, plus the responses (1–5 s per direction,
mostly the `int2e_ip1` contraction and `make_h1`) and the AO derivative
integrals (3–15 s). Three writes in a row changed no byte (`sha256sum` of
all 80 files: identical), and `--check` wrote nothing.
