# sa_response — the shared orbitals' response solver, forward and transposed (#6166)

`reference/sa_response.py` solves the coupled orbital-CI linear equations of
the SA-CASSCF at `sa_harness`' points (`notes/sa_harness.md`), under both
Hamiltonians. It has no Rust side. Forward, it gives the orbital and CI
responses along a direction, which `soc_sa_tangent` (#6174) reads; transposed,
the multipliers of a scalar's right-hand sides, which `soc_sa_adjoint` (#6177)
contracts, as `soc_adjoint` does `soc_harness.py --adjoint`'s.

From the worktree root, on two threads:

```bash
OMP_NUM_THREADS=2 uv run --group tools experimental/relativistic/reference/sa_response.py            # check, write the forward responses
OMP_NUM_THREADS=2 uv run --group tools experimental/relativistic/reference/sa_response.py --adjoint  # the multipliers of data/soc_sa_adjoint/<m>_<ham>_rhs.json
```

Each with `--check` writes nothing, recomputes, holds the committed files to
1e-9 and exits 1 on any failure. A write leaves a file it matches to 1e-9 as
it is.

## The equations

`M` is `Equations.matrix()`: over `(κ, dc_I …)`, symmetric at the point, κ the
core-active, core-external and active-external rotations. It is solved dense
(303 unknowns for formaldehyde, 431 for thioformaldehyde), with one step of
refinement. `F[D, Γ]` is `Equations.fock`, `A` its `fock_response`, `E[D, Γ] =
Σ h D + ½ Σ (pq|rs) Γ`, an upper `t` the derivative integrals over the fixed
orbitals, `K = −½ Cᵀ S^t C`, and an overbar the averaged densities.

**Forward**, along a direction: `U = K + κ`, and `M (κ, dc) = b` with

    b_orb = −2 (F' − F'ᵀ) over the pairs,   F' = F^t[D̄, Γ̄] + Kᵀ F̄ + A : K,
    b_I   = −2 w̄_I (1 − c_I c_Iᵀ) r_I,     r_I[x] = E^t[x, c_I] + 2 ⟨F[x, c_I], K⟩,

`[x, c_I]` the densities between a determinant and the state. Then
`dE_I/dt = E^t[I] + E_nn^t + 2 ⟨F[I], U⟩`.

**Which rotations.** An active-active rotation is redundant with the CI
vectors, so `κ_uv = 0`: the active-active block of `U` is `K`'s, and
`dc_I/dt` carries the rest. Two states of one spin are not projected out of
each other: `H − E_I` fixes the rotation between them at the state energies.

**Transposed.** A scalar `X` has `½ ⟨g, U⟩ + Σ ⟨r_I, dc_I/dt⟩ + Σ w_I dE_I/dt`.
With `[w]` the states' densities weighted by `w_I`, solve `M (λ, z) = s`,

    s_orb = g + 2 (F[w] − F[w]ᵀ) over the pairs,   s_I = (1 − c_I c_Iᵀ) r_I,

the state energies being stationary in their own CI vectors but not in the
orbitals. Then `X = ⟨(λ, z), b⟩ + E^t[w] + (Σ w_I) E_nn^t + 2 ⟨F[w], K⟩`.
Put `z_I` in the densities, `[e] = [w] + Σ_I [−2 w̄_I z_I, c_I]`, and λ in the
antisymmetric matrix `Λ`; what meets each derivative is

    Cᵀ h^t C:   D_e − 2 sym(Λ D̄)                                   density
    (pr|st)^t:  ½ Γ_e − 2 Σ_q Λ_pq Γ̄_qrst                          generator
    Cᵀ S^t C:   −½ sym(2 F[e] + 2 F̄ Λ − 2 Λ : A)                   overlap

and `generator` also has `(Σ w_I) ∂E_nn`. The two-electron derivative is
contracted for all `3 n_atom` coordinates at once.

**`g`'s active-active part** is not zero for a coupling. For a scalar that
does not change when an active rotation is carried by the orbitals and the CI
vectors together (a coupling, a level),

    g_uv = Σ_I ⟨r_I| E_uv − E_vu |c_I⟩,

so what it says is already in `r_I`, and it meets `κ_uv = 0`: it is dropped,
not added, since adding it would count the rotation twice. `redundancy` is
the identity's defect; `--adjoint` holds every target to it, 1e-10 of `g`'s
largest element, so a right-hand side whose two parts do not belong together
fails instead of losing its active-active part. The identity's sign and order
are held at the point by `⟨a|H|c_I⟩` of a random `a`.

**The core Hamiltonian** is `Equations`' matrix. `forward` takes its
derivative along the direction as a second matrix; `transposed` needs none:
`density` meets `∂T + ∂V`, or `dlu_gradient` under the DLU one.
`core_derivative` gives the matrix: analytic for `nr`, the Richardson
difference of `dlu.dlu_hcore` (the harness's steps) for `dlu`.

## The files

Under `reference/data/sa_response/`: 72 files, 412 KB on disk, the largest
14 KB. `<ham>` = `nr` or `dlu`, k = 0, 1, 2 the harness's directions. Every
`.npy` is float64, column major. Units: hartree, bohr.

| File | Shape | What |
|------|-------|------|
| `<m>_<ham>_d<k>_u` | nmo × nmo | `U`, `dC/dt = C U`, over `sa_harness`' `mo_coeff` |
| `<m>_<ham>_d<k>_dci_<state>` | as the harness's `ci_<state>` | `dc_I/dt` |
| `<m>_<ham>_d<k>_denergies` | 4 | `dE_I/dt` |

`--adjoint` reads `reference/data/soc_sa_adjoint/<m>_<ham>_rhs.json`, laid out
as `soc_adjoint`'s `<m>_rhs.json` (`notes/soc_adjoint.md`: `nmo`, `ncore`,
`ncas`, `states`, `targets` with `name`, `orbital`, `ci`, `weights`), skips a
molecule and Hamiltonian that has none, and writes beside it, per target `<t>`:

| File | Shape | What |
|------|-------|------|
| `<m>_<ham>_<t>_density` | nmo (nmo + 1) / 2 | over the MOs, packed lower (`linalg::unpack_lower`) |
| `<m>_<ham>_<t>_overlap` | nmo (nmo + 1) / 2 | over the MOs, packed lower |
| `<m>_<ham>_<t>_generator` | 3 n_atom | row `3 A + x` |

#6177 (`T + V`) and #6180 (the DLU core) committed the right-hand sides.

## The checks and the run

Both molecules, both Hamiltonians, all three directions.

| Check | Bar | Largest |
|-------|-----|---------|
| (a) `C U` vs the harness's differenced `dC/dt`, of the largest | 1e-6 | 1.1e-10 |
| (a) `dc_I/dt` vs the differenced one | 1e-6 | 4.5e-10 |
| (a) `dE_I/dt` vs the differenced one | 1e-6 | 4.5e-8 |
| (b) `⟨rhs, forward(v)⟩` vs `⟨transposed(rhs), b(v)⟩`, 3 seeded right-hand sides, relative to the largest over `v` | 1e-9 | 1.4e-11 |
| `nr`: each state's gradient, transposed vs PySCF's `state_average_mix`, of the largest | 1e-6 | 1.2e-11 |
| every solve's residual, of its right-hand side | 1e-11 | 5.2e-16 |
| the active rotation, orbitals vs CI vectors, relative | 1e-10 | 1.4e-13 |
| committed files vs recomputation (`--check`) | 1e-9 | 0.0 |

`dE_I/dt`'s 4.5e-8 is the harness's difference of a 437 hartree energy
(`notes/sa_harness.md`). `dci_triplet1` vanishes by symmetry and is held to
1e-8 absolute (`soc_harness.response_error`).

`--check` fails a planted change: `formaldehyde_nr_d1_u`'s largest element
scaled by 1 + 1e-6 gave "committed files vs recomputation: 1.000e-06 > 1e-09",
exit 1.

**`--adjoint` was tried on real right-hand sides**, uncommitted, for #6177: a
copy of `tests/soc_adjoint.rs` read the `nr` points and these responses, wrote
both pairs and every level set of `pnucxp` and `amfi` (32 targets), and read
the multipliers back. In the generator: redundancy 9.4e-17, residuals 3.0e-15,
transposed against forward 2.0e-12, 27 s for the write. In Rust: the couplings'
gradients against `soc_tangent` on these responses 2.3e-12 of the largest, the
levels' against the harness's differences 1.1e-8, the sum rules 3.1e-11.

Times (2 threads, the cloud container's 4 cores shared with sibling runs): one
write 160 s, one `--check` 154 s, of which PySCF's `state_average_mix`
gradients are most; a molecule's three forward solves with the derivative
integrals 3 to 18 s, a transposed solve under 0.1 s.
