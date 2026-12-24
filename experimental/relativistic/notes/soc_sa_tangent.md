# soc_sa_tangent — a coupling's and a level's derivative along a direction, over SA-CASSCF orbitals (#6174)

`src/soc_sa_tangent.rs` is `soc_tangent` (`notes/soc_tangent.md`) with the
orbitals and CI vectors of an SA-CASSCF over two singlets and two triplets in
place of CASCI in RHF orbitals, and for a level as well as for `s_IJ`. The
points and the differenced totals are `sa_harness`' (`notes/sa_harness.md`),
the responses `sa_response`'s (`notes/sa_response.md`), read from their files.

## What was built

- `along(scalar, point, direction, &Response { u, ci, energies }) -> Terms`,
  with `Terms { explicit, rotation, ci, energy }` and `Terms::total()`.
- The scalar is a `soc_adjoint::Adjoint` (`Adjoint::coupling` or
  `Adjoint::level`), unchanged: it holds the partials at a point, and they do
  not know how the orbitals were made or respond. `soc_sa_adjoint` (#6177)
  starts from the same object.
- `ci` and `energies` are over every state, since a level depends on all four.

The core Hamiltonian is not an argument. It acts on `dX/dt` only through the
responses, so under the DLU one the caller passes `sa_response`'s `dlu` files.

## The derivation

`X(h^k, C, c_I, E_I)` is a coupling, or the trace of a level set, which is
Hellmann–Feynman in its vectors (`notes/soc_adjoint.md`). With `dC/dt = C U`,

    dX/dt = e · d + ½ ⟨g, U⟩ + Σ_I ⟨r_I, dc_I/dt⟩ + Σ_I w_I dE_I/dt.

`e` is the operator's own derivative and the reorthonormalization, `−½ Cᵀ S^t C`
the symmetric part of `U` for any orbitals that stay orthonormal, so neither
changes. What does is in the responses.

**Which rotations.** `U = κ − ½ Cᵀ S^t C`, κ core-active, core-external and
active-external. The averaged energy fixes no other: a rotation inside the core
or the external block moves nothing, `g` being zero there, and one inside the
active block can be undone by the CI vectors.

**The active-active block of `g`** is not zero: 0.09 to 0.64 of `g`'s largest
element here. With the orbitals turned by an active `κ` and each vector by
`−Σ κ_uv E_uv c_I`, no state changes and neither does `X`, so

    g_uv = Σ_I ⟨r_I| E_uv − E_vu |c_I⟩.

`κ_uv = 0` and `dc_I/dt` in full is one choice of that gauge, `sa_response`'s;
any other pair related by such a turn gives the same total. In this one the
block meets zero, and the CI term carries its effect. Adding it again from
elsewhere, or pairing these `dc_I/dt` with canonical active orbitals' `U`,
would be wrong.

**The rotation among the states of one spin.** With equal weights the averaged
energy does not change when S₀ and S₁ mix, so it does not fix that rotation. A
coupling is of single states and does see it: it is the part of `⟨r_I, dc_I/dt⟩`
along the other vector, `⟨r_I, c_J⟩ ⟨c_J, dc_I/dt⟩`, with the first-order
amplitude at the state energies that `dc_I/dt` holds.

## The checks

`tests/soc_sa_tangent.rs`, 2 tests: formaldehyde and thioformaldehyde, the `nr`
points, `pnucxp` and `amfi`, three directions. Errors are of the largest total
over the directions, and over the six level sets for the levels.

| Check | Bar | formaldehyde | thioformaldehyde |
|-------|-----|---|---|
| (a) `dSOC/dt`, (S₀, T₁), `pnucxp`; `amfi` | 1e-6 | 1.1e-10; 1.0e-10 | 3.4e-10; 3.2e-10 |
| (a) `dSOC/dt`, (S₁, T₂), `pnucxp`; `amfi` | 1e-6 | 9.1e-11; 1.1e-10 | 2.5e-10; 2.7e-10 |
| (a) `dE/dt` of the level sets, `pnucxp`; `amfi` | 1e-6 | 4.6e-10; 4.5e-10 | 1.0e-8; 1.0e-8 |
| `dE_I/dt` alone | 1e-6 | 4.5e-10 | 1.0e-8 |
| `g`'s active-active block vs its `r_I`, of `g`'s largest | 1e-12 | 9.4e-17 | 4.6e-17 |
| `SOC_IJ` vs committed, relative | 1e-8 | 2.6e-15 | 1.5e-16 |
| the levels vs committed, hartree | 1e-9 | 1.4e-14 | 0.0 |

`SOC_IJ = √s_IJ`, so `dSOC/dt = (ds/dt) / (2 SOC)`. The levels' 1.0e-8 is the
harness's difference of a 437 hartree energy, the energy part alone's. That part
is up to 0.4 hartree/bohr where the spin-orbit terms are 1e-5 at most, so the
levels' check holds those terms to about 1e-3 of their size on
thioformaldehyde; the couplings' checks are the sharp ones.

**The rotation among the states of one spin is zero at these points**, 1e-29 at
most: S₀ and S₁, and T₁ and T₂, are of different symmetries, and no nuclear
direction of a planar four-atom molecule mixes them. So the tests above do not
exercise it. It was tried once off symmetry, not committed: formaldehyde with
every atom displaced at random (0.25 bohr per atom's r.m.s., seed 6174), reached
in eight steps from the harness's point. The generator's `s_IJ` along the
first-order path `C (1 + tU)`, `c_I + t dc_I/dt` was differenced against
re-converged points, along three directions. The largest `⟨c_J, dc_I/dt⟩` was
0.062, the errors 2.2e-10 of the largest total, and with that rotation dropped
6.5e-4 to 3.5e-3. This checks the formula and `sa_response`'s `dc_I/dt`; the
Rust CI term is the same dot product over whole vectors, `r_I` being
`soc_partials`' (checked at random vectors, with no symmetry).

Times: `cargo test --locked --test soc_sa_tangent` (debug, 2 threads, the cloud
container shared with sibling runs) 2.7 s, formaldehyde 0.9 s and
thioformaldehyde 1.9 s.
