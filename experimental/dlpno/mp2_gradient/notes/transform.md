# transform — the sparse transformation's adjoint (#5758)

`src/transform.rs`, checked by `tests/transform.rs`. It reverses
`../mp2/src/transform.rs` (`../../mp2/notes/transform.md`, whose maps and
cuts these are).

With `C_K` and `P̃_K` the forward's coefficient superblocks of aux shell K
(zero where a map cuts), `I_K` its integrals and `w_K` the slabs' adjoints
of its columns, zero in the PAO rows an LMO does not keep:

    (iμ̃|K) = C_Kᵀ I_K P̃_K
    h̄ = P̃_K w_K             (ν, i, K), the half-transformed integrals' adjoint
    C̄   += I_K h̄ᵀ           where μ ∈ L(i→μ) ∩ L(K→μ)
    P̃̄   += (I_Kᵀ C_K) w_Kᵀ  where ν ∈ L(K→ν)
    Γ_K  = C_K h̄            (μ, ν, K), zero outside the cuts by itself

## The surface

- `TransformInputs { eri, basis, aux, c, paos, maps }`: the forward's six
  arguments; `eri` is any `eri3::BlockSource`, `Eri3` or a stored
  `PackedTensor` (#6092).
- `TransformAdjoint { c, paos, gamma }`: three caller's buffers, added to.
  `paos` is `PaosAdjoint::coefficients`; `gamma` is one zeroed
  `pair_count(nao) × naux` buffer, `contract_gamma`'s argument.
- `transform_adjoint(at, slabs_bar, out)`: `slabs_bar` is
  `FitAdjoint::slabs` as it stands, one buffer per LMO in its slab's
  layout.

## Decided

- **Γ is packed and holds the sum of both orders**: `Γ_{μν,K} + Γ_{νμ,K}`
  off the diagonal, `Γ_{μμ,K}` on it. `C_K h̄` is not symmetric, since μ is
  the LMO's side and ν the PAO's; the integral is, so only the sum matters
  and no symmetrization is owed.
- **One Γ, no copy per thread.** The aux shells go in batches of 16: each
  shell of a batch is one task that returns its own `Γ_K`, then the batch
  is added to Γ with one task per packed AO row. `C̄` and `P̃̄` are summed
  in shell order, so no bit depends on the thread count.
- **The integrals are computed a second time**, one block per aux shell,
  as the forward did; nothing three-index but Γ outlives a batch.
- `fb_dlpno_mp2::transform::function_shells` and `shells_covering` are
  public for this: the adjoint asks `eri.block` for the block the
  forward asked for.

## The memory

Γ is dense over all pairs whatever the maps keep, the prototype's price
(its zeros are exact, so a sparse layout would lose nothing). Beside it a
batch holds at most 16 blocks of `nao² (2l + 1)`, and each running shell
its `I_K` and products of that size or smaller. At cc-pVDZ-JKFIT's
highest shell on C, l = 3:

| Molecule | AOs | aux | Γ | a batch, at most |
|---|---|---|---|---|
| butane | 106 | 510 | 23 MB | 10 MB |
| octane | 202 | 974 | 160 MB | 37 MB |

A copy of Γ per thread would cost octane 160 MB for each.

## Checked by

H2O and butane with seeded random coefficients, slab adjoints and
directions, at full maps and at seeded truncated ones that cut inside
shells (8 draws and 2; 63% to 76% of the integrals computed). The forward
is linear in each argument, so the stencils are exact, step 1. Relative to
the inner product, bar 1e-10:

| Check | Worst seen |
|---|---|
| `⟨C̄, v⟩` against `⟨w, J v⟩` | 2.0e-14 |
| `⟨P̃̄, v⟩` against `⟨w, J v⟩` | 1.9e-14 |
| `Σ Γ (μν\|K)`, `host_scf`'s tensor, against `⟨w, slabs⟩` | 7.2e-14 |

Over a stored `PackedTensor`, h2o_dimer and butane at the default maps
(which cut nothing there), bar 1e-12 (#6092):

| Check | Worst seen |
|---|---|
| the slabs and the adjoints at `host_scf`'s tensor, against `Eri3`'s | 1.6e-15 |
| `⟨Γ(w), I⟩` against `⟨w, transform(I)⟩`, a seeded random I | 3.2e-14 |

Beside them: every element the maps leave out is exactly zero, a second
target start is added to, and one and three threads agree to the bit.

**Timing**, host only, full maps, 2 threads of a 4-core cloud box that
other work shared (`full_maps_timing`, ignored): butane 2.2 s against the
forward's 1.9 s, octane 14.3 s against 13.3 s.
