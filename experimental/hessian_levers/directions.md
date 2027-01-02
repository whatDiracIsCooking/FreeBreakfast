# `directions`: the PC-NEVPT2 product a batch of directions at a time

Issue #7855. At one root, `nevpt2_hessian_response` holds every
coordinate's Ḃ and every direction's product on the card, `k · n_aux n_mo²`
each. This prototype (`src/bin/directions/`) holds a batch's of each, down
to one direction, and no derivative of B for every coordinate. It is the
design of #5051, #5052 and #5054, for PC at one root.

**It works, and it trades time for memory.** On H₂CO in cc-pVTZ one
direction a batch holds 62 MiB against 346, with the same scratch, and takes
59.8 s against 34.4. The cost is one derivative walk a batch (1.84 s) and
one base adjoint a batch (about 0.3 s), so a port should take the widest
batch that fits. At L-RSB the two stacks of 0.96 TiB each become 10.8 GiB a
direction of the batch.

## The algorithm

With T = τ + κ and O(B, t)_Q = B_Q t + tᵀ B_Q, Ḃ_i = W_i + O(B, T_i), so

```text
⟨Ḃ_i, Λ̇_j⟩ = ⟨W_i, Λ̇_j⟩ + ⟨T_i, O*_B(Λ̇_j)⟩,  O*_B(Λ) = Σ_Q (B_Qᵀ Λ_Q + B_Q Λ_Qᵀ)
```

1. A first walk makes the small stacks, `n_mo²` a coordinate (ḣ, κ, T), and
   W_J of the first batch.
2. For each batch J:
   - Ḃ_J = W_J + O(B, T_J), in W_J's slab, and X(t_J) from it;
   - `pc_hessian_product` along J alone;
   - the columns ⟨ḣ, ḣ̄_J⟩ + ⟨ċ, ẏ_J⟩ + ⟨T, O*_B(Λ̇_J)⟩;
   - one walk of the atoms, which adds Q⟨W^x, Λ̇_J⟩ and accumulates
     W_{J+1} in the slab Ḃ_J has left.
3. The rest of the rotation terms, over `n_mo²` stacks.

That is 1 + (batches) walks and one base adjoint a batch, against one of
each today. The last walk accumulates nothing. Under a keyed Q every walk
still visits every atom; the code does so at the identity too.

| Module | What |
|---|---|
| `transform.rs` | O(B, t), O*_B and its half-cost form for a symmetric Λ |
| `walk.rs` | An atom's integrals, and the W pass: rows and the next W |
| `rotation.rs` | X(t) of one Ḃ, and the rotation terms after it |
| `state.rs` | The converged state and today's parts, from the run's files |
| `step.rs` | The layout and the stages in order, today's among them |

The first three take extents and slices, and hold no plan of their own.

## Measured

CUDA, the RTX 3080, one run of each case. cc-pVDZ ran from this source over
1bc1a84f4, before its commit; cc-pVTZ at 35b876d7b. `today` is the crates'
own functions in this binary's plan. Error is the whole Hessian's, with
these four parts (the product's, τκ, κκ and the κ_oo rows) put in place of
today's, over its largest element; the bar is 1e-10. The state is the run's
converged one. The bytes exclude the ERI manager's own.

| Case | Variant | Device held, MiB | Device scratch, MiB | Host, MiB | Counts | Seconds | Error |
|---|---|---|---|---|---|---|---|
| H₂CO cc-pVDZ | today | 56.6 | 22.9 | 3.7 | directions 12, walks 1, base adjoints 1 | 6.409 | 3.6e-12 |
| H₂CO cc-pVDZ | 1 a batch | 11.4 | 18.5 | 3.6 | directions 12, walks 13, base adjoints 12 | 10.128 | 4.9e-12 |
| H₂CO cc-pVDZ | 2 a batch | 15.5 | 18.5 | 3.6 | directions 12, walks 7, base adjoints 6 | 8.738 | 3.8e-12 |
| H₂CO cc-pVDZ | 4 a batch | 23.8 | 18.5 | 3.6 | directions 12, walks 4, base adjoints 3 | 7.606 | 2.0e-12 |
| H₂CO cc-pVDZ | 12 a batch | 56.8 | 22.9 | 3.7 | directions 12, walks 2, base adjoints 1 | 6.695 | 3.6e-12 |
| H₂CO cc-pVDZ, a turned frame | 5 a batch | 27.9 | 18.5 | 3.6 | directions 12, walks 4, base adjoints 3 | 7.598 | 1.8e-12 |
| H₂CO cc-pVTZ | today | 345.9 | 109.8 | 22.4 | directions 12, walks 1, base adjoints 1 | 34.434 | 1.9e-11 |
| H₂CO cc-pVTZ | 1 a batch | 62.0 | 109.8 | 22.0 | directions 12, walks 13, base adjoints 12 | 59.765 | 2.9e-11 |
| H₂CO cc-pVTZ | 2 a batch | 88.0 | 109.8 | 22.0 | directions 12, walks 7, base adjoints 6 | 48.288 | 2.5e-11 |
| H₂CO cc-pVTZ | 4 a batch | 139.8 | 109.8 | 22.0 | directions 12, walks 4, base adjoints 3 | 42.574 | 2.2e-11 |
| H₂CO cc-pVTZ | 12 a batch | 347.3 | 109.8 | 22.4 | directions 12, walks 2, base adjoints 1 | 36.168 | 1.6e-11 |

The turned frame is a seeded orthonormal Q over all 12 Cartesians, which
must give the same Cartesian Hessian. It tests Q's path and an uneven cut
(5, 5, 2).

Seconds by stage, cc-pVTZ, synced:

| Variant | First walk | Ḃ_J, X(t_J) | Product | Pairing | Pairing walks | Rotation |
|---|---|---|---|---|---|---|
| today | 1.996 | — | 32.387 | 0.004 | — | 0.047 |
| 1 a batch | 1.961 | 0.036 | 35.532 | 0.104 | 22.104 | 0.029 |
| 2 a batch | 1.975 | 0.036 | 35.090 | 0.104 | 11.055 | 0.029 |
| 4 a batch | 1.954 | 0.036 | 34.949 | 0.104 | 5.503 | 0.029 |
| 12 a batch | 1.971 | 0.036 | 32.225 | 0.100 | 1.809 | 0.029 |

- The baseline ([`baseline.md`](baseline.md)) has 34.69 s for the product and
  2.00 s for the tangents of this case, and 677 MiB of scratch for the whole
  step. That is not this table's `today`: here the stages share one region,
  and the step's other terms are left out.
- The product is the run's largest stage at every width. Its time a
  direction, about 2.7 s, is #7856's, not this lever's.
- O*_B by the dot-product test at seeded inputs (`n_mo` 37, `n_aux` 111,
  each B_Q symmetric, Λ not): ⟨O*_B(Λ), t⟩ and ⟨Λ, O(B, t)⟩ differ by 1.4e-18
  of |Λ||B||t|; the bar is 1e-12. They agree to 5e-14 of their own value.

**Flops, all fp64.** A direction takes 4 n_aux n_mo³ for O(B, T), as many for
O*_B and half as many for X. The rows take 2 k n_aux n_mo² a direction, as
today's pairing does. PC's Λ̇_Q is symmetric: the half-cost form of O*_B
differs from the full one by at most 1.4e-15 of its largest element, checked
on the first direction of each run, so a port can take one gemm,
2 n_aux n_mo³.

**Bytes moved and host seconds.** No stack crosses the bus; each walk sends
its atom's S^x and h^x up. Host seconds were not separated from the card's.

**A card with fp64 at 1/2 rate.** The gain is in bytes, and bytes carry
over unchanged. The added gemms are fp64 and should shrink with the rate
(this card's is 1/64). The walk's share was not measured elsewhere.

## At L-RSB, on paper

530 orbitals, 2578 aux functions, 183 coordinates and 924² determinants:
one `n_aux n_mo²` slab is 5.40 GiB.

| Held, GiB | b = 1 | 2 | 4 | 8 | today |
|---|---|---|---|---|---|
| B and Λ | 10.8 | 10.8 | 10.8 | 10.8 | 10.8 |
| Ḃ_J and the products | 10.8 | 21.6 | 43.2 | 86.4 | 1977 |
| The `n_mo²` stacks, five, and ċ with its CP columns | 4.2 | 4.2 | 4.2 | 4.2 | not summed |

Scratch comes on top, and the batch does not shrink it. An atom's W^x alone
is three slabs, 16.2 GiB, in every walk. The first walk here takes six and
the tangents' scratch, because it calls the crates' `tangents`, which forms
Ḃ^x too. A port's first walk needs only ḣ^x, κ^x and τ^x, so it should not
form Ḃ^x: that saves three slabs and O(B, ·) once a Cartesian. L-RSB's
seconds and its PC-QD step are #7908's.

## What a port should take

- **X(t_i) from the batch's Ḃ_J.** #5053 forms it from each Cartesian run's
  Ḃ^x in the walk. That needs Ḃ^x, which nothing else in the batched form
  reads. From Ḃ_J it costs one gemm a direction and no walk, and the
  whole X stack is ready when the last batch ends.
- **The widest batch that fits**, and one direction as the least. Each extra
  batch costs a walk and a base adjoint. Keeping the base adjoint across
  batches would save its 0.3 s here, and was not tried.

## The cubic's kept tangents

Under `kept_tangents` the step copies five stacks to the host for the cubic
(`steps/src/steps/nevpt2/hessian/tenants/copies.rs`, `keep`), Ḃ among them,
after the walk. With no Ḃ stack on the card, each batch's Ḃ_J goes down
through the pinned end into columns J of the same host stack, as soon as it
is formed and before the walk reuses its slab. The other four stacks are
copied as today. This is not prototyped.

- The bytes are the same: `8 n_aux n_mo²` a direction, 12.9 MiB here in
  cc-pVTZ and 155 MiB in all; 5.40 GiB and 1.06 TB at L-RSB.
- **The host copy stays whole.** This lever takes the stack off the card
  and not off the host, so at L-RSB a cubic still needs 1.06 TB of it.

## What is copied, and what is not covered

From `mrpt/gpu/src/nevpt2/` at 1bc1a84f4, each private there: the B half of
`Transform::one_index` (`hessian_tangents.rs`), and `x_of`, the Y and V
stacks and the Gram products of `rotation_terms` (`hessian/rotation.rs`).

SC, the QD states and the degenerate inactive pairs (#7909) are not here; the
binary refuses a state with such a pair. HIP was not run.

```bash
(cd experimental/hessian_levers && cargo build --locked --release --bin directions)
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/hessian_levers/target/release/directions'         # cc-pVDZ
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/hessian_levers/target/release/directions --size'  # cc-pVTZ
```
