# `phi_batched`: Φ's tangent in batches of aux rows

Issue #7854. NEVPT2's Hessian-vector product differentiates Φ = ⟨z^c, f⟩ by
`fb_mrpt`'s `qd_phi_tangent`, a five-point stencil over `zc::adjoint` that
holds four `n_aux n_mo²` arrays. This prototype (`src/bin/phi_batched/`)
takes the same tangent by its closed form, a batch of aux rows at a time.

**At L-RSB the tangent's scratch falls from 21.61 to 0.58 GiB and its flops
over B by 72 times.** The SC-QD product's scratch falls by 12.2 GiB, if the
base point's `zc::adjoint` becomes `zc::adjoint_batched` too.

## The closed form

Along (Ḃ, {u_r}, ẇ), z fixed, with S_L(B, D) = D B_L z + its transpose:

```text
Λ̇ = (Ḃ·D + B·Ḋ) z + (Ḃ·z) D + (B·z) Ḋ − ½ [S(Ḃ, D) + S(B, Ḋ)]
𝒲̇ = Σ_L (Ḃ·z)_L B_L,aa + (B·z)_L Ḃ_L,aa − ½ (X + Xᵀ),  X = Σ_L Ḃ_L,aᵀ (z B_L),a
ẏ_r = w_r σ(𝒲̇ + 𝒲̇ᵀ) c_r + w_r σ(𝒲 + 𝒲ᵀ) u_r + ẇ_r σ(𝒲 + 𝒲ᵀ) c_r
```

Ḋ is γ̇ on the active block: `trans_rdm1` of u_r and c_r at w_r, and γ_r at
ẇ_r. Three things make it cheap. D has no virtual rows, so D B_L has
n_occ = n_core + n_act. 𝒲 reads only z B_L's active columns. And f, which the
stencil's adjoints form for Φ's value, is not needed.

## The two candidates on paper

m = n_mo, o = n_occ, a = n_act, q = n_aux, b the rows of a batch.

| | Flops over B a direction, leading | At L-RSB | Scratch over B |
|---|---|---|---|
| Today | 32 q m³ | 1.23e13 | 4 q m² |
| 1. The stencil over a batched adjoint | 32 q m³ | 1.23e13 | 3 b m² |
| 2. The closed form | 2 q m² (o + a) | 1.71e11 | 2 b m o |

Either scratch is then under the sigma's. The closed form does far less
work, so it was built; it met the bar, so candidate 1 was not.

## The scratch

In doubles, for n roots of N determinants, W the sigma's scratch and R
`fb_ci::rdm::scratch_len`'s:

```text
3 m² + 3 q + a² + max(2 b m o,  n N + W,  a² + max(W, R))
```

b is the widest batch whose 2 b m o doubles are under `tile_bytes` (256 MiB
by default), at least one row. B, Ḃ and Λ̇ stay whole on the card, as today.

At L-RSB (m = 530, o = 99, a = 12, q = 2578, two roots of 924²
determinants, 9 batches), by the crates' own scratch formulas:

| Device scratch | GiB |
|---|---|
| Φ's tangent today | 21.613 |
| Φ's tangent, closed form | 0.584 |
| of which the sigma's | 0.565 |
| Φ's adjoint at the point, `zc::adjoint` today | 10.795 |
| The same by `zc::adjoint_batched` | 0.582 |
| The body's tangent: the builders' and the walks' | 9.458 |
| The SC-QD product, two sets, today | 38.765 |
| with this tangent alone | 27.946 |
| and with `adjoint_batched` at the point | 26.610 |

So the issue's estimate of about 12 GiB holds (12.15), in two parts. This
tangent alone gives 10.82: the product also calls `zc::adjoint` once at the
point, in the same scratch, and its two whole products would set the peak
next. A port has to change both. After that the body's tangent sets it.
The PC-QD product was not evaluated.

## Measured

One run on the RTX 3080 at 208900b8, CUDA. Seconds are a direction's. Error is the
largest of Λ̇'s, ẏ's and 𝒲̇'s against `qd_phi_tangent`'s, each
relative to its largest element; the bar is 1e-12. H₂CO is the harness's
converged PC reference, CAS(4,3), at seeded directions (Ḃ, 0), (0, u) and
(Ḃ′, u′); ẇ marks a weight slot. L-RSB itself does not fit this card, so its
orbitals and CI space are run with fewer aux rows, B and the unit roots
seeded.

| Case | Variant | Device held, MiB | Device scratch, MiB | Host, MiB | Counts | Seconds | Error |
|---|---|---|---|---|---|---|---|
| H₂CO, 1 root(s), m 38, q 186 | today | 14.4 | 8.2 | 0.0 | directions 3, flops over B 1.014e9, sigmas 12, aux batches 1 | 0.004 | — |
| H₂CO, 1 root(s), m 38, q 186 | closed form, 4 batches | 14.4 | 0.3 | 0.0 | directions 3, flops over B 3.191e7, sigmas 6, aux batches 4 | 0.001 | 3.7e-15 |
| H₂CO, 1 root(s), m 38, q 186 | closed form, 1 batch | 14.4 | 1.0 | 0.0 | directions 3, flops over B 3.191e7, sigmas 6, aux batches 1 | 0.000 | 3.6e-15 |
| H₂CO, 1 root(s), m 38, q 186, ẇ | today | 14.4 | 8.2 | 0.0 | directions 3, flops over B 1.014e9, sigmas 12, aux batches 1 | 0.003 | — |
| H₂CO, 1 root(s), m 38, q 186, ẇ | closed form, 4 batches | 14.4 | 0.3 | 0.0 | directions 3, flops over B 3.191e7, sigmas 7, aux batches 4 | 0.001 | 3.0e-15 |
| H₂CO, 1 root(s), m 38, q 186, ẇ | closed form, 1 batch | 14.4 | 1.0 | 0.0 | directions 3, flops over B 3.191e7, sigmas 7, aux batches 1 | 0.000 | 3.0e-15 |
| H₂CO, 3 root(s), m 38, q 186 | today | 14.4 | 8.2 | 0.0 | directions 3, flops over B 1.014e9, sigmas 36, aux batches 1 | 0.004 | — |
| H₂CO, 3 root(s), m 38, q 186 | closed form, 4 batches | 14.4 | 0.3 | 0.0 | directions 3, flops over B 3.191e7, sigmas 18, aux batches 4 | 0.001 | 2.8e-15 |
| H₂CO, 3 root(s), m 38, q 186 | closed form, 1 batch | 14.4 | 1.0 | 0.0 | directions 3, flops over B 3.191e7, sigmas 18, aux batches 1 | 0.001 | 2.8e-15 |
| H₂CO, 3 root(s), m 38, q 186, ẇ | today | 14.4 | 8.2 | 0.0 | directions 3, flops over B 1.014e9, sigmas 36, aux batches 1 | 0.004 | — |
| H₂CO, 3 root(s), m 38, q 186, ẇ | closed form, 4 batches | 14.4 | 0.3 | 0.0 | directions 3, flops over B 3.191e7, sigmas 21, aux batches 4 | 0.001 | 2.6e-15 |
| H₂CO, 3 root(s), m 38, q 186, ẇ | closed form, 1 batch | 14.4 | 1.0 | 0.0 | directions 3, flops over B 3.191e7, sigmas 21, aux batches 1 | 0.001 | 2.6e-15 |
| L-RSB's shape, 2 roots, m 530, q 150, ẇ | today | 1007.8 | 1318.3 | 2.3 | directions 1, flops over B 7.164e11, sigmas 8, aux batches 1 | 2.351 | — |
| L-RSB's shape, 2 roots, m 530, q 150, ẇ | closed form, 2 batches | 1007.8 | 598.1 | 2.3 | directions 1, flops over B 1.096e10, sigmas 6, aux batches 2 | 0.305 | 8.2e-15 |
| L-RSB's shape, 2 roots, m 530, q 150, ẇ | closed form, 1 batch | 1007.8 | 598.1 | 2.3 | directions 1, flops over B 1.096e10, sigmas 6, aux batches 1 | 0.314 | 8.2e-15 |
| L-RSB's shape, 2 roots, m 530, q 300, ẇ | today | 1972.2 | 2604.2 | 2.3 | directions 1, flops over B 1.433e12, sigmas 8, aux batches 1 | 3.964 | — |
| L-RSB's shape, 2 roots, m 530, q 300, ẇ | closed form, 4 batches | 1972.2 | 598.1 | 2.3 | directions 1, flops over B 2.193e10, sigmas 6, aux batches 4 | 0.340 | 3.6e-15 |
| L-RSB's shape, 2 roots, m 530, q 300, ẇ | closed form, 1 batch | 1972.2 | 598.1 | 2.3 | directions 1, flops over B 2.193e10, sigmas 6, aux batches 1 | 0.335 | 3.6e-15 |

- **Time.** At q = 300 a direction takes 0.34 s against 3.96 s. A
  straight line through the two sizes puts q = 2578 at about 28 s today and
  under 1 s here: an extrapolation from two points, not a measurement.
- **The batches cost nothing visible**: four against one is 0.340 s against
  0.335 s.
- **Sigmas.** Two a root and direction, and one a root more with a weight
  slot, against four.
- H₂CO's times are too short to compare.

## Today's stencil is the less accurate of the two

A first run drew L-RSB's u without normalizing it, 530 times the roots'
norm, and missed the bar there: Λ̇ differed by 6.8e-12 and 𝒲̇ by 3.3e-12 at
q = 215. The table's u are unit vectors.

The difference is today's round-off. The stencil takes one step a
direction, set by the larger of ‖Ḃ‖/‖B‖ and ‖u‖/‖c‖, so a long u makes it
too short for Ḃ. The tangent is linear in the direction, which tests each
method against itself: `phi_batched --round-off` takes the long u at q = 50
along (Ḃ, 0), (0, u) and (Ḃ, u), and compares Λ̇ of the third with the sum
of the first two. At 32961e8e, one run on the same card:

| Λ̇ along (Ḃ, u) against the sum | |
|---|---|
| Today's against today's | 1.5e-12 |
| The closed form's against its own | 1.2e-16 |
| The closed form's against today's sum | 5.0e-13 |
| The closed form's against today's along (Ḃ, u) | 1.5e-12 |

## What is the prototype's own

Nothing is copied from `mrpt/gpu` verbatim. The layout of D and the
strided-batched products for 𝒲 follow `mrpt/gpu/src/zc.rs` and
`zc/batched.rs` at 1bc1a84f. Λ̇'s two triangles are added in opposite
orders, so Λ̇ is symmetric in the pair to round-off, not exactly as today's.
B must be whole on gpu0; `adjoint_batched`'s host-side B was not tried. HIP
was not run.

```bash
(cd experimental/hessian_levers && cargo build --locked --release --bin phi_batched)
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/hessian_levers/target/release/phi_batched'
```
