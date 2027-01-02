# `pc_walk`: PC-NEVPT2's second-order walk over several directions

Issue #7856. On skew H₂CO in cc-pVTZ the PC-QD Hessian spends 155.7 s of its
183.4 s in `pc_effective_hamiltonian_hvp`'s ket product
([`baseline.md`](baseline.md)). The issue supposes that each direction
repeats work that no direction changes.

**That is not where the time goes.** One class, Srsi, takes 86 % of the ket
product, and it waits on host round trips of nine doubles each. Two sizes
fix most of it, with no new algorithm: the ket product falls from 12.98 to
1.02 s a direction. The prototype (`src/bin/pc_walk/`) goes further for
Srsi: one closed-form walk over b directions takes 8 to 11 ms a direction
against 3.7 s, and agrees with today's to 3.3e-13. Of that gain, sharing the
direction-independent work is under 3 ms a direction.

## Where a direction's time goes

One coordinate of the Hessian of root 1 of three, CAS(4,3), cc-pVTZ /
cc-pVTZ-JKFIT: n_core 6, n_act 3, n_virt 79, n_aux 218. Seconds are summed
over the three kets, the stream synced around each class.

| Class | Srsi | Srs | Sijr | Sir | Si | Sr | Sij |
|---|---|---|---|---|---|---|---|
| Seconds | 11.156 | 0.736 | 0.673 | 0.178 | 0.087 | 0.078 | 0.072 |

The ket product syncs the stream 633,876 times. In a CUDA trace, kernels
fill about 0.39 s of each second of Srsi's time, at some 38,000 launches
and 45,000 copies a second. So the time is neither flops nor repeated work.
It has two causes, both sizes:

1. **The multipliers' tangent's tile is d².** `tangent_walk`
   (`mrpt/gpu/src/nevpt2/pc_hvp/body/walks.rs`) gives `multipliers_tangent`
   tiles of d² doubles. Srsi's d is n_act, so a tile is 9 doubles, three of
   its 37,446 tuples. Each of the 12,482 runs makes 15 round trips.
2. **The host end is narrow.** The walks take `Batch::Budget`, whose
   scratch is sized for a batch of one. The pinned end, 37,446 doubles,
   then lets Srsi take 2 of its 79 virtuals at a time, 40 batches a walk.

Each was changed alone and together, by a temporary patch to the crates that
is not in this PR:

- *Wide tile*: the tile is a seventh of the walks' own scratch, capped at
  half the host end, and lies in that scratch. It costs no memory.
- *Wide host end*: `qd_pc_hessian_product_scratch`'s pinned count is at
  least 1,695,936 doubles (12.9 MiB).

| | Ket product, s | Syncs | Srsi, s | Srs, s | Sijr, s | `nevpt2_hessian_response`, s |
|---|---|---|---|---|---|---|
| Today | 12.98 | 633,876 | 11.156 | 0.736 | 0.673 | 17.69 |
| Wide host end | 11.23 | 628,107 | 9.655 | 0.553 | 0.645 | 15.55 |
| Wide tile | 2.48 | 8,106 | 1.661 | 0.321 | 0.102 | 7.07 |
| Both | 1.02 | 1,995 | 0.290 | 0.185 | 0.059 | 5.59 |

The Hessians differ from today's by 4.4e-10, 3.4e-9 and 5.5e-10 of its
largest element. The host end's row moves only the batches, so some of this
is the iterative solvers'. The 3.4e-9 is not the tile's: on one
B the product at both sizes is off today's by 2.9e-12 of its largest
element (`docs/measured/nevpt2_hessian.md`, "The PC walks' host end and the
multipliers' tiles").

## How much is independent of the direction

Srsi drops no mode here, so a direction is seven fixed walks: six at shifted
inputs and one at the point.

| Measure | Independent of the direction |
|---|---|
| The gemms over B | 2 of 42, 4.8 % |
| The round trips of the multipliers' tangent | 7 of 15, 47 %, which carry g, w, a and Δ a |
| The same work in the prototype, in seconds | 3.3 ms, 0.09 % of today's direction |

The round trips are the one large share. Sharing them would at most halve
the time; a wide tile removes nearly all of them, the other half too.

## The prototype

For a ket with its bras, A[ri, sa] = Σ_Q B_vc B_va is the slab and X[si, ra]
the same with r and s exchanged. T = S U, T_I = S_Iᵀ U, D = 1/(λ + Δ):

```text
the point, once a batch
  y = A T,  yˣ = X T,  y_I = A T_I,  g = y D
  w = 2g − gˣ,  a = W g + Σ W_I g_I,  ȳ = −W(4g − gˣ) − 2 Σ W_I g_I,  T_w = −Σ W_I T_I
  Ā = ȳ Tᵀ + w T_wᵀ,  X̄ = a Tᵀ
each direction
  Ȧ = Ḃ_vc B_va + B_vc Ḃ_va,  ẏ = Ȧ T + A Ṫ, and so X and each y_I
  ġ = (ẏ − K̇′ g − Ṡ′ Δ g − Δ̇ g) D;  ẇ, ȧ, ȳ̇ are ġ's in g's place
  Ṁ = ȧ wᵀ + a ẇᵀ,  Ṁ_Δ = (Δ ȧ + Δ̇ a) wᵀ + Δ a ẇᵀ
  the slabs' bars' tangents over B, and the slabs' bars over Ḃ, onto B̄'s
```

- It replaces the six shifted walks, which are exact by degree, by the
  product rule: 12 gemms over B a direction and 2 a call, against 42.
- Nothing a row long goes through the host but Δ, 1/(λ + Δ) and Δ̇. An
  elementwise product is a `dgmm` of a one-row matrix, and w, a and ȳ are
  one gemm of g's sets by a small matrix.
- S, K, and their bars are n_act-sized, and formed on the host.
- **The directions' gemms are not stacked.** Each direction runs on its own
  over the shared batch, so the large scratch does not grow with b. A
  direction is about 56 launches for 7.7 ms, and stacking would save
  launches, not flops.

## Measured

Ket 1 with its two bras at the harness's converged reference; eight seeded
directions of h, B and the CI vectors, at the norms of what they move; W a
projector u uᵀ. "Today" is b calls of `class_couplings_hvp_at` at the scratch
and host end the step gives it. Each number is one call, after one untimed
call of each. The error is the largest over Λ̇'s, h1e's, h2e's, dm1's, dm2's,
each transition dm1's and the orbital energies' bars, each of its own
largest element; the bar is 1e-12. Every other bar of today's is exactly
zero, which the run asserts.

Seconds, flops, launches and bytes are **a direction's**.

| b | Today, s | One walk, s | Flops (fp64) | Launches | Host copies, MiB | Scratch, MiB | Error |
|---|---|---|---|---|---|---|---|
| 1 | 3.716 | 0.0109 | 7.23e8 | 71 | 5.7 | 36.1 | 1.1e-13 |
| 2 | 3.697 | 0.0093 | 6.70e8 | 64 | 3.4 | 18.6 | 1.1e-13 |
| 4 | 3.701 | 0.0085 | 6.43e8 | 60 | 2.3 | 9.9 | 1.1e-13 |
| 8 | 3.703 | 0.0081 | 6.30e8 | 58 | 1.7 | 5.6 | 3.3e-13 |
| 8, batches of 16 | 3.703 | 0.0386 | 6.30e8 | 281 | 1.7 | 2.1 | 3.2e-13 |

- **Scratch** is the whole call's over b. Of it 1.2 MiB a direction grows
  with b, nearly all of it B̄_vc and B̄_va. The step hands today's walk
  75.8 MiB, which other stages size; it needs less. Both also hold
  137.4 MiB here: B, the inputs and Λ for eight directions.
- **Sharing**: a call with no direction takes 3.3 ms. So b = 8 saves 2.8 ms
  a direction over b = 1, about a quarter.
- **Host seconds** were not timed apart. All the double precision work is on
  the card; there is no fp32.
- Batches of 16 are 4.8 times slower than one of 79 at the same flops. Why
  was not looked into.
- At a 16 MiB host end alone, today takes 3.214 s.

Against today with both sizes fixed, about 0.1 s for a ket of Srsi, the walk
is still 9 to 12 times faster. But by then Srsi is 0.29 of the 1.02 s ket
product: a port of the walk would save at most about 0.27 s a direction.

## What carries to another card

- **The two sizes** save waits, about 17 µs a round trip, not flops. Today's
  42 gemms are 2.1e9 flops, a few ms on this card. So the gain does not
  depend on the card's fp64 rate, which is 1/64 of fp32 here; a card with
  fp64 at 1/2 waits as long.
- **The closed form** does 3.3 times fewer flops over B, on any card.

By arithmetic, not measured: L-RSB (n_core 87, n_act 12, n_virt 431, two
roots) has 1.35 million tiles of 144 doubles and 13 round trips each. At
17 µs that is about 300 s a ket and direction for Srsi's multipliers' tangent
alone. The prototype's scratch there is about 115 MiB a virtual in the batch,
and 0.82 GiB a direction for B̄_vc and B̄_va, which a port could add onto its
own Λ target instead.

## What a port should do

1. Give `multipliers_tangent` a tile from the walks' scratch and the host
   end, not d². On this case that is 10.5 s of a direction's 13.0 s.
2. Size the host end, and the scratch, for a useful batch. Together the two
   take the ket product from 12.98 to 1.02 s; over the baseline's 12
   directions that is about 143 of its 183.4 s, an extrapolation.
3. Only then consider the closed form.

## Limits

- Srsi alone. Classes that are not it were not prototyped: with the two
  sizes fixed, none leads.
- It refuses a cut that drops a mode, where today's walk adds the kept
  span's rotation (four more walks). Srsi keeps 3 of 3 here.
- No private function is copied verbatim. K27 and its adjoint are
  `mrpt/gpu/src/intermediates.rs`'s three rows as host loops, and the
  multipliers follow `pc_hvp/rows.rs` and `pc_hvp/multipliers.rs`, all at
  44d7be603.
- Its orbital bars are added onto Λ on the card; the n_act-sized ones come
  back on the host.

All on one RTX 3080 (CUDA), the crates at 44d7be603, one run each. HIP was
not run.

```bash
(cd experimental/hessian_levers && cargo build --locked --release --bin pc_walk)
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/hessian_levers/target/release/pc_walk'
```
