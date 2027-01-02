# `directions_qd`: the PC-QD product a batch of directions at a time, and L-RSB's time

Issue #7908. This is [`directions.md`](directions.md)'s lever at a state
average: PC-QD-NEVPT2's product along a batch of coordinates, down to one,
with no stored derivative of B for every coordinate
(`src/bin/directions_qd/`).

- **It works.** On one B, skew H₂CO's Hessian at three roots equals today's
  to 6.0e-11 of its largest element or better at every width. One direction
  a batch holds 62 MiB in cc-pVTZ against today's 346.
- **Across plans today's own Hessian is not reproducible to 1e-10.** Today's
  code run again with B refitted moves by up to 6.7e-9 ("The bar").
- **L-RSB's product is predicted at about 40 hours** with today's ket
  product, at one direction a batch or three, and at 4.7 to 6.8 hours (one)
  or 3.8 to 5.1 (three) with [`pc_walk.md`](pc_walk.md)'s two sizes fixed.
  Three directions do not fit 80 GB as the scratch stands.

## Measured

CUDA, the RTX 3080, one run of each case, the binary built at 884f4c117. PC
at the default `pc_floor` 1e-10, CAS(4,3), QD state 1 of three at equal
weights, 12 Cartesians. `today` is the crates' own functions in this
binary's plan. The other rows take that plan's B, ḣ, κ and ċ, and their
error is the whole Hessian's against `today`'s over its largest element; the
bar is 1e-10. `today`'s error is against the converged run's Hessian, which
had its own B, and has no bar. Bytes exclude the ERI manager's own.

| Case | Variant | Device held, MiB | Device scratch, MiB | Host, MiB | Counts | Seconds | Error |
|---|---|---|---|---|---|---|---|
| cc-pVDZ | today | 56.6 | 24.5 | 8.3 | directions 12, walks 1, base adjoints 1 | 28.494 | 6.5e-9 |
| cc-pVDZ | 1 a batch | 11.4 | 18.9 | 8.2 | directions 12, walks 13, base adjoints 12 | 35.659 | 6.0e-11 |
| cc-pVDZ | 3 a batch | 19.7 | 18.9 | 8.2 | directions 12, walks 5, base adjoints 4 | 32.604 | 6.0e-11 |
| cc-pVDZ | 12 a batch | 56.8 | 24.5 | 8.3 | directions 12, walks 2, base adjoints 1 | 28.416 | 1.2e-11 |
| cc-pVDZ | a partnered rerun | 15.5 | 18.9 | 8.2 | directions 1, walks 2, base adjoints 1 | 3.287 | 1.6e-13 |
| cc-pVTZ | today | 345.9 | 110.1 | 51.4 | directions 12, walks 1, base adjoints 1 | 139.922 | 1.3e-8 |
| cc-pVTZ | 1 a batch | 62.0 | 110.1 | 51.0 | directions 12, walks 13, base adjoints 12 | 180.869 | 3.8e-11 |
| cc-pVTZ | 3 a batch | 113.9 | 110.1 | 51.0 | directions 12, walks 5, base adjoints 4 | 163.608 | 3.5e-11 |

The partnered row is one column, held against the 12-a-batch run's.

Seconds by stage, cc-pVTZ, synced:

| Variant | First walk | Ḃ_J, X(t_J) | Product | of it ket product | of it base walk backwards | Pairing | Pairing walks | Rotation |
|---|---|---|---|---|---|---|---|---|
| today | 1.979 | — | 137.893 | 136.732 | 0.191 | 0.004 | — | 0.047 |
| 1 a batch | 1.989 | 0.036 | 156.644 | 150.790 | 4.774 | 0.104 | 22.067 | 0.028 |
| 3 a batch | 1.996 | 0.036 | 154.088 | 151.489 | 1.597 | 0.104 | 7.356 | 0.028 |

- A batch costs one derivative walk (1.84 s) and one base adjoint (about
  0.4 s), as at one root.
- The ket product waits 630,144 times a direction today, 18 µs a wait. The
  narrower batches wait 0.6 % more and take 10 % longer; why was not traced.
- The run's log says `884f4c117-dirty` for cc-pVTZ: `--host` was being
  written in the tree while the built binary waited for the card.

## The bar

The first run at 97b28f8ea let every width fit its own B, and missed: 6.8e-9
at one direction a batch, 1.7e-10 at three, 7.0e-9 at twelve, and 2.5e-10
for `today` itself against the run. The batching is not the cause:

| Today's code again, cc-pVDZ, four plans each | The Hessian moves by |
|---|---|
| Each with its own B | 6.5e-9, 9.0e-11, 6.7e-9, 3.9e-10 |
| Each over the first plan's B, its tangents its own | 9.4e-12, 6.2e-12, 1.4e-11, 8.9e-12 |

- Within a plan the product repeated over the same inputs gives the same
  ḣ̄, ẏ, Ẋ and Ȧ bit for bit, and Λ̇ to 2e-15 (seven plans, by a dump that is
  not in the source).
- The product's part has elements of 367 where the Hessian's largest is
  0.93, so its relative 1.7e-11 is 7e-9 of the Hessian.
- #7909 traced the same effect to one kept Sijr mode of 1.9e-7 at the
  default floor. This page did not trace the mode; the run's `hessian.json`
  reports a kept 1.9e-7 too.

So a port's test must compare widths in one plan, on one B. Against another
plan's Hessian 1e-10 is not a bar today's code meets at this floor.

## The algorithm, where it differs from one root

- **First-order vectors.** ċ holds every root's column, `n_det · n_roots` a
  direction. At equal weights no pair of roots rotates in the CP solve, and
  there is no weight slot.
- **Least directions.** Today's step plans four for PC-QD
  (`least_directions`). The product itself takes one, with no partners.
- **Refusals.** A batch refused for its blocks ("Eq. qd-pcfail") is taken
  again a direction at a time over the Ḃ_J already in the slab, so with no
  walk, and the refused directions are named together after the last batch.
  No direction was refused here, so that path compiled but did not run.
- **The partner.** Today a refused direction is rerun beside another, which
  needs two Ḃ and two sets. The prototype makes that call (the partnered
  row), but a port can avoid it. `PcQdLifts::refused(&partner)` is a host
  function of two directions' lifts: if the product returned the lifts
  instead of swallowing them in its error, every refused pair could be named
  at the end with no second Ḃ, rerun or walk. The least is then one
  direction and one set.

## How the two other callers are fed

k coordinates, b a batch, n roots, one slab `n_aux n_mo²` (5.40 GiB at
L-RSB). By reading, not prototyped.

**`qd_pairs.rs`, the couplings.** The pairs are an inner loop of the batch.
One Ḃ_J serves W^P and every W^PQ.

| For the n(n−1)/2 pairs | Adds |
|---|---|
| Derivative walks | none: each pair's Λ̇_J joins the same pairing walk |
| Products and base adjoints | one of each a pair and batch |
| Λ̇_J on the card | b slabs a pair, or none if each pair's product is paired by a walk of its own |
| The pair's Λ | one slab a pair, or uploaded in turn |
| X(t) | its own stack, k n_mo², since X reads the pair's h̄ and Λ |

At L-RSB's two roots that is one pair: 5.4 GiB a direction of the batch, and
5.4 more if its Λ stays. With dynamic weights the state's own product runs
once more as well.

**`pc_uniform.rs`, the uniform product.** It already takes stacks of ḣ, Ḃ
and ċ, no partners, no rerun and a least of one. The same Ḃ_J, pairing and
walks feed it: 1 + (batches) walks, 2 b slabs, and nothing more.

## L-RSB

C₂₄H₃₆N⁺: 183 coordinates, n_core 87, n_act 12, n_virt 431, n_aux 2578, two
roots of 924² determinants. The card is a GH200. **No part of this was run at
L-RSB.** It covers the product, its walks and its pairing, and not the CP
solve, the z terms or the rest of the Hessian.

### The time of a direction

| Part | Seconds a direction | Kind |
|---|---|---|
| Round trips of the multipliers' tangent, today | 698 | derived count × measured wait |
| Host loops of the multipliers and rows | 35 | rate measured here, scaled by rows |
| Seven fixed walks over both kets | 14.7 to 22.1 | extrapolated |
| Seven walks of Sijrs | 9.1 to 13.6 | extrapolated |
| Builders, RDMs, Φ, sources: their tangents | 6.6 to 13.1 | assumed |
| **With today's ket product** | **763 to 781** | |
| **With the two sizes fixed** | **65 to 83** | |

- **Round trips.** Tiles of d² give 20,515,802 a ket and direction, Srsi's
  17.5 million and Sijr's 3.0 million, so 41.0 million over two kets. The
  same count gives 627,093 for cc-pVTZ where 630,144 waits were measured.
  Each is taken at `pc_walk.md`'s 17 µs, measured on this x86 host and
  *assumed* for a GH200. Fixed, they are taken as free.
- **Host loops.** 2.7e8 row elements a ket, 70 ns each on one thread of a
  Ryzen 9 5900X (`--host`, Srsi's loops copied), *assumed* the same on a
  Grace core. Classes with one share are scaled by their passes. **Fixing
  the two sizes does not remove this**: it is then the largest part.
- **Fixed walks.** Six rungs and the tangent's. The seven classes' walks
  backwards took 6.31 s for three seeds in two calls on a GH200 at full
  L-RSB (`../step_redundancy/redundancy.md`, measured), so one seed is a
  third to a half of it. Sijrs is 3.88 s the same way. That a rung costs a
  first-order walk is *assumed*. A class that drops a mode takes four more
  walks; none is counted.
- **Tangents.** The first-order builders, RDMs, their adjoints and the
  right-hand sides take 3.28 s a seed there (measured). Two to four times
  that is a guess at their second order.

### The time of a batch

| Part | Seconds | Kind |
|---|---|---|
| A derivative walk over 61 atoms | 18 to 37 | derived flops at a measured rate |
| A base adjoint | 10.3 to 12.0 | extrapolated from the same GH200 stages |

The walk's transform is 4 n_aux n_mo³ a coordinate and its fit 2 to 4
n_aux² n_mo², at the 47 to 62 TFLOP/s of `Dgemm` measured on a GH200
(`../ozaki2_int8/`), with 2.1 s of derivative kernels measured there.

### The totals

| | b = 1 | b = 3 |
|---|---|---|
| Batches; walks; base adjoints | 183; 184; 183 | 61; 62; 61 |
| Today's ket product, h | 40.2 to 42.2 | 39.2 to 40.5 |
| The two sizes fixed, h | 4.7 to 6.8 | 3.8 to 5.1 |
| The same without the host loops, h | 3.0 to 5.0 | 2.0 to 3.3 |

**Against finite differences.** Central differences take 366 analytic
gradients. The GH200's carried step, two gradients and their coupling, is
51.0 s (measured), so 5.2 h; one gradient alone is computed at 65 to 67 % of
it (`../step_modes/`), so 3.3 to 3.4 h. Those hours are the whole Hessian, and
this page's are its product alone. So:

- with today's ket product the analytic product loses by about eight times
  or more;
- with the two sizes fixed it is no clear win: at best near one gradient's
  finite differences, before the CP solve is added;
- the host loops have to move to the card, or to more threads, before it is.

The ranges cover the assumptions named, not every error in them. The two
most worth measuring are a rung's time at L-RSB and the wait on a GH200.

### The bytes

| GiB, by the crates' sizing functions | b = 1 | b = 2 | b = 3 | today |
|---|---|---|---|---|
| B and Λ | 10.8 | 10.8 | 10.8 | 10.8 |
| Ḃ_J and the products | 10.8 | 21.6 | 32.4 | 1977 |
| The `n_mo²` stacks, ċ and the CP columns at two roots | 6.6 | 6.6 | 6.6 | not summed |
| The product's scratch | 37.1 | 39.0 | 41.0 | 43.0 at four |
| **Total** | **65.3** | **78.0** | **90.8** | |

An 80 GB card is 74.5 GiB, so **only one direction a batch fits it** as the
scratch stands, and the ERI manager's buffer is on top.
[`phi_batched.md`](phi_batched.md) takes 12 GiB off the SC-QD product's
scratch; PC-QD's was not evaluated. At that saving two would fit, and three
would not.

## What carries to a card with fp64 at 1/2

- **Flops, all fp64.** A direction's transforms are `directions.md`'s:
  10 n_aux n_mo³, 3.8e12 at L-RSB, about 0.1 s on a GH200.
- **The bytes saved** do not depend on the card.
- **Waits and host loops** do not shrink with the fp64 rate. They are most
  of today's time here, and more so there.
- **Bytes moved.** The multipliers' tangent sends about 66 GB a direction
  through the host at L-RSB, derived from its puts and reads. No stack of
  Ḃ or Λ̇ crosses the bus.

## What is copied, and what is not covered

Nothing from the product is copied. `directions/`'s `transform.rs`,
`walk.rs` and `rotation.rs` are included by path, with the private functions
`directions.md` names. `lrsb.rs` copies the host loops of `Mults`,
`solve_tangent`, `moments` and `r_tangent` (`pc_hvp/multipliers.rs`), and
`Scaled` and `Tangent` (`pc_hvp/rows.rs`), in `mrpt/gpu/src/nevpt2/` at
bae0b1421.

Degenerate inactive pairs are #7909's, and the binary refuses them. Unequal
and dynamic weights, the coupling pairs and the uniform product were not run.
HIP was not run.

```bash
(cd experimental/hessian_levers && cargo build --locked --release --bin directions_qd)
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/hessian_levers/target/release/directions_qd'         # cc-pVDZ
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/hessian_levers/target/release/directions_qd --size'  # cc-pVTZ
experimental/hessian_levers/target/release/directions_qd --host     # no card
```
