# The verdict: which levers to port, and whether L-RSB's Hessian is worth it

Issue #7863. This page decides what milestone 139's prototypes lead to. The
numbers are theirs; each is cited as page, "section". *Derived here* marks
arithmetic done on this page. Nothing was run on a card for it. "Target"
means a card with fp64 at 1/2 of fp32: a GH200 (about 89 GiB usable) or an
80 GB card (74.5 GiB, 70.5 after the default 4 GiB margin of
`docs/memory.md`, "Caps and margins").

## Decisions

| Lever | Decision | Measured | Worth on a target card | Port |
|---|---|---|---|---|
| PC walk, two sizes ([`pc_walk`](pc_walk.md), #7856) | **Port first** | Ket product 12.98 → 1.02 s; about 143 of 183.4 s of H₂CO PC-QD ("What a port should do") | The same: it saves waits, not flops | 1 |
| Threaded host products ([`ccsd_products`](ccsd_products.md), #7860) | **Port** | 138.3 → 2.6 s of benzene's 1208.7 ("Over the whole Hessian") | The largest certain CCSD gain: these are 194.6 of 496 s on an A100 (the same) | 2 |
| The CCSD sigma's memory ([`ccsd_solves`](ccsd_solves.md), #7859) | **Port** | 1.17 → 0.77 s a sigma for 152 MiB ("The sigma's own memory") | Not measured. Port 4 needs the bytes anyway | 3 |
| CCSD sigma, m = 1 ([`ccsd_columns`](ccsd_columns.md), #7910) | **Port** | 2.8× a sigma ("What a port should take") | Most of the gain: benzene's 39 columns from at most 101 s to about 20, estimated ([`ccsd_combined`](ccsd_combined.md), "Which conclusion holds where") | 4 |
| One product a density, MP2 ([`mp2_response`](mp2_response.md), #7861) | **Port** | 10.1 → 9.0 s a batch of gly3, gfx1200 ("For the port") | 4 % of the phase's flops, a few lines | 5 |
| Each pair once, DF-RHF ([`cross_terms`](cross_terms.md), #7862) | **Port**, mostly for small cards | gly5 26.2 → 19.3 s alone ("Measured") | About 1 s of gly10 ("What carries…") | 6 |
| Last atom by translation; relative DIIS pivot (#7859) | **Port** | Together 9 % of benzene's sigma-columns (`ccsd_combined.md`, "What a port should do, in order") | 14 → 13 s, estimated; translation's share is 3 of 3N + 3 columns | 7, 8 |
| CCSD column axis, and the update's norms on the card (#7910, #7912) | **Port after 3 and 4** | 1.6× a sigma at m = 4, for 382 MiB a column; the norms up to about 2 s | 20 → 14 s, estimated; 1.4× at decapentaene's size | 9 |
| Explicit CP-CASSCF Hessian ([`casscf_response`](casscf_response.md), #7858) | **Port**, by size | 71.2 → 5.7 s and 84.4 → 11.0 s, decapentaene | About 2× there; at L-RSB K falls from about 150 s to about 4 ("Which conclusion…") | 10, 11 |
| MP2 by pairs over a held T̃ (#7861) | **Port** | 0.70 of the flops, 0.80 of the seconds | 0.70 of the flops; more where T̃ is now formed often | 12 |
| Φ in closed form ([`phi_batched`](phi_batched.md), #7854) | **Port** for memory | Scratch 21.61 → 0.58 GiB at L-RSB, 72× fewer flops | 12.2 GiB off either QD product at L-RSB | 13 |
| Directions in batches ([`directions`](directions.md), [`directions_qd`](directions_qd.md), [`directions_degenerate`](directions_degenerate.md); #7855, #7908, #7909) | **Build** #5051 to #5055 | 346 → 62 MiB held; 34.4 → 59.8 s at one direction a batch | Memory, never time | the issues |
| Stage sharing ([`stages`](stages.md), #7857) | **Only if L-RSB is wanted** | 160.9 → 68.9 GiB without the two stacks | Nothing else fits L-RSB | 14, 15 |
| The PC multipliers' host loops (found by #7908) | **Only if L-RSB is wanted** | Not prototyped: 35 s a direction, estimated | 1.8 h of L-RSB | 16 |
| CCSD in fp32, one fp64 sigma a column ([`ccsd_fp32`](ccsd_fp32.md), #7911; #7912) | **Port last**, for larger molecules | 39 columns in 14.5 s with ports 4, 7, 8 and 9; 45.0 s alone | 1.3× on benzene, about 3 s; 1.6× at decapentaene's size, two to three minutes; both estimated | 17, 18 |
| U held across walks (#7862) | **Not now** | gly5 26.2 → 12.8 s, 8.3 s with each pair once | One or two kernel passes of gly10; none at L-RSB | none |
| Srsi's closed form (#7856) | **No port** | No class leads once the sizes are fixed ("Limits") | 3.3× fewer flops of a small part | none |
| CCSD preconditioners; a DIIS history of 16 (#7859, #7912) | **No port** | The diagonal costs 0.75 sigma on benzene; 16 pairs save no time beside fp32, for 951 MiB | History: about 1 s of benzene, estimated. `[ccsd] diis_space` sets it already | none |

**For a 3080 user** the order differs in two places. CCSD's fp32 (17, 18)
goes straight after port 4. U pinned pays: gly10's cross terms go from 786 to
163 s with port 6, predicted (`cross_terms.md`, "gly10, predicted").

**The CCSD solves together** (`ccsd_combined.md`, #7912). Benzene's 39 columns
take 14.5 s on the 3080 against 797.8 in today's step, measured at four
columns a sigma with fp32. The Hessian's 1208.7 s would be about 425, derived
there, and about 290 with port 2's 136 s off too (derived here). On a target
card the two sigma ports give most of it, and fp32 waits for molecules whose
turn is mostly flops.

## L-RSB

**Do not finish it as a goal now.** C₂₄H₃₆N⁺ (183 coordinates) can be made to
fit. With port 1 alone its product then about ties with finite differences.
With the host loops gone too it could be up to 2.6 times faster, by estimates,
after about ten PRs. Two cards running finite differences take that back.

### Time

Hours on a GH200. Nothing was run at L-RSB (`directions_qd.md`, "L-RSB");
b is the directions a batch.

| | b = 1 | b = 2 | b = 3 |
|---|---|---|---|
| The analytic product, today's ket product | 40.2 to 42.2 | | 39.2 to 40.5 |
| With port 1 | 4.7 to 6.8 | 4.0 to 5.5 | 3.8 to 5.1 |
| With port 1, and the host loops free | 3.0 to 5.0 | 2.2 to 3.7 | 2.0 to 3.3 |

| Finite differences, 366 gradients | Hours |
|---|---|
| By the measured two-gradient step, 51.0 s: 366 × 51.0 / 3600 | 5.2 |
| By one gradient, computed at 65 to 67 % of it | 3.3 to 3.4 |

The b = 2 column is derived here from that page's parts: 183 directions at
65 to 83 s (30 to 48 s without the host loops) and 92 batches at 28.3 to 49 s.

- **The analytic rows are the product alone.** The CP solve, the z terms,
  `df_hessian` and the skeleton come on top. They look small beside hours:
  K in the CP solve is about 150 s today (`casscf_response.md`, "Which
  conclusion…"). The CI response over 924² determinants was never timed.
- **Finite differences split over cards** with no code. The analytic Hessian
  runs on one GPU.
- **The 5.2 hours buy more**: both states' Hessians and the coupling's
  derivative. The analytic rows are one state's Hessian.
- **The uncertain terms**, largest first: a rung's time at full size (taken
  as a first-order walk), the host loops on a Grace core, the second-order
  tangents (a guess at 2 to 4 times the first order), and the wait on a
  GH200. The single gradient's 65 to 67 % is computed too.
- **SC-QD has no estimate.** The two sizes and the host loops are PC's.

**What would reopen it.** Time one PC-QD direction at L-RSB on a GH200 after
ports 1 and 13. The stacks are not needed for that: the product's stage is
51.5 GiB. At 30 s a direction or less, b = 3 comes to about 2.0 to 2.4 h
(derived here: 183 × 30 s + 61 batches), and ports 14 to 16 are worth doing.
At 65 s or more, drop it; in between it is no clear
win, and waits. A second reason would be many Hessians at one
geometry class, or a cubic field, but the cubic keeps 1.06 TB of Ḃ on the
host (`directions.md`, "The cubic's kept tangents").

### Bytes

GiB on gpu0. The stages' bytes are `stages.md`'s
("The L-RSB NEVPT2 response, stage by stage") with both stacks, the run's own
Ḃ and the stored products taken out, and b slabs of Ḃ_J and of Λ̇_J, the T and X
stacks and the product's scratch at b put in. Derived here; the scratch is
from the crates' sizing functions, run with no card for this page.

| Product's scratch | b = 1 | b = 2 | b = 3 | b = 4 |
|---|---|---|---|---|
| PC-QD, today | 37.1 | 39.0 | 41.0 | 43.0 |
| PC-QD, Φ and its base adjoint batched | 24.9 | 26.9 | 28.9 | 30.8 |
| SC-QD, the same | 24.6 | 26.6 | 28.6 | 30.6 |

So Φ takes the same 12.2 GiB off PC-QD as off SC-QD, which
`directions_qd.md` left open.

| `nevpt2_hessian_response`, PC-QD, Φ batched, stages shared | b = 1 | b = 2 | b = 3 |
|---|---|---|---|
| `walk`, the derivative integrals | 35.7 | 41.1 | 46.5 |
| `run`, the tangents | 51.7 | 57.1 | 62.5 |
| `product` | 51.5 | 64.3 | 77.1 |
| The pairing walk | 44.2 | 55.0 | 65.8 |
| `degenerate` | 51.5 | 56.9 | 62.3 |
| `rotation` | 20.4 | 20.4 | 20.4 |
| `lxl`, the largest z term | 38.1 | 38.1 | 38.1 |
| **Peak, with 9.0 of outputs and BLAS work** | **60.7** | **73.3** | **86.1** |
| The same without the Φ lever | 72.7 | 85.4 | 98.2 |
| The same without stage sharing | 147.2 | 160.0 | 172.7 |

- **The 65 to 80 GiB estimate holds** for one or two directions: 61 and 73.
- **An 80 GB card** takes b = 1 at its default cap. b = 2 fits only with the
  margin cut. **A GH200** takes b = 3 with 3 GiB to spare, and only with Φ.
  `directions_qd.md`'s three-direction hours rest on that.
- **Stage sharing is a precondition**, not a refinement: without it no card
  here holds even one direction.
- **SC-QD** is within 0.5 GiB of these, but for its partnered pairs. Those
  take 67.6 with one direction and its partner a call, and 79.8 as today's
  call of four. The smaller call was not prototyped.

| The other steps, scratch | Today | Shared | Note |
|---|---|---|---|
| `df_hessian` | 41.5 | 32.1 | |
| `nevpt2_hessian_skeleton` | 33.8 | 28.4 | |
| `nevpt2_eigenvector_response` | 23.2 | 21.6 | |
| `casscf_hessian_response` | 42.9 | 4.3 | 4.8 once #7917 lands; port 10's build peaks at 23.2 |
| `nevpt2_response` | 8.0 | | `baseline.md`, "L-RSB, the plan alone" |

None of them sets the peak. **Host**: L-RSB's plan pins 31.8 GiB and takes 43.9 GiB of
heap. #7864 has since cut the response's pinned scratch from 31.5 to 19.1
GiB. Port 10's matrix adds 7.1 if it is held there.

**A limit on `stages.md`.** It says all of `SaSpans` is unread beside a QD
`[nevpt2]`. That holds at fixed weights. With dynamic weights the columns'
pass reads three of its spans (`v`, `y`, `h_io`), 0.68 GiB of the 38.1. #7917
is open and is to drop the rest.

## Who the batched NEVPT2 Hessian is for

Molecules between today's limit and L-RSB. Derived here, by slabs of
`n_aux n_mo²`, which grow as N³: decapentaene's (22 atoms) is 0.29 GiB and
L-RSB's is 5.40.

| | Held, in slabs | 80 GB card | 3080, cap set to 8 GiB |
|---|---|---|---|
| Today, both stacks | 6N + 31 | 24 atoms | 13 atoms |
| #5051 to #5055 alone, b = 1 | 29.5 | 44 atoms | 21 atoms |
| With Φ and stage sharing | 11.2 | 61 atoms | 29 atoms |

The atoms are estimates from two sizes of hydrocarbon in cc-pVDZ, good to a
few atoms. Time does not argue for it: each batch costs one walk and one base
adjoint more. No molecule on record has both an analytic NEVPT2 Hessian's
time and its gradient's, so **the crossover against finite differences at
20 to 40 atoms is unknown**. Port 1 comes first for that reason too.

## The six open issues

| Issue | Recommendation | What changed in it |
|---|---|---|
| #5051, O*_B | Build | Λ̇ symmetric: one gemm in place of two (`directions.md`) |
| #5052, the W pass | Build | Takes the degenerate pairs' columns in the same pass (`directions_degenerate.md`, "What a port should take") |
| #5053, rotation off Ḃ | Build, redesigned | X(t_i) from the batch's Ḃ_J, no Cartesian X in the walk (`directions.md`, same section) |
| #5054, one root in batches | Build | Widest batch that fits, least one; `degenerate_terms` split in three; compared on one B |
| #5055, QD in batches | Build | The same, with SC-QD's partner, the uniform product and the couplings fed as `directions_qd.md` says; its L-RSB plans dropped |
| #4888, L-RSB's plan | **Hold**; do not launch after #5055 | Its acceptance now names ports 1, 13, 14 and 15, which it cannot pass without |

The five to build also named files that have moved since (`fb-mrpt` by #7199,
and `hessian.rs` cut into modules). Their paths are now main's at 2fc56e420.
Whether to close #4888 is the owner's call.

**Every comparison of two batch widths must be on one B.** Two plans' B
differ by about 1.5e-13. A kept Sijr mode at 1.9e-7 of its metric turns
that into 7.5e-10 of the Hessian, and today's own code moves by up to 6.7e-9
(`directions_degenerate.md`, "The default floor…"; `directions_qd.md`, "The
bar"). That probably also explains the 3.4e-9 `pc_walk.md` left open; port 1
checks it.

## The ports, in order

One PR each. None is filed; the owner approves first. 1 to 8 are small and
certain. 14 to 16 are only for L-RSB. 17 and 18 come last on a target card.

1. fb-mrpt: PC's multipliers' tangent given the walks' scratch, the product's pinned end a useful batch
2. ccsd_hessian_amplitudes: the per-coordinate host products by threaded dgemm
3. ccsd_hessian_amplitudes: the sigma's memory before the atoms' batch
4. fb-cc: the right sigma with what t alone gives held
5. fb-mp2: the response phase's densities by one product each
6. fb-integrals: `df_hessian`'s cross terms, each coordinate pair once
7. ccsd_hessian_amplitudes: the last atom's three columns by translation
8. fb-recipes: the DIIS solve's pivot test relative to the matrix
9. fb-cc: the first-order solves over several columns a sigma, the update's norms on the card
10. fb-mcscf: the CP solve's orbital Hessian as an explicit matrix
11. casscf_hessian_response: the explicit orbital Hessian where the plan has room
12. fb-mp2: the response phase by pairs over a held T̃
13. fb-mrpt: Φ's tangent in closed form, a batch of aux rows at a time
14. fb-core-gpu: step scratch packed by stage
15. nevpt2_hessian_response: its scratch packed by stage
16. fb-mrpt: PC's multipliers' tangent off the one host thread
17. fb-recipes: `permute` in fp32
18. fb-cc: the first-order solves by fp32 sigmas, one fp64 sigma a column

#5051 to #5055 can run beside all of them but 1, 13 and 15, which share
fb-mrpt files. 1 goes before them.

## Corrections to the prototypes' pages

Their pages stay as they are.

- **`directions.md`, "At L-RSB, on paper"**: a port's first walk does need
  Ḃ along the nonredundant rotation, since `tangents` forms κ_oo from the
  Fock tangent at it (`mrpt/gpu/src/nevpt2/hessian_tangents.rs`). It can be
  formed in W^x's own slabs once W_J is accumulated. So the three slabs are
  saved, and the O(B, ·) a Cartesian is not.
- **`directions_qd.md`, "The bytes"**: its totals leave out the outputs, 8.9
  GiB. With them b = 3 misses a GH200 without the Φ lever.
- **`casscf_response.md`, "Counts"**: L-RSB's 42.9 GiB of
  `casscf_hessian_response` is not mostly the ERI buffer. 38.1 of it is the
  unread `SaSpans` (`stages.md`, "Spans no path reads").
- **`ccsd_solves.md`, "Flops, bytes and the host"**: the DIIS Gram is not
  one new column a turn. `DiisRing::extrapolate`
  (`recipes/gpu/src/diis/ring.rs`) forms all of it: 2 k² (o²v² + ov) flops at
  k pairs, 1.0e9 on benzene at 16. Small all the same.
- **`ccsd_columns.md`, "Measured: one sigma"**: it says `ccsd_solves.md` puts
  today's ladder at 1.2e11 flops. That page now has 1.84e11.
- **`pc_walk.md`**: batches of 16 losing by 4.8× is the 3080's. On the
  gfx1200 the same run gave 1.05×.
