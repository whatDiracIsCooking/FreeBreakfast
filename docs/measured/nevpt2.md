# The NEVPT2 energy: what was measured

The measurements of [`nevpt2.md`](../nevpt2.md)'s step and its 3-RDMs,
append-only and not spec ([`documentation.md`](../documentation.md),
"What a comment and a page hold"). Each entry is as the page carried it
on 2026-12-22 at 05405577c, its card, commit and its run's date named in
it where the page named them.

## Measured

The step's wall time by stage, SC and PC, state-specific and QD, on three
sizes, with the peak device memory against the declared footprint
(#3286). Each column is one run of the release binary, `sync_stages =
true`, on one RTX A6000 (card 1 of a 2× RTX A6000 VM, 48 GiB, CUDA 13.0,
driver 580.196.11), the card's lock held, nothing else on it, at
99a0b71f with #3286's share of `without_overlap`. Each stage is one of
the step's own scopes, named in the tables' first column: `integrals`
and `root` at the top, and with QD `couplings`; under a root its stages,
each a `Scope::end` over gpu0's stream, `rdms` (`rdm12`, then dm2 and
`rdm3`), `fock` (F, the canonicalization and the one-electron blocks),
`mo blocks` (the MO blocks, h2e and the `h1e_v_sr` contraction) and,
state-specific, `classes`; under `couplings` the `diagonal` and the
`pairs`, a pair's `transition rdms` and `transition walks`; and PC's
`solve` of each class under the walk that calls it
(`steps/tests/device/nevpt2_scopes_device.rs` keeps them). The configs
are `examples/nevpt2.toml`'s shape at cc-pVDZ / cc-pVDZ-JKFIT,
`[resources]` and `[eri]` the defaults, one root state-specific and two
at equal weights for QD, no frozen core:

| Case | AOs, aux | core, active, virtual | Reference |
|---|---|---|---|
| Water (`examples/water.xyz`), the goldens' | 24, 116 | 3, CAS(4,4) `[2, 3, 5, 6]`, 17 | `[casscf]`, `conv_tol_grad` 1e-8 |
| Decapentaene (`tests/data/decapentaene.xyz`), its π | 200, 976 | 31, CAS(10,10) `[31..=37, 42, 46, 47]`, 159 | `[casscf]`, `conv_tol_grad` default |
| gly5 (`tests/data/gly5.xyz`) | 379, 1861 | 77, CAS(6,6) frontier, 296 | `[casci]` over the RHF orbitals |

Each time is the stage's total over the step, in ms, its `timing.json`
row (a QD run's RDMs are its two roots'):

| Stage | Water SC | PC | Decapentaene SC | PC | gly5 SC | PC |
|---|---|---|---|---|---|---|
| `integrals`: the active-space integrals and F^I's J/K pass | 4.0 | 3.9 | 161.9 | 161.8 | 853.5 | 854.4 |
| `rdms`: `rdm12`, `rdm3` | 0.8 | 0.8 | 1390.9 | 1390.6 | 1.8 | 1.7 |
| `fock`: F and its canonicalization | 0.9 | 1.0 | 8.3 | 6.6 | 13.9 | 13.9 |
| `mo blocks`: the MO blocks and h2e | 0.4 | 0.5 | 34.1 | 33.4 | 325.4 | 324.0 |
| `classes`: the class walks | 22.2 | 27.4 | 664.3 | 906.0 | 4945.8 | 5357.8 |
| of which PC's `solve` | | 10.0 | | 434.6 | | 48.2 |
| **The step's `run`** | **30.4** | **35.2** | **2262** | **2501** | **6143** | **6553** |
| Device peak; declared | 570; 132.5 MiB | 572; 133.4 MiB | 2500; 2058 MiB | 2500; 2058 MiB | 4602; 4157 MiB | 4604; 4157 MiB |

| QD stage, two roots | Water SC | PC | Decapentaene SC | PC |
|---|---|---|---|---|
| `integrals`: the active-space integrals and F^I's J/K pass | 3.6 | 3.9 | 162.2 | 162.4 |
| `rdms`: the average's and each root's `rdm12`, each root's `rdm3` | 1.5 | 1.5 | 2851.6 | 2852.2 |
| `fock`, once | 0.9 | 1.0 | 6.6 | 6.6 |
| `mo blocks`, once | 0.5 | 0.5 | 33.8 | 33.9 |
| `diagonal`: each root's classes | 43.7 | 55.7 | 1277.5 | 1985.4 |
| of which PC's `solve` | | 18.9 | | 876.4 |
| `transition rdms`: the pair's, two `trans_rdm3` at 99a0b71f | 0.2 | 0.2 | 971.0 | 971.0 |
| `transition walks`: the pair's two | 13.8 | 11.6 | 250.0 | 390.2 |
| **The step's `run`** | **66.6** | **76.3** | **5561** | **6593** |
| Device peak; declared | 572; 133.1 MiB | 572; 134.2 MiB | 2568; 2130 MiB | 2568; 2130 MiB |

The peak is `nvidia-smi`'s used memory on the card, sampled every 100 ms
over the run; declared is the run's budget total on gpu0 (`budget.txt`:
every step's `Output`s, the packed scratch, the BLAS workspace and the
remainder). The peak is the declaration plus 438 to 445 MiB in every
run, the CUDA context and the loaded kernel modules, which nothing
budgets: nothing `[nevpt2]` allocates goes past its layout. The step's
own scratch is 1.6 to 3.6 MiB on water, 750 MiB (820 MiB with QD) on
decapentaene and 1.88 GiB on gly5, whose walk is capped at `WALK_BYTES`.

- **`rdm3` is a CAS(10,10)'s cost**: 61 % of decapentaene's SC step, and
  with QD its two roots' `rdm3` and the pair's `trans_rdm3` are 69 % of
  SC-QD's (#3698).
- **The class walks are a molecule's cost**: 80 % of gly5's SC step,
  where the RDMs are nothing. The walk's time is flat in its cap: gly5's
  SC walk is 4888 ms with `WALK_BYTES` at 4 GiB, 4946 ms at 1 GiB and
  5320 ms at 256 MiB, PC's 5313, 5358 and 5703 ms, the same energies to
  the digit, so the 1 GiB bound stands ("Where it runs and what it
  holds").
- **PC's solves** are the S and K eigensolves of Sr and Si, `d = n_act³`:
  48 % of decapentaene's PC walk (1000 × 1000), 1 % of gly5's (216).
- **The pairs' slabs are rebuilt per entry** (each transition entry walks
  its own slabs, #3281, #3282), and at two roots that costs little: the
  pair's two transition walks are 20 % of the SC diagonal's walks on
  decapentaene and 32 % on water, so sharing one slab walk per pair is
  not filed.
- **gly5's QD case was not run.** Its two-root SA-CASSCF over the frontier
  CAS(6,6) had not converged after nine macro iterations, its gradient
  rising, so the reference, not the step, would have set the run's
  length; the QD step's costs scale as the state-specific ones above
  plus a pair's `trans_rdm3` and transition walks.

**`rdm3` and `trans_rdm3` by phase** (#3698), alone, outside the step:
one call each at CAS(10,10) and CAS(12,12) with N_α = N_β, a random unit
vector (and a second for the transition's ket) and random `(tu|vw)`, at
the step's tile then (64 MiB: 822 determinants at CAS(10,10), 399 at
CAS(12,12); the 512 MiB cap since, #4237, below the tables), on the RTX 3080 (10 GiB, CUDA 13.0,
driver 580.126.20, the card's lock held, no other compute process on it;
it also drives the box's display). Each phase is its kernels' GPU time
in ms from one `nsys` run; the call is its synced host wall time, the
mean of three runs at CAS(10,10) and one at CAS(12,12). Before is
`648b3806f`, after is #3698's tree. The counts are
`fb_ci::rdm::rdm3_counts` and `trans_rdm3_counts`, which carry to
another card where the seconds do not:

| `rdm3` | Counts a call, CAS(10,10); CAS(12,12) | (10,10) before | after | (12,12) before | after |
|---|---|---|---|---|---|
| The gather of R and L2 | 63 504; 853 776 determinants walked, the tile's 5.23; 144.6 GB written | 156 | 30 | 8 628 | 796 |
| The digests, `dm3 += L2 Rᵀ` and `f3 += L2 Wᵀ` | 234; 6 420 gemms, each `n² × n⁴ × width` | 1 159 | 1 239 | 39 457 | 40 266 |
| The consume, both orders | 15 600; 616 320 gemm launches before, 8 580; 333 840 after | 186 | 134 | 11 536 | 10 932 |
| fdm2 and the wedge, once | 4 launches | 4 | 4 | 9 | 9 |
| **The call** | the tile's 25.6; 711.1 GB read back | **1 548** | **1 409** | **59 905** | **52 271** |

| `trans_rdm3` | Counts a call, CAS(10,10); CAS(12,12) | (10,10) before | after | (12,12) before | after |
|---|---|---|---|---|---|
| The gather of R and L2 | 63 504; 853 776 determinants, 5.13; 142.6 GB written | 154 | 30 | 8 544 | 788 |
| dm3's digest | 77; 2 119 gemms | 381 | 408 | 13 023 | 13 291 |
| dm1's and dm2's gemvs | 154; 4 238 | 9 | 10 | 294 | 287 |
| **The call** | the tile's 10.3; 285.2 GB read back | **534** | **426** | **22 408** | **14 685** |

- **The digests are the cost**: at CAS(10,10) 75 % of `rdm3` and 71 %
  of `trans_rdm3` before, 88 % and 96 % after (66 % and 58 % before, 77 %
  and 91 % after, at CAS(12,12)), at 305 to 390 GFLOP/s, 66 to 84 % of
  the card's 465 GFLOP/s FP64 peak, so nothing short of less work moves
  them: spin folding, the pair wedge, one fused gemm and column
  compaction are filed for a prototype (#4003). They are the same kernel
  before and after; their 2 to 7 % rise is the card's clock between
  runs, not the change.
- **The gather was latency-bound**: one thread a determinant gave a
  tile of 822 seven blocks, each thread's 3 600 dependent
  read-modify-writes of L2 in series. One thread a link of the
  determinant's own and the determinant, an alpha launch then a beta
  one after a zeroing pass, sums every element in the same order, so
  the results are bitwise the same, 5 to 11 times faster.
- **The consume is launch-bound**: a gemm of `width × n × n²` takes 12
  to 19 µs. The ca order's is one strided batch over f a contracted x
  now, `n` launches a tile for `n²`; the ac order's W blocks interleave,
  which the wrapper's batch refuses, so it stays `n²` (#4003).
- **QD's pair builds (J, I) from (I, J)**: for real vectors
  ⟨J|E_pq|I⟩ = ⟨I|E_qp|J⟩, so the (J, I) dm1, dm2 and dm3 are (I, J)'s
  indices reversed, `a³ + 2` permutes (2.9 ms at CAS(10,10)) in place of
  a second `trans_rdm3`, within 2e-17 of it on entries of 3e-2. With the
  rest, a two-root QD's `rdm3` and transition work at CAS(10,10) goes
  from 2 × 1 548 + 2 × 534 ms to 2 × 1 409 + 426 + 3 ms on this card,
  4.2 s to 3.2 s. The response's `qd_adjoint` still builds both orders
  (#4004).

**The 512 MiB tile** (#4237): the step's `rdm3` and `trans_rdm3` tile
under the gradient path's cap, in the front of the walk's scratch, in
place of a 64 MiB span of their own. On the same RTX 3080, in one
process, one call each at both tiles, the tile alone moved (synced host
wall time, uploads and read-back included; the results within 8e-15 of
the largest element of the 64 MiB build's):

| Call | CAS(10,10), decapentaene's CASSCF vector: 64 MiB | 512 MiB | CAS(12,12), random: 64 MiB | 512 MiB |
|---|---|---|---|---|
| `rdm3` | 78 tiles, 1 399 ms | 10 tiles, 1 391 ms | 2 140 tiles, 48 824 ms | 268 tiles, 42 599 ms |
| `trans_rdm3` | 77 tiles, 475 ms | 10 tiles, 461 ms | 2 119 tiles, 14 072 ms | 266 tiles, 13 618 ms |

- **This card's digests are at its FP64 peak**, so the wider tile buys
  1 % at CAS(10,10) and 13 % of `rdm3` at CAS(12,12), where the consume's
  launches it cuts are a larger share; an H100 at 64 MiB was launch-bound
  where this card is not (milestone 78's `experimental/rdm3_digests`
  measured 111.4 ms to 39.0 ms at CAS(10,10) there).
- **Decapentaene's SC step** ("Measured"'s case, from its converged
  CASSCF, `sync_stages = true`): the step's `run` 2 262 ms before,
  2 228 ms after; its scratch on gpu0 750 to 822 MiB, the walk's span now
  the tile's, the budget total 2.01 to 2.08 GiB, and the card's peak
  (`nvidia-smi`, every 100 ms) 2 962 to 3 037 MiB. The energy moved
  4e-12 hartree.
- **L-RSB's PC-QD energy plan** (CAS(12,12), the walk's span past the
  tile) declares less: 3.18 GiB of scratch where it was 3.24, a total of
  4.85 GiB at the 3080's default cap of 4.86 (433 MiB of B resident where
  it was 375) and 7.14 GiB at `device_cap_mib = 8704` where it was 7.20.
  A span of its own would have grown the scratch by the tile, 448 MiB,
  and the plan at the default cap would have been refused (4.93 GiB).

**Over the spin-swap triangle** (#4234, milestone 78's lever 1):
`rdm3` and `trans_rdm3` take each vector's swap parity as their caller
declares it (`fb_ci::rdm::Parity`) and read nothing back to check it.
Over one set for both spins, one declared parity, even or odd, walks the
triangle K_α ≥ K_β alone, each off-diagonal column of R and L2 times √2,
so every digest of two columns carries the mirror's weight; anything else
walks every determinant. A caller that declares even or odd holds that
declaration against its vectors in a test (`max |c − σ cᵀ| / max |c| ≤
1e-12`, on the host); one that cannot know declares none. The NEVPT2
energy's callers declare the solver's parity
(`fb_mrpt::nevpt2::state::Reference::parity_of`, #4402), and so do the
gradient's and the coupling's, through the builders and the Lagrangian
(#4434). The Hessian's builders still declare none, and so does
`nevpt2_response` in a Hessian's run: a PC-QD Hessian whose forward was
folded and whose builders were not missed its 1e-7 reference by 7.5×.
On the same RTX 3080 (driver 580.126.20, the card's lock held), one call
each in one process at CAS(12,12), N_α = N_β, random even unit vectors
and random `(tu|vw)`, the 512 MiB tile, synced host wall time:

| Call | Declared none, today's walk | Declared even, folded |
|---|---|---|
| `rdm3` | 268 tiles, 45 040 ms | 134 tiles, 22 835 ms |
| `trans_rdm3` | 266 tiles, 14 415 ms | 135 tiles, 7 255 ms |

The folded tensors are within 3.9e-15 of the largest element of the full
walk's; 1.97× and 1.99×, the prototype's H100 ratio.

**Through Φ** (#4235, milestone 78's lever 3): once a vector, Φ[J, pq] =
⟨c|E_pq|J⟩ by one hop over J's own links and, for `rdm3`, Φ̃ = Φ
consumeᵀ in one gemm; per tile B = [R | W_ca | W_ac] and L2 each by one
hop from c, Φ̃ and Φ, and one gemm `Out += B L2ᵀ`, `3 n² × n⁴ × width`, in
place of the three digests and the consume's `n + n²` gemm launches a
tile; `trans_rdm3`'s R and L2 the same with no W. Φ and Φ̃ hold a row of
`n²` a determinant, so the scratch's fixed part grows from `2 n⁴` to
1.90 GiB at CAS(12,12) (`trans_rdm3`'s, Φ alone, 0.94 GiB). On the same
RTX 3080 (driver 580.126.20, the card's lock held), one call of each
build in one process, today's two-hop build (`f56c23685`) then this one,
N_α = N_β, a random even unit vector (and a second for the transition's
ket) and random symmetric `(tu|vw)`, each at the 512 MiB tile, synced
host wall time:

| Call | CAS(10,10), declared none: today | through Φ | declared even: today | through Φ | CAS(12,12), declared none: today | through Φ | declared even: today | through Φ |
|---|---|---|---|---|---|---|---|---|
| `rdm3` | 10 tiles, 1 347 ms | 10 tiles, 940 ms | 5 tiles, 666 ms | 5 tiles, 497 ms | 268 tiles, 42 277 ms | 270 tiles, 35 946 ms | 134 tiles, 21 256 ms | 135 tiles, 18 450 ms |
| `trans_rdm3` | 10 tiles, 435 ms | 9 tiles, 419 ms | 5 tiles, 224 ms | 5 tiles, 243 ms | 266 tiles, 13 548 ms | 91 tiles, 13 563 ms | 135 tiles, 6 765 ms | 46 tiles, 7 258 ms |

Every tensor is within 3.2e-15 of the largest element of today's. On
this card the fused gemm does the three digests' FP64 work, at its
peak, so `rdm3` gains 1.15× to 1.43×, the consume's launches and L2's
re-reads, and `trans_rdm3`, whose digest was one gemm already, none: its
folded call is 7 % slower, Φ's rows read from memory where the two-hop
gather read the vector from cache. The prototype's H100, launch- and
bandwidth-bound, measured 3 156.5 ms to 742.2 ms for `rdm3` at
CAS(12,12) (`fused.md`). The declarations at L-RSB's CAS(12,12)
(`fb_mrpt::nevpt2::adjoint::Functional`, every electron correlated):
the builders' and the adjoint's device scratch 1.44 to 2.40 GiB, the QD
adjoint's 1.98 to 2.94, the builders' tangent's 8.65 to 9.61; the
PC-QD energy's walk holds `rdm3`'s 2.40 GiB in its 3.18 GiB span, so
its plan does not move.

**Over the pair wedge** (#4236, milestone 78's lever 2): L2 is gathered
over the rows `(pq) ≥ (rs)` alone, P = n² (n² + 1) / 2 of n⁴ (10 440 of
20 736 at n = 12), the grid over those rows alone, and the one gemm runs
over them; after the last tile dm1 is one gemv over Φ, dm2 is traced from
Out's dm3, and every tensor is rebuilt from Out, its rows `(pq) < (rs)`
from the commutator with the tensor of one excitation fewer (dm2 for
dm3, each order's fdm2 for its f3, in place of PySCF's wedge
reconstruction). `trans_rdm3`'s per-tile gemvs and dm2's transpose go.
On the same RTX 3080, one process, one call each, the #4235 build
(`e08ab5b1a`) then this one, the inputs as above, each at the 512 MiB tile
(the wedge's tile twice as wide), synced host wall time:

| Call | CAS(10,10), none: #4235 | wedge | even: #4235 | wedge | CAS(12,12), none: #4235 | wedge | even: #4235 | wedge |
|---|---|---|---|---|---|---|---|---|
| `rdm3` | 10 tiles, 1 017 ms | 6 tiles, 536 ms | 5 tiles, 511 ms | 3 tiles, 277 ms | 270 tiles, 37 507 ms | 139 tiles, 19 798 ms | 135 tiles, 18 862 ms | 70 tiles, 9 921 ms |
| `trans_rdm3` | 9 tiles, 423 ms | 5 tiles, 228 ms | 5 tiles, 228 ms | 3 tiles, 125 ms | 91 tiles, 14 040 ms | 47 tiles, 7 623 ms | 46 tiles, 7 459 ms | 24 tiles, 4 156 ms |

Every tensor is within 4.0e-15 of the largest element of the #4235
build's. The gemm's FP64 work halves, so every call gains 1.8× to 1.9×
on this card; the folded `trans_rdm3` at CAS(12,12), 7 258 ms when #4235
landed, is 4 156 ms. Against the two-hop build (`f56c23685`, the table
above), `rdm3` at CAS(12,12) goes 42 277 to 19 798 ms declared none and
`trans_rdm3` 13 548 to 7 623 ms.

**The uniform perturber space against the state-specific one** (#4687),
2026-12-22, on the workstation's RTX 3080 (10 GiB, CUDA 13.0, driver
580.126.20, the display holding 0.65 to 0.73 GiB), the card's lock held,
the release binary at 24a5ce5ee with the uniform solve's `stack`,
`solve` and `walk` scopes, `sync_stages = true`. Each column is one run
of `fbf config.toml`, `perturbers` its one change:

- **PSB3**: `examples/qd_nevpt2_uniform.toml` with `output` and
  `sync_stages` set, `perturbers = "state_specific"` then `"uniform"`,
  each run its own SCF and SA(3)-CASSCF(6,6).
- **L-RSB**: the dynamics target's geometry (Gruber 2022 SI, S1 trans),
  C24H36N+, cc-pVDZ (530 AOs) / cc-pVDZ-JKFIT (2578), SA(3)-CASSCF(12,12)
  over the π space, every electron correlated, `device_cap_mib = 8704`,
  `[eri] mem_per_gpu = 536870912`. The state-specific run loads the SCF
  and starts the CASSCF (`conv_tol_grad` 1e-7) from an SA(2) run's
  orbitals and CI with a third random singlet column, 6 macro
  iterations in 338 s; the uniform run loads both from its output.

**The first plan is refused.** At the default `[eri]` (2 GiB batches)
the uniform plan declares 8.78 GiB on gpu0, all of B streamed: 1.13 GiB
of `Output`s, `nevpt2`'s 7.53 GiB scratch and the 128 MiB BLAS
workspace, over the 8.67 GiB the cap leaves on the card (`memory
budget: REFUSED`, `--budget-only`); the state-specific plan, 4.11 GiB
of scratch, keeps every row of B resident under the same cap. A 512 MiB
ERI buffer admits it at 8.28 GiB.

Each time is the stage's total in ms, its `timing.json` row; a ratio
is the uniform's over the state-specific run's:

| Stage | PSB3 SS | uniform | ratio | L-RSB SS | uniform | ratio |
|---|---|---|---|---|---|---|
| `integrals` | 22.9 | 23.2 | 1.01 | 5 735 | 5 771 | 1.01 |
| `root`: each root's RDMs, `fock`, `mo blocks` | 13.2 | 13.1 | 0.99 | 33 478 | 33 617 | 1.00 |
| `transition rdms`: SS 3 `trans_rdm3` and the reversal; uniform 6 `trans_rdm3_f3` | 1.6 | 3.7 | 2.40 | 12 516 | 60 121 | 4.80 |
| SS `diagonal` and `transition walks`; uniform `uniform` | 333.8 | 470.4 | 1.41 | 107 871 | 89 584 | 0.83 |
| of which `stack`, the pairs' intermediates | | 21.8 | | | 376 | |
| of which `solve`, the pencil at n d and every root's T | | 88.9 | | | 12 470 | |
| of which `walk`, the classes but Sijrs | | 346.1 | | | 59 087 | |
| of which Sijrs's SC walk (its `slab`) | | 1.3 | | | 17 068 | |
| **The step's `run`** | **398.6** | **511.9** | **1.28** | **163 755** | **189 097** | **1.15** |
| `nevpt2`'s device scratch, MiB | 106 | 309 | 2.91 | 4 209 | 7 711 | 1.83 |
| `nevpt2`'s pinned scratch, MiB | 46 | 200 | 4.31 | 2 017 | 3 041 | 1.51 |
| Device peak; declared, MiB | 1 660; 562 | 1 862; 765 | | 6 114; 4 987 | 9 522; 8 479 | |

The peak is `nvidia-smi`'s used memory, sampled every 100 ms, the
display's share in it; it is the declaration plus the display and 392
to 394 MiB of context at L-RSB. At L-RSB the uniform run is 25.3 s
longer and declares 3.42 GiB more device scratch:

- **`transition rdms`, +47.6 s, 188 % of the extra time**: six ordered
  `trans_rdm3_f3` at 10.0 s each, where the state-specific path makes a
  pair's three without the f3s and reverses them for (J, I). A lever
  (#4789): one pass a pair for both orders, sharing its gathers.
- **The uniform solve, −18.3 s**: one walk of each class for every root
  replaces the diagonal's and the pairs' walks; its pencil at n d =
  5 184 (Sr and Si, d = n_act³) is 12.5 s. No lever: it is the
  cheaper of the two.
- **The solve's scratch, about 3.0 GiB of the 3.42**: about fifteen
  (n d)², 0.20 GiB each at n d = 5 184, the pencil's seven, the stacked
  S, A and B, every root's T and syevd's work, the declaration that
  sets the refusal above. The pairs' RDMs are the rest, n (n − 1)
  (n_act² + n_act⁴ + 3 n_act⁶), 0.40 GiB. A lever (#4790): the solve's
  matrices over the stacked ones' storage. The pairs' RDMs, 12 % of the
  extra, need no lever of their own: each is read by every class's
  stack, and 0.40 GiB is 5 % of the plan.
- **The pinned end, +1.0 GiB**: the uniform host end at `WALK_BYTES`'
  cap. No lever: the host's cap is 111 GiB and the end is bounded.

The QD energies (Eh), state-specific then uniform: PSB3 −248.9245685,
−248.8756963, −248.7441227 and −248.9247109, −248.8758002,
−248.7442687; L-RSB −987.6125300, −987.5358140, −987.4983089 and
−987.6134833, −987.5361285, −987.4982823, Sr's and Si's cut modes 12
and 36 a root.

**The pencil's matrices by their lifetimes** (#4790), 2026-12-22, the
same card, lock and L-RSB configs, the release binary at 1a63d972f with
the change: the pencil reads S and A in place from the stack and keeps
three (n d)² where it kept seven (`pc.rs`, "The uniform solve"), so
`nevpt2`'s device scratch falls by four (n d)², 820 MiB at n d = 5 184,
7.53 to 6.72 GiB (7 711 to 6 891 MiB); its pinned end is 2.97 GiB as
before. The energies are the ones above to every printed digit.

| L-RSB uniform | before | after |
|---|---|---|
| `[eri] mem_per_gpu = 512` MiB: declared on gpu0, GiB | 8.28 | 7.48 |
| the same: device peak, MiB | 9 522 | 8 808 |
| the same: the step's `run`, `solve`, `walk`, s | 189.1, 12.5, 59.1 | 193.9, 12.7, 61.5 |
| the default `[eri]` (2 GiB batches): declared on gpu0, GiB | 8.78, refused | 8.50, accepted |
| the same: device peak, MiB | | 9 810 |
| the same: the step's `run`, `solve`, `walk`, s | | 193.6, 12.6, 60.7 |

At the default batches the plan fits with 531 MiB to spare, which the
budget's remainder gives to 493 of B's 2 578 rows, resident on the card.
At 512 MiB the step's run is 2.5 % over the first run's and the solve
2 %; the change drops two copies and adds no work, so that is one run
each against the card's run-to-run spread, which was not measured.

**One `trans_rdm3_f3` a pair** (#4789), 2026-12-22, the same card,
lock and L-RSB uniform config (`[eri] mem_per_gpu = 512` MiB), the
release binary at 1a63d972f with the change, before #4790's, one run
of `fbf config.toml` under `with_gpu_card cuda`: (I, J)'s
transition RDMs and f3s by one `trans_rdm3_f3` a pair I < J, three
calls where there were six, and (J, I)'s from them over no
determinant ([`nevpt2.md`](../nevpt2.md), "The uniform perturber
space"). The energies are the ones above to every printed digit.

| L-RSB uniform | before | after |
|---|---|---|
| `transition rdms`, s | 60.1 | 30.4 |
| `couplings`, s | 149.7 | 133.2 |
| of which `uniform`'s `walk`, s | 59.1 | 72.1 |

The walk's 13 s is unconfirmed: the change does not touch it, its
blocked time is the same 9.2 s, so the extra time is on the host, and
the box's load average was about 13 during this run against about 5
during the first.

## Natural auxiliary functions

`[nevpt2] naf_threshold` (#7733), 2026-12-31, on an RTX 3080 (10 GiB,
CUDA 13.0, driver 580.126.20), the card's lock held, the release binary
at 281f7f22d with the change, `sync_stages = true`, six host threads:
PC-QD-NEVPT2 with state-specific perturbers, all-electron, cc-pVDZ /
cc-pVDZ-JKFIT, over one loaded SA2-CASSCF(10,10) a system, one run
without the key and one at 1e-3. The L-RSB geometry's runs are at
`device_cap_mib = 8000`.

| | Decapentaene, whole | 1e-3 | L-RSB geometry, whole | 1e-3 |
|---|---|---|---|---|
| Functions | 976 | 519 | 2578 | 1336 |
| ΔE of the two states, mhartree | | −0.0013, −0.0036 | | −0.0650, −0.0646 |
| Δgap, meV | | −0.062 | | +0.011 |
| The walks forward, s | 2.07 | 1.34 | 66.5 | 38.8 |
| of which block fetches: calls, s | 4, 0.03 | 4, 0.01 | 550, 50.5 | 402, 26.9 |
| The projection, s | | 0.09 | | 2.04 |
| of which W, its eigensolve, the products, s | | 0.03, 0.04, 0.03 | | 0.96, 0.29, 0.79 |
| **Walks and projection, of the whole set's walks** | | **0.69** | | **0.61** |
| The step's `run`, s | 2.99 | 2.35 | 71.4 | 45.5 |
| The run, s | 6.0 | 4.7 | 96.5 | 67.3 |
| Declared on gpu0, GiB | 2.02 | 2.05 | 6.35 | 6.60 |
| The box's load average at the run's end | 46 | 38 | 17 | 3.5 |

The walks forward are the `couplings` scope less its `transition rdms`.
**The two L-RSB runs did not share the box alike**: other work ran
beside the first and little beside the second, and the fetches gather on
the host, so part of the 0.61 may be the load's. The functions, the
fetches and the errors do not depend on it. The same pair on a gfx1200
(HIP) gave 0.65, the same functions and the same errors to four digits;
its other thresholds and systems are `experimental/step_naf/energy.md`'s:

| Threshold, over JKFIT | Functions kept, L-RSB geometry | Largest ΔE over three systems, mhartree | Largest Δgap, meV |
|---|---|---|---|
| 1e-4 | 1719 | 0.0008 | 0.003 |
| 1e-3 | 1336 | 0.065 | 0.062 |
| 1e-2 | 910 | 2.4 | 3.1 |

At 1e-3 the L-RSB geometry leaves a third of a 0.1 mhartree bar where the
two smaller systems leave over nine tenths, and nothing larger was run.
