# One step's stages sharing device memory

Issue #7857. A step's scratch is one `Layout` that only appends, so every
span has its own bytes from the step's start to its end, also when its last
reader ran stages earlier. This page models two ways out over the real
plans: a **budget extension**, where spans of one layout that are never live
together overlay one another, and a **split** of the step into two ordered
steps, whose regions the ledger already overlays.

**Result.** At L-RSB, PC-QD, `nevpt2_hessian_response` goes from
2,296,860,115,200 B of spans its path reads to 2,180,587,470,400 B under the
extension (5.1 % less) and 2,237,372,148,352 B under the best split, which
holds 1,068,014,587,200 B of that for the whole run. Neither makes L-RSB fit:
Ḃ for every coordinate and every direction's product are live together. Once
those two stacks are gone (#5053 to #5055) what is left is 172,785,480,640 B,
and the extension makes it 73,949,125,824 B (57 % less), the split
113,297,513,792 B. **The extension is the one recommended**, and its time is
after the stacks go.

It is a model. No card was taken, nothing was timed, and no workspace crate
changed.

## Device bytes, each Hessian step

gpu0's device scratch. "Read" leaves out the spans the path never uses
("Spans no path reads", below); the last four columns are over those that
are read, and the percentage is the extension against them. A split's bytes
are the larger part plus what it carries, and it is given with its cut, the
spans that cross it and their bytes. The bound is the most bytes live in one
stage, and the stage. `hessian`, the last step of each run, is one stage and
under 2 MiB, and is left out.

| Case | Step | Today | Read | Extension | Less | Split | Bound |
|---|---|---|---|---|---|---|---|
| DF-RHF, gly5 | `df_hessian` | 141,645,184 | same | 141,645,184 | 0.0 % | one stage | 141,645,184 |
|  | `hessian_response` | 702,658,816 | same | 540,023,232 | 23.1 % | 590,711,232; before `solve`, 8 spans, 136,557,824 | 540,023,232, `jk` |
|  | `response_hessian` | 79,014,080 | same | 61,503,680 | 22.2 % | 61,503,680; before `rows`, 4 spans, 33,539,840 | 61,503,680, `rows` |
| DF-MP2, gly3 | `df_hessian` | 55,476,800 | same | 55,476,800 | 0.0 % | one stage | 55,476,800 |
|  | `hessian_response` | 231,448,256 | same | 190,707,840 | 17.6 % | 203,396,736; before `solve`, 82 spans, 67,560,960 | 190,707,840, `jk` |
|  | `mp2_hessian_amplitudes` | 2,371,560,128 | same | 1,868,105,984 | 21.2 % | no cut gains | 1,868,105,984, `respond` |
|  | `mp2_hessian_response` | 166,176,384 | same | 163,929,536 | 1.4 % | 165,726,976; before `jk`, 36 spans, 131,126,784 | 163,929,536, `gamma` |
| DF-CCSD, benzene | `df_hessian` | 12,797,504 | same | 12,797,504 | 0.0 % | one stage | 12,797,504 |
|  | `hessian_response` | 33,671,424 | same | 29,272,192 | 13.1 % | 29,272,192; before `moments`, 46 spans, 14,445,824 | 29,272,192, `jk` |
|  | `ccsd_hessian_amplitudes` | 2,159,436,992 | same | 1,557,729,856 | 27.9 % | 1,884,898,112; before `rows`, 17 spans, 508,617,664 | 1,557,729,856, `blocks` |
|  | `ccsd_hessian_response` | 15,151,296 | same | 15,047,296 | 0.7 % | 15,047,296; before `store`, 4 spans, 7,693,696 | 15,047,296, `store` |
| CASSCF, decapentaene, one root | `df_hessian` | 3,063,455,296 | same | 2,081,101,376 | 32.1 % | 2,081,101,376; before `connection`, 17 spans, 49,179,264 | 2,081,101,376, `connection` |
|  | `casscf_hessian_response` | 175,749,248 | same | 150,472,064 | 14.4 % | 150,472,064; before `solve`, 388 spans, 117,355,328 | 150,472,064, `solve` |
| CASSCF, decapentaene, SA(2) | `df_hessian` | 2,096,315,072 | same | 1,571,272,896 | 25.0 % | 1,985,232,448; before `zo_explicit`, 38 spans, 53,788,992 | 1,571,272,896, `rotated` |
|  | `casscf_hessian_response` | 2,146,816,448 | same | 2,029,310,784 | 5.5 % | 2,029,562,240; before `lxl`, 88 spans, 1,027,275,520 | 2,029,310,784, `lxl` |
| SC-NEVPT2, H₂CO | `nevpt2_hessian_skeleton` | 90,440,960 | same | 76,716,736 | 15.2 % | 76,811,520; before `tau`, 14 spans, 31,094,720 | 76,716,736, `walk` |
|  | `df_hessian` | 45,217,600 | same | 23,503,552 | 48.0 % | 24,597,120; before `connection`, 17 spans, 2,883,072 | 23,503,552, `connection` |
|  | `casscf_hessian_response` | 7,686,336 | same | 6,180,288 | 19.6 % | 6,280,832; before `point`, 8 spans, 1,117,248 | 6,135,872, `solve` |
|  | `nevpt2_hessian_response` | 750,769,408 | same | 532,550,400 | 29.1 % | 621,654,784; before `rotation`, 20 spans, 180,314,112 | 532,550,400, `product` |
| PC-NEVPT2, H₂CO | `nevpt2_hessian_skeleton` | 90,440,960 | same | 76,716,736 | 15.2 % | 76,811,520; before `tau`, 14 spans, 31,094,720 | 76,716,736, `walk` |
|  | `df_hessian` | 45,217,600 | same | 23,503,552 | 48.0 % | 24,597,120; before `connection`, 17 spans, 2,883,072 | 23,503,552, `connection` |
|  | `casscf_hessian_response` | 7,686,336 | same | 6,180,288 | 19.6 % | 6,280,832; before `point`, 8 spans, 1,117,248 | 6,135,872, `solve` |
|  | `nevpt2_hessian_response` | 710,099,712 | same | 450,930,112 | 36.5 % | 573,357,952; before `degenerate`, 24 spans, 286,631,360 | 450,930,112, `product` |
| SC-QD, H₂CO | `nevpt2_eigenvector_response` | 72,523,008 | same | 64,707,008 | 10.8 % | 67,869,888; before `copies`, 87 spans, 35,836,544 | 64,707,008, `lagrangian` |
|  | `nevpt2_hessian_skeleton` | 90,440,960 | same | 76,716,736 | 15.2 % | 76,811,520; before `tau`, 14 spans, 31,094,720 | 76,716,736, `walk` |
|  | `df_hessian` | 64,815,488 | same | 40,203,392 | 38.0 % | 58,730,432; before `zo_explicit`, 38 spans, 3,667,072 | 40,203,392, `rotated` |
|  | `casscf_hessian_response` | 221,669,952 | 7,710,784 | 6,195,456 | 19.7 % | 6,305,280; before `point`, 8 spans, 1,117,248 | 6,160,320, `solve` |
|  | `nevpt2_hessian_response` | 755,123,200 | 715,251,392 | 533,982,208 | 25.3 % | 623,089,024; before `rotation`, 20 spans, 180,314,112 | 533,982,208, `partnered` |
| PC-QD, H₂CO | `nevpt2_eigenvector_response` | 72,523,008 | same | 64,707,008 | 10.8 % | 67,869,888; before `copies`, 87 spans, 35,836,544 | 64,707,008, `lagrangian` |
|  | `nevpt2_hessian_skeleton` | 90,440,960 | same | 76,716,736 | 15.2 % | 76,811,520; before `tau`, 14 spans, 31,094,720 | 76,716,736, `walk` |
|  | `df_hessian` | 64,815,488 | same | 40,203,392 | 38.0 % | 58,730,432; before `zo_explicit`, 38 spans, 3,667,072 | 40,203,392, `rotated` |
|  | `casscf_hessian_response` | 221,669,952 | 7,710,784 | 6,195,456 | 19.7 % | 6,305,280; before `point`, 8 spans, 1,117,248 | 6,160,320, `solve` |
|  | `nevpt2_hessian_response` | 796,275,520 | 674,749,632 | 452,529,408 | 32.9 % | 575,335,744; before `degenerate`, 24 spans, 288,228,928 | 452,529,408, `product` |
| PC-QD, L-RSB | `nevpt2_eigenvector_response` | 24,917,586,432 | same | 23,205,272,064 | 6.9 % | 23,774,250,944; before `spectrum`, 84 spans, 12,224,995,456 | 23,205,272,064, `lagrangian` |
|  | `nevpt2_hessian_skeleton` | 36,338,379,200 | same | 30,538,323,072 | 16.0 % | 30,540,603,136; before `tau`, 14 spans, 12,740,626,368 | 30,538,323,072, `walk` |
|  | `df_hessian` | 44,595,359,040 | same | 34,468,964,352 | 22.7 % | 42,645,224,704; before `zo_explicit`, 38 spans, 947,103,168 | 34,468,964,352, `rotated` |
|  | `casscf_hessian_response` | 46,079,536,064 | 5,173,750,272 | 4,603,206,144 | 11.0 % | 4,603,206,144; before `solve`, 173 spans, 3,100,340,160 | 4,603,206,144, `solve` |
|  | `nevpt2_hessian_response` | 2,351,212,350,016 | 2,296,860,115,200 | 2,180,587,470,400 | 5.1 % | 2,237,372,148,352; before `rotation`, 20 spans, 1,068,014,587,200 | 2,180,587,470,400, `product` |
| SC-QD, L-RSB | `nevpt2_eigenvector_response` | 24,917,586,432 | same | 23,205,272,064 | 6.9 % | 23,774,250,944; before `spectrum`, 84 spans, 12,224,995,456 | 23,205,272,064, `lagrangian` |
|  | `nevpt2_hessian_skeleton` | 36,338,379,200 | same | 30,538,323,072 | 16.0 % | 30,540,603,136; before `tau`, 14 spans, 12,740,626,368 | 30,538,323,072, `walk` |
|  | `df_hessian` | 44,595,359,040 | same | 34,468,964,352 | 22.7 % | 42,645,224,704; before `zo_explicit`, 38 spans, 947,103,168 | 34,468,964,352, `rotated` |
|  | `casscf_hessian_response` | 45,782,653,120 | 4,932,907,904 | 4,362,363,776 | 11.6 % | 4,362,363,776; before `solve`, 163 spans, 2,975,076,352 | 4,362,363,776, `solve` |
|  | `nevpt2_hessian_response` | 2,333,481,815,488 | 2,313,993,704,768 | 2,215,157,617,920 | 4.3 % | 2,254,505,737,920; before `rotation`, 20 spans, 1,068,014,587,200 | 2,215,157,617,920, `partnered` |

- The extension's packing meets the bound in all but the H₂CO
  `casscf_hessian_response` rows, which it misses by under 1 %.
- `df_hessian` of DF-RHF, DF-MP2 and DF-CCSD is one `EriManager::hessian`
  call with M¹ beside it: nothing to overlay, nothing to split.
- DF-MP2's and DF-CCSD's amplitudes steps are cut to a grant
  (`[mp2]` and `[ccsd] mem_per_gpu`, 2 GiB by default). At today's widths the
  extension takes 503 MB and 602 MB off. A port would more likely widen the
  batches in the same grant; what that gives in seconds was not modelled.

## The L-RSB NEVPT2 response, stage by stage

PC-QD, `[eri] mem_per_gpu` at the product's least (4 directions a chunk).
"Cut before" is the whole of a split there: the larger part and what it
carries.

| Stage | Live | Cut before | Carried |
|---|---|---|---|
| `point` | 7,183,132,864 | | |
| `walk`, the derivative integrals | 1,091,855,462,656 | 2,296,354,598,336 | 6,610,341,504 |
| `run`, the tangents | 1,126,437,676,992 | 2,296,354,598,336 | 1,090,535,887,168 |
| `product` | 2,180,587,470,400 | 2,258,898,845,184 | 1,070,514,443,328 |
| `degenerate`, PC's pairs | 1,134,119,658,624 | 2,238,403,070,912 | 1,116,683,100,672 |
| `rotation` | 1,081,253,110,400 | 2,237,372,148,352 | 1,068,014,587,200 |
| `multipliers` | 828,822,848 | 2,243,167,677,184 | 814,812,672 |
| `build`, L^(3) | 21,987,629,888 | 2,243,181,687,360 | 828,822,848 |
| `lxl` | 40,897,030,848 | 2,264,340,494,400 | 21,987,629,888 |
| `apply` | 27,196,438,720 | 2,281,930,319,872 | 21,987,629,888 |
| `xx` | 12,275,686,336 | 2,287,139,128,704 | 3,473,778,240 |
| `e_rho` | 1,896,277,696 | 2,295,941,036,800 | 909,924,800 |

The cheap place to split is before `multipliers`: 0.3 % above the best cut,
and 814,812,672 B cross it in place of 1,068,014,587,200 B.

With the Ḃ stack and the stored products taken out of the same plan
(`work` stays at 4 directions' product):

| | Read | Extension | Split | Bound |
|---|---|---|---|---|
| PC-QD | 172,785,480,640 | 73,949,125,824 | 113,297,513,792, 7,844,054,400 carried | 73,949,125,824, `degenerate` |
| SC-QD | 178,291,702,976 | 79,455,616,128 | 118,803,736,128, 7,844,054,400 carried | 79,455,616,128, `partnered` |

These two rows are today's other spans, not a plan: what #5053 to #5055
need in the stacks' place is not in them.

## The tangents at one direction a run

A run is one atom's three directions. At one, the run's four chunks are a
third and the tangents' call needs less of `work`; W^x stays at three, since
the derivative walk is an atom's.

| Case | Read, three → one | Extension, three → one | Live in the tangents' stage, three → one |
|---|---|---|---|
| SC, H₂CO | 750,769,408 → 723,510,528 | 532,550,400 → same | 295,557,184 → 263,356,672 |
| PC, H₂CO | 710,099,712 → 682,840,832 | 450,930,112 → same | 295,557,184 → 263,356,672 |
| SC-QD, H₂CO | 715,251,392 → 687,992,064 | 533,982,208 → same | 295,937,408 → 263,548,416 |
| PC-QD, H₂CO | 674,749,632 → 647,490,304 | 452,529,408 → same | 295,937,408 → 263,548,416 |
| PC-QD, L-RSB | 2,296,860,115,200 → 2,285,237,242,368 | 2,180,587,470,400 → same | 1,126,437,676,992 → 1,110,588,554,368 |
| SC-QD, L-RSB | 2,313,993,704,768 → 2,302,370,831,936 | 2,215,157,617,920 → same | 1,126,437,676,992 → 1,110,588,554,368 |

It takes 11,622,872,832 B off L-RSB's append-only layout, 0.5 %, and nothing
off the extension's, where the tangents are not the largest stage. That holds
without the stacks too. It is not worth its three times as many tangent
calls while the product's stage is the peak.

## The recommendation: the extension

It is at or below the split in every row, and it holds nothing past the step.
A split's carried spans become `Output`s, which the ledger sums with every
other output for the whole run: they are added to every step's peak, not
packed. A split also gives the DAG a step that has no result of its own.

**What changes in `fb_core_gpu::budget`.**

1. *A staged layout.* Beside `Layout::span(len)`, a builder takes
   `(len, first stage, last stage)` for each span and packs them with
   `fb_core::pack`'s first fit, where two spans conflict when their stages
   meet. It hands back the same `Span`s, at packed offsets, and its
   `bytes()` is the peak. `mem_budget` and the body still call one layout
   function. A span read in two separate stages and rewritten between is two
   spans.
2. *A tenant can end before the lease.* `Lease::retire(tenant, streams)`
   takes the `DeviceScratch` by value, joins the fork streams it is given
   into the GPU's own stream, and removes the range from the lease's
   `CarveSet`. `CarveSet::remove` exists, for buffer tenants.
3. *Pinned scratch stays append-only.* A `Pending` copy may be in flight on
   a pinned range until the step-end sync, and several bodies drop theirs.

Nothing changes in the ledger, in the packing of steps, or in the step DAG.

**How an overlap stays a refused error.** `Lease::carve` already records each
range it hands out and panics, in release too, on one that meets a live
record. That check is unchanged:

- A tenant dropped and not retired keeps its record, as today. Forgetting to
  retire is the panic at the next carve over it, never an alias.
- A tenant retired is moved, so the borrow checker refuses a later read of
  it or of a part of it.
- A wrong stage range puts two spans on the same bytes. The second carve
  panics, because the first tenant is still recorded.
- Work still queued on a retired range comes before the next tenant's in the
  GPU's one stream order. A fork stream is not in that order, which is why
  `retire` takes the streams and joins them. A fork stream left out is the
  one case no check here sees, so a port should have `retire` take every
  fork stream of the step, not a chosen few.

`stages/model.py` runs the same record over every packed layout, and checks
that a planted overlap is refused.

**What a port is worth, by step**, at these sizes: the L-RSB
`nevpt2_hessian_response` after the stacks go (98.8 GB), then the L-RSB
CASSCF `df_hessian` (10.1 GB) and `nevpt2_hessian_skeleton` (5.8 GB). The
bodies must carve at each stage and not once at the top, which is most of
the work.

## When each span is live

`stages/ranges.py` has every step's stages and every span's range, with the
function that ends it. The ranges are a reading of each body at 1bc1a84f4, not a
measurement. Where a reading was unsure the range is the longer one. The
ranges that set the results:

| Step | Span | Live in | Ended by |
|---|---|---|---|
| `hessian_response` | the derivative J/K's records, M¹ | `jk` | `scf/gpu/src/hessian_response.rs`, `mo_stacks` |
| | S^x and h^x in the AO basis | `jk` to `gb`, and again in `response_g` | `scf/gpu/src/hessian_response/solve.rs`, `g_and_b`, `response_g` |
| | the CG's vectors | `solve` | the same, `solve_block` |
| `response_hessian` | three of the six oo blocks | `build` | `scf/gpu/src/hessian_response/products.rs`, `run` |
| `mp2_hessian_amplitudes` | the phases' scratch | `respond`, and again in `field` | `mp2/gpu/src/hessian/amplitudes.rs`, `amplitudes_part` |
| | the slab, b and Γ | `first_b`, and again `metric` to `fit` | the same, `first_order_b`, `coordinate` |
| `mp2_hessian_response` | the slab | to `gamma` | `mp2/gpu/src/hessian/response.rs`, `gamma_store` |
| `ccsd_hessian_amplitudes` | the slab | `blocks`, and again in `rows` | `steps/src/steps/ccsd/hessian/amplitudes/body/stages.rs`, `blocks`, `rows` |
| | the solver's vectors | `solve` | `cc/gpu/src/ccsd/hessian/amplitudes.rs`, `solve` |
| | ζ's | `quadratic` | `cc/gpu/src/eom/solve/zeta.rs`, `zeta` |
| `ccsd_hessian_response` | the pass's records | `store` | `steps/src/steps/ccsd/hessian/response/body/stages.rs`, `store_derivative` |
| `casscf_hessian_response` | the active-space transform's | `integrals` | `mcscf/gpu/src/df_hessian/cp/pass.rs`, `sigma_integrals` |
| | the block solver's vectors | `solve` | the same, `hessian_solve` |
| | L^(3)'s | `third` to `lxl` | `mcscf/gpu/src/df_hessian/sa.rs`, `operator_terms` |
| CASSCF's `df_hessian` | the derivative walk's | each call of it | `mcscf/gpu/src/df_hessian/body/run.rs`, `atom_runs`, `zeta_shares` |
| | the connection term's | each call of it | `mcscf/gpu/src/df_hessian/root.rs`, `connection` |
| | the explicit term's | each call of it | the same, `orbital` |
| `nevpt2_hessian_skeleton` | the 3-direction slab | `walk` | `mcscf/gpu/src/adjoint_xy/stages.rs`, `walk_runs` |
| | y | `tau` to `down` | the same, `store_down` |
| `nevpt2_eigenvector_response` | h̄, Λ, X | `lagrangian` to `copies` | `steps/src/steps/nevpt2/hessian/eigenvector/pairs/stages.rs`, `copies` |
| | the Lagrangian's scratch | `spectrum` to `lagrangian` | the same, `lagrangian` |
| `nevpt2_hessian_response` | Ḃ, ḣ, κ | `walk` to `rotation` | `steps/src/steps/nevpt2/hessian/body/product.rs`, `rotation_terms` |
| | the run's W^x; its Ḃ | `walk` to `run`; `run` | `…/hessian/coordinates/stacks.rs`, `run_tangents`; `accumulate_run` |
| | every direction's product | `product` to `partnered` | `…/hessian/qd_product/stages.rs`, `partnered` |
| | PC's degenerate pairs' | `degenerate` | `…/hessian/degenerate.rs`, `degenerate` |
| | B_MO | `point` to `rotation` | `…/hessian/body/product.rs`, `rotation_terms` |
| | h̄, Λ | `rotation` | the same |
| | L^(3)'s | `build` to `apply` | `…/hessian/z_terms.rs`, `run` |
| | `terms`' W | `lxl` | the same |
| | `connection`, `explicit` | `l_ab`, one root alone | `…/hessian/terms.rs`, `l_ab` |

`work` of `nevpt2_hessian_response` is one span sized to the largest of its
three calls. The extension gives each call its own size, which the layout
printed for each case. With `coupling_pairs` requested, which no case here
does, the product and the rotation alternate pair by pair, and their stages
would be one.

## Spans no path reads

Two of these are laid out today and read by nothing:

- **A QD state's `nevpt2_hessian_response`**: #7864's. 54,352,234,816 B under
  PC-QD and 19,488,110,720 B under SC-QD at L-RSB, 50.6 and 18.1 GiB, which
  are what its PR #7913 takes off.
- **`casscf_hessian_response` beside a QD `[nevpt2]`**: all of `SaSpans`
  (`mcscf/gpu/src/df_hessian/cp.rs:298`), the state average's root terms.
  The step then asks for the columns alone, and `root_terms`
  (`mcscf/gpu/src/df_hessian/cp/pass/terms.rs`) returns before it reads
  them. 40,905,785,792 B of L-RSB's 46,079,536,064 B under PC-QD (38.1 GiB),
  40,849,745,216 B under SC-QD, and 213,959,168 B of H₂CO's 221,669,952 B.

## The plans and how to rerun

The layouts are 1bc1a84f4's, with CUDA's wave size. Each case is
[`baseline.md`](baseline.md)'s molecule, active space and bases, L-RSB at the
product's least. `stages/spans.json` is every gpu0 device span of the eleven
plans, with the frames that laid it out. The model reads it with `stages/ranges.py`:

```sh
uv run python experimental/hessian_levers/stages/model.py --ranges
```

The model fails if a span has no rule, if a step's spans do not sum to the
bytes the step declares, if two live spans share a byte, or if the packed
bytes leave the interval from the bound to today's. `--ranges` adds each
stage's live bytes and each cut.

To make `spans.json` again, apply `stages/spans.patch` to 1bc1a84f4, build
`fbf` in the dev profile, run each config with `CUDA_VISIBLE_DEVICES=""`
and `--budget-only`, and give the stderr files to `stages/extract.py`. The
patch keeps only frames under a path named `pool-7`, the checkout it was made
in. `hessian` at H₂CO prints no span and is one entry. Other GPUs' scratch
and pinned scratch are not modelled.
