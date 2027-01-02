# `cross_terms`: `df_hessian`'s cross terms with U held across the walks

Issue #7862. Today every batch of occupied columns walks the aux atoms
again: it reruns the derivative kernel and the half-transform for the same
U = X C_o. This prototype (`src/bin/cross_terms/`) forms U once and reads
it back for each batch, from the card, pinned memory or the heap. It also
takes each occupied pair once.

- **It works.** Every variant's Coulomb and exchange terms equal today's to
  2.2e-14 of their largest element at gly5. The bar is 1e-12.
- **gly5: 26.2 s to 12.8 s with U pinned, and to 8.3 s with each pair once
  too**, at today's 12 columns and 1.9 GiB of scratch. At 4 columns, 55.3 s
  to 15.0 s and 9.3 s.
- **gly10, predicted: 786 s to about 290 s, and to about 160 s with each
  pair once**, for 9.2 GiB more host memory. It was not run.
- **Streaming pays at every batch that needs a second walk**, down to one
  column. Reading U back takes 0.10 s a walk at gly5 where forming it takes
  2.2 s.
- **On a card with fast fp64 the kernel passes removed are the gain**, and a
  card that fits every column in one walk has none to remove. U then saves
  memory instead.

## What a walk does, and what U removes

n AOs, q aux functions, o occupied, N atoms, w columns a batch, W = ⌈o/w⌉
walks. Flops are two a multiply-add, all fp64, over the whole cross terms.

| Stage | Today | With U held | Each pair once too |
|---|---|---|---|
| X, the kernel `ssxeri3`, and its transpose | W passes | **1 pass** | 1 pass |
| X C, the batch's columns | 6 q n² o | **0**: a slice of U | 0 |
| X L, which is U | 6 q n² o W | **6 q n² o** | 6 q n² o |
| Y, one gemm set an orbital atom | 6 q n o² | the same | × s |
| M^x | 12 q² o² | the same | × s |
| trsm | 3 N q² o² | the same | × s |
| Gram | 18 N² q o² | the same | × s |
| U, read back | — | 24 n q o bytes × W | about half |

- **U holds X C too.** For a store that is its own partner the two sides'
  orbitals are the same C_o, so a batch's X C is w of U's columns. No walk
  after the first touches the AO basis.
- **Each pair once.** T^x_ij, c_ij and so r^x_ij are symmetric in ij. A batch
  from column j₀ takes the rows i ≥ j₀ alone, those past its own columns at
  twice the weight. Then s = (1 + Σ w_b² / o²) / 2, near 1/2 for narrow
  batches and 1 for a single one. This needs no U, and it is the only one of
  the two that reaches the trsm.
- **Today's step can already hold U on the card**, where its buffer has room
  at no more walks. Even then X and X C are formed again every walk, and U is
  never on the host.

## Measured

CUDA, one run, the RTX 3080 (PCIe 4 x16) under the card's lock, the binary
at 73e3649a3 (rebased since, the same code). gly5 in cc-pVDZ / cc-pVDZ-JKFIT:
n 379, q 1861, o 80, N 38. Every `w = 12` and `w = 4` variant ran in one plan
over one L, M¹, C and fitted store, beside `EriManager::hessian` at 12
columns. Today's at 4 is a second plan over the same store. Errors are
against today's at 12.

| Case | Variant | Device held, MiB | Device scratch, MiB | Host, MiB | Counts | Seconds | Error |
|---|---|---|---|---|---|---|---|
| gly5 | today, w = 12 | 107.0 | 1972.2 | 195.2 | walks 7, kernel passes 7, pairs 6400, flops 4.183e12, bytes moved 9.528e7 | 26.177 | — |
| gly5 | today, w = 4 | 107.0 | 886.7 | 195.2 | walks 20, kernel passes 20, pairs 6400, flops 5.851e12, bytes moved 9.528e7 | 55.317 | 1.7e-14 |
| gly5 | U on the card, w = 12 | 1398.5 | 1872.4 | 13.6 | walks 7, kernel passes 1, pairs 6400, flops 3.287e12, bytes moved 9.528e7 | 11.977 | 1.2e-15 |
| gly5 | U pinned, w = 12 | 107.0 | 1921.0 | 1305.1 | walks 7, kernel passes 1, pairs 6400, flops 3.287e12, bytes moved 1.093e10 | 12.761 | 1.7e-15 |
| gly5 | U pinned, w = 4 | 107.0 | 837.1 | 1296.0 | walks 20, kernel passes 1, pairs 6400, flops 3.287e12, bytes moved 2.853e10 | 14.960 | 1.7e-14 |
| gly5 | U on the heap, w = 4 | 107.0 | 837.1 | 1344.6 | walks 20, kernel passes 1, pairs 6400, flops 3.287e12, bytes moved 2.853e10 | 19.189 | 1.6e-14 |
| gly5 | U rebuilt, pairs once, w = 12 | 107.0 | 1921.0 | 13.6 | walks 7, kernel passes 7, pairs 3664, flops 2.303e12, bytes moved 5.455e7 | 19.293 | 2.1e-14 |
| gly5 | U pinned, pairs once, w = 12 | 107.0 | 1921.0 | 1305.1 | walks 7, kernel passes 1, pairs 3664, flops 1.938e12, bytes moved 6.622e9 | 8.283 | 2.2e-14 |
| gly5 | U pinned, pairs once, w = 4 | 107.0 | 837.1 | 1296.0 | walks 20, kernel passes 1, pairs 3360, flops 1.788e12, bytes moved 1.562e10 | 9.302 | 2.1e-14 |
| gly5 | U pinned, pairs once, w = 1 | 107.0 | 430.6 | 1292.6 | walks 80, kernel passes 1, pairs 3240, flops 1.728e12, bytes moved 5.625e10 | 16.226 | 2.2e-14 |

Seconds by stage, each synced. g^x and the columns' upload, under 0.13 s
together, are left out:

| Stage | Today, 12 | Today, 4 | U pinned, 12 | U pinned, 4 | And once, 12 | And once, 4 | And once, 1 |
|---|---|---|---|---|---|---|---|
| X and X^T | 11.042 | 31.737 | 1.569 | 1.569 | 1.580 | 1.576 | 1.577 |
| X C, X L | 5.230 | 12.675 | 0.612 | 0.612 | 0.615 | 0.614 | 0.614 |
| U down | — | — | 0.103 | 0.103 | 0.104 | 0.103 | 0.103 |
| U up | — | — | 0.706 | 2.016 | 0.390 | 1.063 | 4.111 |
| Y | 1.028 | 1.591 | 1.031 | 1.570 | 0.566 | 1.164 | 3.830 |
| M^x | 0.998 | 1.277 | 0.998 | 1.267 | 0.576 | 0.651 | 1.939 |
| trsm | 6.516 | 6.661 | 6.462 | 6.543 | 3.789 | 3.517 | 3.462 |
| Gram | 1.210 | 1.220 | 1.214 | 1.213 | 0.602 | 0.555 | 0.531 |

- **What is left** with U pinned is the trsm, half of the 12.8 s, and about
  2 s each of forming U and of Y with M^x. Only fewer pairs cut those.
- **The bus** ran at 13.4 GB/s up and 13.1 down, one synced block at a time.
  Nothing overlaps the transfers with the gemms.
- **The heap** goes through one pinned block and a one-thread copy, at
  6.7 GB/s. That run's GPU stages were also up to 14 % slower; why was not
  traced.
- **Host seconds.** The stages add up to each variant's time. The only host
  arithmetic is listing the kernel's cells, inside X. U removes it from every
  walk after the first.
- **In the whole Hessian**, [`baseline.md`](baseline.md)'s gly5 run of 87.8 s
  would be about 70 s. That is this difference subtracted, not a run.
- **Bytes the table leaves out**: the fitted store (91 MiB, host) in every
  row; the ERI manager's own; and the prototype's pinned room for the
  kernel's cells, a loose bound of 587 MiB that a port would not copy.
- Water (o = 5) was checked first, over all four homes and 1 to 5 columns:
  3.8e-15 or better.

## The bytes of U, and where it pays

| | gly5 | gly10 | C₂₄H₃₆N⁺ (L-RSB's size) |
|---|---|---|---|
| n, q, o, N | 379, 1861, 80, 38 | 734, 3606, 155, 73 | 530, 2578, 93, 61 |
| U, 24 n q o bytes | 1.26 GiB | 9.17 GiB | 2.84 GiB |
| One batch column's r, 24 N q o bytes | 0.126 GiB | 0.912 GiB | 0.327 GiB |
| U in batch columns, n / N | 10.0 | 10.1 | 8.7 |
| Every column in one batch | 10.1 GiB | 141 GiB | 30.4 GiB |
| U across the bus once, at 13.4 GB/s | 0.10 s, measured | 0.73 s | 0.23 s |
| Forming U once, RTX 3080 | 2.2 s, measured | 13.7 s, from its run | not measured |

The last column is a closed-shell DF-RHF of that molecule, by count.

**The narrowest batch.** Holding U costs one copy down and one up a walk, and
saves one forming a walk after the first. With W walks it pays when
(W − 1) × forming > (W + 1) × the copy. At ratios of 22 (gly5) and 19 (gly10)
that is any W ≥ 2, so every width from 1 to o − 1. At W = 1 it only costs the
copies. Width then stops mattering much: one column a batch, in 431 MiB of
scratch, takes 16.2 s where today takes 26.2 s in 1972 MiB. Below 4 columns
the cost is the launches of Y and M^x and the uploads.

**Against wider batches.** The same bytes on the card, spent either way:

| gly5, RTX 3080 | Device | Seconds |
|---|---|---|
| Today, 12 columns | 2.0 GiB | 26.2 |
| Today, U's 1.26 GiB spent on columns: 21, 4 walks | 3.3 GiB | 19.6, predicted |
| U on the card, 12 columns | 3.3 GiB | 12.0 |
| Today, all 80 columns, 1 walk | over 10.1 GiB | 13.0, predicted |
| U pinned, 12 columns | 2.0 GiB | 12.8 |
| U pinned, each pair once, 12 columns | 2.0 GiB | 8.3 |

The predictions take 15.3 s / 7 off for each walk saved. So host memory buys
what five times the device memory would. U on the card beats U pinned by only
0.8 s.

## gly10, predicted

From `docs/measured/hessian.md`'s run on this card: 39 walks of at most 4
columns, 786.2 s at 012785d4e. Stages it did not time again are 29b8e016's.

| Seconds | Today | U pinned | And each pair once | How |
|---|---|---|---|---|
| X | 236.8 | 6.1 | 6.1 | / 39 |
| X^T | 6.9 | 0.2 | 0.2 | / 39 |
| X L | 291.4 | 7.5 | 7.5 | / 39 |
| X C | 4.4 | 0 | 0 | in U |
| U down, 9.85 GB | — | 0.8 | 0.8 | 13.1 GB/s |
| U up | — | 28.6 | 14.6 | 384 GB; 19.9 of 39 U's, 196 GB; 13.4 GB/s |
| Y | 16.6 | 16.6 | 12.3 | × 0.74, gly5's measured ratio at 4 columns |
| M^x, trsm, Gram | 223.7 | 223.7 | 114.7 | × s = 0.513 |
| The rest | 6.4 | 6.4 | 6.4 | 786.2 less the rows above |
| **Cross terms** | **786** | **290** | **163** | |
| With the explicit pass, 52.2 | 838 | 342 | 215 | |

- The stages come from two commits. Y's 16.6 s is from before #4521 halved
  its work, so "the rest" is too small by what that saved.
- At gly5 the trsm, M^x and Gram at 4 columns took 0.52 of their time for
  0.525 of the pairs, so scaling by s is fair.
- Flops: 153.5e12 today, 83.0e12 with U, 43.5e12 with each pair once.
- **The host** needs 9.17 GiB more, pinned. On the heap the uploads would
  take about twice as long.
- **Widening instead**: an 80 GB card's 74.5 GiB is 2 or 3 walks, 279 to 292 s
  by the same arithmetic, where U pinned at 4 columns is 290 s.

## What carries to a card with fp64 at 1/2

**No target card was run.** Taking `Dgemm` at the 47 to 62 TFLOP/s measured
on a GH200 (`../ozaki2_int8/`), all of gly10's 153e12 flops are about 3 s, if
the trsm runs near that rate.

| Conclusion | Where it holds |
|---|---|
| U removes W − 1 kernel passes | Every card that needs two walks. The kernels are expected to gain less from fp64 units than gemm does, and so to be the larger share there; not measured |
| Streaming U beats forming it | While a kernel pass costs more than one copy of U. Over this card's 13.4 GB/s the kernel alone could be 15 times faster at gly5 and 8 times at gly10. NVLink to a GH200's host is faster than that bus; its rate was not measured here |
| The half-transform saved (X L) | fp64 at 1/64 only: 291 s of gly10 here, 1 to 2 s there |
| Each pair once | Halves flops everywhere. It is about 109 s of gly10's gemms and trsm here, and about a second there |
| U saves device memory | Every card: a narrow batch costs launches and copies, not kernel passes |

- **80 GB over PCIe.** gly5 and C₂₄H₃₆N⁺ fit in one walk, so U saves no time.
  It does save bytes: at C₂₄H₃₆N⁺, 12 columns and U on the card are 6.8 GiB
  against every column's 30.4. gly10 needs 2 or 3 walks, and U removes one or two kernel
  passes.
- **A GH200** (96 GB) is the same but for the cheaper copy. Streaming is then
  close to free, and the batch can be as narrow as the launches allow.
- **Launches do not shrink** with the fp64 rate. Y is launch-bound (1.0 s at
  12 columns, 3.8 s at 1, for no more flops), so a target card wants wide
  batches beside U, not narrow ones.

So on this card both levers are worth porting. For the target cards the case
is the memory, and the kernel passes of a molecule past one walk.

## What a port would need

- U on the host as a planned tenant, pinned where the cap allows. It competes
  with the MO store there: 8.15 GiB at gly10.
- The choice by bytes and walks, in this order: one walk if it fits; else U on
  the card if the columns left are wide enough; else U pinned.
- Each pair once needs the store's own symmetry, so it is for a store that is
  its own partner, DF-RHF's.

## What is copied, and what is not covered

`block.rs` copies the kernel's records, splits and launches from
`integrals/gpu/src/`: `records.rs`, and `df_eri/`'s `builder.rs`, `split.rs`
and `jk_derivative/blocks.rs`. `walk.rs` follows `df_eri/hessian/walk.rs`. All
are at 085a813ff.

- **Two-sided stores** (DF-MP2's, CASSCF's and NEVPT2's relaxed terms) were
  not prototyped. Their partner has k other columns, so the other side needs
  its own 24 n q k bytes: n/o times U's, where k is every orbital. Each pair
  once does not apply.
- `cross_pair_threshold`'s localized pairs and several GPUs were not covered.
  Each GPU would read the same U from the host.
- gly10 and HIP were not run.

```bash
(cd experimental/hessian_levers && cargo build --locked --release --bin cross_terms)
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/hessian_levers/target/release/cross_terms'          # water
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/hessian_levers/target/release/cross_terms --gly5'
```
