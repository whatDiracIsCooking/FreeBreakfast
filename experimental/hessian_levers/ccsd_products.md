# `ccsd_products`: DF-CCSD's per-coordinate host products

Issue #7860. `ccsd_hessian_amplitudes` forms three products of order
`n_aux n_mo³` a perturbation in plain loops on one host thread: `rotation`,
the host part of the first-order densities, and `stacks`. This prototype
(`src/bin/ccsd_products/`) runs them by dgemm on the host's threads and by
batched gemms on gpu0.

**The threaded host dgemm is enough.** At benzene's sizes the three take
3.55 s a perturbation today, 0.29 s by dgemm on one thread, 0.066 s on six
and 0.078 s on the RTX 3080. Over the 39 perturbations that is 138 s, 11 s,
2.6 s and 3.0 s. A card with fp64 at half rate should beat the six threads,
but by an estimated 1.5 s of a run of minutes.

## The products

n = n_mo, o = n_occ, q = n_aux; B_Q is an aux row's symmetric square.

| Product | What | Today's flops | By dgemm |
|---|---|---|---|
| `rotation` | `Uᵀ B_Q + B_Q U + B^[x]_Q`, packed as the MO store's rows; and h^x, order n³ | 4 q n³ | 2 q n³ |
| Densities' host part | The same at r^x, then `fb_cc`'s `separable`, Γ3z | 4 q n³ + 4 q o² v | 2 q n³ + 4 q o² v |
| `stacks` | `Y = h D + Σ_Q B_Q S_Q`, `K = Σ_Q B_Q U Γ3_rel,Q` | 6 q n³ | 6 q n³ |

- **On the host** an aux row is a task of one-thread dgemms. Today's loops
  form `B_Q U` twice; one dgemm and its transpose do. `separable` is called
  as it is, eight rows a task.
- **On gpu0** a batch of w aux rows is one `n × (n w)` matrix. `rotation` is
  a gemm, a strided-batched gemm, a transpose of B^[x] by gemms against a
  32 × 32 identity, and `n + o` strided copies that pack the triangles. Γ3z
  is four gemms, `stacks` three. There is no kernel of the prototype's own.
  Forming both halves of the rotation on the card costs 4 q n³, so that no
  transpose of it is needed.

## What the card holds

| Array | Doubles | Needed by |
|---|---|---|
| B^[x] or r^x | q n² | `rotation`, densities; the step's slab on gpu0 holds it already |
| B, `Γ3_rel`, constant over the loop | 2 q n² | all, `stacks`; or streamed |
| A batch: X, S (or Γ3z), the packed rows | 2 w n² + w n (n + 1) / 2 | all |
| A batch of B and `Γ3_rel`, where streamed | 2 w n² | as above |

Everything but B^[x] is cut by aux rows, so any w ≥ 1 runs. By the layouts,
in MiB:

| | One q n² array | B and `Γ3_rel` held | Batch scratch beside them, w = q; q/4; 32 | Streamed, w = q; q/4; 32 |
|---|---|---|---|---|
| Benzene, n 114, q 558 | 55.3 | 110.7 | 139.2; 35.4; 8.5 | 249.8; 63.1; 14.9 |
| Decapentaene, n 200, q 976 | 297.9 | 595.7 | 747.2; 188.2; 26.3 | 1342.9; 337.1; 45.8 |
| C₂₄H₃₆N⁺, n 530, q 2578 | 5524.9 | 11049.8 | 13830.4; 3469.9; 184.4 | 24880.2; 6234.5; 321.5 |

At the last size the products stream in 322 MiB. The step's slab of B^[x]
does not: it is at least three q n² arrays, 16.2 GiB, and is not these
products'.

## Measured

One run at 9c37bf5ea (63836bfb2 after the rebase, the same code): RTX 3080 under the card's lock, CUDA, beside a Ryzen 9
5900X with six host threads. Inputs are seeded with the true shapes and
symmetries; no CCSD was converged. Seconds are one perturbation's: today's
from one, the others the mean of three (benzene) or two (decapentaene), the
GPU's after one untimed. Error is against today's loops, relative to their
largest element; the bar is 1e-12.

"Device held" leaves out B^[x], one q n² array, which was put on the card
before the clock as the step's slab would have it. "Host" is the GPU
variants' pinned end alone; the host variants hold at most ten n² squares a
thread. The box was shared, its load about 4 to 10 on 24 hardware threads:
a host-only run minutes earlier gave the six-thread dgemms 0.012, 0.019 and
0.021 s at benzene's sizes, against 0.016, 0.026 and 0.024 s below.

| Case | Variant | Device held, MiB | Device scratch, MiB | Host, MiB | Counts | Seconds | Error |
|---|---|---|---|---|---|---|---|
| benzene, rotation | today | 0.0 | 0.0 | 0.0 | flops 3.307e9 | 1.009 | — |
| benzene, densities' host part | today | 0.0 | 0.0 | 0.0 | flops 3.398e9 | 1.027 | — |
| benzene, stacks | today | 0.0 | 0.0 | 0.0 | flops 4.960e9 | 1.511 | — |
| benzene, rotation | today's loops, 6 threads | 0.0 | 0.0 | 0.0 | flops 3.307e9 | 0.187 | 0.0e0 |
| benzene, densities' host part | today's loops, 6 threads | 0.0 | 0.0 | 0.0 | flops 3.398e9 | 0.195 | 0.0e0 |
| benzene, stacks | today's loops, 6 threads | 0.0 | 0.0 | 0.0 | flops 4.960e9 | 0.285 | 1.4e-15 |
| benzene, rotation | dgemm, 1 thread(s) | 0.0 | 0.0 | 0.0 | flops 1.653e9 | 0.067 | 4.8e-16 |
| benzene, densities' host part | dgemm, 1 thread(s) | 0.0 | 0.0 | 0.0 | flops 1.745e9 | 0.105 | 9.4e-16 |
| benzene, stacks | dgemm, 1 thread(s) | 0.0 | 0.0 | 0.0 | flops 4.960e9 | 0.117 | 1.8e-15 |
| benzene, rotation | dgemm, 6 thread(s) | 0.0 | 0.0 | 0.0 | flops 1.653e9 | 0.016 | 4.8e-16 |
| benzene, densities' host part | dgemm, 6 thread(s) | 0.0 | 0.0 | 0.0 | flops 1.745e9 | 0.026 | 9.4e-16 |
| benzene, stacks | dgemm, 6 thread(s) | 0.0 | 0.0 | 0.0 | flops 4.960e9 | 0.024 | 1.4e-15 |
| benzene, rotation | GPU, 1 batch(es), B, Γ3_rel held | 110.7 | 139.2 | 55.3 | flops 3.771e9, bytes up 103968, bytes down 2.926e7, launches 155 | 0.018 | 4.8e-16 |
| benzene, densities' host part | GPU, 1 batch(es), B, Γ3_rel held | 110.7 | 139.2 | 55.3 | flops 4.438e9, bytes up 415872, bytes down 8.728e7, launches 159 | 0.032 | 2.2e-15 |
| benzene, stacks | GPU, 1 batch(es), B, Γ3_rel held | 110.7 | 139.2 | 55.3 | flops 4.960e9, bytes up 5.812e7, bytes down 207936, launches 3 | 0.028 | 2.8e-15 |
| benzene, rotation | GPU, 4 batch(es), B, Γ3_rel held | 110.7 | 35.4 | 13.9 | flops 3.771e9, bytes up 103968, bytes down 2.926e7, launches 568 | 0.020 | 4.8e-16 |
| benzene, densities' host part | GPU, 4 batch(es), B, Γ3_rel held | 110.7 | 35.4 | 13.9 | flops 4.438e9, bytes up 415872, bytes down 8.728e7, launches 584 | 0.034 | 2.3e-15 |
| benzene, stacks | GPU, 4 batch(es), B, Γ3_rel held | 110.7 | 35.4 | 13.9 | flops 4.960e9, bytes up 5.812e7, bytes down 207936, launches 12 | 0.028 | 1.7e-15 |
| benzene, rotation | GPU, 4 batch(es), all streamed | 0.0 | 63.1 | 13.9 | flops 3.771e9, bytes up 5.812e7, bytes down 2.926e7, launches 568 | 0.027 | 4.8e-16 |
| benzene, densities' host part | GPU, 4 batch(es), all streamed | 0.0 | 63.1 | 13.9 | flops 4.438e9, bytes up 5.843e7, bytes down 8.728e7, launches 584 | 0.042 | 2.3e-15 |
| benzene, stacks | GPU, 4 batch(es), all streamed | 0.0 | 63.1 | 13.9 | flops 4.960e9, bytes up 1.741e8, bytes down 207936, launches 12 | 0.042 | 1.7e-15 |
| benzene, rotation | GPU, 18 batch(es), all streamed | 0.0 | 14.4 | 3.1 | flops 3.771e9, bytes up 5.812e7, bytes down 2.926e7, launches 2484 | 0.035 | 4.8e-16 |
| benzene, densities' host part | GPU, 18 batch(es), all streamed | 0.0 | 14.4 | 3.1 | flops 4.438e9, bytes up 5.843e7, bytes down 8.728e7, launches 2556 | 0.053 | 2.4e-15 |
| benzene, stacks | GPU, 18 batch(es), all streamed | 0.0 | 14.4 | 3.1 | flops 4.960e9, bytes up 1.741e8, bytes down 207936, launches 54 | 0.045 | 1.6e-15 |
| decapentaene, rotation | today | 0.0 | 0.0 | 0.0 | flops 3.123e10 | 10.075 | — |
| decapentaene, densities' host part | today | 0.0 | 0.0 | 0.0 | flops 3.206e10 | 10.819 | — |
| decapentaene, stacks | today | 0.0 | 0.0 | 0.0 | flops 4.685e10 | 18.517 | — |
| decapentaene, rotation | today's loops, 6 threads | 0.0 | 0.0 | 0.0 | flops 3.123e10 | 1.734 | 0.0e0 |
| decapentaene, densities' host part | today's loops, 6 threads | 0.0 | 0.0 | 0.0 | flops 3.206e10 | 1.971 | 0.0e0 |
| decapentaene, stacks | today's loops, 6 threads | 0.0 | 0.0 | 0.0 | flops 4.685e10 | 3.728 | 2.3e-15 |
| decapentaene, rotation | dgemm, 1 thread(s) | 0.0 | 0.0 | 0.0 | flops 1.562e10 | 0.564 | 7.1e-16 |
| decapentaene, densities' host part | dgemm, 1 thread(s) | 0.0 | 0.0 | 0.0 | flops 1.645e10 | 0.873 | 1.8e-15 |
| decapentaene, stacks | dgemm, 1 thread(s) | 0.0 | 0.0 | 0.0 | flops 4.685e10 | 0.963 | 2.7e-15 |
| decapentaene, rotation | dgemm, 6 thread(s) | 0.0 | 0.0 | 0.0 | flops 1.562e10 | 0.114 | 7.1e-16 |
| decapentaene, densities' host part | dgemm, 6 thread(s) | 0.0 | 0.0 | 0.0 | flops 1.645e10 | 0.171 | 1.8e-15 |
| decapentaene, stacks | dgemm, 6 thread(s) | 0.0 | 0.0 | 0.0 | flops 4.685e10 | 0.180 | 2.2e-15 |
| decapentaene, rotation | GPU, 4 batch(es), B, Γ3_rel held | 595.7 | 188.2 | 74.5 | flops 3.373e10, bytes up 320000, bytes down 1.569e8, launches 984 | 0.149 | 7.1e-16 |
| decapentaene, densities' host part | GPU, 4 batch(es), B, Γ3_rel held | 595.7 | 188.2 | 74.5 | flops 3.966e10, bytes up 1280000, bytes down 4.693e8, launches 1000 | 0.235 | 3.4e-15 |
| decapentaene, stacks | GPU, 4 batch(es), B, Γ3_rel held | 595.7 | 188.2 | 74.5 | flops 4.685e10, bytes up 3.126e8, bytes down 640000, launches 12 | 0.246 | 3.3e-15 |
| decapentaene, rotation | GPU, 16 batch(es), all streamed | 0.0 | 85.7 | 18.6 | flops 3.373e10, bytes up 3.126e8, bytes down 1.569e8, launches 3840 | 0.196 | 7.1e-16 |
| decapentaene, densities' host part | GPU, 16 batch(es), all streamed | 0.0 | 85.7 | 18.6 | flops 3.966e10, bytes up 3.136e8, bytes down 4.693e8, launches 3904 | 0.289 | 4.2e-15 |
| decapentaene, stacks | GPU, 16 batch(es), all streamed | 0.0 | 85.7 | 18.6 | flops 4.685e10, bytes up 9.373e8, bytes down 640000, launches 48 | 0.310 | 2.7e-15 |

Water's sizes, with one frozen orbital and with none, in one, three and
eight batches of unequal width, held and streamed, are the same run's check:
the largest error was 7.5e-16.

Where the GPU's seconds go, the three products together:

| | Host copies | Transfers | The card's work |
|---|---|---|---|
| Benzene, 1 batch, held | 0.014 | 0.013 | 0.051 |
| Benzene, 18 batches, streamed | 0.031 | 0.032 | 0.070 |
| Decapentaene, 4 batches, held | 0.079 | 0.071 | 0.479 |
| Decapentaene, 16 batches, streamed | 0.162 | 0.166 | 0.468 |

## Over the whole Hessian

Benzene's 39 perturbations, scaled by count from the table, not run:

| | `rotation` | Densities' host part | `stacks` | Together |
|---|---|---|---|---|
| Today | 39.4 s | 40.1 s | 58.9 s | 138.3 s |
| Today's loops, 6 threads | 7.3 s | 7.6 s | 11.1 s | 26.0 s |
| dgemm, 1 thread | 2.6 s | 4.1 s | 4.6 s | 11.3 s |
| dgemm, 6 threads | 0.6 s | 1.0 s | 0.9 s | 2.6 s |
| RTX 3080, 1 batch, held | 0.7 s | 1.2 s | 1.1 s | 3.0 s |
| RTX 3080, 18 batches, streamed | 1.4 s | 2.1 s | 1.8 s | 5.2 s |

[`baseline.md`](baseline.md) has 37.9 s for `rotation` and 58.2 s for
`stacks` in the real run, so the seeded inputs time the same work. It does
not split the densities' 110.0 s. The six-thread dgemm would take about
136 s off that run's 1208.7 s, 11 %.

## Which conclusion holds on which card

- **RTX 3080** (fp64 at 1/64 of fp32): six host threads win at both sizes,
  0.066 s against 0.078 s and 0.47 s against 0.63 s. The card's own work is
  most of its time.
- **A card with fp64 at 1/2** (A100, H100, GH200): an estimate, not a
  measurement, at 5 TFLOP/s, 20 GB/s each way, 10 µs a launch and this
  host's copies. Benzene takes about 0.03 s a perturbation and decapentaene
  0.17 s, so the card wins by 2 to 3 times over six of this host's threads.
  Flops are then under a sixth of it; transfers, launches and host copies are the
  rest.
- **Either way the choice is worth little.** After the dgemm the three are
  0.2 % of benzene's run here. On the A100 of `docs/measured/ccsd_hessian.md`
  they are 194.6 s of 496 s; at this host's one-thread ratio, 12, they would
  be about 16 s, and a few seconds threaded.
- The lever moves no fp64 work off the card and no bytes: the host variant
  adds no device memory and no transfer.

The GPU path would gain more if its ends stayed on the card: the first-order
rows come down only for the sigma's ξ and the density phases to send them up
again. That changes `fb-cc`'s signatures, and was not tried.

## Recommendation

Port the host dgemm, threaded on the step's host pool. Keep the GPU path for
a host with few threads beside a fast card.

The port must settle where the dgemm comes from: no workspace crate links a
host BLAS. This one is `matrixmultiply` 0.3.11 (MIT or Apache-2.0, pure
Rust, AVX2 and FMA found at run time), whose call is `unsafe`, so its wrapper
belongs in a crate that may hold `unsafe`. Threading today's loops alone
needs no dependency and leaves 26 s.

## What is copied

`today.rs` is `transform`, `rotate`, `product`, `first_order`, `unpack` and
`pack` of `steps/src/steps/ccsd/hessian/amplitudes/host.rs`, and the bodies
of `body/stages.rs`'s `rotation` and `rows.rs`'s `stacks`, at 11aa352a9.
HIP was not run.

```bash
(cd experimental/hessian_levers && cargo build --locked --release --bin ccsd_products)
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/hessian_levers/target/release/ccsd_products [--threads <n>]'
experimental/hessian_levers/target/release/ccsd_products --host-only   # no card's work
```
