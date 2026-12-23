# The bars' drain as a device add: Srsi and Sijrs (#5417)

Written from one run of `src/bin/scatter.rs both` (`README.md`, "Running
the drain prototype"), on one H100 PCIe (x86), CUDA, under the card's lock,
the release binary. The drains are regenerated at seeded random inputs of the
walks' shapes, not captured (`README.md`, "How the drains are made"). Seconds
are summed over a class's drains, by the host's clock.

## The verdict

**The device add takes the two classes' drains from 9.34 s to 0.27 s of host-blocked time at L-RSB's shapes on this card**, with no download left:

| Class, L-RSB | Before: scatter | Before: drain's download and wait | Before | After: the add (enqueue + device) | After: download and wait | Saved |
|---|---|---|---|---|---|---|
| Srsi | 4.949 | 0.772 | 5.721 | 0.091 | 0 | 5.630 |
| Sijrs | 3.103 | 0.517 | 3.620 | 0.174 | 0 | 3.446 |
| **both** | 8.052 | 1.289 | **9.341** | **0.265** | 0 | **9.076** |

"After" syncs after each drain to time the add; a stream-ordered walk waits
on none of them, so its host cost is the enqueue alone (0.013 s for both), and
the add's device time (0.253 s) queues on the stream beside the walk's gemms.
Λ's device rows equal the host path's bitwise, every element at both frames:
the bar of 1e-10 of Λ's largest element holds at a ratio of 0.

Owed by a port and not timed here: Λ's rows come down once after the walks,
rather than a slot at each drain. At L-RSB those are Λ's core rows,
`n_core n_mo n_aux` a seed, 2.66 GiB at three seeds. That is 7 % of Srsi's
38.54 GiB of drains, at the drains' own 50 GiB/s about 0.05 s, plus one
contiguous host add.

Acceptance:

- the device Λ equal to the host path's within 1e-10 of Λ's largest element, in one process: max |device − host| 0 at both frames, 0 of 356 614 740 (L-RSB) and 18 153 600 (decapentaene) elements differ bitwise: pass
- the two classes' scatter and drain-wait seconds, before and after, at L-RSB's shapes: the table above
- `devtools/cross-backend-check.sh` over a new `.cu`: none written. The add is the existing `GpuResources::gemm_strided_batched`

## The add

One `gemm_strided_batched` a drain, alpha and beta 1, B an identity:

- **B_vc's slot (Srsi).** B_vc's `(r, i)` lies at B_cv's `(i, r)` in Λ. For a
  core index i, the run's r are `n_aux` apart in Λ's row i, a contiguous
  `n_aux × run` block. In the slot they are columns `n_core n_aux` apart.
  So it is a batch of `n_core` products, `m = n_aux`, `n = k = run`,
  `B = I_run`, the slot's leading dimension `n_core n_aux` and its stride
  `n_aux`, C's stride a row of Λ, `n_mo n_aux`. That is the walk's own form
  for a swapped target (`integrals.rs`'s `reverse`).
- **B_cv's slot (Sijrs).** Each of the run's rows is one contiguous
  `n_virt n_aux` column, onto Λ's row at the virtual corner. So it is a batch
  of `run` products, `m = n_virt n_aux`, `n = k = 1`, `B = [1]`, which the
  wrapper runs as gemvs (its batches of 32 or fewer columns).

A product by 1 and the adds of the identity's zeros are exact, so each
element gets one rounded add, the host loop's. B_cv's gemvs reach about
0.49 TB/s of the card's HBM against B_vc's gemm's 1.5 TB/s (both counted as
the slot read once and Λ's rows read and written once).

## L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT

The frame has 2578 aux, 87 core, 12 active and 431 virtual orbitals. Λ's core
rows are 118 871 580 doubles a seed (0.89 GiB), three seeds. A seed's bar slot
is 5 591 682 doubles (2169 columns), so a drain is 24 rows of B_vc
(5 382 864 doubles) or 5 of B_cv (5 555 590 doubles).

Card: H100 PCIe (x86). One run.

| Class | Drains | GiB drained | Before: download and wait | Before: host scatter | Before: sum | After: enqueue | After: sync (the add's device time) | After: sum | After: download and wait |
|---|---|---|---|---|---|---|---|---|---|
| Srsi (B_vc's slot) | 963 | 38.54 | 0.772 | 4.949 | 5.721 | 0.008 | 0.083 | 0.091 | 0 (none) |
| Sijrs (B_cv's slot) | 648 | 25.93 | 0.517 | 3.103 | 3.620 | 0.005 | 0.170 | 0.174 | 0 (none) |

The check: max |device − host| 0, Λ's largest element 15.32, ratio 0 against
the bar 1e-10: pass; 0 of 356 614 740 elements differ bitwise.

## Decapentaene π SA(2)-CAS(10,10), cc-pVDZ / cc-pVDZ-JKFIT

The frame has 976 aux, 31 core, 10 active and 159 virtual orbitals. Λ's core
rows are 6 051 200 doubles a seed (0.05 GiB), three seeds. A seed's bar slot is
1 603 568 doubles (1643 columns, B_cv whole across three seeds), so a drain is
53 rows of B_vc (B_vc whole) or 10 of B_cv.

Card: H100 PCIe (x86). One run.

| Class | Drains | GiB drained | Before: download and wait | Before: host scatter | Before: sum | After: enqueue | After: sync (the add's device time) | After: sum | After: download and wait |
|---|---|---|---|---|---|---|---|---|---|
| Srsi (B_vc's slot) | 34 | 0.41 | 0.009 | 0.058 | 0.067 | 0.000 | 0.001 | 0.002 | 0 (none) |
| Sijrs (B_cv's slot) | 12 | 0.11 | 0.003 | 0.013 | 0.016 | 0.000 | 0.001 | 0.001 | 0 (none) |

The check: max |device − host| 0, Λ's largest element 2.807, ratio 0 against
the bar 1e-10: pass; 0 of 18 153 600 elements differ bitwise.

## Against `walks.md`

`walks.md`'s rows are a GH200's, so they are not this card's: Srsi's scatter
6.214 s and its drains' download and waits 0.825 s, Sijrs' 4.354 s and
0.516 s. Here the same drain counts at the same slot shapes take 4.949 s and
0.772 s, and 3.103 s and 0.517 s. The host loop is the walk's own, so the gap
is the two hosts' memory, not a different drain.
