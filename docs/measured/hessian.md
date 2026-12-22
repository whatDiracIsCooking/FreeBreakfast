# The DF-RHF Hessian: what was measured

The measurements of the DF-RHF Hessian, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as [`hessian.md`](../hessian.md) carried it on
2026-12-22 at 69e39023f, its card, commit and its run's date named in
it where the page named them.

## The kept exchange's gly5 row

**The step's gly5 row** (#4501), one run each on the RTX 3080 (CUDA, one
card, under its lock, back to back in one release build at revision
ead12978), `[scf]` with `[hessian]`, the SCF loaded, `[scf.response]
tolerance = 1e-6` and `explicit_orbital_hessian = false`, so the CPHF's
114 coordinates and the dipole's three columns in one block:

| `[scf.response]` | Outer sweeps | Exact fp64 product-columns | Inner fp32 product-columns | Largest true residual | `cphf` (s) |
|---|---|---|---|---|---|
| `kept_pair_threshold` absent (the store's fp64 solve) | 16 | — | 0 | 9.90e-7 | 201.0 |
| `kept_pair_threshold = 1e-4` | 4 | 469 | 1715 | 9.75e-7 | 63.2 |

So 3.2× faster on this card, as the harness's 191.5 s against 62.2 s
(`experimental/optimize_nuclear_hessian/README.md`, "Inner-outer"); the
kept exchange keeps 2125 of 3240 pairs, the harness's count, and the
localization and the blocks' build, outside the `response` scope, add
about 8 s of the step's 89 s (the harness's 7.5 s).

## The kernels

Both ladders are emitted in the low-stack forms `tools/emit/lowstack.py`
picks, and their compile times were measured with
`devtools/kernel-compile-watchdog.sh` before the classes were committed:
`ssd2eri3`'s 70 in 565 s on CUDA, the slowest 15.7 s; `ssxeri3`'s in
194 s on HIP. At g and l = 8 (#2385), all 405 units of the three
families at six jobs on CUDA: `ssd2eri3`'s 135 in 1,461 s, the slowest
`⟨4,4,8⟩` at 22.3 s; `ssgeri3`'s in 447 s and `ssxeri3`'s in 389 s. Each
`.cu` went through `devtools/cross-backend-check.sh`.

**Stack at f**, read off the built library (sm_86): every (ff|lP) class
of `ssd2eri3` holds its stack within `lowstack.py`'s 8,192 B target in
its spanning-windows form (3,008 to 5,104 B, with 15 to 21 KB of shared
memory). Six (d·|·) classes over the target in their compact form
reached 12,496 B at (df|d), the size of `ssgeri3⟨3,3,6⟩`'s 11,920 B.
Since #2541 the per-item classes with `la ≥ 1` or `lb = 0` hold both the
per-item form and the record pair a lane ("Deep contractions"), 1.3 to
1.9 times the stack: twenty classes of (pp|·), (pd|·), (pf|·), (dd|·)
and (df|·) are over the target, up to 16,816 B at (df|d), the family's
largest (the spanning `⟨4,4,8⟩` holds 16,208 B). The kernel stack is not
budgeted, and the device margin absorbs it ([`memory.md`](../memory.md),
"Caps and margins"): 16,816 B is under the 41,120 B a thread below, and
under `ssgeri3⟨4,4,8⟩`'s 24,496 B.
The several-density `ssd2eri3_d6` (#2840, the cubic's first-order
explicit passes, [`cubic.md`](../cubic.md), "The passes") takes each class's
form with six densities' blocks, weights and 45 accumulators each: its
largest is `⟨4,4,4⟩`'s 21,312 B (`⟨4,4,8⟩` 20,240 B, `⟨2,3,1⟩` 20,128 B),
under the same bar and under `ssd3eri3⟨3,4,7⟩`'s 39,008 B, the library's
largest.

**Stack at g** (#2384), the top classes at g orbitals and aux l = 8,
measured before #2385 emits the ladder: each emitted at FelizJueves
f328749 in the form `lowstack.py` now picks for it, compiled alone under
`devtools/kernel-compile-watchdog.sh` with the kernel library's own
compile line, its sm_86 stack read off the object device-linked alone
(the f classes read the same way give the library's 11,920, 11,280 and
5,104 B), its gfx1200 scratch off the code object's private segment.

| Class | Form | sm_86 stack | × 104,448 | gfx1200 scratch | Compile, CUDA / HIP |
|---|---|---|---|---|---|
| `ssgeri3⟨3,4,8⟩` | compact | 18,744 B | 1.96 GB | 17,520 B | 7.6 / 5.6 s |
| `ssgeri3⟨4,4,7⟩` | compact | 22,256 B | 2.32 GB | 19,200 B | 6.5 / 5.6 s |
| `ssgeri3⟨4,4,8⟩` | compact | 24,496 B | 2.56 GB | 21,392 B | 7.1 / 6.6 s |
| `ssxeri3⟨3,4,8⟩` | compact | 17,896 B | 1.87 GB | 16,768 B | 4.5 / 7.3 s |
| `ssxeri3⟨4,4,7⟩` | compact | 21,120 B | 2.21 GB | 18,256 B | 5.3 / 5.6 s |
| `ssxeri3⟨4,4,8⟩` | compact | 23,536 B | 2.46 GB | 20,640 B | 6.0 / 6.7 s |
| `ssd2eri3⟨3,4,8⟩` | spanning | 12,544 B | 1.31 GB | 8,256 B | 19.7 / 14.6 s |
| `ssd2eri3⟨4,4,7⟩` | spanning | 13,008 B | 1.36 GB | 9,248 B | 22.4 / 15.0 s |
| `ssd2eri3⟨4,4,8⟩` | spanning | 16,208 B | 1.69 GB | 9,424 B | 22.3 / 18.6 s |

Every one is over the 8,192 B target in every form FelizJueves offers
(the low-stack `ssgeri3⟨4,4,8⟩` 28,832 B, the compact `ssd2eri3⟨4,4,8⟩`
40,736 B, its warp-shared tower 16,272 B), and compiles in seconds.
The bar is the RTX 3080's: CUDA holds one stack a context, sized for the
largest kernel run times its 104,448 resident threads, and the 4 GiB
device margin is 41,120 B a thread. A (gg|8) run already launches the
energy's `ssperi3⟨4,4,8⟩`, 18,792 B (1.96 GB) since it accumulates
(#2537; 19,152 B before). Every class above fits
under it, the largest, `ssgeri3⟨4,4,8⟩`, with 1.74 GB to spare. The
margin's floor was 2 GiB, 20,560 B a thread, when these were read, and
`ssgeri3` and `ssxeri3` at ⟨4,4,7⟩ and ⟨4,4,8⟩ passed it by up to
0.41 GB in every form FelizJueves has (FelizJueves#779); the floor was
raised to 4 GiB for them (#2473). The spanning windows hold 31 to
38 KB of shared memory a warp at these classes.

**The g ladder** (#2385): every class the ladder adds, `lb = 4` or
`lP` = 7 or 8, 65 a family, emitted at FelizJueves f328749 in every
form FelizJueves offers and read off as the table above was. A class
within the 8,192 B target in its default form keeps it; every other
takes its lowest-stack form, which `lowstack.py` lists: compact for 40
classes of `ssgeri3` and the same 40 of `ssxeri3`, the spanning windows
for every class of `ssd2eri3` but ⟨0,0,7⟩, ⟨0,0,8⟩, ⟨0,1,7⟩ and
⟨0,1,8⟩ and, since the timings below (#2481, #2689), but ⟨2,4,4⟩,
⟨2,4,5⟩, ⟨2,4,6⟩, ⟨3,4,5⟩ and ⟨4,4,4⟩, in the warp-shared tower. The default, per-item `ssd2eri3⟨4,4,7⟩` and `⟨4,4,8⟩`, 41,392
and 45,408 B, would pass the 41,120 B bar; in the spanning windows they
hold 13,008 and 16,208 B, with 8.7 to 37.7 KB of shared memory a warp
over the family's new classes. The largest stack of the three families
is `ssgeri3⟨4,4,8⟩`'s, 24,496 B; the built library (`cuobjdump
--dump-resource-usage`) gives the same numbers, and its largest stays
the conventional ERI's `sxeri⟨4,4,4,4⟩`, 30,976 B, under the bar.

Only stack picked the spanning windows over the warp-shared tower here.
**The two timed at g** (#2481): four `ssd2eri3` classes, each in both
forms, on the RTX 3080 (CUDA) and the gfx1200 (RX 9060 XT, HIP), in two
systems in cc-pVTZ / cc-pVTZ-acCD-6-6: the skew ZnH₂ of the kernel's own
test (`integrals/gpu/tests/device/three_center_hessian.rs`) and a Zn₄
tetrahedron, Zn–Zn 2.66 Å. One launch a class over all its cells, cut as
the steps cut them, at a random Γ; the median of 5 launches after one
warm-up, wall time to the stream's sync, one run of each form, holding
the card. The rule is `lowstack.py`'s SHARED one at f, over two cards:
the tower is taken only where it was at most 1.01× the spanning windows'
time on both cards in both systems.

| Class | Cells, ZnH₂ / Zn₄ | 3080 ZnH₂, ms | 3080 Zn₄, ms | gfx1200 ZnH₂, ms | gfx1200 Zn₄, ms | Stack / shared a warp, sm_86, spanning → tower | Form |
|---|---|---|---|---|---|---|---|
| `⟨2,4,4⟩` | 2,924 / 5,632 | 1,033 → 897 (0.87×) | 58,375 → 52,532 (0.90×) | 1,673 → 1,232 (0.74×) | 93,476 → 73,046 (0.78×) | 3,800 / 17,360 → 7,848 / 8,680 B | tower |
| `⟨3,4,6⟩` | 200 / 5,120 | 127 → 136 (1.08×) | 7,951 → 4,689 (0.59×) | 237 → 172 (0.73×) | 12,726 → 8,914 (0.70×) | 6,544 / 26,160 → 11,040 / 13,080 B | spanning |
| `⟨4,4,4⟩` | 343 / 3,080 | 270 → 175 (0.65×) | 9,404 → 6,305 (0.67×) | 456 → 287 (0.63×) | 16,414 → 10,108 (0.62×) | 6,048 / 27,344 → 12,528 / 13,672 B | tower |
| `⟨4,4,8⟩` | 1 / 40 | 237 → 258 (1.09×) | 256 → 278 (1.09×) | 200 → 194 (0.97×) | 234 → 225 (0.96×) | 16,208 / 37,744 → 16,272 / 18,872 B | spanning |

⟨2,4,4⟩ and ⟨4,4,4⟩ take the tower (`lowstack.py`'s
`_G_D2ERI3_SHARED`), at more stack by decision, for the speed, both under
the family's largest, the per-item (df|d)'s 16,816 B. ⟨4,4,8⟩ is slower
in it on the 3080 in both systems. ⟨3,4,6⟩ is too, by 8 %, in ZnH₂ alone,
whose 200 cells are not one wave of the 3080, and 0.59–0.73× everywhere
else; by the rule it stays in the spanning windows.

**Their neighbours** (#2689): ⟨2,4,5–8⟩, ⟨3,4,5–7⟩ and ⟨4,4,5–7⟩,
timed the same way and by the same rule, ⟨3,4,6⟩ again beside them, in
one process a card and form: ZnH₂ first, the median of 3 launches after
one warm-up, then Zn₄, one launch a class, its kernels already loaded.
⟨3,4,6⟩ repeats #2481's numbers within 2 %.

| Class | Cells, ZnH₂ / Zn₄ | 3080 ZnH₂, ms | 3080 Zn₄, ms | gfx1200 ZnH₂, ms | gfx1200 Zn₄, ms | Stack / shared a warp, sm_86, spanning → tower | Form |
|---|---|---|---|---|---|---|---|
| `⟨2,4,5⟩` | 2,720 / 4,096 | 647 → 527 (0.81×) | 38,592 → 32,297 (0.84×) | 1,154 → 842 (0.73×) | 68,157 → 50,333 (0.74×) | 4,480 / 19,040 → 8,160 / 9,520 B | tower |
| `⟨2,4,6⟩` | 1,700 / 3,840 | 360 → 279 (0.77×) | 18,934 → 15,706 (0.83×) | 561 → 416 (0.74×) | 29,180 → 26,283 (0.90×) | 5,016 / 20,960 → 8,656 / 10,480 B | tower |
| `⟨2,4,7⟩` | 136 / 3,072 | 52 → 55 (1.06×) | 2,031 → 1,441 (0.71×) | 70 → 47 (0.66×) | 3,576 → 2,484 (0.69×) | 6,144 / 23,136 → 8,896 / 11,568 B | spanning |
| `⟨2,4,8⟩` | 34 / 2,048 | 48 → 53 (1.11×) | 788 → 521 (0.66×) | 48 → 46 (0.97×) | 1,310 → 857 (0.65×) | 8,920 / 25,584 → 9,328 / 12,792 B | spanning |
| `⟨3,4,5⟩` | 640 / 3,072 | 277 → 231 (0.83×) | 14,888 → 11,628 (0.78×) | 440 → 316 (0.72×) | 25,557 → 20,132 (0.79×) | 5,456 / 23,984 → 10,768 / 11,992 B | tower |
| `⟨3,4,6⟩` | 200 / 5,120 | 127 → 138 (1.09×) | 7,965 → 4,689 (0.59×) | 237 → 175 (0.74×) | 12,748 → 8,925 (0.70×) | 6,544 / 26,160 → 11,040 / 13,080 B | spanning |
| `⟨3,4,7⟩` | 16 / 1,024 | 99 → 104 (1.05×) | 911 → 577 (0.63×) | 76 → 79 (1.04×) | 1,634 → 943 (0.58×) | 9,008 / 28,608 → 11,200 / 14,304 B | spanning |
| `⟨4,4,5⟩` | 160 / 2,240 | 192 → 216 (1.12×) | 6,229 → 4,168 (0.67×) | 303 → 253 (0.83×) | 10,485 → 7,489 (0.71×) | 7,104 / 29,520 → 12,800 / 14,760 B | spanning |
| `⟨4,4,6⟩` | 50 / 2,000 | 170 → 179 (1.05×) | 2,624 → 1,700 (0.65×) | 146 → 155 (1.06×) | 4,646 → 3,360 (0.72×) | 9,472 / 31,968 → 13,072 / 15,984 B | spanning |
| `⟨4,4,7⟩` | 4 / 160 | 195 → 214 (1.10×) | 501 → 358 (0.72×) | 162 → 163 (1.01×) | 694 → 450 (0.65×) | 13,008 / 34,704 → 14,608 / 17,352 B | spanning |

⟨2,4,5⟩, ⟨2,4,6⟩ and ⟨3,4,5⟩ take the tower, 0.72–0.90× in every
measurement, at more stack by decision, for the speed (8,160, 8,656 and
10,768 B, under the per-item (df|d)'s 16,816 B). The other seven are
0.58–0.83× in Zn₄ on both cards but 1.05–1.12× on the 3080 in ZnH₂,
where each has 200 cells or fewer, and stay in the spanning windows. The
tower wins once a class has enough deep cells, but no cell count alone
parts the outcomes: ⟨4,4,7⟩ is 0.72× at Zn₄'s 160 cells and ⟨3,4,6⟩
1.09× at ZnH₂'s 200, and ⟨4,4,5⟩ at ZnH₂'s 160 is 1.12× on the 3080 and
0.83× on the gfx1200. So the form stays one a class, chosen by the rule.
Every untimed class keeps the form stack picked.

| New classes | Form | sm_86 stack, B, by `lP` |
|---|---|---|
| `ssgeri3⟨0,0,lP⟩`, lP = 7–8 | default | 2,864, 3,792 |
| `ssgeri3⟨0,1,lP⟩`, lP = 7–8 | default | 3,984, 5,008 |
| `ssgeri3⟨0,2,lP⟩`, lP = 7–8 | default | 5,072, 6,112 |
| `ssgeri3⟨0,3,lP⟩`, lP = 7–8 | default | 6,304, 7,456 |
| `ssgeri3⟨0,4,lP⟩`, lP = 8 | compact | 8,672 |
| `ssgeri3⟨0,4,lP⟩`, lP = 0–7 | default | 3,488, 3,312, 3,728, 4,256, 4,992, 5,776, 6,720, 7,808 |
| `ssgeri3⟨1,1,lP⟩`, lP = 7–8 | default | 5,216, 6,256 |
| `ssgeri3⟨1,2,lP⟩`, lP = 7–8 | default | 6,656, 7,808 |
| `ssgeri3⟨1,3,lP⟩`, lP = 7–8 | compact | 7,360, 8,848 |
| `ssgeri3⟨1,4,lP⟩`, lP = 5–8 | compact | 7,008, 8,096, 9,360, 10,912 |
| `ssgeri3⟨1,4,lP⟩`, lP = 0–4 | default | 4,784, 5,728, 6,192, 6,816, 7,664 |
| `ssgeri3⟨2,2,lP⟩`, lP = 7–8 | compact | 7,504, 8,976 |
| `ssgeri3⟨2,3,lP⟩`, lP = 7–8 | compact | 9,840, 11,344 |
| `ssgeri3⟨2,4,lP⟩`, lP = 0–8 | compact | 6,768, 7,168, 7,712, 8,480, 9,264, 10,368, 11,552, 12,928, 14,624 |
| `ssgeri3⟨3,3,lP⟩`, lP = 7–8 | compact | 13,312, 15,040 |
| `ssgeri3⟨3,4,lP⟩`, lP = 0–8 | compact | 9,632, 10,912, 11,328, 12,416, 12,408, 14,624, 15,744, 17,280, 18,744 |
| `ssgeri3⟨4,4,lP⟩`, lP = 0–8 | compact | 14,560, 15,280, 15,600, 16,608, 17,616, 19,152, 20,608, 22,256, 24,496 |
| `ssxeri3⟨0,0,lP⟩`, lP = 7–8 | default | 2,864, 3,712 |
| `ssxeri3⟨0,1,lP⟩`, lP = 7–8 | default | 3,952, 4,896 |
| `ssxeri3⟨0,2,lP⟩`, lP = 7–8 | default | 4,944, 6,048 |
| `ssxeri3⟨0,3,lP⟩`, lP = 7–8 | default | 6,240, 7,376 |
| `ssxeri3⟨0,4,lP⟩`, lP = 8 | compact | 8,096 |
| `ssxeri3⟨0,4,lP⟩`, lP = 0–7 | default | 2,464, 3,232, 3,648, 4,224, 4,896, 5,680, 6,624, 7,712 |
| `ssxeri3⟨1,1,lP⟩`, lP = 7–8 | default | 5,072, 6,160 |
| `ssxeri3⟨1,2,lP⟩`, lP = 7–8 | default | 6,528, 7,664 |
| `ssxeri3⟨1,3,lP⟩`, lP = 7–8 | compact | 7,136, 8,384 |
| `ssxeri3⟨1,4,lP⟩`, lP = 5–8 | compact | 6,672, 7,744, 8,928, 10,512 |
| `ssxeri3⟨1,4,lP⟩`, lP = 0–4 | default | 4,256, 5,328, 5,824, 6,416, 7,360 |
| `ssxeri3⟨2,2,lP⟩`, lP = 7–8 | compact | 7,232, 8,480 |
| `ssxeri3⟨2,3,lP⟩`, lP = 7–8 | compact | 9,312, 10,896 |
| `ssxeri3⟨2,4,lP⟩`, lP = 0–8 | compact | 6,160, 6,640, 7,216, 7,872, 8,752, 9,776, 10,976, 12,304, 14,000 |
| `ssxeri3⟨3,3,lP⟩`, lP = 7–8 | compact | 12,672, 14,368 |
| `ssxeri3⟨3,4,lP⟩`, lP = 0–8 | compact | 8,840, 10,224, 10,928, 11,664, 11,784, 13,808, 15,248, 16,720, 17,896 |
| `ssxeri3⟨4,4,lP⟩`, lP = 0–8 | compact | 13,888, 14,336, 14,880, 15,984, 16,960, 18,096, 19,504, 21,120, 23,536 |
| `ssd2eri3⟨0,0,lP⟩`, lP = 7–8 | default | 3,424, 4,432 |
| `ssd2eri3⟨0,1,lP⟩`, lP = 7–8 | default | 6,336, 7,520 |
| `ssd2eri3⟨0,2,lP⟩`, lP = 7–8 | spanning | 2,624, 3,192 |
| `ssd2eri3⟨0,3,lP⟩`, lP = 7–8 | spanning | 3,184, 4,000 |
| `ssd2eri3⟨0,4,lP⟩`, lP = 0–8 | spanning | 2,816, 2,640, 2,880, 3,200, 3,632, 4,016, 4,352, 5,280, 5,952 |
| `ssd2eri3⟨1,1,lP⟩`, lP = 7–8 | spanning | 2,768, 3,304 |
| `ssd2eri3⟨1,2,lP⟩`, lP = 7–8 | spanning | 3,360, 4,128 |
| `ssd2eri3⟨1,3,lP⟩`, lP = 7–8 | spanning | 4,048, 4,736 |
| `ssd2eri3⟨1,4,lP⟩`, lP = 0–8 | spanning | 2,400, 2,512, 2,624, 2,816, 3,072, 3,472, 4,128, 4,784, 5,984 |
| `ssd2eri3⟨2,2,lP⟩`, lP = 7–8 | spanning | 4,064, 4,720 |
| `ssd2eri3⟨2,3,lP⟩`, lP = 7–8 | spanning | 4,832, 5,984 |
| `ssd2eri3⟨2,4,lP⟩`, lP = 0–3, 7–8 | spanning | 3,032, 3,168, 3,192, 3,472, 6,144, 8,920 |
| `ssd2eri3⟨2,4,lP⟩`, lP = 4–6 | warp-shared | 7,848, 8,160, 8,656 |
| `ssd2eri3⟨3,3,lP⟩`, lP = 7–8 | spanning | 6,160, 8,928 |
| `ssd2eri3⟨3,4,lP⟩`, lP = 0–4, 6–8 | spanning | 3,776, 3,904, 4,048, 4,352, 4,928, 6,544, 9,008, 12,544 |
| `ssd2eri3⟨3,4,lP⟩`, lP = 5 | warp-shared | 10,768 |
| `ssd2eri3⟨4,4,lP⟩`, lP = 0–3, 5–8 | spanning | 4,608, 4,816, 5,008, 5,568, 7,104, 9,472, 13,008, 16,208 |
| `ssd2eri3⟨4,4,lP⟩`, lP = 4 | warp-shared | 12,528 |

## Deep contractions

A probe (#2527), not a decision: what one thread or one warp a cell
costs when a cell's contractions are deep, for the three derivative
families. The energy's `ssperi3`, the conventional ERI, the families'
writes and the split's rule are [`gpu_layer.md`](../gpu_layer.md), "Deep
contractions", which is where the recommendation is.

A cell is one shell pair against one aux shell, and its kernel loops
over the pair's primitive pairs (its bra records) and the aux shell's
primitives (its aux records). Zn's cc-pVDZ s shells are a general
contraction of 20 primitives, so a Zn s–s pair has 400 bra records, and
an acCD aux shell on Zn contracts up to 33 primitives. A JKFIT aux shell
has one, and a carbon s–s pair 81. `ssgeri3` and `ssxeri3` give a cell to
one thread in blocks of four warps; `ssd2eri3` gives it to one warp, a
block a cell.

The probe is `integrals/gpu/tests/device/deep_contractions.rs` (`#[ignore]`d,
run by hand): one launch a class `⟨la, lb, lP⟩`, every shell pair
unscreened, a random Γ, each launch timed alone from its cells' upload to
its end, in release on the RTX 3080 (sm_86, 68 SMs, driver 580.126.20)
under the card lock with no other process on the card, 2026-12-04, at
d0237faf. `ssxeri3` is launched one aux atom's block at a time, as
`jk_derivative.rs` does. Three systems: ZnH₂ (`tests/data/znh2.xyz`) in
cc-pVDZ / cc-pVDZ-acCD-6-6, 53 AOs, 347 aux functions; Zn(gly)₂
(`integrals/gpu/tests/data/zn_gly2.xyz`, 19 atoms) in the same sets,
223 AOs, 1,227 aux functions; and gly5 in cc-pVDZ / cc-pVDZ-JKFIT, 379
AOs, 1,861 aux functions, the control.

A sub-cell is a sub-range of a cell's bra records and of its aux records.
Four splits: **whole**, the launch as the code makes it; **aux**, one aux
record a sub-cell; **aux+bra**, one aux and one bra record a sub-cell;
and **budget**, each cell cut into sub-cells of at most
`W = ⌈Σ_cells n_bra n_aux / T⌉` record products, the aux range first,
then the bra range, with `T` 100,000 cells for a thread-a-cell family
and 3,125 for `ssd2eri3` (the same ~100k threads). Only a cell heavier
than `W` is cut, so a launch of many shallow cells, gly5's, stays whole,
and in a launch of many cells only its deep ones are cut.

**The passes**, every launch of the family summed:

| Family | System | Launches | Whole | Budget | Budget against whole |
|---|---|---|---|---|---|
| `ssgeri3` | ZnH₂ | 70 | 151.6 s | 2.04 s | 6.3e-13 |
| `ssgeri3` | Zn(gly)₂ | 70 | 158.6 s, 162.2 s | 10.8 s, 10.4 s | 6.8e-13 |
| `ssgeri3` | gly5 | 24 | 1.51 s | 1.48 s | 7.1e-15 |
| `ssxeri3` | ZnH₂ | 130 | 203.8 s | 1.98 s | time only |
| `ssxeri3` | Zn(gly)₂ | 810 | 484.6 s | 15.4 s | time only |
| `ssxeri3` | gly5 | 810 | 5.77 s | 2.96 s | time only |
| `ssd2eri3` | ZnH₂ | 70 | 80.4 s | 25.5 s | 2.3e-10 |
| `ssd2eri3` | Zn(gly)₂ | 70 | 206.7 s | 154.5 s | 2.8e-11 |
| `ssd2eri3` | gly5 | 24 | 18.2 s | 18.3 s | 2.7e-15 |

The last column is the largest difference of G or H over its largest
element. The whole pass run twice differs by 1.2e-15 (`ssgeri3`) and
1.5e-13 (`ssd2eri3`) on ZnH₂; the aux split by 3.8e-12 and 2.1e-10,
H's largest element 3.2. The split reorders sums of large, cancelling
terms (Zn's tight primitives), which is what moves them: 7e-10
hartree/bohr² in H, under a hundredth of the 1e-7 finite-difference bar.
`ssxeri3`'s rows are time only: it zeroed its cell's block and stored
into it ([`gpu_layer.md`](../gpu_layer.md), "Deep contractions"), so its
split's result was wrong. Since #2535 it adds into X and the caller
zeroes it, and `jk_derivative.rs`'s `derivative_block` splits its
launches by the budget's rule at `FB_THREE_CENTER_DERIVATIVE_CELL_TARGET`
(100,000): the probe again with the atomics, at 487d9cdc and
FelizJueves b821b92, ZnH₂'s pass 174.7 s whole and 2.25 s under the
budget, gly5's 5.10 s and 2.94 s (no other process on the card; time
only, `integrals/gpu/tests/device/jk_derivative_device.rs` holding the values).

**The slowest launches**, ZnH₂ (cells, time):

| Launch | Whole | Aux | Aux+bra | Budget |
|---|---|---|---|---|
| `ssgeri3⟨2,2,4⟩` | 48, 9.52 s | 1,104, 0.50 s | 70,656, 0.060 s | 70,656, 0.063 s |
| `ssgeri3⟨2,2,3⟩` | 60, 8.88 s | 1,920, 0.34 s | 122,880, 0.068 s | 61,440, 0.069 s |
| `ssgeri3⟨1,2,4⟩` | 168, 7.76 s | 3,864, 0.37 s | 362,112, 0.10 s | 90,528, 0.11 s |
| `ssxeri3⟨2,2,4⟩`, Zn's block | 48, 13.6 s | 1,104, 0.59 s | 70,656, 0.048 s | 70,656, 0.048 s |
| `ssxeri3⟨2,2,3⟩`, Zn's block | 60, 12.0 s | 1,920, 0.37 s | 122,880, 0.052 s | 61,440, 0.055 s |
| `ssxeri3⟨1,2,4⟩`, Zn's block | 168, 10.6 s | 3,864, 0.45 s | 362,112, 0.10 s | 90,528, 0.11 s |
| `ssd2eri3⟨2,2,4⟩` | 48, 4.73 s | 1,104, 1.49 s | 70,656, 1.24 s | 3,312, 1.31 s |
| `ssd2eri3⟨2,2,3⟩` | 60, 4.27 s | 1,920, 1.54 s | 122,880, 1.43 s | 3,840, 1.48 s |
| `ssd2eri3⟨1,2,3⟩` | 210, 3.71 s | 6,720, 1.73 s | 629,760, 1.83 s | 4,920, 1.79 s |

Zn(gly)₂ (cells, time):

| Launch | Whole | Aux | Aux+bra | Budget |
|---|---|---|---|---|
| `ssgeri3⟨2,2,4⟩` | 1,638, 9.58 s | 17,654, 0.52 s | 131,726, 0.11 s | 66,358, 0.11 s |
| `ssgeri3⟨2,2,3⟩` | 2,730, 9.52 s | 36,400, 0.51 s | 271,600, 0.14 s | 97,050, 0.15 s |
| `ssxeri3⟨2,2,4⟩`, Zn's block | 728, 13.9 s | 16,744, 0.61 s | 124,936, 0.10 s | 62,688, 0.10 s |
| `ssxeri3⟨0,1,4⟩`, Zn's block, the budget's slowest | 13,728, 2.94 s | | | 176,720, 0.47 s |
| `ssd2eri3⟨1,1,2⟩` | 46,002, 13.6 s | 748,374, 13.1 s | not launched (19.9 M) | 46,212, 13.3 s |
| `ssgeri3⟨1,2,2⟩`, the budget's slowest | 35,178, 5.34 s | | | 150,956, 0.93 s |

gly5's slowest launches already have 10⁵ to 10⁶ cells of shallow
contractions (`ssgeri3⟨0,1,2⟩`, 795,497 cells, 0.13 s), which the budget
leaves whole; aux+bra would make 18 to 69 million and was not launched.

What the tables say, family by family:

- **`ssgeri3`** is starved by its cell count alone. Whole, the slowest
  ZnH₂ launch is 48 threads, under one block on a card of 68 SMs, each
  thread running 400 × 33 record products. Split to ~10⁵ sub-cells it
  runs 75 to 150 times faster, the whole pass 74 times (ZnH₂) and 15
  times (Zn(gly)₂), and gly5 is unchanged. Zn(gly)₂'s split pass is held
  by launches that mix a few Zn cells into many shallow ones
  (`⟨1,2,2⟩`, 0.93 s): the budget's `W` there is the launch's average,
  so a Zn cell's sub-cells are still the slowest threads. It adds into G atomically, so
  the split is exact up to the order of the sums.
- **`ssxeri3`** is starved the same way and gains the same (13.6 s to
  0.048 s; its passes 204 s to 2.0 s on ZnH₂ and 485 s to 15 s on
  Zn(gly)₂), and on gly5 too (5.8 s to 3.0 s: a block's launches are one
  aux atom's, few cells each). It is split since #2535: its cells add
  into slots the caller zeroes: ZnH₂'s budget pass 2.25 s with the
  atomics against 1.98 s timed with plain stores, one run each.
- **`ssd2eri3`** gains 3 times on ZnH₂ and 1.3 on Zn(gly)₂, and no
  more: every split of a ZnH₂ launch lands at 1.2 to 1.8 s, gly5's whole
  launches of 246,030 and 795,497 cells take the same 1.7 s, and
  Zn(gly)₂'s `⟨1,1,2⟩`, 46,002 cells with Zn's p shells in them, takes
  13.6 s whole, 13.3 s under the budget and 13.1 s at one aux record a
  sub-cell (748,374). Split, it is bound by the FP64 pipe, not by the
  cell count (below).

**`ssd2eri3`'s bound** (#2536). Nsight Compute on two budget-split ZnH₂
launches: `⟨2,2,4⟩` (the warp-shared tower), 3,312 blocks of one warp,
and `⟨1,2,3⟩` (the per-item form). Both hold 255 registers a thread, so
the register limit keeps 8 blocks an SM, 8 of its 48 warps (16.7%
theoretical, 16.3 and 16.4% achieved), under the 16-block limit, and
their FP64 pipe is 63.5% and 72.2% busy. On the RTX 3080's FP64 rate that
is the bound. Several cells a block cannot help: k warps a block fit
8 / k blocks. Nor can the lanes sharing the tables help much: only the
warp-shared classes (`⟨1,3,3..5⟩`, `⟨2,2,3..5⟩`, `⟨2,3,5⟩`) form a bra
record's tables on lane 0, and the per-item form, every other class, has
each lane form its own. The probe, every launch summed, whole / budget,
at 487d9cdc with FelizJueves at 7ad9720 for the variants (its later
commits do not change `d2eri3`'s text), under the card lock with no
other process on the card:

| Variant | ZnH₂ | gly5 |
|---|---|---|
| As emitted | 78.6 / 24.9 s | 18.2 / 18.2 s |
| Tables an axis a lane, the warp-shared classes | 78.1 / 24.9 s | 17.7 / 17.7 s |
| Every class the warp-shared tower, its slots up to its shared room | 89.7 / 42.6 s | 85.2 / 84.3 s |
| Every class the spanning windows | 81.3 / 26.7 s | 42.5 / 42.5 s |

The axis-a-lane tables are bitwise the per-item form and gain 5% at the
classes they touch (`⟨2,2,3⟩` 1.46 to 1.39 s, `⟨2,2,4⟩` 1.29 to 1.21 s
split), not shipped. The spanning windows gain 10 to 20% at ZnH₂'s
`⟨1,1,3⟩`, `⟨1,1,4⟩`, `⟨0,1,3⟩`, `⟨0,1,4⟩` and lose 1.1 to 6 times on
gly5. What is left is fewer FP64 instructions a cell or fewer registers
a thread (#2541, next).

**Fewer registers, fewer instructions** (#2541). The same probe, `ssd2eri3`
alone, every launch summed, whole / budget, on the RTX 3080 under the
card lock with no other process on the card, 2026-12-04, one run a
system. The caps and the probe's pair-a-lane prototype at 3ad1714d with
FelizJueves b33020d; the last row is the kernels as committed, at
7bc30e79 with FelizJueves a3c6184. The stack is the largest of the 135
units a thread, off the built library (sm_86).

| Variant | ZnH₂ | Zn(gly)₂ | gly5 | Registers | Largest stack |
|---|---|---|---|---|---|
| As emitted before | 80.3 / 25.7 s | 203.7 / 152.7 s | 17.8 / 17.7 s | 255 | 16,208 B |
| `-maxrregcount=192` | 84.5 / 26.6 s | 212.9 / 156.8 s | 18.1 / 18.3 s | 192 | 16,912 B |
| `-maxrregcount=168` | 92.7 / 26.8 s | 217.2 / 155.0 s | 18.0 / 18.1 s | 168 | 16,704 B |
| `-maxrregcount=128` | 95.3 / 29.2 s | 229.0 / 165.8 s | 19.1 / 19.2 s | 128 | 16,576 B |
| A pair a lane, every per-item class | 56.6 / 16.8 s | 134.6 / 93.3 s | 18.0 / 18.0 s | 255 | 16,816 B |
| A pair a lane, `la ≥ 1` or `lb = 0`, as committed | 59.3 / 17.9 s | 144.1 / 102.0 s | 17.3 / 17.3 s | 255 | 16,816 B |

- **The register cap loses at every cap on every system**, 1 to 14%
  split and up to 1.4 times whole. A cap of 192, 168 or 128 would hold
  10, 12 or 16 warps an SM against 8, but the kernel spills at 255
  already, so the cap buys the warps with local-memory traffic, and the
  FP64 pipe, 63 to 72% busy, cannot use them. The cap was a probe-only
  compile option on the `ssd2eri3` units and is not in the build.
- **The repeated FP64 work was the lever.** The per-item form gives a
  lane one item, (bra record, aux record, aux row q, bra row a), and
  every item forms its pair's bra tables, Hermite tower and aux tables
  again, up to 15 × 6 = 90 times a pair. In a cell of at least a warp's
  worth of (bra record, aux record) pairs, `blockDim.y` read at run
  time, a lane now takes whole pairs: it forms them once, then loops
  the aux rows and the bra rows. A cell of fewer pairs runs the
  per-item items, so no lane idles on a shallow cell. Both forms are in
  the one kernel, FelizJueves's `d2eri3_pair_lane` (FelizJueves#786),
  and the same terms in another order: the budget pass agrees with the
  whole one to 5.9e-11 (ZnH₂), 1.4e-11 (Zn(gly)₂) and 2.4e-15 (gly5),
  the split's own floor above.
- **The emitter chooses by class**, `la ≥ 1` or `lb = 0`, among the
  classes `lowstack.py` leaves per-item: 31 of the 135, `⟨0,0,0..8⟩`,
  `⟨1,1,0..6⟩`, `⟨1,2,0..5⟩`, `⟨1,3,0..2⟩`, `⟨2,2,0..2⟩` and
  `⟨2,3,0..2⟩`. The warp-shared and spanning classes are untouched.
  `la = 0 < lb` keeps the per-item form: paired, gly5's `⟨0,1,1..3⟩` ran
  1.20 to 1.25 times and ZnH₂'s `⟨0,3,1⟩`, `⟨0,3,2⟩`, `⟨0,3,6⟩` 1.16 to
  1.33 times, a pair there having only its `n_q` aux rows to save. The
  rule gives up what those classes gained on the Zn systems (Zn(gly)₂'s
  `⟨0,1,2⟩`, 9.1 s per-item, 7.6 s paired), which is the difference of
  the last two rows.

The slowest budget launches before, whole / budget, and their stack:

| Launch | Before | As committed | Stack |
|---|---|---|---|
| ZnH₂ `⟨1,2,3⟩` | 3.70 / 1.79 s | 1.59 / 0.85 s | 8,192 → 12,688 B |
| ZnH₂ `⟨1,2,4⟩` | 3.68 / 1.72 s | 1.60 / 0.80 s | 7,120 → 11,664 B |
| ZnH₂ `⟨1,1,3⟩` | 3.22 / 1.52 s | 1.39 / 0.69 s | 5,600 → 8,848 B |
| ZnH₂ `⟨2,2,3⟩`, warp-shared | 4.30 / 1.50 s | 4.53 / 1.48 s | 4,160 B |
| Zn(gly)₂ `⟨1,1,2⟩` | 13.55 / 13.33 s | 6.41 / 6.30 s | 5,152 → 8,240 B |
| Zn(gly)₂ `⟨1,2,2⟩` | 12.92 / 12.81 s | 6.31 / 6.22 s | 7,680 → 13,120 B |
| Zn(gly)₂ `⟨0,1,2⟩`, per-item | 9.19 / 9.14 s | 9.14 / 9.16 s | 3,088 B |
| gly5 `⟨0,1,2⟩`, per-item | 1.71 / 1.70 s | 1.70 / 1.70 s | 3,088 B |
| gly5 `⟨1,1,2⟩` | 1.64 / 1.64 s | 1.64 / 1.64 s | 5,152 → 8,240 B |
| gly5 `⟨0,0,2⟩` | 0.76 / 0.76 s | 0.50 / 0.50 s | 592 → 800 B |

The split pass falls 30% on ZnH₂ and 33% on Zn(gly)₂, and 2% on gly5,
whose gain is its `⟨0,0,lP⟩` classes; no launch over 0.3 s is more than
4% slower in any of the three. What is slowest now is what the rule
leaves alone: ZnH₂'s warp-shared `⟨2,2,3⟩` and `⟨2,2,4⟩`, and Zn(gly)₂'s
`⟨0,1,2⟩`. A class holding both forms has 1.3 to 1.9 times its per-item
stack ("The kernels", stack at f) and about twice its text: the 31 units
compile alone in 518 s on CUDA under
`devtools/kernel-compile-watchdog.sh`, the slowest `⟨1,3,2⟩` at 31.2 s,
and went through `devtools/cross-backend-check.sh`. Their gfx1200
scratch is not read, and the form is not timed on that card.

**The split, built** (#2534, [`gpu_layer.md`](../gpu_layer.md), "Deep
contractions", item 1): `gradient.rs`'s `launch_batch` cuts every
`ssgeri3` and `ssd2eri3` launch at its kernel's target, the launcher
headers' `FB_THREE_CENTER_GRADIENT_CELL_TARGET` and
`FB_THREE_CENTER_HESSIAN_CELL_TARGET`, by `df_eri/split.rs`, and makes a
launch whose sub-cells outgrow the cells' room as several. Through the
binary (`[scf]` with `[gradient]`, the `df_gradient` step's run in
`timing.json`, the RTX 3080 under the card lock with no other process,
2026-12-04): ZnH₂ in cc-pVDZ / cc-pVDZ-acCD-6-6, 146.3 s to 2.00 s, the
probe's 2.04 s for the kernels alone; gly5 in cc-pVDZ / cc-pVDZ-JKFIT,
1.80 s to 1.61 s. The gradients agree to 1.8e-13 and 1.3e-12
hartree/bohr, against largest components of 0.013 and 0.069. The kernel tests (`integrals/gpu/tests/three_center_*.rs`) cut their
launches by the same rule (`tests/common/cut.rs`): ZnH₂ in cc-pVTZ /
cc-pVTZ-acCD-6-6, through `(gg|8)`, takes its gradient case from about
340 s a gradient to 31 s a case, and its Hessian case from 549 s to 109 s,
in release on the RTX 3080 (#2385).

## What a run measured

`[scf]` with `[hessian]` in cc-pVDZ / cc-pVDZ-JKFIT, the CUDA release
binary at ccba2d27 (built at 50769a40, whose sources it shares), one
run a row on 2026-12-01, with `[eri]`, `[scf]` and `[hessian]` at their
defaults and `[resources]` at `host_task_threads = 4` and
`host_compute_threads = 4`. The card is one RTX 3080 (sm_86, 10 GB),
`devices = [0]`. That one card is also every visible card here: this
box has one CUDA card, so the one-card and every-card runs are the
same run. Times are each step's run from `timing.json`. The atom batch,
sweeps and passes are `hessian_response`'s report line and
`hessian.json`'s `cphf`. A pass holds `3 s` densities, s the atom batch,
fewer as columns stop. `one_electron_hessian` runs on the host beside the
device steps, and `hessian_response` holds the manager's lock between
the SCF and `df_gradient`. Water is `examples/water.xyz` and benzene is
`tests/data/benzene.xyz`. The glycine chains are
`tests/data/gly5.xyz` and `gly10.xyz`.

| Molecule | nao / naux / nocc | SCF | `df_gradient` + `gradient` | `one_electron_hessian` | `df_hessian` | `hessian_response` | `hessian` | Atom batch, densities a pass | CPHF sweeps / passes | Process wall |
|---|---|---|---|---|---|---|---|---|---|---|
| water (3 atoms) | 24 / 116 / 5 | 0.027 s | 0.064 s | 0.004 s | 0.18 s | 0.22 s | 0.001 s | 3 atoms, 9 | 13 / 15 | 0.9 s |
| benzene (12 atoms) | 114 / 558 / 21 | 0.16 s | 0.098 s | 0.13 s | 1.39 s | 4.04 s | 0.004 s | 12 atoms, 36 | 18 / 20 | 6.3 s |
| gly5 (38 atoms), at #2187 | 379 / 1861 / 80 | 6.74 s | 1.85 s | 3.05 s | 65.9 s | 855.5 s | 0.026 s | 38 atoms, 114 | 21 / 23 | 932.8 s |
| gly5, at #2484's default `[scf.response] tolerance` of 1e-6 | 379 / 1861 / 80 | 6.62 s | 1.45 s | 3.42 s | 47.3 s | 545.3 s | 0.16 s | 38 atoms, 117 | 16 / 18 | 603 s |
| gly5, `[scf.response] explicit_orbital_hessian = true` (#2491) | 379 / 1861 / 80 | 6.59 s | 1.49 s | 0.29 s | 46.9 s | 74.4 s, `mo_store` 1.99 s besides | 0.17 s | 38 atoms, 117 | 16 / 1 | 134 s |
| gly5, `[scf.response] mo_store_product`, the default since #2483 | 379 / 1861 / 80 | 6.53 s | 1.43 s | 0.05 s | 47.1 s | 206.6 s, `mo_store` 1.81 s besides | 0.16 s | 38 atoms, 117 | 16 / 0 | 266 s |
| gly5 at 3bf97772, the defaults (#2496) | 379 / 1861 / 80 | 6.58 s | 1.34 s | 0.05 s | 47.3 s | 207.4 s, `mo_store` 1.82 s besides | 0.17 s | 38 atoms, 117 | 16 / 0 | 267 s |
| gly5 at 3bf97772, `[scf.response] explicit_orbital_hessian = true` (#2496) | 379 / 1861 / 80 | 6.67 s | 1.38 s | 0.06 s | 47.3 s | 39.5 s, `mo_store` 1.84 s besides | 0.16 s | 38 atoms, 117 | 16 / 0 | 99 s |
| gly5 at 34f11443 with #3556, `[scf.response] explicit_orbital_hessian = false`, the default before it | 379 / 1861 / 80 | 8.23 s | 1.16 s | 0.03 s | 39.4 s | 211.1 s, `mo_store` 2.85 s besides | 0.87 s | 38 atoms, 117 | 16 / 0 | 276 s |
| gly5 at 34f11443 with #3556, the defaults: the triangle | 379 / 1861 / 80 | 6.39 s | 1.12 s | 0.04 s | 39.1 s | 39.4 s, `mo_store` 1.56 s besides | 0.17 s | 38 atoms, 117 | 16 / 0 | 96 s |
| gly10 (73 atoms) at 3bf97772, `[resources] device_cap_mib = 7168` (#2496) | 734 / 3606 / 155 | 52.5 s | | 0.22 s | 866.4 s | not finished: the derivative J/K 257.0 s, then the first batch's G(D_S^x) and one sweep 12.5 s; by those, about 7,700 s | | 1 atom, 3 | stopped at 1 | about 8,900 s by the count |

The two rows at 34f11443 with #3556 are one binary, the CUDA release
build of that branch, one run each on 2026-12-11 under the card's lock
with no other process on it, each SCF from SAD, `[resources]` as above;
the first sets the key `false`, which is the path the unset key took
before #3556, the second leaves it unset, and setup turns it on, the
2.29 GB triangle and the 1.07 GB store well inside the host cap. Both
stop in 16 sweeps at a largest true residual of 9.9e-7, and their
Hessians agree within 2.2e-12 hartree/bohr² of 0.970. The response step
goes from 211.1 s to 39.4 s, the run from 276 s to 96 s, as milestone
68 measured with the key set (276.1 s and 88.8 s, #3187).

The gly5 row is the binary built from 87ac17de with #2187's change,
the same card, inputs and `[resources]`, its run capped at 1500 s. Its
two earlier runs, at ccba2d27 and at b684509d (#2185), were killed at
the cap. The first spent its time in the derivative J/K's [l on A] K
term, an `n_ao × n_ao × n_ao n_blk` gemm against Z zero-padded outside
A's rows for every aux atom, k and run atom. #2185 contracts each run
atom's K terms over its own rows, and the derivative J/K now takes
23.6 s. The second ran out of time in `df_hessian`'s cross terms, which
then walked the aux atoms again for every pair of atom batches: six
286 MB slots, so three atoms a batch, 13 batches and 91 walks. They now
walk once per batch of occupied columns. The 1.99 GiB ERI buffer holds
13 columns of `3 n_atom n_aux n_occ` doubles (136 MB each), evened to
seven walks of 12 columns, about 9 s a walk (#2187).

The #2484 row is the release binary of that PR, the same card, inputs
and `[resources]`, under the card lock, one run on 2026-12-05: the CPHF
stops at 1e-6, the largest true residual 9.9e-7, with the dipole's three
columns beside the 114 coordinates. 16 sweeps against 21; G(D_S^x) and
the CPHF take 527 s, the CPHF's 17 passes 489 s, 29 s a pass of 117
densities; the derivative J/K 15.2 s.

The #2491 row is the release binary at 75ca0186, the same card, inputs
and `[resources]`, under the card lock, one run on 2026-12-05, with
`[scf.response] explicit_orbital_hessian = true`; the key-off row beside it
is #2484's, whose path this option leaves as it was. `mo_store` builds
the 1.07 GB MO store in 1.99 s; the explicit orbital Hessian's 2.29 GB
triangle is built in 16.6 s at aux batches of 236 rows. G(D_S^x), its
one J/K pass of 114 densities, and the CPHF's 16 sweeps and closing
product, each a pass over the triangle streamed from the host, take
42.8 s together, against 527 s on the fitted pass; the largest true
residual is 9.9e-7 as there. The derivative J/K takes 15.0 s. The
process's setup, budget and execute are 134 s, against 603 s.

The #2483 row is the release binary of that PR on 32aa0c51, the same
card, inputs and `[resources]`, under the card lock, one run on
2026-12-05, `[hessian]` at its defaults, so `mo_store_product` on:
G(D_S^x) and the CPHF's products are the MO store's ("The CPHF's product
from the MO store"), and the step makes no J/K pass. The response
phase, G(D_S^x) and the CPHF's 16 sweeps and closing product, takes
193.3 s against #2484's 527 s on the fitted passes, 0.37 of it, which is
the count's 0.37 of a fitted pass's two gemm stages (98 % of a pass,
"One response pass by stage"); the largest true residual is 9.90e-7, as
there. The derivative J/K takes 13.4 s and `mo_store` builds the store
in 1.81 s. The process's setup, budget and execute are 266 s, against
603 s. `explicit_orbital_hessian` stays the faster at gly5 (134 s), its
sweeps a stream of the 2.29 GB triangle; the store's products hold no
`(n_vir n_occ)²` on the host, which at gly10 is about 32 GB.

The #2496 rows are the release binary at 3bf97772 (the merge of #2483,
after #2481, #2482, #2484, #2490, #2491, #2495, #2500, #2528, #2586,
#2626 and #2629), the same card, inputs and `[resources]`, under the card
lock, one run a row on 2026-12-05; every other key at its default, so
`[scf.response] tolerance` 1e-6 and `mo_store_product` on. At the defaults
gly5's 267 s are `hessian_response` 207.4 s (78 %), its derivative J/K
13.4 s and its response phase, G(D_S^x) and the CPHF's 16 sweeps and
closing product from the MO store, 194.0 s (73 % of the run);
`df_hessian` 47.3 s (18 %), the SCF 6.6 s and the rest under 3 s, the
one-electron store's 2.5 s beside the SCF. With the explicit orbital
Hessian the response phase is 25.8 s: the 2.29 GB triangle's build
16.5 s, and G(D_S^x), from the MO store since #2483, with the 16 sweeps
and the closing product 9.3 s, against 42.8 s at #2491, whose G(D_S^x)
was a fitted pass. Its 99 s are `df_hessian` 47.3 s (48 %),
`hessian_response` 39.5 s (40 %) and the SCF 6.7 s. The two Hessians
agree within 2.2e-12 of max |H|, each with the largest true residual
9.90e-7. So at gly5 `df_hessian` leads once the key is on, and the
response phase at the default.

gly10 does not run on this card at the defaults: the plan's least, the
ERI buffer at one atom a batch (5.32 GiB, `[eri] mem_per_gpu` unset) with
the step scratch, is 6.73 GiB of device memory against the 3080's
defaulted cap of 4.90 GiB (the free memory less the 4 GiB floor of
`device_margin`), and the budget refuses it. (That run's fallback to the
fitted passes, since removed, fired on that refusal too, and its line
named the host cap, which the store is far inside; #2722.) A wider batch does not fit
either: at `device_cap_mib = 8192` an `[eri] mem_per_gpu` of 6 GiB
charges 8.53 GiB. So the gly10 row is at `[resources] device_cap_mib =
7168`, one atom a batch, with `[scf.response] max_iterations = 1` to stop the
first batch after one sweep, and its CPHF is extrapolated from that
batch. The SCF, its 19 iterations at 2.69 s each, is 52.5 s, the
one-electron store's 10.6 s beside it; the 8.15 GiB MO store and the
constants 33.6 s more; the derivative J/K of the 73 one-atom batches
257.0 s (3.5 s a batch); the first batch's G(D_S^x) and one sweep, two
products of its columns from the store, 12.5 s, about 6 s a product.
The failed CPHF is reported at the run's end, so `df_hessian` ran after
it, 866.4 s. At gly5's 16 sweeps and the closing product, 73 batches of
17 products are about 7,700 s, and the run about 8,900 s, some 2.5
hours: six times the 1500 s cap the gly5 rows ran under. With
`explicit_orbital_hessian` the triangle is 32.2 GB on the host, built in
668 s at aux batches of 175 rows (13:10:35 to 13:21:43 of a second
probe, which the cap killed inside `df_hessian`); a product streams it,
about 3.8 s at gly5's 8.5 GB/s, so 73 × 17 products are about 4,700 s
and the run about 6,600 s, 4.4 times the cap. At one atom a batch a
product from either store is the stream's and a narrow gemm's, not its
multiply-adds: by the count all 222 columns' products from the MO store
are about 6 minutes a sweep, 17 sweeps about 1.7 hours on this card's
fp64 at any width (#2718 widens the batch for the store's product).
Since #3557 the triangle's CPHF runs in blocks of 109 coordinates, not
the batch's three, about 51 streams by the count where 1,241 were ("The
CPHF's column block"); not yet measured.

### The atom batch's width

The widest atom batch is the fastest (#2182). gly10 in cc-pVDZ /
cc-pVDZ-JKFIT, `[scf]` with `[hessian]` with `[eri] mem_per_gpu =
17179869184` (16 GiB, all of B resident beside the buffer) and
`[resources]` as above, on one GH200 (sm_90, 96 GB), the CUDA release
binary at ecdc77cf, one run a row on 2026-12-03. The narrower rows cap
`atom_batch` below its widest by a local edit, not committed; every
row's Hessian is within 1.5e-12 of max |H| of the widest's. Times are
`hessian_response`'s run and its scopes in `timing.json`; batches,
sweeps and passes its report line.

| Atom batch, densities a pass | Batches | CPHF sweeps / passes | Derivative J/K | G(D_S^x) and CPHF | `hessian_response` |
|---|---|---|---|---|---|
| 17 atoms, 51 (the widest) | 5 | 21 / 115 | 58.8 s | 307.7 s | 383.9 s |
| 12 atoms, 36 | 7 | 21 / 160 | 67.2 s | 307.8 s | 391.6 s |
| 8 atoms, 24 | 10 | 21 / 229 | 87.8 s | 303.3 s | 408.4 s |
| 4 atoms, 12 | 19 | 21 / 436 | 136.2 s | 314.9 s | 468.3 s |

The response's passes cost by the density, not by the pass: four times
the passes at a quarter of the densities each is the same 303 to 315 s,
so the wider aux batch a narrower pass runs at buys nothing. The
derivative J/K walks the aux atoms once a batch, so it grows with the
batches, and the widest batch wins by that alone. The rest of the run
did not move: the SCF 10.4 s, `df_hessian` 71.2 s, 470 s in all at the
widest.

The rows above ran when the ERI buffer was sized to the derivative J/K
run of the batch alone (`EriManager::jk_derivative_least`, 6.4 GB at
17 atoms): its pinned staging, 48 MB at every width, held the host
ends of 52 response densities at one aux row, so 17 atoms was the
widest at every `mem_per_gpu` from 6 to 32 GiB. The buffer and its
staging now hold the batch's pass too ("What it holds"), so the batch
widens with the limit: 38, 58 and all 73 atoms at 7, 8 and 12 GiB
(#2398). 2 GiB and 4 GiB, set, hold no batch of one atom and are
refused; with the key unset the batches are sized within the least the
Hessian runs at ("What it holds"), and the plan holds a batch of an atom
or more on a card with room for it (#2397): one atom, the narrowest, in
a buffer of 5,596,120,848 bytes, which the unset key keeps. The table
above ran before #2428, at about 5.5 s a batch; a batch now launches only
its own cells, but still costs about a walk's launches (below). The
run's `info` line names the batch and the `[eri] mem_per_gpu` that
widens it: 9,326,233,488 bytes hold all 73 atoms in one batch, and a
byte under them does not (`steps/tests/host/hessian_host.rs`).

Since #2428 a batch builds only the cells it reads ("The passes", item
3): summed over the batches, each shell pair's cells twice and each aux
block's whole once, 2.91 walks of cells at one atom a batch against one
at the widest for gly5 (2.90 weighted by each cell's functions), counted
unscreened from the basis before the run. gly5 in cc-pVDZ /
cc-pVDZ-JKFIT, the derivative J/K alone (`EriManager::jk_derivative`
called by a local harness at a fixed C, not committed), release, on the
RTX 3080 under the card lock with no other process on the card, B
streamed, one run a row on 2026-12-04:

| Code | One atom a batch (38 batches) | Every atom in one | Ratio |
|---|---|---|---|
| before #2428 (3a27d126) | 231.9 s | 21.4 s | 10.9 |
| #2428 | 86.7 s | 18.5 s | 4.7 |
| 133e41da, after #2535 | 30.6 s | 13.9 s | 2.2 |
| #2528 | 28.1 s | 13.7 s | 2.1 |
| #2746, the columns in blocks | 28.3 s | 13.8 s | 2.1 |
| #2705, the row window | 16.6 s | 13.8 s | 1.2 |

The last two rows are the same walk on 2026-12-05, a harness of the same
kind, one run each, the screen at its default 1e-12 (unscreened, 32.9 s
against 14.5 s before #2528). The ratio was never the cells' 2.9.
`ssxeri3` runs one thread a cell, and an aux block's launch takes about
as long whatever its cells: under `nsys` at #2428 the one-atom run's 1444
blocks' launches took 1 to 9 ms each, as the widest's 38 did. #2535,
after those rows, cut the deep cells into sub-cells, and the ratio fell
to 2.2. Under `nsys` at 133e41da the difference is still the launches:
`ssxeri3` 15.8 s over 28,536 launches at one atom a batch against 1.5 s
over 810 at the widest, the gemms 12.1 s against 12.7 s. An outside-run
`⟨2,2,2⟩` launch took 3.75 ms against a whole block's 4.66 ms, its cells
one record product each, so cutting them finer buys nothing (each such
launch cut at its own pairs' split was tried: 29.8 s, not kept); the
time is one thread of a heavy class. So a batch walks the aux atoms
outside it with consecutive ones joined into one block while it fits
the room of the largest atom's, launched once a class and aux momentum
(#2528). In cc-pVDZ-JKFIT C, N and O carry 70 functions and H 23, so at
gly5 only hydrogens join, three at most, about a fifth of a one-atom
batch's launches: 28.1 s against 13.7 s. The pass over B's rows a batch
repeats was 1.4 s over all 38 batches streamed, against 0.9 s for the
widest's one, so holding every batch's G to take the passes together
would save under 1 s, and is not done.

A block outside the run is read only on the run's rows, so since #2705
`ssxeri3` writes it on those rows alone: the kernel takes a row window
`[row0, row0 + n_row)`, X at `P + nb (n + n_ao (m − row0 + n_row k))`,
and a cell computes and writes a side only where its shell starts in the
window (which a run's atom-aligned rows never cut). One aux atom's room
for X, `3 n_ao² n_blk` ("What it holds", unchanged), then holds
`n_ao / rows` times the largest atom's functions of an outside block,
and the aux atoms outside a one-atom run take a few blocks at
gly5, launched once a class and aux momentum, within the launches'
device cells and pinned bytes already sized. The packed rows of c, whose
room is the largest atom's, are taken that many functions at a time. The
last two rows above are the same harness at 505cb319 and with #2705, one
run each on 2026-12-05: 28.3 s against 16.6 s at one atom a batch, the
widest unmoved at 13.8 s, J^(x) and K^(x) within 2.0e-14 of max |K^(x)|
of the 505cb319 run at either width. The 2.8 s left is about one
widest walk's launches again per batch, the run atom's own block, and the
B passes a batch repeats; more than one thread a heavy cell would cut both
widths alike and is not done.

With the products from the MO store ("The CPHF's product from the MO
store") a batch makes no fitted pass, so since #2718 its least is its
derivative J/K run alone and the CPHF keeps one `n_ao²` sum, which phase
1 borrows to form F^(x), in place of one a density. The batch did not
widen: the run's `2 × 3 s n_ao²` J^(x) and K^(x) and one aux atom's X
are the larger of the two at every width (water's run 2.88 MB of device
bytes at one atom, its pass 0.06 MB), so gly10's batch is 37, 58 and 73
atoms at 7, 8 and 12 GiB, and 1 with the key unset, as before. What it
frees is the sums: gly5 in cc-pVDZ / cc-pVDZ-JKFIT at the defaults, one
batch of all 38 atoms, `k = 117`, `hessian_response`'s device scratch
is 703.84 MiB against 830.97 MiB at #2483, the 116 sums' 127.1 MiB.
On the RTX 3080, the CUDA release binary, under the card lock, one run
on 2026-12-05: the response phase 196.2 s in 16 sweeps against #2483's
193.3 s in 16, the derivative J/K 13.8 s against 13.4 s, the Hessian
within 2.5e-12 of max |H| of #2483's run. The time is the products', so
it does not move.

At gly10 with the products from the MO store, the old 17-atom plateau
against the widened 38-atom batch (#2427). The two widths are the least
`[eri] mem_per_gpu` that gives each, bisected over the dry plan:
6,437,011,456 B gives 17 atoms and 7,524,941,824 B gives 38. No key sets the
atom batch itself. The key also sizes the ERI buffer that the products'
aux batches stream B through, so the two runs differ in more than the
atom batch. The buffer is wider at 38 atoms: `df_gradient`'s aux batches
are at most 1351 rows there, against 1152 at 17 atoms. Neither keeps a
row of B resident.

The runs are gly10 in cc-pVDZ / cc-pVDZ-JKFIT with `[scf]` and `[hessian]`,
seeded from a converged SCF ("Timing a step at molecule scale" in
[`testing.md`](../testing.md)), on one RTX A6000 (sm_86, 48 GB). They used
the CUDA release binary at 58401185 with `[resources]` as above, under the
card lock, one run a width on 2026-12-08.

A whole run at either width takes over an hour, past the cap these timings
ran under. So each width ran with `[scf.response] max_iterations = 1`.
That run times the derivative J/K of every batch, the first batch's
G(D_S^x) and B (`G and B`) and its one sweep, which is one product of the
batch's columns (`cphf`). These are the scopes in its log.

The CPHF is extrapolated from that one product, as follows:

- **Product cost.** A product costs by its columns. 219 coordinates and
  the dipole's three columns, which ride on the last batch, make 222.
- **Products a batch.** Each batch takes 13 sweeps, then one more product
  for the true residuals, so 14 products. 13 is the sweep count of the first
  38-atom batch in a run to convergence, which was stopped at the cap
  after it.
- **G and B.** Scaled the same way, by the 219 coordinates.

| Atom batch, `[eri] mem_per_gpu` | Batches | Derivative J/K | First batch's `G and B` | First batch's product | `G and B`, every batch | CPHF, 14 products a batch | `hessian_response` |
|---|---|---|---|---|---|---|---|
| 17 atoms, 6,437,011,456 B | 5 | 140.6 s, measured | 18.1 s for 51 columns, measured | 73.7 s for 51 columns, 1.44 s a column, measured | 78 s, extrapolated | 4,490 s, extrapolated | about 4,710 s, extrapolated |
| 38 atoms, 7,524,941,824 B | 2 | 135.9 s, measured | 39.8 s for 114 columns, measured | 158.6 s for 114 columns, 1.39 s a column, measured | 76 s, extrapolated | 4,320 s, extrapolated | about 4,540 s, extrapolated |

The 38-atom run to convergence checks the extrapolation. Its first batch
took 39.8 s in `G and B`, and 2,002 s in its CPHF of 13 sweeps and the
true residuals' product. That is 143 s a product against the one-sweep
run's 158.6 s, so the extrapolated CPHF is about 10 % high at that width,
and probably at the other too.

The wider batch saves about 170 s of some 4,700 s, 4 %:

- **The derivative J/K: 4.7 s.** Five batches against two cost 3 % more
  since #2705's row window, against the GH200's 58.8 s at 5 batches
  before #2428.
- **The products: the rest, 3.8 % a column.** Both runs make the same
  products of the same 222 columns, so that 3.8 % is the wider ERI
  buffer's aux batch, not the atom batch.

The time is the CPHF's products at any width. So nothing here reopens
"Batched only" ([`memory.md`](../memory.md)).

### The constants phase

`hessian_response`'s first scope, "constants", is M¹ on the host pool,
the constants filled on the step's thread, and their two uploads. Its
own work is small; its time is a wait for the host pool (#2399).
`one_electron_hessian` reads `densities` alone of the SCF's, so it starts beside
`hessian_response` as the SCF ends, and its V second derivative holds
every pool thread. rayon's workers take a job installed from outside
the pool, M¹ here, only when no task of the running one is left to
steal, so M¹ starts as V ends. gly5 as above, at ccffdea2, with the
phase's parts in trace scopes of a local edit; and a host-only bench
on a pool of 4 threads, the one-electron terms installed first and M¹
20 ms later:

| | gly5 | gly10 |
|---|---|---|
| M¹ alone, the bench | 0.025 s | 0.09 s |
| V's second derivative alone, the bench (T, S) | 2.9 s (0.06 s, 0.03 s) | 18.7 s (0.2 s, 0.09 s) |
| M¹ beside the one-electron terms, the bench | 3.07 s | 19.5 s |
| The run: `one_electron_hessian`'s integrals; the phase, its M¹ | 3.91 s; 3.93 s, 3.93 s | not run |
| The run: the fill; the uploads, enqueued | 34 µs; 42 µs | |

So #2182's 17 s at gly10 is V's second derivative on the GH200's four
pool threads. Taking M¹ off the pool would not remove it: the
derivative J/K's S^x, T^x and V^x builds are on the same pool and would
wait for V instead. The fix is where the one-electron Hessian runs, or
what V costs (#2457).

V costs less since #2457. Where its time went, on gly10 on the 4-thread
pool: a carried cc set repeats an atom's exponents across its
segments, so most of a pair of atoms' primitive pairs were the same
pair again, each with its 21 Hermite cubes and, per nucleus, its `R`
table and 21 dot products, each dot product one serial chain of FMAs.
Summing a pair of atoms' shell-pair blocks into one per distinct
primitive pair before the cubes are built, as the energy's `W` tables
are, skipping the negligible pairs and taking far nuclei's `R` in
closed form took it from 18.8 s to 0.94 s, of which the 21 dot products
and their fold were 0.71 s, the `R` tables 0.11 s, the cubes 0.03 s,
the expansions 0.01 s and the blocks 0.02 s. Walking each nucleus's `R`
once for all 21 dot products, the cubes interleaved, took the dot
products to about 0.14 s, the same bits. The host bench, a pool of 4
threads, cc-pVDZ, a random M, one run each:

| `potential_en_hessian` | gly5 | gly10 |
|---|---|---|
| before (00108725) | 2.90 s | 18.79 s |
| after | 0.084 s | 0.31 s |
| T's, for scale | 0.04 s | 0.15 s |

gly5's run as above, the CUDA release binary on the RTX 3080, before
and after, one run each:

| | before | after |
|---|---|---|
| `one_electron_hessian`'s integrals | 2.60 s | 0.81 s |
| The constants phase | 3.20 s | 0.82 s |
| The run's `execute` | 908.4 s | 909.6 s |

In the run the integrals take five to ten times the bench's time (a
second run, its CPHF loosened to stop early, had 0.44 s and the phase
0.78 s), and the phase is still well past M¹'s own 0.025 s. Ordering
the one-electron Hessian off the response's path is #2457's candidate
1 (#2648).

Since #2500 the second derivatives are `hessian_shell`'s store, built
beside the SCF ("The one-electron store"), and `one_electron_hessian`
only contracts it. gly5 as above, at the change's rebase onto f1f2f1f4
(so `[scf.response] tolerance` at its 1e-6 default, which moves the CPHF and
the wall time, not the phase), the CUDA release binary on the RTX 3080,
`log_level = "debug"` for the phase's scope, one run:

| | before (#2457) | after |
|---|---|---|
| The store: V's kept shell pairs of all, the dropped bound | | 11860 of 15753, 8.1e-13 |
| The store's bytes (S, T and V together) | | 335 MB (V's 319 MB) |
| `hessian_shell`'s build, beside the SCF (6.6 s) | | 1.38 s |
| `one_electron_hessian`'s integrals, then its contractions | 0.81 s | 0.059 s |
| The constants phase | 0.82 s | 0.66 s |
| The run's `execute` | 909.6 s | 609.1 s (the 1e-6 CPHF) |

The phase is still past M¹'s 0.025 s: `one_electron_gradient`, whose
contracted first derivatives also start as the SCF ends, took 0.66 s on
the same pool. What is left on the response's path is that step's
(#2648).

Since #2586 the first derivatives and M¹ are the same store's too, and
`hessian_response` gathers them ("The one-electron store"). gly5 as
above, one run at the change (on 490ed0ce), against #2500's run; the
"before" of the derivative J/K's S^x, T^x and V^x builds was not timed
apart, so it is read off the phase, whose J/K is the same:

| | before (#2500) | after |
|---|---|---|
| The store's bytes (second derivatives; first and M¹) | 335 MB | 335 MB; 94 MB |
| `hessian_shell`'s build, beside the SCF (6.5 s, ending at 7.96 s) | 1.38 s | 3.24 s, ending at 3.24 s |
| The constants phase (M¹; its gather) | 0.66 s | 0.072 s (0.072 s) |
| The derivative J/K phase (its first-derivative builds; their gathers) | 15.05 s (about 1.6 s) | 13.42 s (0.028 s) |
| The run's `execute` | 609.1 s | 596.4 s |

The store's build grew by the first derivatives' 1.9 s and still ends
before the SCF; about 2.2 s left the response's path.

So the candidate of #2648, ordering the one-electron Hessian off the
response's path, is not built: nothing of it is left on that path. gly5
as above, at 34303812, with `[scf.response] tolerance = 1e-2` to stop the
CPHF early (7 sweeps, which moves the wall time, not the phase),
`log_level = "debug"` and the phase's fill, uploads and `Cphf::carve` in
scopes of a local edit, one run on 2026-12-05; the times beside
the steps' names are `timing.json`'s, from the start of the execute:

| | gly5 |
|---|---|
| `hessian_shell`'s build, beside the SCF (1.36–7.89 s) | 2.50 s, ending at 2.50 s |
| `one_electron_hessian`, its contractions | 0.052 s, 7.89–7.94 s |
| `one_electron_gradient`, on the same pool | 0.67 s, 7.89–8.55 s |
| The constants phase, from 7.89 s | 0.052 s |
| Its M¹ gather | 0.052 s |
| Its fill; the uploads, enqueued; `Cphf::carve` | 23 µs; 45 µs; 74 µs |
| The derivative J/K's first-derivative gathers | 0.029 s |

The phase is M¹'s gather, twice the bench's 0.025 s for M¹, on a pool
it shares with `one_electron_gradient`, and it closes 0.6 s before that
step does, so it waits for none of it: what #2399 saw was V's second
derivative, which is now the store's, beside the SCF.

### One response pass by stage

A response pass, split by `build_jk`'s `contract` stages
(`EriManager::build_jk`'s rustdoc): gly5 in cc-pVDZ / cc-pVDZ-JKFIT as above, the CUDA
release binary of #2482 on 35cd9ccb, so after #2484 (the 1e-6
tolerance and the stationary forms), #2491 (`[scf.response]
explicit_orbital_hessian`, off here) and #2500 and #2586 (the constants
phase at 0.054 s). It ran on the RTX 3080 under the card lock, one run a
column on 2026-12-05, with `sync_stages = true`, `[scf.response] tolerance =
1e-2` to stop the CPHF after 7 sweeps, and the rest at the defaults and
`[resources]` as above. All 1861 rows of B are resident at the defaults
on this card, so `rows of B` is the gather from them and no upload.

G(D_S^x)'s pass, the `G and B` scope's one `build_jk`, is the one pass
of the table: 114 `Density::Shared` densities, `L = C_o S^x_oo` against
`R = C_o`, in 19 aux batches. The CPHF's passes are the same operation
at its left factors `2 C_v U`, and their 8 passes (7 sweeps and the
true residual's product) split in the same shares:

| Stage | G(D_S^x)'s pass, fp64 | Share | The CPHF's 8 passes, fp64 | Share | G(D_S^x)'s pass, fp32 | Share |
|---|---|---|---|---|---|---|
| `rows of B`: the gather from the resident rows | 0.019 s | 0.05 % | 0.16 s | 0.10 % | 0.016 s | 1.0 % |
| `shared half-transform`, `X_Q = B_Q C_o`, once a batch | 0.117 s | 0.32 % | 0.94 s | 0.61 % | 0.004 s | 0.27 % |
| `half-transform`, `Y_Q = B_Q L`, each density | 13.38 s | 36.3 % | 55.82 s | 36.2 % | 0.446 s | 29.8 % |
| `K`: `Y Xᵀ + X Yᵀ` into the sums | 22.77 s | 61.8 % | 95.36 s | 61.8 % | 0.781 s | 52.1 % |
| `J`: `γ_Q = 2 X_Q · L` and `Σ_Q γ_Q B_Q` | 0.546 s | 1.48 % | 2.11 s | 1.36 % | 0.251 s | 16.7 % |
| `contract` | 36.84 s | | 154.42 s | | 1.499 s | |
| `broadcast` and `reduce`, one GPU | 0.006 s | | 0.024 s | | 0.007 s | |
| The solver's own work: `cphf` less its passes' `contract` and `reduce` | | | 0.12 s, 15 ms a pass | | | |

The shares are of `contract`, whose stages sum to it within 0.01 s. The
pass is the two gemm stages: `Y_Q = B_Q L` and the K products are
98.1 % of it, in the ratio 1 : 1.70 against the count's 1 : 2 (the K
products are two `n_ao × n_ao × n_occ n_aux` gemms, `Y_Q` one
`n_ao × n_occ × n_ao` per row), and run at 0.36 and 0.43 TFLOP/s, about
the card's fp64 rate. So the products `Y_Q X_Qᵀ`, the stage the vir-occ
block (#2483) removes, are **62 %** of a response pass; the solver's own
work between passes, the MO projections of each product (the left
factors `2 C_v U` and the carry `C_vᵀ G C_o`), its vector updates and its
two joined reads a sweep, is 0.08 % of the CPHF's time. Under the syncs
each stage drains before the next, so the stages are the device's and
the sum is a serial pass; the pass is gemm-bound, so the syncs cost
little: of the pass's 36.84 s, 36.67 s is the host blocked in its 8705
syncs, and 0.17 s is everything else on the host.

**The emulated-K row does not apply.** `[resources]
fp64_emulation_bits` (PR 2228) emulates the `f64` syrks alone
(`GpuResources::emulate_fp64`), K's products from `Density::Occupied`;
a `Density::Shared` pass's K is one gemm, `Y Xᵀ`, and its transpose
added once the batches are done (#2665), which stay native whatever the
key, so a response pass runs as it does without it.

**The fp32 row** is the same pass by the fp32 pass (`build_jk` given
`fp32`, with `[eri] fp32_copy = true`), the response's passes forced to
it by a local edit of `cphf.rs`, not committed, before #2752 gave
`OrbitalHessian` its `with_fp32`; its 10 aux batches are twice the fp64 pass's width. The
fp32 pass is **24.6 times** faster, 1.50 s against 36.84 s: the 3080's
fp32 rate is 64 times its fp64, and the J stage's gemvs and axpys, bound
by memory, rise to 17 % of it. So on this card fp32 early sweeps with an
fp64 residual would buy most of a sweep's cost; on a card with full-rate
fp64 the ratio is at most 2. The CPHF's 8 passes in fp32 took 6.25 s,
against 154.4 s in fp64, in the same 7 sweeps to the same largest
residual, 9.90e-3.

With `[scf.response] explicit_orbital_hessian = true` (#2491), the same run
otherwise: G(D_S^x)'s pass is the fitted one above, 37.25 s; the
triangle's build takes 16.5 s, and the CPHF's 8 products, each a pass
over the 2.29 GB triangle streamed from the host, 2.14 s together,
0.27 s a product against the fitted pass's 19 s. Its products have no
stages of their own.

### fp32 early sweeps

gly5 as above, the CUDA release binary of #2765 on e1ee8a30, on the RTX
3080 under the card lock, one run a column on 2026-12-05, `[eri]
fp32_copy = true` in every column and **`[scf.response] mo_store_product =
false`**: at #2765 the MO store's products, the default, took no fp32
sweep; since #2188 they do, the second table below. `[resources]` and every other key as in "What a run
measured". The before column is the same binary with the bound unset, the
fp64 solve of main (a local edit read the bound from the environment
for these three runs, not committed). Times are `timing.json`'s.

| gly5, fitted passes, `fp32_copy` | Before: every pass fp64 | ρ = 1e-7 (the default) | ρ = 1e-5 |
|---|---|---|---|
| Sweeps, fp32 + fp64 | 0 + 16 | 16 + 1 | 12 + 4 |
| At the restart: the recurrence's largest `‖r‖ / ‖B‖`; the true one | | 8.66e-6; 8.65e-6 | 8.66e-6; 8.61e-6 |
| The CPHF's J/K passes (the restart's and the true residuals' among them) | 17 | 19 | 18 |
| Largest true residual | 9.90e-7 | 9.98e-7 | 9.87e-7 |
| `cphf` scope | 335.97 s | **66.36 s** | 69.90 s |
| G(D_S^x)'s pass, fp64 in all three | 25.70 s | 25.35 s | 25.89 s |
| `hessian_response` run | 375.10 s | **105.01 s** | 109.42 s |
| Execute mode | 421.1 s | 150.5 s | 155.5 s |
| max \|H − H_before\| | | 6.5e-10 | 6.0e-10 |

The CPHF is **5.1 times** faster and the step 3.6 times. **The fp32
phase ended on the tolerance, not on ρ**: at ρ = 1e-7 every column's
fp32 recurrence reached `[scf.response] tolerance` (1e-6 absolute, about
9e-6 of the largest ‖B^x‖) in the 16 sweeps the fp64 solve takes, and
the restart's true residual followed it, so gly5's columns are still
above the fp32 floor where they stop. One narrow fp64 sweep finished the
columns the restart left over the tolerance. At ρ = 1e-5 the phase ended
four sweeps earlier and the four fp64 sweeps it left cost 3.5 s more:
late sweeps are narrow, the stopped columns dropping out, while the
restart's and the true residuals' passes are over every column, about
20 s each, and are what the fp32 phase cannot remove. So a bound under
`τ / ‖B^x‖` leaves the switch to the tolerance, which is the cheapest
switch above the floor; below the floor a bound costs fp32 sweeps, a few
percent of an fp64 one each, up to half `max_iterations`. The constant
is the Z-vector's 1e-7 ([`mp2_gradient.md`](../mp2_gradient.md), "What a
run measured"), one bound for both solves. The three Hessians agree
within 6.5e-10 hartree/bohr², 150 times under the 1e-7 bar: the SCF is
the same in all three (the same fp64 loop after the key's fp32 turns, its
energy to 1e-15), so the difference is that of two solves stopped at the
same tolerance on different paths, which the stationary form carries at
second order ("The bars").

**On the MO store's products, the default** (#2188): gly5 in cc-pVDZ /
cc-pVDZ-JKFIT, `[scf]` with `[hessian]` and every key at its default
but `[eri] fp32_copy`, the CUDA release binary of #2188 on d2f02fe4, on
one RTX A6000 (sm_86, 48 GB) under the card lock, one run a column on
2026-12-08, `[resources]` as in "What a run measured". The seeded
columns start from a converged SCF ([`testing.md`](../testing.md), "Timing
a step at molecule scale"); the loaded ones load it (`[scf] load`), so
both solves read the same SCF and their difference is the CPHF's alone.

| gly5, the store's products | `fp32_copy` off, seeded | on, seeded | off, loaded | on, loaded |
|---|---|---|---|---|
| Sweeps, fp32 + fp64 | 0 + 16 | 16 + 1 | 0 + 16 | 16 + 1 |
| At the restart: the recurrence's largest `‖r‖ / ‖B‖`; the true one | | 8.66e-6; 8.67e-6 | | 8.66e-6; 8.67e-6 |
| Largest true residual | 9.90e-7 | 9.80e-7 | 9.90e-7 | 9.80e-7 |
| `cphf` scope | 158.35 s | **42.03 s** | 157.87 s | 42.31 s |
| `hessian_response` run | 175.69 s | **59.23 s** | 175.09 s | 59.59 s |
| The SCF's run, from the seed | 0.65 s, 2 turns | 2.93 s, 11 turns, 2 fp32 | loaded | loaded |
| Execute mode | 213.7 s | 99.3 s | 213.1 s | 97.4 s |
| max \|H − H_off\| of the same start | | 1.1e-8 | | 1.8e-12 |

The CPHF is **3.8 times** faster and the step 3.0 times, the run 2.2
times; `df_hessian` (33 s) now leads the step. The fp32 phase again
ended on the tolerance, every column's fp32 recurrence at 1e-6 in the
16 sweeps the fp64 solve takes. What is left of the 42 s is mostly the
restart's and the true residuals' fp64 products over every column,
about 10 s each, and the fp32 sweeps, bound now by the host's staging
of the store's rows. On one SCF the two Hessians agree within 1.8e-12
of max |H| (0.97): the solves stop at one tolerance on different paths,
which the stationary form carries at second order. Seeded, the key's
fp32 SCF turns leave a different converged SCF, within the SCF's own
tolerance, and its Hessian moves by 1.1e-8, the SCF's commutator
through B at first order, under the 1e-7 bar, as two seeded fp64 runs
differ from a loaded one (4.3e-9 here). The key stays off by default:
its side costs are not the CPHF's (the copy of B on the device and the
host, the SCF's fp32 turns), and on a card with full-rate fp64 the
fp32 sweeps buy at most twice.

**On the RTX 3080, and on the triangle's products** (#3027): gly5 as
above, the CUDA release binary of #3027 on 71449f8b with its change, one
RTX 3080 under the card lock, one run a column on 2026-12-09,
`[resources]` as in "What a run measured", every column loading one SCF
(`[scf] load`), so the columns differ by the CPHF alone. The defaults'
products are the MO store's; the explicit columns set `[scf.response]
explicit_orbital_hessian = true`, the triangle's.

| gly5, RTX 3080, loaded | defaults, `fp32_copy` off | defaults, on | explicit, off | explicit, on |
|---|---|---|---|---|
| Sweeps, fp32 + fp64 | 0 + 16 | 16 + 2 | 0 + 16 | 16 + 1 |
| Largest true residual | 9.90e-7 | 9.80e-7 | 9.90e-7 | 9.92e-7 |
| `cphf` scope | 196.20 s | **52.69 s** | 6.66 s | **3.00 s** |
| The triangle's build (`orbital Hessian`) | | | 15.58 s | 15.40 s |
| `hessian_response` run | 213.90 s | 70.98 s | 40.65 s | 36.42 s |
| `df_hessian` run | 40.86 s | 39.91 s | 40.49 s | 40.34 s |
| Execute mode | 258.7 s | 114.9 s | 87.4 s | 80.8 s |
| max \|H − H_off\| (max \|H\| 0.97) | | 1.7e-12 | | 2.3e-12 |

On the store's products the CPHF is **3.7 times** faster on the 3080,
as on the A6000. On the triangle's it is **2.2 times**, 6.66 s to
3.00 s, but the run gains only 7 %: the triangle's pass was already
bound as much by its stream of 2.29 GB a sweep from the host as by its
fp64 arithmetic, and the fp32 sweeps halve the stream's bytes, cast as
they are staged, while the restart's and the true residuals' fp64
passes over every column stay. With the key the explicit run's
response phase is now its build, 15.4 s, and `df_hessian`, 40 s, leads
the run. Each pair agrees within 2.3e-12 of max |H|, the two solves
stopping at one tolerance on different paths; the explicit and store
products' off columns agree within 1.3e-12.

### `df_hessian`'s explicit pass and cross terms

Where `df_hessian`'s time goes (#2495). gly5 as above, at 35cd9ccb with
the stages this table reads (`EriManager::hessian`'s scopes),
`sync_stages = true` and `[scf.response] tolerance = 1e-2` to stop the CPHF
early (`df_hessian` does not read it), the CUDA release binary on the
RTX 3080 under the card lock, one run on 2026-12-05. Times are the
step's scopes in `timing.json`; a kernel's time is its sum under `nsys`
in a second run of the same binary and config, whose `df_hessian` took
47.87 s. The shares are of the step's run.

| Scope (count) | Time | Share | What it is |
|---|---|---|---|
| `df_hessian` | 47.80 s | 100 % | |
| `metric derivative` | 0.039 s | 0.1 % | M¹ on the host, up |
| `records` | 0.007 s | | the records and accumulators on every GPU |
| `explicit pass` | 11.65 s | 24.4 % | 9 aux batches |
| — `rows` (9) | 0.020 s | | the fitted rows up |
| — `gamma` (9) | 0.139 s | 0.3 % | Γ's gemms |
| — `launches` (9), its `cells` (216) | 11.49 s, 0.25 s | 24.0 % | 24 classes a batch; `ssd2eri3` 11.40 s under `nsys` |
| `cross terms` | 36.11 s | 75.5 % | 7 walks of at most 12 of the 80 occupied columns |
| — `columns up` (7) | 0.027 s | | the store's columns |
| — `X` (266) | 11.68 s | 24.4 % | `ssxeri3`, 38 aux atoms a walk; the kernel 10.55 s |
| — `g^x` (114) | 0.097 s | 0.2 % | Coulomb's t, the first walk |
| — `X C` (798) | 1.53 s | 3.2 % | W = X R |
| — `Y and Z` (798) | 13.86 s | 29.0 % | −Y, the swapped half and [P on A] Z, every orbital atom |
| — `M^x` (7) | 1.01 s | 2.1 % | − M^x c through M¹ |
| — `trsm` (7) | 6.65 s | 13.9 % | L⁻¹ over r, `3 n_atom n_occ` columns a store column |
| — `Gram` (7) | 1.22 s | 2.6 % | −2 rᵀ r |
| — `sums` | 0.0004 s | | the Gram matrices down |

`ssd2eri3`'s slowest ten classes (la, lb, lP), each nine launches:
(0,1,2) 1.19 s, (1,1,2) 1.17 s, (0,1,1) 0.94 s, (1,1,1) 0.88 s,
(0,1,0) 0.73 s, (1,2,2) 0.71 s, (1,2,1) 0.65 s, (0,1,3) 0.64 s,
(1,1,3) 0.62 s and (1,1,0) 0.50 s; the explicit pass is its kernel. The
cross terms' gemms are about 98,000 small strided-batched products
(cutlass `d884gemm_64x32` 13.0 s, `_32x32` 2.9 s), the trsm's own gemms 6.15 s.

- **`ssd2eri3` over two centres**: not built; the bound is below. The
  kernel is a quarter of the step. #2312 bounded the derived form at
  about zero on gfx1200, where the kernel's time was within the step's
  noise, so its method was repeated on the 3080 (#2700).
- **The cross terms' occupied pairs in localized orbitals**: counted,
  not built (#2701; the build is #2767). It does not pay at gly5 and
  pays at gly10, by the count after #2702's table below.
- **The cross terms' walk building only the cells a batch reads**: no
  issue. #2428's finding does not carry: a derivative J/K batch is a
  batch of atoms, which reads only the cells with a shell on them, but a
  cross terms' batch is a run of occupied columns at every coordinate,
  which reads every cell of X. Its cost is the walks themselves, X once a
  walk, 1.67 s a walk; fewer walks need a wider buffer, about 136 MB a
  column (#2187).

**`ssd2eri3` over two centres, bounded** (#2700). This is #2312's
method on the RTX 3080: gly5 as above, at 03ad896c, with the CUDA
release binary under the card lock and `nsys -t cuda`. There is one run
per row on 2026-12-05. Each variant changes the emitted `.cu` of the 24
classes gly5 launches (`la ≤ lb ≤ 2`, `lP ≤ 3`), and none of these
variants is committed. **B by sums** is the derived form as the
compiler sees it: just before the stores, B's 24 distinct values are set from the
A, AC and CC blocks by the translational rule
(`H_AB = −H_AA − H_AC`, `H_BC = −H_AC − H_CC`, `H_BB = −H_ABᵀ − H_BC`).
This leaves every B accumulation dead, and every store is kept. Its
Hessian matches the shipped one to 1.9e-12. **B stores dropped**
deletes the 45 B-block `atomicAdd`s. Its output is wrong, and it is the
upper bound on any derived form.

| Variant | `ssd2eri3` (nsys) | `explicit pass` | `df_hessian` |
|---|---|---|---|
| As emitted | 11.83 s | 12.05 s | 41.07 s |
| B by sums | 11.41 s | 11.61 s | 39.87 s |
| B stores dropped | 11.27 s | 11.47 s | 39.70 s |

The bound is 0.56 s, 4.8 % of the kernel and 1.4 % of the step. The
derived form gives 0.43 s, 1.0 % of the step, a nearly uniform 3 to 4 %
in each class ((0,1,2) 1.24 to 1.19 s, (1,1,2) 1.23 to 1.18 s). The
step's own difference, 1.2 s, is mostly noise in the cross terms. Most
of a cell's FP64 work is shared by all six blocks: the Hermite tower, U
and the Γ weights. The B tables and their contractions are a small part
of it, so the derived form is not built.

`Y and Z` was the largest row, and nearly all of it the swapped half,
formed for every orbital atom (#2702). The same binary with the
swapped half in a scope of its own, then through `U = X C_o` formed
once a block (`X L`, and `Y and Z` now each atom's Y, Z and swapped
half against W and U into one block, copied once into r), gly5 as
above, one run each on 2026-12-05 at 5faa29ac:

| Scope (count) | Before | After |
|---|---|---|
| `df_hessian` | 47.92 s | 40.20 s |
| `cross terms` | 36.29 s | 28.56 s |
| — `X` (266) | 11.78 s | 11.91 s |
| — `X C` (798) | 1.54 s | 1.56 s |
| — `Y and Z` (798) | 0.77 s, Y and Z alone | 1.61 s, with the swapped half |
| — the swapped half (798) | 13.15 s, from X per atom | 4.40 s, `X L` |
| — `trsm`, `M^x`, `Gram` | 6.65 s, 1.02 s, 1.23 s | 6.67 s, 1.04 s, 1.23 s |

The swapped half was 94 % of the old row; it and Y together now take
6.01 s against 13.92 s, and the step 16 % less. The Hessians differ by
1.9e-12 of the largest element. U was not held: at the default ERI
buffer (2 GiB) holding its 1.35 GB would cut the batch from 12 columns
to about 4, and `[eri] mem_per_gpu = 4 GiB` is past the 3080's
defaulted device cap, so the held path is the cases' alone here. gly10
does not run on the 3080 ("Open").

**The cross terms' pairs in localized orbitals, counted** (#2701).
Exchange's Gram matrix `−2 Σ_ij r^xᵀ_ij r^y_ij` is invariant under a
rotation of the occupied orbitals. In Pipek-Mezey orbitals, dropping a
set of pairs moves it by exactly the dropped pairs' terms. Coulomb's
`t = L⁻¹ g` reads only the diagonal pairs, whose norms are the largest,
so it does not move. The bar is a chosen accuracy, like the screen bars
in "The bars": 1e-6 hartree/bohr² on any element. That is the order of
the default Schwarz screen's bar on the Hessian, and 1e-6 of gly5's
largest element, 0.97.

The count is on the host. PySCF's DF-RHF in the tree's cc-pVDZ /
cc-pVDZ-JKFIT JSON is localized by `pyscf.lo.PM`. Each pair's `r^x_ij`
is formed for every coordinate by the walk's own formula, Y, its
swapped half and `[P on A]` Z from libcint's `int3c2e_ip1`, less
`M^x c_ij`, then L⁻¹. The Gram terms are summed in bins of two pair
measures: the centroids' distance, and the fitted pair norm
`‖L⁻¹ (ij|P)‖`, which the store gives with no derivative integral.
Summed over every bin, they match `df_hessian_reference.py`'s
`cross_terms` on benzene within 7e-8 of 0.42. That gap is the two
scripts' SCF convergence, each run to its own tolerance. gly5 is exact.
gly10 (734 / 3606 / 155) has its pair measures computed, and its error
is gly5's per-pair contribution in each bin times gly10's count there,
summed over the dropped bins. That sum is an estimate, and the larger
side of the true value: on gly5 it gives 9.1e-7 where the dropped bins
measure 8.1e-7.

| Kept pairs | gly5 kept | gly5's largest error, measured | gly10 kept | gly10's largest error, estimated |
|---|---|---|---|---|
| distance ≤ 10 Å | 76.9 % | 5.2e-6 | 46.4 % | 1.9e-5 |
| distance ≤ 12 Å | 84.6 % | 8.1e-7 | 52.8 % | 3.4e-6 |
| distance ≤ 14 Å | 92.1 % | 4.9e-8 | 60.3 % | 3.5e-7 |
| `‖L⁻¹ (ij\|P)‖` ≥ 1e-5 | 76.1 % | 3.2e-6 | 46.3 % | 1.1e-5 |
| `‖L⁻¹ (ij\|P)‖` ≥ 3.2e-6 | 83.6 % | 1.4e-7 | 52.7 % | 5.9e-7 |
| `‖L⁻¹ (ij\|P)‖` ≥ 1e-6 | 90.5 % | 1.7e-8 | 59.8 % | 8.6e-8 |

The decay is slow. On gly5 the largest `‖r^x_ij‖` falls about a decade
every 4 Å: 0.22 within 2 Å, 4.1e-3 at 6 to 8 Å, 3.0e-4 at 12 to 14 Å and
2.4e-6 at 18 to 20 Å. So the bar keeps gly5's pairs out to about 13 Å,
most of a 19 Å chain. The pair norm selects better than the distance:
at about the same error, 1.4e-7 against 2.0e-7, it keeps 83.6 %
(τ = 3.2e-6) where the distance keeps 89.0 % (13 Å). The orbitals can be sorted along the chain's axis. A
batch's kept rows i are then one window, close to the kept pairs: at
12 Å and twelve columns a batch, it is 89.2 % at gly5 and 57.7 % at
gly10.

What it would save, against today's gly5: the release binary at
6a5f050f on the RTX 3080 under the card lock, one run on 2026-12-05,
with gly5's inputs and `[resources]` as above, `sync_stages` on and
`[scf.response] tolerance = 1e-2`. `df_hessian` takes 39.38 s, the cross
terms 27.89 s. The work by kept row is the following. `X L` 4.28 s,
`Y and Z` 1.54 s, `M^x` 1.00 s, `trsm` 6.54 s and `Gram` 1.21 s come to
14.57 s, 37.0 % of the step. `X` (11.67 s) and `X C` (1.51 s) scale with
the columns. At gly5, keeping 83.6 % saves about 2.4 s, 6 % of the step,
so it is not built for gly5. gly10's scopes were not measured then;
#3561's table below has them. Scaled from gly5's by each scope's arithmetic, the four
terms of the issue, `trsm` (`n_aux² n_atom n_occ²`, ×27.1), `Gram`
(×26.8), `M^x` and `Y and Z` (×14.1 each), are about 245 s. At 52.7 %
kept that saves about 116 s, 13 % of the 866 s gly10's `df_hessian`
last took. Fewer rows a column also widen the batch the ERI buffer
holds, so `X L` and the walks, and with them X, shrink too. That
clears the issue's 10 %, and the build is #2767.

**The cross terms over localized pairs, built** (#2767), behind
`[df_hessian] cross_pair_threshold`, absent by default ("The passes", item
2). A batch keeps one window of rows, and a window is set by its
outermost pair at or past τ, so it keeps more than the pairs: on the
count's own gly5 data at twelve columns a batch, τ = 3.2e-6 keeps
83.6 % of the pairs but 97.9 % of the window's rows; on gly10's, 52.7 %
and 70 %. The pair norm is not monotone in the distance, and one far
pair past τ widens a batch's window to it. gly5 as above, the CUDA
release binary at this change on the RTX 3080 under the card lock, one
run each on 2026-12-05, `[scf.response] tolerance = 1e-2`, the key absent
against τ = 3.2e-6:

| Scope (count) | Key absent | τ = 3.2e-6 |
|---|---|---|
| `df_hessian`'s pass (`three-center and cross terms`) | 39.76 s | 39.54 s |
| `cross terms` | 28.17 s | 28.02 s |
| — pairs kept | 6400 | 6336, 99.0 % |
| — `columns up` (7), with the rotation and the window | 0.027 s | 0.245 s |
| — `X L`, `Y and Z`, `M^x`, `trsm`, `Gram` | 4.34, 1.56, 1.01, 6.64, 1.23 s | 4.32, 1.48, 0.95, 6.54, 1.21 s |
| `localization` (Pipek-Mezey, 6 sweeps) | | 0.016 s |

The Hessians differ by 1.9e-10 hartree/bohr², the cross terms by
1.9e-10 of 0.71: at gly5 the window drops almost nothing, as the count
said. gly10 at τ = 3.2e-6, the same binary
and card, one run, at `[resources] device_cap_mib = 7168` and `[scf.response]
max_iterations = 1` (the CPHF then fails after one sweep, after
`df_hessian`): Pipek-Mezey in 6 sweeps, 0.085 s, and the window keeps
16524 of 24025 pairs, 68.8 %, against the count's 70 %. `df_hessian`'s
pass took 734.9 s against 863.4 s
with the key absent, the same binary and config otherwise, the next
run: 128.5 s, 14.9 % of the step, more than the about 76 s the window's
31 % of #2701's 245 s scaled terms gives, its batch's walks over fewer
rows cheaper than their scaling. The exchange cross terms differ by
3.0e-9 of 0.71, Coulomb's by 9.4e-11, against the bar's 1e-6.

**Gathered rows in place of the window** (#2774). A batch now keeps the
rows with a pair at or past τ for one of its columns, wherever they lie,
gathered. That still keeps a row for every column of the batch, so it
does not reach the pairs' 52.7 %: gly10 at τ = 3.2e-6, the same config,
card and lock, the release binary at this change, one run on
2026-12-05, keeps 16011 of 24025 pairs, 66.6 %, against the window's
16524, and `df_hessian`'s pass takes 725.5 s against the window's
734.9 s, 9.4 s, 1.3 %. Its exchange cross term is within 4.7e-9 of the
key absent's, Coulomb's within 1.3e-10, against the bar's 1e-6. What is
left between the rows and the pairs is the batch's twelve columns: a row
is built for all of them when one needs it.

**No default τ.** A default would need a bound, per molecule, on the
dropped pairs' `Σ 2 ‖r^x_ij‖ ‖r^y_ij‖` from what the pass forms, the
pair norms `‖L⁻¹ (ij|P)‖`, and they do not give one. With `r^x_ij =
L⁻¹ (T^x_ij − M^x c_ij)` and `Lᵀ c_ij = L⁻¹ (ij|P)`, the metric's part is
bounded by `‖L⁻¹ M^x L⁻ᵀ‖` times the pair norm, but the three-center
derivative's is not: `(∇i j|P)` is not bounded by `(ij|P)`, which a far
pair's tails can make small by cancellation where the derivative is
not, and a factor from the basis's steepest exponent would bound it only
so loosely that the bound keeps nearly every pair. So the key stays
absent by default, its measured point 3.2e-6.

**The cross terms' gemms against the card's rate** (#3561). Each gemm
stage's multiply-adds, counted from the walk's calls with
`cross_pair_threshold` absent, so one side and every row (`n` the AOs,
`q` the aux functions, `o` the occupied orbitals, `3 n_atom`
coordinates, `w` the walks; U is not held at either size), against the
card's fp64 gemm rate: 435 GFLOP/s, one 6144³ dgemm through
`GpuResources::gemm` on the RTX 3080 (428 at 4096³). gly5 as above, and
gly10 at `[resources] device_cap_mib = 7168`, each with `sync_stages`
and `[scf.response] tolerance = 1e-2`, gly10 also with
`explicit_orbital_hessian = false` and `max_iterations = 1`. `df_hessian`
reads none of the response's keys; at gly10 the CPHF fails after its
one sweep, after `df_hessian`, and a failed run writes no
`timing.json`, so gly10's scopes are its `log_level = "trace"` lines,
from a second run that loaded the first's SCF. The CUDA release binary
at 29b8e016 (after #3557 and #4499) on the RTX 3080 under the card lock,
one run a molecule on 2026-12-21. `df_hessian` took 41.80 s at gly5, the
cross terms 29.33 s in 7 walks of at most 12 columns, and 881.9 s at
gly10, the cross terms 829.6 s in 39 walks of at most 4 columns: the ERI
buffer under the written cap holds a third of gly5's batch. A rate is
the count's flops, two a multiply-add, over the scope's time, and the
share is of the card's rate.

| Scope | Multiply-adds | gly5 count | gly5 time, rate, share | gly10 count | gly10 time, rate, share |
|---|---|---|---|---|---|
| `X` | `ssxeri3`, no gemm | | 11.85 s | | 236.8 s |
| `X C` | `3 q n² o` | 0.128 TFLOP | 1.62 s, 79 GFLOP/s, **18 %** | 1.81 TFLOP | 60.3 s, 30 GFLOP/s, **7 %** |
| `X L` | `3 q n² o w` | 0.898 TFLOP | 4.62 s, 194 GFLOP/s, 45 % | 70.5 TFLOP | 291.4 s, 242 GFLOP/s, 56 % |
| `Y and Z` | `12 q n o²` | 0.108 TFLOP | 1.66 s, 65 GFLOP/s, **15 %** | 1.53 TFLOP | 16.6 s, 92 GFLOP/s, **21 %** |
| `M^x` | `6 q² o²` | 0.266 TFLOP | 1.07 s, 249 GFLOP/s, 57 % | 3.75 TFLOP | 18.8 s, 200 GFLOP/s, 46 % |
| `trsm` | `3 n_atom q² o² / 2` | 2.53 TFLOP | 7.04 s, 359 GFLOP/s, 83 % | 68.4 TFLOP | 175.4 s, 390 GFLOP/s, 90 % |
| `Gram` | `(3 n_atom)² q o²` | 0.310 TFLOP | 1.31 s, 236 GFLOP/s, 54 % | 8.31 TFLOP | 29.5 s, 282 GFLOP/s, 65 % |
| `explicit pass` | `ssd2eri3` | | 12.45 s | | 52.2 s |

**`X C` as one gemm, on the RTX A6000** (#4520). One launch,
`fb_transpose_squares`, puts each coordinate's X with its contracted
index n outermost after `ssxeri3`, in the scope `X^T`, and `X C` is
then one `(nb n) × jb × n` gemm a coordinate. The card's fp64 gemm rate
is 552 GFLOP/s, one 6144³ dgemm through `GpuResources::gemm` on the RTX
A6000 under the card lock (543 in a first run, 543 at 4096³), so 40 %
is 221 GFLOP/s. gly5 as in the table above, the CUDA release binary at
d857fa10 before and with the change after, one run each on 2026-12-22;
the Hessian printed the same to its last digit (max |H| 0.9703733,
sum rule 2.90e-4). `df_hessian` took 35.88 s before and 35.62 s after.

| Scope (gly5, 7 walks × ≤12 columns, 798 calls) | Before | After |
|---|---|---|
| `X C`, 0.128 TFLOP | 1.359 s, 94 GFLOP/s, 17 % | 0.749 s, 171 GFLOP/s, **31 %** |
| `X^T` (266 launches) | | 0.142 s |
| `X C` with `X^T` | | 0.891 s, 144 GFLOP/s, **26 %** |

gly5 stays under 40 %: at its 12 columns the library's one gemm runs at
about 200 GFLOP/s, against 560 for the same product in pieces of 4
columns, by a by-hand bench of the walk's shapes (`n` 379 and 734, `nb`
70, `jb` 4 and 12; not committed). At gly10's 4 columns the bench's
one gemm runs at 576 GFLOP/s (104 %) and its transpose at 0.89 ms a
coordinate, a 734² × 70 square, so `X C` with `X^T` comes to about
214 GFLOP/s there (39 %), against 37 GFLOP/s for the strided batch.
gly10 was not run end to end on this card.

**`Y and Z` without Z or a `geam`, on the RTX A6000** (#4521). The
orbital atoms cover every m, so aux atom B's own block is the other
atoms' blocks negated and summed, and neither Z nor B's own Y is
formed: each other atom's −Y (a strided batch over the columns) and
swapped half (a gemm) go into one buffer of every side's and
coordinate's blocks on B's rows, one `copy_2d` puts it into r, and B's
own is that buffer against a vector, one strided batch a side. That
halves the arithmetic, to `6 q n o²` less B's own m, and takes the
`geam` and B's own terms out, about 70 launches a call where there were
116. The buffer is `3 n_atom` times the one it replaces, `sides 3
n_atom nb o w` doubles at `nb` B's rows and `w` the batch's columns. The
same card, gly5 and binaries as above, before the binary #4520 timed as
its after, one run each on 2026-12-22; the Hessian printed the same
(max |H| 0.9703733, sum rule 2.90e-4). `df_hessian` took 36.00 s before
and 35.20 s after. The calls are 1,064 after, the coordinates' 798 and
a closing one a block.

| Scope (gly5) | Before | After |
|---|---|---|
| `Y and Z` | 0.929 s | 0.639 s |
| at `12 q n o²`, 0.108 TFLOP | 116 GFLOP/s, 21 % | 169 GFLOP/s, **31 %** |
| at the work done, about 0.054 TFLOP | | 85 GFLOP/s, **15 %** |

gly5 stays under 40 % either way: the stage is launch-bound, about
56,700 launches at some 11 µs each, each a product of `nb × ob × wa` or
`(nb ob) × jb × wa` at an atom's `wa` of 5 or 14 functions. Fewer
launches need the atoms folded into one call a coordinate, and the
atoms' rows are uneven, so that is a grouped or pointer-array batched
gemm, which `GpuResources` does not wrap, or a kernel of its own.
gly10 was not run.

Two stages run under 40 % of the rate, and both are launch-shaped
(#4520, #4521).
`X C` was a strided batch of `n` products of `nb × jb × n`, `jb` the
walk's 12 or 4 columns, one call per aux atom, coordinate and walk
(8,541 at gly10), so its rate fell as the batch narrowed; since #4520 it
is one `(nb n) × jb × n` gemm a coordinate over X transposed in place
(`X^T`, below). `Y and Z` was,
for each orbital atom against each aux atom, a small strided batch and
a gemm a term and a `geam` into r, about 116 launches a call of the
scope, some 93,000 at gly5; since #4521 it is two launches for each
other atom, without Z or the `geam` (above). The rest run at 45 to 90 % of the rate,
and only a cheaper count moves them:

- **`trsm`**, at the rate, is `L⁻¹` over every pair's `3 n_atom`
  columns; it needs a cheaper count, and fewer pairs
  (`cross_pair_threshold`, which keeps 68.8 % of gly10's) is the one
  built.
- **`X L`**, `U = X C_o` formed again every walk, is the one count with
  the walks in it: 70.5 TFLOP at gly10's 39 walks, 33 % of the step. It
  needs a cheaper count: held over the walks (the held U, `3 n q o`
  doubles, 1.35 GB at gly5 and 9.85 GB at gly10) it is one walk's
  1.8 TFLOP, and a wider batch cuts it in proportion.
- **`Gram`** and **`M^x`**, at half the rate or more, are 3 % and 2 %
  of gly10's step.

`X`, the kernel, is 27 % of gly10's step and 28 % of gly5's; the
explicit pass is 30 % of gly5's and 6 % of gly10's.

**`X C` after the transpose, on the RTX 3080** (#4520). gly5 and gly10
as in "The cross terms' gemms against the card's rate" above, the CUDA
release binary at 012785d4e on the RTX 3080 under the card lock, one
run a molecule on 2026-12-22, against that table's 29b8e016 as before;
gly10's CPHF failed after its one sweep as planned, so its rows are the
scope tree its `log_level = "trace"` run printed, which `timing.json`
would hold. The gly5 Hessian printed the same (max |H| 0.9703733, sum
rule 2.90e-4). The cross terms took 27.41 s at gly5 after against
29.33 s, and 786.2 s at gly10 against 829.6 s.

| Scope | gly5 before | gly5 after | gly10 before | gly10 after |
|---|---|---|---|---|
| `X C` (798; 8,541 calls) | 1.62 s, 79 GFLOP/s, 18 % | 0.961 s, 133 GFLOP/s, **31 %** | 60.3 s, 30 GFLOP/s, 7 % | 4.44 s, 408 GFLOP/s, **94 %** |
| `X^T` (266; 2,847 launches) | | 0.148 s | | 6.85 s |
| `X C` with `X^T` | | 1.109 s, 115 GFLOP/s, 27 % | | 11.28 s, 160 GFLOP/s, 37 % |

At gly10's 4 columns the one gemm is at the rate, and `X^T`, a copy of
X, is the larger part. gly5's 12 columns stay at a third of it, so the
same product was timed by hand in pieces of `w` columns (not
committed): `cublasDgemm` and `hipblasDgemm` called directly, which
`GpuResources::gemm` calls, `(nb n) × jb × n`, all three operands
untransposed, 20 repeats on the RTX 3080 and 5 on the gfx1200 (ROCm),
each card under its lock, the 4096³ dgemm 437 and 443 GFLOP/s there.

| `n`, `nb`, `jb` | RTX 3080, one gemm | RTX 3080, pieces of 4 | gfx1200, one gemm | gfx1200, pieces of 4 |
|---|---|---|---|---|
| 379, 70, 12 | 156 GFLOP/s | 367 GFLOP/s | 70 GFLOP/s | 24 GFLOP/s |
| 734, 70, 12 | 163 | 464 | 80 | 27 |
| 379, 14, 12 | 314 | 166 | 62 | 21 |
| 734, 14, 12 | 123 | 348 | 66 | 22 |
| 379, 70, 4 | 426 | | 24 | |
| 734, 70, 4 | 455 | | 27 | |

No width suits both cards. On the gfx1200 a call takes the same time
at any width to 12 columns, so pieces cost their count, three times the
one gemm's time at 4; on the RTX 3080 pieces of 4 win 2.4 to 2.8 times
at `nb` 70 and lose 1.9 times at `n` 379, `nb` 14, and pieces of 6
fall to 64 to 81 GFLOP/s at three of the four. Nor does `Wᵀ = Cᵀ Xᵀ`, both
operands transposed: 129 to 163 GFLOP/s at 12 columns and 29 to 54 at 4
on the RTX 3080, the one gemm's own on the gfx1200. So the walk keeps one
gemm a coordinate.
