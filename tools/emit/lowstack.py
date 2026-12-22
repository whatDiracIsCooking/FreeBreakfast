"""The kernel classes the emitters take in a lower-stack form than
FelizJueves's default (#1263).

CUDA reserves a kernel's per-thread stack for every resident thread from
its first launch on (104,448 threads on the RTX 3080), outside the pool,
and `DeviceResources::kKernelStackBytes` keeps room for the binary's
largest stack in every run (cpp-final:src/core/wwr/README.md, "Kernel stacks outside
the pool"). The target is STACK_TARGET bytes a thread. Every class listed
here needed more than that in FelizJueves's default form, read off the
built binary (`cuobjdump --dump-resource-usage`, sm_86) at FelizJueves
2b3c019, and is emitted in the lowest-stack form FelizJueves offers:

- LOWSTACK: `lowstack=True`, the family's low-stack form, which the
  default picks only from a higher `L` floor (`potential_hessian<1,2>`
  17,784 -> 5,296 B; every class here lands under the target), and the
  low-stack `d2s` / `d2t` (unrolled text over `t = 0` tables before,
  `kinetic_hessian<3,3>` 23,192 -> 1,952 B).
- COMPACT: `compact=True`, the low-stack form with its tables holding only
  the reachable `t <= i + j`: `d2eri3`'s bra tables (#1263, `d2eri3<3,3,6>`
  22,560 -> 18,912 B), and the low-stack `d2v`'s and `geri3`'s and every
  `xeri3`'s (#1265). Bitwise the same values. Timed on the RX 9060 XT
  (CH2O cc-pVTZ / cc-pVTZ-acCD-6-6): `geri3` / `xeri3` 0.87-1.01x the dense
  form's time, so every f class over the target takes it; the compact
  `d2v` was 0.98x at `<1,3>`, 1.01x at `<2,3>`, but 1.05x at `<2,2>` and
  1.08x at `<3,3>`, which stay dense (`potential_hessian<3,3>`, 16,912 B,
  is then the largest stack in the binary).
- SHARED: `shared=True`, `d2eri3`'s warp-shared tower (#1265): the bra
  tables and the Hermite tower `R` in shared memory, formed once per bra
  record / record pair instead of once per item, bitwise the per-item form
  (`d2eri3<3,3,6>` 18,912 B before). Its speed depends on the class, so it
  is taken only where it was measured as fast or faster: the RX 9060 XT,
  CH2O cc-pVDZ / cc-pVDZ-JKFIT and cc-pVTZ / cc-pVTZ-acCD-6-6, at most
  1.01x the per-item form's time in every system that launches the class.
  The classes over the target it was slower at, 1.06-2.1x (`<2,2,2>`,
  `<2,2,6>`, `<1,3,6>`, `<2,3,0..2>`, `<3,3,0>`, `<3,3,3>`), stayed
  per-item. SPAN below has since taken ten of its classes and four of
  those.
- SPAN: `span=True`, `d2eri3`'s spanning windows (#1346): the warp-shared
  tower's split with its phases in item space -- windows of 32
  consecutive items that span record pairs and bra records, each spanned
  bra record's tables formed an axis a lane -- bitwise the per-item form.
  It replaces the warp-shared tower, or the per-item form, wherever it was
  the fastest of the three on the RX 9060 XT, the same two systems, the
  median over 9 alternated rounds of paired ratios: 0.75-0.99x the
  per-item form at the 15 classes here, and faster than the warp-shared
  tower at each of them that had it. It was 1.09-1.65x the per-item form
  at `<1,2,4>`, `<1,3,0..3>`, `<2,2,0..2>`, `<2,3,0..2>` on cc-pVTZ /
  acCD (cc-pVDZ / JKFIT's `<2,2,0..3>` were 0.80-0.89x), and slower than
  the warp-shared tower at `<1,2,5>`, `<1,3,3..5>`, `<2,2,3..5>`,
  `<2,3,5>`, which keep their forms. The RTX 3080 is not timed (#1336).

- FUSED: the `fused` lever of FelizJueves's `[p|q]` kernel (its #344),
  `e_hermite`'s low-stack form (#1337): each `[r]^(0)` is contracted into
  `J_p` the moment the recurrence forms it, so one target is live at a
  time instead of all `n_t(L)` of them (`e_hermite<7,6>` 15,808 -> 2,920 B
  stand-alone). It adds a slot's terms one at a time rather than as one
  balanced tree a ket, so it is NOT bitwise the literal kernel; it agrees
  with it to the summation bound (FelizJueves's test_kernel_fused.py).
  It is a speed lever as well, so it is taken at every class where it is
  at most 1.01x the literal kernel's time (#1345), not only over the
  target. Timed on the RX 9060 XT (hipcc 7.2.4, synthetic records, 1024
  bras x 1024 kets to L = 9 and 256 x 256 above, `tau = 0`; the median of
  5 and of 11 alternated runs): 0.29-0.41x at the four over the target and
  at (4,6), 0.67-0.95x from L = 5 up, and level (0.98-1.00x) at the low
  classes and wherever `lq = 0`, where one term reaches each slot and the
  two forms agree bitwise. It is slower at (2,2), 1.06x, and over 1.01x in
  a run at (2,1) and (7,0), which keep the literal kernel. The RTX 3080 is
  not timed (#1336).

AT G (#2384): the top classes of the derivative families at g orbitals
and aux l = 8, emitted at FelizJueves f328749 and read off the same way
(sm_86, each object device-linked alone; gfx1200, the code object's
private segment), before #2385 raises the ladder. Every form of every one
is over the target, so each takes the lowest-stack form offered: COMPACT
for `geri3` / `xeri3` at `<3,4,8>`, `<4,4,7>`, `<4,4,8>` (`ssgeri3<4,4,8>`
28,832 -> 24,496 B, `ssxeri3` 28,128 -> 23,536 B), and SPAN for
`d2eri3` there (`ssd2eri3<4,4,8>` 40,736 B compact, 16,272 B warp-shared,
16,208 B spanning). Only stack picked them; the warp-shared tower is
within 1% of SPAN's stack at `<4,4,8>` with half its shared memory.
`d2eri3` at `<2,4,4>`, `<3,4,6>`, `<4,4,4>` and `<4,4,8>` was then timed
in both forms (#2481), by SHARED's rule on two cards: the tower is taken
only where it was at most 1.01x the spanning windows' time on the RTX 3080
and on the gfx1200 (RX 9060 XT), in every system (ZnH2 and a Zn4
tetrahedron, cc-pVTZ / cc-pVTZ-acCD-6-6), each the median of 5 launches
of one run. `<2,4,4>` (0.74-0.90x) and `<4,4,4>` (0.62-0.67x) take it
(`_G_D2ERI3_SHARED`); `<4,4,8>` (1.09x on the 3080) and `<3,4,6>` (1.08x
on the 3080 in ZnH2, though 0.59-0.73x elsewhere) keep SPAN.
Their neighbours `<2,4,5..8>`, `<3,4,5..7>` and `<4,4,5..7>` were timed
the same way (#2689, one launch a class in Zn4): `<2,4,5>`, `<2,4,6>`
and `<3,4,5>` (0.72-0.90x everywhere) take the tower too; the other
seven are 0.58-0.83x in Zn4 on both cards but 1.05-1.12x on the 3080 in
ZnH2, where each has 200 cells or fewer, and keep SPAN, as does every
class not timed. No cell count alone parts the two outcomes (`<4,4,7>`
wins at Zn4's 160 cells, `<3,4,6>` loses at ZnH2's 200), so the form
stays one a class. docs/measured/hessian.md, "The kernels", has the tables.
`ssgeri3` / `ssxeri3` at `<4,4,7>` and `<4,4,8>` stay over
2 GiB / 104,448 threads = 20,560 B in every form (FelizJueves#779), and
fit the 3080's device margin since its floor became 4 GiB, 41,120 B
(#2473); docs/hessian.md, "The kernels", has the table.
#2385 read every other class the g ladder adds (`lb = 4` or `lP` = 7, 8)
the same way, in every form, and placed it by the same rule: a class
within the target in its default form keeps it, every other takes its
lowest-stack form. That is COMPACT for 40 `geri3` and the same 40 `xeri3`
classes (`_G_ERI3`), up to `<4,4,8>`'s 24,496 B, and SPAN for every
`d2eri3` class it adds but `<0,0,7>`, `<0,0,8>`, `<0,1,7>`, `<0,1,8>`
(`_G_D2ERI3`), up to 16,208 B, where the per-item default reaches
45,408 B at `<4,4,8>`, past the 3080's 41,120 B bar. The five of them
timed faster in the warp-shared tower (#2481, #2689, above) take it
instead, at more stack, by decision, for the speed: `<2,4,4>` 3,800 ->
7,848 B, `<2,4,5>` 4,480 -> 8,160 B, `<2,4,6>` 5,016 -> 8,656 B,
`<3,4,5>` 5,456 -> 10,768 B, `<4,4,4>` 6,048 -> 12,528 B (sm_86), under
the family's largest, the per-item `<2,3,2>`'s 16,816 B.

TWO_CENTRE (#2803): `dneri3`'s two-centre form (FelizJueves#789,
`two_centre=True`), a speed lever as FUSED is: only the 56 components
without an aux slot are contracted, the other 109 formed in the scatter by
`d/dC = -(d/dA + d/dB)`, with the same name, parameters, scatter and
accumulator. FreeBreakfast#2795's probe measured it at 0.52x the
165-component form at `<3,3,4>` on the RTX 3080, so every `ssd3eri3`
class takes it. Which classes take the spanning windows is FelizJueves's
default, `dneri3_span`: `<3,4,8>` and every `<4,4,*>`, whose per-item
stack passes the 41,120 B bar. Every class is over the target in every
form, up to `<3,4,7>`'s 39,008 B (sm_86, two-centre, per-item), the
binary's largest; docs/cubic.md, "The kernels", has the table.

The classes over the target that no form brings under it (the per-item
`d2eri3`s above, the low-stack `geri3` / `xeri3` / `gk` /
`d2v` at f, `kb<2,2,2,*>`, `d2metric<6,6>`, `eri3<3,3,6>`) keep their form;
the largest of them all sets `kKernelStackBytes`, which ctest's
`core_kernel_stack_bound` holds to the built binary.

Every other class is emitted exactly as FelizJueves's default builds it.
For a per-item `d2eri3` class with `la >= 1` or `lb = 0` that default now
holds a second form in the same kernel, a record pair a lane where a cell
is deep (FelizJueves's `d2eri3_pair_lane`, #2541), at 1.3-1.9x the stack:
twenty such classes are over the target, up to `ssd2eri3<2,3,2>`'s
16,816 B, by decision, for the speed (docs/measured/hessian.md, "Deep
contractions").
"""

from __future__ import annotations

STACK_TARGET = 8192

# family -> the classes emitted with lowstack=True.
LOWSTACK: dict[str, frozenset[tuple[int, ...]]] = {
    "overlap_hessian": frozenset({(3, 3)}),
    "kinetic_hessian": frozenset({(2, 2), (2, 3), (3, 3)}),
    "potential_hessian": frozenset({(0, 3), (1, 2)}),
    "potential_gradient": frozenset({(2, 2)}),
    "gjab": frozenset({(2, 2)}),
    "gk": frozenset({(2, 2, 0, 0)}),
    "eri3": frozenset({(1, 2, 5), (1, 3, 3), (1, 3, 4), (2, 2, 3)}),
    "gmetric": frozenset({(3, 6), (4, 5)}),
    "geri3": frozenset({(1, 2, 1), (2, 2, 0)}),
    "d2metric": frozenset({(4, 4)}),
}

# family -> the classes emitted with compact=True (low-stack by default).
_F_ERI3 = frozenset({(3, 3, lP) for lP in range(7)} | {(2, 3, 5), (2, 3, 6)})
# The g and l = 7, 8 classes over the target in their default form (module
# docstring, AT G), read off the build at #2385: geri3's and xeri3's are the
# same 40, compact the lowest-stack form of each.
_G_ERI3 = frozenset(
    {(la, 4, lP) for la in (2, 3, 4) for lP in range(9)}
    | {(1, 4, lP) for lP in (5, 6, 7, 8)}
    | {(0, 4, 8)}
    | {(la, lb, lP) for la, lb in ((1, 3), (2, 2), (2, 3), (3, 3)) for lP in (7, 8)}
)
# d2eri3's: every class #2385 adds but (00|7), (00|8), (01|7), (01|8), the
# spanning windows the lowest-stack form of each.
_G_D2ERI3 = frozenset(
    {(la, lb, lP) for la in range(5) for lb in range(la, 5) for lP in range(9)}
    - {(la, lb, lP) for la in range(4) for lb in range(la, 4) for lP in range(7)}
    - {(0, 0, 7), (0, 0, 8), (0, 1, 7), (0, 1, 8)}
)
COMPACT: dict[str, frozenset[tuple[int, ...]]] = {
    "potential_hessian": frozenset({(1, 3), (2, 3)}),
    "geri3": _F_ERI3 | _G_ERI3,
    "xeri3": _F_ERI3 | _G_ERI3,
    "d2eri3": _G_D2ERI3
    | frozenset(
        {(0, 3, lP) for lP in (5, 6)}
        | {(1, 2, lP) for lP in (4, 5, 6)}
        | {(1, 3, lP) for lP in range(7)}
        | {(2, 2, lP) for lP in range(7)}
        | {(2, 3, lP) for lP in range(7)}
        | {(3, 3, lP) for lP in range(7)}
    ),
}


# d2eri3's g classes timed faster in the warp-shared tower than in the
# spanning windows on both cards (module docstring, AT G).
_G_D2ERI3_SHARED = frozenset({(2, 4, 4), (2, 4, 5), (2, 4, 6), (3, 4, 5), (4, 4, 4)})

# family -> the classes emitted with shared=True (over compact tables).
SHARED: dict[str, frozenset[tuple[int, ...]]] = {
    "d2eri3": frozenset(
        {(1, 3, lP) for lP in (3, 4, 5)}
        | {(2, 2, lP) for lP in (3, 4, 5)}
        | {(2, 3, 5)}
        | _G_D2ERI3_SHARED
    ),
}


# family -> the classes emitted with span=True (over compact tables).
SPAN: dict[str, frozenset[tuple[int, ...]]] = {
    "d2eri3": frozenset(
        {(0, 3, 5), (0, 3, 6), (1, 2, 6), (1, 3, 6), (2, 2, 6)}
        | {(2, 3, lP) for lP in (3, 4, 6)}
        | {(3, 3, lP) for lP in range(7)}
        | (_G_D2ERI3 - _G_D2ERI3_SHARED)
    ),
}


# family -> the classes emitted with two_centre=True: every ssd3eri3
# class (module docstring, TWO_CENTRE), its ladder FelizJueves's d3 one.
TWO_CENTRE: dict[str, frozenset[tuple[int, ...]]] = {
    "dneri3": frozenset(
        {(la, lb, lP) for la in range(5) for lb in range(la, 5) for lP in range(9)}
    ),
}


# family -> the classes built with the `fused` lever in their Spec.
FUSED: dict[str, frozenset[tuple[int, ...]]] = {
    "e_hermite": frozenset(
        {(lp, lq) for lp in range(8) for lq in range(7)} - {(2, 1), (2, 2), (7, 0)}
    ),
}


def levers(family: str, cls: tuple[int, ...]) -> tuple[str, ...]:
    """The Spec levers that pick `cls`'s form in `family`: empty for
    FelizJueves's default."""
    return ("fused",) if tuple(cls) in FUSED.get(family, ()) else ()


def forced(family: str, cls: tuple[int, ...]) -> dict[str, bool]:
    """The keyword arguments that pick `cls`'s form in `family`'s builder:
    empty for FelizJueves's default."""
    out: dict[str, bool] = {}
    if tuple(cls) in LOWSTACK.get(family, ()):
        out["lowstack"] = True
    if tuple(cls) in COMPACT.get(family, ()):
        out["compact"] = True
    if tuple(cls) in SHARED.get(family, ()):
        out["shared"] = True
    if tuple(cls) in SPAN.get(family, ()):
        out["span"] = True
    if tuple(cls) in TWO_CENTRE.get(family, ()):
        out["two_centre"] = True
    return out
