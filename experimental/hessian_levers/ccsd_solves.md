# `ccsd_solves`: DF-CCSD's first-order solves in fewer sigmas

Issue #7859. `ccsd_hessian_amplitudes` solves A t^x = −ξ^x for every
coordinate and field component by Jacobi steps with DIIS, one right sigma a
turn. On benzene that is 706 sigmas and 798 s of a 1209 s Hessian
([`baseline.md`](baseline.md)). This prototype (`src/bin/ccsd_solves/`)
tries a start, a better preconditioner and a repair of the DIIS restart.

**The levers save a sixth of the sigmas: 706 to 587 on benzene, every column
under 1e-9.** Nearly all of it is two things: the last atom's columns follow
from the others by translation, and a DIIS history of 16 in place of 8. No
preconditioner helps benzene. The restart's cause is an absolute pivot test,
and its repair is free but worth under half a sigma a column.

**A larger saving turned up beside them.** The step runs its sigma at the
least memory it can take, 1.12 s each. With 152 MiB more the same sigma takes
0.77 s ("The sigma's own memory").

## The levers

| Name | What |
|---|---|
| `today` | `amplitudes::solve` itself |
| `copy` | The copied loop with no lever |
| `gram` | The restart's repair: the DIIS Gram times 1/\|newest update\|² |
| `space<n>` | A DIIS history of n pairs; today's is 8 |
| `start` | t⁰ = Σ_j c_j t_j over the columns already solved. It leaves the residual ξ − Σ_j c_j ξ_j, so the c that make it least cost dots and no sigma |
| `coulomb`, `exchange`, `phi` | Terms of A's diagonal added to D: (aa\|bb) + (ii\|jj) less the four (ii\|aa); 2 (ia\|ia) a pair; Φ's diagonal |
| `ring` | D replaced by the particle-hole block M_ia,kc = (ε_a − ε_i) δ + 2 (ia\|kc) − (ik\|ac): M X + X M = r on the doubles and M x = r on the singles, solved in M's eigenvectors |

The stop is today's in every variant: the largest element of r/D, D the
orbital energies' own, under 1e-9. With another preconditioner the solve
returns the t whose residual passed. Without that, `coulomb` and
`phi+coulomb+exchange` ended at 2.2e-9 on formaldehyde: today's loop takes
one more DIIS step after the test, which is safe only for D.

## The DIIS restart's cause

**A test of an absolute size on a system whose entries shrink.**
`recipes/kernels/diis/diis_solve.cu` calls the bordered system singular when
a pivot is under `kSingularPivot` = 1e-14. The entries are dots of updates,
so they fall as |δt|². In `copy`, over both molecules, |δt| at the restart is
8.9e-9 to 9.0e-8 and the least pivot 2.9e-16 to 9.5e-15. With every update
scaled to unit norm, the same subspace's least pivot is 0.065 to 0.40: it is
not singular. Three of formaldehyde's columns:

| Column | Turn | \|δt\| | Largest held | Least pivot | At unit norms |
|---|---|---|---|---|---|
| C x (0) | 17 | 7.2e-8 | 4.5e-5 | 6.6e-15 | 0.18 |
| O x (3) | 17 | 3.5e-8 | 3.7e-5 | 1.6e-15 | 0.19 |
| field x (12) | 20 | 1.2e-8 | 7.5e-6 | 4.5e-15 | 0.07 |

Every column restarts once, as in the baseline. Scaling the Gram removes
every restart in every case run here. It is one factor in the Gram gemm's
alpha, with no wait and no byte. It saves little, 0.3 sigmas a column on
formaldehyde and 0.4 on benzene: the loop rebuilds its subspace in a few turns.

**The same solve serves every user of `fb-recipes`' `Diis`.** Any loop that
converges its error vector to about 1e-7 in norm can restart the same way.
A port belongs in `Diis` or the kernel, as a pivot test relative to the
newest diagonal element, and not in this one loop.

## Measured

CUDA, the RTX 3080 (fp64 at 1/64 of fp32), cc-pVDZ / cc-pVDZ-JKFIT, the
frozen core on. The crates are 38adbe8d9's. Each row is one run, under
the card's lock; `copy` ran again as the reference of later runs, and
`coulomb+exchange` once more on formaldehyde to count its columns under the
bar (15 of 15). Error is t^x's largest difference from today's over today's
largest element; a solve to 1e-9 in r/D leaves about 1e-8 in it. Bytes are
the solve's own, the sigma's tenants included.

**Formaldehyde**, all 15 columns (q 186, o 6, v 30):

| Variant | Device scratch, MiB | Host, MiB | Sigmas a column | Sigmas | Restarts | Seconds | Largest \|r/D\| | Largest \|r\| | Error |
|---|---|---|---|---|---|---|---|---|---|
| `today` | 17.0 | 5.4 | 21.33 | 320 | not reported | 3.031 | 4.9e-10 | 2.8e-10 | — |
| `copy` | 17.0 | 5.4 | 21.33 | 320 | 15 | 2.949 | 4.9e-10 | 2.8e-10 | 0 |
| `gram` | 17.0 | 5.4 | 21.07 | 316 | 0 | 2.918 | 5.3e-10 | 3.0e-10 | 3.5e-9 |
| `space16` | 21.0 | 5.4 | 19.73 | 296 | 15 | 2.782 | 2.9e-10 | 2.2e-10 | 5.4e-9 |
| `start` | 17.0 | 8.4 | 17.27 | 259 | 15 | 2.397 | 5.9e-10 | 3.4e-10 | 7.2e-9 |
| `coulomb+exchange` | 17.3 | 5.4 | 19.60 | 294 | 15 | 2.715 | 1.00e-9, under it | 6.0e-10 | 5.1e-9 |
| `phi+coulomb+exchange` | 17.3 | 5.4 | 19.93 | 299 | 15 | 2.760 | 9.6e-10 | 1.3e-9 | 1.4e-8 |
| `ring` | 17.5 | 5.4 | 21.00 | 315 | 15 | 3.045 | 9.1e-10 | 7.0e-10 | 6.7e-9 |
| `gram+space16` | 21.0 | 5.4 | 18.60 | 279 | 0 | 2.609 | 2.7e-10 | 2.4e-10 | 5.3e-9 |
| `gram+space24` | 25.0 | 5.4 | 18.53 | 278 | 0 | 2.608 | 2.4e-10 | 2.2e-10 | 5.3e-9 |
| `gram+coulomb+exchange` | 17.3 | 5.4 | 18.47 | 277 | 0 | 2.562 | 9.96e-10 | 7.9e-10 | 7.1e-9 |
| `gram+coulomb+exchange+space16` | 21.3 | 5.4 | 17.60 | 264 | 0 | 2.500 | 9.97e-10 | 7.7e-10 | 5.5e-9 |
| `gram+ring+space16` | 21.5 | 5.4 | 18.40 | 276 | 0 | 2.673 | 9.6e-10 | 7.3e-10 | 5.2e-9 |
| `gram+start` | 17.0 | 8.4 | 16.93 | 254 | 0 | 2.415 | 5.8e-10 | 4.1e-10 | 3.4e-9 |
| `gram+start+space16` | 21.0 | 8.4 | 14.80 | 222 | 0 | 2.093 | 5.4e-10 | 4.5e-10 | 5.4e-9 |
| `gram+start+coulomb+exchange+space16` | 21.3 | 8.4 | 14.53 | 218 | 0 | 2.050 | 9.7e-10 | 7.5e-10 | 5.5e-9 |
| `gram+start+ring+space16` | 21.5 | 8.4 | 15.07 | 226 | 0 | 2.200 | 9.8e-10 | 7.9e-10 | 6.8e-9 |

Each diagonal term alone, from a first run before the change of the stop:
`phi` 21.33 sigmas a column, `coulomb` 21.80 (one column at 2.2e-9 there, over
the bar), `exchange` 21.93. None was taken to benzene alone.

**Benzene** (q 558, o 15, v 93), eight columns: C1's x, y and z, H1's x, y
and z, and the field's x and z (0, 1, 2, 18, 19, 20, 36, 38). `start` takes
the columns before its own as solved, from the run of all 39.

| Variant | Device scratch, MiB | Host, MiB | Sigmas a column | Sigmas | Restarts | Seconds | Largest \|r/D\| | Largest \|r\| | Error |
|---|---|---|---|---|---|---|---|---|---|
| `copy` | 667.1 | 174.0 | 17.75 | 142 | 8 | 108.3 | 6.0e-10 | 2.8e-10 | 0 (three columns) |
| `gram` | 667.1 | 174.0 | 17.38 | 139 | 0 | 106.4 | 2.7e-10 | 1.3e-10 | — |
| `start` | 667.1 | 694.0 | 17.75 | 142 | 8 | 108.4 + 5.1 | 7.4e-10 | 3.5e-10 | — |
| `coulomb+exchange` | 682.0 | 174.0 | 18.50 | 148 | 8 | 113.5 | 8.8e-10 | 4.4e-10 | 5.1e-9 |
| `gram+start` | 667.1 | 694.0 | 17.25 | 138 | 0 | 105.9 + 4.8 | 4.6e-10 | 2.5e-10 | 2.4e-9 |
| `gram+space16` | 904.8 | 174.0 | 16.25 | 130 | 0 | 99.9 | 2.7e-10 | 1.7e-10 | — |
| `gram+coulomb+exchange` | 682.0 | 174.0 | 17.75 | 142 | 0 | 110.5 | 9.0e-10 | 4.8e-10 | 4.8e-9 |
| `gram+coulomb+exchange+space16` | 919.7 | 174.0 | 16.75 | 134 | 0 | 103.3 | 9.3e-10 | 4.4e-10 | 4.9e-9 |
| `gram+ring+space16` | 934.5 | 174.0 | 15.62 | 125 | 0 | 102.5 | 8.7e-10 | 7.9e-10 | — |
| `gram+start+space16`, from the run of all 39 | 904.8 | 708.8 | 16.13 | 129 | 0 | 99.3 | 2.0e-10 | 1.8e-10 | — |
| `gram+start+coulomb+exchange+space16` | 919.7 | 694.0 | 16.50 | 132 | 0 | 101.9 + 4.7 | 9.8e-10 | 4.6e-10 | 5.1e-9 |

`copy` is two runs, three columns and five; `today` was timed on the three
(40.109 s against `copy`'s 40.303). The other errors are against the first
variant of the same run (`gram`, `start` or `gram+space16`), itself solved to
the same 1e-9. The second number of a `start` row is its host time. It counts
putting the earlier columns in again for each column, which a loop over all
the columns does not do.

**Benzene, all 39 columns**, `gram+start+space16`:

| Run | Device scratch, MiB | Host, MiB | Sigmas a column | Sigmas | Restarts | Seconds | Largest \|r/D\| | Largest \|r\| |
|---|---|---|---|---|---|---|---|---|
| today ([`baseline.md`](baseline.md), inside the step) | — | — | 18.10 | 706 | 39 | 797.8 | — | — |
| today's sigmas at this page's sigma, *derived* | 667.1 | 174.0 | 18.10 | 706 | 39 | 538 | — | — |
| `gram+start+space16` | 904.8 | 708.8 | 15.05 | 587 | 0 | 457.0 | 8.8e-10 | 5.5e-10 |

The derived row is 706 times 0.762 s, the eight columns' `copy`. The step's
own sigma is slower for the reason under "The sigma's own memory". This row's
Host excludes ξ^x's file, which the driver holds whole in every run.

**The bars.**

- `copy` against `today` in one process: t^x equal bit for bit and the same
  turns and sigmas, on formaldehyde's 15 columns and benzene's 0, 2 and 36.
- Every column of every row above meets 1e-9 in the true residual,
  A t^x + ξ^x formed afresh by `Sigma::apply` in fp64 at the returned t^x.
  The largest |r/D| and |r| are in the tables.

## What each lever is worth

- **The start is translation and nothing else.** Σ_A ξ^{A,x} = 0, so the last
  atom's three columns are minus the sums of the others'. Benzene's 33 to 35
  start at 1e-9 of their own size and take one sigma each, against 15 to 17.
  Elsewhere the span of the solved columns leaves 0.61 to 1.0 of ξ^x, and the
  eight columns, none of them the last atom's, take 142 sigmas with `start`
  and 142 without. On formaldehyde 57 of the 62 sigmas `gram+start` saves over
  `gram` are the last atom's. The share is 3 of 3 N + 3 columns, so it falls
  with the molecule: 1 in 5, 1 in 13, and 1 in 61 at 60 atoms.
- **A longer DIIS history** is worth 1.1 sigmas a column on benzene and 2.5 on
  formaldehyde, over `gram`. 24 pairs are no better than 16.
- **The diagonal** is worth 1.7 sigmas on formaldehyde and costs 0.75 on
  benzene. Beside a history of 16 it still costs 0.5 there.
- **The particle-hole block** saves 0.6 sigma over `gram+space16` on benzene,
  and its four gemms a turn cost more than that saves: 102.5 s against 99.9.
- **The repair of the restart** is worth 0.3 and 0.4.

## The sigma's own memory

**The step gives its sigma the least memory it can run in, and that costs
more than all the levers here save.** The same `amplitudes::solve`, benzene's
column 0, 17 sigmas, at four grants, one run each:

| Solve's device scratch, MiB | B̃_vv held on the card | Ladder block | Right block | Seconds | A sigma |
|---|---|---|---|---|---|
| 447.6, the least | no | 11 | 1 | 19.922 | 1.17 s |
| 499.9 | no | 10 | 10 | 14.619 | 0.86 s |
| 599.8 | yes | 15 | 14 | 13.127 | 0.77 s |
| 667.1 | yes | 15 | 15 | 12.886 | 0.76 s |

(A fifth run at a 400 MiB request fell back to the least: 20.061 s.)

The baseline's sigma is 1.12 s, and its 90 `tile` scopes a sigma are two for
each of the 45 block pairs of a ladder block of 11, so it runs at the first
row's cut. `sizing` (`steps/src/steps/ccsd/hessian/amplitudes/cut.rs`) starts
the sigma at its least, takes the most atoms a batch that fit beside it, then
the densities' widest phases, and gives the sigma what is left. 152 MiB more
for the sigma, 7 % of the step's 2 GiB, would take about a third off every
sigma: about 250 s of benzene's 798, *derived*. Fewer atoms a batch would pay
for it, or a larger grant; what that costs elsewhere in the step was not
measured.

## Flops, bytes and the host

- **Flops, all fp64.** None of the levers uses fp32. Benzene's ladder alone
  is 1.84e11 flops a sigma (derived from `LadderPhase::slice`'s three tiles
  and two contractions a block pair: 3 q v⁴ and 2 o² v⁴, each times 1 + w/v
  at w = 15), and that is what a saved sigma saves, with the right phase's
  1.1e11 beside it. The DIIS history's Gram column is
  2 m (o²v² + ov) flops a turn, 6e7 at m = 16. `ring` adds four gemms of order ov
  a turn, 2.2e10 flops, and one syevd of order 1395.
- **Bytes moved.** A saved sigma saves R down and the first-order blocks up.
  `start` sends two columns up a solve, 31 MB on benzene. `gram` and
  `space<n>` move none.
- **Device bytes.** A DIIS pair is two columns, 30 MiB on benzene, so 16
  pairs cost 238 MiB more than 8.
- **Host bytes.** `start` as run keeps every solved t^x and reads every
  ξ^x: 15 MiB a column each, 1.1 GiB for benzene. Today's step keeps
  neither.
- **Host seconds.** `start` took 4.8 s in all over benzene's 39 columns, on 6
  threads of a shared box, and two columns took 2.9 s of it. The diagonal is
  0.015 s once, `ring` 0.36 s once. `gram` and `space<n>` have none.
- **A card with fp64 at 1/2 rate.** The counts carry over unchanged, and
  each saved sigma is a whole one, so the saving should stay the same share
  of the columns' time. This was not measured.

## What a port should take

1. **More memory for the sigma** in `ccsd_hessian_amplitudes`' `sizing`.
2. **The last atom's three columns by translation.** Three running sums of
   t^x, 47 MiB on benzene, and no other column kept; then one sigma each as
   the check, or none. Not the start over every column: it needs 1.1 GiB of
   host and gives no more.
3. **The pivot test made relative**, in `fb-recipes`.
4. **A history of 16** where memory allows. `[ccsd] diis_space` already sets
   it, for the energy's loop too. The sigma should have its bytes first.
5. **No new preconditioner.**

Items 2 to 4 as run take the 39 columns from 538 s (derived) to 457 s. With
item 1 the step's 798 s would come to about 457 s, *derived*: the sigma in the
step was not rerun.

## What is copied, and what is not covered

All at 38adbe8d9, each private there:

- `cc/gpu/src/ccsd/hessian/amplitudes.rs`: `Solver::column`, `update` and
  `device_spans` (`solver.rs`).
- `recipes/gpu/src/diis/ring.rs`: `DiisRing::extrapolate` and `Diis`' cursor
  (`solver.rs`).
- `steps/src/steps/ccsd/hessian/amplitudes/body/stages.rs`: `constants`,
  `blocks`, `rotation` and the head of `amplitudes`; and `host.rs`:
  `transform`, `rotate`, `first_order`, `unpack`, `pack` and `carry`
  (`xi.rs`, which builds ξ^x).

HIP was not run. Columns in one sigma are #7910's, early sigmas in fp32
#7911's. A start from rotations of the molecule was not tried.

```bash
export FB_RUST_BUILD_DIR=$PWD/build-cuda
(cd experimental/hessian_levers && cargo build --locked --release --bin ccsd_solves)
X=experimental/hessian_levers/target/release/ccsd_solves
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$X"' xi tests/data/benzene.xyz <dir>'
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$X"' solve <dir> today,copy 0,2,36'
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$X"' solve <dir> gram+start+space16 all - <t.npy>'
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$X"' solve <dir> start 1,18,38 <t.npy>'
```

`SIGMA_MIB` in the environment sets the solve's device bytes in place of 2 GiB.
