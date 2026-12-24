# residual — the closed-shell and the active part together

`src/residual.rs` (#6325), checked by `tests/residual.rs`.

    let residual = Residual::new(&plan, &casscf, &equations, &spaces, Some(&region))?;
    let point = residual.point(&ci)?;        // once a CI vector
    let gathered = residual.gather(&t);      // once a set of amplitudes
    let r = residual.at(&point, &gathered)?; // raw
    let x = residual.orthogonal(&basis, &r); // Xᵀ r of the active parts

`Residual::new` makes the programs, the overlaps with the region's orbitals
and the places of every key; `point` the fixed nodes at a CI vector. An
iteration is `gather` and `at`, and remakes none of it. `Gathered` has what the
energy takes too: `closed` for `Equations::energy`, `region` for
`crate::effective`.
`Residual::timed` is `at` with the seconds of each part and the program's peak
memory, `Residual::stored` the bytes kept between iterations.

`equations` are `Spaces::equations`, so an LMO's `ia` has one space in both
parts. Without active orbitals the region is `None` and `at` is ccsd's residual.

## What is where

`Amplitudes` holds every number once, for amplitudes and residuals:

| | Where | Residual in |
|---|---|---|
| singles of an LMO in the region | `active`, the first array of its `Sir` part | raw projections |
| the active classes | `active`, one a part of `Spaces::parts` | raw projections |
| singles of an LMO outside | `closed.t1`, which is empty for one inside | ccsd's form |
| doubles of every pair | `closed.t2` | ccsd's form; a weak pair's is empty |

ccsd's form is what `Equations::updated` takes. The two forms are
`reference/closed.py`'s:

    t_ia = t_i^a,   t_ijrs = ½ t_ij^rs
    R_ia = 2 R_i^a,   R_ijrs = 4 R_ij^rs − 2 R_ij^sr,   R_ij^rs = ⅓ R_ijrs + ⅙ R_ijsr

## The sum

With `A` the plan's `active` block over the region, cut to a key's space:

    R_ia, R_ijrs  = the closed-shell part's + A
    R_Sir         = A + γ_tu ΔR_ia  (k = 0),   A − ½ γ_tu ΔR_ia  (k = 1)
    the others    = A
    ΔR_ia         = the closed-shell part's raw R_ia − the region's own

γ is that of the CI vector the residual is at. A pair with an end outside the
region takes no active part; a weak pair inside has its doubles in A's
amplitudes and no residual.

**Why ΔR.** The plain `Sir` overlaps `ia`, `⟨Sir|ia⟩ ~ γ_tu`, so its projection
has γ_tu times all of the singles' closed-shell residual. The part from the
region's own LMOs is in A. What is left is ΔR. X's doubles are normal-ordered,
that is orthogonal to `ia`, and take γ_tu R_ia off again with the whole R_ia; so
with ΔR in, they do not see what is outside. The test changes every
amplitude outside a region of 7 of `butene`'s 11 LMOs: `ia` moves by 0.12, the
plain `Sir` by 0.14 hartree, and the normal-ordered by 2.5e-16.

**The region's own is C[h + f_active] at every order.** The plan's
`region_singles` stops at the second commutator. ccsd's singles do not: they
have one term of the third,

    −2 Σ_kc t_ic F_kc t_ka,   F_kc = Σ_ld [2 (kc|ld) − (kd|lc)] t_ld,

raw. The dense method keeps it out of `Sir`, which is cut at the second
commutator, so it may not reach `Sir` through ΔR. It is added to the region's
own. Without it ΔR_ia is 1.7e-4 hartree with nothing beyond the region, and
`Sir` is off by 1.3e-4 of its norm, at the test's amplitudes. An outside LMO's
share of this term is left in ΔR; it is cubic in the singles.

## F⁰ between LMOs and virtual orbitals

It is zero as far as the CASSCF converged, at most 7.4e-10 hartree in
`h2o_sym`. ccsd takes it as zero, the region's h and the dense method keep it.
Two things follow.

- The region's own `ia` is run with that block of F⁰ taken out of
  `h + f_active`, as the closed-shell part is. Otherwise it stays in ΔR_ia: 1.7e-9
  hartree against the bar of 1e-10, and 1.3e-9 of `Sir`'s norm.
- `ia`'s terms in it, which neither part then has, are added for the region's
  LMOs with the active part:

      2 F_ia + 2 Σ_kc (2 t_ik^ac − t_ik^ca) F_kc − 2 Σ_kc t_ic F_kc t_ka

  Without them `ia` is off the dense one by 1.6e-9 of its norm, with the first
  alone by 7.1e-10, with all by 4.4e-13. They are the counterpart of
  `2 Σ F⁰_ia t_ia` in `effective`'s energy, over the same LMOs.

`Sijrs` has such terms too, all quadratic in the amplitudes. They are left out:
5.1e-11 of the norm at amplitudes up to 0.1, and that is what its row below shows.
So are `ia`'s for an LMO outside.

## Every virtual label has one space

Every operator creates in its virtual labels, so no two amplitudes share one,
and a virtual label of an integral meets one amplitude or the projection. Then
it takes that one's space, and nothing is to be chosen: running A over the
region's orbitals with the amplitudes embedded and cutting the result is the
same as every sum in the keys' own spaces, `P R(P t)`. The second test holds
the cut spaces to complete ones.

ccsd is not so in cut spaces. It carries the singles into the orbitals of a pair
or of another LMO, which do not hold all of them. So **ΔR_ia is the fits' difference
alone only in complete spaces**. In `butene` with every LMO in the region, at the
first-order amplitudes, the largest element, hartree (of R_ia: 1.3e-2 to 1.7e-2):

| | ΔR_ia |
|---|---|
| the defaults | 1.1e-3 |
| default domains, complete spaces | 1.6e-5 |
| complete domains, `t_cut_pno` 1e-7 | 1.1e-3 |
| the same at 1e-8 | 4.5e-4 |
| `zero()` | 9.9e-16 |

It is the closed-shell part's own truncation of the singles, there without an
active space too. The normal-ordered `Sir` does not see it, as shown above.

## Memory and time

The program is chosen in `residual::program` alone. It is the whole one while its fixed
nodes, the integrals of four virtual labels among them, are at most `WHOLE`,
1 GB; a run holds about 4.5 times those (`notes/execute.md`: 2.9 GB for
0.64 GB). A larger region takes `Program::capped`, in the bytes `Room` says
it needs under `CAP`, 8 GB. Given more, a run fills
them and is no faster: 1-hexene in cc-pVDZ, (11, 2, 119), six evaluations and one
`point`, 4 threads of an idle 4-core cloud box, took 4.3 and 4.6 s an evaluation in the
1.47 GB it needs, 4.7 in 3 GB, and 4.5 and 4.9 in the 4.1 GB it fills under 8.
Both read the region's B. The second test runs its complete side under the cap.

Seconds at the default thresholds, optimized test build, 4 threads of a shared
4-core cloud box, load 2 when it began. They are from before V(ij) was made
larger (#6638) and were not made again:

| | `butene` | `hexene` |
|---|---|---|
| region (nc, na, nv), LMOs | (11, 2, 35), 11 of 11 | (11, 2, 53), 11 of 17 |
| `Residual::new` | 1.6 | 1.9 |
| `point` | 0.05 | 0.20 |
| `gather` | 0.003 | 0.007 |
| `at`, of three | 0.24 to 0.29 | 0.73 to 0.79 |
| of which the closed-shell part | 0.13 to 0.14 | 0.44 to 0.47 |

## Results

| Check | Bar | Worst seen |
|---|---|---|
| `h2o_sym`, `zero()`, the committed random c and amplitudes: each class of the raw residual against `reference/dense.py`'s, of its norm | 1e-9 | 5.1e-11 (`Sijrs`; the other ten 5.5e-13) |
| `butene` at the defaults, random c and amplitudes: each class's active part against the complete one projected, of its norm | 1e-11 | 9.6e-15 |
| ΔR_ia at `zero()`, random amplitudes, every LMO in the region: `h2o_sym`, `ethylene_90`, `butene`, hartree | 1e-10 | 4.2e-14 |
| `butene`, 7 of 11 LMOs: what the amplitudes outside move of an LMO's normal-ordered `Sir`, hartree | 1e-11 | 2.5e-16 |
| 1 and 4 threads | equal bits | equal |
| `h2o_cas00`: ccsd's own residual | equal bits | equal |

The checks see a mistake. Planted one at a time: no third-order term fails the
first and the third; ΔR's sign turned, the second and the fourth; the pair
(j, i) not transposed, the first three; F⁰'s block left in the region's own
`ia`, the first and the third; `Srsi`'s amplitudes cut to V(i), the second
alone.
