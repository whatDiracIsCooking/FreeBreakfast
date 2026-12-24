# curves — two double bonds, local against dense

`src/bin/mr_curve.rs` (#6329). The tables of errors, the jumps and what makes
them are in the README, "Curves"; here is how they are made, what each point
chose, and the other ways to hold a choice. Nothing here is gated.

## The points

`reference/data/curves/` (its README has the energies): ethylene's twist in
cc-pVDZ, 0° to 90° by 10, and 1-butene's double bond at 1.00 to 2.20 times its
length by 0.15, 6-31G; CAS(2,2), each point's CASSCF started from the one before
it. The generator asserts that the occupied and the active spaces of two
neighbours overlap, so that one solution is followed.

The dense energy is this pipeline's at `zero()`, minutes less a point than
`reference/dense.py`. At the five points `dense.py` was run at the two differ by
−2.5e-12, −2.4e-12, 1.1e-11 (ethylene, 0°, 10°, 80°), −1.9e-12 and 2.7e-11
hartree (butene, 1.00, 2.20); the bar is 1e-8, `tests/energy.rs`'. The dense
method keeps 37,933 functions at every point of ethylene and 112,053 at every
one of butene: the metric's cut does not move on either curve.

## What is held

An LMO is followed from a point to the next by its overlap, over 0.7 in
magnitude, or the run stops. Then a choice is named by the first point's LMOs:

- **Free**: every choice is made anew.
- **Region**: R is the first point's. It is shown only where the free run's R
  moves: butene at the defaults.
- **First**: R, every pair's class and the size of every space are the first
  point's (`Spaces::at_counts`, `spaces.md`). The first point is then the free
  run's own, and it gives that energy again to every figure.
- **Most**, the README's "held": R and the strong pairs are the union of the free
  run's, and each space's size is the largest of its sizes.

The classes are held, not the pairs' energies: a pair that is weak is weak at
every point, at that point's SC-LMP2 energy. The domains are not held: neither
the PAOs' (`t_cut_do`), nor the fitting functions' (`t_cut_mkn`), nor the maps'
(`t_cut_c`).

Errors, microhartree:

| Ethylene | Defaults, First | Tight, First |
|---|---|---|
| 0° | 57.7 | 23.5 |
| 10° | 58.0 | 25.2 |
| 20° | 59.3 | 28.0 |
| 30° | 59.0 | 28.9 |
| 40° | 64.4 | 27.9 |
| 50° | 64.5 | 24.2 |
| 60° | 62.6 | 25.1 |
| 70° | 47.1 | 24.0 |
| 80° | 46.0 | 20.9 |
| 90° | 52.6 | 22.0 |
| largest jump | −14.1 | −3.7 |

| Butene | Defaults, Region | Defaults, First | Tight, First |
|---|---|---|---|
| 1.00 | 247.4 | 247.4 | 116.8 |
| 1.15 | 261.6 | 225.7 | 107.1 |
| 1.30 | 238.9 | 216.1 | 100.6 |
| 1.45 | 240.5 | 209.8 | 96.7 |
| 1.60 | 249.5 | 229.4 | 110.8 |
| 1.75 | 227.1 | 226.0 | 91.2 |
| 1.90 | 225.0 | 241.7 | 86.0 |
| 2.05 | 248.3 | 263.6 | 79.5 |
| 2.20 | 271.4 | 320.2 | 100.3 |
| largest jump | −30.7 | 24.5 | 25.8 |

**The first point's sizes are the wrong ones to hold where it is the most
symmetric.** Ethylene's planar point has fewer orbitals than any other in the
active classes, so at 90° they leave ΔE_PNO −138 at the defaults, for −16 at the
most of the curve.

## Which cut makes a jump

Found by taking one cut away in the program and running the curve again. The
largest jump of butene, microhartree:

| | Region held | Most held |
|---|---|---|
| the defaults | −30.7, 1.15 to 1.30 | 28.4, 1.45 to 1.60 |
| `t_cut_mkn` 0 | −21.4, 1.15 to 1.30 | 3.5, 1.45 to 1.60 |
| `t_cut_do` 0 | −31.2, 1.15 to 1.30 | 28.6, 1.45 to 1.60 |
| no pair weak or left out | 28.7, 1.45 to 1.60 | 28.1, 1.45 to 1.60 |

- **1.60 to 1.75, −161.3, free at the defaults**: `t_cut_active`. Two LMOs leave
  R. With R held the same jump is −25.8, and 9.1 with `t_cut_mkn` 0 as well.
- **1.45 to 1.60, 28.4, all held**: `t_cut_mkn`. Atoms join an orbital's fitting
  domain or leave it. Tight does not lower `t_cut_mkn`, and has the same jump,
  24.0 held; at `t_cut_mkn` 0 it is under 1.8 there too.
- **1.15 to 1.30, −30.7, free**: the pairs' classes, two pairs leaving; −11.9
  with every pair strong.
- **Ethylene, 60° to 70°**: −10.8 held, −6.5 with `t_cut_mkn` 0. The rest has no
  cut found for it.

Ethylene has all its 15 pairs strong and all five LMOs in R at every point.

## What each point chose

The free runs. "Orbitals" are summed over the spaces, "kept" over the classes.

### Ethylene

| Point | R | Pairs: strong, weak, left out | Orbitals of the PNO(ij) | of the other spaces | Kept | ΔE_PNO, µEh | ΔE_active, µEh | \|⟨c\|c⁰⟩\| |
|---|---|---|---|---|---|---|---|---|
| defaults, 0° | 5 | 15, 0, 0 | 406 | 926 | 19,973 | −17.9 | 0 | 0.99929 |
| defaults, 10° | 5 | 15, 0, 0 | 407 | 927 | 20,116 | −20.4 | 0 | 0.99928 |
| defaults, 20° | 5 | 15, 0, 0 | 405 | 940 | 21,584 | −20.4 | 0 | 0.99925 |
| defaults, 30° | 5 | 15, 0, 0 | 406 | 952 | 23,086 | −19.2 | 0 | 0.99920 |
| defaults, 40° | 5 | 15, 0, 0 | 408 | 960 | 23,572 | −20.6 | 0 | 0.99912 |
| defaults, 50° | 5 | 15, 0, 0 | 412 | 959 | 24,078 | −20.8 | 0 | 0.99900 |
| defaults, 60° | 5 | 15, 0, 0 | 412 | 958 | 25,759 | −16.9 | 0 | 0.99884 |
| defaults, 70° | 5 | 15, 0, 0 | 412 | 971 | 26,424 | −17.6 | 0 | 0.99865 |
| defaults, 80° | 5 | 15, 0, 0 | 408 | 971 | 26,192 | −19.0 | 0 | 0.99883 |
| defaults, 90° | 5 | 15, 0, 0 | 408 | 952 | 25,946 | −18.3 | 0 | 1.00000 |
| tight, 0° | 5 | 15, 0, 0 | 518 | 1,003 | 28,431 | −1.4 | 0 | 0.99929 |
| tight, 10° | 5 | 15, 0, 0 | 518 | 1,025 | 31,084 | −1.2 | 0 | 0.99928 |
| tight, 20° | 5 | 15, 0, 0 | 518 | 1,040 | 33,226 | −0.9 | 0 | 0.99925 |
| tight, 30° | 5 | 15, 0, 0 | 518 | 1,040 | 33,810 | −0.8 | 0 | 0.99919 |
| tight, 40° | 5 | 15, 0, 0 | 522 | 1,048 | 34,069 | −0.8 | 0 | 0.99911 |
| tight, 50° | 5 | 15, 0, 0 | 522 | 1,051 | 34,683 | −0.6 | 0 | 0.99900 |
| tight, 60° | 5 | 15, 0, 0 | 514 | 1,027 | 34,179 | −0.7 | 0 | 0.99884 |
| tight, 70° | 5 | 15, 0, 0 | 514 | 1,039 | 34,219 | −0.7 | 0 | 0.99865 |
| tight, 80° | 5 | 15, 0, 0 | 510 | 1,035 | 33,887 | −0.7 | 0 | 0.99884 |
| tight, 90° | 5 | 15, 0, 0 | 502 | 999 | 32,854 | −0.9 | 0 | 1.00000 |

### 1-Butene

| Point | R | Pairs: strong, weak, left out | Orbitals of the PNO(ij) | of the other spaces | Kept | ΔE_PNO, µEh | ΔE_active, µEh | \|⟨c\|c⁰⟩\| |
|---|---|---|---|---|---|---|---|---|
| defaults, 1.00 | 11 | 58, 8, 0 | 1,041 | 2,222 | 29,378 | −46.8 | 0 | 0.99928 |
| defaults, 1.15 | 11 | 56, 10, 0 | 1,033 | 2,208 | 29,349 | −43.2 | 0 | 0.99852 |
| defaults, 1.30 | 11 | 56, 8, 2 | 1,024 | 2,181 | 30,038 | −41.8 | 0 | 0.99743 |
| defaults, 1.45 | 11 | 55, 9, 2 | 1,020 | 2,167 | 29,955 | −41.8 | 0 | 0.99662 |
| defaults, 1.60 | 11 | 55, 7, 4 | 1,014 | 2,107 | 30,015 | −39.2 | 0 | 0.99682 |
| defaults, 1.75 | 9 | 55, 7, 4 | 1,018 | 1,646 | 27,152 | −37.4 | −358.5 | 0.99786 |
| defaults, 1.90 | 9 | 55, 7, 4 | 1,018 | 1,642 | 27,104 | −37.0 | −348.2 | 0.99890 |
| defaults, 2.05 | 9 | 54, 8, 4 | 1,018 | 1,631 | 26,887 | −35.3 | −341.4 | 0.99957 |
| defaults, 2.20 | 9 | 54, 8, 4 | 1,018 | 1,623 | 26,879 | −34.9 | −337.0 | 0.99983 |
| tight, 1.00 | 11 | 58, 8, 0 | 1,488 | 2,689 | 51,354 | −4.3 | 0 | 0.99928 |
| tight, 1.15 | 11 | 56, 10, 0 | 1,486 | 2,663 | 51,097 | −3.7 | 0 | 0.99851 |
| tight, 1.30 | 11 | 56, 8, 2 | 1,450 | 2,587 | 50,765 | −3.8 | 0 | 0.99743 |
| tight, 1.45 | 11 | 55, 9, 2 | 1,439 | 2,560 | 50,203 | −3.6 | 0 | 0.99661 |
| tight, 1.60 | 11 | 55, 7, 4 | 1,402 | 2,486 | 49,723 | −3.5 | 0 | 0.99681 |
| tight, 1.75 | 11 | 55, 7, 4 | 1,412 | 2,493 | 49,786 | −3.4 | 0 | 0.99783 |
| tight, 1.90 | 11 | 55, 7, 4 | 1,418 | 2,475 | 49,807 | −3.1 | 0 | 0.99888 |
| tight, 2.05 | 11 | 54, 8, 4 | 1,413 | 2,464 | 49,149 | −2.9 | 0 | 0.99952 |
| tight, 2.20 | 11 | 54, 8, 4 | 1,405 | 2,439 | 48,384 | −3.0 | 0 | 0.99983 |

## DLPNO-CCSD

`../ccsd` over the point's own DF-RHF, at the same cutoffs. RHF is not followed
along the curve. Its errors, microhartree, at the tight cutoffs: ethylene 4,196
at 0°, 14,908 at 80° and 103,837 at 90°; butene 2,892 at 1.00, 13,803 at 1.75
and 7,669 at 2.05. At 2.20 it does not converge in 60 updates at either.
