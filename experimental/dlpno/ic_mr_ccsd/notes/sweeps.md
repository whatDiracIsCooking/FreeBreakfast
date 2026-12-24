# sweeps — the thresholds, and what the region leaves out

`src/bin/mr_sweeps.rs` (#6328). Nothing here is gated.

    cargo run --release --locked --bin mr_sweeps -- <case> <sweep>...

One invocation, each under 30 minutes, is one or more of `pno`, `singles`,
`pairs`, `domains`, `region`, `presets` and `edge` on one case. The tables are the
README's "Accuracy".

## One threshold at a time

E is held to the dense method's relaxed energy (`reference/data/<case>/dense.json`).
`t_cut_pairs` moves with ccsd's two cutoffs that are fractions of it. A point
whose solve does not converge is a row with the error and no number.

The region is also held to the same cutoffs with every LMO in it
(`t_cut_active` 0): that difference is the region's alone, where the one to the
dense method has every other cut's error in it, of the other sign.

## The region's edge

A pair with an end outside the region takes no active part. `edge` measures what
that costs twice, over the regions that `t_cut_active` 1e-3 to 1e-5 choose.

**By the energy.** Three solves:

1. the region R;
2. the same choice, its active classes still R's, with the orbitals and the
   integrals of every LMO: every pair takes its active part and gives its doubles
   to the active classes' equations;
3. every LMO in the region.

1 less 2 is what the outer pairs miss, 2 less 3 what the outer LMOs' active
classes do past `ΔE_active`.

**By the residual.** At the amplitudes of 3, the active part A of a strong pair's
residual, in ccsd's form, is the residual less the closed-shell part's. A change
of the residual by A moves t by −A/D, and as t is −K/D the energy moves, to
first order, by

    E(A) = Σ_{i≤j} (2 − δ_ij) Σ_rs A_ij^rs (2 t_ij^rs − t_ij^sr)

It is made at three sets of amplitudes: those with no label outside R alone,
with the closed-shell ones of the outer LMOs, and all. In the first, the outer
orbital of the pair is on an integral.

## Results

The energies are the README's. With no outer amplitude means none with a label
outside R. Hartree.

`butene`:

| t_cut_active | Ends in R | Strong pairs | ‖A‖ | E(A) | with no outer amplitude | with the outer closed-shell ones |
|---|---|---|---|---|---|---|
| 1e-3 | one | 22 | 6.01e-3 | 3.17e-4 | 1.82e-4 | 2.19e-4 |
| 1e-3 | none | 21 | 3.39e-3 | 8.89e-5 | −2.11e-6 | 1.66e-5 |
| 3e-4 | one | 16 | 2.11e-3 | 8.43e-5 | 6.86e-5 | 7.86e-5 |
| 3e-4 | none | 6 | 6.25e-4 | 3.53e-5 | −8.54e-7 | 4.62e-6 |

`hexene`:

| t_cut_active | Ends in R | Strong pairs | ‖A‖ | E(A) | with no outer amplitude | with the outer closed-shell ones |
|---|---|---|---|---|---|---|
| 1e-3 | one | 24 | 5.96e-3 | 3.13e-4 | 1.83e-4 | 2.19e-4 |
| 1e-3 | none | 72 | 3.43e-3 | 1.17e-4 | −3.22e-6 | 1.76e-5 |
| 3e-4 | one | 30 | 1.85e-3 | 8.35e-5 | 7.44e-5 | 8.57e-5 |
| 3e-4 | none | 45 | 7.34e-4 | 5.01e-5 | −2.28e-6 | 6.55e-6 |
| 1e-4 | one | 33 | 6.15e-4 | 1.74e-5 | 2.45e-5 | 2.93e-5 |
| 1e-4 | none | 21 | 2.88e-4 | 9.28e-6 | −4.20e-6 | −1.24e-6 |
| 1e-5 | one | 21 | 1.66e-4 | 3.50e-6 | 6.22e-6 | 7.52e-6 |
| 1e-5 | none | 6 | 1.21e-4 | 1.69e-6 | −1.57e-6 | −1.26e-6 |

At the default the pairs with one end in R have E(A) 1.7e-5 and those with none
9e-6, 2.7e-5 together, where the solves have 4.8e-5: E(A) is
first order and the strong pairs' alone. Both
are under 1e-4, so nothing was filed.

**The terms are not the ones expected.** The pairs with one end in R get most of
their A with no outer amplitude at all: 7.4e-5 of 8.4e-5 at 3e-4 in `hexene`. The outer
orbital is then on an integral, and does not pass from an amplitude to the
projection; those terms are in the difference to the next column, 1.1e-5. A cure would take the
integrals of an outer LMO with R's amplitudes. The pairs with no end in R are the reverse:
theirs is almost all from the active classes of the outer LMOs.

## The counts

The mean sizes of the spaces, and the functions the metric keeps over all classes.

`butadiene`:

| t_cut_pno | Strong / weak / dropped / prescreened | LMOs in R | Least ε_iA in R | n_R | PNO(ij), strong / weak | V(i) | V(A) | V(ij) | W(i) | W(A) | Kept functions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-6 | 41 / 4 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 16.3 / 4.0 | 34.9 | 65.0 | 32.1 | 29.8 | 50.0 | 80501 |
| 1e-7 | 41 / 4 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 26.6 / 11.0 | 45.4 | 69.0 | 44.9 | 40.1 | 59.0 | 136503 |
| 1e-8 | 41 / 4 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 39.3 / 25.0 | 53.3 | 69.0 | 56.0 | 51.8 | 69.0 | 220952 |
| 1e-9 | 41 / 4 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 51.1 / 45.8 | 58.6 | 69.0 | 63.2 | 61.9 | 69.0 | 307218 |

`butadiene`:

| singles_pno_scale | Strong / weak / dropped / prescreened | LMOs in R | Least ε_iA in R | n_R | PNO(ij), strong / weak | V(i) | V(A) | V(ij) | W(i) | W(A) | Kept functions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 41 / 4 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 26.6 / 11.0 | 29.0 | 59.0 | 25.7 | 40.1 | 59.0 | 125779 |
| 0.1 | 41 / 4 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 26.6 / 11.0 | 40.0 | 69.0 | 38.5 | 40.1 | 59.0 | 132947 |
| 0.03 | 41 / 4 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 26.6 / 11.0 | 45.4 | 69.0 | 44.9 | 40.1 | 59.0 | 136503 |
| 0.01 | 41 / 4 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 26.6 / 11.0 | 49.2 | 69.0 | 50.9 | 40.1 | 59.0 | 139459 |

`butadiene`:

| t_cut_pairs | Strong / weak / dropped / prescreened | LMOs in R | Least ε_iA in R | n_R | PNO(ij), strong / weak | V(i) | V(A) | V(ij) | W(i) | W(A) | Kept functions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e-3 | 21 / 20 / 4 / 0 | 9 of 9 | 1.4e-2 | 69 | 27.8 / 25.2 | 45.4 | 69.0 | 42.0 | 40.1 | 59.0 | 122206 |
| 1e-4 | 41 / 4 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 26.6 / 11.0 | 45.4 | 69.0 | 44.9 | 40.1 | 59.0 | 136503 |
| 1e-5 | 45 / 0 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 25.2 / 0.0 | 45.4 | 69.0 | 44.9 | 40.1 | 59.0 | 136993 |

`butadiene`:

| t_cut_do | Strong / weak / dropped / prescreened | LMOs in R | Least ε_iA in R | n_R | PNO(ij), strong / weak | V(i) | V(A) | V(ij) | W(i) | W(A) | Kept functions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.02 | 41 / 4 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 26.6 / 11.0 | 45.2 | 69.0 | 44.9 | 40.1 | 59.0 | 136455 |
| 0.01 | 41 / 4 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 26.6 / 11.0 | 45.4 | 69.0 | 44.9 | 40.1 | 59.0 | 136503 |
| 5e-3 | 41 / 4 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 26.6 / 11.0 | 45.4 | 69.0 | 44.9 | 40.1 | 59.0 | 136503 |

`butadiene`:

| preset | Strong / weak / dropped / prescreened | LMOs in R | Least ε_iA in R | n_R | PNO(ij), strong / weak | V(i) | V(A) | V(ij) | W(i) | W(A) | Kept functions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Loose | 21 / 20 / 4 / 0 | 9 of 9 | 1.4e-2 | 69 | 20.1 / 12.3 | 34.9 | 65.0 | 30.8 | 29.8 | 50.0 | 76714 |
| Normal | 41 / 4 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 26.6 / 11.0 | 45.4 | 69.0 | 44.9 | 40.1 | 59.0 | 136503 |
| Tight | 45 / 0 / 0 / 0 | 9 of 9 | 1.4e-2 | 69 | 38.1 / 0.0 | 53.3 | 69.0 | 56.0 | 51.8 | 69.0 | 223464 |

`butene`:

| t_cut_active | Strong / weak / dropped / prescreened | LMOs in R | Least ε_iA in R | n_R | PNO(ij), strong / weak | V(i) | V(A) | V(ij) | W(i) | W(A) | Kept functions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 58 / 8 / 0 / 0 | 11 of 11 | 1.2e-4 | 35 | 16.7 / 8.8 | 24.3 | 28.0 | 26.1 | 16.5 | 22.0 | 29378 |
| 1e-6 | 58 / 8 / 0 / 0 | 11 of 11 | 1.2e-4 | 35 | 16.7 / 8.8 | 24.3 | 28.0 | 26.1 | 16.5 | 22.0 | 29378 |
| 1e-5 | 58 / 8 / 0 / 0 | 11 of 11 | 1.2e-4 | 35 | 16.7 / 8.8 | 24.3 | 28.0 | 26.1 | 16.5 | 22.0 | 29378 |
| 3e-5 | 58 / 8 / 0 / 0 | 11 of 11 | 1.2e-4 | 35 | 16.7 / 8.8 | 24.3 | 28.0 | 26.1 | 16.5 | 22.0 | 29378 |
| 1e-4 | 58 / 8 / 0 / 0 | 11 of 11 | 1.2e-4 | 35 | 16.7 / 8.8 | 24.3 | 28.0 | 26.1 | 16.5 | 22.0 | 29378 |
| 3e-4 | 58 / 8 / 0 / 0 | 8 of 11 | 4.7e-4 | 35 | 16.7 / 8.8 | 23.8 | 28.0 | 27.1 | 16.8 | 22.0 | 24791 |
| 1e-3 | 58 / 8 / 0 / 0 | 5 of 11 | 7.1e-3 | 35 | 16.7 / 8.8 | 23.4 | 28.0 | 25.1 | 15.0 | 22.0 | 19928 |

`butene`:

| preset | Strong / weak / dropped / prescreened | LMOs in R | Least ε_iA in R | n_R | PNO(ij), strong / weak | V(i) | V(A) | V(ij) | W(i) | W(A) | Kept functions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Loose | 29 / 29 / 8 / 0 | 5 of 11 | 7.1e-3 | 35 | 12.1 / 9.4 | 18.0 | 24.0 | 19.9 | 11.0 | 15.0 | 6661 |
| Normal | 58 / 8 / 0 / 0 | 11 of 11 | 1.2e-4 | 35 | 16.7 / 8.8 | 24.3 | 28.0 | 26.1 | 16.5 | 22.0 | 29378 |
| Tight | 66 / 0 / 0 / 0 | 11 of 11 | 1.2e-4 | 35 | 22.5 / 0.0 | 28.7 | 30.0 | 31.3 | 23.0 | 26.0 | 53539 |

`hexene`:

| t_cut_active | Strong / weak / dropped / prescreened | LMOs in R | Least ε_iA in R | n_R | PNO(ij), strong / weak | V(i) | V(A) | V(ij) | W(i) | W(A) | Kept functions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 111 / 24 / 18 / 0 | 17 of 17 | 4.9e-6 | 53 | 17.7 / 8.6 | 27.4 | 28.0 | 25.6 | 13.7 | 22.0 | 57673 |
| 1e-6 | 111 / 24 / 18 / 0 | 17 of 17 | 4.9e-6 | 53 | 17.7 / 8.6 | 27.4 | 28.0 | 25.6 | 13.7 | 22.0 | 57673 |
| 1e-5 | 111 / 24 / 18 / 0 | 14 of 17 | 2.6e-5 | 53 | 17.7 / 8.6 | 27.0 | 28.0 | 28.2 | 15.2 | 22.0 | 53428 |
| 3e-5 | 111 / 24 / 18 / 0 | 11 of 17 | 1.3e-4 | 53 | 17.7 / 8.6 | 26.6 | 28.0 | 29.6 | 16.6 | 22.0 | 48621 |
| 1e-4 | 111 / 24 / 18 / 0 | 11 of 17 | 1.3e-4 | 53 | 17.7 / 8.6 | 26.6 | 28.0 | 29.6 | 16.6 | 22.0 | 48621 |
| 3e-4 | 111 / 24 / 18 / 0 | 8 of 17 | 4.8e-4 | 53 | 17.7 / 8.6 | 26.3 | 28.0 | 28.6 | 16.9 | 22.0 | 43247 |
| 1e-3 | 111 / 24 / 18 / 0 | 5 of 17 | 7.2e-3 | 52 | 17.7 / 8.6 | 26.1 | 28.0 | 25.5 | 15.0 | 22.0 | 38119 |

`hexene`:

| preset | Strong / weak / dropped / prescreened | LMOs in R | Least ε_iA in R | n_R | PNO(ij), strong / weak | V(i) | V(A) | V(ij) | W(i) | W(A) | Kept functions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Loose | 47 / 64 / 42 / 0 | 5 of 17 | 7.2e-3 | 51 | 12.8 / 9.5 | 19.2 | 24.0 | 20.0 | 11.0 | 15.0 | 9958 |
| Normal | 111 / 24 / 18 / 0 | 11 of 17 | 1.3e-4 | 53 | 17.7 / 8.6 | 26.6 | 28.0 | 29.6 | 16.6 | 22.0 | 48621 |
| Tight | 135 / 18 / 0 / 0 | 14 of 17 | 2.6e-5 | 53 | 24.0 / 8.4 | 33.2 | 32.0 | 37.3 | 23.0 | 27.0 | 109111 |
