# The CASSCF energy: what was measured

The measurements of the CASSCF energy's loop, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as [`casscf.md`](../casscf.md) carried it on
2026-12-22 at daffb47fd, its card, commit and its run's date named in
it where the page named them.

## The preconditioner is shifted

Against it, in one process on the
same H̃ and g each macro iteration, the shifted one taken (an uncommitted
harness at f0203e30, the release binary, the RTX 3080, CUDA):

| Example | Products over the run's solves, fixed → shifted | Macro iterations at `MAX_MICRO`, fixed → shifted |
|---|---|---|
| `casscf.toml` | 46 → 34 | 1 (the first, 16 → 6) → 0 |
| `casscf_sa.toml` | 81 → 56 | 2 (the second, 16 → 5; the third, 16 → 9) → 0 |
| `casscf_dw.toml` | 81 → 65 | 1 (the third, 16 → 6) → 0 |
| `casscf_gradient.toml` | 53 → 41 | 1 (the first, 16 → 6) → 0 |
| `casscf_sa_gradient.toml` | 89 → 76 | 1 (the first, 16 → 5) → 0 |
| `casscf_nac.toml` | 99 → 83 | 1 (the first, 16 → 6) → 0 |
| `casscf_dw_gradient.toml`, `casscf_dw_nac.toml` | 78 → 67 | 0 → 0 |

Whole solves with either reach the same energy, to 1e-12 (dynamic
weights' to 2.1e-9, within the 3e-9 that `WEIGHTS_TOL`'s 1e-8 on the
weights leaves at their roots' 0.30 hartree gap), in the same macro
iterations but on `casscf_sa_gradient.toml` and `casscf_nac.toml`, where
the shifted one takes one more (12 against 11, 13 against 12) and still
fewer products (76 against 94, 83 against 93); and each Z-vector
converges (`casscf_sa_gradient.toml`'s in 28 products to 9.2e-11,
`casscf_nac.toml`'s in 19 to 1.2e-11). Near convergence, where diag(H)
is positive and well above θ, the two take the same products to the
same μ.

A Davidson from the head's unit vector can still converge on a pair
above the lowest while θ is above part of the diagonal: `casscf_sa.toml`'s
second macro iteration converges at μ −6.2e-3, where the fixed one's
capped Ritz value, an upper bound on the lowest, is −4.3e-2. The trust
region and the energy's rejection hold the step, and the solve reaches
the same solution. Of the fixed forms #3215 measured, the signed one
floored at 1e-2 takes `casscf_sa.toml` to a higher solution,
−75.952016 hartree against −75.955972 (the same run). The positive
`1 / max(|diag(H)|, 1e-2)` reaches the same solutions as the shifted one
on `casscf_sa.toml` and the four Cs examples, in 62, 75, 85 and 83 TRAH
products against the shifted one's 55, 76, 67 and 83 (`casscf_sa.toml`,
`casscf_sa_gradient.toml`, the two with dynamic weights, which share a
CASSCF, and `casscf_nac.toml`), and each Z-vector after it converges.
#3215 saw that Z-vector's `pcg` meet `p·Ap < 0` on
`casscf_sa_gradient.toml` and `casscf_dw_gradient.toml`, but those runs
were at the saddle of `active = [2, 3, 5, 6]` (#3404), where H̃ itself
is indefinite, so that measurement says nothing of the form and is
dropped.
## The response's stop

Against the fixed stop, each pair in one process from the same start
(an uncommitted harness running the loop at the share 0, then 1e-2;
DF-CASSCF counts vary from run to run), the release binary, the RTX 3080
for the L-RSB and decapentaene and the gfx1200 for the water cases:

| Case | Stop | Macro | Micro | Sweeps | Sigmas | J/K passes | CASSCF s |
|---|---|---|---|---|---|---|---|
| L-RSB SA(2)-CAS(12,12), carried one 0.5 fs MD step (300 K), to ‖g‖ 1e-7 | 1e-8 | 7 | 38 | 4943 | 5071 | 271 | 309 |
| | 1e-2 ‖g‖ | 7 | 38 | 4032 | 4160 | 271 | 294 |
| Decapentaene SA(2)-CAS(10,10), its π, from the SCF, to 1e-6 | 1e-8 | 6 | 18 | 1356 | 1408 | 109 | 5.1 |
| | 1e-2 ‖g‖ | 6 | 18 | 785 | 837 | 109 | 4.6 |
| Water SA3 (0.4, 0.4, 0.2), `water_cs.xyz`, to 1e-8 | 1e-8 | 9 | 33 | 579 | 729 | 109 | 0.24 |
| | 1e-2 ‖g‖ | 9 | 33 | 528 | 678 | 109 | 0.20 |
| Water SA2 equal, `water_cs.xyz`, to 1e-8 | 1e-8 | 13 | 83 | 1281 | 1565 | 229 | 0.45 |
| | 1e-2 ‖g‖ | 13 | 83 | 1140 | 1424 | 229 | 0.38 |
| Water SA2 (0.7, 0.3) at C₂ᵥ over `[2, 3, 5, 6]`, #3579's saddle, to 1e-8 | 1e-8 | 8 | 24 | 341 | 409 | 86 | 0.15 |
| | 1e-2 ‖g‖ | 8 | 24 | 287 | 355 | 86 | 0.13 |

Sigmas are the step's response's, in its solves and for H′ c. Every pair
takes the same macro iterations, micro-iterations and J/K passes (the
L-RSB's and decapentaene's each macro iteration the same micro-iterations
and the same ‖g‖ to four digits) and reaches the same weighted energy to
2e-12 hartree; the saddle converges to
the same point under both. The share saves 9 to 41% of the sigmas and
none of the J/K passes, which are H's and the Davidson's alone, and 5% of
the L-RSB's CASSCF: on the 3080 its step is 42 to 47 s of 54 to 58 s a
macro iteration, and the sweeps fall only from 78 to 42 a solve at 1e-4,
the conjugate gradients' slow start being most of a solve. The win
condition was fewer sigmas and fewer J/K passes on the carried-start
L-RSB, so the default stays; a preconditioned response or a coupled
orbital and CI step, which can change the micro-iterations, is what is
left of #3998. These counts are the unpreconditioned response's; the
preconditioned one (#4192) takes about 46 sweeps a solve on the same
carried L-RSB at the fixed stop (below, "The step's response").

## Dynamic weights

The fixed-point iteration converges at the rate the weights' response to
the energies sets, so a large β takes more macro iterations
(`mcscf/gpu/tests/device/dw_solve_device.rs`, H₂CO CAS(4,3), two singlets,
cc-pVDZ, `conv_tol_grad` 1e-9, the RTX 3080, CUDA):

| Weights | Macro | Hx | J/K passes |
|---|---|---|---|
| Fixed, [0.5, 0.5] | 9 | 25 | 100 |
| β = 3 Eh⁻¹, w → (0.550, 0.450) | 9 | 25 | 108 |
| β = 10 Eh⁻¹, w → (0.892, 0.108) | 17 | 60 | 223 |

## The CI kept in the singlets

`fb_ci::solver`'s solve of singlets, which puts each new direction back in
them, against the penalty's alone, the path of every other solve; and its
preconditioner's diagonal three ways. Two roots at converged CASSCF
orbitals, to 1e-12 of `max |H̃_ii|`, `experimental/zvector_solves`'
`averaged`, one process, medians of three alternated rounds, each at the
same counts, on a GH200 (CUDA). "Warm" is from the roots at an h_eff scaled
by 1 + 1e-3.

| The Davidson | Decapentaene, CAS(10,10), cold | warm | L-RSB, CAS(12,12), cold | warm |
|---|---|---|---|---|
| The penalty's path, iterations | 137 | 78 | 141 | 105 |
| Kept, the mean of diag(H̃) | 72 | 47 | 72 | 62 |
| **Kept, the mean of diag(H)**, the solver's | 63 | 35 | 49 | 39 |
| Kept, the mean over the singlets | 69 | 35 | 47 | 39 |
| The penalty's path, seconds | 0.2169 | 0.0861 | 1.0161 | 0.4003 |
| Kept, the mean of diag(H̃) | 0.1135 | 0.0493 | 0.5218 | 0.2366 |
| **Kept, the mean of diag(H)** | 0.0986 | 0.0351 | 0.3514 | 0.1528 |
| Kept, the mean over the singlets | 0.1078 | 0.0350 | 0.3413 | 0.1523 |

- **The penalty in the diagonal** adds λ/2 an open orbital to a
  configuration's mean, though S² is zero on its singlets. Without it the
  sigmas fall from 255 and 73 to 222 and 56 at CAS(10,10), and from 273 and
  102 to 185 and 66 at CAS(12,12). The kept solves' energies agree to
  4.2e-11 hartree and with the penalty's path to 1.3e-10; every root's ⟨S²⟩
  is under 1e-15.
- **The mean over the singlets** of a configuration of k open orbitals is
  the determinants' plus `Σ_{p<q} (pq|qp) / (k − 1)`. It is not the
  solver's: it needs the exchange integrals on the host and gains nothing
  steady here. On seeded model Hamiltonians with exchange of 0.3 hartree
  and more between the active orbitals the determinants' mean is the
  poorer: on the host, up to 236 iterations where the singlets' mean took
  29 and the mean of diag(H̃) 43. Over the 33 spaces below the two means
  took 5339 and 5275 iterations in all.
- **A put-back** of four vectors is 0.022 ms at CAS(10,10) and 0.080 ms at
  CAS(12,12), beside a sigma of four at 0.31 and 4.0 ms. The averaged
  diagonal alone, the penalty in it and nothing put back, leaves the cold
  counts from singlets at 106 and 125.

**No root is missed at a tolerance a caller passes.** A host model of the
solve over 33 active spaces of at most 8 orbitals (atoms, diatomics, rings
and chains, FeO, TiO), one to eight roots cold, 208 solves a tolerance,
against exact diagonalization:

| Relative tolerance | Missed: the penalty's path | the mean of diag(H̃) | of diag(H) | Iterations in all |
|---|---|---|---|---|
| 1e-4 | 2 | 3 | 9 | 4733, 3246, 1777 |
| 1e-5 | 0 | 0 | 3 | 6093, 4123, 2379 |
| 3e-6 | 0 | 0 | 1 | 6815, 4593, 2696 |
| 1e-6 | 0 | 0 | 0 | 7550, 5016, 2979 |
| 1e-7 | 0 | 0 | 0 | 9199, 5930, 3599 |
| 1e-8, the CASSCF's loosest | 0 | 0 | 0 | 10878, 6897, 4184 |
| 1e-12 | 0 | 0 | 0 | over 17223, 11098, 6854 |

So the solver refuses a tolerance looser than 1e-7. At 1e-12 seven of the
penalty's solves had not converged in the model's 300 iterations.

**The response's CG** by its diagonal averaged over each configuration,
against each determinant's own, to 1e-10. The rows are of the diagonal
alone, nothing put back; kept in the singlets, as it now is, the CG takes
the same sweeps and sigmas (decapentaene's three solves, a gfx1200).

| The CG | Decapentaene: sweeps | Seconds | L-RSB: sweeps | Seconds |
|---|---|---|---|---|
| The coupling's direction | 53 → 50 | 0.0225 → 0.0216 | 57 → 56 | 0.1246 → 0.1236 |
| Deflated | 48 → 45 | 0.0219 → 0.0205 | 48 → 47 | 0.1049 → 0.1026 |

## The CI's sigma over the pivots

The same solves, kept in the singlets both ways: under `Sigma::apply` with
the penalty, and under `Sigma::apply_singlets` without it, the solver's
since #7758. One process a molecule, medians of five alternated and synced
rounds, each at the same counts, on the RTX 3080 (CUDA), by a throwaway
switch in the solver.

| Solve | Iterations | Sigmas | Seconds | Ratio |
|---|---|---|---|---|
| Decapentaene, CAS(10,10), cold | 71 → 72 | 252 → 255 | 0.3450 → 0.3031 | 1.14× |
| warm | 47 → 47 | 73 → 73 | 0.1243 → 0.1136 | 1.09× |
| L-RSB, CAS(12,12), cold | 72 → 72 | 273 → 273 | 5.706 → 3.741 | 1.53× |
| warm | 63 → 63 | 103 → 103 | 2.271 → 1.522 | 1.49× |

The energies agree to 5.9e-12 and 4.2e-12 hartree and the vectors to 5.8e-10
and 1.7e-11, under `2 bar / gap` of 1.9e-8 and 4.6e-8; every ⟨S²⟩ is under
1.3e-15. The gfx1200 was not run.

**The response's CG** the same way, kept in the singlets under each product,
at decapentaene's SA(2)-CAS(10,10), each right-hand side to 1e-10
(`experimental/zvector_solves`' point, the RTX 3080, CUDA):

| The CG | Sweeps | Sigmas | Seconds | Ratio | Solutions apart |
|---|---|---|---|---|---|
| Root 1's direction | 49 → 49 | 84 → 84 | 0.0760 → 0.0640 | 1.19× | 5.4e-14 |
| The coupling's direction | 50 → 50 | 86 → 86 | 0.0778 → 0.0655 | 1.19× | 3.4e-13 |

The bar on the solutions is `2 bar / gap`, 5.0e-9. The put-back moves the
CASSCF's roots by at most 1.5e-16 there, and by 1.2e-16 at the four steps of
L-RSB's SA(2)-CAS(12,12) CASSCF carried one MD step, against the 1e-13 past
which a solve is not kept. A vector
that is no singlet takes `Sigma::apply` by blocks in the pivots' scratch,
1.95 ms for the whole scratch's 0.82 at CAS(10,10).

## The CI's iterations

A cold solve's, to 1e-12 of `max |H̃_ii|`: `[casci]` and `[rasci]` through
`fb-steps` in cc-pVDZ, by `experimental/zvector_solves`' `casci_cap`, on a
GH200 (CUDA). The singlets of a CAS run in the singlets, every other row by
the penalty alone. At converged SA(2)-CASSCF orbitals:

| Solve | Decapentaene, CAS(10,10) | L-RSB, CAS(12,12) |
|---|---|---|
| Two singlets | 63 | 49 |
| Two triplets | 94 | 150 |
| Two doublets of the cation | 97 | 165 |
| Two RAS singlets, two holes and two electrons | 99 to 113 | 96 |
| One and four singlets | 34, 66 | — |
| Four triplets, two quintets | 96, 85 | — |

The two singlets are the CASSCF's to 2.6e-11 and 4.1e-11 hartree. By the
penalty alone they take 137 and 141.

N₂ at 3 Å, CAS(6,6), at its SCF's orbitals, over four runs or five, since
rounding moves a long solve's count (two RAS singlets took 203 to 300):

| Roots | Singlets | Triplets | Doublets of the cation |
|---|---|---|---|
| 1 | 54 to 58 | 96 to 103 | 227 to 235 |
| 2 | 500 to 757 | 1315, 1743, over 1000, stagnated | 144 to 163 |
| 3 | 485 to 549 | 666 to 803 | 117 to 120 |
| 6 | 240 to 265 | 88 to 90 | 122 to 124 |

Its second to sixth triplets lie within 6.1e-4 hartree, the second 5.1e-5
under the third. A solve for two carries four vectors, fewer than the
cluster, and converges by that gap; one for six takes 90. In one run of
four the two-root solve stopped at iteration 7492 with nothing left to add
to its subspace, an error that says so. So the cap is **3500**, twice the
1743 of the slowest solve that converged. At CAS(12,12) an iteration by the
penalty is 7.2 ms, and a solve that reaches the cap fails after about 25 s.

## Measured

The C++ tree's macro iterations on its five DF cases beside this loop's,
with the loop's Hessian products and J/K passes: filled by #3066, and
since #3140 with the micro-iterations tightened under ‖g‖ 1e-3 ("The
step"), before → after, each pair one binary but the flag, back to back
on the RTX 3080, CUDA, the card held:

| Case | C++: macro | Macro | Hx | J/K passes |
|---|---|---|---|---|
| H₂O CAS(4,4) | 7 | 11 → 8 | 46 → 41 | 145 → 120 |
| N₂ CAS(6,6) | 8 | 10 → 9 | 34 → 34 | 116 → 111 |
| H₂CO SA2 [0.5, 0.5] | 6 | 8 → 6 | 23 → 21 | 84 → 70 |
| H₂CO SA2 [0.7, 0.3] | 6 | 9 → 6 | 25 → 21 | 93 → 70 |
| H₂O AVAS CAS(8,6) | 8 | 9 → 6 | 38 → 31 | 111 → 85 |
| N₂ triplet CAS(6,6) | — | 12 → 9 | 44 → 40 | 146 → 123 |
| H₂O 6-31G CAS(4,4) | — | 10 → 8 | 39 → 38 | 126 → 114 |

At `conv_tol_grad` 1e-9 (`mcscf/gpu/tests/device/solve_device.rs`), the
debug test binary; counts are the run's own, so they do not depend on
the card's load. Macro counts the converged iteration; a J/K pass is the
manager's, the integrals', F^I's, H's diagonal's (one a core orbital) and
one a product's. Before, past the radius's growth, the loop converged
linearly, ‖g‖ falling 20 to 40 times an iteration at `trah`'s tenth of
‖g‖, and H₂O CAS(4,4) and H₂CO at (0.7, 0.3) were more than two macro
iterations over the C++ tree's (#3140); after, every case is within one
of it or under it, with fewer J/K passes on every case and fewer or the
same Hessian products. The same holds on the file's other fixed-weight
cases, macro iterations, Hx and J/K passes: the ROHF starts, NH₂ 11 → 9,
46 → 44, 135 → 123 and CH₂ 10 → 8, 35 → 33, 109 → 97; the averages over
them, NH₂'s 20 → 16, 122 → 110, 323 → 283, at (0.7, 0.3) 16 → 13, 73 →
71, 209 → 193, and CH₂'s 17 → 15, 66 → 62, 197 → 181. A tail at 1e-2
took fewer macro iterations on some (N₂ 8, H₂CO at (0.7, 0.3) 5) but one
Hessian product more on NH₂'s average (123), so 1e-3 is the default.
Under dynamic weights (`dw_solve_device.rs`) the tightened stop did not
win on every case: H₂CO at β 3 9 → 6 macro iterations, 101 → 75 J/K
passes, but at β 10 16 → 16, 58 → 75 Hx and 209 → 243 J/K passes, and
CH₂'s triplet average 60 → 62 Hx, so with dynamic weights the stop is
`trah`'s own. The negative-curvature cut ("The step") took the same
counts as the loop without it on all seven cases, alone and beside the
tightened stop: it cuts no step.

**The step's response** (#3751). Each macro iteration's log line
`mcscf: macro N  step: …` and `solve::Iteration`'s `response`,
`step_jk_passes`, `seconds` and `step_seconds` count what a step costs:
TRAH's micro-iterations and H̃'s columns, the CI response's block solves
(one a root of weight each time TRAH applies H̃, which on the L-RSB
is 15 times for its 16 columns), their `pcg` sweeps in all, on average and the most of one, the
sigma vectors the solves and H′ c took, the step's J/K passes of the
iteration's, and the seconds (`RelaxedHessian::counts`). On the RTX
3080, CUDA, the release binary, the card held:

| Case | Macro | Micro a step | Sweeps a solve, mean (most) | Sigmas a step | Step J/K of all | Step s of macro s |
|---|---|---|---|---|---|---|
| L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT, to ‖g‖ 1e-7 | 13 | 16 every step | 69 to 79 (83 to 91) | 2123 to 2415 | 61 of 64 | 74 to 83 of 85 to 94 |
| Water CAS(4,4) SA3 equal, from the SCF, to 1e-8 | 8 | 3 or 4 | 4.3 to 9.8 (11) | 38 to 86 | 8 to 10 of 11 to 13 | 0.02 of 0.03 |
| Water CAS(4,4) SA3 equal, from the one-root orbitals and a random CI guess, to 1e-8 | 10 | 4 to 6 | 13 to 14 (16) | 145 to 231 | 10 to 14 of 13 to 17 | 0.02 to 0.04 of 0.03 to 0.06 |
| Water CAS(4,4) SA2 (0.7, 0.3) (`casscf_sa.toml`), to 1e-8 | 12 | 4 to 8 | 5 to 15 (16) | 42 to 226 | 10 to 18 of 13 to 21 | 0.01 to 0.03 of 0.02 to 0.03 |

The L-RSB's CASSCF is 1106 s of a 1110 s run: 13 macro iterations, 12
steps, each of 16 micro-iterations: the first converged at its sixteenth,
the other eleven at TRAH's cap with the Davidson's residual 1.1 to 3.9
times its tolerance, a tenth of ‖g‖. A step's 16 columns take 30 block
solves of about 77 sweeps, so the response to 1e-8 is about 77 sigmas a
root a column (the most 91), plus one for H′ c: the suspicion of about
90 holds at the most and the mean is 15% under it. In one macro
iteration's scopes at the debug level, the step is 75.9 s of 87.1 s, of
which the 61 J/K passes' contractions are 19.7 s (16 the products', 45
H's setup's and diagonal's), so about 56 s, three quarters of the step,
is the response's 2123 sigmas and their CG, about 26 ms a sigma; the
CI's three solves are 8.9 s and the integrals 13.5 s. ‖g‖ falls by 2.6 to
4 a macro iteration from the fourth on, the linear rate of a step capped
short of the Newton step. None of the water cases reaches the cap or the
response's sweeps: their CI is 36 determinants. The SA3 from the
one-root orbitals reached another solution, −75.732653 hartree against
the SCF start's −75.808070, its roots from the guess's; neither is the
linear convergence the tests' mixed start shows (`src/testing/water.rs`,
`SA_CONV_TOL_GRAD`), which no config reaches. A looser inner
tolerance tied to ‖g‖ saves sigmas and no J/K pass ("The response's
stop"); a preconditioned response or a coupled orbital and CI step is
what is left of #3998.

The table and the paragraph above are the response before its
preconditioner. Since #4192 it is preconditioned by
1 / max(|diag(H₀) − E_r|, 1e-3), and since #4188 every root of weight
is one `pcg` over the product's vectors, so its block solves are one a
H̃ product and a sweep's two host reads are the product's. On the
carried L-RSB (one 0.5 fs MD step from the converged orbitals, cap 8000
MiB, the RTX 3080, the release binary) the CASSCF takes 6 macro
iterations and 38 products of H̃, 32 block solves of 46 sweeps (the most
47) and 2685 sigmas in them, 227 s with 22770 host waits (25014 a solve
a root, the same sigmas); its QD-NEVPT2 S1 gradient's Z-vector takes 43
products, 64 block solves of 55 sweeps (the most 57) and 6451 sigmas,
256 s with 10117 host waits (15831 a solve a root, 254 s). The seconds
do not move: a host wait there is the sigmas queued in front of the
read, not idle latency, so the sigmas are what is left to cut. With
the probe column's products at a CI response of 1e-8 (its bar's own
resolution, `fb_mcscf::zvector`, "The block solve", 2.) the same
Z-vector takes 3340 sweeps and 6102 sigmas, 253 s with 9737 host waits,
the gradient within 4.8e-11 of before. A warm start of each product's
response from the last product's δ was measured and not kept: an outer
CG direction carries a fresh `M H̃ p` part as large as itself, so the
last δ saves about no sweeps and its start costs a sigma a vector (the
water's SA-2 block solve, 14288 sigmas cold, 14831 warm). With each
`pcg` relaxing its products' CI response to `½ √(ν / ‖p‖)` of the fixed
stop as its directions shrink (`fb_mcscf::zvector`, "Inexact products")
the same Z-vector takes 2944 sweeps (the most 59) and 5375 sigmas, 236 s
with 8945 host waits, its unreduced residual 6.0e-11 as before and the
gradient within 1.4e-10 of before; the probe's 20 products keep their
fixed stop, and the CASSCF's own response (TRAH's, `fb_mcscf::solve`) has
its own and does not move.

The preconditioned response's spectrum (#4288, `fb_recipes::pcg`'s Ritz
values at the debug level) is graded at its low end with no gap: root
1's `M A` 0.0595, 0.0991, 0.127, 0.149, 0.166, … under a largest 2.56
(κ 43), root 0's 0.131, 0.163, … under 2.44 (κ 19), the same in every
solve of the Z-vector, whose operator is one a root. Since #4293 a
Z-vector deflates it (`fb_mcscf::zvector`, "Deflation"): its first
product's response harvests four Ritz vectors a root (a window of 8
and 9 vectors at the end, their values 0.0595 to 0.150 for root 1),
AW takes eight sigmas, and every later response is deflated. On the
gfx1200, the same carried L-RSB S1 gradient, one run each side on one
binary but the change: 2900 sweeps (mean 46.0, the most 59) and 5301
sigmas in the solves become 2407 (mean 38.2, the most 49) and 4549, the
AW's among them; the deflated solves' smallest Ritz value is 0.139 for
root 1 and 0.194 for root 0, so the harvested fourth vector is not yet
the exact one and λ₅ lies under the 0.166 the undeflated Lanczos showed.
The Z-vector's residual is 5.6e-11 (6.0e-11 before), the gradient
within 3.5e-11 of before, and the seconds 254 against 258.

Since #3998 the CASSCF step's own response is deflated the same way,
each macro iteration's first product harvesting at that iteration's H₀
and roots ("The CI-relaxed Hessian"), the stop unchanged. On the
gfx1200, the release binary, one run each side on binaries differing by
that alone:

| Case | Macro | Micro | J/K passes | Sweeps, undeflated → deflated | Sigmas, undeflated → deflated | Step s |
|---|---|---|---|---|---|---|
| L-RSB SA(2)-CAS(12,12), carried one 0.5 fs MD step, to ‖g‖ 1e-7 | 6 | 38 | 268 | 1468 → 1268 | 2749 → 2486 | 216.9 → 212.4 |
| Decapentaene SA(2)-CAS(10,10), its π, from the SCF, to 1e-6 | 5 | 18 | 106 | 578 → 520 | 969 → 944 | 4.1 → 4.1 |
| Water SA2 (0.7, 0.3), `casscf_sa_gradient.toml`, to 1e-8 | 11 | 76 | 207 | 580 → 471 | 1360 → 1176 | 0.3 → 0.3 |

Sigmas count the AW's, m a root a macro iteration. Each pair takes the
same macro iterations, micro-iterations and J/K passes and reaches the
same weighted energy to 1e-12 hartree, and the water's root-1 gradient
is within 5.4e-14 of before. The saving is 3 to 14% of the step's
sigmas and 2% of the L-RSB's step: a step of six products amortizes its
harvest and AW over five deflated solves, and the J/K passes, H's and
the Davidson's, do not move. What is left of #3998's win condition, fewer
J/K passes, is a coupled orbital and CI step's.

**A start carried from another geometry** (#3146). A `[casscf] start =
"input"` from a run's files at a geometry 0.02 bohr away (one atom
moved), against the same geometry's run from its own start, on the RTX
3080, CUDA, the release binary, the card held; sigmas are the step's
response's, in its solves and for H′ c, beside the CI's Davidson
iterations:

| Case | Start | Macro | Hx | J/K passes | CI iterations | Step sigmas | CASSCF s |
|---|---|---|---|---|---|---|---|
| Water 6-31G CAS(4,4), to ‖g‖ 1e-6 | its SCF | 8 | 33 | 104 | 67 | 424 | 0.14 |
| | carried | 5 | 15 | 53 | 34 | 178 | 0.06 |
| L-RSB SA(2)-CAS(12,12), to ‖g‖ 1e-7 | the π start, carried | 13 | 192 | 771 | 733 | 28144 | 1084 |
| | converged, carried | 6 | 30 | 223 | 247 | 3969 | 204 |

Each pair's weighted energies agree to 1e-12 hartree. The L-RSB's cold
start is the π orbitals and CI guess its first run started from, carried
too, since its SCF's frontier is not the π space. From the carried
converged orbitals ‖g‖ starts at 2.3e-2, and no step reaches TRAH's
16-micro-iteration cap.

**An SCF started from another geometry's orbitals** (#4145). `[guess]
type = "orbitals"` from a run's `orbitals.npy`, carried into this run's
overlap by the same routine (`docs/step_files.md`, "The guess's paths"),
against the SAD guess at the same geometry; the release binary, the card
held, the SCF to its default tolerance. Water in cc-pVDZ over
cc-pVDZ-JKFIT on the gfx1200 (HIP): at its own geometry, the #2264 cases,
and with the oxygen moved 0.02 bohr; L-RSB (C24H36N+, 530 AOs) at the MD
step's geometry (one 0.5 fs step from `LRSB_S1_trans`) from that
geometry's SCF orbitals:

| Case | Card | Start | SCF iterations | SCF s |
|---|---|---|---|---|
| Water, its own geometry | gfx1200 | SAD | 11 | 0.073 |
| | | carried | 2 | 0.095 |
| Water, O moved 0.02 bohr | gfx1200 | SAD | 11 | 0.099 |
| | | carried | 9 | 0.102 |
| Water cation, its own geometry | gfx1200 | SAD | 12 | 0.078 |
| | | carried | 2 | 0.085 |
| Water cation, O moved 0.02 bohr | gfx1200 | SAD | 12 | 0.103 |
| | | carried | 9 | 0.090 |
| L-RSB, the MD step, `[scf]` alone | gfx1200 | SAD | 23 | 15.58 |
| | | carried | 16 | 10.52 |
| L-RSB, the MD energy step (SCF, CASSCF from the input, PC-QD-NEVPT2) | RTX 3080 | SAD | 23 | 16.19 |
| | | carried | 16 | 11.06 |

Each pair's energies agree to 1e-12 hartree, at the moved geometries too.
Water's seconds are latency, about 11 ms a turn after a first pass of
about 80 ms, and do not order the starts; L-RSB's turn is 0.66 s either
way, so its seconds follow its iterations. The carried guess's factor has
the occupied rank, L-RSB's 93, where SAD's has 161. On the RTX 3080 the whole MD
energy step, `[casscf] start = "input"` beside the SCF, took 422.9 s
carried against 470.4 s from SAD (#4145's run against 2026-12-15's),
its CASSCF and NEVPT2 energies and counts unchanged: the SCF saved 5 s,
and the CASSCF's 41 s gap is the two binaries' commits, not the guess,
since its start is the input either way.

## The RDMs' products

`shapes.py` of `experimental/step_efficiency/` times a `syrk` or a `syr2k`
of the RDMs' D, 100 columns at CAS(10,10), against the one or two gemms
that hold the same lower triangle (#7114, #7428). GFLOP/s of the rank-k
call's own flops, a gemm doing twice them; one run a card, the card held:

| Call | Rows | RTX 3080, CUDA | gfx1200, HIP | GH200 480GB, CUDA |
|---|---:|---:|---:|---:|
| `syrk` → a gemm | 63504 | 32 → 114 | 20 → 105 | 1434 → 10511 |
| `syrk` → a gemm | 31878 | 33 → 113 | 24 → 111 | 1087 → 6549 |
| `syr2k` → two gemms | 41943 | 9 → 114 | 19 → 100 | 749 → 6628 |

The two forms agree within 2.1e-14 of the largest element on the GH200.
There the carried decapentaene step (SA2-CAS(10,10), PC-QD-NEVPT2, both
gradients and the coupling, `sync_stages = true`, metered, 087d6b994
before) ran once each way in one hold. Its 283 rank-k calls, 108 Gflop,
are 0.095 s at the first rates and 0.015 s at the second, 0.080 s of a
4.27 s `execute`:

| Scope | Computed saving, s | Before → after, s |
|---|---:|---:|
| `df_gradient › pass › rdms` | 0.015 | 0.020 → 0.005 |
| The two Z-vector scopes | 0.049 | 1.172 → 1.103 |
| `casscf › loop › step` | 0.007 | 0.183 → 0.176 |
| Every scope with such a call | 0.080 | 1.400 → 1.308 |
| Every other scope | none | 2.888 → 2.851 |

The last row is the pair's drift, 1.3 %, which the Z-vector scopes carry
too; the RDMs' own scope is the clean reading. The plan is the same, 5.63
GiB on the device: M is a whole `n⁴` either way.
