# The CASPT2 gradient: what was measured

The measurements of [`caspt2_gradient.md`](../caspt2_gradient.md)'s
adjoint and Lagrangians, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold").

## The gate at a thin kept mode

The gate's active–active block, max |X^L − X^Lᵀ|, of each root's own
Lagrangian (#7262), unshifted, on the skew H₂CO SA-3 CAS(4,3), cc-pVDZ /
cc-pVDZ-JKFIT, of `mrpt/gpu/tests/common/caspt2_point.rs`, with every
coefficient of the roots multiplied by 1 + δ, δ random of at most 3e-16
or 1e-15: twelve draws and δ = 0 at each weighting, in one process. One
GH200, CUDA, 2026-12-31. σ is the least kept eigenvalue of Sijr's and Sir's
metrics over the largest; the cut is 1e-13. Root 1's at dynamic weights
are [`nevpt2_gradient.md`](../nevpt2_gradient.md)'s, "The bars".

| Weights | Root | σ, Sijr and Sir | The block, least to most |
|---|---|---|---|
| equal | 0 | 4.4e-4, 1.6e-4 | 3.0e-13 to 5.2e-13 |
| equal | 1 | 1.9e-7, 8.6e-8 | 8.8e-12 to 8.3e-11 |
| equal | 2 | 1.2e-4, 5.7e-5 | 1.3e-12 to 1.4e-12 |
| (0.5, 0.3, 0.2) | 0 | 3.1e-4, 2.1e-4 | 3.5e-15 to 7.9e-14 |
| (0.5, 0.3, 0.2) | 1 | 2.2e-8, 1.0e-8 | 1.1e-9 to 2.3e-8 |
| (0.5, 0.3, 0.2) | 2 | 9.8e-3, 6.0e-3 | 8.8e-13 to 9.2e-13 |
| dynamic, β = 3 | 0 | 3.6e-4, 2.3e-4 | 5.4e-13 to 5.9e-13 |
| dynamic, β = 3 | 1 | 1.3e-8, 5.7e-9 | 7.6e-9 to 8.3e-8 |
| dynamic, β = 3 | 2 | 1.8e-2, 1.1e-2 | 3.1e-13 to 3.2e-13 |

A change of c at its last bit moves root 1's block across the gate's 1e-8,
so there it is rounding; the next section has where. The amplitudes' and
λ's residual tolerances at 1e-10, 1e-12 and 1e-13 leave it where it is, so
no solve is behind it, and no mode the cut drops is over 6e-16. Over the draws the gate takes, root 1's ‖Z‖ and
‖z‖ repeat to 1.5e-8 relative and its E2 to 6e-12 hartree.

XMS's Lagrangian (#7263) there, at the real shift of 0.2, over the same
draws of the input roots: root 1 is all but state 1.

| Weights | W | The block, least to most |
|---|---|---|
| equal | state 1 | 1.1e-10 to 7.9e-10 |
| equal | coupling of 0 and 1 | 6.1e-11 to 8.4e-10 |
| equal | coupling of 1 and 2 | 2.9e-10 to 4.7e-8 |
| (0.5, 0.3, 0.2) | state 0 | 7.1e-12 to 4.1e-10 |
| (0.5, 0.3, 0.2) | state 1 | 4.7e-9 to 3.3e-8 |
| (0.5, 0.3, 0.2) | state 2 | 1.1e-10 to 1.6e-9 |

With the gate off, state 1's nuclear gradient at (0.5, 0.3, 0.2) is within
1.0e-8 hartree/bohr of the energy's five-point differences, whose error
estimate is 4.1e-8.

## The gate at a thin kept mode, K_± refined

The same draws, box and day, before and after Srs's and Sij's
K_± = Uᵀ S U_± is refined once ([`caspt2.md`](../caspt2.md), "The
classes"), root 1 alone, beside the largest move of a component of its
nuclear gradient over the draws, hartree/bohr. The before column's gate
was made not to refuse.

| Weights | The block, before | after | The gradient's move, before | after |
|---|---|---|---|---|
| equal | 1.1e-11 to 9.9e-11 | 4.6e-12 to 4.7e-12 | 6.2e-11 | 1.4e-10 |
| (0.5, 0.3, 0.2) | 5.1e-10 to 1.3e-8 | 3.096e-10 to 3.098e-10 | 7.1e-9 | 3.8e-10 |
| dynamic, β = 3 | 4.5e-9 to 8.9e-8 | 1.714e-10 to 1.716e-10 | 3.4e-8 | 3.0e-10 |

PC-QD-NEVPT2's gate, whose classes have one U, has 2.9e-12 on the active
block for its state 1 at the dynamic weights and 2.8e-13 at the unequal
ones. After, the block no longer moves with the draw; what is left of it
at root 1 has not been traced. E2 still moves by 2.6e-12 to 5.1e-12 hartree over
the draws, the kept span's conditioning.

XMS's two W's whose block crossed 1e-8 before, over the same thirteen
draws, refined:

| Weights | W | The block, least to most |
|---|---|---|
| equal | coupling of 1 and 2 | 2.497e-11 to 2.505e-11 |
| (0.5, 0.3, 0.2) | state 1 | 7.500e-11 to 7.567e-11 |

With the gate on, h_12 is within 2.1e-10 hartree/bohr of the differences,
and state 1's gradient within 1.3e-9.

## L's stationarity along a thin root's own vector

|dL| over the source's norm along root 1's own seeded CI direction, by the
eleven-point difference at four steps, K_± refined; each step's run solves
its point anew. Same box and day, but d ε / σ_k, the gfx1200's of
2027-01-01.

| Weights | d ε / σ_k | h = 2⁻⁵ | 2⁻⁶ | 2⁻⁷ | 2⁻⁸ |
|---|---|---|---|---|---|
| equal | 4.7e-8 | +2.1e-8 | −1.0e-8 | +1.4e-8 | +1.5e-8 |
| (0.5, 0.3, 0.2) | 4.0e-7 | −1.1e-7 | −4.8e-8 | +1.8e-7 | +3.6e-8 |
| dynamic, β = 3 | 7.1e-7 | +1.3e-7 | +1.2e-7 | −1.6e-7 | +4.7e-8 |

It does not fall with h and changes sign from run to run, so it is the
multipliers' own error and not the difference's. Along the orbitals and
every direction that leaves c_1 it is at most 3.5e-9, and at the other
roots at most 5.5e-9, at 2⁻⁸. The five-point difference at 2⁻⁹ to 2⁻¹³
scatters between 2e-9 and 1.2e-6 there.

## XMS states from the step

Skewed H₂CO (cc-pVDZ, SA-3 CAS(4,3), shift 0.2) through `[gradient]`. Each
state against the committed differences, the largest component of any run,
hartree/bohr:

| Card | Weights | State 0 | State 1 | State 2 |
|---|---|---|---|---|
| GH200, CUDA | equal | 1.4e-10 | 6.3e-10 | 3.2e-10 |
| GH200, CUDA | (0.5, 0.3, 0.2) | 1.4e-10 | not run | 2.5e-10 |
| gfx1200, HIP | equal | 1.4e-10 | 1.8e-10 | 3.0e-10 |
| gfx1200, HIP | (0.5, 0.3, 0.2) | 1.2e-10 | 1.3e-9 | 2.4e-10 |

At dynamic weights, β = 3, one state a run, against the committed differences:

| Card | State 0 | State 1 | State 2 |
|---|---|---|---|
| RTX 3080, CUDA | 7.6e-10 | 3.1e-9 | 1.4e-8 |

The skew water cation's doublets, CAS(5,4), STO-3G, from the ROHF, against the
committed differences: one root unshifted, and the three XMS states at equal
weights and the shift of 0.2:

| Card | One root | State 0 | State 1 | State 2 |
|---|---|---|---|---|
| RTX 3080, CUDA | 6.1e-11 | 9.0e-10 | 1.1e-9 | 9.8e-10 |
| gfx1200, HIP | 6.3e-11 | 9.0e-10 | 1.1e-9 | 9.8e-10 |

What a state's gradient repeats to on the GH200, the largest difference of two
runs of one config, and of a `roots` run from a `root` run:

| Weights | State | `root` twice | `roots` against `root` |
|---|---|---|---|
| equal | 0 | 7.0e-13 | 1.6e-12 |
| equal | 2 | 9.1e-11 | 7.8e-11 |
| (0.5, 0.3, 0.2) | 0 | 1.6e-10 | 1.4e-10 |
| (0.5, 0.3, 0.2) | 2 | 4.3e-10 | 3.3e-10 |

A list adds nothing to the spread. The energies repeat to 1.4e-13 hartree.

## Where the CI solve stops, in XMS's references

A reference of XMS's holds differences at the CASSCF's own point, so a CI
solve that stops elsewhere gives another file. The five-point one at 2⁻¹² was
generated again at a changed CI solve and contracted with a run's
multipliers. The most that L's derivative moves over the W's and directions
of the skew H₂CO's two points, and its largest value, of the bar (1e-7 of
the source):

| The reference | Moves by | Largest |
|---|---|---|
| the first | | 0.038 |
| the same, the test run again | 0.008 | 0.042 |
| generated again | 0.036 | 0.029 |
| the CI's residual bound 100 times looser | 0.036 | 0.052 |
| 1000 times looser | 0.034 | 0.020 |
| the spin penalty in the preconditioner's diagonal | 0.052 | 0.036 |

The water cation's doublets move by at most 0.042.

## XMS's stencils

L's derivative along root 1's own CI direction at the real shift of 0.2, of
the bar, 1e-7 of the source, by a stencil's points and step. One gfx1200,
HIP, 2027-01-01; no displaced point gains or loses a mode from 2⁻⁵ to 2⁻¹⁴.

| Point | W | Points | 2⁻¹⁰ | 2⁻¹¹ | 2⁻¹² | 2⁻¹³ | 2⁻¹⁴ |
|---|---|---|---|---|---|---|---|
| The water cation, equal | state 1 | 5 | 852 | 56 | 3.6 | 0.27 | −0.02 |
| | | 11 | −11 | −0.17 | 0.02 | 0.05 | −0.07 |
| | coupling of 1 and 2 | 5 | −162 | −15 | −1.03 | −0.06 | −0.01 |
| | | 11 | −45 | −0.18 | −0.00 | 0.00 | −0.01 |

The five-point misses fall as h⁴ and go at eleven points: they are
truncation, not a term of L, and not the multipliers' error, since a solve
with every stop ten to a hundred times tighter gives the same to 0.03 of the
bar. d ε / σ_k there is 3.5e-5, of Sir's mode at 2e-10 of its largest.

Root 1's own CI direction at the skew H₂CO, by eleven points and two solves,
the second's stops tighter:

| Weights | W | d ε / σ_k | Solve | 2⁻⁵ | 2⁻⁷ | 2⁻⁸ | 2⁻⁹ | 2⁻¹⁰ | 2⁻¹² |
|---|---|---|---|---|---|---|---|---|---|
| equal | state 1 | 5.5e-8 | first | 0.00 | 0.00 | 0.00 | 0.00 | 2.3 | −0.06 |
| equal | coupling of 1 and 2 | 5.5e-8 | first | −0.00 | −0.00 | −0.00 | −0.00 | 0.17 | −0.01 |
| (0.5, 0.3, 0.2) | state 1 | 2.4e-7 | first | −0.44 | −0.44 | −0.44 | −0.43 | −0.44 | −1.8 |
| | | | second | −0.03 | −0.03 | −0.03 | −0.02 | −0.02 | −1.4 |

Over every direction, the largest at eleven points, of two solves at the one
stop, root 1's own at the thin state beside it:

| Point | W's | 2⁻⁶ | 2⁻⁷ | 2⁻⁸ | 2⁻⁹ | 2⁻¹² | 2⁻¹³ | 2⁻¹⁴ |
|---|---|---|---|---|---|---|---|---|
| The water cation | the states, coupling of 1 and 2 | | | | | 0.05 | 0.07 | 0.23 |
| H₂CO, equal | every state and coupling | 1016 | 35 | 0.03 | 0.01 | | | |
| H₂CO, (0.5, 0.3, 0.2) | every other state and coupling | 0.01 | 0.00 | 0.00 | 0.00 | | | |
| | state 1, every other direction | 0.11 | 0.31 | 0.14 | 0.12 | | | |
| | state 1, root 1's own | 0.20 | 0.20 | 0.20 | 0.21 | | | |

At equal weights the truncation is root 0's own direction's alone.

Against the committed references, root 1's own at the thin state is 0.00 to
0.28 of the bar over six runs on the gfx1200 and 0.01 to 0.24 over six on an
RTX 3080 (CUDA, the same day), and its every other direction at most 0.27.
Every other W is at most 0.05 on either card.

## XDW's and RMS's thin state at dynamic weights

State 1's W of the skew H₂CO SA-3 at β = 3, shift 0.2, CAS(4,3), cc-pVDZ:
its d ε / σ_k is 6.6e-7, state 0's 2.5e-10 and state 2's 3.3e-13. Two runs'
multipliers, each from its own solve of the point, against the five-point
differences generated afresh at each step; |dL| over the source's norm along
root 1's own CI direction, signed, and the largest along the other six. One
gfx1200, HIP, 2027-01-01.

| Form | h | Root 1's CI, first run | second | The others, largest |
|---|---|---|---|---|
| XDW, ζ = 50 | 2⁻⁵ | +3.4e-6 | +3.9e-6 | 2.8e-6 |
| | 2⁻⁶ | −6.4e-8 | +4.4e-7 | 1.9e-7 |
| | 2⁻⁷ | −2.7e-7 | +2.3e-7 | 3.6e-7 |
| | 2⁻⁸ | −2.8e-7 | +2.2e-7 | 7.6e-8 |
| | 2⁻¹¹ | −2.9e-7 | +2.2e-7 | 4.3e-8 |
| | 2⁻¹², three times | −2.4e-7 to −3.2e-7 | +1.9e-7 to +2.6e-7 | 1.0e-7 |
| | 2⁻¹³ | +8.3e-6 | +8.8e-6 | 1.9e-7 |
| RMS | 2⁻⁵ | +4.2e-6 | +4.0e-6 | 3.5e-6 |
| | 2⁻⁶ | +3.2e-7 | +1.2e-7 | 2.3e-7 |
| | 2⁻⁷ | +8.7e-8 | −1.2e-7 | 2.6e-7 |
| | 2⁻⁸ | +7.2e-8 | −1.3e-7 | 3.2e-8 |
| | 2⁻¹¹ | +7.3e-8 | −1.3e-7 | 4.7e-8 |
| | 2⁻¹², three times | +5.2e-8 to +1.1e-7 | −9.2e-8 to −1.5e-7 | 1.1e-7 |
| | 2⁻¹³ | −1.1e-5 | −1.1e-5 | 9.5e-8 |

At 2⁻⁹ and 2⁻¹⁰ a displaced point gains or loses a mode. From 2⁻⁸ to 2⁻¹²
the two runs stay 5e-7 (XDW) and 2e-7 (RMS) apart along root 1's CI
whatever the step, so that is the multipliers' own error and no stencil
removes it; the differences' scatter is the others' column. It is held at
d ε / σ_k there: against the committed reference five runs gave, of the
source, 0.9e-8 to 3.3e-7 (XDW) and 1.0e-8 to 2.8e-7 (RMS), one on an RTX
3080 (CUDA) 2.4e-7 and 8.0e-8, and all at most 0.56 of 1e-7 along every
other direction. States 0 and 2 are at most 0.023 of
1e-7 along every direction.

## The steps at molecule scale

The wall time by stage of the gradient of one root of an average, of one
XMS state's and of the XMS coupling (#7279), on the system, active space and
geometry of [`caspt2.md`](caspt2.md)'s energy record: decapentaene
(`tests/data/decapentaene.xyz`) in cc-pVDZ / cc-pVDZ-JKFIT, 200 AOs and 976
aux functions, its SA-2 CASSCF at equal weights, CAS(10,10) over
`active = [31..=37, 42, 46, 47]`, 31 core and 159 virtual orbitals, no
frozen core, no shift, every tolerance its default. One SCF and CASSCF
(−385.6483569330 hartree, |g| 5.4e-8) is loaded by every column. Each is
one run of the release binary with no warm-up, `sync_stages = true`, on one
RTX 3080 (10 GiB, CUDA 13.0, driver 580.126.20), the card's lock held, at
44cb6c50e, 2027-01-01; the host an AMD Ryzen 9 5900X, 24 threads.

The columns: `multistate = "none"`, `[gradient] root = 0`; `"xms"`,
`root = 0`; `"xms"`, `[nac] states = [0, 1]` without `pieces`, the fold.

**It does not fit the card's default cap.** With no row of B or of Γ kept
on the card the plan is past the 4.93 GiB that the margin leaves, so each
column has `[resources] device_cap_mib = 8000`, and all three fit:

| | State-specific, root 0 | XMS, state 0 | XMS, ⟨0\|∂1⟩ |
|---|---|---|---|
| Least plan, at the default cap, GiB | 5.48, refused | 5.19, refused | 5.33, refused |
| **Budgeted device peak at 8000 MiB, GiB** | **6.21** | **5.92** | **6.06** |
| of it `caspt2_response`'s scratch; the rows of B and Γ | 4.35; 0.73 | 4.06; 0.73 | 4.19; 0.73 |
| Budgeted pinned, MiB | 941 | 941 | 946 |
| The card's used memory, `nvidia-smi` every 200 ms, 464 MiB idle, MiB | 7702 | 7404 | 7543 |
| Load average, 1 minute, before and after | 3.9, 2.9 | 2.7, 1.5 | 7.3, 2.4 |

Each time is the scope's total over the step, in ms, its `timing.json` row,
and after the semicolon the part of it the host waited in a sync:

| Stage | State-specific, root 0 | XMS, state 0 | XMS, ⟨0\|∂1⟩ |
|---|---|---|---|
| `point`: h, B over every pair, F, H̃ | 453; 380 | 450; 380 | 451; 380 |
| `state`, `states`: E2, or E\[W\], forward | 35908; 3614 | 80376; 8594 | 85093; 8597 |
| `state adjoint`, `states adjoint`: its bars, λ's solves among them | 6321; 1509 | 70691; 9738 | 86216; 10848 |
| `inactive multipliers`: z^c and Φ | 402; 372 | 409; 381 | 411; 383 |
| `orbital source`, after z^c | 269; 240 | 175; 148 | 178; 151 |
| `right-hand side` | 169; 163 | 175; 168 | 330; 317 |
| `Z-vector` | 3228; 2947 | 3254; 2982 | 3367; 3081 |
| `gate` | 964; 867 | 946; 869 | |
| **`caspt2_response`'s run** | **47975** | **156659** | **176746** |
| `df_gradient`'s run, the derivative pass | 1244 | 1241 | 1241 |
| `one_electron_gradient`'s run | 89 | 83 | |
| `gradient`'s or `nac`'s run | 2 | 2 | 109 |
| **The four steps, three of a coupling** | **49310** | **157986** | **178096** |

- **The state's forward and its adjoint are the step**: 88 % of
  `caspt2_response` state-specific, 96 % of it XMS and 97 % of the coupling.
  The Z-vector, 16 products (17 in the fold), is 7 % and 2 %, and the
  derivative pass 1.2 s in each.
- **Most of it is not spent waiting for the card**: the host waits in a sync
  for 10.3 s of the state-specific 48.0 s, 23.3 s of XMS's 156.7 s and 24.3 s
  of the coupling's 176.7 s. What the rest is has not been measured (#7822).
- **XMS's adjoint is 11 times one root's**, its forward 2.2 times: unshifted,
  a state on its own has λ = 0 and no second solve, and each rotated state of
  E\[W\] has one. The scopes do not divide the adjoint further, so how much
  of the 70.7 s is the two solves is not measured.
- **The fold has no gate**, so the coupling's column has no such row.
- The coupling was run twice. The first run, 176.5 s of `caspt2_response`,
  had another tree's eight-job build beside its last minute, in the
  adjoint; the table is the second's, begun as that build ended. First
  and second, the forwards are 81.4 and 85.1 s and the adjoints 89.5 and
  86.2 s, and the components of the two couplings agree in size to 3.1e-13
  bohr⁻¹.
