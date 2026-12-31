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
so there it is rounding, under the kept span's conditioning, as
NEVPT2's PC gradient of the same root repeats less closely. The amplitudes' and λ's residual tolerances at 1e-10, 1e-12
and 1e-13 leave it where it is, so no solve is behind it, and no mode the
cut drops is over 6e-16. Over the draws the gate takes, root 1's ‖Z‖ and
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
