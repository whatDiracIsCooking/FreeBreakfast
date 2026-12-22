# The CASSCF gradient and coupling: what was measured

The measurements of the CASSCF gradient and the nonadiabatic coupling, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as [`casscf_gradient.md`](../casscf_gradient.md) carried it on
2026-12-22 at daffb47fd, its card, commit and its run's date named in
it where the page named them.

## The state-averaged Lagrangian

Its cost is
one more solve's products, from a unit s spread over every pair: on
the four Cs water examples (a debug build at f0203e30, the RTX 3080,
CUDA, without the probe and with it, one run each) the response's
solve went from 100 to 276 ms (`casscf_sa_gradient.toml`), 198 to 391
(`casscf_dw_gradient.toml`), 69 to 237 (`casscf_nac.toml`) and 287 to
474 (`casscf_dw_nac.toml`, the gap-scaled tolerance).

## What a run measured

All-trans decapentaene, C₁₀H₁₂ (22 atoms, an idealized planar geometry),
in cc-pVDZ / cc-pVDZ-JKFIT (200 AOs, 976 aux functions), CAS(6,6) over its
three highest occupied and three lowest virtual π orbitals (canonical
indices 33–37 and 42; 38–41 are σ*), `conv_tol_grad` 1e-8: one root's
gradient; three roots at equal weights, root 1's; the same at
`dynamic_weights_beta` 3, root 1's; and the coupling ⟨0|d1⟩ of the
three-root average. The release binary on the RTX 3080 (sm_86, 10 GB,
CUDA, `devices = [0]`) at commit 678bc94a, `sync_stages = true`, one run
each on 2026-12-09, the card held for the set; not held to a bar. The
inputs and the geometry are in #3093's PR. Times are each step's `run`
from `timing.json`, out of execute mode; counts are the steps' own lines
and the J/K passes their `contract` scopes.

| | One root | Three roots, root 1 | β = 3, root 1 | ⟨0\|d1⟩ |
|---|---|---|---|---|
| Wall; execute mode | 7.22 s; 6.52 s | 10.12 s; 9.55 s | 14.23 s; 13.67 s | 10.33 s; 9.77 s |
| `casscf` | 5.24 s, 80 % | 5.83 s, 61 % | 6.37 s, 47 % | 5.84 s, 60 % |
| its macro iterations, Hessian products, J/K passes | 10, 44, 371 | 9, 42, 333 | 9, 45, 344 | 9, 42, 333 |
| `casscf_response` | — | 2.08 s, 22 % | 5.66 s, 41 % | 2.30 s, 24 % |
| its H̃ products; J/K passes, H's setup + the solve | — | 21; 37 + 21 | 62 over three solves; 39 + 62 | 24; 37 + 24 |
| its true residual | — | 9.0e-11 | 9.8e-11, the largest | 1.5e-11 |
| `casscf_df_gradient`; its pass | 0.36 s; 0.26 s | 0.76 s; 0.66 s | 0.75 s; 0.65 s | 0.75 s; 0.65 s |
| its J/K passes | 3 | 4 | 4 | 4 |
| `casscf_gradient` or `casscf_nac` | 0.08 s | 0.07 s | 0.08 s | 0.07 s |
| Step scratch on gpu0, device; pinned: `casscf`, `casscf_response`, `casscf_df_gradient` | 69.0, —, 69.9 MiB; 32.9, —, 18.0 MiB | 69.2, 60.8, 71.8 MiB; 32.9, 32.3, 54.3 MiB | 69.2, 61.1, 71.8 MiB; 32.9, 32.3, 54.3 MiB | 69.2, 60.8, 72.0 MiB; 32.9, 32.3, 54.3 MiB |
| The budget's device charge, `total` | 1.37 GiB | 1.37 GiB | 1.37 GiB | 1.37 GiB |
| The process's device bytes through the CASSCF and the response; its peak | 1758; 2268 MiB | 1758; 2268 MiB | 1758; 2268 MiB | 1758; 2268 MiB |

Device bytes are the process's `used_memory` from `nvidia-smi`, sampled
every 100 ms (a second three-root run at 20 ms for the bare context), against
the budget's device `total`, 1.37 GiB (1403 MiB) in all four. The bare
context is 216 MiB; the process holds 1758 MiB through the CASSCF and the
response, the charge and 355 MiB of context, handles and loaded modules,
and peaks at 2268 MiB in `casscf_df_gradient`, 510 MiB more, which is
the same 510 MiB at 38 atoms (below) and so does not grow with the
molecule: the derivative kernels' stack, which CUDA keeps per context.
What the peak holds past the charge is what [`memory.md`](../memory.md),
"Caps and margins", leaves out of the budget for the device margin; the
binary reports no device peak of the budget's own bytes apart from it.

Where the time goes: the CASSCF is half to four fifths of each run, and
the response's H̃ product, one J/K pass over its four densities, costs
87 to 89 ms, under the CASSCF's own 98 ms a Hessian product in its
macro iterations' step phase, so the response is as slow as its product
count and no slower, at fixed weights a fifth of the run and with dynamic
weights, three solves of about 21 products, two fifths. The derivative
pass is 5 to 8 %: with the response its store widens to `n_occ × n_mo`
and its pass takes 0.65 s against one root's 0.26 s, and the host step
is under 0.1 s.

The 38-atom octadecanonaene, C₁₈H₂₀ (352 AOs, 1720 aux functions),
CAS(8,8) over its four highest occupied and four lowest virtual π
orbitals, was the first choice and did not finish the set. One root took
51.4 s (`casscf` 43.6 s: 11 macro iterations, 57 Hessian products, 690
J/K passes; `casscf_df_gradient` 1.92 s) and three roots 80.9 s
(`casscf` 53.5 s; `casscf_response` 16.0 s, 28 H̃ products at 509 ms and
64 + 28 J/K passes; `casscf_df_gradient` 5.44 s), the process at 2714 MiB
and peaking at 3226 MiB against a 2.30 GiB charge. At β = 3 the CASSCF
itself failed: at ‖g‖ = 1.0e-6 its eighth macro iteration's TRAH stopped
at the micro-iterations' cap of 16 and took a full step predicting
−1.3e-3, and the CI's Davidson then left its three roots above 1e-10
after 100 iterations (the largest |r| 4.7e-9), a follow-up of #3093.
