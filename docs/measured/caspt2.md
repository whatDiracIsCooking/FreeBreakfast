# The CASPT2 energy: what was measured

The measurements of [`caspt2.md`](../caspt2.md)'s step, append-only and
not spec ([`documentation.md`](../documentation.md), "What a comment and
a page hold").

## Measured

The step's wall time by stage at molecule scale, state-specific and XMS
(#4723), a record held to no bar. Each column is one run of the release
binary, `sync_stages = true`, after one warm-up launch of the same
config, on one RTX 3080 (10 GiB, CUDA 13.0, driver 580.126.20), the card's
lock held, nothing else on it, at f627e7a2e, 2026-12-24. The XMS column is
its warm-up run's: the timed run's CASSCF restart failed in the CI solve
(#6639) before the step ran. The system is decapentaene
(`tests/data/decapentaene.xyz`, 22 atoms) in cc-pVDZ / cc-pVDZ-JKFIT, 200
AOs and 976 aux functions, its SA-2 CASSCF at equal weights over its π
space, CAS(10,10) over `active = [31..=37, 42, 46, 47]`, 31 core and 159
virtual orbitals, started from a converged run's files (`start =
"input"`), no frozen core, no shift, IPEA 0, `[resources] device_cap_mib
= 8192`; the step's budgeted device peak is 4.93 GiB.

Each time is the scope's total over the step, in ms, its `timing.json`
row, over both roots (or both rotated states):

| Stage | State-specific | XMS |
|---|---|---|
| `transform`: B into the orbitals, the manager's call | 156.0 | 155.2 |
| `integrals`: F^I | 0.2 | 0.2 |
| `rotation`: F_IJ, U and the rotated roots | | 42.2 |
| `rdms`: dm1 to dm3 and dm4f, two a root | 532.1 | 522.6 |
| `fock`: f and its canonicalization | 45.8 | 46.1 |
| `mo blocks`: B rotated and sliced | 170.1 | 174.6 |
| `solve`: the classes and the coupled PCG | 65425.8 | 85669.0 |
| `couplings`: C_IJ, the pair's transition walks | | 1531.7 |
| **The step's `run`** | **66393** | **88203** |

The coupled solve is 98.5% (state-specific) and 97.1% (XMS) of the step;
the state-specific roots took 8 and 13 sweeps to a residual of 1e-8. The
couplings are 1.7% of XMS: halving their transition walks (a `pub(crate)`
`nevpt2::pc::coupling` called once a class) would save at most 0.8 s.
