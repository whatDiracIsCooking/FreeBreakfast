# The budget: what was measured

The measurements [`memory.md`](../memory.md) rests on, append-only and
not spec ([`documentation.md`](../documentation.md), "What a comment and
a page hold").

## The Hessians' unbudgeted heap row

2026-12-22, main 012785d4e, the gfx1200 (HIP, one card, under its lock),
a release `free-breakfast` with a throwaway mark at every step's start
and end, every `HostPool::install` and every scope's open and close,
each printing the live Rust heap's peak above the last mark. Skew H₂CO
(`steps/tests/data/runs/h2co_skew_ccpvdz.xyz`) in cc-pVTZ /
cc-pVTZ-JKFIT, `[resources] host_task_threads = 1`, so the steps run one
at a time and the pool has the default 23 threads. Three runs: the
DF-RHF Hessian, the CASSCF(4,3) Hessian of root 0, and the QD-NEVPT2
Hessian under PC, CAS(4,3), three roots at equal weights, `[hessian]
root = 1`: #4619's S2, which ran on an H100, under PC.

| Step | RHF peak | CASSCF peak | NEVPT2 peak | Where |
|---|---|---|---|---|
| `hessian_shell` | 2.91 MiB | 3.06 MiB | 3.20 MiB | its pool calls, 1.87 to 3.26 MiB each |
| `core_hamiltonian` | 0.01 MiB | 3.28 MiB | 3.28 MiB | its pool call, 3.05 MiB |
| `hessian` (CASSCF's sum) | 0.40 MiB | 1.55 MiB | — | its pool call |
| `nevpt2_hessian_skeleton` | — | — | 1.54 MiB | its pool call (skeleton.rs's `*_hessian` terms), 1.53 MiB; nothing in the explicit pass's records |
| `df_hessian` | 0.05 MiB | 0.22 MiB | 1.76 MiB | no pool call past 0.07 MiB and no interval of the DF derivative passes past 0.3 MiB; one 1.68 MiB transient before the last `derivative::Tenants::run` of the NEVPT2 path, after the field's |
| every other step | ≤ 0.49 MiB | ≤ 0.49 MiB | ≤ 0.35 MiB | |
| budget.txt "heap, unbudgeted" | 2.92 MiB | 3.28 MiB | 3.28 MiB | |

The pool's rows are its threads times one shell pair's buffers: V's
second-derivative pair scratch at l = 3 and four nuclei is 18 750 `f64`,
150 KB, and 23 threads of it 3.3 MiB.
