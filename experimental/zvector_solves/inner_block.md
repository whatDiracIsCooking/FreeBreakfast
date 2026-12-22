# The CI response's inner solves over a block of k columns (#4854)

Milestone 90's block of three columns (#4800) shares H̃'s J/K pass, but
its sigmas are the three calls' (13382 against 13380 on L-RSB), and its
seconds barely move. This page measures whether the CI response's inner
solves batch over the columns. It also measures whether a CAS(12,12)
sigma on the card is bound by throughput or by launches and waits.

## What runs

`src/inner_block.rs` rebuilds the inner solve `P (H₀ − E_r) P w = −P b`
from the public pieces (`README.md`, "The inner solves over a block").
Each product of the solve is one `Sigma::apply_shifted` call over the
block's active vectors. Each vector is a column's root, with E_r in the
sigma's constant. Each vector stops at `τ_j ‖b_jr‖` on its true residual,
where τ_j is `response_tolerance_for` its column's tolerance (1e-10, the
floor, for all three columns at every point). A converged vector leaves
the products.

The right-hand sides are the three columns' first products of H̃,
recovered from each product's response, each column normalized to 1.
At each point's H̃, in one process:

- **k = 1**: the three columns' inner solves one at a time, three calls;
- **k = 3**: the same three columns in one block, one call.

**The checks.**

- **(a) The inner residual.** Each column's ‖P (H₀ − E_r) P w + b̂‖ over
  its roots, computed by one more sigma in the binary, not read off the
  solve. The bar is τ_j.
- **(b) Block against single.** Each column's ‖w_3 − w_1‖. The bar is
  `2 τ_j max M / θ`, where θ is the smallest Ritz value of `M A` that
  `pcg` reports over the column's vectors (the smaller of the two
  solves'), and max M is the largest preconditioner value over the
  roots. θ / max M is a lower estimate of A's smallest eigenvalue, since
  `λ_min(A) ≥ λ_min(M^½ A M^½) / max M`. Both solves are of one system,
  each to τ_j, so they differ by at most `2 τ_j / λ_min(A)`.

None of the milestone skill's checks (a) to (d) applies to a linear
solve.

**What is not here.** Production's responses are deflated after the
probe's harvest. The response's W and AW are crate-private, so both
solves here are undeflated, and no probe is taken. Production's block
products already group a block's columns' inner solves (`Solve::run`
over `R k` vectors, one lockstep `pcg`). So the k = 3 solve is what
#4800's block products already do, and k = 1 is what a column alone does.

## The run

One run, on one NVIDIA H100 80GB HBM3 (driver 580.196.11, CUDA 13.0,
preset `cuda`). The card's lock was held for the whole process
(`with_gpu_card cuda`), and no other compute process was on the card
when the lock was taken. Each CASSCF was converged with `sync_stages =
true`. HIP was not run, and no tier-4 gate covers `experimental/`. The
command, from the repository root:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/inner_block \
  --lrsb .temp/nevpt2/rsb/sim/md_step --scratch <dir>'
```

All 27 `acceptance:` lines are `ok`. They follow the tables. Seconds are
synced: a solve ends on its residuals' read. The sigma timings are each
the mean of 5 synced repeats after one warm-up call.

### skew water SA(3)-CAS(4,4)

131 pairs, 36 determinants a root (21 in H̃'s layout), 3 roots; CASSCF 8 macro iterations, |g| 8.4e-10, 0.5 s; H̃'s build 7 J/K passes, 0.01 s; the largest preconditioner value a root [5.103e1, 1.000e3, 5.042e2]

| Inner solves | Sigma calls | Sigma vectors | Sweeps | Host waits | Seconds | Worst residual / τ |
|---|---|---|---|---|---|---|
| k = 1: g_1 + random CI rows | 15 | 42 | 14 | 30 | 0.003 | 0.44 |
| k = 1: coupling g^(01) | 13 | 33 | 12 | 26 | 0.002 | 0.50 |
| k = 1: random, both kinds | 16 | 43 | 15 | 32 | 0.003 | 0.35 |
| **k = 1, the three calls** | 44 | 118 | 41 | 88 | 0.008 | 0.50 |
| **k = 3, one block** | 16 | 118 | 15 | 32 | 0.006 | 0.50 |

| Column | t_j | τ_j | Residual, k = 1 | Residual, k = 3 | θ (smallest Ritz of M A) | ‖w_3 − w_1‖ | Bar 2 τ_j max M / θ |
|---|---|---|---|---|---|---|---|
| g_1 + random CI rows | 1.000e-10 | 1.0e-10 | 4.447e-11 | 4.447e-11 | 6.8456e-1 | 0.000e0 | 2.922e-7 |
| coupling g^(01) | 2.633e-11 | 1.0e-10 | 4.975e-11 | 4.975e-11 | 6.8456e-1 | 0.000e0 | 2.922e-7 |
| random, both kinds | 1.000e-10 | 1.0e-10 | 3.461e-11 | 3.461e-11 | 6.8456e-1 | 0.000e0 | 2.922e-7 |

| Vectors | One call, one wait: s | a vector | A call a vector, a wait each: s | a vector |
|---|---|---|---|---|
| 1 | 2.385e-5 | 2.385e-5 | 2.394e-5 | 2.394e-5 |
| 2 | 4.043e-5 | 2.022e-5 | 4.805e-5 | 2.402e-5 |
| 3 | 5.716e-5 | 1.905e-5 | 7.183e-5 | 2.394e-5 |

### decapentaene SA(2)-CAS(10,10)

6829 pairs, 63504 determinants a root (31878 in H̃'s layout), 2 roots; CASSCF 6 macro iterations, |g| 5.5e-8, 1.5 s; H̃'s build 16 J/K passes, 0.05 s; the largest preconditioner value a root [7.365e0, 3.030e1]

| Inner solves | Sigma calls | Sigma vectors | Sweeps | Host waits | Seconds | Worst residual / τ |
|---|---|---|---|---|---|---|
| k = 1: g_1 + random CI rows | 60 | 96 | 59 | 120 | 0.028 | 0.74 |
| k = 1: coupling g^(01) | 54 | 89 | 53 | 108 | 0.025 | 0.71 |
| k = 1: random, both kinds | 61 | 96 | 60 | 122 | 0.028 | 0.91 |
| **k = 1, the three calls** | 175 | 281 | 172 | 350 | 0.081 | 0.91 |
| **k = 3, one block** | 61 | 281 | 60 | 122 | 0.074 | 0.91 |

| Column | t_j | τ_j | Residual, k = 1 | Residual, k = 3 | θ (smallest Ritz of M A) | ‖w_3 − w_1‖ | Bar 2 τ_j max M / θ |
|---|---|---|---|---|---|---|---|
| g_1 + random CI rows | 1.000e-10 | 1.0e-10 | 7.356e-11 | 7.356e-11 | 6.7791e-2 | 0.000e0 | 8.940e-8 |
| coupling g^(01) | 1.688e-11 | 1.0e-10 | 7.126e-11 | 7.126e-11 | 1.0952e-1 | 0.000e0 | 5.534e-8 |
| random, both kinds | 1.000e-10 | 1.0e-10 | 9.113e-11 | 9.113e-11 | 6.7791e-2 | 0.000e0 | 8.940e-8 |

| Vectors | One call, one wait: s | a vector | A call a vector, a wait each: s | a vector |
|---|---|---|---|---|
| 1 | 8.314e-5 | 8.314e-5 | 8.237e-5 | 8.237e-5 |
| 2 | 1.561e-4 | 7.804e-5 | 1.616e-4 | 8.081e-5 |
| 3 | 2.285e-4 | 7.618e-5 | 2.420e-4 | 8.066e-5 |

### L-RSB SA(2)-CAS(12,12), one MD step

43713 pairs, 853776 determinants a root (427350 in H̃'s layout), 2 roots; CASSCF 5 macro iterations, |g| 2.0e-8, 20.4 s; H̃'s build 34 J/K passes, 1.31 s; the largest preconditioner value a root [7.308e0, 1.386e1]

| Inner solves | Sigma calls | Sigma vectors | Sweeps | Host waits | Seconds | Worst residual / τ |
|---|---|---|---|---|---|---|
| k = 1: g_1 + random CI rows | 57 | 102 | 56 | 114 | 0.135 | 0.94 |
| k = 1: coupling g^(01) | 58 | 103 | 57 | 116 | 0.137 | 0.79 |
| k = 1: random, both kinds | 55 | 100 | 54 | 110 | 0.132 | 0.66 |
| **k = 1, the three calls** | 170 | 305 | 167 | 340 | 0.404 | 0.94 |
| **k = 3, one block** | 58 | 305 | 57 | 116 | 0.404 | 0.94 |

| Column | t_j | τ_j | Residual, k = 1 | Residual, k = 3 | θ (smallest Ritz of M A) | ‖w_3 − w_1‖ | Bar 2 τ_j max M / θ |
|---|---|---|---|---|---|---|---|
| g_1 + random CI rows | 1.000e-10 | 1.0e-10 | 9.414e-11 | 9.414e-11 | 5.9461e-2 | 2.433e-21 | 4.660e-8 |
| coupling g^(01) | 6.467e-12 | 1.0e-10 | 7.855e-11 | 7.855e-11 | 5.9461e-2 | 0.000e0 | 4.660e-8 |
| random, both kinds | 1.000e-10 | 1.0e-10 | 6.615e-11 | 6.615e-11 | 5.9461e-2 | 1.920e-20 | 4.660e-8 |

| Vectors | One call, one wait: s | a vector | A call a vector, a wait each: s | a vector |
|---|---|---|---|---|
| 1 | 1.160e-3 | 1.160e-3 | 1.160e-3 | 1.160e-3 |
| 2 | 2.314e-3 | 1.157e-3 | 2.319e-3 | 1.159e-3 |
| 3 | 3.470e-3 | 1.157e-3 | 3.480e-3 | 1.160e-3 |

```text
acceptance: skew water SA(3)-CAS(4,4) / g_1 + random CI rows / k = 1: inner residual 4.447e-11 <= τ_j 1.0e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / g_1 + random CI rows / k = 3: inner residual 4.447e-11 <= τ_j 1.0e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / g_1 + random CI rows: ‖w_3 − w_1‖ 0.000e0 <= 2 τ_j max M / θ 2.922e-7: ok
acceptance: skew water SA(3)-CAS(4,4) / coupling g^(01) / k = 1: inner residual 4.975e-11 <= τ_j 1.0e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / coupling g^(01) / k = 3: inner residual 4.975e-11 <= τ_j 1.0e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / coupling g^(01): ‖w_3 − w_1‖ 0.000e0 <= 2 τ_j max M / θ 2.922e-7: ok
acceptance: skew water SA(3)-CAS(4,4) / random, both kinds / k = 1: inner residual 3.461e-11 <= τ_j 1.0e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / random, both kinds / k = 3: inner residual 3.461e-11 <= τ_j 1.0e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / random, both kinds: ‖w_3 − w_1‖ 0.000e0 <= 2 τ_j max M / θ 2.922e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / g_1 + random CI rows / k = 1: inner residual 7.356e-11 <= τ_j 1.0e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / g_1 + random CI rows / k = 3: inner residual 7.356e-11 <= τ_j 1.0e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / g_1 + random CI rows: ‖w_3 − w_1‖ 0.000e0 <= 2 τ_j max M / θ 8.940e-8: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupling g^(01) / k = 1: inner residual 7.126e-11 <= τ_j 1.0e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupling g^(01) / k = 3: inner residual 7.126e-11 <= τ_j 1.0e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupling g^(01): ‖w_3 − w_1‖ 0.000e0 <= 2 τ_j max M / θ 5.534e-8: ok
acceptance: decapentaene SA(2)-CAS(10,10) / random, both kinds / k = 1: inner residual 9.113e-11 <= τ_j 1.0e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / random, both kinds / k = 3: inner residual 9.113e-11 <= τ_j 1.0e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / random, both kinds: ‖w_3 − w_1‖ 0.000e0 <= 2 τ_j max M / θ 8.940e-8: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / g_1 + random CI rows / k = 1: inner residual 9.414e-11 <= τ_j 1.0e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / g_1 + random CI rows / k = 3: inner residual 9.414e-11 <= τ_j 1.0e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / g_1 + random CI rows: ‖w_3 − w_1‖ 2.433e-21 <= 2 τ_j max M / θ 4.660e-8: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / coupling g^(01) / k = 1: inner residual 7.855e-11 <= τ_j 1.0e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / coupling g^(01) / k = 3: inner residual 7.855e-11 <= τ_j 1.0e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / coupling g^(01): ‖w_3 − w_1‖ 0.000e0 <= 2 τ_j max M / θ 4.660e-8: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / random, both kinds / k = 1: inner residual 6.615e-11 <= τ_j 1.0e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / random, both kinds / k = 3: inner residual 6.615e-11 <= τ_j 1.0e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / random, both kinds: ‖w_3 − w_1‖ 1.920e-20 <= 2 τ_j max M / θ 4.660e-8: ok
```

## What it says

- **The checks hold, and the block changes nothing in w.** Every
  column's inner residual is at or under τ_j (0.94 τ_j at worst, on
  L-RSB). The block's w equals the single solve's to 0 on water and
  decapentaene, and to 2e-20 on L-RSB. Each column keeps its own
  recurrence, and only the projections' gemms see the block, so the two
  runs' arithmetic agrees to the bit or nearly.
- **The block cuts host waits and sigma calls by the column count, and
  not the sigmas.** On L-RSB, 170 → 58 sigma calls and 340 → 116 host
  waits, but the sigma vectors are 305 in both. That is the same shape
  as #4800's sigmas: the work a sweep is the same vectors' sigmas.
- **A CAS(12,12) sigma on the H100 is bound by throughput.** One call
  over v vectors costs 1.160, 1.157 and 1.157 ms a vector at v = 1, 2
  and 3, and a call a vector with a wait each costs the same, 1.160 ms.
  Neither the launches nor the waits show. The L-RSB solves agree:
  0.404 s at k = 1 three times, and 0.404 s at k = 3 once, for the same
  305 vectors, so the 224 waits saved are worth nothing measurable.
  Decapentaene's CAS(10,10) is nearly so: 83.1 → 76.2 µs a vector from
  v = 1 to 3 in one call, and 0.081 → 0.074 s for the block (9 %).
  Water's CAS(4,4) is bound by launches and waits (23.9 → 19.1 µs a
  vector, 0.008 → 0.006 s), at seconds that do not matter.
- The H100's 1.16 ms an L-RSB sigma here is H₀'s product alone, in the
  symmetric layout. Milestone 90's fit, 2.2 ms a sigma, puts each sigma's
  share of everything else a product does (H′'s sigma, the RDMs, the
  host's work) on it. The two are not the same number.

## The fold with its inner solves batched (estimated)

Milestone 90's fold (#4800, `README.md`, "The verdict") is 40.04 s on
L-RSB: 111 products, 69 block products, 9724 sigmas, 142 J/K passes and
7272 host waits. Its block products already run their columns' inner
solves in one lockstep `pcg`, as k = 3 does here. What batching could
still change is the sigma itself, k vectors in one kernel, and the
host waits.

- **Calls and waits.** Already shared in the fold's block products. Even
  where they are not, 224 waits saved here took 0.000 s on L-RSB.
- **The sigma.** Its seconds a vector do not fall from 1 to 3 vectors
  (1.160 → 1.157 ms), so `fb-ci`'s per-vector loop loses nothing to the
  launches. A fused kernel over k vectors would have to lower each
  vector's work itself, its gathers' traffic, to gain anything. That
  kernel was not built here.

**Estimated: the fold with its inner solves batched is 40.0 s on L-RSB,
unchanged** (within about 1 %, the 0.404 s against 0.404 s of the same
sigmas here). The inner solves batch, but batching them buys nothing on
this card at CAS(12,12). No port follows from this issue. A multi-vector
sigma kernel that shares its replacement lists' reads across the
vectors is the only lever left on this term, and it is an idea for a
kernel issue, not measured here.
